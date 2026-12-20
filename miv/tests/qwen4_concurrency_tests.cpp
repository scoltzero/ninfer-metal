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

#include "omlx_m5/dflash_forward.h"
#include "omlx_m5/engine.h"
#include "omlx_m5/kv_page_pool.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/mtp_forward.h"
#include "omlx_m5/qwen_forward.h"
#include "omlx_m5/target_verify_gpu.h"
#include "../src/forward_plan.h"
#include "../src/native_backend.h"
#include "../src/silicon_tuning.h"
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
  if (!use_mtp)
    o.path_overrides["enable_mtp"] = "off";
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
  r.sampling.auto_generated_seed = true;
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

  // 1. Multi-token non-verify packed TTFT prefill works on both resident and
  // staged mmap PLE within per-slot (<= 16 secondary) and packed (<= 24 total)
  // workspace caps, while over-cap slices reject cleanly.
  {
    const std::array<std::uint32_t, 4> s0_pf{1U, 2U, 3U, 4U};
    const std::array<std::uint32_t, 4> s1_pf{5U, 6U, 8U, 9U};
    const std::array<PackedSlotSlice, 2> pf_slices{{
        {.slot_program = &primary,
         .slot_index = 0U,
         .tokens = s0_pf,
         .sampling = samp,
         .verify = false},
        {.slot_program = &secondary,
         .slot_index = 1U,
         .tokens = s1_pf,
         .sampling = samp,
         .verify = false},
    }};
    {
      const auto pf_res = primary.run_packed_batch_and_sample(pf_slices, true);
      require(pf_res.slot_results.size() == 2U &&
                  pf_res.sampling_host_read_bytes == 16U,
              "B=2 packed TTFT run_packed_batch_and_sample failed");
      primary.reset();
      secondary.reset();

      const std::array<std::uint32_t, 17> s1_over_slot{
          1U, 2U, 3U, 4U, 5U, 6U, 8U, 9U, 1U, 2U, 3U, 4U, 5U, 6U, 8U, 9U, 1U};
      const std::array<PackedSlotSlice, 2> over_slot_slices{{
          {.slot_program = &primary,
           .slot_index = 0U,
           .tokens = s0_pf,
           .sampling = samp,
           .verify = false},
          {.slot_program = &secondary,
           .slot_index = 1U,
           .tokens = s1_over_slot,
           .sampling = samp,
           .verify = false},
      }};
      bool caught_over_slot = false;
      try {
        (void)primary.run_packed_batch(over_slot_slices, true, true);
      } catch (const std::invalid_argument &) {
        caught_over_slot = true;
      }
      require(caught_over_slot,
              "secondary slice > 16 rows must throw std::invalid_argument");

      std::vector<std::uint32_t> s0_56(56U);
      for (std::size_t idx = 0; idx < s0_56.size(); ++idx)
        s0_56[idx] = std::uint32_t(1U + (idx % 9U));
      const std::array<std::uint32_t, 9> s1_9{1U, 2U, 3U, 4U, 5U,
                                              6U, 8U, 9U, 1U};
      const std::array<PackedSlotSlice, 2> over_tot_slices{{
          {.slot_program = &primary,
           .slot_index = 0U,
           .tokens = s0_56,
           .sampling = samp,
           .verify = false},
          {.slot_program = &secondary,
           .slot_index = 1U,
           .tokens = s1_9,
           .sampling = samp,
           .verify = false},
      }};
      bool caught_over_tot = false;
      try {
        (void)primary.run_packed_batch(over_tot_slices, true, true);
      } catch (const std::out_of_range &) {
        caught_over_tot = true;
      }
      require(caught_over_tot,
              "packed prefill total_m > 64 must throw std::out_of_range");
      primary.reset();
      secondary.reset();
    }

    const std::array<std::uint32_t, 1> s0_ar{1U};
    const std::array<std::uint32_t, 1> s1_ar{5U};
    const std::array<PackedSlotSlice, 2> ar_slices{{
        {.slot_program = &primary,
         .slot_index = 0U,
         .tokens = s0_ar,
         .sampling = samp,
         .verify = false},
        {.slot_program = &secondary,
         .slot_index = 1U,
         .tokens = s1_ar,
         .sampling = samp,
         .verify = false},
    }};
    const auto ar_res = primary.run_packed_batch_and_sample(ar_slices, true);
    require(ar_res.slot_results.size() == 2U &&
                ar_res.sampling_host_read_bytes == 16U,
            std::string(ple_mode) +
                " PLE B=2 run_packed_batch_and_sample failed");
    primary.reset();
    secondary.reset();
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
  const bool batch_on = backend.batch_enabled();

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
  if (batch_on) {
    require(st.packed_batch_calls > 0U,
            "resident qwen4_exp with batch_enabled() must record "
            "packed_batch_calls > 0");
  } else {
    require(st.packed_batch_calls == 0U,
            "qwen4_exp with !batch_enabled() must not record "
            "packed_batch_calls");
  }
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

  // Materialize all 4 slots before submitting the short synthetic matrix so
  // the 4-way packed batch + MTP path is exercised deterministically.
  (void)conc->expand_slots_to_budget(4);
  {
    const auto slot_deadline = std::chrono::steady_clock::now() + 30s;
    while (std::chrono::steady_clock::now() < slot_deadline) {
      if (conc->stats().ready_slots >= 4) {
        break;
      }
      std::this_thread::sleep_for(10ms);
    }
    require(conc->stats().ready_slots >= 4,
            "expected all 4 slots ready before concurrency matrix burst");
  }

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
  require(final_stats.packed_batch_calls > 0U,
          ple_mode +
              " qwen4_exp Engine must execute packed_batch_calls > 0 (mtp=" +
              std::to_string(use_mtp) + ")");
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
  reqs[1].sampling = {.temperature = 0.7F,
                      .top_p = 0.9F,
                      .top_k = 16,
                      .seed = 777,
                      .auto_generated_seed = true};
  // Request 2 (secondary slot): repetition penalty (uses controlled_sampler on
  // secondary slot's last_logits_row after delegated prefill).
  reqs[2].sampling = {.temperature = 0.0F,
                      .top_p = 1.0F,
                      .top_k = 1,
                      .seed = 888,
                      .repetition_penalty = 1.15F,
                      .auto_generated_seed = true};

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
    const auto cstats = conc->stats();
    for (std::size_t i = 0; i < reqs.size(); ++i) {
      const auto &row = results.at(ids[i]);
      require(row.terminal == EventKind::finished,
              "affine4 B=4 request " + std::to_string(i) +
                  " failed: " + row.error);
      if (lin_mode == PrefillLinearMode::BFloat16 &&
          (cstats.packed_batch_calls == 0U || i != 1U)) {
        require(row.tokens == oracle[i],
                "affine4 B=4 request " + std::to_string(i) +
                    " diverged from serial oracle");
      } else {
        require(row.tokens.size() == std::size_t(reqs[i].max_new_tokens),
                "B=4 request token count mismatch");
      }
    }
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

float bf16_bits_to_f32(std::uint16_t bits) noexcept {
  const std::uint32_t u32 = static_cast<std::uint32_t>(bits) << 16U;
  float v = 0.0F;
  std::memcpy(&v, &u32, sizeof(v));
  return v;
}

std::vector<float> read_bf16_floats(const MetalBuffer &buf, std::size_t count) {
  const auto raw = buf.read(0ULL, count * sizeof(std::uint16_t));
  std::vector<float> out(count, 0.0F);
  for (std::size_t i = 0; i < count; ++i) {
    std::uint16_t u = 0;
    std::memcpy(&u, raw.data() + i * sizeof(std::uint16_t), sizeof(u));
    out[i] = bf16_bits_to_f32(u);
  }
  return out;
}

double compute_rel_l2(std::span<const float> a, std::span<const float> b) {
  require(a.size() == b.size() && !a.empty(),
          "compute_rel_l2 size mismatch or empty");
  double diff_sq = 0.0;
  double ref_sq = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = double(a[i]) - double(b[i]);
    diff_sq += d * d;
    ref_sq += double(b[i]) * double(b[i]);
  }
  if (ref_sq < 1e-24)
    return std::sqrt(diff_sq);
  return std::sqrt(diff_sq / ref_sq);
}

std::vector<std::uint32_t> make_token_seq(std::uint32_t seed, std::size_t n,
                                          std::uint32_t vocab) {
  std::vector<std::uint32_t> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::uint32_t t = (31U * std::uint32_t(i) + 17U * seed + 3U) % vocab;
    if (t == 7U && (i % 13U) != 5U)
      t = 9U;
    out.push_back(t);
  }
  return out;
}

void test_qwen4_packed_batch_ar_verify_and_mixed_yarn(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries) {
  auto ctx = MetalContext::create();
  auto artifact = ArtifactModel::open(fixture_dir / "model.miv", true);
  auto cfg = load_qwen_model_config(fixture_dir / "source/config.json");
  reconcile_qwen_config_with_artifact(cfg, artifact);
  require(cfg.is_qwen4_exp, "expected qwen4_exp fixture");

  constexpr std::uint32_t kMaxCtx = 1024U;
  const auto catalog = build_qwen_layer_catalog(artifact, cfg, kMaxCtx);
  auto plan =
      plan_model_materialization(artifact, ctx, {.ple_residency = "resident"});
  auto weights = materialize_model(artifact, std::move(plan), ctx);

  const std::size_t w_hc =
      std::size_t(cfg.hidden_size) * std::size_t(cfg.hc_count);
  const std::uint32_t vocab = std::uint32_t(cfg.vocab_size);
  const GpuSamplingOptions greedy{
      .temperature = 0.0F,
      .top_k = 1U,
      .top_p = 1.0F,
      .seed = 99ULL,
      .contract = SamplingContract::PositionCoupledV1,
  };

  auto make_slot = [&](QwenForward *shared_primary, bool spec,
                       std::uint32_t pool_pages = 0U,
                       std::string_view kv_dt = "bf16",
                       QwenPrefillOptions pf_opts = {}) {
    return std::make_unique<QwenForward>(
        ctx, weights, catalog, cfg, kMaxCtx, libraries,
        std::span<const std::uint32_t>{}, false, spec, false, std::nullopt,
        true, /*enable_batch=*/true, std::nullopt,
        LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1,
        AttentionNumericPolicy::RowExactV1, false, kv_dt, shared_primary, false,
        pool_pages, nullptr, nullptr, std::move(pf_opts));
  };

  // (a) B = 2 and B = 4 Multi-Step Pure AR Parity vs Independent Single-Slot
  // Oracles (rel_l2 < 1e-3, 4-stream hc_hidden scatter, 64-tok index_raw ring
  // wraparound, non-zero primary slot offset, and 0 cross-slot state bleed).
  for (const std::string_view kv_dt :
       {std::string_view("bf16"), std::string_view("affine4_g128")}) {
    std::array<std::unique_ptr<QwenForward>, 4> oracles;
    for (std::size_t i = 0; i < 4; ++i)
      oracles[i] = make_slot(nullptr, /*spec=*/true, 0U, kv_dt);

    auto primary = make_slot(nullptr, /*spec=*/true, 96U, kv_dt);
    std::array<std::unique_ptr<QwenForward>, 3> secs;
    for (std::size_t i = 0; i < 3; ++i)
      secs[i] = make_slot(primary.get(), /*spec=*/true, 0U, kv_dt);
    std::array<QwenForward *, 4> slots{primary.get(), secs[0].get(),
                                       secs[1].get(), secs[2].get()};

    // Prompts crossing 64-token index_raw ring & KV page boundary on slots 1,3.
    const std::array<std::size_t, 4> pf_lens{32U, 73U, 45U, 91U};
    std::array<std::uint32_t, 4> next_tok{};
    for (std::size_t s = 0; s < 4; ++s) {
      const auto prompt =
          make_token_seq(std::uint32_t(10U + s), pf_lens[s], vocab);
      const auto o_pf = oracles[s]->run(prompt, greedy);
      const auto p_pf = slots[s]->run(prompt, greedy);
      require(o_pf.token == p_pf.token,
              "prefill token mismatch before packed AR");
      next_tok[s] = o_pf.token;
    }

    // 6 steps of B = 2 Pure AR (slots 0 & 1; slots 2 & 3 stay idle to prove 0
    // bleed onto untouched sibling slots).
    for (int step = 0; step < 6; ++step) {
      const std::array<std::uint32_t, 1> t0{next_tok[0]};
      const std::array<std::uint32_t, 1> t1{next_tok[1]};
      const auto o0 = oracles[0]->run(t0, greedy);
      const auto o1 = oracles[1]->run(t1, greedy);
      const auto o0_logits = oracles[0]->read_logits(1U);
      const auto o1_logits = oracles[1]->read_logits(1U);
      const auto o0_hc =
          read_bf16_floats(oracles[0]->trunk_hidden_buffer(), w_hc);
      const auto o1_hc =
          read_bf16_floats(oracles[1]->trunk_hidden_buffer(), w_hc);

      const std::array<PackedSlotSlice, 2> b2_slices{{
          {.slot_program = slots[0],
           .slot_index = 0U,
           .tokens = t0,
           .sampling = greedy,
           .verify = false},
          {.slot_program = slots[1],
           .slot_index = 1U,
           .tokens = t1,
           .sampling = greedy,
           .verify = false},
      }};
      if ((step % 2) == 0) {
        (void)primary->run_packed_batch(b2_slices, true, true);
        require(compute_rel_l2(slots[0]->read_logits(1U), o0_logits) < 1e-3,
                "B=2 packed AR slot 0 logits rel_l2 >= 1e-3");
        require(compute_rel_l2(slots[1]->read_logits(1U), o1_logits) < 1e-3,
                "B=2 packed AR slot 1 logits rel_l2 >= 1e-3");
      } else {
        const auto res =
            primary->run_packed_batch_and_sample(b2_slices, true);
        require(res.sampling_host_read_bytes == 16U,
                "B=2 fused sample host_read_bytes != 16");
        require(res.slot_results[0].token == o0.token &&
                    res.slot_results[1].token == o1.token,
                "B=2 run_packed_batch_and_sample token mismatch");
      }
      require(compute_rel_l2(
                  read_bf16_floats(slots[0]->trunk_hidden_buffer(), w_hc),
                  o0_hc) < 1e-3,
              "B=2 packed AR slot 0 4-stream hc_hidden rel_l2 >= 1e-3");
      require(compute_rel_l2(
                  read_bf16_floats(slots[1]->trunk_hidden_buffer(), w_hc),
                  o1_hc) < 1e-3,
              "B=2 packed AR slot 1 4-stream hc_hidden rel_l2 >= 1e-3");
      next_tok[0] = o0.token;
      next_tok[1] = o1.token;
    }

    // 6 steps of B = 4 Pure AR with permuted order {1, 2, 0, 3} so primary
    // (slots[0]) sits at r_off = 2 != 0 (exercising hc_normed temp self-copy).
    const std::array<std::size_t, 4> perm{1U, 2U, 0U, 3U};
    for (int step = 0; step < 6; ++step) {
      std::array<std::array<std::uint32_t, 1>, 4> in_toks{};
      std::array<std::uint32_t, 4> exp_toks{};
      std::array<std::vector<float>, 4> exp_logits{};
      std::array<std::vector<float>, 4> exp_hc{};
      for (std::size_t s = 0; s < 4; ++s) {
        in_toks[s] = {next_tok[s]};
        exp_toks[s] = oracles[s]->run(in_toks[s], greedy).token;
        exp_logits[s] = oracles[s]->read_logits(1U);
        exp_hc[s] = read_bf16_floats(oracles[s]->trunk_hidden_buffer(), w_hc);
      }

      std::array<PackedSlotSlice, 4> b4_slices{};
      for (std::size_t bi = 0; bi < 4; ++bi) {
        const std::size_t s = perm[bi];
        b4_slices[bi] = PackedSlotSlice{.slot_program = slots[s],
                                        .slot_index = std::uint32_t(s),
                                        .tokens = in_toks[s],
                                        .sampling = greedy,
                                        .verify = false};
      }
      if ((step % 2) == 0) {
        (void)primary->run_packed_batch(b4_slices, true, true);
        for (std::size_t s = 0; s < 4; ++s) {
          require(compute_rel_l2(slots[s]->read_logits(1U), exp_logits[s]) <
                      1e-3,
                  "B=4 packed AR logits rel_l2 >= 1e-3 on slot " +
                      std::to_string(s) + " step=" + std::to_string(step));
        }
      } else {
        const auto res =
            primary->run_packed_batch_and_sample(b4_slices, true);
        require(res.sampling_host_read_bytes == 32U,
                "B=4 fused sample host_read_bytes != 32");
        for (std::size_t bi = 0; bi < 4; ++bi) {
          const std::size_t s = perm[bi];
          require(res.slot_results[bi].token == exp_toks[s],
                  "B=4 run_packed_batch_and_sample token mismatch on slot " +
                      std::to_string(s));
        }
      }
      for (std::size_t s = 0; s < 4; ++s) {
        require(compute_rel_l2(
                    read_bf16_floats(slots[s]->trunk_hidden_buffer(), w_hc),
                    exp_hc[s]) < 1e-3,
                "B=4 packed AR 4-stream hc_hidden rel_l2 >= 1e-3 on slot " +
                    std::to_string(s));
        next_tok[s] = exp_toks[s];
      }
    }

    // Confirm 0 cross-slot state bleed via independent post-batch solo step.
    for (std::size_t s = 0; s < 4; ++s) {
      const std::array<std::uint32_t, 1> fin_in{next_tok[s]};
      const auto o_fin = oracles[s]->run(fin_in, greedy);
      const auto p_fin = slots[s]->run(fin_in, greedy);
      require(o_fin.token == p_fin.token &&
                  compute_rel_l2(slots[s]->read_logits(1U),
                                 oracles[s]->read_logits(1U)) < 1e-3,
              "post-packed solo step diverged on slot " + std::to_string(s));
    }
  }

  // (b) Packed Speculative Verify (M = 8 {4,4}, M = 13 heterogeneous {4,3,4,2},
  // M = 16 {4,4,4,4}, M = 20 {5,5,5,5}) + heterogeneous commit_prefix +
  // abort_verify() rollback parity on the following step.
  {
    std::array<std::unique_ptr<QwenForward>, 4> oracles;
    for (std::size_t i = 0; i < 4; ++i)
      oracles[i] = make_slot(nullptr, /*spec=*/true, 0U, "bf16");

    auto primary = make_slot(nullptr, /*spec=*/true, 96U, "bf16");
    std::array<std::unique_ptr<QwenForward>, 3> secs;
    for (std::size_t i = 0; i < 3; ++i)
      secs[i] = make_slot(primary.get(), /*spec=*/true, 0U, "bf16");
    std::array<QwenForward *, 4> slots{primary.get(), secs[0].get(),
                                       secs[1].get(), secs[2].get()};

    const std::array<std::size_t, 4> pf_lens{36U, 68U, 52U, 80U};
    for (std::size_t s = 0; s < 4; ++s) {
      const auto prompt =
          make_token_seq(std::uint32_t(50U + s), pf_lens[s], vocab);
      (void)oracles[s]->run(prompt, greedy);
      (void)slots[s]->run(prompt, greedy);
    }

    // Round 1: B = 2, M = 8 ({4, 4}) + heterogeneous commit_prefix (1 vs 3).
    {
      const auto v0 = make_token_seq(61U, 4U, vocab);
      const auto v1 = make_token_seq(62U, 4U, vocab);
      (void)oracles[0]->verify(v0, greedy);
      (void)oracles[1]->verify(v1, greedy);
      const std::array<PackedSlotSlice, 2> vf8{{
          {.slot_program = slots[0],
           .slot_index = 0U,
           .tokens = v0,
           .sampling = greedy,
           .verify = true},
          {.slot_program = slots[1],
           .slot_index = 1U,
           .tokens = v1,
           .sampling = greedy,
           .verify = true},
      }};
      (void)primary->run_packed_batch(vf8, true, true);
      for (std::size_t s = 0; s < 2; ++s) {
        require(compute_rel_l2(slots[s]->read_logits(4U),
                               oracles[s]->read_logits(4U)) < 1e-3,
                "Verify M=8 logits rel_l2 >= 1e-3 on slot " +
                    std::to_string(s));
        require(compute_rel_l2(
                    read_bf16_floats(slots[s]->trunk_hidden_buffer(),
                                     4U * w_hc),
                    read_bf16_floats(oracles[s]->trunk_hidden_buffer(),
                                     4U * w_hc)) < 1e-3,
                "Verify M=8 4-stream hc_hidden rel_l2 >= 1e-3 on slot " +
                    std::to_string(s));
      }
      // Heterogeneous commit: acc_0 = 0 (count=1), acc_1 = 2 (count=3).
      (void)oracles[0]->commit_prefix(1U);
      (void)slots[0]->commit_prefix(1U);
      (void)oracles[1]->commit_prefix(3U);
      (void)slots[1]->commit_prefix(3U);
    }

    // Round 2: B = 4, M = 13 heterogeneous ({4, 3, 4, 2}) with primary placed
    // at slice 1 (r_off = 4 != 0) + heterogeneous commit {2, 3, 1} + abort on
    // slot 3!
    {
      const std::array<std::size_t, 4> ws{4U, 3U, 4U, 2U};
      const std::array<std::size_t, 4> order{1U, 0U, 2U, 3U};
      std::array<std::vector<std::uint32_t>, 4> vtoks;
      std::array<PackedSlotSlice, 4> vf13{};
      for (std::size_t bi = 0; bi < 4; ++bi) {
        const std::size_t s = order[bi];
        vtoks[s] = make_token_seq(std::uint32_t(70U + s), ws[bi], vocab);
        (void)oracles[s]->verify(vtoks[s], greedy);
        vf13[bi] = PackedSlotSlice{.slot_program = slots[s],
                                   .slot_index = std::uint32_t(s),
                                   .tokens = vtoks[s],
                                   .sampling = greedy,
                                   .verify = true};
      }
      (void)primary->run_packed_batch(vf13, true, true);
      for (std::size_t bi = 0; bi < 4; ++bi) {
        const std::size_t s = order[bi];
        const auto w_b = std::uint32_t(ws[bi]);
        require(compute_rel_l2(slots[s]->read_logits(w_b),
                               oracles[s]->read_logits(w_b)) < 1e-3,
                "Verify M=13 logits rel_l2 >= 1e-3 on slot " +
                    std::to_string(s));
        require(compute_rel_l2(
                    read_bf16_floats(slots[s]->trunk_hidden_buffer(),
                                     std::size_t(w_b) * w_hc),
                    read_bf16_floats(oracles[s]->trunk_hidden_buffer(),
                                     std::size_t(w_b) * w_hc)) < 1e-3,
                "Verify M=13 4-stream hc_hidden rel_l2 >= 1e-3 on slot " +
                    std::to_string(s));
      }
      (void)oracles[0]->commit_prefix(3U);
      (void)slots[0]->commit_prefix(3U);
      (void)oracles[1]->commit_prefix(2U);
      (void)slots[1]->commit_prefix(2U);
      (void)oracles[2]->commit_prefix(1U);
      (void)slots[2]->commit_prefix(1U);
      oracles[3]->abort_verify();
      slots[3]->abort_verify();
      require(slots[3]->position() == oracles[3]->position(),
              "abort_verify position mismatch on slot 3");
    }

    // Round 3: B = 4, M = 16 ({4, 4, 4, 4}) immediately after heterogeneous
    // partial commits (slots 0..2) and abort_verify() rollback (slot 3).
    {
      std::array<std::vector<std::uint32_t>, 4> vtoks;
      std::array<PackedSlotSlice, 4> vf16{};
      for (std::size_t s = 0; s < 4; ++s) {
        vtoks[s] = make_token_seq(std::uint32_t(80U + s), 4U, vocab);
        (void)oracles[s]->verify(vtoks[s], greedy);
        vf16[s] = PackedSlotSlice{.slot_program = slots[s],
                                  .slot_index = std::uint32_t(s),
                                  .tokens = vtoks[s],
                                  .sampling = greedy,
                                  .verify = true};
      }
      (void)primary->run_packed_batch(vf16, true, true);
      const std::array<std::uint32_t, 4> commits{4U, 1U, 3U, 2U};
      for (std::size_t s = 0; s < 4; ++s) {
        require(compute_rel_l2(slots[s]->read_logits(4U),
                               oracles[s]->read_logits(4U)) < 1e-3,
                "Verify M=16 post-rollback logits rel_l2 >= 1e-3 on slot " +
                    std::to_string(s));
        require(compute_rel_l2(
                    read_bf16_floats(slots[s]->trunk_hidden_buffer(),
                                     4U * w_hc),
                    read_bf16_floats(oracles[s]->trunk_hidden_buffer(),
                                     4U * w_hc)) < 1e-3,
                "Verify M=16 4-stream hc_hidden rel_l2 >= 1e-3 on slot " +
                    std::to_string(s));
        (void)oracles[s]->commit_prefix(commits[s]);
        (void)slots[s]->commit_prefix(commits[s]);
      }
    }

    // Round 4: B = 4, M = 20 ({5, 5, 5, 5} <= 24) + M = 25 out_of_range guard
    // + follow-up B = 4 Pure AR parity check.
    {
      std::array<std::vector<std::uint32_t>, 4> vtoks;
      std::array<PackedSlotSlice, 4> vf20{};
      for (std::size_t s = 0; s < 4; ++s) {
        vtoks[s] = make_token_seq(std::uint32_t(90U + s), 5U, vocab);
        (void)oracles[s]->verify(vtoks[s], greedy);
        vf20[s] = PackedSlotSlice{.slot_program = slots[s],
                                  .slot_index = std::uint32_t(s),
                                  .tokens = vtoks[s],
                                  .sampling = greedy,
                                  .verify = true};
      }
      (void)primary->run_packed_batch(vf20, true, true);
      for (std::size_t s = 0; s < 4; ++s) {
        require(compute_rel_l2(slots[s]->read_logits(5U),
                               oracles[s]->read_logits(5U)) < 1e-3,
                "Verify M=20 logits rel_l2 >= 1e-3 on slot " +
                    std::to_string(s));
        (void)oracles[s]->commit_prefix(2U);
        (void)slots[s]->commit_prefix(2U);
      }

      // Verify B = 4, M = 32 ({8, 8, 8, 8} <= 64, matching DFlash2 K=7 verify)
      // matches single-slot oracle verify + commits cleanly.
      {
        std::array<std::vector<std::uint32_t>, 4> vtoks32;
        std::array<PackedSlotSlice, 4> vf32{};
        for (std::size_t s = 0; s < 4; ++s) {
          vtoks32[s] = make_token_seq(std::uint32_t(95U + s), 8U, vocab);
          (void)oracles[s]->verify(vtoks32[s], greedy);
          vf32[s] = PackedSlotSlice{.slot_program = slots[s],
                                    .slot_index = std::uint32_t(s),
                                    .tokens = vtoks32[s],
                                    .sampling = greedy,
                                    .verify = true};
        }
        (void)primary->run_packed_batch(vf32, true, true);
        // At M = 32 > 24, packed batch transitions from FP32-LUT moe9_mivfp4_bt
        // to BF16-unpacked moe_nax MMA while single-slot oracle (M=8) stays on
        // moe9_mivfp4_bt, so BF16 vs FP32 dequant tolerance is 1e-2 (~5.7e-3).
        for (std::size_t s = 0; s < 4; ++s) {
          require(compute_rel_l2(slots[s]->read_logits(8U),
                                 oracles[s]->read_logits(8U)) < 1e-2,
                  "Verify M=32 logits rel_l2 >= 1e-2 on slot " +
                      std::to_string(s));
          require(compute_rel_l2(
                      read_bf16_floats(slots[s]->trunk_hidden_buffer(),
                                       8U * w_hc),
                      read_bf16_floats(oracles[s]->trunk_hidden_buffer(),
                                       8U * w_hc)) < 1e-2,
                  "Verify M=32 4-stream hc_hidden rel_l2 >= 1e-2 on slot " +
                      std::to_string(s));
          (void)oracles[s]->commit_prefix(3U);
          (void)slots[s]->commit_prefix(3U);
        }
      }

      // Verify >8 slices (total_m = 72 > 64) rejects cleanly before mutating slots.
      {
        const auto v8 = make_token_seq(105U, 8U, vocab);
        const std::array<PackedSlotSlice, 9> vf72{{
            {slots[0], 0U, v8, greedy, true},
            {slots[1], 1U, v8, greedy, true},
            {slots[2], 2U, v8, greedy, true},
            {slots[3], 3U, v8, greedy, true},
            {slots[0], 0U, v8, greedy, true},
            {slots[1], 1U, v8, greedy, true},
            {slots[2], 2U, v8, greedy, true},
            {slots[3], 3U, v8, greedy, true},
            {slots[0], 0U, v8, greedy, true},
        }};
        bool caught_exceed = false;
        try {
          (void)primary->run_packed_batch(vf72, true, true);
        } catch (const std::logic_error &) {
          caught_exceed = true;
        }
        require(caught_exceed,
                "qwen4_exp >8 slices (total_m=72 > 64) must throw");
      }

      // Follow-up B = 4 Pure AR step after all verify/commit/abort rounds.
      std::array<std::array<std::uint32_t, 1>, 4> ar_in{};
      std::array<PackedSlotSlice, 4> ar_slices{};
      for (std::size_t s = 0; s < 4; ++s) {
        ar_in[s] = {std::uint32_t(11U + s)};
        (void)oracles[s]->run(ar_in[s], greedy);
        ar_slices[s] = {slots[s], std::uint32_t(s), ar_in[s], greedy, false};
      }
      (void)primary->run_packed_batch(ar_slices, true, true);
      for (std::size_t s = 0; s < 4; ++s) {
        require(compute_rel_l2(slots[s]->read_logits(1U),
                               oracles[s]->read_logits(1U)) < 1e-3,
                "follow-up AR after verify/rollback diverged on slot " +
                    std::to_string(s));
      }
    }
  }

  // (c) Mixed Dynamic YaRN (slot 0 s=1.0 + slot 1 s=2.0) in the SAME
  // packed_batch step (0 RoPE bleed) + decoupled logical KV table.
  {
    QwenPrefillOptions yarn_opts;
    yarn_opts.rope_scaling_config.mode = RopeScalingMode::dynamic_yarn;
    yarn_opts.rope_scaling_config.original_max_position_embeddings = 256U;
    yarn_opts.allow_decoupled_kv_pool = true;

    auto oracle_s1 = make_slot(nullptr, /*spec=*/true, 64U, "bf16", yarn_opts);
    auto oracle_s2 = make_slot(nullptr, /*spec=*/true, 64U, "bf16", yarn_opts);
    auto oracle_ctrl_s1 =
        make_slot(nullptr, /*spec=*/true, 64U, "bf16", yarn_opts);
    auto primary = make_slot(nullptr, /*spec=*/true, 96U, "bf16", yarn_opts);
    auto secondary =
        make_slot(primary.get(), /*spec=*/true, 0U, "bf16", yarn_opts);

    const auto sc0_o = oracle_s1->configure_rope_scaling_for_sequence(128U);
    const auto sc0_p = primary->configure_rope_scaling_for_sequence(128U);
    const auto sc1_o = oracle_s2->configure_rope_scaling_for_sequence(512U);
    const auto sc1_s = secondary->configure_rope_scaling_for_sequence(512U);
    (void)oracle_ctrl_s1->configure_rope_scaling_for_sequence(128U);
    require(!sc0_o.scaling_applied && !sc0_p.scaling_applied &&
                std::abs(sc0_p.effective_factor - 1.0) < 1e-6,
            "expected slot 0 dynamic YaRN s=1.0 unscaled");
    require(sc1_o.scaling_applied && sc1_s.scaling_applied &&
                std::abs(sc1_s.effective_factor - 2.0) < 1e-6,
            "expected slot 1 dynamic YaRN s=2.0 scaled");

    const auto p0 = make_token_seq(121U, 32U, vocab);
    const auto p1 = make_token_seq(122U, 40U, vocab);
    auto tok0 = oracle_s1->run(p0, greedy).token;
    require(primary->run(p0, greedy).token == tok0,
            "mixed YaRN slot 0 prefill mismatch");
    auto tok1 = oracle_s2->run(p1, greedy).token;
    require(secondary->run(p1, greedy).token == tok1,
            "mixed YaRN slot 1 prefill mismatch");
    (void)oracle_ctrl_s1->run(p1, greedy);
    // Sanity check that s=2.0 actually produces distinct logits from s=1.0.
    require(compute_rel_l2(oracle_s2->read_logits(1U),
                           oracle_ctrl_s1->read_logits(1U)) > 1e-4,
            "s=2.0 YaRN logits unexpectedly identical to s=1.0 control");

    // 4 Pure AR steps mixing slot 0 (s=1.0) and slot 1 (s=2.0).
    for (int step = 0; step < 4; ++step) {
      const std::array<std::uint32_t, 1> in0{tok0};
      const std::array<std::uint32_t, 1> in1{tok1};
      tok0 = oracle_s1->run(in0, greedy).token;
      tok1 = oracle_s2->run(in1, greedy).token;
      const std::array<PackedSlotSlice, 2> mixed_ar{{
          {primary.get(), 0U, in0, greedy, false},
          {secondary.get(), 1U, in1, greedy, false},
      }};
      (void)primary->run_packed_batch(mixed_ar, true, true);
      require(compute_rel_l2(primary->read_logits(1U),
                             oracle_s1->read_logits(1U)) < 1e-3,
              "mixed YaRN AR slot 0 (s=1.0) logits rel_l2 >= 1e-3");
      require(compute_rel_l2(secondary->read_logits(1U),
                             oracle_s2->read_logits(1U)) < 1e-3,
              "mixed YaRN AR slot 1 (s=2.0) logits rel_l2 >= 1e-3");
    }

    // Mixed YaRN Verify step (M = 8 {4, 4}) across slot 0 (s=1.0) & slot 1 (s=2.0).
    const auto vy0 = make_token_seq(131U, 4U, vocab);
    const auto vy1 = make_token_seq(132U, 4U, vocab);
    (void)oracle_s1->verify(vy0, greedy);
    (void)oracle_s2->verify(vy1, greedy);
    const std::array<PackedSlotSlice, 2> mixed_vf{{
        {primary.get(), 0U, vy0, greedy, true},
        {secondary.get(), 1U, vy1, greedy, true},
    }};
    (void)primary->run_packed_batch(mixed_vf, true, true);
    require(compute_rel_l2(primary->read_logits(4U),
                           oracle_s1->read_logits(4U)) < 1e-3,
            "mixed YaRN Verify slot 0 (s=1.0) logits rel_l2 >= 1e-3");
    require(compute_rel_l2(secondary->read_logits(4U),
                           oracle_s2->read_logits(4U)) < 1e-3,
            "mixed YaRN Verify slot 1 (s=2.0) logits rel_l2 >= 1e-3");
    (void)oracle_s1->commit_prefix(2U);
    (void)primary->commit_prefix(2U);
    (void)oracle_s2->commit_prefix(4U);
    (void)secondary->commit_prefix(4U);
  }
}

void assert_qwen4_post_rollback_state_parity(
    const QwenForward &actual, const QwenForward &oracle,
    const QwenModelConfig &cfg, const std::string &ctx_tag) {
  require(actual.position() == oracle.position(),
          ctx_tag + ": position mismatch");
  const auto act_st = actual.export_shared_prefix(true);
  const auto ref_st = oracle.export_shared_prefix(true);
  require(act_st.position == ref_st.position &&
              act_st.recurrent.size() == ref_st.recurrent.size(),
          ctx_tag + ": exported recurrent count mismatch");

  // Compare GDN recurrent states (FP32 state0 + BF16 state1), PLE conv_state,
  // QSA index_pooled (active blocks), QSA index_raw (active ring entries), and
  // PLE n-gram token tail.
  std::size_t idx = 0U;
  const std::uint32_t pos = act_st.position;
  const std::uint32_t idx_d = std::uint32_t(cfg.indexer_head_dim);
  const std::uint32_t idx_nh = std::uint32_t(cfg.indexer_n_heads);
  (void)idx_nh;
  for (int li = 0; li < cfg.num_hidden_layers; ++li) {
    const bool is_full =
        cfg.layer_types.at(std::size_t(li)) == LayerType::full_attention;
    if (!is_full) {
      // GDN state0 (FP32 or FP16) + state1 (BF16 conv history)
      const auto &a_s0 = act_st.recurrent.at(idx);
      const auto &r_s0 = ref_st.recurrent.at(idx);
      ++idx;
      require(a_s0.size() == r_s0.size() && !a_s0.empty(),
              ctx_tag + ": GDN state0 size mismatch L" + std::to_string(li));
      const std::size_t n_f32 = a_s0.size() / sizeof(float);
      std::vector<float> af(n_f32), rf(n_f32);
      std::memcpy(af.data(), a_s0.data(), n_f32 * sizeof(float));
      std::memcpy(rf.data(), r_s0.data(), n_f32 * sizeof(float));
      require(compute_rel_l2(af, rf) < 1e-3,
              ctx_tag + ": GDN state0 rel_l2 >= 1e-3 L" + std::to_string(li));

      const auto &a_s1 = act_st.recurrent.at(idx);
      const auto &r_s1 = ref_st.recurrent.at(idx);
      ++idx;
      require(a_s1.size() == r_s1.size() && !a_s1.empty(),
              ctx_tag + ": GDN state1 size mismatch L" + std::to_string(li));
      const std::size_t n_bf = a_s1.size() / sizeof(std::uint16_t);
      std::vector<float> ab(n_bf), rb(n_bf);
      for (std::size_t k = 0; k < n_bf; ++k) {
        std::uint16_t ua = 0, ur = 0;
        std::memcpy(&ua, a_s1.data() + k * 2U, 2U);
        std::memcpy(&ur, r_s1.data() + k * 2U, 2U);
        ab[k] = bf16_bits_to_f32(ua);
        rb[k] = bf16_bits_to_f32(ur);
      }
      require(compute_rel_l2(ab, rb) < 1e-3,
              ctx_tag + ": GDN state1 rel_l2 >= 1e-3 L" + std::to_string(li));
    }
    if (cfg.ple_embed_dim > 0) {
      // PLE conv_state ring: skip comparison of uncommitted tail slots >= pos,
      // check active lag entries (pos - lag) % ring.
      const auto &a_cv = act_st.recurrent.at(idx);
      const auto &r_cv = ref_st.recurrent.at(idx);
      ++idx;
      require(a_cv.size() == r_cv.size(),
              ctx_tag + ": PLE conv_state size mismatch L" +
                  std::to_string(li));
      const std::uint32_t taps = std::uint32_t(cfg.ple_conv_kernel_size);
      const std::uint32_t dil = std::uint32_t(cfg.ngram_size);
      const std::uint32_t ring = (taps - 1U) * dil + 32U;
      const std::size_t w_ple =
          std::size_t(cfg.hidden_size) * std::size_t(cfg.hc_count);
      if (pos > 0U && a_cv.size() == std::size_t(ring) * w_ple * 2U) {
        for (std::uint32_t tp = 1U; tp < taps; ++tp) {
          const std::uint32_t lag = tp * dil;
          if (pos < lag)
            continue;
          const std::size_t slot_r = std::size_t((pos - lag) % ring);
          std::vector<float> ap(w_ple), rp(w_ple);
          for (std::size_t c = 0; c < w_ple; ++c) {
            std::uint16_t ua = 0, ur = 0;
            std::memcpy(&ua, a_cv.data() + (slot_r * w_ple + c) * 2U, 2U);
            std::memcpy(&ur, r_cv.data() + (slot_r * w_ple + c) * 2U, 2U);
            ap[c] = bf16_bits_to_f32(ua);
            rp[c] = bf16_bits_to_f32(ur);
          }
          require(compute_rel_l2(ap, rp) < 1e-3,
                  ctx_tag + ": PLE conv_state lag mismatch L" +
                      std::to_string(li));
        }
      }
    }
    if (is_full && cfg.indexer_n_heads > 0) {
      const auto &a_pool = act_st.recurrent.at(idx);
      const auto &r_pool = ref_st.recurrent.at(idx);
      ++idx;
      require(a_pool.size() == r_pool.size(),
              ctx_tag + ": QSA index_pooled size mismatch L" +
                  std::to_string(li));
      if (!a_pool.empty()) {
        const std::size_t np = a_pool.size() / 2U;
        std::vector<float> ap(np), rp(np);
        for (std::size_t k = 0; k < np; ++k) {
          std::uint16_t ua = 0, ur = 0;
          std::memcpy(&ua, a_pool.data() + k * 2U, 2U);
          std::memcpy(&ur, r_pool.data() + k * 2U, 2U);
          ap[k] = bf16_bits_to_f32(ua);
          rp[k] = bf16_bits_to_f32(ur);
        }
        require(compute_rel_l2(ap, rp) < 1e-3,
                ctx_tag + ": QSA index_pooled rel_l2 >= 1e-3 L" +
                    std::to_string(li));
      }

      const auto &a_raw = act_st.recurrent.at(idx);
      const auto &r_raw = ref_st.recurrent.at(idx);
      ++idx;
      require(a_raw.size() == r_raw.size(),
              ctx_tag + ": QSA index_raw size mismatch L" + std::to_string(li));
      const std::uint32_t tail_rem =
          pos % std::uint32_t(cfg.indexer_compress_ratio);
      if (tail_rem > 0U && a_raw.size() >= 64U * std::size_t(idx_d) * 2U) {
        std::vector<float> ar, rr;
        for (std::uint32_t r = pos - tail_rem; r < pos; ++r) {
          const std::size_t ring_r = std::size_t(r % 64U);
          for (std::size_t c = 0; c < idx_d; ++c) {
            std::uint16_t ua = 0, ur = 0;
            std::memcpy(&ua, a_raw.data() + (ring_r * idx_d + c) * 2U, 2U);
            std::memcpy(&ur, r_raw.data() + (ring_r * idx_d + c) * 2U, 2U);
            ar.push_back(bf16_bits_to_f32(ua));
            rr.push_back(bf16_bits_to_f32(ur));
          }
        }
        require(compute_rel_l2(ar, rr) < 1e-3,
                ctx_tag + ": QSA index_raw tail rel_l2 >= 1e-3 L" +
                    std::to_string(li));
      }
    }
  }
  if (idx < act_st.recurrent.size()) {
    require(act_st.recurrent[idx] == ref_st.recurrent[idx],
            ctx_tag + ": PLE n-gram token history mismatch");
  }

  // Compare active BF16 KV cache rows [0..pos) across all mapped logical pages
  // when using BF16 KV storage.
  require(act_st.kv_pages.size() == ref_st.kv_pages.size(),
          ctx_tag + ": mapped KV page count mismatch");
  const auto act_kv = actual.read_kv_pages_blob(act_st.kv_pages);
  const auto ref_kv = oracle.read_kv_pages_blob(ref_st.kv_pages);
  require(act_kv.size() == ref_kv.size(),
          ctx_tag + ": KV pages blob size mismatch");
  const std::size_t full_layers = std::size_t(cfg.full_attention_layers());
  const std::size_t tok_elems =
      std::size_t(cfg.num_key_value_heads) * std::size_t(cfg.head_dim);
  const std::size_t bf16_page_all_layers =
      full_layers * 2U * 64U * tok_elems * sizeof(std::uint16_t);
  if (!act_st.kv_pages.empty() &&
      act_kv.size() == act_st.kv_pages.size() * bf16_page_all_layers) {
    const std::size_t plane_elems = 64U * tok_elems;
    std::vector<float> ak_vec, rk_vec;
    ak_vec.reserve(std::size_t(pos) * tok_elems * 2U);
    rk_vec.reserve(std::size_t(pos) * tok_elems * 2U);
    for (std::size_t pg = 0; pg < act_st.kv_pages.size(); ++pg) {
      const std::size_t valid_rows =
          std::min<std::size_t>(64U, std::size_t(pos) - pg * 64U);
      const std::size_t pg_base = pg * bf16_page_all_layers;
      for (std::size_t l = 0; l < full_layers * 2U; ++l) {
        const std::size_t l_off = pg_base + l * plane_elems * 2U;
        for (std::size_t e = 0; e < valid_rows * tok_elems; ++e) {
          std::uint16_t ua = 0, ur = 0;
          std::memcpy(&ua, act_kv.data() + l_off + e * 2U, 2U);
          std::memcpy(&ur, ref_kv.data() + l_off + e * 2U, 2U);
          ak_vec.push_back(bf16_bits_to_f32(ua));
          rk_vec.push_back(bf16_bits_to_f32(ur));
        }
      }
    }
    require(compute_rel_l2(ak_vec, rk_vec) < 1e-3,
            ctx_tag + ": active QSA KV cache rel_l2 >= 1e-3");
  }
}

void test_qwen4_heterogeneous_mixed_verify_ar_packed_batch(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries) {
  auto ctx = MetalContext::create();
  auto artifact = ArtifactModel::open(fixture_dir / "model.miv", true);
  auto cfg = load_qwen_model_config(fixture_dir / "source/config.json");
  reconcile_qwen_config_with_artifact(cfg, artifact);
  require(cfg.is_qwen4_exp, "expected qwen4_exp fixture");

  constexpr std::uint32_t kMaxCtx = 1024U;
  const auto catalog = build_qwen_layer_catalog(artifact, cfg, kMaxCtx);
  auto plan =
      plan_model_materialization(artifact, ctx, {.ple_residency = "resident"});
  auto weights = materialize_model(artifact, std::move(plan), ctx);

  const std::size_t w_hc =
      std::size_t(cfg.hidden_size) * std::size_t(cfg.hc_count);
  const std::uint32_t vocab = std::uint32_t(cfg.vocab_size);
  const GpuSamplingOptions greedy{
      .temperature = 0.0F,
      .top_k = 1U,
      .top_p = 1.0F,
      .seed = 2026ULL,
      .contract = SamplingContract::PositionCoupledV1,
  };

  // 1. Direct QwenForward::run_packed_batch heterogeneous equivalence across
  //    both BF16 and Affine4 KV:
  //    - [len=4 (verify), len=1 (single_token AR)] (T=5) + partial rollback
  //    - [len=1 (single_token AR), len=4 (verify)] (T=5) + partial rollback
  //    - [secondary len=4 (verify), primary len=1 (AR)] (primary r_off != 0) + abort
  //    - [len=4 (verify), len=2 (verify)] (T=6) + heterogeneous rollback
  for (const std::string_view kv_dt :
       {std::string_view("bf16"), std::string_view("affine4_g128")}) {
    auto make_slot = [&](QwenForward *shared_primary, bool spec,
                         std::uint32_t pool_pages = 0U) {
      return std::make_unique<QwenForward>(
          ctx, weights, catalog, cfg, kMaxCtx, libraries,
          std::span<const std::uint32_t>{}, false, spec, false, std::nullopt,
          true, /*enable_batch=*/true, std::nullopt,
          LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1,
          AttentionNumericPolicy::RowExactV1, false, kv_dt, shared_primary,
          false, pool_pages);
    };

    auto o0 = make_slot(nullptr, /*spec=*/true);
    auto o1 = make_slot(nullptr, /*spec=*/true);
    // Secondary has speculative=false in sub-round 1 to also prove a non-spec
    // AR slot batches cleanly alongside a speculative verify slot.
    auto primary = make_slot(nullptr, /*spec=*/true, 64U);
    auto secondary = make_slot(primary.get(), /*spec=*/true, 0U);

    // Prefill crossing 64-token KV page & QSA index_raw ring on slot 1.
    const auto pf0 = make_token_seq(301U, 42U, vocab);
    const auto pf1 = make_token_seq(302U, 75U, vocab);
    auto tok0 = o0->run(pf0, greedy).token;
    auto tok1 = o1->run(pf1, greedy).token;
    require(primary->run(pf0, greedy).token == tok0 &&
                secondary->run(pf1, greedy).token == tok1,
            "hetbatch prefill mismatch");

    // (1a) [slice0: len=4 (verify), slice1: len=1 (single_token AR)] (T=5)
    {
      auto v0 = make_token_seq(310U, 4U, vocab);
      v0[0] = tok0;
      const std::array<std::uint32_t, 1> ar1{tok1};

      (void)o0->verify(v0, greedy);
      const auto o1_res = o1->run(ar1, greedy);
      const auto o0_logits = o0->read_logits(4U);
      const auto o1_logits = o1->read_logits(1U);
      const auto o0_hc =
          read_bf16_floats(o0->trunk_hidden_buffer(), 4U * w_hc);
      const auto o1_hc = read_bf16_floats(o1->trunk_hidden_buffer(), w_hc);

      const std::array<PackedSlotSlice, 2> mixed_4_1{{
          {primary.get(), 0U, v0, greedy, /*verify=*/true},
          {secondary.get(), 1U, ar1, greedy, /*verify=*/false},
      }};
      (void)primary->run_packed_batch(mixed_4_1, true, true);

      require(compute_rel_l2(primary->read_logits(4U), o0_logits) < 1e-3,
              std::string(kv_dt) + ": [4(verify),1(AR)] slot0 logits mismatch");
      require(compute_rel_l2(secondary->read_logits(1U), o1_logits) < 1e-3,
              std::string(kv_dt) + ": [4(verify),1(AR)] slot1 logits mismatch");
      require(compute_rel_l2(
                  read_bf16_floats(secondary->batch_logits_buffer(), vocab),
                  o1_logits) < 1e-3,
              std::string(kv_dt) +
                  ": [4(verify),1(AR)] slot1 batch_logits_buffer mismatch");
      require(compute_rel_l2(
                  read_bf16_floats(primary->trunk_hidden_buffer(), 4U * w_hc),
                  o0_hc) < 1e-3,
              std::string(kv_dt) + ": [4(verify),1(AR)] slot0 hc_hidden");
      require(compute_rel_l2(
                  read_bf16_floats(secondary->trunk_hidden_buffer(), w_hc),
                  o1_hc) < 1e-3,
              std::string(kv_dt) + ": [4(verify),1(AR)] slot1 hc_hidden");

      // Partial MTP rejection on slot 0: accept 1 draft -> commit_prefix(2U).
      (void)o0->commit_prefix(2U);
      (void)primary->commit_prefix(2U);
      assert_qwen4_post_rollback_state_parity(
          *primary, *o0, cfg, std::string(kv_dt) + ":[4,1]:slot0");
      assert_qwen4_post_rollback_state_parity(
          *secondary, *o1, cfg, std::string(kv_dt) + ":[4,1]:slot1");
      tok0 = v0[1];
      tok1 = o1_res.token;
    }

    // (1b) Reversed [slice0: len=1 (single_token AR), slice1: len=4 (verify)] (T=5)
    {
      const std::array<std::uint32_t, 1> ar0{tok0};
      auto v1 = make_token_seq(320U, 4U, vocab);
      v1[0] = tok1;

      const auto o0_res = o0->run(ar0, greedy);
      (void)o1->verify(v1, greedy);
      const auto o0_logits = o0->read_logits(1U);
      const auto o1_logits = o1->read_logits(4U);

      const std::array<PackedSlotSlice, 2> mixed_1_4{{
          {primary.get(), 0U, ar0, greedy, /*verify=*/false},
          {secondary.get(), 1U, v1, greedy, /*verify=*/true},
      }};
      (void)primary->run_packed_batch(mixed_1_4, true, true);

      require(compute_rel_l2(primary->read_logits(1U), o0_logits) < 1e-3,
              std::string(kv_dt) + ": [1(AR),4(verify)] slot0 logits mismatch");
      require(compute_rel_l2(
                  read_bf16_floats(primary->batch_logits_buffer(), vocab),
                  o0_logits) < 1e-3,
              std::string(kv_dt) +
                  ": [1(AR),4(verify)] primary batch_logits_buffer mismatch");
      require(compute_rel_l2(secondary->read_logits(4U), o1_logits) < 1e-3,
              std::string(kv_dt) + ": [1(AR),4(verify)] slot1 logits mismatch");

      // Partial MTP rejection on slot 1: commit_prefix(3U).
      (void)o1->commit_prefix(3U);
      (void)secondary->commit_prefix(3U);
      assert_qwen4_post_rollback_state_parity(
          *primary, *o0, cfg, std::string(kv_dt) + ":[1,4]:slot0");
      assert_qwen4_post_rollback_state_parity(
          *secondary, *o1, cfg, std::string(kv_dt) + ":[1,4]:slot1");
      tok0 = o0_res.token;
      tok1 = v1[2];
    }

    // (1c) Permuted slice order [secondary: len=4 (verify), primary: len=1 (AR)]
    //      so primary sits at r_off = 4 != 0 + full verify abort rollback.
    {
      const std::array<std::uint32_t, 1> ar0{tok0};
      auto v1 = make_token_seq(330U, 4U, vocab);
      v1[0] = tok1;

      const auto o0_res = o0->run(ar0, greedy);
      (void)o1->verify(v1, greedy);
      const auto o0_logits = o0->read_logits(1U);
      const auto o1_logits = o1->read_logits(4U);

      const std::array<PackedSlotSlice, 2> mixed_perm{{
          {secondary.get(), 1U, v1, greedy, /*verify=*/true},
          {primary.get(), 0U, ar0, greedy, /*verify=*/false},
      }};
      (void)primary->run_packed_batch(mixed_perm, true, true);

      require(compute_rel_l2(secondary->read_logits(4U), o1_logits) < 1e-3,
              std::string(kv_dt) + ": perm [4(sec),1(pri)] sec logits");
      require(compute_rel_l2(primary->read_logits(1U), o0_logits) < 1e-3,
              std::string(kv_dt) + ": perm [4(sec),1(pri)] pri logits");
      require(compute_rel_l2(
                  read_bf16_floats(primary->batch_logits_buffer(), vocab),
                  o0_logits) < 1e-3,
              std::string(kv_dt) +
                  ": perm [4(sec),1(pri)] pri batch_logits_buffer");

      o1->abort_verify();
      secondary->abort_verify();
      assert_qwen4_post_rollback_state_parity(
          *primary, *o0, cfg, std::string(kv_dt) + ":perm:slot0");
      assert_qwen4_post_rollback_state_parity(
          *secondary, *o1, cfg, std::string(kv_dt) + ":perm:slot1");
      tok0 = o0_res.token;
    }

    // (1d) Heterogeneous Verify [len=4 (verify), len=2 (verify)] (T=6) +
    //      heterogeneous partial rollback {commit_prefix(2), commit_prefix(1)}
    //      + follow-up solo decode parity.
    {
      auto v0 = make_token_seq(340U, 4U, vocab);
      auto v1 = make_token_seq(341U, 2U, vocab);
      v0[0] = tok0;
      v1[0] = tok1;

      (void)o0->verify(v0, greedy);
      (void)o1->verify(v1, greedy);
      const auto o0_logits = o0->read_logits(4U);
      const auto o1_logits = o1->read_logits(2U);

      const std::array<PackedSlotSlice, 2> het_vf{{
          {primary.get(), 0U, v0, greedy, /*verify=*/true},
          {secondary.get(), 1U, v1, greedy, /*verify=*/true},
      }};
      (void)primary->run_packed_batch(het_vf, true, true);

      require(compute_rel_l2(primary->read_logits(4U), o0_logits) < 1e-3,
              std::string(kv_dt) + ": [4(verify),2(verify)] slot0 logits");
      require(compute_rel_l2(secondary->read_logits(2U), o1_logits) < 1e-3,
              std::string(kv_dt) + ": [4(verify),2(verify)] slot1 logits");

      (void)o0->commit_prefix(2U);
      (void)primary->commit_prefix(2U);
      (void)o1->commit_prefix(1U);
      (void)secondary->commit_prefix(1U);
      assert_qwen4_post_rollback_state_parity(
          *primary, *o0, cfg, std::string(kv_dt) + ":[4,2]:slot0");
      assert_qwen4_post_rollback_state_parity(
          *secondary, *o1, cfg, std::string(kv_dt) + ":[4,2]:slot1");

      const std::array<std::uint32_t, 1> fin0{v0[1]};
      const std::array<std::uint32_t, 1> fin1{v1[0]};
      const auto o0_fin = o0->run(fin0, greedy);
      const auto o1_fin = o1->run(fin1, greedy);
      const auto p0_fin = primary->run(fin0, greedy);
      const auto p1_fin = secondary->run(fin1, greedy);
      require(p0_fin.token == o0_fin.token && p1_fin.token == o1_fin.token &&
                  compute_rel_l2(primary->read_logits(1U),
                                 o0->read_logits(1U)) < 1e-3 &&
                  compute_rel_l2(secondary->read_logits(1U),
                                 o1->read_logits(1U)) < 1e-3,
              std::string(kv_dt) + ": post-[4,2] solo decode diverged");
    }
  }

  // 2a. NativeBackend B=2 PositionCoupledV1 staggered MTP heterogeneous widths
  //     (exact token parity vs B=1 serial Engine + packed_mixed_batch_calls > 0).
  {
    SubmitRequest req0 = make_request(441U, 48U, 24);
    req0.prompt_lookup = PromptLookupMode::Off;
    SubmitRequest req1 = make_request(442U, 48U, 12);
    req1.prompt_lookup = PromptLookupMode::Off;

    auto serial_opts =
        make_options(fixture_dir, libraries, 1, /*use_mtp=*/true, "resident");
    auto serial = Engine::create(serial_opts);
    const auto id0 = serial->submit(req0);
    const auto oracle0 = collect(*serial, {id0}).at(id0).tokens;
    const auto id1 = serial->submit(req1);
    const auto oracle1 = collect(*serial, {id1}).at(id1).tokens;
    serial->shutdown();

    auto b2_opts =
        make_options(fixture_dir, libraries, 2, /*use_mtp=*/true, "resident");
    detail::NativeBackend backend(b2_opts);
    backend.bind_owner(std::this_thread::get_id());
    const bool batch_on = backend.batch_enabled();

    std::vector<std::int32_t> out0, out1;
    auto c0 = std::make_shared<std::atomic<bool>>(false);
    auto c1 = std::make_shared<std::atomic<bool>>(false);
    auto t0 = backend.start(req0, c0, [&](std::vector<std::int32_t> v) {
      out0.insert(out0.end(), v.begin(), v.end());
    });
    for (int it = 0; it < 6 && out0.size() < 8U; ++it) {
      std::vector<detail::BackendTask *> one{t0.get()};
      (void)backend.advance_batch(one);
    }
    auto t1 = backend.start(req1, c1, [&](std::vector<std::int32_t> v) {
      out1.insert(out1.end(), v.begin(), v.end());
    });
    bool d0 = false, d1 = false;
    for (int it = 0; it < 128 && (!d0 || !d1); ++it) {
      std::vector<detail::BackendTask *> active;
      if (!d0)
        active.push_back(t0.get());
      if (!d1)
        active.push_back(t1.get());
      auto res = backend.advance_batch(active);
      std::size_t cur = 0;
      if (!d0) {
        if (res[cur].has_value()) {
          require(res[cur]->kind == EventKind::finished,
                  "B=2 staggered slot0 failed: " + res[cur]->error);
          d0 = true;
          t0.reset();
        }
        ++cur;
      }
      if (!d1) {
        if (res[cur].has_value()) {
          require(res[cur]->kind == EventKind::finished,
                  "B=2 staggered slot1 failed: " + res[cur]->error);
          d1 = true;
          t1.reset();
        }
      }
    }
    require(d0 && d1, "B=2 staggered tasks did not finish");
    require(out0 == oracle0 && out1 == oracle1,
            "B=2 staggered heterogeneous MTP tokens diverged from oracle");
    StatsReport st{};
    backend.populate_stats(st);
    if (batch_on) {
      require(st.packed_batch_calls > 0U &&
                  st.packed_mixed_batch_calls > 0U &&
                  st.packed_mixed_batch_tokens > 0U,
              "expected packed_mixed_batch_calls > 0 on staggered B=2 MTP");
      require(st.packed_mtp_classifier_calls == 0U, "two MTP slots are not classifier AR");
    }
  }

  // 2b. NativeBackend B=2 end-to-end mixed MTP Verify (len>1) + Single-Token AR
  //     (len=1 sidecar StructuredClassifier) in the same Packed CB across both
  //     slot orders ([Slot0=MTP, Slot1=AR] and [Slot0=AR, Slot1=MTP]), proving
  //     exact token parity vs serial B=1 Engine, packed_mixed_batch_calls > 0,
  //     batched_verify_rounds > 0, and batched_ar_steps > 0.
  {
    SubmitRequest req_ar = make_request(445U, 48U, 14);
    req_ar.stream_role = SessionStreamRole::StructuredClassifier;
    req_ar.prompt_lookup = PromptLookupMode::Off;
    SubmitRequest req_mtp = make_request(446U, 48U, 14);
    req_mtp.prompt_lookup = PromptLookupMode::Off;

    auto serial_opts =
        make_options(fixture_dir, libraries, 1, /*use_mtp=*/true, "resident");
    auto serial = Engine::create(serial_opts);
    const auto id_s0 = serial->submit(req_mtp);
    const auto oracle_mtp = collect(*serial, {id_s0}).at(id_s0).tokens;
    const auto id_s1 = serial->submit(req_ar);
    const auto oracle_ar = collect(*serial, {id_s1}).at(id_s1).tokens;
    serial->shutdown();

    for (const bool ar_on_slot1 : {true, false}) {
      auto b2_opts =
          make_options(fixture_dir, libraries, 2, /*use_mtp=*/true, "resident");
      detail::NativeBackend backend(b2_opts);
      backend.bind_owner(std::this_thread::get_id());
      const bool batch_on = backend.batch_enabled();

      std::vector<std::int32_t> out_mtp, out_ar;
      auto c_mtp = std::make_shared<std::atomic<bool>>(false);
      auto c_ar = std::make_shared<std::atomic<bool>>(false);
      std::unique_ptr<detail::BackendTask> t_mtp, t_ar;

      if (ar_on_slot1) {
        // StructuredClassifier Slot-0 protection naturally routes req_ar to
        // slot 1 and MainInteractive req_mtp to slot 0 ([Slot0=MTP, Slot1=AR]).
        t_mtp = backend.start(req_mtp, c_mtp, [&](std::vector<std::int32_t> v) {
          out_mtp.insert(out_mtp.end(), v.begin(), v.end());
        });
        t_ar = backend.start(req_ar, c_ar, [&](std::vector<std::int32_t> v) {
          out_ar.insert(out_ar.end(), v.begin(), v.end());
        });
      } else {
        // Hold slot 1 while starting req_ar so req_ar claims slot 0, then free
        // slot 1 for req_mtp ([Slot0=AR, Slot1=MTP]).
        auto c_hold0 = std::make_shared<std::atomic<bool>>(false);
        auto c_hold1 = std::make_shared<std::atomic<bool>>(false);
        auto h0 = backend.start(make_request(497U, 16U, 1), c_hold0,
                                [](std::vector<std::int32_t>) {});
        auto h1 = backend.start(make_request(498U, 16U, 1), c_hold1,
                                [](std::vector<std::int32_t>) {});
        c_hold0->store(true, std::memory_order_release);
        std::vector<detail::BackendTask *> hv0{h0.get()};
        (void)backend.advance_batch(hv0);
        h0.reset();
        t_ar = backend.start(req_ar, c_ar, [&](std::vector<std::int32_t> v) {
          out_ar.insert(out_ar.end(), v.begin(), v.end());
        });
        c_hold1->store(true, std::memory_order_release);
        std::vector<detail::BackendTask *> hv1{h1.get()};
        (void)backend.advance_batch(hv1);
        h1.reset();
        t_mtp = backend.start(req_mtp, c_mtp, [&](std::vector<std::int32_t> v) {
          out_mtp.insert(out_mtp.end(), v.begin(), v.end());
        });
      }

      bool d_mtp = false, d_ar = false;
      for (int it = 0; it < 128 && (!d_mtp || !d_ar); ++it) {
        std::vector<detail::BackendTask *> active;
        if (!d_mtp)
          active.push_back(t_mtp.get());
        if (!d_ar)
          active.push_back(t_ar.get());
        auto res = backend.advance_batch(active);
        std::size_t cur = 0;
        if (!d_mtp) {
          if (res[cur].has_value()) {
            require(res[cur]->kind == EventKind::finished,
                    "B=2 mixed MTP task failed: " + res[cur]->error);
            d_mtp = true;
            t_mtp.reset();
          }
          ++cur;
        }
        if (!d_ar) {
          if (res[cur].has_value()) {
            require(res[cur]->kind == EventKind::finished,
                    "B=2 mixed AR task failed: " + res[cur]->error);
            d_ar = true;
            t_ar.reset();
          }
        }
      }
      require(d_mtp && d_ar, "B=2 mixed MTP+AR tasks did not finish");
      require(out_mtp == oracle_mtp,
              "B=2 mixed packed MTP tokens diverged from oracle (ar_on_slot1=" +
                  std::to_string(ar_on_slot1) + ")");
      require(out_ar == oracle_ar,
              "B=2 mixed packed AR tokens diverged from oracle (ar_on_slot1=" +
                  std::to_string(ar_on_slot1) + ")");

      StatsReport st{};
      backend.populate_stats(st);
      if (batch_on) {
        require(st.packed_batch_calls > 0U &&
                    st.packed_mixed_batch_calls > 0U &&
                    st.packed_mixed_batch_tokens > 0U,
                "expected packed_mixed_batch_calls > 0 on B=2 MTP + T=1 AR");
        require(st.packed_mtp_classifier_calls > 0U, "missing verified classifier AR batch");
        require(st.batched_verify_rounds > 0U && st.batched_ar_steps > 0U,
                "expected both batched_verify_rounds > 0 and batched_ar_steps > 0");
      }
    }
  }
}

void test_dual_inproc_engine_memory_budget(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries) {
  auto ctx = MetalContext::create();
  auto opts1 =
      make_options(fixture_dir, libraries, 1, /*use_mtp=*/false, "resident");
  auto eng1 = Engine::create(opts1);

  // Hold a live in-process Metal allocation larger than opts2.memory_budget_bytes
  // to replicate loading a 2nd inproc model after a large peer (e.g. Flash-Next
  // 109 GiB resident while MultiModelHost passes remaining ~105 GiB budget).
  constexpr std::uint64_t kPeerHoldBytes = 256ULL << 20;
  constexpr std::uint64_t kSecondModelBudgetBytes = 192ULL << 20;
  auto peer_hold = ctx.make_private_buffer(kPeerHoldBytes);
  require(ctx.current_allocated_bytes() >= kPeerHoldBytes,
          "expected Metal peer allocation to contribute to current_allocated_bytes");

  auto opts2 =
      make_options(fixture_dir, libraries, 1, /*use_mtp=*/false, "resident");
  opts2.memory_budget_bytes = kSecondModelBudgetBytes;
  auto eng2 = Engine::create(opts2);

  const auto req = make_request(777U, 16U, 4);
  const auto id2 = eng2->submit(req);
  const auto res2 = collect(*eng2, {id2}).at(id2);
  require(res2.terminal == EventKind::finished && !res2.tokens.empty(),
          "dual-inproc 2nd engine generation failed: " + res2.error);

  // A per-model cap smaller than the model's own requirement must still fail.
  auto opts_tiny =
      make_options(fixture_dir, libraries, 1, /*use_mtp=*/false, "resident");
  opts_tiny.memory_budget_bytes = 1ULL << 20;
  bool threw_budget = false;
  try {
    auto eng_fail = Engine::create(opts_tiny);
    eng_fail->shutdown();
  } catch (const std::exception &e) {
    threw_budget =
        std::string(e.what()).find("working-set budget") != std::string::npos;
  }
  require(threw_budget,
          "expected tiny per-model memory_budget_bytes to be rejected");

  eng2->shutdown();
  eng1->shutdown();
}

void test_qwen4_dflash2_hc_stream_mean_single_and_packed(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries) {
  auto ctx = MetalContext::create();
  auto artifact = ArtifactModel::open(fixture_dir / "model.miv", true);
  auto cfg = load_qwen_model_config(fixture_dir / "source/config.json");
  reconcile_qwen_config_with_artifact(cfg, artifact);
  require(cfg.is_qwen4_exp && cfg.hc_count == 4,
          "expected 4-stream HC qwen4_exp fixture");

  constexpr std::uint32_t kMaxCtx = 256U;
  auto catalog = build_qwen_layer_catalog(artifact, cfg, kMaxCtx);
  auto plan =
      plan_model_materialization(artifact, ctx, {.ple_residency = "resident"});
  auto weights = materialize_model(artifact, std::move(plan), ctx);

  const std::uint32_t l_last = std::uint32_t(cfg.num_hidden_layers - 1);
  const std::array<std::uint32_t, 2> taps{0U, l_last};
  const std::size_t feat_w = taps.size() * std::size_t(cfg.hidden_size);

  // Two reference single-slot programs vs B=2 packed primary + secondary slots.
  QwenForward ref0(ctx, weights, catalog, cfg, kMaxCtx, libraries, taps, false,
                   /*speculative=*/true, false, {}, false, false, {},
                   LinearNumericPolicy::RowExactPortableV1,
                   SamplingContract::PositionCoupledV1,
                   AttentionNumericPolicy::RowExactV1,
                   /*inspect_tensors_workspace=*/true);
  QwenForward ref1(ctx, weights, catalog, cfg, kMaxCtx, libraries, taps, false,
                   /*speculative=*/true, false, {}, false, false, {},
                   LinearNumericPolicy::RowExactPortableV1,
                   SamplingContract::PositionCoupledV1,
                   AttentionNumericPolicy::RowExactV1,
                   /*inspect_tensors_workspace=*/true);
  QwenForward p0(ctx, weights, catalog, cfg, kMaxCtx, libraries, taps, false,
                 /*speculative=*/true, false, {}, false, /*enable_batch=*/true,
                 {}, LinearNumericPolicy::RowExactPortableV1,
                 SamplingContract::PositionCoupledV1,
                 AttentionNumericPolicy::RowExactV1, false, "bf16", nullptr,
                 false, 16U);
  QwenForward p1(ctx, weights, catalog, cfg, kMaxCtx, libraries, taps, false,
                 /*speculative=*/true, false, {}, false, /*enable_batch=*/true,
                 {}, LinearNumericPolicy::RowExactPortableV1,
                 SamplingContract::PositionCoupledV1,
                 AttentionNumericPolicy::RowExactV1, false, "bf16", &p0, false,
                 0U);

  const GpuSamplingOptions greedy{
      .temperature = 0.0F,
      .top_k = 1,
      .top_p = 1.0F,
      .seed = 2026ULL,
      .contract = SamplingContract::PositionCoupledV1,
  };
  const std::array<std::uint32_t, 4> pre0{3U, 11U, 19U, 27U};
  const std::array<std::uint32_t, 3> pre1{5U, 13U, 23U};
  const auto r_pre0 = ref0.run(pre0, greedy, /*inspect_tensors=*/true, true);
  const auto r_pre1 = ref1.run(pre1, greedy, /*inspect_tensors=*/true, true);
  static_cast<void>(p0.run(pre0, greedy));
  static_cast<void>(p1.run(pre1, greedy));
  require(r_pre0.layer_features.size() == pre0.size() * feat_w &&
              r_pre1.layer_features.size() == pre1.size() * feat_w,
          "Qwen4 DFlash2 prefill feature shape mismatch");

  // Packed B=2 AR step: both slots must append exact 4-stream HC mean into feature_history.
  const std::array<std::uint32_t, 1> ar0{31U};
  const std::array<std::uint32_t, 1> ar1{41U};
  static_cast<void>(ref0.run(ar0, greedy));
  static_cast<void>(ref1.run(ar1, greedy));
  const std::array<PackedSlotSlice, 2> ar_slices{{
      {&p0, 0U, ar0, greedy, /*verify=*/false},
      {&p1, 1U, ar1, greedy, /*verify=*/false},
  }};
  static_cast<void>(p0.run_packed_batch(ar_slices, true, false));

  // Packed B=2 Verify step (widths 4 and 3) + partial commit (3 and 2):
  // sp.features scatter -> commit_prefix -> sp.feature_history must match single-slot!
  const std::array<std::uint32_t, 4> ver0{43U, 47U, 53U, 59U};
  const std::array<std::uint32_t, 3> ver1{61U, 67U, 71U};
  static_cast<void>(ref0.verify(ver0, greedy));
  static_cast<void>(ref0.commit_prefix(3U));
  static_cast<void>(ref1.verify(ver1, greedy));
  static_cast<void>(ref1.commit_prefix(2U));

  const std::array<PackedSlotSlice, 2> ver_slices{{
      {&p0, 0U, ver0, greedy, /*verify=*/true},
      {&p1, 1U, ver1, greedy, /*verify=*/true},
  }};
  static_cast<void>(p0.run_packed_batch(ver_slices, true, false));
  static_cast<void>(p0.commit_prefix(3U));
  static_cast<void>(p1.commit_prefix(2U));

  const std::size_t bytes0 = std::size_t(ref0.position()) * feat_w * 2U;
  const std::size_t bytes1 = std::size_t(ref1.position()) * feat_w * 2U;
  const auto h_ref0 = ref0.feature_history().read(0, bytes0);
  const auto h_got0 = p0.feature_history().read(0, bytes0);
  const auto h_ref1 = ref1.feature_history().read(0, bytes1);
  const auto h_got1 = p1.feature_history().read(0, bytes1);
  require(h_ref0 == h_got0,
          "Qwen4 packed slot 0 DFlash2 feature_history diverged from single-slot");
  require(h_ref1 == h_got1,
          "Qwen4 packed slot 1 DFlash2 feature_history diverged from single-slot");

  // Verify the last committed token's tap for `l_last` equals the 0-ULP 4-stream mean
  // of `trunk_hidden_buffer()` (`hc_hidden` [1, 4, H]).
  const std::array<std::uint32_t, 1> probe_tok{73U};
  const auto probe_res =
      ref0.run(probe_tok, greedy, /*inspect_tensors=*/true, true);
  const auto hc_raw =
      ref0.trunk_hidden_buffer().read(0, std::size_t(4 * cfg.hidden_size * 2));
  const auto *hc_u16 = reinterpret_cast<const std::uint16_t *>(hc_raw.data());
  auto bf16_f32 = [](std::uint16_t u) {
    const std::uint32_t bits = std::uint32_t(u) << 16U;
    float f = 0.0F;
    std::memcpy(&f, &bits, 4);
    return f;
  };
  auto f32_bf16 = [](float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(u >> 16U);
  };
  const std::size_t h = std::size_t(cfg.hidden_size);
  for (std::size_t c = 0; c < h; ++c) {
    const float s0 = bf16_f32(hc_u16[c]);
    const float s1 = bf16_f32(hc_u16[h + c]);
    const float s2 = bf16_f32(hc_u16[2 * h + c]);
    const float s3 = bf16_f32(hc_u16[3 * h + c]);
    const float exp_f = bf16_f32(f32_bf16((((s0 + s1) + s2) + s3) * 0.25F));
    const float got_f = probe_res.layer_features.at(h + c);
    require(got_f == exp_f,
            "Qwen4 final-layer tap did not equal 0-ULP 4-stream HC mean");
  }

  // Verify explicit PostPleAttnHcReadLPlus1 (Qwen4-35B-A3B SpecForge route)
  // single-slot == packed-batch feature_history parity as well!
  {
    QwenPrefillOptions tap_l1_opts{};
    tap_l1_opts.dflash2_qwen4_tap_mode =
        static_cast<std::uint8_t>(Qwen4DFlash2TapMode::PostPleAttnHcReadLPlus1);
    auto make_l1_slot = [&](QwenForward *shared_primary) {
      return QwenForward(ctx, weights, catalog, cfg, kMaxCtx, libraries, taps,
                         /*inspect_routes=*/false, /*speculative=*/true,
                         /*m4_short_routes=*/false, std::nullopt, true,
                         /*enable_batch=*/true, std::nullopt,
                         LinearNumericPolicy::RowExactPortableV1,
                         SamplingContract::PositionCoupledV1,
                         AttentionNumericPolicy::RowExactV1, false, "bf16",
                         shared_primary, false, 0U, nullptr, nullptr,
                         tap_l1_opts);
    };
    auto r0 = make_l1_slot(nullptr);
    auto r1 = make_l1_slot(nullptr);
    auto q0 = make_l1_slot(nullptr);
    auto q1 = make_l1_slot(&q0);
    static_cast<void>(r0.run(pre0, greedy));
    static_cast<void>(r1.run(pre1, greedy));
    static_cast<void>(q0.run(pre0, greedy));
    static_cast<void>(q1.run(pre1, greedy));
    static_cast<void>(r0.run(ar0, greedy));
    static_cast<void>(r1.run(ar1, greedy));
    const std::array<PackedSlotSlice, 2> l1_ar{{
        {&q0, 0U, ar0, greedy, /*verify=*/false},
        {&q1, 1U, ar1, greedy, /*verify=*/false},
    }};
    static_cast<void>(q0.run_packed_batch(l1_ar, true, false));
    static_cast<void>(r0.verify(ver0, greedy));
    static_cast<void>(r0.commit_prefix(3U));
    static_cast<void>(r1.verify(ver1, greedy));
    static_cast<void>(r1.commit_prefix(2U));
    const std::array<PackedSlotSlice, 2> l1_ver{{
        {&q0, 0U, ver0, greedy, /*verify=*/true},
        {&q1, 1U, ver1, greedy, /*verify=*/true},
    }};
    static_cast<void>(q0.run_packed_batch(l1_ver, true, false));
    static_cast<void>(q0.commit_prefix(3U));
    static_cast<void>(q1.commit_prefix(2U));
    require(r0.feature_history().read(0, bytes0) ==
                q0.feature_history().read(0, bytes0),
            "Qwen4 L+1 post-PLE packed slot 0 DFlash2 feature_history diverged");
    require(r1.feature_history().read(0, bytes1) ==
                q1.feature_history().read(0, bytes1),
            "Qwen4 L+1 post-PLE packed slot 1 DFlash2 feature_history diverged");
    require(r0.feature_history().read(0, bytes0) != h_ref0,
            "Qwen4 L+1 post-PLE tap unexpectedly identical to 4-stream HC mean");
  }

  // End-to-end Engine / NativeBackend check on Qwen4 (`model.miv` has embedded MTP)
  // with `SpeculativeBackend::dflash2` (`fixture_dir / "dflash2"`):
  //   1) Embedded MTP weights are NOT materialized (verify via plan & stats);
  //   2) B=1 and B=2 DFlash2 + TargetGpuVerifier produce exact greedy token parity!
  const auto dflash_dir = fixture_dir / "dflash2";
  if (std::filesystem::is_directory(dflash_dir)) {
    const auto plan_text_only = plan_model_materialization(
        artifact, ctx,
        {.components = {ModelComponent::text}, .ple_residency = "resident"});
    const auto plan_with_mtp = plan_model_materialization(
        artifact, ctx,
        {.components = {ModelComponent::text, ModelComponent::mtp},
         .ple_residency = "resident"});
    require(plan_with_mtp.upload_bytes > plan_text_only.upload_bytes,
            "expected fixture model.miv to embed ModelComponent::mtp");

    SubmitRequest rq0 = make_request(881U, 32U, 16);
    rq0.prompt_lookup = PromptLookupMode::Off;
    SubmitRequest rq1 = make_request(882U, 28U, 16);
    rq1.prompt_lookup = PromptLookupMode::Off;

    auto base_opts =
        make_options(fixture_dir, libraries, 1, /*use_mtp=*/false, "resident");
    auto base_eng = Engine::create(base_opts);
    const auto b_id0 = base_eng->submit(rq0);
    const auto b_tok0 = collect(*base_eng, {b_id0}).at(b_id0).tokens;
    const auto b_id1 = base_eng->submit(rq1);
    const auto b_tok1 = collect(*base_eng, {b_id1}).at(b_id1).tokens;
    base_eng->shutdown();

    for (const int conc : {1, 2}) {
      auto df_opts = make_options(fixture_dir, libraries, conc,
                                  /*use_mtp=*/false, "resident");
      df_opts.speculative.backend = SpeculativeBackend::dflash2;
      df_opts.speculative.draft_tokens = 4;
      df_opts.draft_dir = dflash_dir.string();
      auto df_eng = Engine::create(df_opts);
      const auto id0 = df_eng->submit(rq0);
      const auto id1 = df_eng->submit(rq1);
      const auto res = collect(*df_eng, {id0, id1});
      require(res.at(id0).terminal == EventKind::finished &&
                  res.at(id1).terminal == EventKind::finished,
              "Qwen4+DFlash2 generation failed");
      require(res.at(id0).tokens == b_tok0 && res.at(id1).tokens == b_tok1,
              "Qwen4+DFlash2 tokens diverged from greedy oracle at B=" +
                  std::to_string(conc));
      const auto st = df_eng->stats();
      require(st.speculative_backend == "dflash2" && st.spec_rounds > 0U &&
                  st.spec_proposal_tokens > 0U &&
                  st.spec_target_verify_calls > 0U,
              "Qwen4+DFlash2 telemetry did not record active DFlash2 rounds");
      df_eng->shutdown();
    }
  }

  // Exact `Qwen3.8-Flash-Next-DFlash2` geometry (`h=2560, inter=7680,
  // q_heads=32, kv_heads=8, head_dim=128 -> q_width=4096 > h,
  // target_layer_ids=[5,15,25,35,45] -> feature_dim=12800, conv_group=16,
  // selector_rank=256, sliding_window=2048`) GPU execution check.
  const auto dflash_2560_dir = fixture_dir / "dflash2_2560";
  if (std::filesystem::is_directory(dflash_2560_dir)) {
    auto df_art = ArtifactModel::open(dflash_2560_dir / "model.miv", true);
    auto df_cfg = load_dflash2_model_config(dflash_2560_dir / "config.json");
    require(df_cfg.hidden_size == 2560U && df_cfg.intermediate_size == 7680U &&
                df_cfg.query_heads == 32U && df_cfg.key_value_heads == 8U &&
                df_cfg.head_dim == 128U &&
                df_cfg.target_layer_ids.size() == 5U &&
                df_cfg.sliding_window == 2048U,
            "unexpected dflash2_2560 config geometry");
    static_cast<void>(validate_dflash2_artifact(df_art, df_cfg, false));
    auto df_w = materialize_model(
        df_art,
        plan_model_materialization(
            df_art, ctx, {.components = {ModelComponent::speculative}}),
        ctx);

    const std::uint64_t v2560 = df_cfg.vocabulary_size;
    const std::uint64_t h2560 = df_cfg.hidden_size;
    const std::uint64_t eh_bytes = v2560 * h2560 * 2ULL;
    auto emb_buf = ctx.make_buffer(eh_bytes);
    std::vector<std::uint16_t> eh_init(v2560 * h2560);
    for (std::size_t i = 0; i < eh_init.size(); ++i) {
      const float val =
          0.02F * std::sin(float((i * 131U + 17U) % 1024U) * 0.01F);
      eh_init[i] = f32_bf16(val);
    }
    emb_buf.write(std::as_bytes(std::span<const std::uint16_t>(eh_init)));
    MaterializedWeightView emb_view{
        .object_id = 900001U,
        .component = ModelComponent::text,
        .name = "model.language_model.embed_tokens.weight",
        .format = "direct_bf16_v1",
        .layout = "row_major",
        .parent_shape = {v2560, h2560},
        .padded_k = h2560,
        .row_start = 0,
        .row_count = v2560,
        .in_features = h2560,
        .planes = {MaterializedPlaneView{
            .kind = "data",
            .buffer = &emb_buf,
            .segment_index = 0,
            .offset = 0,
            .bytes = eh_bytes,
            .row_stride = h2560 * 2ULL,
        }},
    };
    MaterializedWeightView head_view = emb_view;
    head_view.object_id = 900002U;
    head_view.name = "lm_head.weight";

    constexpr std::uint32_t kCtx2560 = 128U;
    const std::uint64_t feat_bytes =
        std::uint64_t(kCtx2560) * 5ULL * h2560 * 2ULL;
    auto feat_buf = ctx.make_buffer(feat_bytes);
    std::vector<std::uint16_t> feat_init(std::size_t(feat_bytes / 2ULL));
    for (std::size_t i = 0; i < feat_init.size(); ++i) {
      feat_init[i] = f32_bf16(0.03F * std::cos(float(i % 509U) * 0.02F));
    }
    feat_buf.write(std::as_bytes(std::span<const std::uint16_t>(feat_init)));

    DFlashForward df2560(ctx, df_w, df_cfg, kCtx2560, emb_view, head_view,
                         feat_buf, libraries, false,
                         LinearNumericPolicy::RowExactPortableV1,
                         SamplingContract::PositionCoupledV1);
    const SamplingCouplingKey skey{
        .seed = 42ULL,
        .purpose = target_sampling_purpose,
        .temperature = 0.0F,
        .contract = SamplingContract::PositionCoupledV1,
    };
    for (const std::uint32_t ctok : {1U, 33U}) {
      df2560.reset();
      const auto r_dir = df2560.propose(7U, ctok, 7U, skey, /*use_icb=*/false,
                                        /*inspect_tensors=*/true);
      df2560.reset();
      const auto r_icb = df2560.propose(7U, ctok, 7U, skey, /*use_icb=*/true,
                                        /*inspect_tensors=*/true);
      require(r_dir.gpu_selector && r_icb.gpu_selector,
              "Qwen3.8-Flash-Next-DFlash2 2560 GPU selector inactive");
      require(r_dir.selection.tokens.size() == 7U &&
                  r_dir.selection.tokens == r_icb.selection.tokens &&
                  r_dir.hidden == r_icb.hidden && r_dir.logits == r_icb.logits,
              "Qwen3.8-Flash-Next-DFlash2 2560 direct vs ICB mismatch");
      for (const float x : r_dir.hidden) {
        require(std::isfinite(x),
                "non-finite hidden in Qwen3.8-Flash-Next-DFlash2 2560 forward");
      }
      for (const float x : r_dir.logits) {
        require(std::isfinite(x),
                "non-finite logits in Qwen3.8-Flash-Next-DFlash2 2560 forward");
      }
    }
  }
}

void test_stage8_wi1_cold_fair_prefill_queue(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries) {
  struct ScopedEnvGuard {
    std::string key;
    std::string prev;
    bool had_prev = false;
    ScopedEnvGuard(const char *k, const char *v) : key(k) {
      if (const char *old = std::getenv(k)) {
        had_prev = true;
        prev = old;
      }
      if (v) {
        setenv(k, v, 1);
      } else {
        unsetenv(k);
      }
    }
    ~ScopedEnvGuard() {
      if (had_prev) {
        setenv(key.c_str(), prev.c_str(), 1);
      } else {
        unsetenv(key.c_str());
      }
    }
  };

  // Multi-chunk cold prompts (384 tok > 256 chunk cap) across 4 equal slots.
  std::vector<SubmitRequest> reqs = {
      make_request(801U, 384U, 6),
      make_request(802U, 384U, 6),
      make_request(803U, 384U, 6),
      make_request(804U, 384U, 6),
  };

  auto serial_opts =
      make_options(fixture_dir, libraries, 1, /*use_mtp=*/false, "resident");
  auto serial = Engine::create(serial_opts);
  std::vector<std::vector<std::int32_t>> oracle;
  for (const auto &r : reqs) {
    const auto id = serial->submit(r);
    const auto res = collect(*serial, {id}).at(id);
    require(res.terminal == EventKind::finished,
            "stage8 wi1 serial oracle failed: " + res.error);
    oracle.push_back(res.tokens);
  }
  serial->shutdown();

  const auto run_cold_b4 = [&](bool disable_sym,
                               std::vector<int> &first_tok_iter) {
    ScopedEnvGuard guard("OMLX_M5_DISABLE_SYMMETRIC_COLD_PREFILL",
                         disable_sym ? "1" : nullptr);
    auto batch_opts =
        make_options(fixture_dir, libraries, 4, /*use_mtp=*/false, "resident",
                     /*prefix_cache_bytes=*/64ULL * 1024ULL * 1024ULL);
    detail::NativeBackend backend(batch_opts);
    backend.bind_owner(std::this_thread::get_id());

    std::vector<std::vector<std::int32_t>> outputs(reqs.size());
    first_tok_iter.assign(reqs.size(), -1);
    std::vector<std::unique_ptr<detail::BackendTask>> tasks;
    int cur_iter = 0;
    for (std::size_t i = 0; i < reqs.size(); ++i) {
      auto cancel = std::make_shared<std::atomic<bool>>(false);
      tasks.push_back(backend.start(
          reqs[i], cancel, [&, i](std::vector<std::int32_t> toks) {
            if (!toks.empty() && first_tok_iter[i] < 0) {
              first_tok_iter[i] = cur_iter;
            }
            outputs[i].insert(outputs[i].end(), toks.begin(), toks.end());
          }));
    }
    std::vector<bool> done(reqs.size(), false);
    for (cur_iter = 0; cur_iter < 256; ++cur_iter) {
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
      for (std::size_t k = 0; k < outcomes.size(); ++k) {
        if (outcomes[k].has_value()) {
          require(outcomes[k]->kind == EventKind::finished,
                  "stage8 wi1 B=4 task failed: " + outcomes[k]->error);
          done[active_idx[k]] = true;
          tasks[active_idx[k]].reset();
        }
      }
    }
    for (std::size_t i = 0; i < reqs.size(); ++i) {
      require(done[i], "stage8 wi1 B=4 task did not finish");
      require(first_tok_iter[i] >= 0,
              "stage8 wi1 B=4 task never emitted first token");
      require(outputs[i] == oracle[i],
              "stage8 wi1 B=4 output diverged from serial oracle on slot " +
                  std::to_string(i));
    }
    StatsReport st{};
    backend.populate_stats(st);
    require(st.packed_batch_calls > 0U,
            "stage8 wi1 B=4 must execute packed decode batches");
  };

  // 1. Stage 8 WI1 enabled: all 4 equal-length slots advance min-progress
  //    fairly and emit their first token on the exact same final wave!
  std::vector<int> fair_iters;
  run_cold_b4(/*disable_sym=*/false, fair_iters);
  const auto [min_it, max_it] =
      std::minmax_element(fair_iters.begin(), fair_iters.end());
  require(*min_it == *max_it,
          "stage8 wi1 fair cold prefill did not align all 4 slots into Decode "
          "on the same wave: min_iter=" +
              std::to_string(*min_it) +
              " max_iter=" + std::to_string(*max_it));

  // 2. Rollback toggle OMLX_M5_DISABLE_SYMMETRIC_COLD_PREFILL=1 works cleanly
  //    with bit-exact parity.
  std::vector<int> legacy_iters;
  run_cold_b4(/*disable_sym=*/true, legacy_iters);
}

void test_stage8_wi1_staggered_cold_coalesce_lockstep(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries) {
  // Single-chunk cold burst (512 tok <= 1024 workspace_rows) across 4 slots
  // where slot 0 finishes prefill slightly before slots 1..3 arrive.
  constexpr std::size_t kPromptLen = 512U;
  std::vector<SubmitRequest> reqs = {
      make_request(811U, kPromptLen, 6),
      make_request(812U, kPromptLen, 6),
      make_request(813U, kPromptLen, 6),
      make_request(814U, kPromptLen, 6),
  };

  auto serial_opts =
      make_options(fixture_dir, libraries, 1, /*use_mtp=*/false, "resident");
  auto serial = Engine::create(serial_opts);
  std::vector<std::vector<std::int32_t>> oracle;
  for (const auto &r : reqs) {
    const auto id = serial->submit(r);
    const auto res = collect(*serial, {id}).at(id);
    require(res.terminal == EventKind::finished,
            "staggered cold lockstep serial oracle failed: " + res.error);
    oracle.push_back(res.tokens);
  }
  serial->shutdown();

  // Part A: Staggered cold burst lockstep (`produced_ == 0` hold while siblings
  // finish coalesced prefill).
  {
    auto batch_opts =
        make_options(fixture_dir, libraries, 4, /*use_mtp=*/false, "resident",
                     /*prefix_cache_bytes=*/64ULL * 1024ULL * 1024ULL);
    detail::NativeBackend backend(batch_opts);
    backend.bind_owner(std::this_thread::get_id());

    std::vector<std::vector<std::int32_t>> outputs(reqs.size());
    std::vector<int> first_tok_iter(reqs.size(), -1);
    std::vector<std::unique_ptr<detail::BackendTask>> tasks(reqs.size());
    int cur_iter = -1;
    auto start_slot = [&](std::size_t i) {
      auto cancel = std::make_shared<std::atomic<bool>>(false);
      tasks[i] = backend.start(
          reqs[i], cancel, [&, i](std::vector<std::int32_t> toks) {
            if (!toks.empty() && first_tok_iter[i] < 0) {
              first_tok_iter[i] = cur_iter;
            }
            outputs[i].insert(outputs[i].end(), toks.begin(), toks.end());
          });
    };

    // Advance only slot 0 once so it completes single-chunk cold prefill with
    // produced_ == 0 before siblings arrive.
    start_slot(0U);
    const auto pre_out = tasks[0U]->advance();
    require(!pre_out.has_value(),
            "slot 0 finished unexpectedly after single prefill advance");
    require(first_tok_iter[0U] < 0,
            "slot 0 emitted first token before decode phase");

    for (std::size_t i = 1U; i < reqs.size(); ++i) {
      start_slot(i);
    }

    std::vector<bool> done(reqs.size(), false);
    for (cur_iter = 0; cur_iter < 256; ++cur_iter) {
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
      for (std::size_t k = 0; k < outcomes.size(); ++k) {
        if (outcomes[k].has_value()) {
          require(outcomes[k]->kind == EventKind::finished,
                  "staggered cold lockstep task failed: " + outcomes[k]->error);
          done[active_idx[k]] = true;
          tasks[active_idx[k]].reset();
        }
      }
    }
    for (std::size_t i = 0; i < reqs.size(); ++i) {
      require(done[i], "staggered cold lockstep task did not finish");
      require(first_tok_iter[i] >= 0,
              "staggered cold lockstep task never emitted first token");
      require(outputs[i] == oracle[i],
              "staggered cold lockstep diverged from oracle on slot " +
                  std::to_string(i));
    }
    const auto [min_it, max_it] =
        std::minmax_element(first_tok_iter.begin(), first_tok_iter.end());
    require(*min_it == *max_it,
            "staggered cold burst did not enter Decode in lockstep: min_iter=" +
                std::to_string(*min_it) +
                " max_iter=" + std::to_string(*max_it));
    StatsReport st{};
    backend.populate_stats(st);
    require(st.packed_batch_calls > 0U,
            "staggered cold lockstep must execute packed decode batches");
  }

  // Part B: Decode-Protect guard — once slot 0 has emitted Token 0 (produced_ >= 1),
  // a late sibling must not hold slot 0 back.
  {
    auto batch_opts =
        make_options(fixture_dir, libraries, 2, /*use_mtp=*/false, "resident",
                     /*prefix_cache_bytes=*/64ULL * 1024ULL * 1024ULL);
    detail::NativeBackend backend(batch_opts);
    backend.bind_owner(std::this_thread::get_id());

    std::vector<std::vector<std::int32_t>> outputs(2U);
    std::vector<int> first_tok_iter(2U, -1);
    std::vector<std::unique_ptr<detail::BackendTask>> tasks(2U);
    int cur_iter = -2;
    auto start_slot = [&](std::size_t i) {
      auto cancel = std::make_shared<std::atomic<bool>>(false);
      tasks[i] = backend.start(
          reqs[i], cancel, [&, i](std::vector<std::int32_t> toks) {
            if (!toks.empty() && first_tok_iter[i] < 0) {
              first_tok_iter[i] = cur_iter;
            }
            outputs[i].insert(outputs[i].end(), toks.begin(), toks.end());
          });
    };

    start_slot(0U);
    require(!tasks[0U]->advance().has_value(),
            "Decode-Protect guard step 0 ended prematurely");
    cur_iter = -1;
    require(!tasks[0U]->advance().has_value(),
            "Decode-Protect guard step 1 ended prematurely");
    require(first_tok_iter[0U] == -1,
            "Decode-Protect guard slot 0 did not emit Token 0 before sibling arrived");

    start_slot(1U);
    std::vector<bool> done(2U, false);
    for (cur_iter = 0; cur_iter < 256; ++cur_iter) {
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
      for (std::size_t k = 0; k < outcomes.size(); ++k) {
        if (outcomes[k].has_value()) {
          require(outcomes[k]->kind == EventKind::finished,
                  "Decode-Protect guard task failed: " + outcomes[k]->error);
          done[active_idx[k]] = true;
          tasks[active_idx[k]].reset();
        }
      }
    }
    for (std::size_t i = 0; i < 2U; ++i) {
      require(done[i], "Decode-Protect guard task did not finish");
      require(outputs[i] == oracle[i],
              "Decode-Protect guard diverged from oracle on slot " +
                  std::to_string(i));
    }
    require(first_tok_iter[0U] < first_tok_iter[1U],
            "Decode-Protect guard failed: active decode slot 0 delayed behind cold sibling");
  }
}

void test_stage3_packed_spec_chain_parity(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries) {
  const auto dflash_dir = fixture_dir / "dflash2";
  if (!std::filesystem::is_directory(dflash_dir))
    return;

  // 1. Direct low-level check: can_prepare_packed_verify_gpu_tokens +
  //    abort_packed_verify + 1-CB replay_icb_batch({df, bridge, pv, sel0, sel1})
  //    produces cb_delta == 1 and 0-bit identical licensed outputs vs 2-stage!
  {
    auto ctx = MetalContext::create();
    if (ctx.capabilities().profile.compute_icb_eligible) {
      auto art = ArtifactModel::open(fixture_dir / "model.miv", true);
      auto cfg = load_qwen_model_config(fixture_dir / "source/config.json");
      reconcile_qwen_config_with_artifact(cfg, art);
      auto df_art = ArtifactModel::open(dflash_dir / "model.miv", true);
      auto df_cfg = load_dflash2_model_config(dflash_dir / "config.json");
      constexpr std::uint32_t kCtx = 1024U;
      auto catalog = build_qwen_layer_catalog(art, cfg, kCtx);
      auto plan_res = plan_model_materialization(
          art, ctx, {.ple_residency = "resident"});
      auto w_res = materialize_model(art, std::move(plan_res), ctx);
      auto plan_mmap = plan_model_materialization(
          art, ctx, {.ple_residency = "mmap"});
      auto w_mmap = materialize_model(art, std::move(plan_mmap), ctx);
      auto df_w = materialize_model(
          df_art,
          plan_model_materialization(
              df_art, ctx, {.components = {ModelComponent::speculative}}),
          ctx);

      QwenForward qw_mmap(
          ctx, w_mmap, catalog, cfg, kCtx, libraries, df_cfg.target_layer_ids,
          /*allow_default_sampling=*/false, /*speculative=*/true, false,
          std::nullopt, false, /*batch_enabled=*/true, std::nullopt,
          LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1);
      require(!qw_mmap.can_prepare_packed_verify_gpu_tokens(),
              "mmap PLE must NOT allow GPU-token packed verify");

      QwenForward p0(
          ctx, w_res, catalog, cfg, kCtx, libraries, df_cfg.target_layer_ids,
          false, true, false, std::nullopt, false, true, std::nullopt,
          LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1);
      QwenForward p1(
          ctx, w_res, catalog, cfg, kCtx, libraries, df_cfg.target_layer_ids,
          false, true, false, std::nullopt, false, true, std::nullopt,
          LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1,
          false, "bf16", &p0);
      QwenForward ref0(
          ctx, w_res, catalog, cfg, kCtx, libraries, df_cfg.target_layer_ids,
          false, true, false, std::nullopt, false, true, std::nullopt,
          LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1);
      QwenForward ref1(
          ctx, w_res, catalog, cfg, kCtx, libraries, df_cfg.target_layer_ids,
          false, true, false, std::nullopt, false, true, std::nullopt,
          LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1,
          false, "bf16", &ref0);
      require(p0.can_prepare_packed_verify_gpu_tokens(),
              "resident PLE must allow GPU-token packed verify");

      DFlashForward df0(ctx, df_w, df_cfg, kCtx, p0.embedding_weight(),
                        p0.head_weight(), p0.feature_history(), libraries,
                        false, LinearNumericPolicy::RowExactPortableV1,
                        SamplingContract::PositionCoupledV1);
      DFlashForward df1(ctx, df_w, df_cfg, kCtx, p1.embedding_weight(),
                        p1.head_weight(), p1.feature_history(), libraries,
                        false, LinearNumericPolicy::RowExactPortableV1,
                        SamplingContract::PositionCoupledV1);
      DFlashForward dref0(ctx, df_w, df_cfg, kCtx, ref0.embedding_weight(),
                          ref0.head_weight(), ref0.feature_history(), libraries,
                          false, LinearNumericPolicy::RowExactPortableV1,
                          SamplingContract::PositionCoupledV1);
      DFlashForward dref1(ctx, df_w, df_cfg, kCtx, ref1.embedding_weight(),
                          ref1.head_weight(), ref1.feature_history(), libraries,
                          false, LinearNumericPolicy::RowExactPortableV1,
                          SamplingContract::PositionCoupledV1);

      TargetGpuVerifier v0(ctx, p0.verification_logits_buffer(),
                           std::uint32_t(cfg.vocab_size), libraries,
                           SamplingContract::PositionCoupledV1);
      TargetGpuVerifier v1(ctx, p1.verification_logits_buffer(),
                           std::uint32_t(cfg.vocab_size), libraries,
                           SamplingContract::PositionCoupledV1);
      TargetGpuVerifier vref0(ctx, ref0.verification_logits_buffer(),
                              std::uint32_t(cfg.vocab_size), libraries,
                              SamplingContract::PositionCoupledV1);
      TargetGpuVerifier vref1(ctx, ref1.verification_logits_buffer(),
                              std::uint32_t(cfg.vocab_size), libraries,
                              SamplingContract::PositionCoupledV1);

      const GpuSamplingOptions samp{
          .temperature = 0.6F,
          .top_k = 64U,
          .top_p = 0.95F,
          .seed = 4242ULL,
          .contract = SamplingContract::PositionCoupledV1,
      };
      const SamplingCouplingKey df_key{
          .seed = 4242ULL,
          .temperature = 0.6F,
          .top_k = 64U,
          .top_p = 0.95F,
          .contract = SamplingContract::PositionCoupledV1,
      };
      const std::array<std::uint32_t, 6> pre0{3U, 11U, 19U, 27U, 35U, 43U};
      const std::array<std::uint32_t, 5> pre1{5U, 13U, 23U, 31U, 39U};
      const auto rpre0 = p0.run(pre0, samp);
      const auto rpre1 = p1.run(pre1, samp);
      static_cast<void>(ref0.run(pre0, samp));
      static_cast<void>(ref1.run(pre1, samp));

      const std::array<DFlashPackedSlotSlice, 2> df_slices{{
          {&df0, rpre0.token, p0.position(), 3U, df_key, false,
           DFlashVocabTier::Full},
          {&df1, rpre1.token, p1.position(), 2U, df_key, false,
           DFlashVocabTier::Full},
      }};
      const std::array<DFlashPackedSlotSlice, 2> df_ref_slices{{
          {&dref0, rpre0.token, ref0.position(), 3U, df_key, false,
           DFlashVocabTier::Full},
          {&dref1, rpre1.token, ref1.position(), 2U, df_key, false,
           DFlashVocabTier::Full},
      }};
      // 2-stage oracle:
      const auto ref_df = dref0.propose_packed_batch(df_ref_slices, true, false);
      std::vector<std::uint32_t> tin0{rpre0.token};
      tin0.insert(tin0.end(), ref_df.slot_results[0].selection.tokens.begin(),
                  ref_df.slot_results[0].selection.tokens.end());
      std::vector<std::uint32_t> tin1{rpre1.token};
      tin1.insert(tin1.end(), ref_df.slot_results[1].selection.tokens.begin(),
                  ref_df.slot_results[1].selection.tokens.end());
      const std::array<PackedSlotSlice, 2> pv_ref_slices{{
          {&ref0, 0U, tin0, samp, true},
          {&ref1, 1U, tin1, samp, true},
      }};
      static_cast<void>(ref0.run_packed_batch(pv_ref_slices, true, true));
      const auto ref_d0 = vref0.select(ref_df.slot_results[0].selection.steps,
                                       samp, ref0.position(), true);
      const auto ref_d1 = vref1.select(ref_df.slot_results[1].selection.steps,
                                       samp, ref1.position(), true);

      // 1-CB chained Stage 3 path (including abort_packed_verify sanity test):
      const std::array<PackedVerifyGpuSlice, 2> pv_slices{{
          {&p0, 0U, 4U, samp},
          {&p1, 1U, 3U, samp},
      }};
      auto aborted_pv = p0.prepare_packed_verify_gpu_tokens(pv_slices);
      p0.abort_packed_verify(std::move(aborted_pv));

      auto df_prep = df0.prepare_propose_packed_batch(df_slices, true, false);
      auto pv_prep = p0.prepare_packed_verify_gpu_tokens(pv_slices);
      const auto df_hb = df0.packed_handoff_buffers();
      const auto v0_hb = v0.handoff_buffers();
      const auto v1_hb = v1.handoff_buffers();
      require(df_hb.sel_tokens && df_hb.sel_ids && df_hb.sel_probs &&
                  df_hb.sel_fallback && v0_hb.proposal_tokens &&
                  v1_hb.proposal_tokens,
              "packed handoff buffers missing");
      struct BridgeParams {
        std::uint32_t slot_idx, row_offset, anchor, width, pad_begin,
            qwen_capacity, vocab, selector_top_k, max_proposal_k, rejection,
            pad0, pad1;
      };
      detail::forward::Encoder enc(ctx, libraries, 1U,
                                   "test.stage3.packed.bridge");
      enc.begin_stage("packed_bridge");
      const BridgeParams p_s0{0U,
                              pv_prep.row_offsets[0],
                              rpre0.token,
                              4U,
                              pv_prep.capacity,
                              pv_prep.capacity,
                              std::uint32_t(cfg.vocab_size),
                              df_hb.selector_top_k,
                              v0_hb.max_proposal_k,
                              1U,
                              0U,
                              0U};
      const BridgeParams p_s1{1U,
                              pv_prep.row_offsets[1],
                              rpre1.token,
                              3U,
                              pv_prep.total_m,
                              pv_prep.capacity,
                              std::uint32_t(cfg.vocab_size),
                              df_hb.selector_top_k,
                              v1_hb.max_proposal_k,
                              1U,
                              0U,
                              0U};
      auto emit_b = [&](const BridgeParams &bp, const TargetGpuVerifyHandoffBuffers &vhb,
                        std::optional<bool> barrier) {
        auto &d = enc.emit(
            "dflash_forward", "omlx_m5_packed_draft_to_verify_handoff_slot",
            {.width = 32U}, {.width = 32U},
            {detail::forward::Ref{df_hb.sel_tokens, 0ULL, df_hb.sel_tokens->size()},
             detail::forward::Ref{df_hb.sel_ids, 0ULL, df_hb.sel_ids->size()},
             detail::forward::Ref{df_hb.sel_probs, 0ULL, df_hb.sel_probs->size()},
             detail::forward::Ref{df_hb.sel_fallback, 0ULL, df_hb.sel_fallback->size()},
             detail::forward::Ref{&p0.token_ids_buffer(), 0ULL,
                                  p0.token_ids_buffer().size()},
             detail::forward::Ref{vhb.proposal_tokens, 0ULL,
                                  vhb.proposal_tokens->size()},
             detail::forward::Ref{vhb.proposal_ids, 0ULL,
                                  vhb.proposal_ids->size()},
             detail::forward::Ref{vhb.proposal_q, 0ULL, vhb.proposal_q->size()}},
            barrier);
        const auto raw = std::as_bytes(std::span(&bp, 1));
        static_cast<void>(enc.dynamic(
            d, 8U, std::vector<std::byte>(raw.begin(), raw.end())));
      };
      emit_b(p_s0, v0_hb, std::nullopt);
      emit_b(p_s1, v1_hb, std::optional<bool>{false});
      auto bridge_prof = enc.finish(true);
      require(bridge_prof.icb.has_value(), "Stage 3 test bridge ICB missing");

      auto sel0 =
          v0.prepare_select_gpu_proposals(4U, samp, p0.position(), true, true);
      auto sel1 =
          v1.prepare_select_gpu_proposals(3U, samp, p1.position(), true, true);
      require(df_prep.icb && pv_prep.icb && sel0.icb && sel1.icb,
              "Stage 3 low-level ICBs missing");

      const auto cb_before = ctx.registry_stats().command_buffers_submitted;
      const auto chain_sub = ctx.replay_icb_batch(std::array<MetalIcbProfile *, 5>{
          df_prep.icb, &(*bridge_prof.icb), pv_prep.icb, sel0.icb, sel1.icb});
      const auto cb_after = ctx.registry_stats().command_buffers_submitted;
      require(cb_after - cb_before == 1ULL,
              "Stage 3 direct chain did not execute in exactly 1 command buffer");

      const auto chained_df =
          df0.finish_propose_packed_batch(std::move(df_prep), true, chain_sub);
      const auto chained_pv =
          p0.finish_prepared_packed_verify(std::move(pv_prep), chain_sub);
      require(chained_pv.slot_results.size() == 2U,
              "Stage 3 prepared packed verify slot_results mismatch");
      const auto chained_d0 = v0.finish_prepared_select(
          std::move(sel0), true, chain_sub,
          chained_df.slot_results[0].selection.steps, &samp);
      const auto chained_d1 = v1.finish_prepared_select(
          std::move(sel1), true, chain_sub,
          chained_df.slot_results[1].selection.steps, &samp);
      require(chained_d0.verification.licensed_outputs ==
                      ref_d0.verification.licensed_outputs &&
                  chained_d1.verification.licensed_outputs ==
                      ref_d1.verification.licensed_outputs,
              "Stage 3 low-level 1-CB chain diverged from 2-stage oracle");
      p0.abort_verify();
      p1.abort_verify();
      ref0.abort_verify();
      ref1.abort_verify();
    }
  }

  // 2. Deterministic NativeBackend::advance_batch parity matrix: Stage 3 ON vs OFF
  //    across B={2,4}, T={0.0, 0.2, 0.6} (fixed seeds), B=2->B=5 workspace growth,
  //    and mmap PLE safe fallback.
  auto make_df_opts = [&](int max_conc, const std::string &ple_residency) {
    auto opts = make_options(fixture_dir, libraries, max_conc,
                             /*use_mtp=*/false, ple_residency);
    opts.speculative.backend = SpeculativeBackend::dflash2;
    opts.speculative.draft_tokens = 4;
    opts.draft_dir = dflash_dir.string();
    opts.path_overrides["spec_search"] = "off";
    return opts;
  };
  auto run_on_backend = [&](detail::NativeBackend &backend,
                            const std::vector<SubmitRequest> &reqs)
      -> std::vector<std::vector<std::int32_t>> {
    const std::size_t n = reqs.size();
    std::vector<std::vector<std::int32_t>> outputs(n);
    std::vector<std::unique_ptr<detail::BackendTask>> tasks(n);
    std::vector<bool> done(n, false);
    for (std::size_t i = 0; i < n; ++i) {
      auto cancel = std::make_shared<std::atomic<bool>>(false);
      tasks[i] = backend.start(
          reqs[i], cancel, [&, i](std::vector<std::int32_t> toks) {
            outputs[i].insert(outputs[i].end(), toks.begin(), toks.end());
          });
    }
    for (int iter = 0; iter < 512; ++iter) {
      std::vector<detail::BackendTask *> active;
      std::vector<std::size_t> active_idx;
      for (std::size_t i = 0; i < n; ++i) {
        if (!done[i]) {
          active.push_back(tasks[i].get());
          active_idx.push_back(i);
        }
      }
      if (active.empty())
        break;
      auto outcomes = backend.advance_batch(active);
      for (std::size_t k = 0; k < outcomes.size(); ++k) {
        if (outcomes[k].has_value()) {
          require(outcomes[k]->kind == EventKind::finished,
                  "Stage 3 task failed: " + outcomes[k]->error);
          done[active_idx[k]] = true;
          tasks[active_idx[k]].reset();
        }
      }
    }
    for (std::size_t i = 0; i < n; ++i) {
      require(done[i], "Stage 3 task did not finish within 512 iterations");
    }
    return outputs;
  };
  auto run_engine_batch = [&](int max_conc, const std::vector<SubmitRequest> &reqs,
                              bool disable_chain,
                              const std::string &ple_residency)
      -> std::pair<std::vector<std::vector<std::int32_t>>, StatsReport> {
    if (disable_chain)
      setenv("OMLX_M5_DISABLE_Q4_S10_PACKED_SPEC_CHAIN", "1", 1);
    else
      unsetenv("OMLX_M5_DISABLE_Q4_S10_PACKED_SPEC_CHAIN");
    detail::NativeBackend backend(make_df_opts(max_conc, ple_residency));
    backend.bind_owner(std::this_thread::get_id());
    auto toks = run_on_backend(backend, reqs);
    StatsReport st{};
    backend.populate_stats(st);
    unsetenv("OMLX_M5_DISABLE_Q4_S10_PACKED_SPEC_CHAIN");
    return {std::move(toks), st};
  };

  auto make_batch_reqs = [&](int n, float temp, std::uint32_t top_k,
                             float top_p) {
    std::vector<SubmitRequest> reqs;
    reqs.reserve(std::size_t(n));
    for (int i = 0; i < n; ++i) {
      SubmitRequest r = make_request(910U + std::uint32_t(i),
                                     24U + std::size_t((i % 3) * 4), 20);
      r.prompt_lookup = PromptLookupMode::Off;
      r.sampling.temperature = temp;
      r.sampling.top_k = top_k;
      r.sampling.top_p = top_p;
      r.sampling.auto_generated_seed = true;
      reqs.push_back(std::move(r));
    }
    return reqs;
  };

  for (const int b : {2, 4}) {
    struct TempCase {
      float temp;
      std::uint32_t top_k;
      float top_p;
    };
    const std::array<TempCase, 3> cases{{
        {0.0F, 1U, 1.0F},
        {0.2F, 64U, 0.95F},
        {0.6F, 64U, 0.95F},
    }};
    for (const auto &tc : cases) {
      const auto reqs = make_batch_reqs(b, tc.temp, tc.top_k, tc.top_p);
      const auto [on_toks, on_st] =
          run_engine_batch(b, reqs, /*disable_chain=*/false, "resident");
      const auto [off_toks, off_st] =
          run_engine_batch(b, reqs, /*disable_chain=*/true, "resident");
      require(on_toks == off_toks,
              "Stage 3 ON vs OFF tokens diverged at B=" +
                  std::to_string(b) + " T=" + std::to_string(tc.temp));
      require(on_st.packed_batch_calls > 0U && on_st.spec_rounds > 0U &&
                  off_st.spec_rounds > 0U,
              "Stage 3 parity test did not exercise packed spec rounds (packed=" +
                  std::to_string(on_st.packed_batch_calls) + " on_spec=" +
                  std::to_string(on_st.spec_rounds) + " off_spec=" +
                  std::to_string(off_st.spec_rounds) + ")");
    }
  }

  // Workspace growth test: B=2 (pb_max_b=4) followed by B=5 (reallocates pb_* -> 8)
  {
    const auto reqs_b2 = make_batch_reqs(2, 0.6F, 64U, 0.95F);
    const auto reqs_b5 = make_batch_reqs(5, 0.6F, 64U, 0.95F);

    unsetenv("OMLX_M5_DISABLE_Q4_S10_PACKED_SPEC_CHAIN");
    detail::NativeBackend backend(make_df_opts(6, "resident"));
    backend.bind_owner(std::this_thread::get_id());
    static_cast<void>(run_on_backend(backend, reqs_b2));
    const auto on_toks5 = run_on_backend(backend, reqs_b5);
    StatsReport on_st5{};
    backend.populate_stats(on_st5);
    require(on_st5.packed_batch_calls > 0U && on_st5.spec_rounds > 0U,
            "Stage 3 workspace growth did not execute packed spec rounds");

    const auto [off_toks5, off_st5] =
        run_engine_batch(5, reqs_b5, /*disable_chain=*/true, "resident");
    static_cast<void>(off_st5);
    require(on_toks5 == off_toks5,
            "Stage 3 workspace growth B=2->B=5 diverged from OFF oracle");
  }

  // Stage 6C mmap PLE async overlap + #1024 padded-capacity parity check (B=2, B=4, B=3):
  {
    struct EnvResetGuard {
      ~EnvResetGuard() {
        unsetenv("OMLX_M5_DISABLE_Q4_S10_MMAP_PLE_OVERLAP");
      }
    } env_guard;

    for (const int b : {2, 3, 4}) {
      const auto reqs = make_batch_reqs(b, 0.0F, 1U, 1.0F);
      unsetenv("OMLX_M5_DISABLE_Q4_S10_MMAP_PLE_OVERLAP");
      const auto [res_toks, res_st] =
          run_engine_batch(b, reqs, /*disable_chain=*/false, "resident");
      const auto [mmap_on_toks, mmap_on_st] =
          run_engine_batch(b, reqs, /*disable_chain=*/false, "mmap");
      const auto [mmap_unchained_toks, mmap_unchained_st] =
          run_engine_batch(b, reqs, /*disable_chain=*/true, "mmap");
      setenv("OMLX_M5_DISABLE_Q4_S10_MMAP_PLE_OVERLAP", "1", 1);
      const auto [mmap_off_toks, mmap_off_st] =
          run_engine_batch(b, reqs, /*disable_chain=*/false, "mmap");
      unsetenv("OMLX_M5_DISABLE_Q4_S10_MMAP_PLE_OVERLAP");

      static_cast<void>(res_st);
      static_cast<void>(mmap_unchained_st);
      require(mmap_on_toks == res_toks &&
                  mmap_on_toks == mmap_unchained_toks &&
                  mmap_on_toks == mmap_off_toks,
              "Stage 6C mmap PLE ON/OFF/resident parity diverged at B=" +
                  std::to_string(b));
      require(mmap_on_st.spec_rounds > 0U &&
                  mmap_on_st.spec_ple_async_chain_rounds > 0U &&
                  mmap_off_st.spec_ple_async_chain_rounds == 0U,
              "Stage 6C mmap PLE async chain counters unexpected at B=" +
                  std::to_string(b) + " on=" +
                  std::to_string(mmap_on_st.spec_ple_async_chain_rounds) +
                  " off=" +
                  std::to_string(mmap_off_st.spec_ple_async_chain_rounds));
    }
  }

  // Stage 6D-A lazy secondary slots (1..N-1) parity & UMA-drop check:
  {
    struct LazyEnvGuard {
      ~LazyEnvGuard() { unsetenv("OMLX_M5_DISABLE_Q4_S10_6D_LAZY_SLOTS"); }
    } env_guard;

    const auto reqs_b1 = make_batch_reqs(1, 0.0F, 1U, 1.0F);
    const auto reqs_b4_t0 = make_batch_reqs(4, 0.0F, 1U, 1.0F);
    const auto reqs_b4_t06 = make_batch_reqs(4, 0.6F, 64U, 0.95F);

    setenv("OMLX_M5_DISABLE_Q4_S10_6D_LAZY_SLOTS", "1", 1);
    std::uint64_t eager_startup_bytes = 0ULL;
    std::vector<std::vector<std::int32_t>> eager_b1_toks;
    std::vector<std::vector<std::int32_t>> eager_b4_t0_toks;
    std::vector<std::vector<std::int32_t>> eager_b4_t06_toks;
    {
      detail::NativeBackend eager_backend(make_df_opts(4, "resident"));
      eager_backend.bind_owner(std::this_thread::get_id());
      eager_startup_bytes = eager_backend.resident_memory_bytes();
      eager_b1_toks = run_on_backend(eager_backend, reqs_b1);
      eager_b4_t0_toks = run_on_backend(eager_backend, reqs_b4_t0);
    }
    {
      detail::NativeBackend eager_t06(make_df_opts(4, "resident"));
      eager_t06.bind_owner(std::this_thread::get_id());
      static_cast<void>(run_on_backend(eager_t06, reqs_b1));
      eager_b4_t06_toks = run_on_backend(eager_t06, reqs_b4_t06);
    }

    unsetenv("OMLX_M5_DISABLE_Q4_S10_6D_LAZY_SLOTS");
    {
      detail::NativeBackend lazy_backend(make_df_opts(4, "resident"));
      lazy_backend.bind_owner(std::this_thread::get_id());
      const std::uint64_t lazy_startup_bytes =
          lazy_backend.resident_memory_bytes();
      require(lazy_startup_bytes < eager_startup_bytes,
              "Stage 6D-A lazy startup bytes did not drop below eager (" +
                  std::to_string(lazy_startup_bytes) + " vs " +
                  std::to_string(eager_startup_bytes) + ")");
      const auto lazy_b1_toks = run_on_backend(lazy_backend, reqs_b1);
      const std::uint64_t lazy_after_b1_bytes =
          lazy_backend.resident_memory_bytes();
      require(lazy_b1_toks == eager_b1_toks,
              "Stage 6D-A B=1 tokens diverged from eager oracle");
      require(lazy_after_b1_bytes == lazy_startup_bytes,
              "Stage 6D-A B=1 unexpectedly materialized secondary slots (" +
                  std::to_string(lazy_startup_bytes) + " -> " +
                  std::to_string(lazy_after_b1_bytes) + ")");
      static_cast<void>(lazy_backend.trim_cache(0ULL));
      static_cast<void>(lazy_backend.clear_hot_cache(true));
      const auto lazy_b4_t0_toks = run_on_backend(lazy_backend, reqs_b4_t0);
      const std::uint64_t lazy_after_b4_bytes =
          lazy_backend.resident_memory_bytes();
      require(lazy_after_b4_bytes > lazy_after_b1_bytes,
              "Stage 6D-A B=4 did not materialize secondary slots");
      require(lazy_b4_t0_toks == eager_b4_t0_toks,
              "Stage 6D-A B=1->B=4 T=0.0 tokens diverged from eager oracle");
    }
    {
      detail::NativeBackend lazy_t06(make_df_opts(4, "resident"));
      lazy_t06.bind_owner(std::this_thread::get_id());
      static_cast<void>(run_on_backend(lazy_t06, reqs_b1));
      const auto lazy_b4_t06_toks = run_on_backend(lazy_t06, reqs_b4_t06);
      require(lazy_b4_t06_toks == eager_b4_t06_toks,
              "Stage 6D-A B=1->B=4 T=0.6 tokens diverged from eager oracle");
    }
  }
}

void test_stage6d_b_tiered_index_scores(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries) {
  struct EnvGuard {
    ~EnvGuard() { unsetenv("OMLX_M5_DISABLE_Q4_S10_6D_LAZY_INDEX_SCORES"); }
  } guard;

  constexpr std::uint32_t kMaxCtx = 32768U;
  auto ctx = MetalContext::create();
  auto artifact = ArtifactModel::open(fixture_dir / "model.miv", true);
  auto cfg = load_qwen_model_config(fixture_dir / "source/config.json");
  reconcile_qwen_config_with_artifact(cfg, artifact);
  auto catalog = build_qwen_layer_catalog(artifact, cfg, kMaxCtx);
  auto plan =
      plan_model_materialization(artifact, ctx, {.ple_residency = "resident"});
  auto weights = materialize_model(artifact, std::move(plan), ctx);

  auto find_buf_bytes = [](const QwenForwardMemoryPlan &mp,
                           std::string_view name) -> std::uint64_t {
    for (const auto &b : mp.buffers) {
      if (b.name == name) {
        return b.bytes;
      }
    }
    return 0ULL;
  };

  auto run_cross_boundary = [&](QwenForward &prog, bool check_mid_tier,
                                std::uint64_t lazy_init_b,
                                std::uint64_t eager_b) {
    prog.reset();
    const std::uint32_t chunk_sz =
        (detail::resolve_silicon_tuning(ctx).gpu_cores >= 32U) ? 4096U : 1024U;
    std::vector<std::uint32_t> chunk(chunk_sz);
    for (std::uint32_t base = 0U; base < 16384U; base += chunk_sz) {
      for (std::uint32_t i = 0U; i < chunk_sz; ++i) {
        chunk[i] = std::uint32_t(((base + i) * 17U + 3U) % 110U) + 8U;
      }
      static_cast<void>(prog.run_trunk(chunk, true));
    }
    if (check_mid_tier) {
      require(find_buf_bytes(prog.memory_plan(), "index_scores") == lazy_init_b,
              "Stage 6D-B index_scores grew prematurely at <= 16384");
    }
    std::vector<std::uint32_t> tail(128U);
    for (std::uint32_t i = 0U; i < 128U; ++i) {
      tail[i] = std::uint32_t((i * 29U + 11U) % 110U) + 8U;
    }
    const GpuSamplingOptions samp{
        .temperature = 0.0F,
        .top_k = 1U,
        .top_p = 1.0F,
        .seed = 19ULL,
        .contract = SamplingContract::PositionCoupledV1,
    };
    const auto r_tail = prog.run(tail, samp, false, true);
    if (check_mid_tier) {
      require(find_buf_bytes(prog.memory_plan(), "index_scores") == eager_b,
              "Stage 6D-B index_scores did not grow at > 16384");
    }
    std::vector<std::uint32_t> out{r_tail.token};
    for (int s = 0; s < 4; ++s) {
      const std::array<std::uint32_t, 1> nxt{out.back()};
      out.push_back(prog.run(nxt, samp, false, true).token);
    }
    const auto tail_logits = prog.read_last_logits_bf16();
    for (std::size_t i = 0; i < tail_logits.size(); ++i) {
      out.push_back(
          std::uint32_t(std::to_integer<std::uint8_t>(tail_logits[i])));
    }
    const std::array<std::uint32_t, 4> ver_toks{
        out[0], out[0] + 1U, out[0] + 2U, out[0] + 3U};
    const auto vres = prog.verify(ver_toks, samp, /*inspect_tensors=*/true);
    require(vres.logits.size() == 4ULL * std::size_t(cfg.vocab_size),
            "Stage 6D-B verify(T=4) logits size mismatch");
    prog.abort_verify();
    out.push_back(vres.token);
    for (const float lv : vres.logits) {
      std::uint32_t bits = 0U;
      std::memcpy(&bits, &lv, 4);
      out.push_back(bits);
    }
    return out;
  };

  setenv("OMLX_M5_DISABLE_Q4_S10_6D_LAZY_INDEX_SCORES", "1", 1);
  std::uint64_t eager_bytes = 0ULL;
  std::vector<std::uint32_t> eager_out;
  {
    QwenForward eager(ctx, weights, catalog, cfg, kMaxCtx, libraries, {}, false,
                      true, false, std::nullopt, true, true, std::nullopt,
                      LinearNumericPolicy::RowExactPortableV1,
                      SamplingContract::PositionCoupledV1,
                      AttentionNumericPolicy::RowExactV1, false);
    eager_bytes = find_buf_bytes(eager.memory_plan(), "index_scores");
    require(eager_bytes > 0ULL, "Stage 6D-B missing eager index_scores");
    eager_out = run_cross_boundary(eager, false, eager_bytes, eager_bytes);
  }

  unsetenv("OMLX_M5_DISABLE_Q4_S10_6D_LAZY_INDEX_SCORES");
  {
    QwenForward lazy(ctx, weights, catalog, cfg, kMaxCtx, libraries, {}, false,
                     true, false, std::nullopt, true, true, std::nullopt,
                     LinearNumericPolicy::RowExactPortableV1,
                     SamplingContract::PositionCoupledV1,
                     AttentionNumericPolicy::RowExactV1, false);
    const std::uint64_t lazy_init_bytes =
        find_buf_bytes(lazy.memory_plan(), "index_scores");
    require(lazy_init_bytes > 0ULL && lazy_init_bytes < eager_bytes,
            "Stage 6D-B lazy index_scores did not start below eager (" +
                std::to_string(lazy_init_bytes) + " vs " +
                std::to_string(eager_bytes) + ")");
    const auto lazy_out =
        run_cross_boundary(lazy, true, lazy_init_bytes, eager_bytes);
    require(lazy_out == eager_out,
            "Stage 6D-B cross-boundary outputs diverged from eager oracle");
  }
}

void test_stage6d_c_trim_checkpoint_feature_history(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries) {
  const auto dflash_dir = fixture_dir / "dflash2";
  if (!std::filesystem::is_directory(dflash_dir))
    return;

  struct EnvGuard {
    ~EnvGuard() { unsetenv("OMLX_M5_DISABLE_Q4_S10_6D_TRIM_CKPT_FH"); }
  } guard;

  // 1. Direct QwenForward UMA checkpoint/restore/cross-slot parity with
  //    feature_ring_rows=64 (< max_context=512), covering pos=24 (<64) and
  //    wrap-around pos=96 (>64) vs OMLX_M5_DISABLE_Q4_S10_6D_TRIM_CKPT_FH=1.
  {
    auto ctx = MetalContext::create();
    auto art = ArtifactModel::open(fixture_dir / "model.miv", true);
    auto cfg = load_qwen_model_config(fixture_dir / "source/config.json");
    reconcile_qwen_config_with_artifact(cfg, art);
    auto df_art = ArtifactModel::open(dflash_dir / "model.miv", true);
    auto df_cfg = load_dflash2_model_config(dflash_dir / "config.json");
    constexpr std::uint32_t kCtx = 512U;
    constexpr std::uint32_t kTrimRing = 64U;
    auto catalog = build_qwen_layer_catalog(art, cfg, kCtx);
    auto weights = materialize_model(
        art,
        plan_model_materialization(art, ctx, {.ple_residency = "resident"}),
        ctx);

    QwenPrefillOptions pf_opts{};
    pf_opts.feature_ring_rows = kTrimRing;

    const GpuSamplingOptions samp{
        .temperature = 0.0F,
        .top_k = 1U,
        .top_p = 1.0F,
        .seed = 31ULL,
        .contract = SamplingContract::PositionCoupledV1,
    };

    auto run_uma_ckpt_test = [&](bool disable_trim) {
      if (disable_trim)
        setenv("OMLX_M5_DISABLE_Q4_S10_6D_TRIM_CKPT_FH", "1", 1);
      else
        unsetenv("OMLX_M5_DISABLE_Q4_S10_6D_TRIM_CKPT_FH");

      QwenForward pri(
          ctx, weights, catalog, cfg, kCtx, libraries, df_cfg.target_layer_ids,
          false, true, false, std::nullopt, true, true, std::nullopt,
          LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1,
          false, "bf16", nullptr, false, 64U, nullptr, nullptr, pf_opts);
      QwenForward sec(
          ctx, weights, catalog, cfg, kCtx, libraries, df_cfg.target_layer_ids,
          false, true, false, std::nullopt, true, true, std::nullopt,
          LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1,
          false, "bf16", &pri, false, 0U, nullptr, nullptr, pf_opts);

      const std::uint32_t expected_ring = disable_trim ? kCtx : kTrimRing;
      require(pri.feature_ring_rows() == expected_ring &&
                  sec.feature_ring_rows() == expected_ring,
              "Stage 6D-C unexpected feature_ring_rows()");

      std::vector<std::uint32_t> p_short(24U);
      for (std::size_t i = 0; i < p_short.size(); ++i)
        p_short[i] = std::uint32_t((i * 13U + 7U) % 110U) + 8U;
      static_cast<void>(pri.run(p_short, samp, false, true));
      auto ckpt_short = pri.checkpoint_uma();
      const std::uint64_t per_row_b =
          std::uint64_t(df_cfg.target_layer_ids.size()) *
          std::uint64_t(cfg.hidden_size) * 2ULL;
      require(ckpt_short.feature_bytes == 24ULL * per_row_b,
              "Stage 6D-C short checkpoint feature_bytes mismatch");
      pri.release_uma(ckpt_short);

      pri.reset();
      std::vector<std::uint32_t> p_wrap(96U);
      for (std::size_t i = 0; i < p_wrap.size(); ++i)
        p_wrap[i] = std::uint32_t((i * 19U + 5U) % 110U) + 8U;
      const auto r_pre = pri.run(p_wrap, samp, false, true);
      auto ckpt_wrap = pri.checkpoint_uma();
      require(ckpt_wrap.feature_bytes ==
                  std::uint64_t(disable_trim ? 96U : kTrimRing) * per_row_b,
              "Stage 6D-C wrap checkpoint feature_bytes mismatch");

      std::vector<std::uint32_t> out{r_pre.token};
      // Same-slot restore + 6 decode tokens:
      pri.reset();
      pri.restore_uma(ckpt_wrap, /*mark_pinned=*/false);
      std::uint32_t cur = r_pre.token;
      for (int s = 0; s < 6; ++s) {
        const std::array<std::uint32_t, 1> one{cur};
        cur = pri.run(one, samp, false, true).token;
        out.push_back(cur);
      }
      // Cross-slot restore into secondary slot + 6 decode tokens:
      sec.reset();
      sec.restore_shared_uma(ckpt_wrap, &pri, /*mark_pinned=*/false);
      cur = r_pre.token;
      for (int s = 0; s < 6; ++s) {
        const std::array<std::uint32_t, 1> one{cur};
        cur = sec.run(one, samp, false, true).token;
        out.push_back(cur);
      }
      const std::uint64_t feat_b = ckpt_wrap.feature_bytes;
      pri.release_uma(ckpt_wrap);
      return std::pair{out, feat_b};
    };

    const auto [on_out, on_feat_b] = run_uma_ckpt_test(/*disable_trim=*/false);
    const auto [off_out, off_feat_b] = run_uma_ckpt_test(/*disable_trim=*/true);
    require(on_feat_b < off_feat_b,
            "Stage 6D-C trimmed checkpoint feature_bytes did not shrink");
    require(on_out == off_out,
            "Stage 6D-C wrap-around checkpoint restore diverged from oracle");
  }

  // 2. End-to-end NativeBackend 2-turn DFlash2 prefix-cache hit/restore parity
  //    at T=0.0 and T=0.6 ON vs OMLX_M5_DISABLE_Q4_S10_6D_TRIM_CKPT_FH=1.
  for (const float temp : {0.0F, 0.6F}) {
    auto run_two_turn = [&](bool disable_trim) {
      if (disable_trim)
        setenv("OMLX_M5_DISABLE_Q4_S10_6D_TRIM_CKPT_FH", "1", 1);
      else
        unsetenv("OMLX_M5_DISABLE_Q4_S10_6D_TRIM_CKPT_FH");

      auto opts = make_options(fixture_dir, libraries, 2, /*use_mtp=*/false,
                               "resident");
      opts.max_context = 1024;
      opts.speculative.backend = SpeculativeBackend::dflash2;
      opts.speculative.draft_tokens = 4;
      opts.draft_dir = dflash_dir.string();
      opts.path_overrides["spec_search"] = "off";
      opts.path_overrides["prefix_cache_bytes"] = "67108864";
      detail::NativeBackend backend(opts);
      backend.bind_owner(std::this_thread::get_id());

      auto run_one = [&](const SubmitRequest &req) {
        std::vector<std::int32_t> toks;
        auto cancel = std::make_shared<std::atomic<bool>>(false);
        auto task = backend.start(
            req, cancel, [&](std::vector<std::int32_t> chunk) {
              toks.insert(toks.end(), chunk.begin(), chunk.end());
            });
        std::optional<detail::ExecutionResult> res;
        for (int iter = 0; iter < 512; ++iter) {
          std::vector<detail::BackendTask *> act{task.get()};
          auto outs = backend.advance_batch(act);
          if (outs.at(0).has_value()) {
            res = outs.at(0);
            break;
          }
        }
        require(res.has_value() && res->kind == EventKind::finished,
                "Stage 6D-C 2-turn request failed");
        return toks;
      };

      SubmitRequest t1 = make_request(701U, 96U, 16);
      t1.session_id = "s6dc";
      t1.prompt_lookup = PromptLookupMode::Off;
      t1.sampling.temperature = temp;
      t1.sampling.top_k = temp > 0.0F ? 64U : 1U;
      t1.sampling.top_p = temp > 0.0F ? 0.95F : 1.0F;
      t1.sampling.auto_generated_seed = true;

      SubmitRequest t2 = t1;
      for (int j = 0; j < 12; ++j)
        t2.prompt_tokens.push_back(std::int32_t((j * 23 + 9) % 110 + 8));

      auto o1 = run_one(t1);
      auto o2 = run_one(t2);
      StatsReport st{};
      backend.populate_stats(st);
      require(st.prefix_hits >= 1U && st.prefix_restored_tokens >= 96U,
              "Stage 6D-C 2-turn test did not hit prefix cache");
      return std::pair{std::move(o1), std::move(o2)};
    };

    const auto on_res = run_two_turn(/*disable_trim=*/false);
    const auto off_res = run_two_turn(/*disable_trim=*/true);
    require(on_res == off_res,
            "Stage 6D-C NativeBackend 2-turn DFlash2 prefix parity diverged");
  }
}

void test_stage6d_d_dynamic_kv_slab_growth(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries) {
  const auto dflash_dir = fixture_dir / "dflash2";
  if (!std::filesystem::is_directory(dflash_dir))
    return;

  struct EnvGuard {
    ~EnvGuard() { unsetenv("OMLX_M5_DISABLE_Q4_S10_6D_DYNAMIC_KV_SLAB"); }
  } guard;

  // 1. Direct QwenForward primary + shared secondary multi-step growth
  //    (17 -> 34 -> 68 physical pages) with retained checkpoints, GPU Blit,
  //    cross-slot CoW restore, and bit-exact parity vs eager oracle (=1).
  {
    auto ctx = MetalContext::create();
    auto art = ArtifactModel::open(fixture_dir / "model.miv", true);
    auto cfg = load_qwen_model_config(fixture_dir / "source/config.json");
    reconcile_qwen_config_with_artifact(cfg, art);
    auto df_cfg = load_dflash2_model_config(dflash_dir / "config.json");
    constexpr std::uint32_t kCtx = 1024U;
    constexpr std::uint32_t kInitPages = 17U; // logical_kv_pages(16) + 1
    constexpr std::uint32_t kMaxPages = 136U;
    auto catalog = build_qwen_layer_catalog(art, cfg, kCtx);
    auto weights = materialize_model(
        art,
        plan_model_materialization(art, ctx, {.ple_residency = "resident"}),
        ctx);

    const GpuSamplingOptions samp{
        .temperature = 0.0F,
        .top_k = 1U,
        .top_p = 1.0F,
        .seed = 47ULL,
        .contract = SamplingContract::PositionCoupledV1,
    };

    auto make_tokens = [](std::uint32_t salt, std::size_t n) {
      std::vector<std::uint32_t> toks(n);
      for (std::size_t i = 0; i < n; ++i)
        toks[i] = std::uint32_t((i * 29U + salt * 13U + 7U) % 110U) + 8U;
      return toks;
    };

    auto run_slab_test = [&](bool disable_dyn) {
      if (disable_dyn)
        setenv("OMLX_M5_DISABLE_Q4_S10_6D_DYNAMIC_KV_SLAB", "1", 1);
      else
        unsetenv("OMLX_M5_DISABLE_Q4_S10_6D_DYNAMIC_KV_SLAB");

      QwenPrefillOptions pf_opts{};
      pf_opts.max_kv_pool_pages = disable_dyn ? 0U : kMaxPages;
      const std::uint32_t start_pages = disable_dyn ? kMaxPages : kInitPages;

      QwenForward pri(
          ctx, weights, catalog, cfg, kCtx, libraries, df_cfg.target_layer_ids,
          false, true, false, std::nullopt, true, true, std::nullopt,
          LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1,
          false, "bf16", nullptr, false, start_pages, nullptr, nullptr, pf_opts);
      QwenForward sec(
          ctx, weights, catalog, cfg, kCtx, libraries, df_cfg.target_layer_ids,
          false, true, false, std::nullopt, true, true, std::nullopt,
          LinearNumericPolicy::RowExactPortableV1,
          SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1,
          false, "bf16", &pri, false, 0U, nullptr, nullptr, pf_opts);

      require(pri.kv_physical_pool_pages() == start_pages &&
                  sec.kv_physical_pool_pages() == start_pages,
              "Stage 6D-D initial physical pages mismatch");
      require(pri.can_grow_kv_pool() == !disable_dyn,
              "Stage 6D-D can_grow_kv_pool() mismatch");

      // Retain 2 checkpoints of 5 pages each (10 pages pinned -> 7 free < 10).
      auto run_chunked = [&](QwenForward &prog, std::span<const std::uint32_t> p) {
        QwenForwardResult res{};
        for (std::size_t off = 0; off < p.size(); off += 128U) {
          const std::size_t n = std::min<std::size_t>(128U, p.size() - off);
          res = prog.run(p.subspan(off, n), samp, false, true);
        }
        return res;
      };

      const auto p1 = make_tokens(1U, 300U); // 5 pages
      const auto r1 = run_chunked(pri, p1);
      auto ckpt1 = pri.checkpoint_uma();
      pri.reset();

      const auto p2 = make_tokens(2U, 300U); // 5 pages (10 used)
      static_cast<void>(run_chunked(pri, p2));
      auto ckpt2 = pri.checkpoint_uma();
      pri.reset();

      // 520 tokens = 9 pages -> triggers first growth 17 -> 34.
      if (!disable_dyn && pri.kv_page_pool()->free_pages() < 9U) {
        require(pri.grow_kv_pool_for_free_pages(10U),
                "Stage 6D-D first growth 17 -> 34 failed");
        require(pri.kv_physical_pool_pages() == 34U &&
                    sec.kv_physical_pool_pages() == 34U,
                "Stage 6D-D expected 34 pages after first growth");
      }
      const auto p3 = make_tokens(3U, 520U); // 9 pages (19 used)
      static_cast<void>(run_chunked(pri, p3));
      auto ckpt3 = pri.checkpoint_uma();
      pri.reset();

      // 384 tokens on secondary + 600 tokens on primary -> triggers second growth
      // 34 -> 68.
      const auto p4 = make_tokens(4U, 384U); // 6 pages (25 used)
      if (!disable_dyn && sec.kv_page_pool()->free_pages() < 6U) {
        require(sec.grow_kv_pool_for_free_pages(8U),
                "Stage 6D-D pre-sec growth failed");
      }
      static_cast<void>(run_chunked(sec, p4));
      auto ckpt4 = sec.checkpoint_uma();
      sec.reset();

      if (!disable_dyn && pri.kv_page_pool()->free_pages() < 11U) {
        require(pri.grow_kv_pool_for_free_pages(12U),
                "Stage 6D-D second growth 34 -> 68 failed");
        require(pri.kv_physical_pool_pages() == 68U &&
                    sec.kv_physical_pool_pages() == 68U,
                "Stage 6D-D expected 68 pages after second growth");
      }
      const auto p5 = make_tokens(5U, 700U); // 11 pages
      const auto r5 = run_chunked(pri, p5);

      std::vector<std::uint32_t> out{r1.token, r5.token};
      // Restore ckpt1 across primary & secondary (with partial-page CoW tail)
      // after two growths and decode 6 tokens on both slots.
      pri.reset();
      pri.restore_uma(ckpt1, /*mark_pinned=*/false);
      std::uint32_t cur = r1.token;
      for (int s = 0; s < 6; ++s) {
        const std::array<std::uint32_t, 1> one{cur};
        cur = pri.run(one, samp, false, true).token;
        out.push_back(cur);
      }

      sec.reset();
      sec.restore_shared_uma(ckpt1, &pri, /*mark_pinned=*/false);
      cur = r1.token;
      for (int s = 0; s < 6; ++s) {
        const std::array<std::uint32_t, 1> one{cur};
        cur = sec.run(one, samp, false, true).token;
        out.push_back(cur);
      }
      const auto last_logits = sec.read_last_logits_bf16();

      pri.release_uma(ckpt1);
      pri.release_uma(ckpt2);
      pri.release_uma(ckpt3);
      sec.release_uma(ckpt4);
      return std::pair{std::move(out), last_logits};
    };

    const auto on_res = run_slab_test(/*disable_dyn=*/false);
    const auto off_res = run_slab_test(/*disable_dyn=*/true);
    require(on_res.first == off_res.first,
            "Stage 6D-D direct QwenForward growth tokens diverged from eager oracle");
    require(on_res.second == off_res.second,
            "Stage 6D-D direct QwenForward growth logits diverged from eager oracle");
  }

  // 2. NativeBackend B=4 concurrent + Prefix Cache pressure test forcing
  //    scheduler-driven growth (initial=17 -> 34+) vs =1 oracle.
  {
    auto run_concurrent_growth = [&](bool disable_dyn) {
      if (disable_dyn)
        setenv("OMLX_M5_DISABLE_Q4_S10_6D_DYNAMIC_KV_SLAB", "1", 1);
      else
        unsetenv("OMLX_M5_DISABLE_Q4_S10_6D_DYNAMIC_KV_SLAB");

      auto opts = make_options(fixture_dir, libraries, 4, /*use_mtp=*/false,
                               "resident");
      opts.max_context = 1024;
      opts.speculative.backend = SpeculativeBackend::dflash2;
      opts.speculative.draft_tokens = 4;
      opts.draft_dir = dflash_dir.string();
      opts.path_overrides["spec_search"] = "off";
      opts.path_overrides["prefix_cache_bytes"] = "67108864";
      detail::NativeBackend backend(opts);
      backend.bind_owner(std::this_thread::get_id());

      auto run_batch = [&](const std::vector<SubmitRequest> &reqs) {
        const std::size_t n = reqs.size();
        std::vector<std::vector<std::int32_t>> outputs(n);
        std::vector<std::unique_ptr<detail::BackendTask>> tasks(n);
        std::vector<bool> done(n, false);
        for (std::size_t i = 0; i < n; ++i) {
          auto cancel = std::make_shared<std::atomic<bool>>(false);
          tasks[i] = backend.start(
              reqs[i], cancel, [&, i](std::vector<std::int32_t> toks) {
                outputs[i].insert(outputs[i].end(), toks.begin(), toks.end());
              });
        }
        for (int iter = 0; iter < 512; ++iter) {
          std::vector<detail::BackendTask *> active;
          std::vector<std::size_t> active_idx;
          for (std::size_t i = 0; i < n; ++i) {
            if (!done[i]) {
              active.push_back(tasks[i].get());
              active_idx.push_back(i);
            }
          }
          if (active.empty())
            break;
          auto outs = backend.advance_batch(active);
          for (std::size_t k = 0; k < outs.size(); ++k) {
            if (outs[k].has_value()) {
              require(outs[k]->kind == EventKind::finished,
                      "Stage 6D-D NativeBackend task failed: " +
                          outs[k]->error);
              done[active_idx[k]] = true;
              tasks[active_idx[k]].reset();
            }
          }
        }
        for (std::size_t i = 0; i < n; ++i) {
          require(done[i], "Stage 6D-D NativeBackend task timed out");
        }
        return outputs;
      };

      // Round 1: B=4 distinct 320-token prompts (6 pages/slot -> 24 pages > 17)
      // plus Round 2: prefix reuse + new 320-token tails.
      std::vector<SubmitRequest> round1;
      for (int i = 0; i < 4; ++i) {
        SubmitRequest r = make_request(1200U + std::uint32_t(i), 320U, 16);
        r.prompt_lookup = PromptLookupMode::Off;
        r.sampling.temperature = 0.0F;
        r.sampling.top_k = 1U;
        r.sampling.top_p = 1.0F;
        r.sampling.auto_generated_seed = true;
        round1.push_back(std::move(r));
      }
      auto o1 = run_batch(round1);

      std::vector<SubmitRequest> round2;
      for (int i = 0; i < 4; ++i) {
        SubmitRequest r = make_request(1200U + std::uint32_t(i), 384U, 16);
        r.prompt_lookup = PromptLookupMode::Off;
        r.sampling.temperature = 0.0F;
        r.sampling.top_k = 1U;
        r.sampling.top_p = 1.0F;
        r.sampling.auto_generated_seed = true;
        round2.push_back(std::move(r));
      }
      auto o2 = run_batch(round2);
      StatsReport st{};
      backend.populate_stats(st);
      require(st.spec_rounds > 0U,
              "Stage 6D-D NativeBackend test did not execute DFlash2 spec rounds");
      return std::pair{std::move(o1), std::move(o2)};
    };

    const auto on_res = run_concurrent_growth(/*disable_dyn=*/false);
    const auto off_res = run_concurrent_growth(/*disable_dyn=*/true);
    require(on_res == off_res,
            "Stage 6D-D NativeBackend B=4 dynamic KV growth diverged from =1");
  }
}

void test_streaming_slot_expansion_no_slot0_barrier(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries) {
  auto opts = make_options(fixture_dir, libraries, 4, /*use_mtp=*/false, "resident");
  opts.path_overrides.erase("batch_mode");
  opts.path_overrides["batch_mode"] = "on";
  unsetenv("OMLX_M5_DISABLE_Q4_S10_6D_LAZY_SLOTS");
  auto serial_opts = make_options(fixture_dir, libraries, 1, /*use_mtp=*/false, "resident");
  auto serial = Engine::create(serial_opts);

  std::vector<SubmitRequest> reqs;
  std::vector<std::vector<std::int32_t>> oracle;
  for (std::uint32_t i = 0; i < 4U; ++i) {
    auto r = make_request(5000U + i, 48U + i * 8U, 12);
    const auto id = serial->submit(r);
    const auto res = collect(*serial, {id}).at(id);
    require(res.terminal == EventKind::finished, "serial oracle failed");
    oracle.push_back(res.tokens);
    reqs.push_back(std::move(r));
  }
  serial.reset();

  auto conc = Engine::create(opts);
  const auto st0 = conc->stats();
  require(st0.configured_max_concurrency == 4 && st0.ready_slots == 1,
          "streaming slot engine must start with single ready slot 0");

  std::vector<std::uint64_t> ids;
  for (auto &r : reqs) {
    ids.push_back(conc->submit(r));
  }
  const auto res = collect(*conc, ids);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    const auto &row = res.at(ids[i]);
    require(row.terminal == EventKind::finished,
            "streaming slot request failed: " + row.error);
    require(row.tokens == oracle[i],
            "streaming slot output diverged from serial oracle on req " +
                std::to_string(i));
  }
  const auto exp_deadline = std::chrono::steady_clock::now() + 15s;
  while (std::chrono::steady_clock::now() < exp_deadline) {
    if (conc->stats().ready_slots >= 2) {
      break;
    }
    std::this_thread::sleep_for(10ms);
  }
  const auto st1 = conc->stats();
  require(st1.ready_slots >= 2 && st1.ready_slots <= 4,
          "streaming slot burst must progressively materialize secondary slots");
}

void test_lazy_tree_verify_on_secondary_solo_straggler(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries) {
  const auto dflash_dir = fixture_dir / "dflash2";
  if (!std::filesystem::is_directory(dflash_dir))
    return;

  auto ctx = MetalContext::create();
  auto art = ArtifactModel::open(fixture_dir / "model.miv", true);
  auto cfg = load_qwen_model_config(fixture_dir / "source/config.json");
  reconcile_qwen_config_with_artifact(cfg, art);
  auto df_cfg = load_dflash2_model_config(dflash_dir / "config.json");
  constexpr std::uint32_t kCtx = 1024U;
  auto catalog = build_qwen_layer_catalog(art, cfg, kCtx);
  auto weights = materialize_model(
      art,
      plan_model_materialization(art, ctx, {.ple_residency = "resident"}),
      ctx);

  QwenPrefillOptions pri_opts{};
  pri_opts.defer_tree_verify_init = false;
  QwenPrefillOptions sec_opts{};
  sec_opts.defer_tree_verify_init = true;

  QwenForward pri(
      ctx, weights, catalog, cfg, kCtx, libraries, df_cfg.target_layer_ids,
      false, true, false, std::nullopt, true, true, std::nullopt,
      LinearNumericPolicy::RowExactPortableV1,
      SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1,
      false, "bf16", nullptr, false, 0U, nullptr, nullptr, pri_opts);
  QwenForward sec(
      ctx, weights, catalog, cfg, kCtx, libraries, df_cfg.target_layer_ids,
      false, true, false, std::nullopt, true, true, std::nullopt,
      LinearNumericPolicy::RowExactPortableV1,
      SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1,
      false, "bf16", &pri, false, 0U, nullptr, nullptr, sec_opts);

  if (pri.tree_verify_eligible()) {
    require(sec.tree_verify_eligible(),
            "secondary slot must preserve tree_verify_eligible()");
    require(!sec.supports_tree_verify(),
            "secondary slot with defer_tree_verify_init must start without tree verify compiled");
    sec.ensure_tree_verify_ready();
    require(sec.supports_tree_verify(),
            "ensure_tree_verify_ready() must activate tree verify on secondary slot");
  }

  const GpuSamplingOptions samp{
      .temperature = 0.0F,
      .top_k = 1U,
      .top_p = 1.0F,
      .seed = 91ULL,
      .contract = SamplingContract::PositionCoupledV1,
  };
  const auto req = make_request(777U, 48U, 1);
  std::vector<std::uint32_t> prompt(req.prompt_tokens.begin(), req.prompt_tokens.end());
  auto r_pri = pri.run(prompt, samp, false, true);
  auto r_sec = sec.run(prompt, samp, false, true);
  require(r_pri.token == r_sec.token,
          "secondary slot after lazy tree init diverged from primary");
}

void test_secondary_slot_build_concurrent_with_dynamic_kv_slab_growth(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries) {
  const auto dflash_dir = fixture_dir / "dflash2";
  if (!std::filesystem::is_directory(dflash_dir))
    return;

  auto ctx = MetalContext::create();
  auto art = ArtifactModel::open(fixture_dir / "model.miv", true);
  auto cfg = load_qwen_model_config(fixture_dir / "source/config.json");
  reconcile_qwen_config_with_artifact(cfg, art);
  auto df_cfg = load_dflash2_model_config(dflash_dir / "config.json");
  constexpr std::uint32_t kCtx = 1024U;
  constexpr std::uint32_t kInitPages = 17U;
  constexpr std::uint32_t kMaxPages = 136U;
  auto catalog = build_qwen_layer_catalog(art, cfg, kCtx);
  auto weights = materialize_model(
      art,
      plan_model_materialization(art, ctx, {.ple_residency = "resident"}),
      ctx);

  QwenPrefillOptions pf_opts{};
  pf_opts.max_kv_pool_pages = kMaxPages;
  pf_opts.defer_tree_verify_init = true;

  QwenForward pri(
      ctx, weights, catalog, cfg, kCtx, libraries, df_cfg.target_layer_ids,
      false, true, false, std::nullopt, true, true, std::nullopt,
      LinearNumericPolicy::RowExactPortableV1,
      SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1,
      false, "bf16", nullptr, false, kInitPages, nullptr, nullptr, pf_opts);

  std::atomic<bool> build_done{false};
  std::exception_ptr build_err;
  std::vector<std::unique_ptr<QwenForward>> built;
  built.resize(3);
  std::thread builder([&] {
    try {
      for (std::size_t i = 0; i < 3; ++i) {
        built[i] = std::make_unique<QwenForward>(
            ctx, weights, catalog, cfg, kCtx, libraries, df_cfg.target_layer_ids,
            false, true, false, std::nullopt, true, true, std::nullopt,
            LinearNumericPolicy::RowExactPortableV1,
            SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1,
            false, "bf16", &pri, false, 0U, nullptr, nullptr, pf_opts);
      }
    } catch (...) {
      build_err = std::current_exception();
    }
    build_done.store(true, std::memory_order_release);
  });

  // Trigger dynamic KV slab growth on primary concurrently while secondaries build.
  const GpuSamplingOptions samp{
      .temperature = 0.0F,
      .top_k = 1U,
      .top_p = 1.0F,
      .seed = 109ULL,
      .contract = SamplingContract::PositionCoupledV1,
  };
  const auto req = make_request(1234U, 48U, 1);
  std::vector<std::uint32_t> prompt(req.prompt_tokens.begin(), req.prompt_tokens.end());
  (void)pri.grow_kv_pool_for_free_pages(34U);
  (void)pri.grow_kv_pool_for_free_pages(68U);
  const auto r_pri = pri.run(prompt, samp, false, true);

  builder.join();
  if (build_err) {
    std::rethrow_exception(build_err);
  }
  for (std::size_t i = 0; i < built.size(); ++i) {
    require(built[i] != nullptr, "concurrent secondary build returned null");
    require(built[i]->kv_physical_pool_pages() == pri.kv_physical_pool_pages(),
            "secondary slot missed concurrent KV slab growth generation");
    const auto r_sec = built[i]->run(prompt, samp, false, true);
    require(r_sec.token == r_pri.token,
            "secondary slot built concurrently with KV growth diverged from primary");
  }
}

void test_uma_headroom_brake_and_idle_slot_shrink(
    const std::filesystem::path &fixture_dir,
    const std::filesystem::path &libraries) {
  struct EnvGuard {
    ~EnvGuard() {
      unsetenv("OMLX_M5_SLOT_RESERVE_BYTES");
      unsetenv("OMLX_M5_DISABLE_Q4_S10_6D_LAZY_SLOTS");
    }
  } guard;

  unsetenv("OMLX_M5_DISABLE_Q4_S10_6D_LAZY_SLOTS");
  // Set an absurdly huge reserve so UMA headroom brake deterministically engages.
  setenv("OMLX_M5_SLOT_RESERVE_BYTES", "1099511627776", 1); // 1 TiB

  auto opts = make_options(fixture_dir, libraries, 4, /*use_mtp=*/false, "resident");
  opts.uma_arbiter = std::make_shared<UmaMemoryArbiter>(2ULL << 30);
  auto eng = Engine::create(opts);

  std::vector<std::uint64_t> ids;
  for (std::uint32_t i = 0; i < 4U; ++i) {
    ids.push_back(eng->submit(make_request(9000U + i, 32U, 6)));
  }
  const auto res = collect(*eng, ids);
  for (auto id : ids) {
    require(res.at(id).terminal == EventKind::finished,
            "queued request under UMA brake must still complete without 503/failure");
  }
  const auto st_capped = eng->stats();
  require(st_capped.slot_memory_capped && st_capped.slot_shortfall_bytes > 0ULL,
          "tight UMA headroom must engage slot_memory_capped brake");
  require(st_capped.ready_slots == 1,
          "braked engine must stay at 1 ready slot");

  // Release artificial pressure and explicitly trigger expand.
  setenv("OMLX_M5_SLOT_RESERVE_BYTES", "0", 1);
  const auto exp_rep = eng->expand_slots_to_budget(4);
  require(!exp_rep.memory_capped,
          "expand_slots_to_budget after pressure release must clear memory_capped");

  const auto deadline = std::chrono::steady_clock::now() + 30s;
  while (std::chrono::steady_clock::now() < deadline) {
    if (eng->stats().ready_slots >= 4) break;
    std::this_thread::sleep_for(25ms);
  }
  const auto st_exp = eng->stats();
  require(st_exp.ready_slots == 4,
          "expected ready_slots == 4 after expand_slots_to_budget");

  const auto shrink_rep = eng->shrink_idle_secondary_slots(0);
  require(shrink_rep.slots_changed == 3 && shrink_rep.ready_slots == 1,
          "shrink_idle_secondary_slots(0) must release all 3 idle secondary slots");
  require(eng->stats().ready_slots == 1,
          "stats().ready_slots must report 1 after shrinking idle secondary slots");
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 4 &&
        std::string_view(argv[1]) == "--stage3-packed-chain-only") {
      test_stage3_packed_spec_chain_parity(argv[2], argv[3]);
      std::cout << "qwen4_concurrency_tests --stage3-packed-chain-only: PASS\n";
      return 0;
    }
    require(argc == 3, "expected <qwen4_fixture_dir> <metallib_dir>");
    const std::filesystem::path fixture_dir(argv[1]);
    const std::filesystem::path libraries(argv[2]);

    test_qwen4_dflash2_hc_stream_mean_single_and_packed(fixture_dir, libraries);
    test_delegated_prefill_and_packed_batch_gate(fixture_dir, libraries,
                                                 "resident");
    test_delegated_prefill_and_packed_batch_gate(fixture_dir, libraries,
                                                 "mmap");
    test_direct_advance_batch_safe(fixture_dir, libraries);
    test_stage8_wi1_cold_fair_prefill_queue(fixture_dir, libraries);
    test_stage8_wi1_staggered_cold_coalesce_lockstep(fixture_dir, libraries);
    test_engine_concurrency_matrix(fixture_dir, libraries, /*use_mtp=*/false,
                                   "resident");
    test_engine_concurrency_matrix(fixture_dir, libraries, /*use_mtp=*/true,
                                   "resident");
    test_engine_concurrency_matrix(fixture_dir, libraries, /*use_mtp=*/true,
                                   "mmap");
    test_miv_default_toml_b4_512_affine4_and_controls(fixture_dir, libraries);
    test_wave2b_async_pipes_cap5_and_tdom(fixture_dir, libraries);
    test_wave2b_mtp_depth_spec_and_priming_plan();
    test_qwen4_packed_batch_ar_verify_and_mixed_yarn(fixture_dir, libraries);
    test_qwen4_heterogeneous_mixed_verify_ar_packed_batch(fixture_dir,
                                                          libraries);
    test_dual_inproc_engine_memory_budget(fixture_dir, libraries);
    test_stage3_packed_spec_chain_parity(fixture_dir, libraries);
    test_stage6d_b_tiered_index_scores(fixture_dir, libraries);
    test_stage6d_c_trim_checkpoint_feature_history(fixture_dir, libraries);
    test_stage6d_d_dynamic_kv_slab_growth(fixture_dir, libraries);
    test_streaming_slot_expansion_no_slot0_barrier(fixture_dir, libraries);
    test_lazy_tree_verify_on_secondary_solo_straggler(fixture_dir, libraries);
    test_secondary_slot_build_concurrent_with_dynamic_kv_slab_growth(
        fixture_dir, libraries);
    test_uma_headroom_brake_and_idle_slot_shrink(fixture_dir, libraries);

    std::cout << "qwen4_concurrency_tests: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "qwen4_concurrency_tests FAILED: " << error.what() << '\n';
    return 1;
  }
}
