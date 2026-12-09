#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <vector>

#include <nlohmann/json.hpp>

#include "omlx_m5/artifact.h"
#include "omlx_m5/engine.h"
#include "omlx_m5/kv_page_pool.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/qwen_forward.h"
#include "../src/native_backend.h"

namespace omlx::m5::detail {
std::optional<std::pair<std::uint32_t, std::uint32_t>>
resolve_tool_call_token_ids(const std::filesystem::path &model_dir,
                            const QwenModelConfig &config,
                            const LoadOptions &options);
} // namespace omlx::m5::detail

using namespace omlx::m5;
using namespace std::chrono_literals;
using Json = nlohmann::json;

namespace {

void require(bool ok, std::string_view msg) {
  if (!ok) {
    throw std::runtime_error(std::string(msg));
  }
}

class ScopedEnv {
public:
  ScopedEnv(const char *name, const char *val) : name_(name) {
    if (const char *old = std::getenv(name)) {
      old_ = std::string(old);
    }
    if (val != nullptr) {
      setenv(name, val, 1);
    } else {
      unsetenv(name);
    }
  }
  ~ScopedEnv() {
    if (old_.has_value()) {
      setenv(name_.c_str(), old_->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }
  ScopedEnv(const ScopedEnv &) = delete;
  ScopedEnv &operator=(const ScopedEnv &) = delete;

private:
  std::string name_;
  std::optional<std::string> old_;
};

LoadOptions make_qwen4_opts(const std::filesystem::path &qwen4_fixture,
                            const std::filesystem::path &libraries,
                            std::string_view contract,
                            std::uint64_t prefix_cache_bytes = 0ULL,
                            bool rolling_prefix = false,
                            PromptLookupMode pld_mode = PromptLookupMode::Auto) {
  LoadOptions o;
  o.model_dir = (qwen4_fixture / "source").string();
  o.max_context = 1024;
  o.max_concurrency = 1;
  o.ple_residency = "resident";
  o.kv_dtype = "bf16";
  o.sampling_contract = std::string(contract);
  o.speculative.backend = SpeculativeBackend::none;
  o.speculative.prompt_lookup = pld_mode;
  o.path_overrides["enable_mtp"] = "off";
  o.path_overrides["artifact"] = (qwen4_fixture / "model.miv").string();
  o.path_overrides["qwen_ar_metallib"] =
      (libraries / "omlx_m5_qwen_ar.metallib").string();
  if (prefix_cache_bytes > 0ULL) {
    o.path_overrides["prefix_cache_bytes"] = std::to_string(prefix_cache_bytes);
  }
  if (rolling_prefix) {
    o.path_overrides["rolling_prefix_cache"] = "on";
  }
  return o;
}

LoadOptions make_exec_opts(const std::filesystem::path &exec_fixture,
                           const std::filesystem::path &libraries,
                           std::string_view contract,
                           PromptLookupMode pld_mode = PromptLookupMode::Auto) {
  LoadOptions o;
  o.model_dir = (exec_fixture / "affine/source").string();
  o.max_context = 1024;
  o.max_concurrency = 1;
  o.kv_dtype = "bf16";
  o.sampling_contract = std::string(contract);
  o.speculative.backend = SpeculativeBackend::none;
  o.speculative.prompt_lookup = pld_mode;
  o.path_overrides["artifact"] = (exec_fixture / "affine/model.omlxm5").string();
  o.path_overrides["kernel_directory"] = libraries.string();
  return o;
}

std::vector<std::int32_t> make_prompt_i32(std::size_t len, std::uint32_t seed,
                                          std::uint32_t vocab,
                                          std::uint32_t avoid_tok = 7U) {
  std::vector<std::int32_t> out;
  out.reserve(len);
  for (std::size_t i = 0; i < len; ++i) {
    std::uint32_t t = (37U * std::uint32_t(i) + seed * 13U + 3U) % vocab;
    if (t == avoid_tok) {
      t = (t + 1U) % vocab;
    }
    out.push_back(static_cast<std::int32_t>(t));
  }
  return out;
}

struct RunOut {
  std::vector<std::int32_t> tokens;
  std::string finish_reason;
  std::optional<RequestStats> stats;
};

RunOut run_backend(detail::NativeBackend &be, const SubmitRequest &req) {
  RunOut out;
  const std::atomic<bool> cancel{false};
  const auto res = be.execute(
      1ULL, req, cancel, [&](std::vector<std::int32_t> chunk) {
        out.tokens.insert(out.tokens.end(), chunk.begin(), chunk.end());
      });
  require(res.kind == EventKind::finished,
          "decode_feedback NativeBackend::execute failed: " + res.error);
  out.finish_reason = res.finish_reason;
  out.stats = res.request_stats;
  return out;
}

std::vector<std::int32_t> run_engine(Engine &eng, const SubmitRequest &req) {
  std::vector<std::int32_t> out;
  const auto id = eng.submit(req);
  const auto deadline = std::chrono::steady_clock::now() + 60s;
  while (std::chrono::steady_clock::now() < deadline) {
    for (const auto &ev : eng.poll_events(10ms)) {
      if (ev.request_id != id) {
        continue;
      }
      if (ev.kind == EventKind::tokens) {
        out.insert(out.end(), ev.tokens.begin(), ev.tokens.end());
      } else if (ev.kind == EventKind::finished) {
        return out;
      } else if (ev.kind == EventKind::failed) {
        throw std::runtime_error("Engine request failed: " + ev.error);
      } else {
        throw std::runtime_error("Unexpected engine terminal event");
      }
    }
  }
  throw std::runtime_error("Engine request timed out");
}

// (a) Greedy (T=0) feedback-on vs feedback-off exact parity + explicit PLD=on check.
void test_greedy_feedback_parity_and_pld_unlock(
    const std::filesystem::path &qwen4_fixture,
    const std::filesystem::path &libraries,
    const std::filesystem::path &exec_fixture) {
  for (std::string_view contract :
       {"position_coupled_v1", "legacy_rejection_v1"}) {
    // 1. Qwen4 hybrid (GDN + QSA + 4-stream HC + PLE, vocab=128)
    {
      SubmitRequest req;
      req.prompt_tokens = make_prompt_i32(72U, 11U, 128U);
      req.max_new_tokens = 24;
      req.sampling.temperature = 0.0F;
      req.sampling.top_k = 1;
      req.sampling.top_p = 1.0F;
      req.sampling.seed = 42ULL;
      req.sampling.auto_generated_seed = true;

      std::vector<std::int32_t> sync_toks;
      {
        ScopedEnv dis("OMLX_M5_DISABLE_ASYNC_AR", "1");
        detail::NativeBackend be(
            make_qwen4_opts(qwen4_fixture, libraries, contract));
        be.bind_owner(std::this_thread::get_id());
        sync_toks = run_backend(be, req).tokens;
      }
      std::vector<std::int32_t> async_toks;
      {
        ScopedEnv en("OMLX_M5_DISABLE_ASYNC_AR", nullptr);
        detail::NativeBackend be(
            make_qwen4_opts(qwen4_fixture, libraries, contract));
        be.bind_owner(std::this_thread::get_id());
        async_toks = run_backend(be, req).tokens;
      }
      require(async_toks.size() == 24U && async_toks == sync_toks,
              "Qwen4 greedy feedback-on vs feedback-off parity failed (" +
                  std::string(contract) + ")");
    }

    // 2. Execution fixture (vocab=257 >= 256 -> exercises 64-TG stage1 + feed_full_stage2)
    {
      SubmitRequest req;
      req.prompt_tokens = make_prompt_i32(66U, 19U, 257U);
      req.max_new_tokens = 24;
      req.sampling.temperature = 0.0F;
      req.sampling.top_k = 1;
      req.sampling.top_p = 1.0F;
      req.sampling.seed = 77ULL;
      req.sampling.auto_generated_seed = true;

      std::vector<std::int32_t> sync_toks;
      {
        ScopedEnv dis("OMLX_M5_DISABLE_ASYNC_AR", "1");
        detail::NativeBackend be(
            make_exec_opts(exec_fixture, libraries, contract));
        be.bind_owner(std::this_thread::get_id());
        sync_toks = run_backend(be, req).tokens;
      }
      std::vector<std::int32_t> async_toks;
      {
        ScopedEnv en("OMLX_M5_DISABLE_ASYNC_AR", nullptr);
        detail::NativeBackend be(
            make_exec_opts(exec_fixture, libraries, contract));
        be.bind_owner(std::this_thread::get_id());
        async_toks = run_backend(be, req).tokens;
      }
      require(async_toks.size() == 24U && async_toks == sync_toks,
              "vocab>=256 64-TG greedy feedback-on vs feedback-off parity failed (" +
                  std::string(contract) + ")");
    }
  }

  // 3. Explicit `--prompt-lookup on` under `--spec-backend none` must still keep
  //    TargetGpuVerifier active and produce identical greedy output!
  {
    ScopedEnv en("OMLX_M5_DISABLE_ASYNC_AR", nullptr);
    SubmitRequest rep_req;
    const std::array<std::int32_t, 8> motif{11, 22, 33, 44, 55, 66, 77, 88};
    for (int r = 0; r < 10; ++r) {
      rep_req.prompt_tokens.insert(rep_req.prompt_tokens.end(), motif.begin(),
                                   motif.end());
    }
    rep_req.max_new_tokens = 16;
    rep_req.sampling = {.temperature = 0.0F,
                        .top_p = 1.0F,
                        .top_k = 1,
                        .seed = 9ULL,
                        .auto_generated_seed = true};

    detail::NativeBackend be_auto(make_exec_opts(
        exec_fixture, libraries, "position_coupled_v1", PromptLookupMode::Auto));
    be_auto.bind_owner(std::this_thread::get_id());
    const auto out_auto = run_backend(be_auto, rep_req);

    detail::NativeBackend be_pld_on(make_exec_opts(
        exec_fixture, libraries, "position_coupled_v1", PromptLookupMode::On));
    be_pld_on.bind_owner(std::this_thread::get_id());
    const auto out_pld = run_backend(be_pld_on, rep_req);
    require(out_pld.tokens == out_auto.tokens,
            "explicit prompt_lookup=on under spec_backend=none diverged from greedy AR");
  }
}

// (b) Seeded T > 0 feedback-on vs feedback-off exact parity (both contracts + direct QwenForward).
void test_seeded_stochastic_feedback_parity(
    const std::filesystem::path &qwen4_fixture,
    const std::filesystem::path &libraries,
    const std::filesystem::path &exec_fixture) {
  auto ctx = MetalContext::create();
  const bool icb_ok = ctx.capabilities().profile.compute_icb_eligible;

  // 1. Direct QwenForward 2-deep enqueue_ar_step vs synchronous run() under
  //    PositionCoupledV1 + LinearNumericPolicy::RowExactPortableV1 at T > 0
  //    on BOTH Qwen4 (vocab=128) and qwen-execution/affine (vocab=257, 64-TG stage2).
  auto verify_direct_program = [&](const std::filesystem::path &model_src,
                                   const std::filesystem::path &art_path,
                                   bool is_q4) {
    auto cfg = load_qwen_model_config(model_src / "config.json");
    auto art = ArtifactModel::open(art_path, true);
    reconcile_qwen_config_with_artifact(cfg, art);
    const auto layers = build_qwen_layer_catalog(art, cfg, 512U);
    auto mat = plan_model_materialization(
        art, ctx,
        {.components = {ModelComponent::text},
         .require_verified_payload = false,
         .ple_residency = is_q4 ? "resident" : "auto"});
    auto weights = materialize_model(art, std::move(mat), ctx);

    QwenForward sync_prog(ctx, weights, layers, cfg, 512U, libraries, {}, false,
                          false, false, std::nullopt, true, false, std::nullopt,
                          LinearNumericPolicy::RowExactPortableV1,
                          SamplingContract::PositionCoupledV1);
    QwenForward async_prog(
        ctx, weights, layers, cfg, 512U, libraries, {}, false, false, false,
        std::nullopt, true, false, std::nullopt,
        LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1);

    std::vector<std::uint32_t> prompt(68U);
    for (std::size_t i = 0; i < prompt.size(); ++i) {
      prompt[i] =
          std::uint32_t((i * 29U + 7U) % std::uint32_t(cfg.vocab_size));
    }

    for (std::uint64_t seed : {42ULL, 1337ULL, 20261208ULL}) {
      for (std::uint32_t top_k : {8U, 20U, 64U}) {
        const GpuSamplingOptions samp{
            .temperature = 0.65F,
            .top_k = std::min<std::uint32_t>(top_k, std::uint32_t(cfg.vocab_size)),
            .top_p = 0.92F,
            .seed = seed,
            .stream = 0ULL,
            .contract = SamplingContract::PositionCoupledV1,
            .min_p = 0.03F,
        };
        require(async_prog.can_pipeline_ar(samp) == icb_ok,
                "PositionCoupledV1 T>0 can_pipeline_ar unexpected value");
        if (!icb_ok) {
          continue;
        }

        sync_prog.reset();
        async_prog.reset();

        const auto s0 = sync_prog.run(prompt, samp);
        std::vector<std::uint32_t> oracle{s0.token};
        for (int step = 0; step < 18; ++step) {
          const std::array<std::uint32_t, 1> in{oracle.back()};
          oracle.push_back(sync_prog.run(in, samp).token);
        }

        const auto a0 = async_prog.run(prompt, samp);
        require(a0.token == oracle[0],
                "stochastic prefill token mismatch before async AR");
        std::vector<std::uint32_t> piped{a0.token};
        std::optional<QwenAsyncArStep> inflight =
            async_prog.enqueue_ar_step(samp, true, piped.back());
        for (int step = 0; step < 18; ++step) {
          std::optional<QwenAsyncArStep> next;
          if (!inflight.has_value()) {
            inflight = async_prog.enqueue_ar_step(samp, true, piped.back());
          }
          if (step + 1 < 18) {
            next = async_prog.enqueue_ar_step(samp, false, 0U);
          }
          const auto fin = async_prog.finish_ar_step(std::move(*inflight));
          if (fin.ar_feed_diverged && next.has_value()) {
            async_prog.rollback_ar_step(std::move(*next));
            next.reset();
          }
          piped.push_back(fin.token);
          inflight = std::move(next);
        }
        require(piped == oracle,
                "direct QwenForward T>0 seeded async feedback diverged from sync AR");
      }
    }
  };

  verify_direct_program(qwen4_fixture / "source", qwen4_fixture / "model.miv",
                        true);
  verify_direct_program(exec_fixture / "affine/source",
                        exec_fixture / "affine/model.omlxm5", false);

  // 2. Full NativeBackend / Engine seeded T > 0 parity across BOTH contracts.
  for (std::string_view contract :
       {"position_coupled_v1", "legacy_rejection_v1"}) {
    for (std::uint64_t seed : {42ULL, 987654321ULL}) {
      SubmitRequest req;
      req.prompt_tokens = make_prompt_i32(70U, std::uint32_t(seed & 0xffU), 257U);
      req.max_new_tokens = 26;
      req.sampling.temperature = 0.7F;
      req.sampling.top_k = 20;
      req.sampling.top_p = 0.9F;
      req.sampling.min_p = 0.02F;
      req.sampling.seed = seed;
      // Keep solo_async active under PositionCoupledV1 just like serve requests
      // while fixing the exact deterministic RNG seed!
      req.sampling.auto_generated_seed = (contract == "position_coupled_v1");

      std::vector<std::int32_t> sync_out, async_out;
      {
        ScopedEnv dis("OMLX_M5_DISABLE_ASYNC_AR", "1");
        auto eng = Engine::create(make_exec_opts(exec_fixture, libraries, contract));
        sync_out = run_engine(*eng, req);
        eng->shutdown();
      }
      {
        ScopedEnv en("OMLX_M5_DISABLE_ASYNC_AR", nullptr);
        auto eng = Engine::create(make_exec_opts(exec_fixture, libraries, contract));
        async_out = run_engine(*eng, req);
        eng->shutdown();
      }
      require(async_out.size() == 26U && async_out == sync_out,
              "Engine seeded T>0 feedback-on vs feedback-off diverged (" +
                  std::string(contract) + ")");
    }
  }
}

// (c) 1-step overshoot rollback on EOS / max_tokens / stop string verifying
//     KV length, byte-for-byte GDN recurrent state integrity, and zero L3
//     prefix cache pollution on follow-up turns.
void test_overshoot_rollback_kv_gdn_and_l3_prefix(
    const std::filesystem::path &qwen4_fixture,
    const std::filesystem::path &libraries) {
  auto ctx = MetalContext::create();
  const bool icb_ok = ctx.capabilities().profile.compute_icb_eligible;
  if (!icb_ok) {
    return;
  }

  // 1. Direct QwenForward GDN + QSA + PLE + KvPagePool byte-exact rollback check
  //    (including across a 64-token physical KV page boundary at position 64!).
  {
    auto cfg = load_qwen_model_config(qwen4_fixture / "source/config.json");
    auto art = ArtifactModel::open(qwen4_fixture / "model.miv", true);
    reconcile_qwen_config_with_artifact(cfg, art);
    require(cfg.linear_attention_layers() > 0,
            "qwen4_fixture must have GDN linear_attention layers");
    const auto layers = build_qwen_layer_catalog(art, cfg, 512U);
    auto mat = plan_model_materialization(
        art, ctx,
        {.components = {ModelComponent::text},
         .require_verified_payload = false,
         .ple_residency = "resident"});
    auto weights = materialize_model(art, std::move(mat), ctx);

    const GpuSamplingOptions samp{
        .temperature = 0.0F,
        .top_k = 1U,
        .top_p = 1.0F,
        .seed = 42ULL,
        .contract = SamplingContract::PositionCoupledV1,
    };

    // Prefill 60 tokens, decode 4 tokens (landing right on 64-token page boundary!),
    // while step 5 (at vpos = 64, allocating a 2nd KV page and mutating GDN state!)
    // is speculatively launched and completed on GPU, then rolled back!
    std::vector<std::uint32_t> prompt60(60U);
    for (std::size_t i = 0; i < prompt60.size(); ++i) {
      std::uint32_t t = std::uint32_t((i * 17U + 5U) % std::uint32_t(cfg.vocab_size));
      if (t == 7U) {
        t = 9U;
      }
      prompt60[i] = t;
    }

    QwenForward oracle_prog(
        ctx, weights, layers, cfg, 512U, libraries, {}, false, false, false,
        std::nullopt, true, false, std::nullopt,
        LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1);
    QwenForward async_prog(
        ctx, weights, layers, cfg, 512U, libraries, {}, false, false, false,
        std::nullopt, true, false, std::nullopt,
        LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1);

    auto o_cur = oracle_prog.run(prompt60, samp).token;
    for (int s = 0; s < 4; ++s) {
      const std::array<std::uint32_t, 1> in{o_cur};
      o_cur = oracle_prog.run(in, samp).token;
    }
    require(oracle_prog.position() == 64U &&
                oracle_prog.kv_page_pool() != nullptr &&
                oracle_prog.kv_page_pool()->tokens() == 64U &&
                oracle_prog.kv_page_pool()->active_pages() == 1U,
            "oracle_prog expected exact 64 tokens / 1 KV page");
    auto oracle_ckpt = oracle_prog.checkpoint();

    const auto a0 = async_prog.run(prompt60, samp).token;
    require(a0 < std::uint32_t(cfg.vocab_size), "prefill sanity");
    auto inflight = async_prog.enqueue_ar_step(samp, true, a0);
    std::uint32_t last_tok = 0U;
    for (int s = 0; s < 4; ++s) {
      // Unconditionally enqueue s+1 (including s=3 -> overshoot step at vpos=64, page 2!)
      auto overshoot_or_next = async_prog.enqueue_ar_step(samp, false, 0U);
      const auto fin = async_prog.finish_ar_step(std::move(inflight));
      last_tok = fin.token;
      inflight = std::move(overshoot_or_next);
    }
    require(last_tok == o_cur,
            "async_prog token at step 4 diverged before overshoot rollback");
    // Before rollback: overshoot step at vpos=64 has allocated a 2nd KV page!
    require(async_prog.ar_virtual_position() == 65U &&
                async_prog.kv_page_pool()->tokens() == 65U &&
                async_prog.kv_page_pool()->active_pages() == 2U,
            "overshoot step did not advance virtual KV frontier to 65 / 2 pages");

    // Roll back the 1-step overshoot!
    async_prog.rollback_ar_step(std::move(inflight));
    require(async_prog.position() == 64U &&
                async_prog.ar_virtual_position() == 64U &&
                async_prog.kv_page_pool()->tokens() == 64U &&
                async_prog.kv_page_pool()->active_pages() == 1U,
            "rollback_ar_step failed to truncate KV length & extra page back to 64");

    auto rolled_ckpt = async_prog.checkpoint();
    require(rolled_ckpt.recurrent == oracle_ckpt.recurrent,
            "rollback_ar_step failed 0-bit GDN / PLE / QSA recurrent state restoration");
    oracle_prog.release(oracle_ckpt);
    async_prog.release(rolled_ckpt);

    // Continue both programs on a 14-token follow-up delta + 8 decode steps WITHOUT reset()!
    std::vector<std::uint32_t> followup(14U);
    for (std::size_t i = 0; i < followup.size(); ++i) {
      followup[i] = std::uint32_t((i * 11U + 21U) % std::uint32_t(cfg.vocab_size));
    }
    auto o_f = oracle_prog.run(followup, samp).token;
    auto a_f = async_prog.run(followup, samp).token;
    require(a_f == o_f,
            "post-rollback follow-up prefill token diverged from oracle");
    for (int s = 0; s < 8; ++s) {
      const std::array<std::uint32_t, 1> in_o{o_f};
      const std::array<std::uint32_t, 1> in_a{a_f};
      o_f = oracle_prog.run(in_o, samp).token;
      a_f = async_prog.run(in_a, samp).token;
      require(a_f == o_f,
              "post-rollback follow-up decode diverged at step " +
                  std::to_string(s));
    }
  }

  // 2. Engine + Rolling L3 SharedPrefixCache:
  //    Verify (c1) 1-token EOS/stop, (c2) 2-token stop sequence, and (c3) max_tokens
  //    all discard speculative overshoot, preserve exact GDN state in saved L3
  //    PostDecode checkpoints, and yield zero L3 prefix cache pollution on Turn 2!
  {
    ScopedEnv en("OMLX_M5_DISABLE_ASYNC_AR", nullptr);
    auto cold_eng = Engine::create(make_qwen4_opts(
        qwen4_fixture, libraries, "position_coupled_v1", 0ULL, false));

    SubmitRequest base_req;
    base_req.prompt_tokens = make_prompt_i32(72U, 31U, 128U);
    // Avoid accidental default fixture EOS=7 stops by overriding stop_token_seqs
    base_req.stop_token_seqs = {{127}};
    base_req.max_new_tokens = 16;
    base_req.sampling = {.temperature = 0.0F,
                         .top_p = 1.0F,
                         .top_k = 1,
                         .seed = 55ULL,
                         .auto_generated_seed = true};
    const auto full_toks = run_engine(*cold_eng, base_req);
    require(full_toks.size() >= 10U,
            "qwen4 baseline generation shorter than 10 tokens");

    const auto followup_delta = make_prompt_i32(20U, 83U, 128U);

    // (c1) 1-token EOS / stop hitting on token index 6 while index 7 is in flight:
    {
      auto rolling_eng = Engine::create(
          make_qwen4_opts(qwen4_fixture, libraries, "position_coupled_v1",
                          64ULL << 20, /*rolling_prefix=*/true));
      SubmitRequest t1 = base_req;
      t1.stop_token_seqs = {{full_toks[6]}};
      const auto t1_out = run_engine(*rolling_eng, t1);
      const std::size_t expected_t1_len =
          std::size_t(std::find(full_toks.begin(), full_toks.end(),
                                full_toks[6]) -
                      full_toks.begin());
      require(t1_out.size() == expected_t1_len &&
                  std::equal(t1_out.begin(), t1_out.end(), full_toks.begin()),
              "1-token EOS/stop async AR Turn 1 output mismatch");

      // Turn 2 appends ONLY emitted t1_out + distinct followup_delta (NO stop token!):
      SubmitRequest t2 = base_req;
      t2.stop_token_seqs = {{127}};
      t2.prompt_tokens = base_req.prompt_tokens;
      t2.prompt_tokens.insert(t2.prompt_tokens.end(), t1_out.begin(),
                              t1_out.end());
      // Ensure first delta token != full_toks[expected_t1_len] so an un-rolled-back
      // overshoot checkpoint at P + expected_t1_len + 1 would MISS L3 cache!
      std::vector<std::int32_t> delta = followup_delta;
      if (delta[0] == full_toks[expected_t1_len]) {
        delta[0] = (delta[0] + 1) % 126 + 1;
      }
      t2.prompt_tokens.insert(t2.prompt_tokens.end(), delta.begin(), delta.end());
      t2.max_new_tokens = 12;

      const auto st_before = rolling_eng->stats();
      const auto t2_rolling = run_engine(*rolling_eng, t2);
      const auto st_after = rolling_eng->stats();
      const auto t2_cold = run_engine(*cold_eng, t2);

      const std::uint64_t restored =
          st_after.prefix_restored_tokens - st_before.prefix_restored_tokens;
      require(restored == base_req.prompt_tokens.size() + t1_out.size(),
              "1-token EOS/stop polluted L3 PostDecode checkpoint: expected restored=" +
                  std::to_string(base_req.prompt_tokens.size() + t1_out.size()) +
                  " got " + std::to_string(restored));
      require(t2_rolling == t2_cold,
              "1-token EOS/stop L3 restored GDN state diverged from cold oracle on Turn 2");
      rolling_eng->shutdown();
    }

    // (c2) Multi-token stop string ([tok[5], tok[6]]) where tok[5] was held back
    //      & fed and tok[6] was speculatively in flight:
    {
      auto rolling_eng = Engine::create(
          make_qwen4_opts(qwen4_fixture, libraries, "position_coupled_v1",
                          64ULL << 20, /*rolling_prefix=*/true));
      SubmitRequest t1 = base_req;
      t1.stop_token_seqs = {{full_toks[5], full_toks[6]}};
      const auto t1_out = run_engine(*rolling_eng, t1);
      const auto t1_cold_out = run_engine(*cold_eng, t1);
      require(t1_out == t1_cold_out && t1_out.size() <= 5U,
              "2-token stop sequence async AR Turn 1 output mismatch");

      SubmitRequest t2 = base_req;
      t2.stop_token_seqs = {{127}};
      t2.prompt_tokens = base_req.prompt_tokens;
      t2.prompt_tokens.insert(t2.prompt_tokens.end(), t1_out.begin(),
                              t1_out.end());
      std::vector<std::int32_t> delta = followup_delta;
      if (t1_out.size() < full_toks.size() &&
          delta[0] == full_toks[t1_out.size()]) {
        delta[0] = (delta[0] + 1) % 126 + 1;
      }
      t2.prompt_tokens.insert(t2.prompt_tokens.end(), delta.begin(), delta.end());
      t2.max_new_tokens = 12;

      const auto st_before = rolling_eng->stats();
      const auto t2_rolling = run_engine(*rolling_eng, t2);
      const auto st_after = rolling_eng->stats();
      const auto t2_cold = run_engine(*cold_eng, t2);

      const std::uint64_t restored =
          st_after.prefix_restored_tokens - st_before.prefix_restored_tokens;
      require(restored == base_req.prompt_tokens.size() + t1_out.size(),
              "2-token stop sequence polluted L3 PostDecode checkpoint: expected restored=" +
                  std::to_string(base_req.prompt_tokens.size() + t1_out.size()) +
                  " got " + std::to_string(restored));
      require(t2_rolling == t2_cold,
              "2-token stop sequence L3 restored GDN state diverged from cold oracle on Turn 2");
      rolling_eng->shutdown();
    }

    // (c3) max_tokens boundary (max_new_tokens = 7) + follow-up Turn 2 L3 cache hit:
    {
      auto rolling_eng = Engine::create(
          make_qwen4_opts(qwen4_fixture, libraries, "position_coupled_v1",
                          64ULL << 20, /*rolling_prefix=*/true));
      SubmitRequest t1 = base_req;
      t1.max_new_tokens = 7;
      const auto t1_out = run_engine(*rolling_eng, t1);
      require(t1_out.size() == 7U &&
                  std::equal(t1_out.begin(), t1_out.end(), full_toks.begin()),
              "max_tokens=7 async AR Turn 1 output mismatch");

      SubmitRequest t2 = base_req;
      t2.prompt_tokens = base_req.prompt_tokens;
      t2.prompt_tokens.insert(t2.prompt_tokens.end(), t1_out.begin(),
                              t1_out.end());
      t2.prompt_tokens.insert(t2.prompt_tokens.end(), followup_delta.begin(),
                              followup_delta.end());
      t2.max_new_tokens = 12;

      const auto st_before = rolling_eng->stats();
      const auto t2_rolling = run_engine(*rolling_eng, t2);
      const auto st_after = rolling_eng->stats();
      const auto t2_cold = run_engine(*cold_eng, t2);

      const std::uint64_t restored =
          st_after.prefix_restored_tokens - st_before.prefix_restored_tokens;
      require(restored >= base_req.prompt_tokens.size() + 6U,
              "max_tokens=7 L3 PostDecode checkpoint did not restore generated prefix");
      require(t2_rolling == t2_cold,
              "max_tokens=7 L3 restored GDN state diverged from cold oracle on Turn 2");
      rolling_eng->shutdown();
    }

    cold_eng->shutdown();
  }
}

void test_phase_temperature_state_and_ar_rollback(
    const std::filesystem::path &qwen4_fixture,
    const std::filesystem::path &libraries) {
  // 1. resolve_tool_call_token_ids: path_overrides, tokenizer_config.json, tokenizer.json, vocab fallback.
  {
    const auto tmp_dir =
        std::filesystem::temp_directory_path() /
        ("omlx_m5_tool_call_ids_" + std::to_string(::getpid()));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    struct DirCleanup {
      std::filesystem::path p;
      ~DirCleanup() {
        std::error_code ec;
        std::filesystem::remove_all(p, ec);
      }
    } cleanup{tmp_dir};

    QwenModelConfig cfg{};
    cfg.vocab_size = 248320;
    LoadOptions opts{};
    // (a) Vocab >= 248070 fallback -> {248058, 248059}
    const auto fb = detail::resolve_tool_call_token_ids(tmp_dir, cfg, opts);
    require(fb.has_value() && fb->first == 248058U && fb->second == 248059U,
            "vocab >= 248070 tool_call fallback mismatch");

    QwenModelConfig small_cfg{};
    small_cfg.vocab_size = 151936;
    require(!detail::resolve_tool_call_token_ids(tmp_dir, small_cfg, opts)
                 .has_value(),
            "vocab < 248070 without tokenizer json should return nullopt");

    // (b) tokenizer.json added_tokens fallback
    {
      std::ofstream out(tmp_dir / "tokenizer.json");
      out << Json{{"added_tokens",
                   Json::array({{{"id", 151657}, {"content", "<tool_call>"}},
                                {{"id", 151658}, {"content", "</tool_call>"}}})}}
                 .dump();
    }
    const auto from_tok_json =
        detail::resolve_tool_call_token_ids(tmp_dir, small_cfg, opts);
    require(from_tok_json.has_value() && from_tok_json->first == 151657U &&
                from_tok_json->second == 151658U,
            "tokenizer.json added_tokens tool_call resolution failed");

    // (c) tokenizer_config.json added_tokens_decoder takes precedence over tokenizer.json
    {
      std::ofstream out(tmp_dir / "tokenizer_config.json");
      out << Json{{"added_tokens_decoder",
                   {{"151601", {{"content", "<tool_call>"}}},
                    {"151602", {{"content", "</tool_call>"}}}}}}
                 .dump();
    }
    const auto from_tok_cfg =
        detail::resolve_tool_call_token_ids(tmp_dir, small_cfg, opts);
    require(from_tok_cfg.has_value() && from_tok_cfg->first == 151601U &&
                from_tok_cfg->second == 151602U,
            "tokenizer_config.json added_tokens_decoder resolution failed");

    // (d) path_overrides takes highest precedence
    opts.path_overrides["tool_call_open_token_id"] = "41";
    opts.path_overrides["tool_call_close_token_id"] = "42";
    const auto from_ov =
        detail::resolve_tool_call_token_ids(tmp_dir, small_cfg, opts);
    require(from_ov.has_value() && from_ov->first == 41U &&
                from_ov->second == 42U,
            "path_overrides tool_call_open/close_token_id resolution failed");
  }

  // 2. PhaseTemperatureState 3-state transitions + Auto PLD gating + pre-index gating.
  {
    const std::optional<std::pair<std::uint32_t, std::uint32_t>> think_ids =
        std::make_pair(100U, 101U);
    const std::optional<std::pair<std::uint32_t, std::uint32_t>> tool_ids =
        std::make_pair(200U, 201U);

    SamplingSpec spec{};
    spec.phase_temp_enabled = true;
    spec.temp_phase_thinking = 0.65F;
    spec.temp_phase_answer = 0.4F;
    spec.temp_phase_tool_call = 0.2F;
    spec.start_in_thinking = true;
    spec.temperature = 0.65F;

    PhaseTemperatureState st{};
    st.init(spec, /*verify_parity_t1=*/false, /*controls_in_thinking=*/false);
    require(st.active && st.in_thinking && !st.in_tool_call,
            "PhaseTemperatureState initial thinking state invalid");
    require(st.should_preindex_auto_pld(/*has_companion=*/true,
                                        spec.temp_phase_tool_call),
            "should_preindex_auto_pld must be true during prefill/<think> when phase-temp active");
    require(!st.should_preindex_auto_pld(/*has_companion=*/false,
                                         spec.temp_phase_tool_call),
            "should_preindex_auto_pld must be false for pure AR without companion");
    require(!st.tool_call_auto_pld_allowed(spec.temperature),
            "Auto PLD must stay off during <think> at T=0.65");

    // <tool_call> inside <think> MUST be ignored!
    require(!st.on_token(200, think_ids, tool_ids, false, spec),
            "<tool_call> inside <think> must not change temperature");
    require(st.in_thinking && !st.in_tool_call &&
                std::abs(spec.temperature - 0.65F) < 1e-6F,
            "<tool_call> inside <think> must be ignored");

    // </think> -> 0.4 (Answer), Auto PLD still false
    require(st.on_token(101, think_ids, tool_ids, false, spec),
            "</think> must transition temperature 0.65 -> 0.4");
    require(!st.in_thinking && !st.in_tool_call &&
                std::abs(spec.temperature - 0.4F) < 1e-6F &&
                !st.tool_call_auto_pld_allowed(spec.temperature),
            "Answer phase must run at 0.4 with Auto PLD off");

    // <tool_call> -> 0.2 (Tool Call), Auto PLD flips false -> true WITHOUT forcing temperature to 0!
    require(st.on_token(200, think_ids, tool_ids, false, spec),
            "<tool_call> must transition temperature 0.4 -> 0.2");
    require(!st.in_thinking && st.in_tool_call &&
                std::abs(spec.temperature - 0.2F) < 1e-6F &&
                st.tool_call_auto_pld_allowed(spec.temperature),
            "<tool_call> phase must enable lossless Auto PLD at T=0.2 without altering temperature to 0");

    // </tool_call> -> 0.4 (Answer), Auto PLD flips true -> false
    require(st.on_token(201, think_ids, tool_ids, false, spec),
            "</tool_call> must transition temperature 0.2 -> 0.4");
    require(!st.in_thinking && !st.in_tool_call &&
                std::abs(spec.temperature - 0.4F) < 1e-6F &&
                !st.tool_call_auto_pld_allowed(spec.temperature),
            "</tool_call> must restore Answer temperature 0.4 and disable Auto PLD");

    // Explicit caller T=0.2 (phase_temp_enabled == false): zero pre-indexing & zero Auto PLD!
    SamplingSpec explicit_t02{};
    explicit_t02.phase_temp_enabled = false;
    explicit_t02.temperature = 0.2F;
    PhaseTemperatureState st_explicit{};
    st_explicit.init(explicit_t02, /*verify_parity_t1=*/false);
    require(!st_explicit.active &&
                !st_explicit.should_preindex_auto_pld(true, 0.2F) &&
                !st_explicit.on_token(200, think_ids, tool_ids, false,
                                      explicit_t02) &&
                !st_explicit.tool_call_auto_pld_allowed(explicit_t02.temperature),
            "explicit T=0.2 must keep phase switching, pre-indexing, and Auto PLD disabled");

    // use_verify_parity_t1() disables phase switching even when phase_temp_enabled == true!
    PhaseTemperatureState st_parity{};
    st_parity.init(spec, /*verify_parity_t1=*/true);
    spec.temperature = 0.65F;
    require(!st_parity.active &&
                !st_parity.on_token(101, think_ids, tool_ids, false, spec) &&
                std::abs(spec.temperature - 0.65F) < 1e-6F,
            "use_verify_parity_t1() must disable phase switching");
  }

  // 3. Real NativeBackend execution:
  //    (a) use_verify_parity_t1() seeded PositionCoupledV1 parity when phase_temp_enabled=true;
  //    (b) live async AR overshoot rollback when phase temperature jumps mid-stream on auto_generated_seed!
  {
    auto run_vec = [](Engine &eng, const SubmitRequest &req) {
      std::vector<std::int32_t> out;
      const auto id = eng.submit(req);
      for (;;) {
        for (const auto &ev : eng.poll_events(100ms)) {
          if (ev.request_id != id)
            continue;
          if (ev.kind == EventKind::tokens) {
            out.insert(out.end(), ev.tokens.begin(), ev.tokens.end());
          } else if (ev.kind == EventKind::finished) {
            return out;
          } else if (ev.kind == EventKind::failed ||
                     ev.kind == EventKind::aborted) {
            throw std::runtime_error("phase temp engine failed: " + ev.error);
          }
        }
      }
    };

    auto baseline_opts =
        make_qwen4_opts(qwen4_fixture, libraries, "position_coupled_v1");
    auto baseline_eng = Engine::create(baseline_opts);
    SubmitRequest ref_req;
    ref_req.prompt_tokens = make_prompt_i32(24, 19, 120);
    ref_req.max_new_tokens = 12;
    ref_req.sampling.temperature = 0.65F;
    ref_req.sampling.top_k = 16;
    ref_req.sampling.top_p = 0.95F;
    ref_req.sampling.seed = 424242ULL;
    ref_req.sampling.explicit_seed = true;
    const auto ref_toks = run_vec(*baseline_eng, ref_req);
    baseline_eng->shutdown();
    require(ref_toks.size() == 12U, "baseline seeded generation size mismatch");

    // Pick actual emitted tokens from ref_toks as </think> and <tool_call> triggers!
    std::uint32_t tok_think_close = std::uint32_t(ref_toks[1]);
    std::uint32_t tok_think_open = (tok_think_close + 1U) % 120U;
    std::uint32_t tok_tool_open = std::uint32_t(ref_toks[4]);
    if (tok_tool_open == tok_think_close || tok_tool_open == tok_think_open) {
      tok_tool_open = (tok_think_close + 2U) % 120U;
    }
    std::uint32_t tok_tool_close = (tok_tool_open + 3U) % 120U;
    if (tok_tool_close == tok_tool_open) {
      tok_tool_close = (tok_tool_open + 1U) % 120U;
    }

    auto phase_opts =
        make_qwen4_opts(qwen4_fixture, libraries, "position_coupled_v1");
    phase_opts.path_overrides["think_open_token_id"] =
        std::to_string(tok_think_open);
    phase_opts.path_overrides["think_close_token_id"] =
        std::to_string(tok_think_close);
    phase_opts.path_overrides["tool_call_open_token_id"] =
        std::to_string(tok_tool_open);
    phase_opts.path_overrides["tool_call_close_token_id"] =
        std::to_string(tok_tool_close);
    auto phase_eng = Engine::create(phase_opts);

    // (a) Explicit seed triggers use_verify_parity_t1() -> phase switching disabled -> 100% bit parity!
    SubmitRequest parity_req = ref_req;
    parity_req.sampling.phase_temp_enabled = true;
    parity_req.sampling.start_in_thinking = true;
    parity_req.sampling.temp_phase_thinking = 0.65F;
    parity_req.sampling.temp_phase_answer = 0.4F;
    parity_req.sampling.temp_phase_tool_call = 0.2F;
    const auto parity_toks = run_vec(*phase_eng, parity_req);
    require(parity_toks == ref_toks,
            "use_verify_parity_t1() failed to disable phase temperature switching under explicit seed");

    // (b) Auto-generated seed enables live phase switching + async AR rollback_in_flight_ar(0U)!
    SubmitRequest live_req = parity_req;
    live_req.sampling.explicit_seed = false;
    live_req.sampling.auto_generated_seed = true;
    const auto live_toks = run_vec(*phase_eng, live_req);
    require(live_toks.size() == 12U,
            "live phase temperature async AR generation failed to complete 12 tokens");
    phase_eng->shutdown();
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 4) {
      throw std::invalid_argument(
          "usage: omlx_m5_decode_feedback_tests QWEN4_FIXTURE LIBRARIES EXEC_FIXTURE");
    }
    const std::filesystem::path qwen4_fixture(argv[1]);
    const std::filesystem::path libraries(argv[2]);
    const std::filesystem::path exec_fixture(argv[3]);

    test_greedy_feedback_parity_and_pld_unlock(qwen4_fixture, libraries,
                                               exec_fixture);
    test_seeded_stochastic_feedback_parity(qwen4_fixture, libraries,
                                           exec_fixture);
    test_overshoot_rollback_kv_gdn_and_l3_prefix(qwen4_fixture, libraries);
    test_phase_temperature_state_and_ar_rollback(qwen4_fixture, libraries);

    std::cout << Json({{"schema", "omlx-m5-decode-feedback-tests-v1"},
                       {"greedy_feedback_parity", true},
                       {"seeded_stochastic_feedback_parity", true},
                       {"overshoot_rollback_kv_gdn_l3", true},
                       {"phase_temperature_and_ar_rollback", true},
                       {"passed", true}})
                     .dump(2)
              << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "decode_feedback_tests FAILED: " << e.what() << '\n';
    return 1;
  }
}
