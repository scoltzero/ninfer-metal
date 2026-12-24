#include <chrono>
#include <cstdint>
#include <filesystem>
#include "omlx_m5/prompt_lookup.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "omlx_m5/engine.h"
#include "omlx_m5/metal.h"
#include "../src/native_request_controls.h"
#include "../src/prefill_command_cost.h"
#include "../src/spec_controller.h"

#include <bit>
#include <cstring>

namespace {

using namespace std::chrono_literals;
using omlx::m5::Engine;
using omlx::m5::EventKind;
using omlx::m5::LoadOptions;
using omlx::m5::SpeculativeBackend;
using omlx::m5::SubmitRequest;
using omlx::m5::TokenEvent;

void expect(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::vector<TokenEvent> collect(Engine &engine, std::uint64_t request_id) {
  const auto deadline = std::chrono::steady_clock::now() + 10s;
  std::vector<TokenEvent> result;
  bool terminal = false;
  while (!terminal && std::chrono::steady_clock::now() < deadline) {
    for (auto &event : engine.poll_events(20ms)) {
      if (event.request_id != request_id) {
        throw std::runtime_error("native backend returned a foreign event");
      }
      terminal = event.kind != EventKind::tokens;
      result.push_back(std::move(event));
    }
  }
  expect(terminal, "native backend request did not terminate");
  return result;
}

std::vector<std::int32_t> emitted(const std::vector<TokenEvent> &events) {
  std::vector<std::int32_t> result;
  for (const auto &event : events) {
    if (event.kind == EventKind::tokens) {
      result.insert(result.end(), event.tokens.begin(), event.tokens.end());
    }
  }
  return result;
}

LoadOptions ar_options(const std::filesystem::path &fixtures,
                       const std::filesystem::path &qwen_metallib,
                       bool control_fixture = false) {
  LoadOptions options;
  const auto real = fixtures.parent_path() / "qwen-execution/affine";
  options.model_dir =
      (control_fixture ? fixtures / "ar-dense-oq" : real / "source").string();
  options.max_context = 1024;
  options.path_overrides["artifact"] =
      (control_fixture ? fixtures / "ar-dense-oq.omlxm5"
                       : real / "model.omlxm5")
          .string();
  options.path_overrides["qwen_ar_metallib"] = qwen_metallib.string();
  return options;
}

void test_ar_native(const std::filesystem::path &fixtures,
                    const std::filesystem::path &qwen_metallib) {
  auto engine = Engine::create(ar_options(fixtures, qwen_metallib));
  SubmitRequest request;
  request.prompt_tokens = {1, 7, 3, 9, 2};
  request.max_new_tokens = 8;
  const auto first = collect(*engine, engine->submit(request));
  const auto first_tokens = emitted(first);
  expect(first.back().kind == EventKind::finished &&
             first.back().finish_reason == "length" && first_tokens.size() == 8,
         "native AR request failed");
  const auto stats = engine->stats();
  expect(stats.backend_kind == "native" && !stats.artifact_id.empty() &&
             !stats.route_table_id.empty() &&
             stats.route_table_id.find(":m4-short") == std::string::npos &&
             stats.actual_t == 1 &&
             stats.actual_m == 1 && stats.actual_k == 0 &&
             stats.kernel_family == "qwen_forward_a16_metal4" &&
             stats.model_execution_kind == "qwen_dense",
         "native AR statistics are incomplete");
  expect(stats.ar_steps == 8 && stats.ar_layer_calls == 16 &&
             stats.ar_host_read_bytes == 32 && stats.short_matrix_calls == 0 &&
             stats.short_lane_calls == 0,
         "native AR did not execute every layer or read only selected tokens");

  {
    auto split_options = ar_options(fixtures, qwen_metallib);
    split_options.path_overrides["attention_split_kv"] = "on";
    auto split = Engine::create(split_options);
    const auto split_tokens = emitted(collect(*split, split->submit(request)));
    expect(split_tokens == first_tokens &&
               split->stats().route_table_id.find(
                   "attention-split-diagnostic-") != std::string::npos,
           "P06 actual Engine split profile changed control output/route");
    split->shutdown();
  }

  request.stop_token_seqs = {{first_tokens.front()}};
  const auto stopped = collect(*engine, engine->submit(request));
  expect(emitted(stopped).empty() && stopped.back().finish_reason == "stop",
         "native token-stop boundary failed");

  request.stop_token_seqs.clear();
  request.sampling.top_k = 512;
  const auto unsupported = collect(*engine, engine->submit(request));
  expect(unsupported.size() == 1 &&
             unsupported.front().kind == EventKind::failed &&
             !unsupported.front().error.empty(),
         "unsupported native request did not fail before first token");
  expect(engine->stats().fallback_reason == "unsupported_sampling",
         "native fallback reason was not exposed");
  engine->shutdown();
}

void test_dflash_native(const std::filesystem::path &fixtures,
                        const std::filesystem::path &qwen_metallib,
                        const std::filesystem::path &draft_artifact,
                        const std::filesystem::path &draft_config,
                        const std::filesystem::path &dflash_metallib) {
  auto options = ar_options(fixtures, qwen_metallib, true);
  options.draft_dir = draft_config.parent_path().string();
  options.speculative.backend = SpeculativeBackend::dflash2;
  options.speculative.draft_tokens = 7;
  options.path_overrides["draft_artifact"] = draft_artifact.string();
  options.path_overrides["dflash2_metallib"] = dflash_metallib.string();
  bool rejected = false;
  try {
    auto engine = Engine::create(options);
  } catch (const std::invalid_argument &error) {
    rejected =
        std::string(error.what()).find("companion/target geometry mismatch") !=
        std::string::npos;
  }
  expect(rejected, "production factory accepted the DFlash control fixture");
}

void test_real_dflash(const std::filesystem::path &fixtures,
                      const std::filesystem::path &library) {
  auto options = ar_options(fixtures, library);
  auto ar = Engine::create(options);
  SubmitRequest request;
  for (int i = 0; i < 33; ++i)
    request.prompt_tokens.push_back((71 * i + 256) % 257);
  request.max_new_tokens = 24;
  auto baseline = emitted(collect(*ar, ar->submit(request)));
  ar->shutdown();
  auto draft = fixtures.parent_path() / "dflash-execution";
  options.draft_dir = (draft / "source").string();
  options.path_overrides["draft_artifact"] = (draft / "model.omlxm5").string();
  options.speculative = {.backend = SpeculativeBackend::dflash2,
                         .draft_tokens = 7};
  auto engine = Engine::create(options);
  auto first = collect(*engine, engine->submit(request));
  expect(first.back().kind == EventKind::finished,
         "real DFlash failed: " + first.back().error);
  expect(emitted(first) == baseline,
         "real DFlash greedy continuation differs from AR");
  {
    auto split_options = options;
    split_options.path_overrides["attention_split_kv"] = "on";
    auto split_engine = Engine::create(split_options);
    const auto split_tokens =
        emitted(collect(*split_engine, split_engine->submit(request)));
    expect(split_tokens == baseline && split_engine->stats().spec_rounds > 0 &&
               split_engine->stats().route_table_id.find(
                   "attention-split-diagnostic-") != std::string::npos,
           "P06 DFlash target split profile changed greedy output");
    split_engine->shutdown();
  }
  auto stats = engine->stats();
  expect(stats.model_execution_kind == "qwen_dense" && stats.spec_rounds > 0 &&
             stats.spec_rounds == stats.spec_target_verify_calls &&
             stats.spec_rounds == stats.spec_replay_calls &&
             stats.ar_steps == 1 && stats.spec_context_rows_projected > 0 &&
             stats.spec_context_rows_reused > 0 &&
             stats.spec_context_rows_launched >=
                 stats.spec_context_rows_projected,
         "real DFlash repeated target forward or missing replay");
  for (int budget = 2; budget <= 9; ++budget) {
    request.max_new_tokens = budget;
    const auto bounded = emitted(collect(*engine, engine->submit(request)));
    expect(bounded == std::vector<std::int32_t>(baseline.begin(),
                                                baseline.begin() + budget),
           "P04 K=0..7 request budget changed greedy continuation");
  }
  request.max_new_tokens = 24;
  expect(stats.route_table_id.find("selector-gpu-") != std::string::npos &&
             stats.route_table_id.find(":m4-short") == std::string::npos &&
             stats.spec_host_read_bytes > 0 &&
             stats.spec_host_read_bytes < stats.spec_rounds * 6000,
         "P03 production selector route/readback mismatch");
  request.stop_token_seqs = {{baseline[4], baseline[5], baseline[6]}};
  auto stopped = collect(*engine, engine->submit(request));
  expect(stopped.back().finish_reason == "stop" &&
             emitted(stopped) == std::vector<std::int32_t>(
                                     baseline.begin(), baseline.begin() + 4),
         "DFlash stop sequence across rounds failed");
  request.stop_token_seqs.clear();
  request.max_new_tokens = 512;
  auto id = engine->submit(request);
  expect(engine->cancel(id), "cancel not accepted");
  expect(collect(*engine, id).back().kind == EventKind::aborted,
         "DFlash cancel failed");
  request.max_new_tokens = 24;
  expect(emitted(collect(*engine, engine->submit(request))) == baseline,
         "DFlash reset after cancel failed");
  request.sampling = {
      .temperature = 0.7F, .top_p = 0.9F, .top_k = 16, .seed = 123};
  auto sampled = emitted(collect(*engine, engine->submit(request)));
  expect(sampled.size() == 24 &&
             emitted(collect(*engine, engine->submit(request))) == sampled,
         "DFlash seeded sampling failed");
  {
    auto gpu_fresh = Engine::create(options);
    const auto new_tokens =
        emitted(collect(*gpu_fresh, gpu_fresh->submit(request)));
    const auto gpu_stats = gpu_fresh->stats();
    auto cpu_options = options;
    cpu_options.path_overrides["target_verify_selector"] = "cpu";
    auto cpu_engine = Engine::create(cpu_options);
    const auto old = emitted(collect(*cpu_engine, cpu_engine->submit(request)));
    const auto cpu_stats = cpu_engine->stats();
    expect(old == sampled && new_tokens == sampled &&
               cpu_stats.route_table_id.find("verify-cpu-diagnostic") !=
                   std::string::npos &&
               gpu_stats.route_table_id.find("verify-gpu-") !=
                   std::string::npos &&
               gpu_stats.spec_verify_selector_gpu_ms > 0 &&
               cpu_stats.spec_verify_selector_gpu_ms == 0 &&
               cpu_stats.spec_host_read_bytes > gpu_stats.spec_host_read_bytes,
           "P04 actual request CPU/GPU verify A/B differs");
    gpu_fresh->shutdown();
    cpu_engine->shutdown();
  }
  engine->shutdown();
}

void test_prompt_lookup_tree_fork() {
  using omlx::m5::PromptLookupDrafter;
  PromptLookupDrafter pld;
  // Two repeated 6-gram contexts [10,11,12,13,14,15] with diverging continuations
  // (branching_at_zero): [20,21,22,23] vs [30,31,32,33].
  const std::vector<std::uint32_t> prompt_branch0{
      1,  2,  3,  10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24,
      50, 51, 52, 10, 11, 12, 13, 14, 15, 30, 31, 32, 33, 34,
      90, 91, 92, 10, 11, 12, 13, 14};
  pld.ingest_prompt(prompt_branch0);
  std::vector<std::uint32_t> lin_draft;
  const auto lin_prop = pld.propose_with_meta(prompt_branch0, 15U, 8U, lin_draft);
  expect(lin_prop.count == 0U && lin_draft.empty(),
         "linear PLD should still discard branching_at_zero");

  std::vector<std::uint32_t> tree_draft;
  const auto tree_prop = pld.propose_for_tree(prompt_branch0, 15U, 8U, tree_draft);
  expect(tree_prop.primary.count >= 5U && tree_prop.primary.matched_order == 6U &&
             tree_draft[0] == 30U && tree_draft[1] == 31U &&
             tree_prop.alt.count >= 5U && tree_prop.alt_fork_depth == 0U &&
             tree_prop.alt_tokens[0] == 20U && tree_prop.alt_tokens[1] == 21U,
         "WI8B.2 propose_for_tree branching_at_zero mismatch");

  // Downstream fork at depth 2: [100..105] -> [200,201,202,203] vs [200,201,302,303].
  PromptLookupDrafter pld_ds;
  const std::vector<std::uint32_t> prompt_ds{
      100, 101, 102, 103, 104, 105, 200, 201, 202, 203, 204,
      400, 401, 100, 101, 102, 103, 104, 105, 200, 201, 302, 303, 304,
      500, 501, 100, 101, 102, 103, 104};
  pld_ds.ingest_prompt(prompt_ds);
  std::vector<std::uint32_t> ds_draft;
  const auto ds_prop = pld_ds.propose_for_tree(prompt_ds, 105U, 8U, ds_draft);
  expect(ds_prop.primary.count >= 5U && ds_draft[0] == 200U &&
             ds_draft[1] == 201U && ds_draft[2] == 302U &&
             ds_prop.alt.count >= 3U && ds_prop.alt_fork_depth == 2U &&
             ds_prop.alt_tokens[0] == 202U && ds_prop.alt_tokens[1] == 203U,
         "WI8B.2 propose_for_tree downstream fork mismatch");

  // 3-gram & 24-gram Suffix Automaton + immunity to 4-gram reject_table poisoning.
  PromptLookupDrafter pld_sam;
  std::vector<std::uint32_t> long_seq{7, 8, 9, 77, 88, 99};
  for (std::uint32_t i = 0U; i < 30U; ++i) {
    long_seq.push_back(1000U + i);
  }
  long_seq.push_back(555U);
  // Query 3-gram [7, 8] + anchor=9 -> [77, 88, 99, ...]
  long_seq.push_back(7U);
  long_seq.push_back(8U);
  pld_sam.ingest_prompt(long_seq);
  std::vector<std::uint32_t> sam3_draft;
  const auto sam3 = pld_sam.propose_for_tree(long_seq, 9U, 8U, sam3_draft);
  expect(sam3.primary.matched_order == 3U && sam3.primary.count >= 3U &&
             sam3_draft[0] == 77U && sam3_draft[1] == 88U &&
             sam3_draft[2] == 99U,
         "SAM 3-gram lookup mismatch");

  // Poison 4-gram [1005, 1006, 1007, 1008] -> 1009 in legacy reject_table,
  // then verify 24-gram SAM match still returns full unbroken 15-token chain!
  const std::array<std::uint32_t, 4> poison_ctx{1005U, 1006U, 1007U, 1008U};
  pld_sam.record_rejection(poison_ctx, 1009U);
  for (std::uint32_t i = 0U; i < 23U; ++i) {
    long_seq.push_back(1000U + i);
  }
  std::vector<std::uint32_t> sam24_draft;
  const auto sam24 =
      pld_sam.propose_for_tree(long_seq, 1023U, 15U, sam24_draft);
  expect(sam24.primary.matched_order == 24U && sam24.primary.count >= 7U &&
             sam24_draft[0] == 1024U && sam24_draft[5] == 1029U &&
             sam24_draft[6] == 555U,
         "SAM 24-gram lookup mismatch");

  // Also test full mid-chain immunity across poisoned 1009:
  std::vector<std::uint32_t> seq_mid = long_seq;
  seq_mid.resize(seq_mid.size() - 23U);
  for (std::uint32_t i = 0U; i < 6U; ++i) {
    seq_mid.push_back(1000U + i);
  }
  std::vector<std::uint32_t> sam7_draft;
  const auto sam7 = pld_sam.propose_for_tree(seq_mid, 1006U, 15U, sam7_draft);
  expect(sam7.primary.matched_order == 7U && sam7.primary.count == 15U &&
             sam7_draft[2] == 1009U,
         "SAM mid-chain should not be truncated by 4-gram reject_table");

  const std::array<std::int32_t, 4> lic{1007, 1008, 1009, 9999};
  pld_sam.observe_tree_round(
      7U, std::span<const std::uint32_t>(sam7_draft.data(), 6U), lic);
  const std::uint32_t packed = pld_sam.pack_tree_empirical_counts(7U);
  expect((packed & 0xFFU) == 1U && ((packed >> 8U) & 0xFFU) == 1U &&
             ((packed >> 16U) & 0xFFU) == 2U && ((packed >> 24U) & 0xFFU) == 3U,
         "SAM empirical observation packing mismatch");
}

// [MODEL:Qwen4-35B-A3B] Stage 5B (WI-D4): Synthetic GrammarConstraint forcing
// deterministic multi-token chains across committed positions.
class ScriptedForcedGrammar final : public omlx::m5::GrammarConstraint {
public:
  struct Segment {
    std::size_t start_pos = 0U;
    std::vector<std::uint32_t> tokens;
  };

  ScriptedForcedGrammar(std::uint32_t vocab_size, std::vector<Segment> segments)
      : vocab_size_(vocab_size),
        words_((static_cast<std::size_t>(vocab_size) + 31U) / 32U),
        segments_(std::move(segments)) {}

  [[nodiscard]] std::size_t mask_words() const noexcept override {
    return words_;
  }
  [[nodiscard]] bool is_active() const noexcept override { return true; }
  [[nodiscard]] bool is_terminated() const noexcept override { return false; }

  void fill_lookahead_bitmasks(
      std::span<const std::int32_t> draft_tokens,
      std::span<std::uint32_t> out_words,
      std::uint32_t &out_active_rows_bitmask) override {
    out_active_rows_bitmask = 0U;
    const std::size_t rows = std::min<std::size_t>(1U + draft_tokens.size(), 32U);
    std::size_t pos = committed_pos_;
    for (std::size_t r = 0U; r < rows; ++r) {
      const auto forced = forced_at(pos);
      if (forced.has_value()) {
        auto *row = out_words.data() + r * words_;
        std::fill_n(row, words_, 0U);
        const std::uint32_t tok = *forced;
        row[tok >> 5U] = std::uint32_t{1U} << (tok & 31U);
        out_active_rows_bitmask |= (std::uint32_t{1U} << r);
      }
      if (r < draft_tokens.size()) {
        if (forced.has_value() &&
            std::uint32_t(draft_tokens[r]) != *forced) {
          break;
        }
        ++pos;
      }
    }
  }

  void accept_committed(
      std::span<const std::int32_t> committed_tokens) override {
    committed_pos_ += committed_tokens.size();
  }

private:
  [[nodiscard]] std::optional<std::uint32_t> forced_at(std::size_t pos) const {
    for (const auto &seg : segments_) {
      if (pos >= seg.start_pos && pos < seg.start_pos + seg.tokens.size()) {
        return seg.tokens[pos - seg.start_pos];
      }
    }
    return std::nullopt;
  }

  std::uint32_t vocab_size_ = 0U;
  std::size_t words_ = 0U;
  std::size_t committed_pos_ = 0U;
  std::vector<Segment> segments_;
};

void test_dflash_forced_grammar_skip(const std::filesystem::path &fixtures,
                                     const std::filesystem::path &library) {
  using omlx::m5::GrammarConstraint;
  using omlx::m5::SamplingSpec;
  using omlx::m5::StatsReport;
  using omlx::m5::ThinkingBudget;
  auto base_opts = ar_options(fixtures, library);
  base_opts.sampling_contract = "position_coupled_v1";
  auto draft = fixtures.parent_path() / "dflash-execution";
  auto df_opts = base_opts;
  df_opts.draft_dir = (draft / "source").string();
  df_opts.path_overrides["draft_artifact"] = (draft / "model.omlxm5").string();
  df_opts.speculative = {.backend = SpeculativeBackend::dflash2,
                         .draft_tokens = 7};

  const std::vector<ScriptedForcedGrammar::Segment> segs{
      {.start_pos = 1U, .tokens = {11U, 12U, 13U, 14U}},
      {.start_pos = 7U, .tokens = {21U, 22U, 23U}},
  };
  const std::vector<ScriptedForcedGrammar::Segment> single_seg{
      {.start_pos = 1U, .tokens = {11U}},
  };

  std::vector<std::int32_t> prompt;
  for (int i = 0; i < 33; ++i) {
    prompt.push_back((71 * i + 256) % 257);
  }

  auto run_once = [&](const LoadOptions &opts, bool disable_skip,
                      const SubmitRequest &req_tmpl,
                      std::shared_ptr<GrammarConstraint> gc)
      -> std::pair<std::vector<std::int32_t>, StatsReport> {
    if (disable_skip) {
      setenv("OMLX_M5_DISABLE_Q4_S10_GRAMMAR_SKIP_DRAFT", "1", 1);
    } else {
      unsetenv("OMLX_M5_DISABLE_Q4_S10_GRAMMAR_SKIP_DRAFT");
    }
    auto eng = Engine::create(opts);
    SubmitRequest req = req_tmpl;
    req.grammar_constraint = std::move(gc);
    auto ev = collect(*eng, eng->submit(req));
    expect(ev.back().kind == EventKind::finished,
           "forced grammar test failed: " + ev.back().error);
    auto st = eng->stats();
    eng->shutdown();
    unsetenv("OMLX_M5_DISABLE_Q4_S10_GRAMMAR_SKIP_DRAFT");
    return {emitted(ev), st};
  };

  // 1) Multi-token forced grammar chains: greedy (T=0) and sampled (T=0.6, seed=42).
  for (const float temp : {0.0F, 0.6F}) {
    SubmitRequest req;
    req.prompt_tokens = prompt;
    req.max_new_tokens = 18;
    req.sampling = (temp == 0.0F)
                       ? SamplingSpec{}
                       : SamplingSpec{.temperature = 0.6F,
                                      .top_p = 0.95F,
                                      .top_k = 16,
                                      .seed = 42};
    const auto [ar_toks, ar_st] = run_once(
        base_opts, false, req,
        std::make_shared<ScriptedForcedGrammar>(257U, segs));
    (void)ar_st;
    const auto [on_toks, on_st] = run_once(
        df_opts, false, req,
        std::make_shared<ScriptedForcedGrammar>(257U, segs));
    const auto [off_toks, off_st] = run_once(
        df_opts, true, req,
        std::make_shared<ScriptedForcedGrammar>(257U, segs));
    expect(on_toks == off_toks && on_toks == ar_toks,
           "Stage 5B forced grammar E-class output mismatch at T=" +
               std::to_string(temp));
    expect(on_toks[1] == 11 && on_toks[2] == 12 && on_toks[3] == 13 &&
               on_toks[4] == 14 && on_toks[7] == 21 && on_toks[8] == 22 &&
               on_toks[9] == 23,
           "Stage 5B forced grammar tokens not emitted at expected positions");
    expect(on_st.spec_forced_draft_skip_rounds >= 2U &&
               on_st.spec_forced_draft_skip_tokens >= 7U &&
               off_st.spec_forced_draft_skip_rounds == 0U &&
               (on_st.spec_draft_v1_rounds + on_st.spec_draft_v2_rounds) <
                   (off_st.spec_draft_v1_rounds + off_st.spec_draft_v2_rounds),
           "Stage 5B did not skip expected DFlash2 rounds at T=" +
               std::to_string(temp));
  }

  // 2) Single forced token (m == 1) must NOT skip draft (no skip counter bump).
  {
    SubmitRequest req;
    req.prompt_tokens = prompt;
    req.max_new_tokens = 12;
    const auto [on_toks, on_st] = run_once(
        df_opts, false, req,
        std::make_shared<ScriptedForcedGrammar>(257U, single_seg));
    const auto [off_toks, off_st] = run_once(
        df_opts, true, req,
        std::make_shared<ScriptedForcedGrammar>(257U, single_seg));
    expect(on_toks == off_toks && on_toks[1] == 11 &&
               on_st.spec_forced_draft_skip_rounds == 0U &&
               off_st.spec_forced_draft_skip_rounds == 0U,
           "Stage 5B m==1 forced token mismatch or unexpected draft skip");
  }

  // 3) ThinkingBudget forced close sequence of length 3 skips draft cleanly.
  {
    SubmitRequest req;
    req.prompt_tokens = prompt;
    req.max_new_tokens = 12;
    req.thinking_budget = ThinkingBudget{
        .budget = 2,
        .start_in_thinking = true,
        .start_token_ids = {30},
        .end_token_ids = {32},
        .force_token_ids = {31, 32, 33},
    };
    const auto [on_toks, on_st] = run_once(df_opts, false, req, nullptr);
    const auto [off_toks, off_st] = run_once(df_opts, true, req, nullptr);
    expect(on_toks == off_toks &&
               on_st.spec_forced_draft_skip_rounds >= 1U &&
               on_st.spec_forced_draft_skip_tokens >= 3U &&
               off_st.spec_forced_draft_skip_rounds == 0U,
           "Stage 5B ThinkingBudget forced chain skip mismatch");
  }

  // 4) Cost-aware skip gate on realistic Qwen4-35B-A3B geometry.
  {
    using omlx::m5::detail::AdaptiveSpecController;
    using omlx::m5::detail::SpecControllerConfig;
    using omlx::m5::detail::SpecSlotQuery;
    SpecControllerConfig cfg;
    cfg.is_qwen4_exp = true;
    cfg.hidden_size = 2048U;
    cfg.num_layers = 40U;
    cfg.full_attn_layers = 10U;
    cfg.num_experts = 256U;
    cfg.experts_per_token = 8U;
    cfg.draft_is_dflash2 = true;
    cfg.draft_is_q8 = true;
    cfg.gpu_cores = 80U;
    cfg.max_draft_tokens = 7U;
    AdaptiveSpecController ctl(cfg);
    ctl.reset_slot(0U, 0.0F);
    const SpecSlotQuery q{.slot = 0U,
                          .max_k = 7U,
                          .context_tokens = 1024U,
                          .temperature = 0.0F};
    expect(!ctl.should_skip_draft_for_forced_chain(q, 1U, false),
           "skip gate must not skip m=1");
    expect(!ctl.should_skip_draft_for_forced_chain(q, 2U, false),
           "skip gate must not skip m=2 at T=0 warmup");
    expect(ctl.should_skip_draft_for_forced_chain(q, 4U, false),
           "skip gate should skip m=4 at T=0 warmup");
    expect(ctl.should_skip_draft_for_forced_chain(q, 5U, false),
           "skip gate should skip m=5 at T=0 warmup");
    expect(ctl.should_skip_draft_for_forced_chain(q, 7U, false),
           "skip gate should skip m=7 at T=0 warmup");
    expect(ctl.should_skip_draft_for_forced_chain(q, 2U, true),
           "skip gate must skip m=2 for ThinkingBudget");
  }
}

void test_request_sampler_vocab_padding_masked(
    const std::filesystem::path &library) {
  using omlx::m5::GpuSamplingOptions;
  using omlx::m5::MetalContext;
  using omlx::m5::SamplingContract;
  using omlx::m5::detail::RequestGpuSampler;
  auto ctx = MetalContext::create();
  constexpr std::uint32_t kVocab = 257U;  // > 32 -> mask_words_per_row_ = 9
  constexpr std::size_t kShortWords = 1U; // tokens 0..31 valid, 32..256 padding
  constexpr std::uint32_t kAllowedTok = 5U;

  auto float_to_bf16 = [](float v) -> std::uint16_t {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
    return static_cast<std::uint16_t>(bits >> 16U);
  };
  std::vector<std::uint16_t> host_logits(kVocab, float_to_bf16(0.0F));
  host_logits[kAllowedTok] = float_to_bf16(1.0F);
  // Simulate unmasked padding tokens >= kShortWords*32 with huge logits.
  for (std::uint32_t t = 32U; t < kVocab; ++t) {
    host_logits[t] = float_to_bf16(20.0F);
  }
  auto raw_buf = ctx.make_buffer(std::uint64_t(kVocab) * 2ULL);
  raw_buf.write(std::as_bytes(std::span<const std::uint16_t>(host_logits)));

  const auto lib_dir = library.parent_path();
  RequestGpuSampler sampler(ctx, lib_dir, raw_buf, kVocab, 0U);
  const std::vector<std::uint32_t> short_mask{1U << kAllowedTok};
  const std::array<std::array<std::uint32_t, 2>, 1> ranges{{{0U, 0U}}};

  for (const float temp : {0.0F, 0.6F}) {
    GpuSamplingOptions opts;
    opts.temperature = temp;
    opts.top_k = (temp > 0.0F) ? 20U : 1U;
    opts.top_p = 1.0F;
    opts.seed = (temp > 0.0F) ? 42ULL : 0ULL;
    opts.contract = SamplingContract::PositionCoupledV1;
    const auto row = omlx::m5::make_position_sampling_row(
        omlx::m5::make_target_coupling_key(opts,
                                           SamplingContract::PositionCoupledV1),
        1ULL, true);

    const auto r_sample = sampler.sample(std::span(&row, 1), ranges, {}, 0U,
                                         short_mask, kShortWords, 1U);
    expect(r_sample.tokens.size() == 1U && r_sample.tokens[0] == kAllowedTok,
           "RequestGpuSampler::sample leaked out-of-vocab padding token at T=" +
               std::to_string(temp) +
               " got=" + std::to_string(r_sample.tokens[0]));

    const auto r_cached = sampler.sample_cached(
        row, std::as_bytes(std::span<const std::uint16_t>(host_logits)), {},
        short_mask, kShortWords, 1U);
    expect(r_cached.tokens.size() == 1U && r_cached.tokens[0] == kAllowedTok,
           "RequestGpuSampler::sample_cached leaked out-of-vocab padding token "
           "at T=" +
               std::to_string(temp) +
               " got=" + std::to_string(r_cached.tokens[0]));
  }
}

void test_prefill_command_cost_stage6a() {
  using omlx::m5::CommandAttentionReach;
  using omlx::m5::PrefillCommandCost;
  using CutCause = PrefillCommandCost::CutCause;

  const CommandAttentionReach q4_reach{
      .full_attention_layers = 10U,
      .window_tokens = 0U,
      .dense_history_tokens = 2048U,
      .selected_tokens = 2048U,
      .block_tokens = 4U,
      .include_indexer_pairs = true,
  };
  expect(PrefillCommandCost::kDefaultDecodeGapMs == 250.0 &&
             PrefillCommandCost::kDefaultDecodeShare == 0.90,
         "Stage 6A default decode gap/share mismatch");

  // 1. Unmeasured cold start returns floor=512.
  {
    PrefillCommandCost model(q4_reach);
    expect(!model.has_observations(), "fresh model must have no observations");
    const auto cold = model.cut_rows(0U, 16384U, 4096U, 300.0, 512U);
    expect(cold.rows == 512U && cold.cause == CutCause::UnmeasuredFloor,
           "unmeasured cold start should return 512 UnmeasuredFloor, got " +
               std::to_string(cold.rows));

    // Sub-64 observations must be ignored.
    model.observe(0U, 32U, 50.0);
    expect(!model.has_observations(), "sub-64 observation must be ignored");
  }

  // 2. Online linear fit & 64-tok alignment (synthetic M5U-like Qwen4).
  {
    PrefillCommandCost model(q4_reach);
    for (int i = 0; i < 12; ++i) {
      const std::uint32_t rows = (i % 2 == 0) ? 512U : 4096U;
      const double ms = 30.0 + 0.072 * double(rows);
      model.observe(0U, rows, ms);
    }
    const auto c250 = model.cut_rows(0U, 16384U, 4096U, 250.0, 512U);
    expect(c250.rows % 64U == 0U && c250.rows >= 2560U && c250.rows <= 3200U,
           "expected 64-aligned cut in [2560, 3200] for gap=250ms, got " +
               std::to_string(c250.rows));
    const auto c300 = model.cut_rows(0U, 16384U, 4096U, 300.0, 512U);
    expect(c300.rows % 64U == 0U && c300.rows > c250.rows && c300.rows <= 4096U,
           "expected gap=300ms cut > gap=250ms cut and <= 4096, got " +
               std::to_string(c300.rows));
  }

  // 2b. Slow hardware clamps to floor=512 (CutCause::Floor).
  {
    PrefillCommandCost slow(q4_reach);
    for (int i = 0; i < 10; ++i) {
      const std::uint32_t rows = (i % 2 == 0) ? 512U : 2048U;
      slow.observe(0U, rows, 100.0 + 0.8 * double(rows));
    }
    const auto cslow = slow.cut_rows(0U, 16384U, 4096U, 300.0, 512U);
    expect(cslow.rows == 512U && cslow.cause == CutCause::Floor,
           "slow hardware should clamp to 512 Floor, got " +
               std::to_string(cslow.rows));
  }

  // 3. Deep-context shrinking tracks indexer pairs across 0..200K.
  {
    PrefillCommandCost deep(q4_reach);
    for (int i = 0; i < 20; ++i) {
      const std::uint64_t pos = std::uint64_t(i % 4) * 65536ULL;
      const std::uint32_t rows = (i % 2 == 0) ? 1024U : 3072U;
      const std::uint64_t pairs =
          omlx::m5::compute_prefill_attention_pairs(q4_reach, pos, rows);
      const double ms = 25.0 + 0.065 * double(rows) + 1.2e-7 * double(pairs);
      deep.observe(pos, rows, ms);
    }
    const auto near_cut = deep.cut_rows(0U, 16384U, 4096U, 250.0, 512U);
    const auto far_cut = deep.cut_rows(196608U, 16384U, 4096U, 250.0, 512U);
    expect(near_cut.rows % 64U == 0U && far_cut.rows % 64U == 0U &&
               far_cut.rows >= 512U && far_cut.rows < near_cut.rows,
           "deep-context cut should shrink below pos=0 cut: near=" +
               std::to_string(near_cut.rows) +
               " far=" + std::to_string(far_cut.rows));
  }

  // 4. Tail smoothing, <64 sliver avoidance, natural <64 prompt, unaligned pos.
  {
    PrefillCommandCost model(q4_reach);
    for (int i = 0; i < 12; ++i) {
      const std::uint32_t rows = (i % 2 == 0) ? 512U : 4096U;
      model.observe(0U, rows, 30.0 + 0.072 * double(rows));
    }
    const auto base = model.cut_rows(0U, 16384U, 4096U, 250.0, 512U);
    // Whole rest: 5% over unit and <= most.
    const std::uint32_t rem_whole =
        std::min<std::uint32_t>(4096U, base.rows + 128U);
    const auto whole = model.cut_rows(0U, rem_whole, 4096U, 250.0, 512U);
    expect(whole.rows == rem_whole && whole.cause == CutCause::Rest,
           "expected whole rest within kWholeRest, got " +
               std::to_string(whole.rows));

    // Balanced half split: remaining = 3200 with fits ~3008 -> ~1600.
    const auto half = model.cut_rows(0U, 3200U, 2048U, 250.0, 512U);
    expect(half.cause == CutCause::HalfRest && half.rows == 1600U,
           "expected balanced HalfRest=1600, got " +
               std::to_string(half.rows));

    // Avoid <64 trailing sliver when remaining > most.
    const auto base_capped = model.cut_rows(0U, 16384U, 2048U, 250.0, 512U);
    const std::uint32_t rem_sliver = base_capped.rows + 32U;
    const auto nosliver =
        model.cut_rows(0U, rem_sliver, base_capped.rows, 250.0, 512U);
    expect(nosliver.rows % 64U == 0U && rem_sliver - nosliver.rows >= 64U,
           "expected sliver trim leaving >=64 tail, got cut=" +
               std::to_string(nosliver.rows) +
               " rem=" + std::to_string(rem_sliver));

    // Natural <64 prompt runs whole without inflating.
    const auto tiny = model.cut_rows(0U, 40U, 4096U, 250.0, 512U);
    expect(tiny.rows == 40U && tiny.cause == CutCause::Rest,
           "natural <64 prompt must run whole");

    // Unaligned pos=100 snaps non-final cut to 64-tok KV boundary.
    const auto unal = model.cut_rows(100U, 16384U, 4096U, 250.0, 512U);
    expect((100U + unal.rows) % 64U == 0U && unal.rows >= 64U,
           "unaligned cut must land on 64-tok boundary, got " +
               std::to_string(unal.rows));
  }

  // 5. Outlier spike resistance via kMostOverPrice=2.0.
  {
    PrefillCommandCost model(q4_reach);
    for (int i = 0; i < 12; ++i) {
      const std::uint32_t rows = (i % 2 == 0) ? 512U : 4096U;
      model.observe(0U, rows, 30.0 + 0.072 * double(rows));
    }
    const auto before = model.cut_rows(0U, 16384U, 4096U, 250.0, 512U);
    model.observe(0U, 3072U, 2500.0); // 10x stall spike
    const auto after = model.cut_rows(0U, 16384U, 4096U, 250.0, 512U);
    expect(after.rows >= 1536U && after.rows <= before.rows,
           "outlier spike should be damped without collapsing to 512: before=" +
               std::to_string(before.rows) +
               " after=" + std::to_string(after.rows));
  }
}

void test_request_control_state_penalties() {
  using omlx::m5::detail::RequestControlState;
  using omlx::m5::detail::RequestPenaltyToken;
  auto find_tok = [](const std::vector<RequestPenaltyToken> &entries,
                     std::uint32_t tok) -> const RequestPenaltyToken * {
    for (const auto &e : entries) {
      if (e.token == tok)
        return &e;
    }
    return nullptr;
  };

  // 1. Presence/frequency penalties must apply to all completion tokens beyond
  //    the old 20-token window, never leak prompt tokens, and isolate trial copies.
  {
    SubmitRequest req;
    req.prompt_tokens = {1, 2, 3};
    req.sampling.presence_penalty = 1.5F;
    req.sampling.frequency_penalty = 0.25F;
    req.sampling.repetition_penalty = 1.0F;
    RequestControlState ctrl(req, 512U);
    std::vector<RequestPenaltyToken> entries;
    ctrl.append_penalties(entries);
    expect(entries.empty(),
           "presence/frequency penalties must not include prompt tokens before generation");

    ctrl.accept(10);
    ctrl.accept(10);
    for (std::int32_t t = 100; t < 130; ++t) {
      ctrl.accept(t);
    }
    entries.clear();
    ctrl.append_penalties(entries);
    expect(find_tok(entries, 1) == nullptr && find_tok(entries, 2) == nullptr &&
               find_tok(entries, 3) == nullptr,
           "prompt tokens must stay absent from presence/frequency penalties");
    const auto *p10 = find_tok(entries, 10);
    expect(p10 != nullptr && std::abs(p10->presence - 1.5F) < 1e-6F &&
               std::abs(p10->frequency - 0.5F) < 1e-6F,
           "generated token beyond 20-token window must keep full presence/frequency penalty");
    expect(entries.size() == 31U,
           "expected exactly 31 unique completion tokens in penalties");

    auto trial = ctrl;
    trial.accept(10);
    std::vector<RequestPenaltyToken> trial_entries;
    trial.append_penalties(trial_entries);
    const auto *tp10 = find_tok(trial_entries, 10);
    expect(tp10 != nullptr && std::abs(tp10->frequency - 0.75F) < 1e-6F,
           "speculative trial copy must accumulate frequency penalty locally");
    entries.clear();
    ctrl.append_penalties(entries);
    const auto *mp10 = find_tok(entries, 10);
    expect(mp10 != nullptr && std::abs(mp10->frequency - 0.5F) < 1e-6F,
           "speculative trial copy must not mutate master completion counts");
  }

  // 2. Combined repetition_penalty (windowed, includes prompt tail) and
  //    presence_penalty (unbounded completion-only) must stay cleanly separated.
  {
    SubmitRequest req;
    req.prompt_tokens = {1, 2, 3};
    req.sampling.repetition_penalty = 1.2F;
    req.sampling.repetition_context_size = 2;
    req.sampling.presence_penalty = 1.0F;
    req.sampling.frequency_penalty = 0.0F;
    RequestControlState ctrl(req, 512U);
    std::vector<RequestPenaltyToken> entries;
    ctrl.append_penalties(entries);
    const auto *p3 = find_tok(entries, 3);
    expect(p3 != nullptr && std::abs(p3->repetition - 1.2F) < 1e-6F &&
               std::abs(p3->presence - 0.0F) < 1e-6F,
           "prompt token in repetition window must have repetition penalty only");
    expect(find_tok(entries, 1) == nullptr && find_tok(entries, 2) != nullptr,
           "repetition window must honor repetition_context_size=2");

    ctrl.accept(10);
    ctrl.accept(11);
    ctrl.accept(12);
    entries.clear();
    ctrl.append_penalties(entries);
    expect(find_tok(entries, 3) == nullptr,
           "evicted prompt token must leave repetition_penalty window");
    const auto *g10 = find_tok(entries, 10);
    expect(g10 != nullptr && std::abs(g10->presence - 1.0F) < 1e-6F &&
               std::abs(g10->repetition - 1.0F) < 1e-6F,
           "evicted generated token must keep presence_penalty without repetition_penalty");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 6) {
      throw std::invalid_argument(
          "usage: omlx_m5_b6_native_backend_tests TARGET_FIXTURES "
          "QWEN_METALLIB DRAFT_ARTIFACT DRAFT_CONFIG DFLASH_METALLIB");
    }
    test_prefill_command_cost_stage6a();
    test_prompt_lookup_tree_fork();
    test_request_control_state_penalties();
    test_ar_native(argv[1], argv[2]);
    test_real_dflash(argv[1], argv[2]);
    test_dflash_forced_grammar_skip(argv[1], argv[2]);
    test_request_sampler_vocab_padding_masked(argv[2]);
    test_dflash_native(argv[1], argv[2], argv[3], argv[4], argv[5]);
    std::cout << "B6 native backend tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "B6 native backend failure: " << error.what() << '\n';
    return 1;
  }
}
