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
             !stats.route_table_id.empty() && stats.actual_t == 1 &&
             stats.actual_m == 1 && stats.actual_k == 0 &&
             stats.kernel_family == "qwen_forward_a16_metal4" &&
             stats.model_execution_kind == "qwen_dense",
         "native AR statistics are incomplete");
  expect(stats.ar_steps == 8 && stats.ar_layer_calls == 16 &&
             stats.ar_host_read_bytes == 32 && stats.short_matrix_calls == 0 &&
             stats.short_lane_calls == 0,
         "native AR did not execute every layer or read only selected tokens");

  auto legacy_options = ar_options(fixtures, qwen_metallib);
  legacy_options.path_overrides["m4_short_routes"] = "off";
  auto legacy = Engine::create(legacy_options);
  const auto legacy_tokens = emitted(collect(*legacy, legacy->submit(request)));
  expect(legacy_tokens == first_tokens &&
             legacy->stats().route_table_id.find(":m4-short-off") !=
                 std::string::npos,
         "forced legacy short route changed model output or identity");
  legacy->shutdown();

  if (omlx::m5::MetalContext::create()
          .capabilities()
          .profile.probe.apple_gpu_family >= 9) {
    auto split_options = ar_options(fixtures, qwen_metallib);
    split_options.path_overrides["attention_split_kv"] = "on";
    auto split = Engine::create(split_options);
    const auto split_tokens = emitted(collect(*split, split->submit(request)));
    expect(split_tokens == first_tokens &&
               split->stats().route_table_id.find(
                   "attention-split-diagnostic-") != std::string::npos,
           "P06 actual Engine split profile changed control output/route");
    split->shutdown();

    auto short_on_options = ar_options(fixtures, qwen_metallib);
    short_on_options.path_overrides["m4_short_routes"] = "on";
    auto short_on = Engine::create(short_on_options);
    expect(emitted(collect(*short_on, short_on->submit(request))) ==
                   first_tokens &&
               short_on->stats().route_table_id.find(":m4-short-on") !=
                   std::string::npos,
           "explicit m4_short_routes=on failed on Apple9+ GPU");
    short_on->shutdown();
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
  const bool gpu_capable = omlx::m5::MetalContext::create()
                               .capabilities()
                               .profile.probe.apple_gpu_family >= 9;
  if (gpu_capable) {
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
  expect(stats.route_table_id.find(gpu_capable ? "selector-gpu-"
                                               : "selector-cpu-pending-target") !=
                 std::string::npos &&
             (!gpu_capable ||
              (stats.spec_host_read_bytes > 0 &&
               stats.spec_host_read_bytes < stats.spec_rounds * 6000)),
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
  if (gpu_capable) {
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

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 6) {
      throw std::invalid_argument(
          "usage: omlx_m5_b6_native_backend_tests TARGET_FIXTURES "
          "QWEN_METALLIB DRAFT_ARTIFACT DRAFT_CONFIG DFLASH_METALLIB");
    }
    test_prompt_lookup_tree_fork();
    test_ar_native(argv[1], argv[2]);
    test_real_dflash(argv[1], argv[2]);
    test_dflash_native(argv[1], argv[2], argv[3], argv[4], argv[5]);
    std::cout << "B6 native backend tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "B6 native backend failure: " << error.what() << '\n';
    return 1;
  }
}
