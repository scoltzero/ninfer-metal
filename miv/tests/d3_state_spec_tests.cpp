#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <mach-o/dyld.h>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "../src/gdn_prefill.h"
#include "omlx_m5/dflash2.h"
#include "omlx_m5/quantization.h"
#include "omlx_m5/state.h"
#include "omlx_m5/types.h"

namespace {

void expect(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void test_dflash_position_stats() {
  omlx::m5::DraftPositionStats stats;
  stats.observe(5, 2, true, true);
  stats.observe(3, 3, false, true);
  stats.observe(5, 0, true, true);
  stats.observe(5, 2, true, false);
  stats.observe(4, 1, false, true);
  stats.observe(0, 0, false, true);
  expect(stats.offered == decltype(stats.offered){3, 3, 3, 2, 2, 0, 0},
         "DFlash2 position stats preserve configured proposal width");
  expect(stats.reached == decltype(stats.reached){3, 2, 2, 0, 0, 0, 0},
         "DFlash2 rejection censors later positions");
  expect(stats.accepted == decltype(stats.accepted){2, 2, 1, 0, 0, 0, 0} &&
             stats.excluded_rounds == 2,
         "DFlash2 excludes forced, clipped, or inconsistent observations");
}

bool bitwise_equal(const std::vector<float> &left,
                   const std::vector<float> &right) {
  return left.size() == right.size() &&
         std::memcmp(left.data(), right.data(), left.size() * sizeof(float)) ==
             0;
}

std::vector<omlx::m5::GdnTransitionRecord>
make_records(const omlx::m5::GdnGeometry &geometry, std::size_t count) {
  std::mt19937 generator(20260919);
  std::uniform_real_distribution<float> distribution(-0.25F, 0.25F);
  std::vector<omlx::m5::GdnTransitionRecord> records;
  for (std::size_t step = 0; step < count; ++step) {
    std::vector<float> key(geometry.key_dim);
    std::vector<float> value(geometry.value_dim);
    std::ranges::generate(key, [&] { return distribution(generator); });
    std::ranges::generate(value, [&] { return distribution(generator); });
    records.push_back(omlx::m5::make_represented_record(
        key, value, -0.01F * static_cast<float>(step + 1),
        0.25F + 0.01F * static_cast<float>(step)));
  }
  return records;
}

void test_replay_closed_loop() {
  const omlx::m5::GdnGeometry geometry{
      .key_dim = 8,
      .value_dim = 4,
      .epsilon = 1.0e-6F,
  };
  std::vector<float> initial_values(geometry.key_dim * geometry.value_dim);
  for (std::size_t index = 0; index < initial_values.size(); ++index) {
    initial_values[index] = static_cast<float>(index) * 0.001F;
  }
  const omlx::m5::GdnState checkpoint(geometry, initial_values);
  const auto records = make_records(geometry, 8);
  for (std::size_t accepted = 0; accepted <= 7; ++accepted) {
    auto direct = checkpoint;
    for (std::size_t step = 0; step < accepted; ++step) {
      direct.apply(records[step]);
    }
    const auto replayed =
        omlx::m5::replay_prefix(checkpoint, records, accepted);
    expect(bitwise_equal(direct.values(), replayed.values()),
           "ReplaySSM prefix is not a bitwise closed-loop clone");
  }
}

void test_round_transaction() {
  const omlx::m5::GdnGeometry geometry{.key_dim = 8, .value_dim = 4};
  const auto records = make_records(geometry, 8);
  omlx::m5::SequenceState sequence(64, omlx::m5::GdnState(geometry));
  sequence.target_frontier = 63;
  sequence.context_frontier = 63;
  sequence.kv_page_count = 1;

  {
    omlx::m5::RoundTransaction transaction(sequence, 8);
    transaction.set_verify_records(records);
    transaction.set_licensed_outputs({10, 11, 12, 13, 14});
    const auto published = transaction.commit(3);
    expect(published == std::vector<std::int32_t>({10, 11, 12}),
           "transaction published the wrong prefix");
    expect(transaction.stage() == omlx::m5::RoundStage::committed,
           "transaction did not enter committed state");
  }
  expect(sequence.target_frontier == 66, "target frontier did not advance");
  expect(sequence.context_frontier == 63,
         "context advanced before materialize");
  expect(sequence.kv_page_count == 2,
         "KV page frontier did not cross boundary");
  expect(sequence.generated_tokens == 3, "generated counter mismatch");
  expect(sequence.pending_anchor == 12, "pending anchor mismatch");
  sequence.materialize_pending_context();
  expect(sequence.context_frontier == 66, "context did not catch up");

  const auto committed_state = sequence.gdn.values();
  {
    omlx::m5::RoundTransaction transaction(sequence, 8);
    transaction.cancel();
  }
  expect(bitwise_equal(committed_state, sequence.gdn.values()),
         "cancelled transaction mutated committed state");
  {
    omlx::m5::RoundTransaction transaction(sequence, 8);
    transaction.set_verify_records(records);
    transaction.abort();
  }
  expect(bitwise_equal(committed_state, sequence.gdn.values()),
         "aborted verified transaction mutated committed state");

  for (std::uint32_t width = 2; width <= 8; ++width) {
    omlx::m5::SequenceState width_sequence(64, omlx::m5::GdnState(geometry));
    omlx::m5::RoundTransaction transaction(width_sequence, width);
    transaction.set_verify_records(std::vector<omlx::m5::GdnTransitionRecord>(
        records.begin(), records.begin() + width));
    transaction.set_licensed_outputs({42});
    expect(transaction.commit(1) == std::vector<std::int32_t>({42}),
           "M=2..8 transaction width coverage failed");
  }
}

void test_dynamic_convolution_and_context() {
  const omlx::m5::DynamicConvSpec spec{.width = 4, .group_width = 2};
  const std::vector<float> input = {
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
  };
  const std::vector<float> base = {
      1, 1, 1, 1, 0.5F, 0.5F, 0.5F, 0.5F,
  };
  const std::vector<float> delta(3 * 2 * 2, 0.0F);
  const auto output =
      omlx::m5::dynamic_grouped_conv_two_tap(input, 3, spec, base, delta);
  expect(output == std::vector<float>({
                       1,
                       2,
                       3,
                       4,
                       5.5F,
                       7,
                       8.5F,
                       10,
                       11.5F,
                       13,
                       14.5F,
                       16,
                   }),
         "two-tap dynamic convolution mismatch");

  const std::vector<float> features = {3, 4, 0, 5};
  const std::vector<float> identity = {1, 0, 0, 1};
  const std::vector<float> norm = {1, 1};
  const auto context = omlx::m5::materialize_target_context(
      features, 2, 2, identity, 2, norm, 1.0e-6F);
  expect(context.size() == 4, "context materializer output size mismatch");
  for (std::size_t row = 0; row < 2; ++row) {
    const auto mean_square = (context[row * 2] * context[row * 2] +
                              context[row * 2 + 1] * context[row * 2 + 1]) /
                             2.0F;
    expect(std::abs(mean_square - 1.0F) < 1.0e-5F,
           "context materializer RMS normalization mismatch");
  }
}

void test_selector_and_verification() {
  constexpr std::uint32_t vocab = 4;
  constexpr std::uint32_t rank = 1;
  const std::vector<float> predecessor = {0, 1, 2, 3};
  const std::vector<float> successor = {0, 1, 2, 3};
  const std::vector<omlx::m5::CandidateRow> rows = {
      {
          .token_ids = {1, 2},
          .unary_scores = {0.0F, 0.0F},
          .projected_hidden = {1.0F},
      },
      {
          .token_ids = {2, 3},
          .unary_scores = {0.0F, 0.0F},
          .projected_hidden = {1.0F},
      },
  };
  const auto selected = omlx::m5::select_candidate_path(
      1, rows, predecessor, successor, vocab, rank,
      omlx::m5::SamplingCouplingKey{
          .seed = 7,
          .purpose = omlx::m5::draft_sampling_purpose,
          .temperature = 0.0F,
          .contract = omlx::m5::SamplingContract::LegacyRejectionV1},
      10);
  expect(selected.tokens == std::vector<std::int32_t>({2, 3}),
         "greedy conditional candidate path mismatch");
  expect(selected.steps[0].probabilities == std::vector<float>({0.0F, 1.0F}),
         "greedy proposal q is not one-hot");

  const omlx::m5::SamplingCouplingKey legacy_sampled{
      .seed = 99,
      .purpose = omlx::m5::draft_sampling_purpose,
      .temperature = 0.7F,
      .contract = omlx::m5::SamplingContract::LegacyRejectionV1};
  const auto sampled_a = omlx::m5::select_candidate_path(
      1, rows, predecessor, successor, vocab, rank, legacy_sampled, 10);
  const auto sampled_b = omlx::m5::select_candidate_path(
      1, rows, predecessor, successor, vocab, rank, legacy_sampled, 10);
  expect(sampled_a.tokens == sampled_b.tokens,
         "selector RNG is not batch-independent and deterministic");

  const std::vector<omlx::m5::TargetDistribution> mismatch_target = {
      {.probabilities = {0.0F, 0.0F, 1.0F, 0.0F}},
      {.probabilities = {0.0F, 1.0F, 0.0F, 0.0F}},
      {.probabilities = {0.0F, 0.0F, 0.0F, 1.0F}},
  };
  const auto mismatch = omlx::m5::verify_speculative(
      selected.steps, mismatch_target, 0.0F, 0, 10);
  expect(mismatch.accepted_proposals == 1, "accepted prefix mismatch");
  expect(mismatch.used_correction, "target mismatch did not use correction");
  expect(mismatch.licensed_outputs == std::vector<std::int32_t>({2, 1}),
         "greedy correction token mismatch");

  const std::vector<omlx::m5::TargetDistribution> all_accept_target = {
      {.probabilities = {0.0F, 0.0F, 1.0F, 0.0F}},
      {.probabilities = {0.0F, 0.0F, 0.0F, 1.0F}},
      {.probabilities = {1.0F, 0.0F, 0.0F, 0.0F}},
  };
  const auto all_accept = omlx::m5::verify_speculative(
      selected.steps, all_accept_target, 0.0F, 0, 10);
  expect(all_accept.accepted_proposals == 2, "all-accept prefix mismatch");
  expect(!all_accept.used_correction, "all-accept used correction");
  expect(all_accept.licensed_outputs == std::vector<std::int32_t>({2, 3, 0}),
         "bonus token mismatch");

  bool observed_correction = false;
  const omlx::m5::SelectorStep stochastic_proposal{
      .token = 1,
      .candidate_ids = {1, 2},
      .probabilities = {0.95F, 0.05F},
  };
  const std::vector<omlx::m5::TargetDistribution> stochastic_target = {
      {.probabilities = {0.8F, 0.05F, 0.15F, 0.0F}},
      {.probabilities = {0.0F, 0.0F, 0.0F, 1.0F}},
  };
  for (std::uint64_t seed = 0; seed < 128 && !observed_correction; ++seed) {
    const auto result = omlx::m5::verify_speculative(
        std::span<const omlx::m5::SelectorStep>(&stochastic_proposal, 1),
        stochastic_target, 1.0F, seed, 0);
    observed_correction = result.used_correction;
  }
  expect(observed_correction, "sampling correction path was never exercised");

  // Regression: q_token == 0 with p_token == 0 MUST reject (never accept a zero-p token).
  const omlx::m5::SelectorStep zero_q_zero_p_proposal{
      .token = 3,
      .candidate_ids = {0, 1},
      .probabilities = {0.4F, 0.6F},
  };
  const std::vector<omlx::m5::TargetDistribution> zero_q_target = {
      {.probabilities = {0.4F, 0.6F, 0.0F, 0.0F}},
      {.probabilities = {0.0F, 0.0F, 1.0F, 0.0F}},
  };
  for (std::uint64_t seed = 0; seed < 32; ++seed) {
    const auto rejected_zero = omlx::m5::verify_speculative(
        std::span<const omlx::m5::SelectorStep>(&zero_q_zero_p_proposal, 1),
        zero_q_target, 1.0F, seed, 0);
    expect(rejected_zero.accepted_proposals == 0 &&
               rejected_zero.used_correction &&
               (rejected_zero.licensed_outputs.front() == 0 ||
                rejected_zero.licensed_outputs.front() == 1),
           "q_token==0 with p_token==0 must reject and fall back to p on zero-mass residual");
  }

  // Regression: q_token == 0 with p_token > 0 MUST accept with probability 1.
  const omlx::m5::SelectorStep zero_q_pos_p_proposal{
      .token = 1,
      .candidate_ids = {0, 2},
      .probabilities = {0.5F, 0.5F},
  };
  for (std::uint64_t seed = 0; seed < 16; ++seed) {
    const auto accepted_zero_q = omlx::m5::verify_speculative(
        std::span<const omlx::m5::SelectorStep>(&zero_q_pos_p_proposal, 1),
        zero_q_target, 1.0F, seed, 0);
    expect(accepted_zero_q.accepted_proposals == 1 &&
               !accepted_zero_q.used_correction &&
               accepted_zero_q.licensed_outputs.front() == 1,
           "q_token==0 with p_token>0 must accept");
  }

  // Regression: float_to_bf16 preserves NaN as canonical quiet BF16 NaN (0x7FC0).
  for (const std::uint32_t raw_nan :
       {0x7FC00000U, 0x7FFFFFFFU, 0xFFC00001U, 0xFFFFFFFFU, 0x7F800001U}) {
    const float nan_val = std::bit_cast<float>(raw_nan);
    const auto bf16_nan = omlx::m5::float_to_bf16(nan_val);
    expect(bf16_nan == 0x7FC0U && std::isnan(omlx::m5::bf16_to_float(bf16_nan)),
           "float_to_bf16 failed to preserve NaN as 0x7FC0");
  }
}

void test_frontend_preview() {
  const std::vector<std::int32_t> licensed = {1, 7, 8, 9};
  const auto stopped =
      omlx::m5::preview_licensed_outputs(licensed, 8, {}, {{7, 8}}, false);
  expect(stopped.tokens == std::vector<std::int32_t>({1}),
         "stop sequence was not removed from published output");
  expect(stopped.commit_length == 1, "stop commit length mismatch");
  expect(stopped.finish_reason == omlx::m5::PreviewFinishReason::stop,
         "stop finish reason mismatch");

  const auto eos = omlx::m5::preview_licensed_outputs(
      licensed, 8, std::vector<std::int32_t>({8}), {}, false);
  expect(eos.tokens == std::vector<std::int32_t>({1, 7}),
         "EOS preview prefix mismatch");
  expect(eos.finish_reason == omlx::m5::PreviewFinishReason::eos,
         "EOS finish reason mismatch");

  const auto length =
      omlx::m5::preview_licensed_outputs(licensed, 2, {}, {}, false);
  expect(length.tokens.size() == 2, "budget was not enforced");
  expect(length.finish_reason == omlx::m5::PreviewFinishReason::length,
         "length finish reason mismatch");

  const std::vector<std::int32_t> exact_budget = {1, 7};
  const auto exact_length = omlx::m5::preview_licensed_outputs(
      exact_budget, exact_budget.size(), {}, {}, false);
  expect(exact_length.tokens == exact_budget,
         "exact budget discarded licensed output");
  expect(exact_length.finish_reason == omlx::m5::PreviewFinishReason::length,
         "exact budget did not terminate with length");

  const auto cancelled =
      omlx::m5::preview_licensed_outputs(licensed, 8, {}, {}, true);
  expect(cancelled.commit_length == 0, "cancelled preview committed tokens");
  expect(cancelled.finish_reason == omlx::m5::PreviewFinishReason::cancelled,
         "cancel finish reason mismatch");
}

struct ScopedEnvVar {
  std::string key;
  std::optional<std::string> prev;
  ScopedEnvVar(std::string k, const char *val) : key(std::move(k)) {
    if (const char *old = std::getenv(key.c_str())) {
      prev = std::string(old);
    }
    if (val != nullptr) {
      setenv(key.c_str(), val, 1);
    } else {
      unsetenv(key.c_str());
    }
  }
  ~ScopedEnvVar() {
    if (prev.has_value()) {
      setenv(key.c_str(), prev->c_str(), 1);
    } else {
      unsetenv(key.c_str());
    }
  }
};

std::uint16_t f32_to_bf16_u16(float x) {
  const std::uint32_t u = std::bit_cast<std::uint32_t>(x);
  return std::uint16_t((u + 0x7FFFU + ((u >> 16U) & 1U)) >> 16U);
}

std::uint16_t f32_to_f16_u16(float x) {
  const float c = std::clamp(x, -65504.0f, 65504.0f);
  const std::uint32_t u = std::bit_cast<std::uint32_t>(c);
  const std::uint32_t sign = (u >> 16U) & 0x8000U;
  const int exp = int((u >> 23U) & 0xFFU) - 127;
  const std::uint32_t mant = u & 0x007FFFFFU;
  if (exp > 15) {
    return std::uint16_t(sign | 0x7BFFU);
  }
  if (exp >= -14) {
    const std::uint32_t h_exp = std::uint32_t(exp + 15);
    const std::uint32_t rem = mant & 0x1FFFU;
    std::uint32_t h_mant = mant >> 13U;
    if (rem > 0x1000U || (rem == 0x1000U && (h_mant & 1U))) {
      ++h_mant;
      if (h_mant == 0x400U) {
        h_mant = 0;
        if (h_exp + 1U >= 31U) {
          return std::uint16_t(sign | 0x7BFFU);
        }
        return std::uint16_t(sign | ((h_exp + 1U) << 10U));
      }
    }
    return std::uint16_t(sign | (h_exp << 10U) | h_mant);
  }
  if (exp < -25) {
    return std::uint16_t(sign);
  }
  const std::uint32_t full = 0x00800000U | mant;
  const std::uint32_t shift = std::uint32_t(-14 - exp + 13);
  std::uint32_t h_mant = full >> shift;
  const std::uint32_t half_bit = 1U << (shift - 1U);
  const std::uint32_t mask = (1U << shift) - 1U;
  const std::uint32_t rem = full & mask;
  if (rem > half_bit || (rem == half_bit && (h_mant & 1U))) {
    ++h_mant;
  }
  return std::uint16_t(sign | h_mant);
}

float f16_u16_to_f32(std::uint16_t h) {
  const std::uint32_t sign = std::uint32_t(h & 0x8000U) << 16U;
  const std::uint32_t exp = (h >> 10U) & 0x1FU;
  const std::uint32_t mant = h & 0x03FFU;
  if (exp == 0U) {
    if (mant == 0U) {
      return std::bit_cast<float>(sign);
    }
    const float v = float(mant) * std::ldexp(1.0f, -24);
    return (sign != 0U) ? -v : v;
  }
  if (exp == 31U) {
    return std::bit_cast<float>(sign | 0x7F800000U | (mant << 13U));
  }
  return std::bit_cast<float>(sign | ((exp + 112U) << 23U) | (mant << 13U));
}

float bf16_u16_to_f32(std::uint16_t b) {
  return std::bit_cast<float>(std::uint32_t(b) << 16U);
}

std::int32_t ordered_u16_key(std::uint16_t bits) {
  return (bits & 0x8000U) ? -std::int32_t(bits & 0x7FFFU)
                          : std::int32_t(bits);
}

std::uint32_t u16_ulp_diff(std::uint16_t a, std::uint16_t b) {
  return std::uint32_t(std::abs(ordered_u16_key(a) - ordered_u16_key(b)));
}

std::vector<std::uint16_t> read_u16(const omlx::m5::MetalBuffer &buf,
                                    std::size_t count) {
  const auto raw = buf.read(0, count * 2ULL);
  std::vector<std::uint16_t> out(count);
  std::memcpy(out.data(), raw.data(), count * 2ULL);
  return out;
}

std::vector<std::uint32_t> read_u32(const omlx::m5::MetalBuffer &buf,
                                    std::size_t count) {
  const auto raw = buf.read(0, count * 4ULL);
  std::vector<std::uint32_t> out(count);
  std::memcpy(out.data(), raw.data(), count * 4ULL);
  return out;
}

std::filesystem::path find_gdn_metallib_dir() {
  std::vector<std::filesystem::path> candidates;
  if (const char *env = std::getenv("OMLX_M5_TEST_LIBS_DIR");
      env && env[0] != '\0') {
    candidates.emplace_back(env);
  }
  std::uint32_t sz = 0;
  _NSGetExecutablePath(nullptr, &sz);
  if (sz > 0U) {
    std::string exe_buf(sz, '\0');
    if (_NSGetExecutablePath(exe_buf.data(), &sz) == 0) {
      std::error_code ec;
      const auto exe = std::filesystem::weakly_canonical(
          std::filesystem::path(exe_buf.c_str()), ec);
      const auto exe_dir = exe.parent_path();
      candidates.push_back(exe_dir / "metallib");
      candidates.push_back(exe_dir);
    }
  }
  const auto cwd = std::filesystem::current_path();
  candidates.push_back(cwd / "metallib");
  candidates.push_back(cwd / "miv" / "metallib");
  candidates.push_back(cwd / "build" / "release" / "miv" / "metallib");
  for (const auto &dir : candidates) {
    if (std::filesystem::is_regular_file(dir / "omlx_m5_gdn_layer.metallib")) {
      return dir;
    }
  }
  throw std::runtime_error(
      "Could not locate omlx_m5_gdn_layer.metallib for P5a GPU tests");
}

void test_p5a_gdn_verify_t8_mega() {
  using namespace omlx::m5;
  using namespace omlx::m5::detail::forward;

  const auto libs = find_gdn_metallib_dir();
  auto ctx = MetalContext::create();
  ctx.register_library(
      {.key = "p5a.gdn_layer", .path = libs / "omlx_m5_gdn_layer.metallib"});
  const bool icb_ok = ctx.capabilities().profile.compute_icb_eligible;
  const char *sv_env = std::getenv("MTL_SHADER_VALIDATION");
  const bool shader_val = sv_env != nullptr && std::string_view(sv_env) != "0" &&
                          !std::string_view(sv_env).empty();
  const U64 sram_scale = shader_val ? 2ULL : 1ULL;

  // Exact Qwen3.8-Flash-Next GDN geometry (`kh=16, hv=48, repeat=3, kd=vd=128, k=4`)
  constexpr U32 kh = 16U;
  constexpr U32 hv = 48U;
  constexpr U32 kd = 128U;
  constexpr U32 vd = 128U;
  constexpr U32 gv = hv * vd;             // 6,144
  constexpr U32 gk = kh * kd;             // 2,048
  constexpr U32 conv = 2U * gk + gv;      // 10,240
  constexpr U32 state_elems = gv * kd;    // 786,432 (3.00 MiB FP32 / 1.50 MiB FP16)
  constexpr U32 max_t = 8U;
  const U64 rec_scratch_bytes = gdn_verify_mega_rec_scratch_bytes(hv); // 98,304 B
  const U64 done_buf_bytes = gdn_verify_mega_done_buf_bytes(hv, kh);   // 8,192 B

  // 1. PSO introspection gate across ALL 16 new P5a kernels (s4/s8 x sig/silu x bf16/f16 x fp32/fp16)
  for (const U32 slices : {4U, 8U}) {
    for (const bool sig_gate : {true, false}) {
      for (const bool out_f16 : {false, true}) {
        for (const bool st_f16 : {false, true}) {
          const std::string fn = gdn_verify_t8_mega_kernel_name(
              slices, sig_gate, out_f16, st_f16);
          const auto info = ctx.warmup_pipeline(
              {.key = "p5a.pso." + fn,
               .library_key = "p5a.gdn_layer",
               .function_name = fn,
               .variant = "test",
               .support_indirect_command_buffers = icb_ok});
          expect(info.max_threads_per_threadgroup >= 128U,
                 fn + ": maxT < 128");
          expect(info.static_threadgroup_memory_bytes <= 10240ULL * sram_scale,
                 fn + ": static TG SRAM exceeded 10 KiB cap (" +
                     std::to_string(info.static_threadgroup_memory_bytes) + ")");
        }
      }
    }
  }

  // Deterministic non-trivial test inputs (BF16 + FP32/FP16 states)
  std::uint32_t rng = 0x5A0F5A01U;
  auto next_u32 = [&]() -> std::uint32_t {
    rng ^= rng << 13U;
    rng ^= rng >> 17U;
    rng ^= rng << 5U;
    return rng;
  };
  auto rand_f = [&](float scale) -> float {
    return (float(next_u32() & 0xFFFFU) / 32768.0f - 1.0f) * scale;
  };

  std::vector<std::uint16_t> qkv_h(max_t * conv), cw_h(conv * 4U),
      hist_h(3U * conv), a_h(max_t * hv), b_h(max_t * hv), alog_h(hv),
      dt_h(hv), z_h(max_t * gv), nw_h(vd);
  std::vector<float> st_f32_h(state_elems);
  std::vector<std::uint16_t> st_f16_h(state_elems);
  for (auto &v : qkv_h) v = f32_to_bf16_u16(rand_f(0.8f));
  for (auto &v : cw_h) v = f32_to_bf16_u16(rand_f(0.45f));
  for (auto &v : hist_h) v = f32_to_bf16_u16(rand_f(0.8f));
  for (auto &v : a_h) v = f32_to_bf16_u16(rand_f(0.5f) - 1.4f);
  for (auto &v : b_h) v = f32_to_bf16_u16(rand_f(1.1f));
  for (auto &v : alog_h) v = f32_to_bf16_u16(rand_f(0.5f) - 1.0f);
  for (auto &v : dt_h) v = f32_to_bf16_u16(rand_f(0.4f));
  for (auto &v : z_h) v = f32_to_bf16_u16(rand_f(1.3f));
  for (auto &v : nw_h) v = f32_to_bf16_u16(0.5f + std::abs(rand_f(0.5f)));
  for (std::size_t i = 0; i < state_elems; ++i) {
    const float f = rand_f(0.6f);
    st_f32_h[i] = f;
    st_f16_h[i] = f32_to_f16_u16(f);
  }
  std::vector<std::uint32_t> st_f32_bits(state_elems);
  std::memcpy(st_f32_bits.data(), st_f32_h.data(), state_elems * 4ULL);

  auto qkv_b = ctx.upload(std::as_bytes(std::span(qkv_h)));
  auto cw_b = ctx.upload(std::as_bytes(std::span(cw_h)));
  auto hist_b = ctx.upload(std::as_bytes(std::span(hist_h)));
  auto a_b = ctx.upload(std::as_bytes(std::span(a_h)));
  auto b_b = ctx.upload(std::as_bytes(std::span(b_h)));
  auto alog_b = ctx.upload(std::as_bytes(std::span(alog_h)));
  auto dt_b = ctx.upload(std::as_bytes(std::span(dt_h)));
  auto z_b = ctx.upload(std::as_bytes(std::span(z_h)));
  auto nw_b = ctx.upload(std::as_bytes(std::span(nw_h)));
  auto st32_b = ctx.upload(std::as_bytes(std::span(st_f32_h)));
  auto st16_b = ctx.upload(std::as_bytes(std::span(st_f16_h)));

  auto conv_ref_b = ctx.make_buffer(U64(max_t) * conv * 2ULL);
  auto rec_ref_b = ctx.make_buffer(U64(max_t) * gv * 2ULL);
  auto out_ref_b = ctx.make_buffer(U64(max_t) * gv * 2ULL);
  auto out_opt_b = ctx.make_buffer(U64(max_t) * gv * 2ULL);
  auto rqkv_ref_b = ctx.make_buffer(U64(max_t) * conv * 2ULL);
  auto rqkv_opt_b = ctx.make_buffer(U64(max_t) * conv * 2ULL);
  auto rkeys_ref_b = ctx.make_buffer(U64(max_t) * gk * 4ULL);
  auto rkeys_opt_b = ctx.make_buffer(U64(max_t) * gk * 4ULL);
  auto rdec_ref_b = ctx.make_buffer(U64(max_t) * hv * 4ULL);
  auto rdec_opt_b = ctx.make_buffer(U64(max_t) * hv * 4ULL);
  auto rdel_ref_b = ctx.make_buffer(U64(max_t) * gv * 4ULL);
  auto rdel_opt_b = ctx.make_buffer(U64(max_t) * gv * 4ULL);
  auto rec_scr_b = ctx.make_buffer(rec_scratch_bytes);
  auto done_b = ctx.make_buffer(done_buf_bytes);

  auto ref_of = [](const MetalBuffer &b) -> Ref { return {&b, 0, b.size()}; };

  // 2. Host helper guard tests (`try_emit_gdn_verify_t8_mega`)
  {
    const auto p_t4 = words({kh, hv, kd, vd, conv, 4U, 4U, word(1.0e-6f)});
    Encoder e_guard(ctx, libs, 4U, "p5a.guard");
    expect(!try_emit_gdn_verify_t8_mega(
               e_guard, 4U, kh, hv, kd, vd, conv, 4U, ref_of(qkv_b),
               ref_of(cw_b), ref_of(hist_b), ref_of(a_b), ref_of(b_b),
               ref_of(alog_b), ref_of(dt_b), ref_of(st32_b), ref_of(z_b),
               ref_of(nw_b), ref_of(out_opt_b), false, ref_of(rqkv_opt_b),
               ref_of(rkeys_opt_b), ref_of(rdec_opt_b), ref_of(rdel_opt_b),
               ref_of(rec_scr_b), ref_of(done_b), p_t4, true,
               /*qwen4_l2=*/false, true),
           "try_emit_gdn_verify_t8_mega must reject qwen4_l2=false");
    expect(!try_emit_gdn_verify_t8_mega(
               e_guard, 9U, kh, hv, kd, vd, conv, 4U, ref_of(qkv_b),
               ref_of(cw_b), ref_of(hist_b), ref_of(a_b), ref_of(b_b),
               ref_of(alog_b), ref_of(dt_b), ref_of(st32_b), ref_of(z_b),
               ref_of(nw_b), ref_of(out_opt_b), false, ref_of(rqkv_opt_b),
               ref_of(rkeys_opt_b), ref_of(rdec_opt_b), ref_of(rdel_opt_b),
               ref_of(rec_scr_b), ref_of(done_b), p_t4, true, true, true),
           "try_emit_gdn_verify_t8_mega must reject capacity > 8");
    expect(!try_emit_gdn_verify_t8_mega(
               e_guard, 4U, kh, hv, kd, vd, conv, 4U, ref_of(qkv_b),
               ref_of(cw_b), ref_of(hist_b), ref_of(a_b), ref_of(b_b),
               ref_of(alog_b), ref_of(dt_b), ref_of(st32_b), ref_of(z_b),
               ref_of(nw_b), ref_of(out_opt_b), false, ref_of(rqkv_opt_b),
               ref_of(rkeys_opt_b), ref_of(rdec_opt_b), ref_of(rdel_opt_b),
               {&rec_scr_b, 0, 49152ULL}, ref_of(done_b), p_t4, true, true,
               true),
           "try_emit_gdn_verify_t8_mega must reject undersized rec_scratch");
    {
      ScopedEnvVar dis("OMLX_M5_DISABLE_GDN_VERIFY_MEGA", "1");
      expect(!try_emit_gdn_verify_t8_mega(
                 e_guard, 4U, kh, hv, kd, vd, conv, 4U, ref_of(qkv_b),
                 ref_of(cw_b), ref_of(hist_b), ref_of(a_b), ref_of(b_b),
                 ref_of(alog_b), ref_of(dt_b), ref_of(st32_b), ref_of(z_b),
                 ref_of(nw_b), ref_of(out_opt_b), false, ref_of(rqkv_opt_b),
                 ref_of(rkeys_opt_b), ref_of(rdec_opt_b), ref_of(rdel_opt_b),
                 ref_of(rec_scr_b), ref_of(done_b), p_t4, true, true, true),
             "OMLX_M5_DISABLE_GDN_VERIFY_MEGA=1 must disable mega verify");
    }
  }

  auto run_prof = [&](auto &prof, bool use_icb) -> double {
    if (use_icb && prof.icb.has_value()) {
      return ctx.replay_icb(*prof.icb).timing.gpu_ms;
    }
    const std::array calls{MetalCommandInvocation{
        .plan = &prof.plan,
        .bindings = prof.bindings,
        .parameters = &prof.parameters}};
    return ctx.execute_batch(calls).timing.gpu_ms;
  };

  auto poison_u16 = [](MetalBuffer &buf, std::size_t elems) {
    std::vector<std::uint16_t> p(elems, 0x5A5AU);
    buf.write(std::as_bytes(std::span(p)));
  };
  auto poison_u32 = [](MetalBuffer &buf, std::size_t elems) {
    std::vector<std::uint32_t> p(elems, 0x5A5A5A5AU);
    buf.write(std::as_bytes(std::span(p)));
  };

  // 3. Exhaustive parity across T = {2, 3, 4, 5, 6, 8} x sig/silu x bf16/f16 x FP32/FP16 x s4/s8
  U32 max_mixer_ulp = 0U;
  U32 parity_cases = 0U;
  for (const U32 T : {2U, 3U, 4U, 5U, 6U, 8U}) {
    const auto p_t = words({kh, hv, kd, vd, conv, 4U, T, word(1.0e-6f)});
    for (const bool st_f16 : {false, true}) {
      auto &st_b = st_f16 ? st16_b : st32_b;
      for (const bool sig_gate : {true, false}) {
        for (const bool out_f16 : {false, true}) {
          // Run 3-dispatch legacy verify reference
          poison_u16(out_ref_b, (out_f16 ? 8ULL : U64(T)) * gv);
          poison_u16(rqkv_ref_b, U64(T) * conv);
          poison_u32(rkeys_ref_b, U64(T) * gk);
          poison_u32(rdec_ref_b, U64(T) * hv);
          poison_u32(rdel_ref_b, U64(T) * gv);
          {
            Encoder eref(ctx, libs, T, "p5a.ref");
            auto &cv = eref.emit(
                "gdn_layer", "omlx_m5_qwen4_gdn_conv_silu_vec4_t8_verify_save",
                {.width = (conv + 3U) / 4U, .height = 1U},
                {.width = 64U, .height = 2U},
                {ref_of(qkv_b), ref_of(cw_b), ref_of(hist_b),
                 ref_of(conv_ref_b), ref_of(rqkv_ref_b)});
            eref.dynamic(cv, 5, p_t, 6U);
            emit_gdn_recurrent_verify(
                eref, gv, kd, vd, ref_of(conv_ref_b), ref_of(a_b), ref_of(b_b),
                ref_of(alog_b), ref_of(dt_b), ref_of(st_b), ref_of(rec_ref_b),
                ref_of(rkeys_ref_b), ref_of(rdec_ref_b), ref_of(rdel_ref_b),
                p_t, /*qwen4_l2=*/true);
            auto &ng = eref.emit(
                "gdn_layer",
                out_f16 ? (sig_gate ? "omlx_m5_qwen4_gdn_norm_gate_f16"
                                    : "omlx_m5_gdn_norm_gate_f16")
                        : (sig_gate ? "omlx_m5_qwen4_gdn_norm_gate"
                                    : "omlx_m5_gdn_norm_gate"),
                {.width = 32U, .height = U64(out_f16 ? 8U : T) * hv},
                {.width = 32U},
                {ref_of(rec_ref_b), ref_of(z_b), ref_of(nw_b),
                 ref_of(out_ref_b)});
            eref.dynamic(ng, 4, p_t, 6U);
            auto pref = eref.finish(false);
            expect(pref.plan.dispatch_count() == 3U, "legacy ref must be 3 disp");
            (void)run_prof(pref, false);
          }

          const std::size_t out_elems = (out_f16 ? 8ULL : U64(T)) * gv;
          const auto ref_out = read_u16(out_ref_b, out_elems);
          const auto ref_rqkv = read_u16(rqkv_ref_b, U64(T) * conv);
          const auto ref_rkeys = read_u32(rkeys_ref_b, U64(T) * gk);
          const auto ref_rdec = read_u32(rdec_ref_b, U64(T) * hv);
          const auto ref_rdel = read_u32(rdel_ref_b, U64(T) * gv);

          for (const U32 slices : {4U, 8U}) {
            const std::string slice_str = std::to_string(slices);
            ScopedEnvVar env_s("OMLX_M5_GDN_VERIFY_SLICES", slice_str.c_str());
            const bool use_icb = (T == 4U || T == 8U);
            poison_u16(out_opt_b, out_elems);
            poison_u16(rqkv_opt_b, U64(T) * conv);
            poison_u32(rkeys_opt_b, U64(T) * gk);
            poison_u32(rdec_opt_b, U64(T) * hv);
            poison_u32(rdel_opt_b, U64(T) * gv);
            done_b.zero();

            Encoder eopt(ctx, libs, T, "p5a.mega");
            const bool emitted = try_emit_gdn_verify_t8_mega(
                eopt, T, kh, hv, kd, vd, conv, 4U, ref_of(qkv_b), ref_of(cw_b),
                ref_of(hist_b), ref_of(a_b), ref_of(b_b), ref_of(alog_b),
                ref_of(dt_b), ref_of(st_b), ref_of(z_b), ref_of(nw_b),
                ref_of(out_opt_b), out_f16, ref_of(rqkv_opt_b),
                ref_of(rkeys_opt_b), ref_of(rdec_opt_b), ref_of(rdel_opt_b),
                ref_of(rec_scr_b), ref_of(done_b), p_t, true,
                /*qwen4_l2=*/true, sig_gate);
            expect(emitted, "try_emit_gdn_verify_t8_mega returned false");
            auto popt = eopt.finish(use_icb);
            expect(popt.plan.dispatch_count() == 1U, "mega verify must be 1 disp");
            (void)run_prof(popt, use_icb);

            const std::string tag =
                "T=" + std::to_string(T) + " s=" + slice_str +
                (st_f16 ? " f16st" : " f32st") + (sig_gate ? " sig" : " silu") +
                (out_f16 ? " f16out" : " bf16out");

            // 0-ULP bit-exact replay buffers!
            expect(read_u16(rqkv_opt_b, U64(T) * conv) == ref_rqkv,
                   tag + ": replay_qkv not 0-ULP bit-exact");
            expect(read_u32(rkeys_opt_b, U64(T) * gk) == ref_rkeys,
                   tag + ": replay_keys not 0-ULP bit-exact");
            expect(read_u32(rdec_opt_b, U64(T) * hv) == ref_rdec,
                   tag + ": replay_decays not 0-ULP bit-exact");
            expect(read_u32(rdel_opt_b, U64(T) * gv) == ref_rdel,
                   tag + ": replay_deltas not 0-ULP bit-exact");

            // Committed state0 & state1 strictly read-only!
            expect(read_u16(hist_b, hist_h.size()) == hist_h,
                   tag + ": committed state1 mutated");
            if (st_f16) {
              expect(read_u16(st16_b, state_elems) == st_f16_h,
                     tag + ": committed FP16 state0 mutated");
            } else {
              expect(read_u32(st32_b, state_elems) == st_f32_bits,
                     tag + ": committed FP32 state0 mutated");
            }

            // done_buf self-reset to 0!
            for (const std::byte bv : done_b.read(0, done_buf_bytes)) {
              expect(bv == std::byte{0}, tag + ": done_buf non-zero");
            }

            // Output mixer (BF16 or F16 + zero pad rows T..7)
            const auto got_out = read_u16(out_opt_b, out_elems);
            U32 ulp = 0U;
            for (std::size_t i = 0; i < out_elems; ++i) {
              if (out_f16 && i >= U64(T) * gv) {
                expect(got_out[i] == 0U, tag + ": F16 pad row not zeroed");
              } else if (out_f16) {
                const float g = f16_u16_to_f32(got_out[i]);
                const float r = f16_u16_to_f32(ref_out[i]);
                expect(std::isfinite(g), tag + ": non-finite F16 output");
                ulp = std::max(ulp, u16_ulp_diff(f32_to_bf16_u16(g),
                                                 f32_to_bf16_u16(r)));
              } else {
                const float g = bf16_u16_to_f32(got_out[i]);
                expect(std::isfinite(g), tag + ": non-finite BF16 output");
                ulp = std::max(ulp, u16_ulp_diff(got_out[i], ref_out[i]));
              }
            }
            expect(ulp <= 1U, tag + ": output BF16 ULP > 1 (" +
                                  std::to_string(ulp) + ")");
            max_mixer_ulp = std::max(max_mixer_ulp, ulp);
            ++parity_cases;
          }
        }
      }
    }
  }

  // 3b. Dynamic tokens == 0 early-exit test on F16 pad-row zeroing (s4 & s8, FP32 & FP16 state)
  {
    const auto p_t0 = words({kh, hv, kd, vd, conv, 4U, 0U, word(1.0e-6f)});
    for (const U32 slices : {4U, 8U}) {
      const std::string slice_str = std::to_string(slices);
      ScopedEnvVar env_s("OMLX_M5_GDN_VERIFY_SLICES", slice_str.c_str());
      for (const bool st_f16 : {false, true}) {
        auto &st_b = st_f16 ? st16_b : st32_b;
        poison_u16(out_opt_b, 8ULL * gv);
        done_b.zero();
        Encoder e0(ctx, libs, 4U, "p5a.t0");
        const bool ok = try_emit_gdn_verify_t8_mega(
            e0, 4U, kh, hv, kd, vd, conv, 4U, ref_of(qkv_b), ref_of(cw_b),
            ref_of(hist_b), ref_of(a_b), ref_of(b_b), ref_of(alog_b),
            ref_of(dt_b), ref_of(st_b), ref_of(z_b), ref_of(nw_b),
            ref_of(out_opt_b), /*out_f16=*/true, ref_of(rqkv_opt_b),
            ref_of(rkeys_opt_b), ref_of(rdec_opt_b), ref_of(rdel_opt_b),
            ref_of(rec_scr_b), ref_of(done_b), p_t0, true, true, true);
        expect(ok, "tokens==0 emit failed");
        auto p0 = e0.finish(false);
        (void)run_prof(p0, false);
        for (const auto v : read_u16(out_opt_b, 8ULL * gv)) {
          expect(v == 0U, "tokens==0 failed to zero F16 output rows");
        }
        for (const std::byte bv : done_b.read(0, done_buf_bytes)) {
          expect(bv == std::byte{0}, "tokens==0 modified done_buf");
        }
      }
    }
  }

  // 4. Full Rollback Commit Replay Verification (`W = 4` & `W = 8`, `acc = 0..W`, FP32 & FP16 state, s4 & s8)
  {
    auto st_replay_f32 = ctx.make_buffer(U64(state_elems) * 4ULL);
    auto st_fwd_f32 = ctx.make_buffer(U64(state_elems) * 4ULL);
    auto st_replay_f16 = ctx.make_buffer(U64(state_elems) * 2ULL);
    auto st_fwd_f16 = ctx.make_buffer(U64(state_elems) * 2ULL);
    auto hist_replay = ctx.make_buffer(hist_h.size() * 2ULL);
    auto hist_fwd = ctx.make_buffer(hist_h.size() * 2ULL);
    auto rec_fwd = ctx.make_buffer(U64(max_t) * gv * 2ULL);

    for (const U32 W : {4U, 8U}) {
      const auto p_w = words({kh, hv, kd, vd, conv, 4U, W, word(1.0e-6f)});
      for (const bool st_f16 : {false, true}) {
        auto &st_init_b = st_f16 ? st16_b : st32_b;
        auto &st_rep_b = st_f16 ? st_replay_f16 : st_replay_f32;
        auto &st_fwd_b = st_f16 ? st_fwd_f16 : st_fwd_f32;
        const U32 slices = (W == 4U) ? 4U : 8U;
        const std::string slice_str = std::to_string(slices);
        ScopedEnvVar env_s("OMLX_M5_GDN_VERIFY_SLICES", slice_str.c_str());

        done_b.zero();
        {
          Encoder ev(ctx, libs, W, "p5a.rb.verify");
          expect(try_emit_gdn_verify_t8_mega(
                     ev, W, kh, hv, kd, vd, conv, 4U, ref_of(qkv_b),
                     ref_of(cw_b), ref_of(hist_b), ref_of(a_b), ref_of(b_b),
                     ref_of(alog_b), ref_of(dt_b), ref_of(st_init_b),
                     ref_of(z_b), ref_of(nw_b), ref_of(out_opt_b), false,
                     ref_of(rqkv_opt_b), ref_of(rkeys_opt_b),
                     ref_of(rdec_opt_b), ref_of(rdel_opt_b), ref_of(rec_scr_b),
                     ref_of(done_b), p_w, true, true, true),
                 "rollback verify mega emit failed");
          auto pv = ev.finish(false);
          (void)run_prof(pv, false);
        }

        for (U32 acc = 0U; acc <= W; ++acc) {
          const auto p_acc =
              words({kh, hv, kd, vd, conv, 4U, acc, word(1.0e-6f)});
          hist_fwd.write(std::as_bytes(std::span(hist_h)));
          if (st_f16) {
            st_fwd_b.write(std::as_bytes(std::span(st_f16_h)));
          } else {
            st_fwd_b.write(std::as_bytes(std::span(st_f32_h)));
          }
          if (acc > 0U) {
            Encoder ef(ctx, libs, acc, "p5a.rb.fwd");
            emit_gdn_conv_silu(ef, acc, conv, ref_of(qkv_b), ref_of(cw_b),
                               ref_of(hist_fwd), ref_of(conv_ref_b), p_acc,
                               true, /*qwen4_round_conv=*/true);
            emit_gdn_recurrent_forward(
                ef, acc, gv, kd, vd, ref_of(conv_ref_b), ref_of(a_b),
                ref_of(b_b), ref_of(alog_b), ref_of(dt_b), ref_of(st_fwd_b),
                ref_of(rec_fwd), p_acc, /*tb8_min_tokens=*/4U, {}, false, kh,
                hv, true, 80U, /*qwen4_l2=*/true);
            auto pf = ef.finish(false);
            (void)run_prof(pf, false);
          }

          hist_replay.write(std::as_bytes(std::span(hist_h)));
          if (st_f16) {
            st_rep_b.write(std::as_bytes(std::span(st_f16_h)));
          } else {
            st_rep_b.write(std::as_bytes(std::span(st_f32_h)));
          }
          {
            const U64 state_tgs = (U64(gv) * (kd >> 2U) + 127ULL) >> 7ULL;
            const U64 hist_tgs = (U64(conv >> 2U) + 127ULL) >> 7ULL;
            Encoder er(ctx, libs, acc, "p5a.rb.commit");
            auto &d = er.emit(
                "gdn_layer",
                st_f16 ? "omlx_m5_gdn_replay_prefix_commit_history_f16state"
                       : "omlx_m5_gdn_replay_prefix_commit_history",
                {.width = (state_tgs + hist_tgs) * 128ULL}, {.width = 128U},
                {ref_of(st_rep_b), ref_of(rkeys_opt_b), ref_of(rdec_opt_b),
                 ref_of(rdel_opt_b), ref_of(hist_replay), ref_of(rqkv_opt_b)});
            er.dynamic(d, 6, p_acc, 6U);
            auto pr = er.finish(false);
            (void)run_prof(pr, false);
          }

          const std::string rtag = "rollback W=" + std::to_string(W) +
                                   " acc=" + std::to_string(acc) +
                                   (st_f16 ? " f16st" : " f32st");
          expect(read_u16(hist_replay, hist_h.size()) ==
                     read_u16(hist_fwd, hist_h.size()),
                 rtag + ": committed history mismatch");
          if (st_f16) {
            expect(read_u16(st_rep_b, state_elems) ==
                       read_u16(st_fwd_b, state_elems),
                   rtag + ": committed FP16 state 0-ULP mismatch");
          } else {
            expect(read_u32(st_rep_b, state_elems) ==
                       read_u32(st_fwd_b, state_elems),
                   rtag + ": committed FP32 state 0-ULP mismatch");
          }
        }
      }
    }
  }

  // 5. 100-Iteration Chained 36L ICB Stress Test + 36L T=4 Standalone DRAM Microbench
  {
    constexpr U32 kLayers = 36U;
    constexpr U32 T4 = 4U;
    const auto p_t4 = words({kh, hv, kd, vd, conv, 4U, T4, word(1.0e-6f)});
    std::vector<MetalBuffer> st32_layers;
    std::vector<MetalBuffer> st16_layers;
    std::vector<MetalBuffer> hist_layers;
    st32_layers.reserve(kLayers);
    st16_layers.reserve(kLayers);
    hist_layers.reserve(kLayers);
    for (U32 l = 0; l < kLayers; ++l) {
      st32_layers.push_back(ctx.make_buffer(U64(state_elems) * 4ULL));
      st16_layers.push_back(ctx.make_buffer(U64(state_elems) * 2ULL));
      hist_layers.push_back(ctx.make_buffer(hist_h.size() * 2ULL));
      if (l == kLayers - 1U) {
        st32_layers.back().write(std::as_bytes(std::span(st_f32_h)));
        st16_layers.back().write(std::as_bytes(std::span(st_f16_h)));
        hist_layers.back().write(std::as_bytes(std::span(hist_h)));
      } else {
        st32_layers.back().zero();
        st16_layers.back().zero();
        hist_layers.back().zero();
      }
    }

    // Build 3-dispatch legacy 36L ICB reference (FP32 & FP16) + mega s4/s8 36L ICBs
    auto build_legacy_36l = [&](bool st_f16) {
      Encoder e(ctx, libs, T4,
                st_f16 ? "p5a.36l.legacy.f16" : "p5a.36l.legacy.f32");
      for (U32 l = 0; l < kLayers; ++l) {
        auto &sb = st_f16 ? st16_layers[l] : st32_layers[l];
        auto &cv = e.emit(
            "gdn_layer", "omlx_m5_qwen4_gdn_conv_silu_vec4_t8_verify_save",
            {.width = (conv + 3U) / 4U, .height = 1U},
            {.width = 64U, .height = 2U},
            {ref_of(qkv_b), ref_of(cw_b), ref_of(hist_layers[l]),
             ref_of(conv_ref_b), ref_of(rqkv_ref_b)});
        e.dynamic(cv, 5, p_t4, 6U);
        emit_gdn_recurrent_verify(
            e, gv, kd, vd, ref_of(conv_ref_b), ref_of(a_b), ref_of(b_b),
            ref_of(alog_b), ref_of(dt_b), ref_of(sb), ref_of(rec_ref_b),
            ref_of(rkeys_ref_b), ref_of(rdec_ref_b), ref_of(rdel_ref_b), p_t4,
            /*qwen4_l2=*/true);
        auto &ng = e.emit("gdn_layer", "omlx_m5_qwen4_gdn_norm_gate",
                          {.width = 32U, .height = U64(T4) * hv},
                          {.width = 32U},
                          {ref_of(rec_ref_b), ref_of(z_b), ref_of(nw_b),
                           ref_of(out_ref_b)});
        e.dynamic(ng, 4, p_t4, 6U);
      }
      auto prof = e.finish(true);
      expect(prof.plan.dispatch_count() == kLayers * 3U,
             "legacy 36L must be 108 dispatches");
      return prof;
    };

    auto build_mega_36l = [&](U32 slices, bool st_f16) {
      const std::string slice_str = std::to_string(slices);
      ScopedEnvVar env_s("OMLX_M5_GDN_VERIFY_SLICES", slice_str.c_str());
      Encoder e(ctx, libs, T4,
                "p5a.36l.mega.s" + slice_str + (st_f16 ? ".f16" : ".f32"));
      for (U32 l = 0; l < kLayers; ++l) {
        auto &sb = st_f16 ? st16_layers[l] : st32_layers[l];
        expect(try_emit_gdn_verify_t8_mega(
                   e, T4, kh, hv, kd, vd, conv, 4U, ref_of(qkv_b), ref_of(cw_b),
                   ref_of(hist_layers[l]), ref_of(a_b), ref_of(b_b),
                   ref_of(alog_b), ref_of(dt_b), ref_of(sb), ref_of(z_b),
                   ref_of(nw_b), ref_of(out_opt_b), false, ref_of(rqkv_opt_b),
                   ref_of(rkeys_opt_b), ref_of(rdec_opt_b), ref_of(rdel_opt_b),
                   ref_of(rec_scr_b), ref_of(done_b), p_t4, true, true, true),
               "36L mega emit failed");
      }
      auto prof = e.finish(true);
      expect(prof.plan.dispatch_count() == kLayers,
             "mega 36L must be 36 dispatches");
      return prof;
    };

    auto prof_leg32 = build_legacy_36l(false);
    auto prof_leg16 = build_legacy_36l(true);
    auto prof_s4_32 = build_mega_36l(4U, false);
    auto prof_s8_32 = build_mega_36l(8U, false);
    auto prof_s4_16 = build_mega_36l(4U, true);
    auto prof_s8_16 = build_mega_36l(8U, true);

    // Get expected final-layer outputs from legacy 36L ICBs
    (void)run_prof(prof_leg32, true);
    const auto exp32_out = read_u16(out_ref_b, U64(T4) * gv);
    const auto exp32_rdel = read_u32(rdel_ref_b, U64(T4) * gv);
    (void)run_prof(prof_leg16, true);
    const auto exp16_out = read_u16(out_ref_b, U64(T4) * gv);
    const auto exp16_rdel = read_u32(rdel_ref_b, U64(T4) * gv);

    // 100-iteration chained 36L ICB stress test (`0` deadlocks, `done_buf==0`, `0` NaN/Inf)
    const int stress_iters = shader_val ? 10 : 100;
    auto run_stress = [&](const char *label, auto &prof,
                          const std::vector<std::uint16_t> &exp_out,
                          const std::vector<std::uint32_t> &exp_rdel) {
      done_b.zero();
      for (int iter = 0; iter < stress_iters; ++iter) {
        (void)run_prof(prof, true);
      }
      const auto got_out = read_u16(out_opt_b, U64(T4) * gv);
      expect(got_out == exp_out,
             std::string(label) + ": 36L stress output mismatch");
      expect(read_u32(rdel_opt_b, U64(T4) * gv) == exp_rdel,
             std::string(label) + ": 36L stress replay_deltas mismatch");
      for (const auto b16 : got_out) {
        expect(std::isfinite(bf16_u16_to_f32(b16)),
               std::string(label) + ": NaN/Inf in 36L stress output");
      }
      for (const std::byte bv : done_b.read(0, done_buf_bytes)) {
        expect(bv == std::byte{0},
               std::string(label) + ": done_buf non-zero after 36L stress");
      }
    };
    run_stress("36L_s4_fp32", prof_s4_32, exp32_out, exp32_rdel);
    run_stress("36L_s8_fp32", prof_s8_32, exp32_out, exp32_rdel);
    run_stress("36L_s4_fp16", prof_s4_16, exp16_out, exp16_rdel);
    run_stress("36L_s8_fp16", prof_s8_16, exp16_out, exp16_rdel);

    // Interleaved 36L T=4 standalone DRAM-bound microbench (legacy 108d vs mega 36d)
    const int warmup = shader_val ? 1 : 5;
    const int iters = shader_val ? 3 : 20;
    using BenchRef = decltype(prof_leg32) *;
    struct BenchRow {
      const char *name;
      BenchRef prof;
      bool is_f16;
      U32 dispatches;
    };
    const std::array<BenchRow, 6> rows{{
        {"legacy_3disp_fp32", &prof_leg32, false, kLayers * 3U},
        {"mega_s4_fp32", &prof_s4_32, false, kLayers},
        {"mega_s8_fp32", &prof_s8_32, false, kLayers},
        {"legacy_3disp_fp16", &prof_leg16, true, kLayers * 3U},
        {"mega_s4_fp16", &prof_s4_16, true, kLayers},
        {"mega_s8_fp16", &prof_s8_16, true, kLayers},
    }};
    std::array<std::vector<double>, 6> samples;
    for (int i = 0; i < warmup; ++i) {
      for (std::size_t r = 0; r < rows.size(); ++r) {
        (void)run_prof(*rows[r].prof, true);
      }
    }
    for (int i = 0; i < iters; ++i) {
      for (std::size_t r = 0; r < rows.size(); ++r) {
        samples[r].push_back(run_prof(*rows[r].prof, true));
      }
    }

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "[P5a GDN Verify T=2..8 Mega] parity_cases=" << parity_cases
              << " max_mixer_bf16_ulp=" << max_mixer_ulp
              << " replay_ulp=0 rollback_ulp=0 stress_36l_iters="
              << stress_iters << '\n';
    double leg32_med = 0.0, leg16_med = 0.0;
    for (std::size_t r = 0; r < rows.size(); ++r) {
      auto &s = samples[r];
      std::sort(s.begin(), s.end());
      const double min_ms = s.front();
      const double med_ms = s[s.size() / 2U];
      const double state_read_bytes =
          double(kLayers) * double(state_elems) * (rows[r].is_f16 ? 2.0 : 4.0);
      const double gbs = (med_ms > 0.0) ? (state_read_bytes / (med_ms * 1e6)) : 0.0;
      if (r == 0) leg32_med = med_ms;
      if (r == 3) leg16_med = med_ms;
      const double ref_med = rows[r].is_f16 ? leg16_med : leg32_med;
      const double speedup = (med_ms > 0.0) ? (ref_med / med_ms) : 0.0;
      std::cout << "  36L T=4 " << std::setw(18) << std::left << rows[r].name
                << std::right << " disp=" << std::setw(3) << rows[r].dispatches
                << " min=" << std::setw(6) << min_ms << "ms med="
                << std::setw(6) << med_ms << "ms ("
                << std::setw(6) << (med_ms * 1000.0 / double(kLayers))
                << "us/L, " << std::setw(5) << gbs << " GB/s state-R, "
                << std::setprecision(2) << speedup << "x)"
                << std::setprecision(3) << '\n';
    }
  }
}

} // namespace

int main() {
  try {
    test_dflash_position_stats();
    test_replay_closed_loop();
    test_round_transaction();
    test_dynamic_convolution_and_context();
    test_selector_and_verification();
    test_frontend_preview();
    test_p5a_gdn_verify_t8_mega();
  } catch (const std::exception &error) {
    std::cerr << "D3 state/spec test failed: " << error.what() << '\n';
    return 1;
  }
  std::cout << "D3 state/spec tests passed\n";
  return 0;
}
