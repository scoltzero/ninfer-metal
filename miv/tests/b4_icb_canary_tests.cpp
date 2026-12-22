#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "omlx_m5/metal.h"

#ifndef OMLX_M5_ICB_CANARY_METALLIB_PATH
#error "OMLX_M5_ICB_CANARY_METALLIB_PATH is required"
#endif

namespace {

void expect(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <class Exception = std::exception, class Function>
void expect_throws(Function &&function, const std::string &message) {
  try {
    function();
  } catch (const Exception &) {
    return;
  }
  throw std::runtime_error(message);
}

void install_canary(omlx::m5::MetalContext &context) {
  context.register_library({
      .key = "b4.0.icb.canary.library",
      .path = OMLX_M5_ICB_CANARY_METALLIB_PATH,
  });
  const auto stage_a = context.warmup_pipeline({
      .key = "b4.0.icb.stage_a.pipeline",
      .library_key = "b4.0.icb.canary.library",
      .function_name = "omlx_m5_icb_stage_a",
      .variant = "icb",
      .support_indirect_command_buffers = true,
  });
  const auto stage_b = context.warmup_pipeline({
      .key = "b4.0.icb.stage_b.pipeline",
      .library_key = "b4.0.icb.canary.library",
      .function_name = "omlx_m5_icb_stage_b",
      .variant = "icb",
      .support_indirect_command_buffers = true,
  });
  expect(stage_a.indirect_command_buffers_enabled &&
             stage_b.indirect_command_buffers_enabled,
         "pipeline ICB support was not enabled");
}

void test_replay_and_fail_closed_fallbacks() {
  auto context = omlx::m5::MetalContext::create();
  install_canary(context);
  const auto &profile = context.capabilities().profile;
  expect(profile.probe.compute_icb_api,
         "current M4 host does not expose compute ICB API");
  expect(profile.probe.compute_icb_barrier,
         "current M4 host does not expose compute ICB barriers");
  expect(profile.probe.residency_sets,
         "current M4 host does not expose residency sets");
  expect(profile.compute_icb_eligible,
         "current M4 host was not accepted for classic compute ICB");

  const auto replay = context.run_icb_canary(
      "b4.0.icb.stage_a.pipeline", "b4.0.icb.stage_b.pipeline",
      {.iterations = 128, .element_count = 257});
  const auto expected_route = profile.metal4_icb_eligible
                                  ? std::string("metal4_compute_icb")
                                  : std::string("classic_compute_icb");
  expect(replay.execution_route == expected_route,
         "eligible canary did not execute through an ICB");
  expect(!profile.metal4_icb_eligible || replay.metal4_pipeline_icb_enabled,
         "Metal 4 route did not use Metal 4 ICB-qualified pipelines");
  expect(replay.pipeline_icb_enabled && replay.dependency_barrier_encoded &&
             replay.bit_exact && replay.changing_parameters_observed &&
             replay.resources_released,
         "ICB replay correctness contract failed");
  expect(replay.icb_recordings == 1 && replay.icb_resets == 1 &&
             replay.icb_execute_calls == 128 &&
             replay.token_loop_icb_recordings == 0 &&
             replay.replay_command_buffer_commits == 128 &&
             replay.oracle_execute_batch_commits == 128 &&
             replay.compared_iterations == 128,
         "ICB recording/replay accounting changed");

  const auto missing_barrier = context.run_icb_canary(
      "b4.0.icb.stage_a.pipeline", "b4.0.icb.stage_b.pipeline",
      {.iterations = 4, .element_count = 257, .omit_dependency_barrier = true});
  expect(missing_barrier.execution_route == "execute_batch_fallback" &&
             missing_barrier.fallback_reason == "dependency_barrier_missing" &&
             !missing_barrier.dependency_barrier_encoded &&
             missing_barrier.icb_recordings == 0 &&
             missing_barrier.icb_execute_calls == 0 &&
             missing_barrier.bit_exact,
         "missing dependency barrier did not fail closed");

  const auto forced_fallback = context.run_icb_canary(
      "b4.0.icb.stage_a.pipeline", "b4.0.icb.stage_b.pipeline",
      {.iterations = 4,
       .element_count = 257,
       .force_execute_batch_fallback = true});
  expect(forced_fallback.execution_route == "execute_batch_fallback" &&
             forced_fallback.fallback_reason ==
                 "forced_execute_batch_fallback" &&
             forced_fallback.icb_recordings == 0 &&
             forced_fallback.icb_execute_calls == 0 &&
             forced_fallback.bit_exact && forced_fallback.resources_released,
         "forced ICB fallback did not preserve correctness");
}

void test_replay_icb_batch_barriers_and_stats_locking() {
  using namespace omlx::m5;
  auto context = MetalContext::create();
  install_canary(context);

  struct CanaryParams {
    std::uint32_t addend = 0;
    std::uint32_t multiplier = 1;
    std::uint32_t xor_mask = 0;
    std::uint32_t element_count = 0;
  };
  static_assert(sizeof(CanaryParams) == 16);

  constexpr std::uint32_t kCount = 257;
  constexpr std::uint64_t kBytes = std::uint64_t(kCount) * sizeof(std::uint32_t);
  std::vector<std::uint32_t> source_vals(kCount);
  for (std::uint32_t i = 0; i < kCount; ++i) {
    source_vals[i] = i * 2654435761U + 17U;
  }
  auto source = context.upload(std::as_bytes(std::span(source_vals)));
  auto middle = context.make_buffer(kBytes);
  auto output = context.make_buffer(kBytes);
  auto oracle_middle = context.make_buffer(kBytes);
  auto oracle_output = context.make_buffer(kBytes);

  auto params = context.make_parameter_table({
      .key = "mivr11.icb_batch.params",
      .byte_size = sizeof(CanaryParams),
      .fields = {{.key = "step",
                  .offset = 0,
                  .size = sizeof(CanaryParams),
                  .alignment = 4}},
  });

  const auto make_stage_plan = [&](std::string key, std::string pipeline_key) {
    const auto threads = std::max<std::uint64_t>(
        1, context.pipeline_info(pipeline_key).thread_execution_width);
    return context.prepare_command_plan({
        .key = std::move(key),
        .icb_qualified = true,
        .dispatches = {{
            .pipeline_key = std::move(pipeline_key),
            .kind = MetalDispatchKind::threads,
            .barrier_before = true,
            .grid = {.width = kCount, .height = 1, .depth = 1},
            .threads_per_threadgroup = {.width = threads, .height = 1, .depth = 1},
            .resources = {{.argument_index = 0,
                           .resource_slot = 0,
                           .minimum_bytes = kBytes},
                          {.argument_index = 1,
                           .resource_slot = 1,
                           .minimum_bytes = kBytes}},
            .dynamic_arguments = {{.argument_index = 2,
                                   .parameter_offset = 0,
                                   .minimum_bytes = sizeof(CanaryParams)}},
        }},
        .ranges = {{.key = "full", .location = 0, .length = 1}},
    });
  };

  const auto plan_a =
      make_stage_plan("mivr11.plan_a", "b4.0.icb.stage_a.pipeline");
  const auto plan_b =
      make_stage_plan("mivr11.plan_b", "b4.0.icb.stage_b.pipeline");

  auto prof_a = context.prepare_icb_profile(
      "mivr11.prof_a",
      {.plan = &plan_a,
       .bindings = {{0, &source, 0}, {1, &middle, 0}},
       .parameters = &params});
  auto prof_b = context.prepare_icb_profile(
      "mivr11.prof_b",
      {.plan = &plan_b,
       .bindings = {{0, &middle, 0}, {1, &output, 0}},
       .parameters = &params});

  const std::array<MetalCommandInvocation, 2> oracle_calls{{
      {.plan = &plan_a,
       .bindings = {{0, &source, 0}, {1, &oracle_middle, 0}},
       .parameters = &params},
      {.plan = &plan_b,
       .bindings = {{0, &oracle_middle, 0}, {1, &oracle_output, 0}},
       .parameters = &params},
  }};
  const std::array<MetalIcbProfile *const, 2> batch_profiles{&prof_a, &prof_b};

  // Concurrent stats() reader verifies replay_icb_batch locks profile mutexes.
  std::atomic<bool> stop_reader{false};
  std::atomic<std::uint64_t> stat_reads{0};
  std::atomic<bool> stats_bad{false};
  std::thread reader([&] {
    while (!stop_reader.load(std::memory_order_acquire)) {
      const auto sa = prof_a.stats();
      const auto sb = prof_b.stats();
      if (sa.replay_count > 64 || sb.replay_count > 64) {
        stats_bad.store(true, std::memory_order_relaxed);
      }
      stat_reads.fetch_add(1, std::memory_order_relaxed);
    }
  });
  struct ReaderGuard {
    std::atomic<bool> &stop;
    std::thread &t;
    ~ReaderGuard() {
      stop.store(true, std::memory_order_release);
      if (t.joinable()) t.join();
    }
  } reader_guard{stop_reader, reader};

  constexpr std::uint32_t kIters = 64;
  for (std::uint32_t iter = 0; iter < kIters; ++iter) {
    const CanaryParams p{
        .addend = 13U + iter * 7U,
        .multiplier = 3U + (iter % 5U) * 2U,
        .xor_mask = 0xA5A50000U ^ (iter * 257U),
        .element_count = kCount,
    };
    params.write("step", std::as_bytes(std::span(&p, 1)));
    static_cast<void>(context.replay_icb_batch(batch_profiles));
    static_cast<void>(context.execute_batch(oracle_calls));
    const auto actual = output.read(0, kBytes);
    const auto expected = oracle_output.read(0, kBytes);
    expect(actual == expected,
           "MIVR-11 replay_icb_batch producer->consumer mismatch at iter " +
               std::to_string(iter));
  }

  stop_reader.store(true, std::memory_order_release);
  reader.join();

  expect(!stats_bad.load() && stat_reads.load() > 0 &&
             prof_a.stats().replay_count == kIters &&
             prof_b.stats().replay_count == kIters,
         "MIVR-11 replay_icb_batch stats accounting/locking failed");

  if (context.capabilities().metal4_nax_runtime) {
    const auto timed = context.replay_icb_batch(batch_profiles, true);
    expect(timed.profile_gpu_ms.size() == batch_profiles.size(),
           "Stage 9-1(a) replay_icb_batch profile_gpu_ms size mismatch");
    for (double ms : timed.profile_gpu_ms) {
      expect(ms >= 0.0 && std::isfinite(ms),
             "Stage 9-1(a) replay_icb_batch profile_gpu_ms invalid");
    }
    const auto timed_async = context.wait_submission(
        context.replay_icb_batch_async(batch_profiles, true));
    expect(timed_async.profile_gpu_ms.size() == batch_profiles.size(),
           "Stage 9-1(a) replay_icb_batch_async profile_gpu_ms size mismatch");
    for (double ms : timed_async.profile_gpu_ms) {
      expect(ms >= 0.0 && std::isfinite(ms),
             "Stage 9-1(a) replay_icb_batch_async profile_gpu_ms invalid");
    }
    std::cout << "  [Stage 9-1a] sync_ts=[" << timed.profile_gpu_ms[0] << ", "
              << timed.profile_gpu_ms[1] << "] ms  async_ts=["
              << timed_async.profile_gpu_ms[0] << ", "
              << timed_async.profile_gpu_ms[1] << "] ms\n";
  }
}

void test_icb_rejects_threadgroups_indirect() {
  using namespace omlx::m5;
  auto context = MetalContext::create();
  install_canary(context);

  const auto threads = std::max<std::uint64_t>(
      1, context.pipeline_info("b4.0.icb.stage_a.pipeline")
             .thread_execution_width);
  expect_throws<std::invalid_argument>(
      [&] {
        static_cast<void>(context.prepare_command_plan({
            .key = "mivr19.indirect_icb_rejected",
            .icb_qualified = true,
            .dispatches = {{
                .pipeline_key = "b4.0.icb.stage_a.pipeline",
                .kind = MetalDispatchKind::threadgroups_indirect,
                .grid = {.width = 1, .height = 1, .depth = 1},
                .threads_per_threadgroup = {.width = threads,
                                            .height = 1,
                                            .depth = 1},
                .resources = {{.argument_index = 0,
                               .resource_slot = 0,
                               .minimum_bytes = 64},
                              {.argument_index = 1,
                               .resource_slot = 1,
                               .minimum_bytes = 64}},
                .dynamic_arguments = {{.argument_index = 2,
                                       .parameter_offset = 0,
                                       .minimum_bytes = 16}},
                .indirect_grid_resource_slot = 2,
                .indirect_grid_offset = 0,
            }},
            .ranges = {{.key = "full", .location = 0, .length = 1}},
        }));
      },
      "MIVR-19 ICB-qualified plan accepted threadgroups_indirect dispatch");
}

void test_async_icb_barrier_and_profile_lifetime() {
  using namespace omlx::m5;
  auto context = MetalContext::create();
  install_canary(context);

  struct CanaryParams {
    std::uint32_t addend = 0;
    std::uint32_t multiplier = 1;
    std::uint32_t xor_mask = 0;
    std::uint32_t element_count = 0;
  };
  static_assert(sizeof(CanaryParams) == 16);

  constexpr std::uint32_t kCount = 65536;
  constexpr std::uint64_t kBytes = std::uint64_t(kCount) * sizeof(std::uint32_t);
  std::vector<std::uint32_t> source_vals(kCount);
  for (std::uint32_t i = 0; i < kCount; ++i) {
    source_vals[i] = i * 2654435761U + 29U;
  }
  auto source = context.upload(std::as_bytes(std::span(source_vals)));
  auto middle = context.make_buffer(kBytes);
  auto output = context.make_buffer(kBytes);
  auto oracle_middle = context.make_buffer(kBytes);
  auto oracle_output = context.make_buffer(kBytes);

  auto params = context.make_parameter_table({
      .key = "mivr18_21.params",
      .byte_size = sizeof(CanaryParams),
      .fields = {{.key = "step",
                  .offset = 0,
                  .size = sizeof(CanaryParams),
                  .alignment = 4}},
  });

  const auto threads_a = std::max<std::uint64_t>(
      1, context.pipeline_info("b4.0.icb.stage_a.pipeline")
             .thread_execution_width);
  const auto threads_b = std::max<std::uint64_t>(
      1, context.pipeline_info("b4.0.icb.stage_b.pipeline")
             .thread_execution_width);
  const auto plan = context.prepare_command_plan({
      .key = "mivr18_21.two_stage",
      .icb_qualified = true,
      .dispatches =
          {
              {
                  .pipeline_key = "b4.0.icb.stage_a.pipeline",
                  .kind = MetalDispatchKind::threads,
                  .barrier_before = false,
                  .grid = {.width = kCount, .height = 1, .depth = 1},
                  .threads_per_threadgroup = {.width = threads_a,
                                              .height = 1,
                                              .depth = 1},
                  .resources = {{.argument_index = 0,
                                 .resource_slot = 0,
                                 .minimum_bytes = kBytes},
                                {.argument_index = 1,
                                 .resource_slot = 1,
                                 .minimum_bytes = kBytes}},
                  .dynamic_arguments = {{.argument_index = 2,
                                         .parameter_offset = 0,
                                         .minimum_bytes = sizeof(CanaryParams)}},
              },
              {
                  .pipeline_key = "b4.0.icb.stage_b.pipeline",
                  .kind = MetalDispatchKind::threads,
                  .barrier_before = true,
                  .grid = {.width = kCount, .height = 1, .depth = 1},
                  .threads_per_threadgroup = {.width = threads_b,
                                              .height = 1,
                                              .depth = 1},
                  .resources = {{.argument_index = 0,
                                 .resource_slot = 1,
                                 .minimum_bytes = kBytes},
                                {.argument_index = 1,
                                 .resource_slot = 2,
                                 .minimum_bytes = kBytes}},
                  .dynamic_arguments = {{.argument_index = 2,
                                         .parameter_offset = 0,
                                         .minimum_bytes = sizeof(CanaryParams)}},
              },
          },
      .ranges = {{.key = "full", .location = 0, .length = 2}},
  });

  const auto run_oracle = [&](const CanaryParams &p) {
    params.write("step", std::as_bytes(std::span(&p, 1)));
    static_cast<void>(context.execute(
        plan,
        std::array{MetalBufferBinding{0, &source, 0},
                   MetalBufferBinding{1, &oracle_middle, 0},
                   MetalBufferBinding{2, &oracle_output, 0}},
        &params));
    return oracle_output.read(0, kBytes);
  };

  // MIVR-18: submit_barrier() must synchronize in-flight replay_icb_async work.
  {
    auto prof = context.prepare_icb_profile(
        "mivr18.prof",
        {.plan = &plan,
         .bindings = {{0, &source, 0}, {1, &middle, 0}, {2, &output, 0}},
         .parameters = &params});
    const CanaryParams p{.addend = 19U,
                         .multiplier = 5U,
                         .xor_mask = 0x13579BDFU,
                         .element_count = kCount};
    const auto expected = run_oracle(p);
    middle.zero();
    output.zero();
    auto pending = context.replay_icb_async(prof);
    static_cast<void>(context.submit_barrier());
    expect(output.read(0, kBytes) == expected,
           "MIVR-18 submit_barrier() returned before async ICB work completed");
    static_cast<void>(context.wait_submission(std::move(pending)));
    expect(prof.stats().replay_count == 1,
           "MIVR-18 replay_count mismatch after wait_submission");
  }

  // MIVR-21 (move): moving MetalIcbProfile while replay_icb_async is in flight
  // must keep submission valid and update the moved profile's stats safely.
  {
    auto prof = context.prepare_icb_profile(
        "mivr21.move.prof",
        {.plan = &plan,
         .bindings = {{0, &source, 0}, {1, &middle, 0}, {2, &output, 0}},
         .parameters = &params});
    const CanaryParams p{.addend = 37U,
                         .multiplier = 7U,
                         .xor_mask = 0x2468ACE0U,
                         .element_count = kCount};
    const auto expected = run_oracle(p);
    middle.zero();
    output.zero();
    auto pending = context.replay_icb_async(prof);
    MetalIcbProfile moved_prof = std::move(prof);
    expect(!prof.valid() && moved_prof.valid(),
           "MIVR-21 MetalIcbProfile move state invalid");
    static_cast<void>(context.wait_submission(std::move(pending)));
    expect(output.read(0, kBytes) == expected &&
               moved_prof.stats().replay_count == 1,
           "MIVR-21 wait_submission failed after moving MetalIcbProfile");
  }

  // MIVR-21 (destroy): destroying MetalIcbProfile before wait_submission must
  // keep underlying ICB/residency resources alive without UAF.
  {
    const CanaryParams p{.addend = 53U,
                         .multiplier = 11U,
                         .xor_mask = 0xCAFEBABEU,
                         .element_count = kCount};
    const auto expected = run_oracle(p);
    middle.zero();
    output.zero();
    MetalPendingSubmission pending;
    {
      auto ephemeral_prof = context.prepare_icb_profile(
          "mivr21.destroy.prof",
          {.plan = &plan,
           .bindings = {{0, &source, 0}, {1, &middle, 0}, {2, &output, 0}},
           .parameters = &params});
      pending = context.replay_icb_async(ephemeral_prof);
    }
    expect(pending.valid(), "MIVR-21 pending submission invalidated on profile destroy");
    static_cast<void>(context.wait_submission(std::move(pending)));
    expect(output.read(0, kBytes) == expected,
           "MIVR-21 wait_submission output mismatch after profile destruction");
  }
}

void test_replay_icb_batch_async_and_gpu_param_patch() {
  using namespace omlx::m5;
  auto context = MetalContext::create();
  install_canary(context);

  struct CanaryParams {
    std::uint32_t addend = 0;
    std::uint32_t multiplier = 1;
    std::uint32_t xor_mask = 0;
    std::uint32_t element_count = 0;
  };
  static_assert(sizeof(CanaryParams) == 16);

  constexpr std::uint32_t kCount = 257;
  constexpr std::uint64_t kBytes = std::uint64_t(kCount) * sizeof(std::uint32_t);
  std::vector<std::uint32_t> src_a_vals(kCount);
  std::vector<std::uint32_t> src_b_vals(kCount);
  for (std::uint32_t i = 0; i < kCount; ++i) {
    src_a_vals[i] = i * 2654435761U + 3U;
    src_b_vals[i] = i * 1140071481U + 9U;
  }
  auto src_a = context.upload(std::as_bytes(std::span(src_a_vals)));
  auto mid_a = context.make_buffer(kBytes);
  auto out_a = context.make_buffer(kBytes);
  auto src_b = context.upload(std::as_bytes(std::span(src_b_vals)));
  auto mid_b = context.make_buffer(kBytes);
  auto out_b = context.make_buffer(kBytes);

  auto params_a = context.make_parameter_table({
      .key = "async_batch.params_a",
      .byte_size = sizeof(CanaryParams),
      .fields = {{.key = "step",
                  .offset = 0,
                  .size = sizeof(CanaryParams),
                  .alignment = 4}},
  });
  auto params_b = context.make_parameter_table({
      .key = "async_batch.params_b",
      .byte_size = sizeof(CanaryParams),
      .fields = {{.key = "step",
                  .offset = 0,
                  .size = sizeof(CanaryParams),
                  .alignment = 4}},
  });

  const auto make_stage_plan = [&](std::string key, std::string pipeline_key,
                                   std::uint32_t grid_w, std::uint64_t min_bytes) {
    const auto threads = std::max<std::uint64_t>(
        1, context.pipeline_info(pipeline_key).thread_execution_width);
    return context.prepare_command_plan({
        .key = std::move(key),
        .icb_qualified = true,
        .dispatches = {{
            .pipeline_key = std::move(pipeline_key),
            .kind = MetalDispatchKind::threads,
            .barrier_before = true,
            .grid = {.width = grid_w, .height = 1, .depth = 1},
            .threads_per_threadgroup = {.width = threads, .height = 1, .depth = 1},
            .resources = {{.argument_index = 0,
                           .resource_slot = 0,
                           .minimum_bytes = min_bytes},
                          {.argument_index = 1,
                           .resource_slot = 1,
                           .minimum_bytes = min_bytes}},
            .dynamic_arguments = {{.argument_index = 2,
                                   .parameter_offset = 0,
                                   .minimum_bytes = sizeof(CanaryParams)}},
        }},
        .ranges = {{.key = "full", .location = 0, .length = 1}},
    });
  };

  const auto plan_a = make_stage_plan(
      "async_batch.plan_a", "b4.0.icb.stage_a.pipeline", kCount, kBytes);
  const auto plan_b = make_stage_plan(
      "async_batch.plan_b", "b4.0.icb.stage_b.pipeline", kCount, kBytes);

  auto prof_a0 = context.prepare_icb_profile(
      "async_batch.a0",
      {.plan = &plan_a,
       .bindings = {{0, &src_a, 0}, {1, &mid_a, 0}},
       .parameters = &params_a});
  auto prof_a1 = context.prepare_icb_profile(
      "async_batch.a1",
      {.plan = &plan_b,
       .bindings = {{0, &mid_a, 0}, {1, &out_a, 0}},
       .parameters = &params_a});
  auto prof_b0 = context.prepare_icb_profile(
      "async_batch.b0",
      {.plan = &plan_a,
       .bindings = {{0, &src_b, 0}, {1, &mid_b, 0}},
       .parameters = &params_b});
  auto prof_b1 = context.prepare_icb_profile(
      "async_batch.b1",
      {.plan = &plan_b,
       .bindings = {{0, &mid_b, 0}, {1, &out_b, 0}},
       .parameters = &params_b});

  // 1) Two concurrent in-flight replay_icb_batch_async submissions on separate params/buffers.
  {
    const CanaryParams pa{
        .addend = 21U, .multiplier = 3U, .xor_mask = 0x55551111U, .element_count = kCount};
    const CanaryParams pb{
        .addend = 43U, .multiplier = 5U, .xor_mask = 0xAAAABBBB, .element_count = kCount};
    params_a.write("step", std::as_bytes(std::span(&pa, 1)));
    params_b.write("step", std::as_bytes(std::span(&pb, 1)));
    mid_a.zero();
    out_a.zero();
    mid_b.zero();
    out_b.zero();
    std::array<MetalIcbProfile *, 2> batch_a{&prof_a0, &prof_a1};
    std::array<MetalIcbProfile *, 2> batch_b{&prof_b0, &prof_b1};
    auto pend_a = context.replay_icb_batch_async(batch_a);
    auto pend_b = context.replay_icb_batch_async(batch_b);
    const auto sub_a = context.wait_submission(std::move(pend_a));
    const auto sub_b = context.wait_submission(std::move(pend_b));
    expect(sub_a.dispatch_count == 2 && sub_b.dispatch_count == 2,
           "async batch dispatch_count mismatch");
    expect(prof_a0.stats().replay_count == 1 && prof_a1.stats().replay_count == 1 &&
               prof_b0.stats().replay_count == 1 && prof_b1.stats().replay_count == 1,
           "async batch replay_count mismatch");

    std::vector<std::uint32_t> got_a(kCount), got_b(kCount);
    const auto raw_a = out_a.read(0, kBytes);
    const auto raw_b = out_b.read(0, kBytes);
    std::memcpy(got_a.data(), raw_a.data(), kBytes);
    std::memcpy(got_b.data(), raw_b.data(), kBytes);
    for (std::uint32_t i = 0; i < kCount; ++i) {
      const std::uint32_t exp_a = ((src_a_vals[i] + pa.addend) * pa.multiplier) ^ pa.xor_mask;
      const std::uint32_t exp_b = ((src_b_vals[i] + pb.addend) * pb.multiplier) ^ pb.xor_mask;
      expect(got_a[i] == exp_a && got_b[i] == exp_b,
             "concurrent replay_icb_batch_async output mismatch");
    }
  }

  // 2) GPU-side write into target MetalParameterTable::backing_buffer() in ICB 0
  //    consumed as constant buffer in ICB 1 within one replay_icb_batch_async call.
  {
    const CanaryParams patch_cfg{
        .addend = 0U, .multiplier = 1U, .xor_mask = 0U, .element_count = 4U};
    const CanaryParams gpu_written_target{
        .addend = 77U, .multiplier = 9U, .xor_mask = 0x13572468U, .element_count = kCount};
    const CanaryParams stale_init{
        .addend = 0U, .multiplier = 1U, .xor_mask = 0U, .element_count = 1U};
    params_a.write("step", std::as_bytes(std::span(&patch_cfg, 1)));
    params_b.write("step", std::as_bytes(std::span(&stale_init, 1)));

    std::array<std::uint32_t, 4> patch_words{
        gpu_written_target.addend,
        gpu_written_target.multiplier,
        gpu_written_target.xor_mask,
        gpu_written_target.element_count,
    };
    auto patch_src = context.upload(std::as_bytes(std::span(patch_words)));
    const auto plan_patch = make_stage_plan(
        "async_batch.plan_patch", "b4.0.icb.stage_a.pipeline", 4U, sizeof(CanaryParams));
    auto prof_patch = context.prepare_icb_profile(
        "async_batch.patch_params_b",
        {.plan = &plan_patch,
         .bindings = {{0, &patch_src, 0}, {1, &params_b.backing_buffer(), 0}},
         .parameters = &params_a});

    mid_b.zero();
    out_b.zero();
    std::array<MetalIcbProfile *, 3> patched_batch{&prof_patch, &prof_b0, &prof_b1};
    auto pend = context.replay_icb_batch_async(patched_batch);
    const auto sub = context.wait_submission(std::move(pend));
    expect(sub.dispatch_count == 3,
           "patched async batch dispatch_count mismatch");

    std::vector<std::uint32_t> got_b(kCount);
    const auto raw_b = out_b.read(0, kBytes);
    std::memcpy(got_b.data(), raw_b.data(), kBytes);
    for (std::uint32_t i = 0; i < kCount; ++i) {
      const std::uint32_t exp_b =
          ((src_b_vals[i] + gpu_written_target.addend) *
           gpu_written_target.multiplier) ^
          gpu_written_target.xor_mask;
      expect(got_b[i] == exp_b,
             "GPU-patched MetalParameterTable::backing_buffer() constant visibility mismatch");
    }
  }
}

void bench_s9_3_icb_unit_cost(const std::string &metallib_dir) {
  using namespace omlx::m5;
  auto context = MetalContext::create();
  context.register_library({
      .key = "b4.0.icb.canary.library",
      .path = OMLX_M5_ICB_CANARY_METALLIB_PATH,
  });
  const auto p_one = context.warmup_pipeline({
      .key = "s9_3.float4_one",
      .library_key = "b4.0.icb.canary.library",
      .function_name = "omlx_m5_icb_bench_float4_one",
      .variant = "icb",
      .support_indirect_command_buffers = true,
  });
  const auto p_loop = context.warmup_pipeline({
      .key = "s9_3.float4_loop",
      .library_key = "b4.0.icb.canary.library",
      .function_name = "omlx_m5_icb_bench_float4_loop",
      .variant = "icb",
      .support_indirect_command_buffers = true,
  });
  expect(p_one.indirect_command_buffers_enabled &&
             p_loop.indirect_command_buffers_enabled,
         "bench_s9_3 canary pipelines not ICB-enabled");

  struct BenchParams {
    float scale = 1.0001F;
    float bias = 0.0001F;
    std::uint32_t element_count = 1;
    std::uint32_t iters = 1;
    std::uint32_t mask = 0;
    std::uint32_t pad0 = 0;
  };
  static_assert(sizeof(BenchParams) == 24);

  auto median_us = [](std::vector<double> v) -> double {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2U];
  };
  auto ols_fit = [](const std::vector<double> &xs,
                    const std::vector<double> &ys) -> std::pair<double, double> {
    const double n = static_cast<double>(xs.size());
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (std::size_t i = 0; i < xs.size(); ++i) {
      sx += xs[i];
      sy += ys[i];
      sxx += xs[i] * xs[i];
      sxy += xs[i] * ys[i];
    }
    const double denom = n * sxx - sx * sx;
    const double slope = (denom > 0.0) ? (n * sxy - sx * sy) / denom : 0.0;
    const double intercept = (sy - slope * sx) / n;
    return {intercept, slope};
  };
  auto measure_profile = [&](MetalIcbProfile &prof, std::uint32_t warm,
                             std::uint32_t iters) -> std::pair<double, double> {
    for (std::uint32_t i = 0; i < warm; ++i) (void)context.replay_icb(prof);
    std::vector<double> us;
    us.reserve(iters);
    double sum = 0.0;
    for (std::uint32_t i = 0; i < iters; ++i) {
      const double u = context.replay_icb(prof).timing.gpu_ms * 1000.0;
      us.push_back(u);
      sum += u;
    }
    return {median_us(us), sum / static_cast<double>(iters)};
  };

  constexpr std::uint32_t kWarm = 20;
  constexpr std::uint32_t kIters = 100;
  constexpr std::uint32_t kBufBytes = 256U * 1024U; // 16384 float4
  auto buf_a = context.make_buffer(kBufBytes);
  auto buf_b = context.make_buffer(kBufBytes);
  buf_a.zero();
  buf_b.zero();
  const std::array<std::uint32_t, 4> n_list{10U, 40U, 100U, 400U};

  std::cout << "=== Stage 9-3(e): M5U ICB Unit-Cost Microbenchmark ===\n";
  // Suite 1: tiny 1-TG float4 kernel.
  {
    std::vector<double> xs, y_bar, y_nobar, y_merge;
    std::cout << "--- Suite 1: Tiny float4 (1 TG x 32 thr, 1 elem) ---\n";
    std::cout << "N,with_barrier_p50_us,with_barrier_mean_us,no_barrier_p50_us,no_barrier_mean_us,merged_p50_us,merged_mean_us\n";
    for (std::uint32_t N : n_list) {
      xs.push_back(double(N));
      const BenchParams bp_one{1.0001F, 0.0001F, 1U, 1U, 0U, 0U};
      const BenchParams bp_loop{1.0001F, 0.0001F, 1U, N, 0U, 0U};
      auto params = context.make_parameter_table({
          .key = "s9_3.s1.p." + std::to_string(N),
          .byte_size = 256U,
          .fields = {{.key = "step", .offset = 0, .size = 256U, .alignment = 16}},
      });
      std::vector<std::byte> pdata(256, std::byte{0});
      std::memcpy(pdata.data(), &bp_one, sizeof(bp_one));
      params.write("step", pdata);

      // with_barrier: ping-pong buf_a <-> buf_b
      double b_p50 = 0.0, b_mn = 0.0;
      {
        std::vector<MetalDispatchDescriptor> ds;
        std::vector<MetalCommandRangeDescriptor> rs;
        ds.reserve(N);
        for (std::uint32_t i = 0; i < N; ++i) {
          const std::uint32_t in_slot = (i & 1U);
          const std::uint32_t out_slot = 1U - in_slot;
          ds.push_back({
              .pipeline_key = "s9_3.float4_one",
              .kind = MetalDispatchKind::threads,
              .barrier_before = (i != 0U),
              .grid = {.width = 32U, .height = 1U, .depth = 1U},
              .threads_per_threadgroup = {.width = 32U, .height = 1U, .depth = 1U},
              .resources = {{0, in_slot, 16U}, {1, out_slot, 16U}},
              .dynamic_arguments = {{2, 0U, sizeof(BenchParams)}},
          });
        }
        rs.push_back({"full", 0U, N});
        auto plan = context.prepare_command_plan({
            .key = "s9_3.s1.bar." + std::to_string(N),
            .icb_qualified = true,
            .dispatches = std::move(ds),
            .ranges = std::move(rs),
        });
        auto prof = context.prepare_icb_profile(
            plan.key(), {.plan = &plan,
                         .bindings = {{0, &buf_a, 0}, {1, &buf_b, 0}},
                         .parameters = &params});
        std::tie(b_p50, b_mn) = measure_profile(prof, kWarm, kIters);
        y_bar.push_back(b_p50);
      }

      // no_barrier: disjoint 256-byte slices in buf_b (all read buf_a[0])
      double nb_p50 = 0.0, nb_mn = 0.0;
      {
        std::vector<MetalDispatchDescriptor> ds;
        std::vector<MetalBufferBinding> binds;
        binds.push_back({0U, &buf_a, 0U});
        ds.reserve(N);
        for (std::uint32_t i = 0; i < N; ++i) {
          const std::uint32_t slot = 1U + i;
          binds.push_back({slot, &buf_b, std::uint64_t(i) * 256ULL});
          ds.push_back({
              .pipeline_key = "s9_3.float4_one",
              .kind = MetalDispatchKind::threads,
              .barrier_before = false,
              .grid = {.width = 32U, .height = 1U, .depth = 1U},
              .threads_per_threadgroup = {.width = 32U, .height = 1U, .depth = 1U},
              .resources = {{0, 0U, 16U}, {1, slot, 16U}},
              .dynamic_arguments = {{2, 0U, sizeof(BenchParams)}},
          });
        }
        auto plan = context.prepare_command_plan({
            .key = "s9_3.s1.nobar." + std::to_string(N),
            .icb_qualified = true,
            .dispatches = std::move(ds),
            .ranges = {{"full", 0U, N}},
        });
        auto prof = context.prepare_icb_profile(
            plan.key(), {.plan = &plan, .bindings = binds, .parameters = &params});
        std::tie(nb_p50, nb_mn) = measure_profile(prof, kWarm, kIters);
        y_nobar.push_back(nb_p50);
      }

      // merged_1disp: 1 dispatch with loop iters=N
      double m_p50 = 0.0, m_mn = 0.0;
      {
        std::memcpy(pdata.data(), &bp_loop, sizeof(bp_loop));
        params.write("step", pdata);
        auto plan = context.prepare_command_plan({
            .key = "s9_3.s1.mrg." + std::to_string(N),
            .icb_qualified = true,
            .dispatches = {{
                .pipeline_key = "s9_3.float4_loop",
                .kind = MetalDispatchKind::threads,
                .barrier_before = false,
                .grid = {.width = 32U, .height = 1U, .depth = 1U},
                .threads_per_threadgroup = {.width = 32U, .height = 1U, .depth = 1U},
                .resources = {{0, 0U, 16U}, {1, 1U, 16U}},
                .dynamic_arguments = {{2, 0U, sizeof(BenchParams)}},
            }},
            .ranges = {{"full", 0U, 1U}},
        });
        auto prof = context.prepare_icb_profile(
            plan.key(), {.plan = &plan,
                         .bindings = {{0, &buf_a, 0}, {1, &buf_b, 0}},
                         .parameters = &params});
        std::tie(m_p50, m_mn) = measure_profile(prof, kWarm, kIters);
        y_merge.push_back(m_p50);
      }
      std::cout << N << "," << b_p50 << "," << b_mn << "," << nb_p50 << ","
                << nb_mn << "," << m_p50 << "," << m_mn << "\n";
    }
    const auto [cb_b, sl_b] = ols_fit(xs, y_bar);
    const auto [cb_nb, sl_nb] = ols_fit(xs, y_nobar);
    const auto [cb_m, sl_m] = ols_fit(xs, y_merge);
    std::cout << "FIT_S1: with_barrier=" << cb_b << " + " << sl_b << "*N us | "
              << "no_barrier=" << cb_nb << " + " << sl_nb << "*N us | "
              << "merged=" << cb_m << " + " << sl_m << "*N us | "
              << "=> dispatch_us=" << sl_nb << " barrier_us=" << (sl_b - sl_nb)
              << " merged_iter_us=" << sl_m << "\n";
  }

  // Suite 2: Realistic small-kernel pair (router 1 TG x 256 thr + combine 64 TG x 128 thr).
  {
    std::vector<double> xs, y_bar, y_nobar, y_merge;
    std::cout << "--- Suite 2: Router(1x256) + Combine(64x128) Grid-Matched Pair ---\n";
    std::cout << "N,with_barrier_p50_us,with_barrier_mean_us,no_barrier_p50_us,no_barrier_mean_us,merged_p50_us,merged_mean_us\n";
    auto big_a = context.make_buffer(64ULL * 128ULL * 16ULL * 2ULL); // 256 KiB
    auto big_b = context.make_buffer(64ULL * 128ULL * 16ULL * 2ULL);
    big_a.zero();
    big_b.zero();
    for (std::uint32_t N : n_list) {
      xs.push_back(double(N));
      const BenchParams bp_r{1.0001F, 0.0001F, 256U, 1U, 255U, 0U};
      const BenchParams bp_c{1.0001F, 0.0001F, 8192U, 1U, 8191U, 0U};
      auto params = context.make_parameter_table({
          .key = "s9_3.s2.p." + std::to_string(N),
          .byte_size = 512U,
          .fields = {{.key = "step", .offset = 0, .size = 512U, .alignment = 16}},
      });
      std::vector<std::byte> pdata(512, std::byte{0});
      std::memcpy(pdata.data(), &bp_r, sizeof(bp_r));
      std::memcpy(pdata.data() + 256, &bp_c, sizeof(bp_c));
      params.write("step", pdata);

      auto run_s2 = [&](bool use_bar) -> std::pair<double, double> {
        std::vector<MetalDispatchDescriptor> ds;
        ds.reserve(N);
        for (std::uint32_t i = 0; i < N; ++i) {
          const bool is_comb = (i & 1U) != 0U;
          const std::uint32_t in_s = (i & 1U);
          const std::uint32_t out_s = 1U - in_s;
          ds.push_back({
              .pipeline_key = "s9_3.float4_one",
              .kind = MetalDispatchKind::threads,
              .barrier_before = use_bar && (i != 0U),
              .grid = {.width = is_comb ? (64U * 128U) : 256U, .height = 1U, .depth = 1U},
              .threads_per_threadgroup = {.width = is_comb ? 128U : 256U, .height = 1U, .depth = 1U},
              .resources = {{0, use_bar ? in_s : 0U, 256U * 16U},
                            {1, use_bar ? out_s : (1U + (i & 1U)), 256U * 16U}},
              .dynamic_arguments = {{2, is_comb ? 256U : 0U, sizeof(BenchParams)}},
          });
        }
        auto plan = context.prepare_command_plan({
            .key = std::string(use_bar ? "s9_3.s2.bar." : "s9_3.s2.nobar.") +
                   std::to_string(N),
            .icb_qualified = true,
            .dispatches = std::move(ds),
            .ranges = {{"full", 0U, N}},
        });
        std::vector<MetalBufferBinding> binds = {{0, &big_a, 0}, {1, &big_b, 0}};
        if (!use_bar) {
          binds.push_back({2, &buf_b, 0});
        }
        auto prof = context.prepare_icb_profile(
            plan.key(), {.plan = &plan, .bindings = binds, .parameters = &params});
        return measure_profile(prof, kWarm, kIters);
      };
      const auto [b_p50, b_mn] = run_s2(true);
      const auto [nb_p50, nb_mn] = run_s2(false);
      y_bar.push_back(b_p50);
      y_nobar.push_back(nb_p50);

      // Merged: single dispatch doing N/2 router + N/2 combine work on 64*128 threads.
      const BenchParams bp_m{1.0001F, 0.0001F, 8192U, N / 2U, 8191U, 0U};
      std::memcpy(pdata.data(), &bp_m, sizeof(bp_m));
      params.write("step", pdata);
      auto plan_m = context.prepare_command_plan({
          .key = "s9_3.s2.mrg." + std::to_string(N),
          .icb_qualified = true,
          .dispatches = {{
              .pipeline_key = "s9_3.float4_loop",
              .kind = MetalDispatchKind::threads,
              .barrier_before = false,
              .grid = {.width = 64U * 128U, .height = 1U, .depth = 1U},
              .threads_per_threadgroup = {.width = 128U, .height = 1U, .depth = 1U},
              .resources = {{0, 0U, 8192U * 16U}, {1, 1U, 8192U * 16U}},
              .dynamic_arguments = {{2, 0U, sizeof(BenchParams)}},
          }},
          .ranges = {{"full", 0U, 1U}},
      });
      auto prof_m = context.prepare_icb_profile(
          plan_m.key(), {.plan = &plan_m,
                         .bindings = {{0, &big_a, 0}, {1, &big_b, 0}},
                         .parameters = &params});
      const auto [m_p50, m_mn] = measure_profile(prof_m, kWarm, kIters);
      y_merge.push_back(m_p50);
      std::cout << N << "," << b_p50 << "," << b_mn << "," << nb_p50 << ","
                << nb_mn << "," << m_p50 << "," << m_mn << "\n";
    }
    const auto [cb_b, sl_b] = ols_fit(xs, y_bar);
    const auto [cb_nb, sl_nb] = ols_fit(xs, y_nobar);
    const auto [cb_m, sl_m] = ols_fit(xs, y_merge);
    std::cout << "FIT_S2: with_barrier=" << cb_b << " + " << sl_b << "*N us | "
              << "no_barrier=" << cb_nb << " + " << sl_nb << "*N us | "
              << "merged=" << cb_m << " + " << sl_m << "*N us | "
              << "=> dispatch_us=" << sl_nb << " barrier_us=" << (sl_b - sl_nb)
              << " merged_iter_us=" << sl_m << "\n";
  }

  // Suite 3: Real MoE route_group_e256_bt + combine8_add_delta_bt kernels if metallib_dir given.
  if (!metallib_dir.empty()) {
    const auto moe_lib = std::filesystem::path(metallib_dir) / "omlx_m5_moe_nax.metallib";
    if (std::filesystem::exists(moe_lib)) {
      context.register_library({.key = "s9_3.moe_lib", .path = moe_lib});
      (void)context.warmup_pipeline({
          .key = "s9_3.moe_route",
          .library_key = "s9_3.moe_lib",
          .function_name = "omlx_m5_moe9_q4_route_group_e256_bt",
          .variant = "icb",
          .support_indirect_command_buffers = true,
      });
      (void)context.warmup_pipeline({
          .key = "s9_3.moe_comb",
          .library_key = "s9_3.moe_lib",
          .function_name = "omlx_m5_moe9_q4_combine8_add_delta_bt",
          .variant = "icb",
          .support_indirect_command_buffers = true,
      });
      struct MoeParams {
        std::uint32_t f = 512, h = 2048, rpk = 2048, sp = 512, sm = 1,
                      ne = 256, tk = 8, flags = 1, rows = 8;
      };
      MoeParams mp{};
      auto params = context.make_parameter_table({
          .key = "s9_3.s3.p",
          .byte_size = 256U,
          .fields = {{.key = "step", .offset = 0, .size = 256U, .alignment = 16}},
      });
      std::vector<std::byte> pdata(256, std::byte{0});
      std::memcpy(pdata.data(), &mp, sizeof(mp));
      params.write("step", pdata);

      auto logits = context.make_buffer(8ULL * 256ULL * 2ULL);
      auto rids = context.make_buffer(8ULL * 8ULL * 4ULL);
      auto rsc = context.make_buffer(8ULL * 8ULL * 2ULL);
      auto syncb = context.make_buffer(32768ULL);
      auto exp_out = context.make_buffer(8ULL * 8ULL * 2048ULL * 2ULL);
      auto delta = context.make_buffer(8ULL * 2048ULL * 2ULL);
      logits.zero(); rids.zero(); rsc.zero(); syncb.zero(); exp_out.zero(); delta.zero();

      std::cout << "--- Suite 3: Real MoE route_group(1x256) + combine8(64x8x128) ---\n";
      std::cout << "N,with_barrier_p50_us,no_barrier_p50_us\n";
      std::vector<double> xs, y_bar, y_nobar;
      for (std::uint32_t N : {10U, 40U, 100U}) {
        xs.push_back(double(N));
        auto run_s3 = [&](bool use_bar) -> double {
          std::vector<MetalDispatchDescriptor> ds;
          ds.reserve(N);
          for (std::uint32_t i = 0; i < N; ++i) {
            if ((i & 1U) == 0U) {
              ds.push_back({
                  .pipeline_key = "s9_3.moe_route",
                  .kind = MetalDispatchKind::threads,
                  .barrier_before = use_bar && (i != 0U),
                  .grid = {.width = 256U, .height = 1U, .depth = 1U},
                  .threads_per_threadgroup = {.width = 256U, .height = 1U, .depth = 1U},
                  .resources = {{0, 0U, logits.size()}, {1, 1U, rids.size()},
                                {2, 2U, rsc.size()}, {3, 3U, syncb.size()}},
                  .dynamic_arguments = {{4, 0U, sizeof(MoeParams)}},
              });
            } else {
              ds.push_back({
                  .pipeline_key = "s9_3.moe_comb",
                  .kind = MetalDispatchKind::threads,
                  .barrier_before = use_bar && (i != 0U),
                  .grid = {.width = 1024U, .height = 8U, .depth = 1U},
                  .threads_per_threadgroup = {.width = 128U, .height = 1U, .depth = 1U},
                  .resources = {{0, 4U, exp_out.size()}, {1, 5U, delta.size()}},
                  .dynamic_arguments = {{2, 0U, sizeof(MoeParams)}},
              });
            }
          }
          auto plan = context.prepare_command_plan({
              .key = std::string(use_bar ? "s9_3.s3.bar." : "s9_3.s3.nobar.") +
                     std::to_string(N),
              .icb_qualified = true,
              .dispatches = std::move(ds),
              .ranges = {{"full", 0U, N}},
          });
          auto prof = context.prepare_icb_profile(
              plan.key(), {.plan = &plan,
                           .bindings = {{0, &logits, 0}, {1, &rids, 0},
                                        {2, &rsc, 0}, {3, &syncb, 0},
                                        {4, &exp_out, 0}, {5, &delta, 0}},
                           .parameters = &params});
          return measure_profile(prof, kWarm, kIters).first;
        };
        const double bp = run_s3(true);
        const double nbp = run_s3(false);
        y_bar.push_back(bp);
        y_nobar.push_back(nbp);
        std::cout << N << "," << bp << "," << nbp << "\n";
      }
      const auto [cb_b, sl_b] = ols_fit(xs, y_bar);
      const auto [cb_nb, sl_nb] = ols_fit(xs, y_nobar);
      std::cout << "FIT_S3: with_barrier=" << cb_b << " + " << sl_b << "*N us | "
                << "no_barrier=" << cb_nb << " + " << sl_nb << "*N us | "
                << "=> diff(barrier_us)=" << (sl_b - sl_nb) << "\n";
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc >= 2 && std::strcmp(argv[1], "--bench-s9-3") == 0) {
      bench_s9_3_icb_unit_cost(argc >= 3 ? std::string(argv[2]) : std::string());
      return 0;
    }
    test_replay_and_fail_closed_fallbacks();
    test_replay_icb_batch_barriers_and_stats_locking();
    test_icb_rejects_threadgroups_indirect();
    test_async_icb_barrier_and_profile_lifetime();
    test_replay_icb_batch_async_and_gpu_param_patch();
    std::cout << "B4.0 compute ICB canary tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "B4.0 compute ICB canary failure: " << error.what() << '\n';
    return 1;
  }
}
