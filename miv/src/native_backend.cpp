#include "actkv_manager.h"
#include "chunk_blend_cache.h"
#include "native_backend.h"
#include "nvme_kv_tier.h"
#include "prefill_command_cost.h"
#include "qwen4_verify_budget.h"
#include "qwen_vision.h"
#include "round_cost.h"
#include "shared_prefix_cache.h"
#include "silicon_tuning.h"
#include "spec_controller.h"
#include "vision_mrope.h"

#include <algorithm>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <libproc.h>
#include <sys/sysctl.h>
#include <unistd.h>
#endif
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <list>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "forward_plan.h"
#include "lora_runtime.h"
#include "omlx_m5/artifact.h"
#include "omlx_m5/bounded_batch.h"
#include "omlx_m5/deepseek_v41_runtime_policy.h"
#include "omlx_m5/dflash_forward.h"
#include "omlx_m5/dispatch.h"
#include "omlx_m5/execution_contract.h"
#include "omlx_m5/gpu_arbiter.h"
#include "omlx_m5/layer_schedule.h"
#include "omlx_m5/lora.h"
#include "omlx_m5/materialization.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/mtp_forward.h"
#include "omlx_m5/prompt_lookup.h"
#include "omlx_m5/qwen_forward.h"
#include "omlx_m5/target_verify_gpu.h"
#include "native_request_controls.h"
#include "omlx_m5/request_stats_json.h"
#include "omlx_m5/topology_profile.h"
#include "omlx_m5/uma_memory_arbiter.h"

#include <atomic>
#include <iomanip>
#include <mach/mach_time.h>
#include <sstream>

namespace omlx::m5::phase_timing {

// Decode-thread phases (AR step / DFlash2 round) followed by serve push-thread
// phases. Names are exported verbatim as the Prometheus `phase` label.
enum Phase : std::size_t {
  ar_interval,     // advance() entry -> next advance() entry (AR decode)
  ar_sched_gap,    // advance() exit -> next advance() entry (engine loop)
  ar_pre,          // advance() entry -> advance_ar() entry
  ar_publish,      // publish_token (stop check + emit/push_event)
  ar_encode,       // enqueue_ar_step host (param patch + ICB commit)
  ar_finish_wait,  // finish_ar_step call -> host wake
  ar_readback,     // host wake -> finish_ar_step return (token readback)
  ar_sync_run,     // non-pipelined program().run (whole call)
  ar_post,         // record_ar_step/on_decode_settled/controller/stats
  ar_post_outer,   // advance_ar() return -> advance() exit
  ar_gpu,          // GPUStart -> GPUEnd
  ar_queue,        // commit -> GPUStart
  ar_wake,         // GPUEnd -> host wake
  ar_gpu_idle,     // previous step GPUEnd -> this step GPUStart
  sp_interval,     // advance() entry -> next advance() entry (DFlash2 round)
  sp_sched_gap,    // advance() exit -> next advance() entry
  sp_pre,          // advance() entry -> advance_dflash() entry
  sp_controller,   // spec query + controller K selection
  sp_prepare_draft,  // draft frontier/epoch sync
  sp_draft_host,   // draft propose host wall
  sp_draft_gpu,
  sp_draft_cb1_gpu,
  sp_draft_cb2_gpu,
  sp_tree_bridge_gpu,
  sp_draft_queue,
  sp_draft_wake,
  sp_flush_commit,   // wait for previous round's async commit
  sp_verify_host,    // verify (+ pipelined select enqueue) host wall
  sp_verify_gpu,
  sp_verify_queue,
  sp_verify_wake,
  sp_select,         // acceptance / selector host wall
  sp_select_gpu,
  sp_commit,         // KV/GDN commit_prefix (sync or async enqueue)
  sp_commit_gpu,
  sp_bookkeep,       // commit end -> publish start
  sp_publish,
  sp_post_outer,     // advance_dflash() return -> advance() exit
  sp_verify_to_draft,  // verify end (round N) -> draft begin (round N+1)
  sp_packed_draft_wall,
  sp_packed_draft_gpu,
  sp_packed_host_gap,
  sp_packed_verify_gpu,
  sp_packed_select_gpu,
  br_wait,           // push thread blocked in next_event_for
  br_handoff,        // decode-thread emit -> push thread wake
  br_detok,          // token bytes decode
  br_callback,       // gateway on_event callback
  kCount
};

constexpr std::array<const char *, kCount> kNames{
    "ar_interval", "ar_sched_gap", "ar_pre", "ar_publish", "ar_encode",
    "ar_finish_wait", "ar_readback", "ar_sync_run", "ar_post",
    "ar_post_outer", "ar_gpu", "ar_queue", "ar_wake", "ar_gpu_idle",
    "sp_interval", "sp_sched_gap", "sp_pre", "sp_controller",
    "sp_prepare_draft", "sp_draft_host", "sp_draft_gpu", "sp_draft_cb1_gpu",
    "sp_draft_cb2_gpu", "sp_tree_bridge_gpu", "sp_draft_queue",
    "sp_draft_wake", "sp_flush_commit", "sp_verify_host", "sp_verify_gpu",
    "sp_verify_queue", "sp_verify_wake", "sp_select", "sp_select_gpu",
    "sp_commit", "sp_commit_gpu", "sp_bookkeep", "sp_publish",
    "sp_post_outer", "sp_verify_to_draft", "sp_packed_draft_wall",
    "sp_packed_draft_gpu", "sp_packed_host_gap", "sp_packed_verify_gpu",
    "sp_packed_select_gpu", "br_wait", "br_handoff",
    "br_detok", "br_callback"};

constexpr std::array<double, 13> kBucketsUs{5,    10,   20,   50,    100,
                                            200,  500,  1000, 2000,  5000,
                                            10000, 20000, 50000};

struct Histogram {
  std::atomic<std::uint64_t> count{0};
  std::atomic<std::uint64_t> sum_ns{0};
  std::array<std::atomic<std::uint64_t>, kBucketsUs.size()> buckets{};
};

std::array<Histogram, kCount> &histograms() {
  static std::array<Histogram, kCount> h;
  return h;
}

std::atomic<double> g_last_emit_us{0.0};

bool enabled() noexcept {
  static const bool on = [] {
    const char *v = std::getenv("OMLX_M5_PHASE_TIMING");
    return v != nullptr && std::string_view(v) == "1";
  }();
  return on;
}

double now_us() noexcept {
  static const double scale = [] {
    mach_timebase_info_data_t tb{};
    mach_timebase_info(&tb);
    return double(tb.numer) / double(tb.denom) * 1e-3;
  }();
  return double(mach_absolute_time()) * scale;
}

inline double gpu_timing_us(const GpuTiming &t) noexcept {
  return (t.gpu_start_s > 0.0 && t.gpu_end_s >= t.gpu_start_s)
             ? (t.gpu_end_s - t.gpu_start_s) * 1e6
             : t.gpu_ms * 1000.0;
}

void record(Phase phase, double us) noexcept {
  if (!(us >= 0.0) || !std::isfinite(us))
    return;
  auto &h = histograms()[phase];
  h.count.fetch_add(1, std::memory_order_relaxed);
  h.sum_ns.fetch_add(std::uint64_t(us * 1000.0), std::memory_order_relaxed);
  for (std::size_t i = 0; i < kBucketsUs.size(); ++i) {
    if (us <= kBucketsUs[i]) {
      h.buckets[i].fetch_add(1, std::memory_order_relaxed);
      break;
    }
  }
}

void record_bridge(BridgePhase phase, double us) noexcept {
  if (!enabled())
    return;
  record(Phase(std::size_t(br_wait) + std::size_t(phase)), us);
}

double last_emit_us() noexcept {
  return g_last_emit_us.load(std::memory_order_relaxed);
}

void note_emit() noexcept {
  g_last_emit_us.store(now_us(), std::memory_order_relaxed);
}

std::string prometheus_text() {
  if (!enabled())
    return {};
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << "# HELP ninfer_metal_phase_us Decode phase timing in microseconds "
         "(OMLX_M5_PHASE_TIMING=1).\n"
      << "# TYPE ninfer_metal_phase_us histogram\n";
  for (std::size_t p = 0; p < kCount; ++p) {
    const auto &h = histograms()[p];
    const auto n = h.count.load(std::memory_order_relaxed);
    if (n == 0)
      continue;
    std::uint64_t cumulative = 0;
    for (std::size_t i = 0; i < kBucketsUs.size(); ++i) {
      cumulative += h.buckets[i].load(std::memory_order_relaxed);
      out << "ninfer_metal_phase_us_bucket{phase=\"" << kNames[p] << "\",le=\""
          << kBucketsUs[i] << "\"} " << cumulative << "\n";
    }
    out << "ninfer_metal_phase_us_bucket{phase=\"" << kNames[p]
        << "\",le=\"+Inf\"} " << n << "\n"
        << "ninfer_metal_phase_us_sum{phase=\"" << kNames[p] << "\"} "
        << std::fixed << std::setprecision(3)
        << double(h.sum_ns.load(std::memory_order_relaxed)) / 1000.0
        << std::defaultfloat << "\n"
        << "ninfer_metal_phase_us_count{phase=\"" << kNames[p] << "\"} " << n
        << "\n";
  }
  return out.str();
}

// Per-request accumulation owned by one NativeTask (decode thread only).
struct RequestLedger {
  std::array<std::uint64_t, kCount> n{};
  std::array<double, kCount> sum_us{};
  std::array<std::uint64_t, 16> k_hist{};
  std::array<std::uint64_t, 16> accept_hist{};
  std::uint64_t gated = 0, probe = 0, ar_async_steps = 0, ar_sync_steps = 0;
  std::uint64_t published = 0;
  // AR async-pipeline eligibility sampled at the first AR step (bitmask):
  // 1 single occupied slot, 2 no PLD, 4 no seeded parity path, 8 no control
  // intervention, 16 QwenForward::can_pipeline_ar, 32 sampled.
  std::uint32_t solo_async_flags = 0;
  double first_publish_us = 0.0, last_publish_us = 0.0;
  double last_adv_exit_us = 0.0, last_adv_entry_us = 0.0;
  double prev_gpu_end_s = 0.0, last_verify_end_us = 0.0;
  bool last_was_ar = false, last_was_spec = false;

  void add(Phase phase, double us) noexcept {
    if (!(us >= 0.0) || !std::isfinite(us))
      return;
    ++n[phase];
    sum_us[phase] += us;
    record(phase, us);
  }
  // Splits a submission into commit->GPUStart, GPUStart->GPUEnd, GPUEnd->wake.
  void add_gpu(Phase queue, Phase gpu, Phase wake, const GpuTiming &t) noexcept {
    if (t.gpu_start_s > 0.0 && t.gpu_end_s >= t.gpu_start_s) {
      if (t.host_commit_s > 0.0)
        add(queue, (t.gpu_start_s - t.host_commit_s) * 1e6);
      add(gpu, (t.gpu_end_s - t.gpu_start_s) * 1e6);
      if (t.host_wake_s > 0.0)
        add(wake, (t.host_wake_s - t.gpu_end_s) * 1e6);
    } else if (t.gpu_ms > 0.0) {
      add(gpu, t.gpu_ms * 1000.0);
    }
  }
  void note_publish(double t_us) noexcept {
    if (published == 0)
      first_publish_us = t_us;
    last_publish_us = t_us;
    ++published;
  }
};

} // namespace omlx::m5::phase_timing

namespace omlx::m5::detail {
using U32 = std::uint32_t;

namespace {

[[nodiscard]] bool qwen4_packed_batch_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_QWEN4_PACKED_BATCH");
  return env != nullptr &&
         (std::string_view(env) == "1" || std::string_view(env) == "true");
}

// [MODEL:Qwen4-35B-A3B] Stage 7B (WI-S4): 10s idle scratch release & mmap PLE
// Layer-0 overlap toggles and model gate.
[[nodiscard]] bool q4_s10_stage7b_force_for_test() noexcept {
  const char *env = std::getenv("OMLX_M5_Q4_S10_STAGE7B_FORCE_FOR_TEST");
  return env != nullptr && std::string_view(env) == "1";
}

[[nodiscard]] bool is_q4_s10_stage7b_model(const QwenModelConfig &c) noexcept {
  return (c.is_qwen4_exp && c.hidden_size == 2048 && c.num_experts == 256) ||
         (c.is_qwen4_exp && q4_s10_stage7b_force_for_test());
}

[[nodiscard]] bool q4_s10_ple_layer0_prefetch_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_Q4_S10_PLE_LAYER0_PREFETCH");
  return env != nullptr && std::string_view(env) == "1";
}

[[nodiscard]] std::uint64_t q4_s10_idle_scratch_release_ms() noexcept {
  const char *dis = std::getenv("OMLX_M5_DISABLE_Q4_S10_IDLE_SCRATCH_RELEASE");
  if (dis != nullptr && std::string_view(dis) == "1") {
    return 0ULL;
  }
  const char *env = std::getenv("OMLX_M5_Q4_S10_IDLE_SCRATCH_RELEASE_MS");
  if (env == nullptr || env[0] == '\0') {
    return 10000ULL;
  }
  char *endp = nullptr;
  const unsigned long long parsed = std::strtoull(env, &endp, 10);
  if (endp == env || *endp != '\0') {
    return 10000ULL;
  }
  if (parsed == 0ULL) {
    return 0ULL;
  }
  return std::max<std::uint64_t>(50ULL, static_cast<std::uint64_t>(parsed));
}

// [MODEL:Qwen4-35B-A3B] Stage 6C rollback toggle for mmap PLE Draft-submit
// prefaulting and B>=2 packed async host PLE staging overlap.
[[nodiscard]] bool q4_s10_mmap_ple_overlap_enabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_Q4_S10_MMAP_PLE_OVERLAP");
  return !(env != nullptr && std::string_view(env) == "1");
}

// [MODEL:Qwen4-35B-A3B] Stage 5.5 R6 Target 2 rollback toggle.
[[nodiscard]] bool q4_s10_r6_tree_opt_enabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_Q4_S10_R6_TREE_OPT");
  return !(env != nullptr && std::string_view(env) == "1");
}

[[nodiscard]] bool dump_q4_tree_stats_enabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DUMP_Q4_TREE_STATS");
  return env != nullptr && std::string_view(env) == "1";
}

struct Q4TreeDumpLedger {
  std::uint64_t rounds = 0;
  std::uint64_t sum_root_deg = 0;
  std::uint64_t sum_max_depth = 0;
  std::uint64_t sum_al = 0;
  std::uint64_t gumbel_inversions = 0;
  std::uint64_t multi_child_root = 0;
  std::uint64_t pld_mo4 = 0, pld_mo8 = 0, pld_mo12 = 0, sum_pld_cnt = 0;
  std::array<std::uint64_t, 5> w_hist{};
  std::array<std::uint64_t, 16> acc_depth_hist{};
  std::array<std::uint64_t, 16> slot_hit_hist{};
  bool last_greedy = true;
};

// [MODEL:Qwen4-35B-A3B] Stage 9-1(b): collector for OMLX_M5_Q4_DEBUG_MOE_UNIQUE=1.
struct MoeUniqueDebugCollector {
  std::map<std::uint32_t, std::uint64_t> width_rounds;
  std::vector<std::uint16_t> all_layer_samples;
  std::vector<double> all_round_means;
  std::vector<std::uint16_t> w8_layer_samples;
  std::vector<double> w8_round_means;
  std::vector<std::vector<std::uint16_t>> all_per_layer;
  std::vector<std::vector<std::uint16_t>> w8_per_layer;

  void record(std::uint32_t width,
              const std::vector<std::uint16_t> &per_layer_counts) {
    if (per_layer_counts.empty()) {
      return;
    }
    ++width_rounds[width];
    if (all_per_layer.empty()) {
      all_per_layer.resize(per_layer_counts.size());
      w8_per_layer.resize(per_layer_counts.size());
    }
    double sum = 0.0;
    const std::size_t nl =
        std::min(per_layer_counts.size(), all_per_layer.size());
    for (std::size_t li = 0; li < nl; ++li) {
      const std::uint16_t c = per_layer_counts[li];
      sum += double(c);
      all_layer_samples.push_back(c);
      all_per_layer[li].push_back(c);
      if (width == 8U) {
        w8_layer_samples.push_back(c);
        w8_per_layer[li].push_back(c);
      }
    }
    const double rmean = sum / double(nl);
    all_round_means.push_back(rmean);
    if (width == 8U) {
      w8_round_means.push_back(rmean);
    }
  }
};

[[nodiscard]] bool dump_uma_breakdown_enabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DUMP_UMA_BREAKDOWN");
  return env != nullptr && std::string_view(env) == "1";
}

[[nodiscard]] std::uint64_t current_phys_footprint_bytes() noexcept {
#if defined(__APPLE__)
  rusage_info_v4 ri{};
  if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4,
                      reinterpret_cast<rusage_info_t *>(&ri)) == 0) {
    return ri.ri_phys_footprint;
  }
#endif
  return 0ULL;
}

void log_uma_snap(const char *stage, const MetalContext &ctx,
                  std::uint64_t &prev_ctx, std::uint64_t &prev_dev,
                  std::uint64_t &prev_fp) noexcept {
  if (!dump_uma_breakdown_enabled()) {
    return;
  }
  const std::uint64_t ca = ctx.context_allocated_bytes();
  const std::uint64_t da = ctx.current_allocated_bytes();
  const std::uint64_t fp = current_phys_footprint_bytes();
  const double to_mib = 1.0 / double(1ULL << 20);
  const double to_gib = 1.0 / double(1ULL << 30);
  std::fprintf(stderr,
               "[UMA_AUDIT] %-22s ctx=%.3f GiB (%+.1f MiB) dev=%.3f GiB "
               "(%+.1f MiB) phys=%.3f GiB (%+.1f MiB)\n",
               stage, double(ca) * to_gib,
               double(std::int64_t(ca) - std::int64_t(prev_ctx)) * to_mib,
               double(da) * to_gib,
               double(std::int64_t(da) - std::int64_t(prev_dev)) * to_mib,
               double(fp) * to_gib,
               double(std::int64_t(fp) - std::int64_t(prev_fp)) * to_mib);
  prev_ctx = ca;
  prev_dev = da;
  prev_fp = fp;
}

void log_uma_top_buffers(const char *label, const QwenForwardMemoryPlan &plan,
                         std::size_t limit) noexcept {
  if (!dump_uma_breakdown_enabled()) {
    return;
  }
  std::vector<std::pair<std::string, std::uint64_t>> bufs;
  bufs.reserve(plan.buffers.size());
  std::uint64_t total = 0ULL;
  for (const auto &b : plan.buffers) {
    bufs.emplace_back(b.name, b.bytes);
    total += b.bytes;
  }
  std::sort(bufs.begin(), bufs.end(), [](const auto &a, const auto &b) {
    return a.second > b.second;
  });
  std::fprintf(stderr,
               "[UMA_AUDIT]   plan(%s): ws_rows=%u total=%.3f GiB "
               "(ws=%.3f GiB state=%.3f GiB) top %zu:\n",
               label, plan.workspace_rows, double(total) / double(1ULL << 30),
               double(plan.workspace_bytes) / double(1ULL << 30),
               double(plan.state_bytes) / double(1ULL << 30),
               std::min(limit, bufs.size()));
  for (std::size_t i = 0; i < std::min(limit, bufs.size()); ++i) {
    std::fprintf(stderr, "[UMA_AUDIT]     %-30s %9.2f MiB\n",
                 bufs[i].first.c_str(),
                 double(bufs[i].second) / double(1ULL << 20));
  }
}

// [MODEL:Qwen4-35B-A3B] Stage 8 WI1 rollback toggle for symmetric cold-start
// prefill chunking and min-progress fair rotation scheduling.
[[nodiscard]] bool qwen4_symmetric_cold_prefill_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_SYMMETRIC_COLD_PREFILL");
  return env != nullptr && env[0] != '\0' && std::string_view(env) != "0";
}

// [MODEL:Qwen3.8-Flash-Next] Stage 5A WI5A.2 rollback toggle for
// max_tokens=1 trailing PreGenHistory coalescing & post-TTFT prefix defer.
[[nodiscard]] bool defer_max1_prefix_save_enabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_DEFER_MAX1_PREFIX_SAVE");
  return !(env != nullptr && env[0] != '\0' && std::string_view(env) != "0");
}

// [MODEL:Qwen3.8-27B] Exact architecture+geometry predicate & Stage 1 rollback toggles.
[[nodiscard]] bool is_qwen38_27b_dense_config(const QwenModelConfig &c) noexcept {
  return !c.is_qwen4_exp && c.num_experts == 0 && c.hidden_size == 5120 &&
         c.num_hidden_layers == 64 && c.intermediate_size == 17408;
}

// [MODEL:Muse-Glimmer-1.5-30B] Semantic + geometry predicate.
[[nodiscard]] bool
is_muse_glimmer_15_30b_config(const QwenModelConfig &c) noexcept {
  return c.is_muse_glimmer_15_30b();
}

// [MODEL:Qwen4-35B-A3B] Exact architecture+geometry predicate & dual-draft helpers.
[[nodiscard]] bool is_qwen4_35b_a3b_config(const QwenModelConfig &c) noexcept {
  return c.is_qwen4_exp && c.hidden_size == 2048 && c.num_experts == 256;
}

[[nodiscard]] std::string normalize_draft_policy(std::string_view raw) {
  while (!raw.empty() &&
         std::isspace(static_cast<unsigned char>(raw.front())) != 0) {
    raw.remove_prefix(1);
  }
  while (!raw.empty() &&
         std::isspace(static_cast<unsigned char>(raw.back())) != 0) {
    raw.remove_suffix(1);
  }
  std::string out(raw);
  for (char &ch : out) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  if (out.empty()) {
    return "auto";
  }
  if (out == "auto" || out == "v1" || out == "v2") {
    return out;
  }
  throw std::invalid_argument(
      "Invalid draft_policy (expected auto, v1, or v2): " + std::string(raw));
}

[[nodiscard]] bool looks_like_qwen4_v2_draft_path(
    const std::filesystem::path &p) {
  std::string lower = p.filename().string();
  if (lower.empty() && p.has_parent_path()) {
    lower = p.parent_path().filename().string();
  }
  for (char &ch : lower) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  if (lower.find("thinkdistill") != std::string::npos) {
    return true;
  }
  const auto pos = lower.find("dflash");
  if (pos == std::string::npos) {
    return false;
  }
  const std::string_view tail(lower.data() + pos, lower.size() - pos);
  return tail.find("-v2") != std::string_view::npos ||
         tail.find("_v2") != std::string_view::npos ||
         tail.ends_with("v2");
}

[[nodiscard]] bool q27b_option_a_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_Q27B_OPTION_A");
  return env != nullptr && env[0] != '\0' && std::string_view(env) != "0";
}

[[nodiscard]] bool q27b_sym_cold_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_Q27B_SYM_COLD");
  return env != nullptr && env[0] != '\0' && std::string_view(env) != "0";
}

[[nodiscard]] bool q27b_auto_dflash_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_Q27B_AUTO_DFLASH");
  return env != nullptr && env[0] != '\0' && std::string_view(env) != "0";
}

[[nodiscard]] bool q27b_defer_commit_chain_enabled_flag() noexcept {
  const char *env = std::getenv("OMLX_M5_ENABLE_Q27B_DEFER_COMMIT_CHAIN");
  return env != nullptr && std::string_view(env) == "1";
}

[[nodiscard]] bool q27b_pld_gen6_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_Q27B_PLD_GEN6");
  return env != nullptr && env[0] != '\0' && std::string_view(env) != "0";
}

[[nodiscard]] bool q4_s10_r7_draft_ahead_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_Q4_S10_R7_DRAFT_AHEAD");
  return env != nullptr && std::string_view(env) == "1";
}

// [MODEL:Muse-Glimmer-1.5-30B] Stage 4 rollback & A/B toggles.
[[nodiscard]] bool muse15_s4_spec_unlock_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_MUSE15_S4_SPEC_UNLOCK");
  return env != nullptr && std::string_view(env) == "1";
}

[[nodiscard]] bool muse15_s4_tree16_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_MUSE15_S4_TREE16");
  return env != nullptr && std::string_view(env) == "1";
}

[[nodiscard]] bool muse15_s4_draft_ahead_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_MUSE15_S4_DRAFT_AHEAD");
  return env != nullptr && std::string_view(env) == "1";
}

// [MODEL:Muse-Glimmer-1.5-30B] Stage 5 rollback toggles.
[[nodiscard]] bool muse15_s5_pld_fastpath_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_MUSE15_S5_PLD_FASTPATH");
  return env != nullptr && std::string_view(env) == "1";
}

[[nodiscard]] bool muse15_s5_conc_opt_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_MUSE15_S5_CONC_OPT");
  return env != nullptr && std::string_view(env) == "1";
}

// [MODEL:Muse-Glimmer-1.5-30B] Stage 5.5 rollback & A/B toggles.
[[nodiscard]] bool muse15_s55_pld_cap15_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_MUSE15_S55_PLD_CAP15");
  return env != nullptr && std::string_view(env) == "1";
}

[[nodiscard]] bool muse15_s55_symcold_b4_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_MUSE15_S55_SYMCOLD_B4");
  return env != nullptr && std::string_view(env) == "1";
}

[[nodiscard]] std::uint32_t muse15_s55_tree_calib_flags() noexcept {
  const char *all_off = std::getenv("OMLX_M5_DISABLE_MUSE15_S55_TREE_CALIB");
  if (all_off != nullptr && std::string_view(all_off) == "1") {
    return 0U;
  }
  std::uint32_t flags = 0x5U; // bit0=calib16, bit2=pld_alt (lookup_agree rejected in S5.5 A/B)
  if (const char *v = std::getenv("OMLX_M5_DISABLE_MUSE15_S55_CALIB16");
      v != nullptr && std::string_view(v) == "1") {
    flags &= ~1U;
  }
  if (const char *v = std::getenv("OMLX_M5_DISABLE_MUSE15_S55_PLD_ALT");
      v != nullptr && std::string_view(v) == "1") {
    flags &= ~4U;
  }
  return flags;
}

enum class Muse15TreeMode { OptionA, Coupled, Linear };
[[nodiscard]] Muse15TreeMode muse15_s4_tree_mode() noexcept {
  if (muse15_s4_tree16_disabled()) {
    return Muse15TreeMode::Linear;
  }
  if (const char *env = std::getenv("OMLX_M5_MUSE15_TREE_MODE")) {
    const std::string_view sv(env);
    if (sv == "linear" || sv == "off" || sv == "0") {
      return Muse15TreeMode::Linear;
    }
    if (sv == "coupled" || sv == "option_b") {
      return Muse15TreeMode::Coupled;
    }
  }
  return Muse15TreeMode::OptionA;
}

// [MODEL:Qwen4-35B-A3B] Stage 9-1(a) rollback toggle: disable Metal 4 GPU timestamps for CB1 batch.
[[nodiscard]] bool q4_s10_cb1_gpu_ts_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_Q4_S10_CB1_GPU_TS");
  return env != nullptr && std::string_view(env) == "1";
}

// [MODEL:Qwen4-35B-A3B] Stage 5B (WI-D4) rollback toggle: disable skipping
// DFlash2 draft scoring and grammar forced-token injection on deterministic chains.
[[nodiscard]] bool q4_s10_grammar_skip_draft_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_Q4_S10_GRAMMAR_SKIP_DRAFT");
  return env != nullptr && std::string_view(env) == "1";
}

// [MODEL:Qwen4-35B-A3B] Stage 6D-A rollback toggle: disable lazy initialization
// of secondary slots 1..N-1 (eagerly materialize all slots at model load).
[[nodiscard]] bool q4_s10_6d_lazy_slots_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_Q4_S10_6D_LAZY_SLOTS");
  return env != nullptr && std::string_view(env) == "1";
}

// [MODEL:Qwen4-35B-A3B] Stage 6D-C rollback toggle: disable trimming
// feature_ring_rows to DFlash2 sliding_window and small UMA slab quantum.
[[nodiscard]] bool q4_s10_6d_trim_ckpt_fh_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_Q4_S10_6D_TRIM_CKPT_FH");
  return env != nullptr && std::string_view(env) == "1";
}

// [MODEL:Qwen4-35B-A3B] Stage 6D-D rollback toggle: disable dynamic power-of-2
// shared KV slab growth (eagerly allocate max shared KV pages at load).
[[nodiscard]] bool q4_s10_6d_dynamic_kv_slab_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_Q4_S10_6D_DYNAMIC_KV_SLAB");
  return env != nullptr && std::string_view(env) == "1";
}

// [MODEL:Qwen4-35B-A3B] Stage 6A (WI-S1) rollback & tuning toggles for
// cost-model dynamic contended prefill chunking + 64-tok alignment.
[[nodiscard]] bool q4_s10_cost_model_chunk_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_Q4_S10_COST_MODEL_CHUNK");
  return env != nullptr && std::string_view(env) == "1";
}

// [MODEL:Qwen4-35B-A3B] Stage 6B (WI-S2) rollback & test opt-in toggles for
// in-flight prefix fork mounting (disables both Part 1 and Part 2 BPE cache).
[[nodiscard]] bool q4_s10_inflight_prefix_share_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_DISABLE_Q4_S10_INFLIGHT_PREFIX_SHARE");
  return env != nullptr && std::string_view(env) == "1";
}

[[nodiscard]] bool q4_s10_inflight_prefix_share_forced() noexcept {
  const char *env = std::getenv("OMLX_M5_ENABLE_Q4_S10_INFLIGHT_PREFIX_SHARE");
  return env != nullptr && std::string_view(env) == "1";
}

constexpr std::size_t kMinInflightPrefixShareTokens = 512U;

[[nodiscard]] double q4_s10_cost_chunk_gap_ms() noexcept {
  const char *env = std::getenv("OMLX_M5_Q4_S10_COST_CHUNK_GAP_MS");
  if (!env || env[0] == '\0') {
    return PrefillCommandCost::kDefaultDecodeGapMs;
  }
  char *endp = nullptr;
  const double parsed = std::strtod(env, &endp);
  if (endp == env || !std::isfinite(parsed)) {
    return PrefillCommandCost::kDefaultDecodeGapMs;
  }
  return std::clamp(parsed, 50.0, 2000.0);
}

[[nodiscard]] std::uint32_t q4_s10_cost_chunk_min_rows() noexcept {
  const char *env = std::getenv("OMLX_M5_Q4_S10_COST_CHUNK_MIN_ROWS");
  if (!env || env[0] == '\0') {
    return PrefillCommandCost::kDefaultFloorRows;
  }
  char *endp = nullptr;
  const unsigned long parsed = std::strtoul(env, &endp, 10);
  if (endp == env || parsed == 0UL) {
    return PrefillCommandCost::kDefaultFloorRows;
  }
  const std::uint32_t clamped = std::clamp<std::uint32_t>(
      static_cast<std::uint32_t>(std::min<unsigned long>(parsed, 4096UL)),
      PrefillCommandCost::kTileRows, 4096U);
  return ((clamped + PrefillCommandCost::kTileRows - 1U) /
          PrefillCommandCost::kTileRows) *
         PrefillCommandCost::kTileRows;
}

[[nodiscard]] double q4_s10_cost_decode_share() noexcept {
  const char *env = std::getenv("OMLX_M5_Q4_S10_COST_DECODE_SHARE");
  if (!env || env[0] == '\0') {
    return PrefillCommandCost::kDefaultDecodeShare;
  }
  char *endp = nullptr;
  const double parsed = std::strtod(env, &endp);
  if (endp == env || !std::isfinite(parsed)) {
    return PrefillCommandCost::kDefaultDecodeShare;
  }
  return std::clamp(parsed, 0.0, 2.0);
}

bool trace_native_requests() noexcept {
  static const bool enabled = [] {
    const char *value = std::getenv("OMLX_M5_TRACE_REQUESTS");
    return value != nullptr && std::string_view(value) == "1";
  }();
  return enabled;
}

enum class DFlashVerifyMode : std::uint8_t {
  Auto = 0,
  Rejection = 1,
  Coupled = 2,
};

[[nodiscard]] DFlashVerifyMode parse_dflash_verify_mode(std::string_view raw) {
  if (raw.empty() || raw == "auto" || raw == "AUTO")
    return DFlashVerifyMode::Auto;
  if (raw == "rejection" || raw == "REJECTION" || raw == "option_a" ||
      raw == "stochastic")
    return DFlashVerifyMode::Rejection;
  if (raw == "coupled" || raw == "COUPLED" || raw == "option_b")
    return DFlashVerifyMode::Coupled;
  throw std::invalid_argument(
      "dflash_verify_mode must be auto, rejection, or coupled");
}

[[nodiscard]] DFlashVerifyMode
resolve_dflash_verify_mode(const LoadOptions &options) {
  if (const auto it = options.path_overrides.find("dflash_verify_mode");
      it != options.path_overrides.end()) {
    return parse_dflash_verify_mode(it->second);
  }
  if (const char *env = std::getenv("OMLX_M5_DFLASH_VERIFY_MODE");
      env != nullptr && *env != '\0') {
    return parse_dflash_verify_mode(env);
  }
  return DFlashVerifyMode::Auto;
}

class LoadProgressTracker final {
public:
  explicit LoadProgressTracker(LoadProgressCallback cb) : cb_(std::move(cb)) {}

  void emit_phase(std::string phase, std::uint64_t bytes_done,
                  std::uint64_t bytes_total, double progress,
                  double bytes_per_second = 0.0) const {
    if (!cb_) {
      return;
    }
    cb_(LoadProgress{
        .phase = std::move(phase),
        .bytes_done = bytes_done,
        .bytes_total = bytes_total,
        .progress = std::clamp(progress, 0.0, 1.0),
        .bytes_per_second =
            (std::isfinite(bytes_per_second) && bytes_per_second > 0.0)
                ? bytes_per_second
                : 0.0,
    });
  }

  ArtifactModel::ByteProgressCallback
  make_byte_callback(std::string phase, double p_start, double p_end) const {
    if (!cb_) {
      return {};
    }
    struct PhaseWindow {
      using Clock = std::chrono::steady_clock;
      Clock::time_point phase_start = Clock::now();
      std::deque<std::pair<Clock::time_point, std::uint64_t>> samples;
      double smoothed_bps = 0.0;
    };
    auto window = std::make_shared<PhaseWindow>();
    window->samples.emplace_back(window->phase_start, 0ULL);
    return [cb = cb_, phase = std::move(phase), p_start, p_end,
            window = std::move(window)](std::uint64_t done,
                                        std::uint64_t total) {
      const auto now = PhaseWindow::Clock::now();
      if (done > 0) {
        if (window->samples.empty() || done >= window->samples.back().second) {
          window->samples.emplace_back(now, done);
        }
        while (window->samples.size() > 2 &&
               std::chrono::duration<double>(now - window->samples[1].first)
                       .count() >= 0.8) {
          window->samples.pop_front();
        }
        const double dt =
            std::chrono::duration<double>(now - window->samples.front().first)
                .count();
        if (dt >= 0.04 && done > window->samples.front().second) {
          const double inst_bps =
              static_cast<double>(done - window->samples.front().second) / dt;
          window->smoothed_bps =
              (window->smoothed_bps <= 0.0)
                  ? inst_bps
                  : (0.6 * window->smoothed_bps + 0.4 * inst_bps);
        } else if (done == total && total > 0 && window->smoothed_bps <= 0.0) {
          const double total_dt =
              std::chrono::duration<double>(now - window->phase_start).count();
          if (total_dt >= 0.005) {
            window->smoothed_bps = static_cast<double>(total) / total_dt;
          }
        }
      }
      const double frac =
          total > 0 ? std::clamp(static_cast<double>(done) /
                                     static_cast<double>(total),
                                 0.0, 1.0)
                    : 1.0;
      const double overall =
          std::clamp(p_start + (p_end - p_start) * frac, 0.0, 1.0);
      cb(LoadProgress{
          .phase = phase,
          .bytes_done = done,
          .bytes_total = total,
          .progress = overall,
          .bytes_per_second =
              (std::isfinite(window->smoothed_bps) &&
               window->smoothed_bps > 0.0)
                  ? window->smoothed_bps
                  : 0.0,
      });
    };
  }

private:
  LoadProgressCallback cb_;
};

template <class Drafter>
inline void sync_draft_target_ring(Drafter &draft, std::uint32_t ring_rows) {
  if constexpr (requires { draft.set_target_feature_ring(ring_rows); }) {
    draft.set_target_feature_ring(ring_rows);
  } else {
    (void)draft;
    (void)ring_rows;
  }
}

template <class Drafter>
inline void sync_draft_target_epoch(Drafter &draft, std::uint64_t epoch) {
  if constexpr (requires { draft.set_target_feature_epoch(epoch); }) {
    draft.set_target_feature_epoch(epoch);
  } else {
    (void)draft;
    (void)epoch;
  }
}

template <class Drafter>
inline DFlash2DraftResult invoke_draft_propose(
    Drafter &draft, std::uint32_t anchor, std::uint32_t context_tokens,
    std::uint32_t draft_tokens, const SamplingCouplingKey &sampling,
    bool use_icb, bool inspect_tensors, bool cpu_selector, bool tokens_only,
    DFlashVocabTier vocab_tier = DFlashVocabTier::Full) {
  if constexpr (requires {
                  draft.propose(anchor, context_tokens, draft_tokens, sampling,
                                use_icb, inspect_tensors, cpu_selector,
                                tokens_only, vocab_tier);
                }) {
    return draft.propose(anchor, context_tokens, draft_tokens, sampling,
                         use_icb, inspect_tensors, cpu_selector, tokens_only,
                         vocab_tier);
  } else if constexpr (requires {
                         draft.propose(anchor, context_tokens, draft_tokens,
                                       sampling, use_icb, inspect_tensors,
                                       cpu_selector, tokens_only);
                       }) {
    (void)vocab_tier;
    return draft.propose(anchor, context_tokens, draft_tokens, sampling,
                         use_icb, inspect_tensors, cpu_selector, tokens_only);
  } else if constexpr (requires {
                         draft.propose(anchor, context_tokens, draft_tokens,
                                       sampling.temperature, sampling.seed,
                                       use_icb, inspect_tensors, cpu_selector,
                                       tokens_only);
                       }) {
    (void)vocab_tier;
    return draft.propose(anchor, context_tokens, draft_tokens,
                         sampling.temperature, sampling.seed, use_icb,
                         inspect_tensors, cpu_selector, tokens_only);
  } else {
    (void)tokens_only;
    (void)vocab_tier;
    return draft.propose(anchor, context_tokens, draft_tokens,
                         sampling.temperature, sampling.seed, use_icb,
                         inspect_tensors, cpu_selector);
  }
}

template <class Drafter>
inline DFlashPreparedProposal invoke_draft_prepare_propose(
    Drafter &draft, std::uint32_t anchor, std::uint32_t context_tokens,
    std::uint32_t draft_tokens, const SamplingCouplingKey &sampling,
    bool use_icb, bool inspect_tensors, bool cpu_selector, bool tokens_only,
    DFlashVocabTier vocab_tier = DFlashVocabTier::Full) {
  if constexpr (requires {
                  draft.prepare_propose(anchor, context_tokens, draft_tokens,
                                        sampling, use_icb, inspect_tensors,
                                        cpu_selector, tokens_only, vocab_tier);
                }) {
    return draft.prepare_propose(anchor, context_tokens, draft_tokens, sampling,
                                 use_icb, inspect_tensors, cpu_selector,
                                 tokens_only, vocab_tier);
  } else if constexpr (requires {
                         draft.prepare_propose(anchor, context_tokens,
                                               draft_tokens, sampling, use_icb,
                                               inspect_tensors, cpu_selector,
                                               tokens_only);
                       }) {
    (void)vocab_tier;
    return draft.prepare_propose(anchor, context_tokens, draft_tokens, sampling,
                                 use_icb, inspect_tensors, cpu_selector,
                                 tokens_only);
  } else if constexpr (requires {
                         draft.prepare_propose(
                             anchor, context_tokens, draft_tokens,
                             sampling.temperature, sampling.seed, use_icb,
                             inspect_tensors, cpu_selector, tokens_only);
                       }) {
    (void)vocab_tier;
    return draft.prepare_propose(anchor, context_tokens, draft_tokens,
                                 sampling.temperature, sampling.seed, use_icb,
                                 inspect_tensors, cpu_selector, tokens_only);
  } else {
    (void)tokens_only;
    (void)vocab_tier;
    return draft.prepare_propose(anchor, context_tokens, draft_tokens,
                                 sampling.temperature, sampling.seed, use_icb,
                                 inspect_tensors, cpu_selector);
  }
}

template <class Prog>
concept HasPackedBatchAndSample =
    requires(Prog &prog, std::span<const PackedSlotSlice> slices, bool icb) {
      {
        prog.run_packed_batch_and_sample(slices, icb)
      } -> std::same_as<PackedBatchResult>;
    };

template <class Prog>
concept HasPackedBatchScatterFlag =
    requires(Prog &prog, std::span<const PackedSlotSlice> slices, bool icb,
             bool scatter) {
      {
        prog.run_packed_batch(slices, icb, scatter)
      } -> std::same_as<PackedBatchResult>;
    };

template <class Res>
inline std::uint64_t packed_sampling_host_read_bytes(const Res &res) {
  if constexpr (requires { res.sampling_host_read_bytes; }) {
    return std::uint64_t(res.sampling_host_read_bytes);
  } else {
    return 0ULL;
  }
}

template <class Res>
inline std::uint64_t packed_compact_fallback_rows(const Res &res) {
  if constexpr (requires { res.compact_fallback_rows; }) {
    return std::uint64_t(res.compact_fallback_rows);
  } else {
    return 0ULL;
  }
}

template <class Prog>
inline PackedBatchResult invoke_packed_batch_maybe_sample(
    Prog &prog, std::span<const PackedSlotSlice> slices, bool use_icb,
    bool fuse_sample, bool scatter_slot_logits, bool &fused_sampled_out) {
  if constexpr (HasPackedBatchAndSample<Prog>) {
    if (fuse_sample) {
      fused_sampled_out = true;
      return prog.run_packed_batch_and_sample(slices, use_icb);
    }
  }
  fused_sampled_out = false;
  if constexpr (HasPackedBatchScatterFlag<Prog>) {
    return prog.run_packed_batch(slices, use_icb, scatter_slot_logits);
  } else {
    (void)scatter_slot_logits;
    return prog.run_packed_batch(slices, use_icb);
  }
}

std::optional<QwenLinearRouteOverride>
parse_linear_route_ab(const LoadOptions &options,
                      const MetalCapabilities &capabilities) {
  (void)capabilities;
  const auto entry = options.path_overrides.find("linear_route_ab");
  if (entry == options.path_overrides.end())
    return {};
  std::array<std::string_view, 6> fields;
  std::string_view text = entry->second;
  for (std::size_t i = 0; i < fields.size(); ++i) {
    const auto separator = text.find('|');
    if (i + 1 == fields.size()) {
      if (separator != std::string_view::npos || text.empty())
        throw std::invalid_argument(
            "linear_route_ab requires six exact fields");
      fields[i] = text;
    } else {
      if (separator == std::string_view::npos || separator == 0)
        throw std::invalid_argument(
            "linear_route_ab requires six exact fields");
      fields[i] = text.substr(0, separator);
      text.remove_prefix(separator + 1);
    }
  }
  const auto number = [](std::string_view field) {
    std::uint32_t value = 0;
    const auto [end, error] =
        std::from_chars(field.data(), field.data() + field.size(), value);
    if (error != std::errc{} || end != field.data() + field.size() || !value)
      throw std::invalid_argument(
          "linear_route_ab geometry must be positive U32");
    return value;
  };
  if (fields[5] != "baseline" && fields[5] != "lane" && fields[5] != "matrix")
    throw std::invalid_argument("linear_route_ab choice unsupported");
  return QwenLinearRouteOverride{std::string(fields[0]), std::string(fields[1]),
                                 std::string(fields[5]), number(fields[2]),
                                 number(fields[3]),      number(fields[4])};
}

std::optional<QwenMoeRouteOverride>
parse_moe_route_ab(const LoadOptions &options,
                   const MetalCapabilities &capabilities) {
  (void)capabilities;
  const auto entry = options.path_overrides.find("moe_route_ab");
  if (entry == options.path_overrides.end())
    return {};
  std::array<std::string_view, 7> fields;
  std::string_view text = entry->second;
  for (std::size_t i = 0; i < fields.size(); ++i) {
    const auto separator = text.find('|');
    if (i + 1 == fields.size()) {
      if (separator != std::string_view::npos || text.empty())
        throw std::invalid_argument("moe_route_ab requires seven fields");
      fields[i] = text;
    } else {
      if (!separator || separator == std::string_view::npos)
        throw std::invalid_argument("moe_route_ab requires seven fields");
      fields[i] = text.substr(0, separator);
      text.remove_prefix(separator + 1);
    }
  }
  const auto number = [](std::string_view field) {
    std::uint32_t value = 0;
    const auto [end, error] =
        std::from_chars(field.data(), field.data() + field.size(), value);
    if (error != std::errc{} || end != field.data() + field.size() || !value)
      throw std::invalid_argument("moe_route_ab geometry invalid");
    return value;
  };
  if (fields[6] != "grouped" && fields[6] != "fallback")
    throw std::invalid_argument("moe_route_ab choice invalid");
  return QwenMoeRouteOverride{std::string(fields[0]), std::string(fields[1]),
                              std::string(fields[2]), std::string(fields[6]),
                              number(fields[3]),      number(fields[4]),
                              number(fields[5])};
}

std::size_t parse_pin_prefix_min_tokens(const LoadOptions &options) {
  const auto it = options.path_overrides.find("pin_prefix_min_tokens");
  if (it == options.path_overrides.end())
    return 0;
  std::size_t tokens = 0;
  const auto &text = it->second;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), tokens);
  if (error != std::errc{} || end != text.data() + text.size())
    throw std::invalid_argument("pin_prefix_min_tokens must be unsigned int");
  return tokens;
}

bool is_false_flag(std::string_view text) noexcept {
  return text == "0" || text == "off" || text == "OFF" || text == "false" ||
         text == "FALSE";
}

bool is_true_flag(std::string_view text) noexcept {
  return text == "1" || text == "on" || text == "ON" || text == "true" ||
         text == "TRUE";
}

bool resolve_rolling_prefix_cache(const LoadOptions &options,
                                  std::uint64_t cache_budget_bytes) {
  if (const auto it = options.path_overrides.find("rolling_prefix_cache");
      it != options.path_overrides.end()) {
    const std::string_view v = it->second;
    if (is_true_flag(v))
      return true;
    if (is_false_flag(v))
      return false;
    throw std::invalid_argument(
        "rolling_prefix_cache must be on/1/true or off/0/false");
  }
  if (const char *env = std::getenv("OMLX_M5_ROLLING_PREFIX_CACHE");
      env && *env) {
    const std::string_view v(env);
    if (is_true_flag(v))
      return true;
    if (is_false_flag(v))
      return false;
    throw std::invalid_argument(
        "OMLX_M5_ROLLING_PREFIX_CACHE must be on/1/true or off/0/false");
  }
  return cache_budget_bytes > 0ULL;
}

std::optional<std::filesystem::path>
resolve_external_mtp_artifact_path(const LoadOptions &options) {
  if (const auto it = options.path_overrides.find("mtp_artifact");
      it != options.path_overrides.end() && !it->second.empty()) {
    return std::filesystem::path(it->second);
  }
  if (const auto it = options.path_overrides.find("mtp_artifact_path");
      it != options.path_overrides.end() && !it->second.empty()) {
    return std::filesystem::path(it->second);
  }
  return std::nullopt;
}

std::optional<std::filesystem::path>
resolve_explicit_external_engram_artifact_path(const LoadOptions &options) {
  if (const auto it = options.path_overrides.find("engram_artifact");
      it != options.path_overrides.end() && !it->second.empty()) {
    return std::filesystem::path(it->second);
  }
  if (const auto it = options.path_overrides.find("engram_artifact_path");
      it != options.path_overrides.end() && !it->second.empty()) {
    return std::filesystem::path(it->second);
  }
  return std::nullopt;
}

std::optional<std::filesystem::path>
find_sibling_engram_artifact_path(const std::filesystem::path &artifact_path,
                                  const std::filesystem::path &model_dir) {
  std::error_code ec;
  const std::array<std::filesystem::path, 2> dirs{artifact_path.parent_path(),
                                                  model_dir};
  static constexpr std::array<const char *, 14> kPreferredEngramNames = {
      "engram.miv",     "engram.omlxm5",
      "engram_q6.miv",  "engram-q6.miv",  "engram_q6.omlxm5",  "engram-q6.omlxm5",
      "engram_fp8.miv", "engram-fp8.miv", "engram_fp8.omlxm5", "engram-fp8.omlxm5",
      "engram_q4.miv",  "engram-q4.miv",  "engram_q4.omlxm5",  "engram-q4.omlxm5",
  };
  for (const auto &dir : dirs) {
    if (dir.empty()) {
      continue;
    }
    for (const char *name : kPreferredEngramNames) {
      const auto cand = dir / name;
      if (std::filesystem::is_regular_file(cand, ec)) {
        return cand;
      }
    }
    std::vector<std::filesystem::path> extra;
    for (const auto &entry : std::filesystem::directory_iterator(dir, ec)) {
      if (!entry.is_regular_file(ec)) {
        continue;
      }
      const auto ext = entry.path().extension().string();
      if (ext != ".miv" && ext != ".omlxm5") {
        continue;
      }
      const auto fname = entry.path().filename().string();
      if (fname.starts_with("engram_") || fname.starts_with("engram-")) {
        extra.push_back(entry.path());
      }
    }
    if (!extra.empty()) {
      std::sort(extra.begin(), extra.end());
      return extra.front();
    }
  }
  return std::nullopt;
}

std::optional<std::filesystem::path>
find_sibling_mtp_artifact_path(const std::filesystem::path &artifact_path,
                               const std::filesystem::path &model_dir) {
  std::error_code ec;
  const std::array<std::filesystem::path, 2> dirs{artifact_path.parent_path(),
                                                  model_dir};
  for (const auto &dir : dirs) {
    if (dir.empty()) {
      continue;
    }
    for (const char *name : {"mtp.miv", "mtp.omlxm5"}) {
      const auto cand = dir / name;
      if (std::filesystem::is_regular_file(cand, ec)) {
        return cand;
      }
    }
  }
  return std::nullopt;
}

bool has_ple_ngram_weights(const ArtifactModel &artifact) {
  return std::any_of(artifact.objects().begin(), artifact.objects().end(),
                     [](const ArtifactObject &obj) {
                       return classify_model_component(obj.name) ==
                              ModelComponent::ple_ngram;
                     });
}

bool resolve_mtp_enabled(const LoadOptions &options, bool has_embedded_mtp,
                         bool has_external_mtp, bool dflash_speculative) {
  if (dflash_speculative) {
    return false;
  }
  const bool available = has_embedded_mtp || has_external_mtp;
  if (options.speculative.backend == SpeculativeBackend::mtp) {
    if (!available) {
      throw std::invalid_argument(
          "speculative.backend=mtp requested, but checkpoint/artifact has no MTP weights");
    }
    return true;
  }
  if (const auto it = options.path_overrides.find("enable_mtp");
      it != options.path_overrides.end()) {
    const std::string_view v = it->second;
    if (is_false_flag(v)) {
      return false;
    }
    if (is_true_flag(v)) {
      if (!available) {
        throw std::invalid_argument(
            "enable_mtp=1 requested, but checkpoint/artifact has no MTP weights");
      }
      return true;
    }
    if (v != "auto" && v != "AUTO") {
      throw std::invalid_argument(
          "enable_mtp must be auto, on/1/true, or off/0/false");
    }
  }
  if (const char *dis = std::getenv("OMLX_M5_DISABLE_MTP");
      dis && *dis && is_true_flag(dis)) {
    return false;
  }
  if (const char *en = std::getenv("OMLX_M5_ENABLE_MTP"); en && *en) {
    const std::string_view v(en);
    if (is_false_flag(v)) {
      return false;
    }
    if (is_true_flag(v)) {
      if (!available) {
        throw std::invalid_argument(
            "OMLX_M5_ENABLE_MTP=1 set, but checkpoint/artifact has no MTP weights");
      }
      return true;
    }
  }
  return available;
}

} // namespace

std::uint64_t prefix_budget(const LoadOptions &options) {
  const auto found = options.path_overrides.find("prefix_cache_bytes");
  if (found == options.path_overrides.end())
    return 0; // P08 opt-in until target-machine cost qualification.
  std::uint64_t bytes = 0;
  const auto &text = found->second;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), bytes);
  if (error != std::errc{} || end != text.data() + text.size() ||
      bytes > (128ULL << 30))
    throw std::invalid_argument("prefix_cache_bytes must be 0..128GiB");
  return bytes;
}

struct BatchSampleParams {
  std::uint32_t count = 0, context_envelope = 0;
  std::array<std::uint32_t, 8> valid{}, slot{}, width{};
  std::array<detail::forward::SampleParams, 8> sampling{};
};
static_assert(sizeof(BatchSampleParams) == 488);

class NativeBatchSampler final {
public:
  NativeBatchSampler(const MetalContext &context,
                     std::span<QwenForward *const> rows,
                     const std::filesystem::path &libraries,
                     std::uint32_t max_context)
      : context_(context),
        output_(context.make_buffer(8 * sizeof(std::uint32_t))),
        max_context_(max_context) {
    if (rows.size() < 2 || rows.size() > 8)
      throw std::invalid_argument("P10 batch sampler requires B=2..8");
    static std::atomic<std::uint64_t> id{0};
    detail::forward::Encoder e(context, libraries, std::uint32_t(rows.size()),
                               "p10.batch.sample." + std::to_string(++id));
    e.begin_stage("sample");
    const auto &get = [&](std::size_t i) -> const MetalBuffer & {
      return rows[std::min(i, rows.size() - 1)]->batch_logits_buffer();
    };
    const auto ref = [&](const MetalBuffer &buffer) {
      return detail::forward::Ref{&buffer, 0, buffer.size()};
    };
    auto &d = e.emit("vocab", "omlx_m5_sample_logits_batched",
                     {.width = 256, .height = rows.size()}, {.width = 256},
                     {ref(get(0)), ref(get(1)), ref(get(2)), ref(get(3)),
                      ref(get(4)), ref(get(5)), ref(get(6)), ref(get(7)),
                      ref(output_)});
    const BatchSampleParams initial{};
    const auto data = std::as_bytes(std::span(&initial, 1));
    e.dynamic(d, 9, std::vector<std::byte>(data.begin(), data.end()));
    profile_ = e.finish();
    if (context_.capabilities().profile.compute_icb_eligible)
      profile_.icb.emplace(context_.prepare_icb_profile(
          profile_.plan.key(), {.plan = &profile_.plan,
                                .bindings = profile_.bindings,
                                .parameters = &profile_.parameters}));
  }
  [[nodiscard]] bool uses_icb() const { return profile_.icb.has_value(); }
  std::pair<std::vector<std::uint32_t>, MetalSubmission>
  sample(const BatchSampleParams &params) {
    if (params.count > 8 || params.count == 0 ||
        params.context_envelope != max_context_)
      throw std::invalid_argument("P10 sampler envelope invalid");
    const auto bytes = std::as_bytes(std::span(&params, 1));
    profile_.parameters.write("step", bytes);
    const std::array calls{
        MetalCommandInvocation{.plan = &profile_.plan,
                               .bindings = profile_.bindings,
                               .parameters = &profile_.parameters}};
    const auto submission = profile_.icb ? context_.replay_icb(*profile_.icb)
                                         : context_.execute_batch(calls);
    const auto data = output_.read(0, params.count * sizeof(std::uint32_t));
    std::vector<std::uint32_t> tokens(params.count);
    std::memcpy(tokens.data(), data.data(), data.size());
    for (std::uint32_t row = 0; row < params.count; ++row) {
      if (params.valid[row] && tokens[row] >= params.sampling[row].vocabulary) {
        throw std::runtime_error("nonfinite or invalid legacy sampled token");
      }
    }
    return {tokens, submission};
  }

private:
  const MetalContext &context_;
  MetalBuffer output_;
  std::uint32_t max_context_;
  detail::forward::Profile profile_;
};

struct SamplingKey {
  std::uint32_t temperature_bits = 0;
  std::uint32_t top_p_bits = 0;
  std::uint32_t min_p_bits = 0;
  std::int32_t top_k = 0;
  std::uint64_t seed = 0;
  bool operator==(const SamplingKey &) const = default;
};

SamplingKey make_sampling_key(const SamplingSpec &sampling) {
  const float temperature =
      sampling.temperature == 0.0F ? 0.0F : sampling.temperature;
  const float top_p = sampling.top_p == 0.0F ? 0.0F : sampling.top_p;
  const float min_p = sampling.min_p == 0.0F ? 0.0F : sampling.min_p;
  return {
      .temperature_bits = std::bit_cast<std::uint32_t>(temperature),
      .top_p_bits = std::bit_cast<std::uint32_t>(top_p),
      .min_p_bits = std::bit_cast<std::uint32_t>(min_p),
      .top_k = sampling.top_k,
      .seed = sampling.seed,
  };
}

class LegacyAnchorSampler final {
public:
  LegacyAnchorSampler(const MetalContext &context, const MetalBuffer &logits,
                      std::uint32_t vocab,
                      const std::filesystem::path &libraries)
      : context_(context), output_(context.make_buffer(sizeof(std::uint32_t))),
        vocab_(vocab) {
    static std::atomic<std::uint64_t> next_id{0};
    detail::forward::Encoder e(context, libraries, 1,
                               "c1.anchor.sample." + std::to_string(++next_id));
    e.begin_stage("sample");
    const detail::forward::Ref logits_ref{&logits, 0, logits.size()};
    const detail::forward::Ref output_ref{&output_, 0, output_.size()};
    auto &d = e.emit("vocab", "omlx_m5_sample_logits", {.width = 256},
                     {.width = 256}, {logits_ref, output_ref});
    offset_ = e.dynamic(
        d, 2, std::vector<std::byte>(sizeof(detail::forward::SampleParams)));
    profile_ = e.finish();
    if (context_.capabilities().profile.compute_icb_eligible)
      profile_.icb.emplace(context_.prepare_icb_profile(
          profile_.plan.key(), {.plan = &profile_.plan,
                                .bindings = profile_.bindings,
                                .parameters = &profile_.parameters}));
  }

  std::uint32_t sample(std::size_t prompt_tokens,
                       const GpuSamplingOptions &sampling) {
    if (!prompt_tokens || sampling.top_k > kMaxGpuTopK ||
        sampling.temperature < 0 || !std::isfinite(sampling.temperature) ||
        !std::isfinite(sampling.top_p) || sampling.top_p < 0 ||
        sampling.top_p > 1 || !std::isfinite(sampling.min_p) ||
        sampling.min_p < 0.0F || sampling.min_p > 1.0F)
      throw std::invalid_argument(
          "Qwen forward token/context/sampling request invalid");
    const detail::forward::SampleParams params{
        vocab_,
        sampling.top_k,
        sampling.temperature,
        sampling.top_p,
        sampling.seed,
        sampling.stream,
        std::uint64_t(prompt_tokens - 1),
        sampling.min_p,
        0U};
    std::memcpy(profile_.parameter_data.data() + offset_, &params,
                sizeof(params));
    profile_.parameters.write("step", profile_.parameter_data);
    if (profile_.icb)
      static_cast<void>(context_.replay_icb(*profile_.icb));
    else {
      const std::array calls{
          MetalCommandInvocation{.plan = &profile_.plan,
                                 .bindings = profile_.bindings,
                                 .parameters = &profile_.parameters}};
      static_cast<void>(context_.execute_batch(calls));
    }
    const auto raw = output_.read(0, sizeof(std::uint32_t));
    std::uint32_t token = 0;
    std::memcpy(&token, raw.data(), sizeof(token));
    if (token >= vocab_) {
      throw std::runtime_error("nonfinite or invalid legacy sampled token");
    }
    return token;
  }

private:
  const MetalContext &context_;
  MetalBuffer output_;
  std::uint32_t vocab_ = 0;
  std::uint64_t offset_ = 0;
  detail::forward::Profile profile_;
};

// Model-scale-adaptive chunk policy (Module E.4.1):
// Large sparse MoE (num_experts >= 256, e.g. qwen4_exp 512-expert top-10) must
// never drop below 1024 tokens/chunk (>=20 tok/expert, above 16-row NAX MMA tile)
// and unlocks 4096-token chunks when uncontended in Performance workspace mode.
struct ModelChunkPolicy {
  std::uint32_t uncontended_max = 2048U;
  std::uint32_t contended_min = 512U;
  std::uint32_t contended_target = 1024U;
  std::uint32_t max_decode_credit_rounds = 4U;

  [[nodiscard]] static ModelChunkPolicy
  from_model(const QwenModelConfig &cfg, std::uint32_t slot_ws_rows) noexcept {
    ModelChunkPolicy p{};
    const std::uint32_t ws = std::max<std::uint32_t>(64U, slot_ws_rows);
    p.uncontended_max = ws;
    if (cfg.num_experts >= 256 && !cfg.is_deepseek_v41) {
      p.contended_min = std::min<std::uint32_t>(1024U, ws);
      p.contended_target = std::min<std::uint32_t>(2048U, ws);
      p.max_decode_credit_rounds = 8U;
    } else if (cfg.is_deepseek_v41) {
      // [MODEL:DeepSeek-V4.1-Flash] Cap concurrent B>=2 prefill workspace rows
      // so transient scratch stays <= 2.5 GiB alongside 198.9 GB weights.
      p.contended_min = std::min<std::uint32_t>(512U, ws);
      p.contended_target = std::min<std::uint32_t>(1024U, ws);
      p.max_decode_credit_rounds = 6U;
    } else {
      p.contended_min = std::min<std::uint32_t>(512U, ws);
      p.contended_target = std::min<std::uint32_t>(1024U, ws);
      p.max_decode_credit_rounds = 4U;
    }
    return p;
  }
};

// Model-scale-adaptive Unified Token Budget & Decode-Protect Scheduler:
// Preserves NAX W4A8 tile occupancy floor (512 dense / 1024 for >=256-expert MoE),
// proportionally scales decode credit rounds by measured prefill chunk latency,
// and bounds prefill starvation via max_bypass_skips=8.
struct ContendedPrefillScheduler {
  enum class PriorityMode {
    Prefill,
    Balanced,
    Decode,
  };

  static constexpr double kTargetPrefillPauseMs = 45.0;
  static constexpr double kDecodeFloorTokPerMs = 0.010; // 10 tok/s/stream
  static constexpr std::uint32_t kMaxBypassSkips = 8;
  static constexpr std::uint32_t kMaxCostBypassSkips = 32U;

  PriorityMode priority_mode = PriorityMode::Balanced;
  ModelChunkPolicy chunk_policy{};
  bool cost_model_chunk_enabled = false;
  double cost_target_gap_ms = PrefillCommandCost::kDefaultDecodeGapMs;
  std::uint32_t cost_min_rows = PrefillCommandCost::kDefaultFloorRows;
  double cost_decode_share = PrefillCommandCost::kDefaultDecodeShare;
  PrefillCommandCost command_cost{};
  double ema_prefill_ms_per_tok = 0.045;
  double ema_decode_round_ms = 14.0;
  double ema_decode_tokens_per_step = 1.0;
  std::uint32_t decode_debt_rounds = 0;
  double decode_debt_ms = 0.0;
  std::uint64_t prefill_round_cursor = 0;
  std::vector<std::uint32_t> bypass_skips;
  std::optional<std::size_t> progress_owner_slot;

  explicit ContendedPrefillScheduler(
      std::size_t max_slots = 1, std::uint32_t hidden_size = 5120,
      PriorityMode mode = PriorityMode::Balanced, ModelChunkPolicy policy = {},
      bool enable_cost_model = false, CommandAttentionReach reach = {},
      double target_gap_ms = PrefillCommandCost::kDefaultDecodeGapMs,
      std::uint32_t min_rows = PrefillCommandCost::kDefaultFloorRows,
      double decode_share = PrefillCommandCost::kDefaultDecodeShare)
      : priority_mode(mode), chunk_policy(policy),
        cost_model_chunk_enabled(enable_cost_model),
        cost_target_gap_ms(target_gap_ms), cost_min_rows(min_rows),
        cost_decode_share(decode_share), command_cost(reach),
        bypass_skips(std::max<std::size_t>(1, max_slots), 0u) {
    if (hidden_size < 1024) {
      ema_prefill_ms_per_tok = 0.01;
      ema_decode_round_ms = 3.0;
    }
  }

  [[nodiscard]] bool cost_model_enabled() const noexcept {
    return cost_model_chunk_enabled && priority_mode != PriorityMode::Prefill;
  }

  [[nodiscard]] std::size_t calibrated_contended_budget(
      RequestPriority prio = RequestPriority::Normal,
      std::size_t remaining_prefill = 0, const SchedulerHint &hint = {},
      std::size_t position = 0, std::size_t max_chunk_rows = 0) const noexcept {
    if (priority_mode == PriorityMode::Prefill) {
      return 0; // Prefill-first: no contended chunk cap.
    }
    if (cost_model_chunk_enabled && remaining_prefill > 0U) {
      double gap = cost_target_gap_ms;
      if (priority_mode == PriorityMode::Decode) {
        gap *= 0.70;
      }
      if (prio == RequestPriority::Background) {
        gap *= 0.80;
      }
      std::size_t most =
          max_chunk_rows > 0U
              ? std::min<std::size_t>(max_chunk_rows,
                                      std::size_t(chunk_policy.uncontended_max))
              : std::size_t(chunk_policy.uncontended_max);
      if (hint.active_models > 1U && hint.max_prefill_chunk_tokens > 0U) {
        most = std::min<std::size_t>(
            most, std::max<std::size_t>(hint.max_prefill_chunk_tokens,
                                         cost_min_rows));
      }
      const auto dec = command_cost.cut_rows(
          static_cast<std::uint64_t>(position),
          static_cast<std::uint32_t>(
              std::min<std::size_t>(remaining_prefill, UINT32_MAX)),
          static_cast<std::uint32_t>(std::max<std::size_t>(64U, most)), gap,
          cost_min_rows);
      return std::size_t(dec.rows);
    }
    std::uint32_t budget =
        (prio == RequestPriority::Interactive && remaining_prefill > 0 &&
         remaining_prefill <= 4096U)
            ? chunk_policy.contended_target
            : chunk_policy.contended_min;
    if (priority_mode == PriorityMode::Decode) {
      budget = chunk_policy.contended_min;
    }
    if (hint.active_models > 1U && hint.max_prefill_chunk_tokens > 0U) {
      // Never allow cross-model hint to fragment below hardware-efficient floor.
      budget = std::min<std::uint32_t>(
          budget,
          std::max<std::uint32_t>(hint.max_prefill_chunk_tokens,
                                  chunk_policy.contended_min));
    }
    return std::size_t(std::max<std::uint32_t>(64U, budget));
  }

  void observe_prefill_chunk(
      std::size_t tokens, double ms, bool had_active_decodes,
      RequestPriority prio = RequestPriority::Normal,
      std::size_t start_position = 0) noexcept {
    if (tokens > 0 && ms > 0.01 && std::isfinite(ms)) {
      const double per_tok = ms / double(tokens);
      ema_prefill_ms_per_tok = 0.75 * ema_prefill_ms_per_tok + 0.25 * per_tok;
      if (cost_model_chunk_enabled && tokens >= PrefillCommandCost::kTileRows) {
        command_cost.observe(static_cast<std::uint64_t>(start_position),
                             static_cast<std::uint32_t>(tokens), ms);
      }
    }
    if (priority_mode == PriorityMode::Prefill) {
      decode_debt_rounds = 0;
      decode_debt_ms = 0.0;
      return;
    }
    if (cost_model_chunk_enabled) {
      if (had_active_decodes && ms > 0.01 && std::isfinite(ms)) {
        double share = cost_decode_share;
        if (prio == RequestPriority::Background) {
          share *= 1.35;
        } else if (prio == RequestPriority::Interactive) {
          share *= 0.65;
        }
        if (priority_mode == PriorityMode::Decode) {
          share *= 1.35;
        }
        const double credit_ms = std::min(ms, 2.0 * cost_target_gap_ms);
        const double max_debt_ms =
            std::max(cost_target_gap_ms, 2.5 * cost_target_gap_ms * share);
        decode_debt_ms = std::min(max_debt_ms, decode_debt_ms + credit_ms * share);
      }
      return;
    }
    if (had_active_decodes && ms > 0.01 && std::isfinite(ms)) {
      const double base_alpha =
          (prio == RequestPriority::Background)
              ? 0.90
              : (prio == RequestPriority::Interactive ? 0.40 : 0.65);
      const double mode_scale =
          (priority_mode == PriorityMode::Decode) ? 1.35 : 1.0;
      const double alpha = base_alpha * mode_scale;
      const double dec_ms = std::max(1.0, ema_decode_round_ms);
      const auto debt = std::uint32_t(std::ceil((ms * alpha) / dec_ms));
      const std::uint32_t min_d =
          (priority_mode == PriorityMode::Decode) ? 2u : 1u;
      decode_debt_rounds = std::clamp<std::uint32_t>(
          debt, min_d, chunk_policy.max_decode_credit_rounds);
    }
  }

  void observe_decode_round(double avg_tokens_per_stream,
                            double decode_round_ms = 0.0,
                            double decode_wall_ms = 0.0) noexcept {
    if (avg_tokens_per_step_valid(avg_tokens_per_stream)) {
      ema_decode_tokens_per_step =
          0.80 * ema_decode_tokens_per_step + 0.20 * avg_tokens_per_stream;
    }
    if (decode_round_ms > 0.05 && std::isfinite(decode_round_ms)) {
      ema_decode_round_ms =
          0.80 * ema_decode_round_ms + 0.20 * decode_round_ms;
    }
    if (decode_debt_rounds > 0)
      --decode_debt_rounds;
    if (cost_model_chunk_enabled) {
      const double wall =
          (decode_wall_ms > 0.05 && std::isfinite(decode_wall_ms))
              ? decode_wall_ms
              : ((decode_round_ms > 0.05 && std::isfinite(decode_round_ms))
                     ? decode_round_ms
                     : ema_decode_round_ms);
      decode_debt_ms = std::max(0.0, decode_debt_ms - wall);
    }
  }

  [[nodiscard]] bool should_defer_prefill(std::size_t slot) noexcept {
    if (priority_mode == PriorityMode::Prefill) {
      if (slot < bypass_skips.size())
        bypass_skips[slot] = 0;
      return false;
    }
    if (cost_model_chunk_enabled) {
      if (slot < bypass_skips.size() &&
          bypass_skips[slot] >= kMaxCostBypassSkips) {
        bypass_skips[slot] = 0;
        decode_debt_ms = 0.0;
        return false; // Starvation cap reached: service prefill now.
      }
      if (progress_owner_slot.has_value() && *progress_owner_slot != slot) {
        if (slot < bypass_skips.size())
          ++bypass_skips[slot];
        return true;
      }
      if (decode_debt_ms > 0.0) {
        if (slot < bypass_skips.size())
          ++bypass_skips[slot];
        return true;
      }
      if (slot < bypass_skips.size())
        bypass_skips[slot] = 0;
      return false;
    }
    if (slot < bypass_skips.size() && bypass_skips[slot] >= kMaxBypassSkips) {
      bypass_skips[slot] = 0;
      return false; // Starvation cap reached: service prefill now.
    }
    if (progress_owner_slot.has_value() && *progress_owner_slot != slot) {
      if (slot < bypass_skips.size())
        ++bypass_skips[slot];
      return true;
    }
    if (decode_debt_rounds > 0) {
      if (slot < bypass_skips.size())
        ++bypass_skips[slot];
      return true;
    }
    if (slot < bypass_skips.size())
      bypass_skips[slot] = 0;
    return false;
  }

private:
  [[nodiscard]] static bool avg_tokens_per_step_valid(double v) noexcept {
    return v >= 0.5 && std::isfinite(v);
  }
};

std::optional<std::pair<std::uint32_t, std::uint32_t>>
resolve_think_token_ids(const std::filesystem::path &model_dir,
                        const QwenModelConfig &config,
                        const LoadOptions &options) {
  auto parse_u32 = [](std::string_view sv) -> std::optional<std::uint32_t> {
    std::uint32_t val = 0;
    const auto *beg = sv.data();
    const auto *end = beg + sv.size();
    const auto [ptr, ec] = std::from_chars(beg, end, val);
    if (ec == std::errc{} && ptr == end)
      return val;
    return std::nullopt;
  };
  const auto it_open = options.path_overrides.find("think_open_token_id");
  const auto it_close = options.path_overrides.find("think_close_token_id");
  if (it_open != options.path_overrides.end() &&
      it_close != options.path_overrides.end()) {
    const auto o = parse_u32(it_open->second);
    const auto c = parse_u32(it_close->second);
    if (o.has_value() && c.has_value() && *o != *c)
      return std::make_pair(*o, *c);
  }
  const auto tok_cfg_path = model_dir / "tokenizer_config.json";
  if (std::filesystem::is_regular_file(tok_cfg_path)) {
    try {
      std::ifstream in(tok_cfg_path);
      if (in.good()) {
        const auto j = nlohmann::json::parse(in, nullptr, false);
        if (j.is_object() && j.contains("added_tokens_decoder") &&
            j["added_tokens_decoder"].is_object()) {
          std::optional<std::uint32_t> open_id, close_id;
          for (const auto &[k, v] : j["added_tokens_decoder"].items()) {
            if (!v.is_object() || !v.contains("content") ||
                !v["content"].is_string())
              continue;
            const auto &content = v["content"].get_ref<const std::string &>();
            if (content == "<think>")
              open_id = parse_u32(k);
            else if (content == "</think>")
              close_id = parse_u32(k);
          }
          if (open_id.has_value() && close_id.has_value() &&
              *open_id != *close_id &&
              *open_id < std::uint32_t(config.vocab_size) &&
              *close_id < std::uint32_t(config.vocab_size)) {
            return std::make_pair(*open_id, *close_id);
          }
        }
      }
    } catch (...) {
    }
  }
  if (config.vocab_size >= 248070)
    return std::make_pair(248068U, 248069U);
  if (config.vocab_size >= 151669 && config.vocab_size < 160000)
    return std::make_pair(151667U, 151668U);
  return std::nullopt;
}

std::optional<std::pair<std::uint32_t, std::uint32_t>>
resolve_tool_call_token_ids(const std::filesystem::path &model_dir,
                            const QwenModelConfig &config,
                            const LoadOptions &options) {
  auto parse_u32 = [](std::string_view sv) -> std::optional<std::uint32_t> {
    std::uint32_t val = 0;
    const auto *beg = sv.data();
    const auto *end = beg + sv.size();
    const auto [ptr, ec] = std::from_chars(beg, end, val);
    if (ec == std::errc{} && ptr == end)
      return val;
    return std::nullopt;
  };
  const auto it_open = options.path_overrides.find("tool_call_open_token_id");
  const auto it_close = options.path_overrides.find("tool_call_close_token_id");
  if (it_open != options.path_overrides.end() &&
      it_close != options.path_overrides.end()) {
    const auto o = parse_u32(it_open->second);
    const auto c = parse_u32(it_close->second);
    if (o.has_value() && c.has_value() && *o != *c)
      return std::make_pair(*o, *c);
  }
  const auto tok_cfg_path = model_dir / "tokenizer_config.json";
  if (std::filesystem::is_regular_file(tok_cfg_path)) {
    try {
      std::ifstream in(tok_cfg_path);
      if (in.good()) {
        const auto j = nlohmann::json::parse(in, nullptr, false);
        if (j.is_object() && j.contains("added_tokens_decoder") &&
            j["added_tokens_decoder"].is_object()) {
          std::optional<std::uint32_t> open_id, close_id;
          for (const auto &[k, v] : j["added_tokens_decoder"].items()) {
            if (!v.is_object() || !v.contains("content") ||
                !v["content"].is_string())
              continue;
            const auto &content = v["content"].get_ref<const std::string &>();
            if (content == "<tool_call>")
              open_id = parse_u32(k);
            else if (content == "</tool_call>")
              close_id = parse_u32(k);
          }
          if (open_id.has_value() && close_id.has_value() &&
              *open_id != *close_id &&
              *open_id < std::uint32_t(config.vocab_size) &&
              *close_id < std::uint32_t(config.vocab_size)) {
            return std::make_pair(*open_id, *close_id);
          }
        }
      }
    } catch (...) {
    }
  }
  const auto tok_path = model_dir / "tokenizer.json";
  if (std::filesystem::is_regular_file(tok_path)) {
    try {
      std::ifstream in(tok_path);
      if (in.good()) {
        const auto j = nlohmann::json::parse(in, nullptr, false);
        if (j.is_object() && j.contains("added_tokens") &&
            j["added_tokens"].is_array()) {
          std::optional<std::uint32_t> open_id, close_id;
          for (const auto &el : j["added_tokens"]) {
            if (!el.is_object() || !el.contains("id") ||
                !(el["id"].is_number_integer() ||
                  el["id"].is_number_unsigned()) ||
                !el.contains("content") || !el["content"].is_string())
              continue;
            const auto id_val = el["id"].get<std::int64_t>();
            if (id_val < 0)
              continue;
            const auto &content = el["content"].get_ref<const std::string &>();
            if (content == "<tool_call>")
              open_id = static_cast<std::uint32_t>(id_val);
            else if (content == "</tool_call>")
              close_id = static_cast<std::uint32_t>(id_val);
          }
          if (open_id.has_value() && close_id.has_value() &&
              *open_id != *close_id &&
              *open_id < std::uint32_t(config.vocab_size) &&
              *close_id < std::uint32_t(config.vocab_size)) {
            return std::make_pair(*open_id, *close_id);
          }
        }
      }
    } catch (...) {
    }
  }
  if (config.vocab_size >= 248070)
    return std::make_pair(248058U, 248059U);
  return std::nullopt;
}

class NativeQwenState {
public:
  NativeQwenState(const std::filesystem::path &model_dir,
                  const std::filesystem::path &artifact_path,
                  const std::filesystem::path &libraries,
                  std::uint32_t max_context, const LoadOptions &options)
      : cache_budget_bytes(prefix_budget(options)),
        pin_prefix_min_tokens(parse_pin_prefix_min_tokens(options)),
        prefix_cache(prefix_budget(options)),
        context(MetalContext::create()),
        config(load_qwen_model_config(model_dir / "config.json")) {
    apply_qwen_preprocessor_config(config, model_dir);
    if (options.vision_max_pixels > 0) {
      config.vision_config.max_pixels =
          std::clamp<std::int64_t>(options.vision_max_pixels, 65536LL, 16777216LL);
    }
    sampling_contract = parse_sampling_contract(options.sampling_contract);
    const std::string effective_lora_mode =
        options.lora_mode.empty() ? std::string("merge") : options.lora_mode;
    if (effective_lora_mode != "merge" && effective_lora_mode != "bypass") {
      throw std::invalid_argument("lora_mode must be merge or bypass");
    }
    rolling_prefix_cache =
        resolve_rolling_prefix_cache(options, cache_budget_bytes);
    prefix_cache_persist_on_shutdown = options.prefix_cache_persist_on_shutdown;
    prompt_lookup_mode = options.speculative.prompt_lookup;
    dflash_verify_mode = resolve_dflash_verify_mode(options);
    gpu_arbiter = options.gpu_arbiter;
    uma_arbiter =
        options.uma_arbiter != nullptr
            ? options.uma_arbiter
            : std::make_shared<UmaMemoryArbiter>(
                  options.memory_budget_bytes > 0ULL
                      ? options.memory_budget_bytes
                      : default_uma_memory_budget_bytes());
    uma_gauges = std::make_shared<UmaAtomicGauges>();
    uma_callback_gate = std::make_shared<UmaCallbackGate>();
    uma_callback_gate->self = this;
    const auto strict_cap_it =
        options.path_overrides.find("prefix_cache_strict_cap");
    const bool explicit_elastic_opt_in =
        strict_cap_it != options.path_overrides.end() &&
        strict_cap_it->second == "0";
    const bool explicit_strict_cap =
        strict_cap_it != options.path_overrides.end() &&
        strict_cap_it->second == "1";
    elastic_prefix_max_bytes_manual = 0ULL;
    bool elastic_override_forces_strict = false;
    if (const auto em_it =
            options.path_overrides.find("prefix_cache_elastic_max_bytes");
        em_it != options.path_overrides.end() && !em_it->second.empty()) {
      std::uint64_t parsed_em = 0ULL;
      const auto &em_txt = em_it->second;
      const auto [em_end, em_err] = std::from_chars(
          em_txt.data(), em_txt.data() + em_txt.size(), parsed_em);
      if (em_err != std::errc{} || em_end != em_txt.data() + em_txt.size() ||
          parsed_em > (256ULL << 30)) {
        throw std::invalid_argument(
            "prefix_cache_elastic_max_bytes must be 0..256GiB");
      }
      if (parsed_em == 0ULL || parsed_em <= cache_budget_bytes) {
        elastic_override_forces_strict = true;
      } else {
        elastic_prefix_max_bytes_manual = parsed_em;
      }
    }
    if (config.is_deepseek_v41) {
      // [MODEL:DeepSeek-V4.1-Flash] Stage 6 WI6.1: default to 4 GiB prefix
      // cache + <= 4 GiB SharedPinned sub-cap + Soft-pressure spill to L2 NVMe.
      if (!options.path_overrides.contains("prefix_cache_bytes") &&
          cache_budget_bytes == 0ULL) {
        cache_budget_bytes = static_cast<std::uint64_t>(
            dsv41::DeepSeekV41RuntimePolicy{}.prefix_cache_gb *
            static_cast<double>(1ULL << 30));
        prefix_cache.set_budget_bytes(cache_budget_bytes);
        rolling_prefix_cache =
            resolve_rolling_prefix_cache(options, cache_budget_bytes);
      }
      prefix_cache.set_shared_pinned_max_bytes(
          dsv41::DeepSeekV41RuntimePolicy{}.shared_pinned_max_bytes);
      prefix_cache.set_spill_inactive_shared_pinned_on_soft_pressure(true);
    }
    strict_prefix_cap =
        explicit_strict_cap || elastic_override_forces_strict ||
        (!explicit_elastic_opt_in && cache_budget_bytes > 0ULL &&
         options.path_overrides.contains("prefix_cache_bytes"));
    prefix_cache.set_elastic_headroom_provider(
        [this]() noexcept -> std::uint64_t {
          if (uma_arbiter == nullptr || uma_gauges == nullptr ||
              cache_budget_bytes == 0ULL) {
            return 0ULL;
          }
          const auto snap = uma_arbiter->snapshot();
          if (snap.above_high_watermark ||
              (snap.host_guard_enabled &&
               snap.pressure_level != UmaPressureLevel::Ok)) {
            return 0ULL;
          }
          const std::uint64_t used =
              snap.pinned_bytes + snap.warm_reclaimable_bytes;
          const std::uint64_t prefix_cur =
              uma_gauges->prefix_pinned_bytes.load(std::memory_order_relaxed) +
              uma_gauges->prefix_warm_bytes.load(std::memory_order_relaxed);
          const std::uint64_t other_used =
              (used > prefix_cur) ? (used - prefix_cur) : 0ULL;
          const std::uint64_t wm_cap =
              (snap.low_watermark_bytes > 0ULL) ? snap.low_watermark_bytes
                                                : snap.high_watermark_bytes;
          std::uint64_t safe_spare =
              (wm_cap > other_used) ? (wm_cap - other_used) : 0ULL;
          if (snap.host_guard_enabled) {
            const std::uint64_t kv_cushion = snap.effective_budget_bytes / 10ULL;
            const std::uint64_t host_usable =
                (snap.host_free_headroom_bytes > kv_cushion)
                    ? (snap.host_free_headroom_bytes - kv_cushion)
                    : 0ULL;
            const std::uint64_t host_cap =
                (host_usable <=
                 std::numeric_limits<std::uint64_t>::max() - prefix_cur)
                    ? (prefix_cur + host_usable)
                    : std::numeric_limits<std::uint64_t>::max();
            safe_spare = std::min(safe_spare, host_cap);
          }
          if (safe_spare <= cache_budget_bytes) {
            return 0ULL;
          }
          const std::uint64_t spare_above_floor =
              safe_spare - cache_budget_bytes;
          if (elastic_prefix_max_bytes_manual > cache_budget_bytes) {
            const std::uint64_t manual_extra =
                elastic_prefix_max_bytes_manual - cache_budget_bytes;
            return std::min(manual_extra, spare_above_floor);
          }
          const std::uint64_t floor_x3 =
              (cache_budget_bytes <=
               std::numeric_limits<std::uint64_t>::max() / 3ULL)
                  ? (cache_budget_bytes * 3ULL)
                  : std::numeric_limits<std::uint64_t>::max();
          const std::uint64_t auto_ceiling =
              config.is_deepseek_v41
                  ? std::max<std::uint64_t>(cache_budget_bytes, 10ULL << 30)
                  : std::min<std::uint64_t>(
                        std::max<std::uint64_t>(floor_x3, 24ULL << 30),
                        40ULL << 30);
          const std::uint64_t auto_extra_cap =
              (auto_ceiling > cache_budget_bytes)
                  ? (auto_ceiling - cache_budget_bytes)
                  : 0ULL;
          return std::min(spare_above_floor / 2ULL, auto_extra_cap);
        },
        strict_prefix_cap);
    think_token_ids = resolve_think_token_ids(model_dir, config, options);
    tool_call_token_ids =
        resolve_tool_call_token_ids(model_dir, config, options);
    if (options.max_concurrency < 1 || options.max_concurrency > 8)
      throw std::invalid_argument("max_concurrency must be in [1, 8]");
    occupied.assign(std::size_t(options.max_concurrency), false);
    slot_last_session_hash.assign(std::size_t(options.max_concurrency), 0ULL);
    slot_last_stream_role.assign(std::size_t(options.max_concurrency),
                                 SessionStreamRole::MainInteractive);
    slot_last_used_tick.assign(std::size_t(options.max_concurrency), 0ULL);
    slot_pld_drafters.resize(std::size_t(options.max_concurrency));
    slot_q4_verify_budgets.resize(std::size_t(options.max_concurrency));
    slot_dflash_prefix.assign(std::size_t(options.max_concurrency), {});
    slot_mtp_think_frontier.assign(std::size_t(options.max_concurrency), {});
    slot_mtp_post_frontier.assign(std::size_t(options.max_concurrency), {});
    slot_rolling_think_anchor_ids.assign(std::size_t(options.max_concurrency),
                                         0ULL);
    slot_rolling_post_ids.assign(std::size_t(options.max_concurrency), 0ULL);
    slot_request_samplers.resize(std::size_t(options.max_concurrency));
    slot_batch_enabled = (options.max_concurrency >= 2);
    if (const auto it = options.path_overrides.find("batch_mode");
        it != options.path_overrides.end()) {
      if (it->second != "on" && it->second != "off")
        throw std::invalid_argument("batch_mode must be on or off");
      if (it->second == "on" && options.max_concurrency == 1)
        throw std::invalid_argument("batch_mode=on requires B>=2");
      slot_batch_enabled = it->second == "on";
    }
    // Qwen4 4-stream packed batch shares immutable weights across slots while
    // keeping per-slot HC, PLE, GDN, and QSA frontiers isolated (unless
    // explicitly disabled via OMLX_M5_DISABLE_QWEN4_PACKED_BATCH=1).
    if (config.is_qwen4_exp && qwen4_packed_batch_disabled())
      slot_batch_enabled = false;
    if (const auto entry =
            options.path_overrides.find("batch_projection_prototype");
        entry != options.path_overrides.end()) {
      if (entry->second != "on" && entry->second != "off")
        throw std::invalid_argument(
            "batch_projection_prototype must be on or off");
      shared_head_enabled = entry->second == "on";
      if (shared_head_enabled &&
          (!slot_batch_enabled ||
           sampling_contract != SamplingContract::PositionCoupledV1))
        throw std::invalid_argument(
            "shared head prototype requires position-coupled batch mode");
    }
    const auto &capabilities = context.capabilities();
    const auto diagnostic_route = parse_linear_route_ab(options, capabilities);
    const auto moe_route = parse_moe_route_ab(options, capabilities);
    bool enable_attention_split =
        config.hidden_size >= 1024 && config.full_attention_layers() > 0;
    if (const auto it = options.path_overrides.find("attention_split_kv");
        it != options.path_overrides.end()) {
      if (it->second != "on" && it->second != "off")
        throw std::invalid_argument("attention_split_kv must be on or off");
      enable_attention_split = it->second == "on";
    }
    bool enable_gpu_verify = true;
    if (const auto it = options.path_overrides.find("target_verify_selector");
        it != options.path_overrides.end()) {
      if (it->second != "cpu" && it->second != "gpu")
        throw std::invalid_argument(
            "target_verify_selector must be cpu or gpu");
      enable_gpu_verify = it->second == "gpu";
    }
    if (sampling_contract == SamplingContract::PositionCoupledV1) {
      if (options.path_overrides.contains("target_verify_selector") &&
          !enable_gpu_verify)
        throw std::invalid_argument(
            "position-coupled verification uses the same GPU/compact-fallback "
            "sampler as AR; legacy CPU selector is a separate contract");
      enable_gpu_verify = true;
    }

    std::optional<ArtifactModel> artifact(
        ArtifactModel::open(artifact_path, false));
    reconcile_qwen_config_with_artifact(config, *artifact);
    std::optional<std::filesystem::path> slot_target_rotation_basis_path;
    if (artifact->summary().spinquant_r1) {
      const std::string bname =
          artifact->summary().rotation_basis_file.empty()
              ? std::string("miv_rotation_basis.safetensors")
              : artifact->summary().rotation_basis_file;
      const auto basis_cand = artifact_path.parent_path() / bname;
      if (std::filesystem::is_regular_file(basis_cand)) {
        slot_target_rotation_basis_path = basis_cand;
      }
    }
    if (std::string cfg_reason;
        !QwenForward::supports_config(config, &cfg_reason)) {
      throw std::invalid_argument("Unsupported model config: " + cfg_reason);
    }
    const bool speculative =
        options.speculative.backend == SpeculativeBackend::dflash2;
    auto ext_mtp_path = resolve_external_mtp_artifact_path(options);
    const bool embedded_mtp_present = has_mtp_weights(*artifact);
    if (!ext_mtp_path.has_value() && !embedded_mtp_present && !speculative &&
        options.speculative.backend == SpeculativeBackend::mtp) {
      ext_mtp_path = find_sibling_mtp_artifact_path(artifact_path, model_dir);
    }
    bool mtp_enabled = resolve_mtp_enabled(
        options, embedded_mtp_present, ext_mtp_path.has_value(), speculative);
    const std::uint32_t default_mtp_draft_tokens =
        config.is_qwen4_exp ? MtpForward::kDefaultQwen4MaxDraftTokens
                            : MtpForward::kDefaultMaxDraftTokens;
    const auto mtp_depth_policy =
        mtp_enabled
            ? resolve_mtp_depth_policy(
                  options, std::uint32_t(config.hidden_size),
                  MtpForward::kMaxDraftTokens,
                  default_mtp_draft_tokens)
            : MtpDepthPolicy{.max_draft_tokens = 0U, .fixed_depth = true};
    const std::uint32_t mtp_draft_tokens = mtp_depth_policy.max_draft_tokens;
    // Only enable verify profiles & TargetGpuVerifier for pure-AR Prompt Lookup
    // when explicit `--prompt-lookup on` is configured; keep `any_speculative`
    // false under `--spec-backend none` (default `auto` / `off`) so 2-slot
    // async GPU token-feedback (`ar_pipe_[0..1]`) stays unlocked.
    const bool pld_needs_verifier =
        enable_gpu_verify && (prompt_lookup_mode == PromptLookupMode::On);
    bool any_speculative = speculative || mtp_enabled || pld_needs_verifier;

    std::optional<ArtifactModel> ext_mtp_artifact;
    std::optional<ModelMaterializationPlan> ext_mtp_materialization;
    if (mtp_enabled && ext_mtp_path.has_value()) {
      ext_mtp_artifact.emplace(ArtifactModel::open(*ext_mtp_path, false));
      if (!has_mtp_weights(*ext_mtp_artifact)) {
        throw std::invalid_argument("mtp_artifact contains no ModelComponent::mtp weights");
      }
      ext_mtp_materialization.emplace(plan_model_materialization(
          *ext_mtp_artifact, context,
          {.components = {ModelComponent::mtp},
           .require_verified_payload = false}));
    }

    std::optional<ArtifactModel> ext_engram_artifact;
    std::optional<ModelMaterializationPlan> ext_engram_materialization;
    std::string ext_engram_filename = "embedded";
    if (config.is_qwen4_exp && !config.ple_layer_ids.empty()) {
      auto ext_engram_path =
          resolve_explicit_external_engram_artifact_path(options);
      if (!ext_engram_path.has_value() && !has_ple_ngram_weights(*artifact)) {
        ext_engram_path =
            find_sibling_engram_artifact_path(artifact_path, model_dir);
      }
      if (ext_engram_path.has_value()) {
        ext_engram_filename = ext_engram_path->filename().string();
        ext_engram_artifact.emplace(ArtifactModel::open(*ext_engram_path, false));
        if (!has_ple_ngram_weights(*ext_engram_artifact)) {
          throw std::invalid_argument(
              "engram_artifact contains no ModelComponent::ple_ngram weights");
        }
        ext_engram_materialization.emplace(plan_model_materialization(
            *ext_engram_artifact, context,
            {.components = {ModelComponent::ple_ngram},
             .require_verified_payload = false}));
      }
    }

    const auto silicon_tuning = resolve_silicon_tuning(context);
    const bool muse_b16 = is_muse_glimmer_15_30b_config(config);
    for (auto &vb : slot_q4_verify_budgets) {
      if (muse_b16) {
        vb.configure_muse_dense_b16(true);
      }
      vb.configure_silicon(silicon_tuning.gpu_cores,
                           silicon_tuning.bandwidth_scale_vs_ultra,
                           silicon_tuning.compute_scale_vs_ultra);
    }
    if (muse_b16) {
      slot0_q4_verify_budget_v2.configure_muse_dense_b16(true);
    }
    slot0_q4_verify_budget_v2.configure_silicon(
        silicon_tuning.gpu_cores, silicon_tuning.bandwidth_scale_vs_ultra,
        silicon_tuning.compute_scale_vs_ultra);
    DFlash2ModelConfig draft_config;
    DFlash2ModelConfig draft_config_v2;
    std::filesystem::path draft_path;
    std::filesystem::path draft_path_v2;
    std::optional<ArtifactModel> draft_artifact;
    std::optional<ArtifactModel> draft_artifact_v2;
    std::optional<ModelMaterializationPlan> draft_materialization;
    bool draft_is_q8 = false;
    bool draft_is_mivfp4 = false;
    std::uint32_t effective_dflash_draft_tokens =
        options.speculative.draft_tokens;
    std::filesystem::path effective_draft_dir(options.draft_dir);
    std::filesystem::path effective_draft_dir_v2;
    qwen4_draft_policy = is_qwen4_35b_a3b_config(config)
                             ? normalize_draft_policy(options.draft_policy)
                             : "auto";
    primary_draft_is_v2 = false;
    if (speculative) {
      // Prefer sibling fused DFlash2 companion when `options.draft_dir` is omitted:
      // - [MODEL:Qwen4-35B-A3B] (`h == 2048, E == 256`) requires `"is_causal": true` (Q8 -> BF16).
      // - [MODEL:Qwen3.8-Flash-Next] (`h == 2560, E == 512`) requires `"is_causal": false` (Q8 -> BF16).
      // - [MODEL:Qwen3.8-27B] (`!is_qwen4_exp, E == 0, H == 5120, L == 64`) requires `"is_causal": false` (MIVFP4 -> Q8 -> BF16).
      const auto h = config.hidden_size;
      const bool auto_comp_35b = is_qwen4_35b_a3b_config(config);
      const bool auto_comp_fn =
          config.is_qwen4_exp && h == 2560 && config.num_experts == 512;
      const bool auto_comp_27b =
          is_qwen38_27b_dense_config(config) && !q27b_auto_dflash_disabled();
      const bool auto_comp_muse15 = is_muse_glimmer_15_30b_config(config);
      if (auto_comp_35b) {
        // [MODEL:Qwen4-35B-A3B] Workload-selective dual-draft discovery & policy routing.
        std::error_code df_ec;
        std::filesystem::path norm_dir = model_dir.lexically_normal();
        if (norm_dir.filename().empty() && norm_dir.has_parent_path()) {
          norm_dir = norm_dir.parent_path();
        }
        const auto parent = norm_dir.parent_path();
        const std::string base_name = norm_dir.filename().string();
        const auto has_draft_files = [&](const std::filesystem::path &cand) {
          return !cand.empty() &&
                 std::filesystem::is_regular_file(cand / "config.json", df_ec) &&
                 (std::filesystem::is_regular_file(cand / "model.miv", df_ec) ||
                  std::filesystem::is_regular_file(cand / "model.omlxm5",
                                                   df_ec));
        };
        const auto has_expected_causal = [&](const std::filesystem::path &cfg,
                                             bool expected) {
          std::ifstream in(cfg, std::ios::in | std::ios::binary);
          if (!in.is_open()) {
            return false;
          }
          const auto doc = nlohmann::json::parse(in, nullptr, false);
          return doc.is_object() && doc.contains("is_causal") &&
                 doc.at("is_causal").is_boolean() &&
                 doc.at("is_causal").get<bool>() == expected;
        };
        const auto same_canonical_path = [&](const std::filesystem::path &a,
                                             const std::filesystem::path &b) {
          if (a.empty() || b.empty()) return false;
          std::error_code ce;
          const auto ca = std::filesystem::weakly_canonical(a, ce);
          const auto cb = std::filesystem::weakly_canonical(b, ce);
          return !ca.empty() && ca == cb;
        };
        const auto in_tree_df = norm_dir / "dflash2";
        std::filesystem::path auto_v2;
        std::filesystem::path auto_v1;
        if (!parent.empty()) {
          const std::array<std::filesystem::path, 5> q8_v2_cands = {
              parent / (base_name + "-DFlash2-Q8-v2"),
              parent / "Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2",
              parent / "Qwen4-35B-A3B-DFlash2-Q8-v2",
              parent / "Qwen4-35B-A3B-MIVFP4e-DFlash2-ThinkDistill-Q8",
              parent / "Qwen4-35B-A3B-DFlash2-ThinkDistill-Q8",
          };
          for (const auto &cand : q8_v2_cands) {
            if (has_draft_files(cand) &&
                has_expected_causal(cand / "config.json", true)) {
              auto_v2 = cand;
              break;
            }
          }
          if (auto_v2.empty()) {
            const std::array<std::filesystem::path, 5> bf16_v2_cands = {
                parent / (base_name + "-DFlash2-v2"),
                parent / "Qwen4-35B-A3B-MIVFP4e-DFlash2-v2",
                parent / "Qwen4-35B-A3B-DFlash2-v2",
                parent / "Qwen4-35B-A3B-MIVFP4e-DFlash2-ThinkDistill",
                parent / "Qwen4-35B-A3B-DFlash2-ThinkDistill",
            };
            for (const auto &cand : bf16_v2_cands) {
              if (has_draft_files(cand)) {
                auto_v2 = cand;
                break;
              }
            }
          }
          const std::array<std::filesystem::path, 6> q8_v1_cands = {
              parent / (base_name + "-DFlash2-Q8-v1"),
              parent / "Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1",
              parent / "Qwen4-35B-A3B-DFlash2-Q8-v1",
              parent / (base_name + "-DFlash2-Q8"),
              parent / "Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8",
              parent / "Qwen4-35B-A3B-DFlash2-Q8",
          };
          for (const auto &cand : q8_v1_cands) {
            if (has_draft_files(cand) &&
                has_expected_causal(cand / "config.json", true) &&
                !same_canonical_path(cand, auto_v2)) {
              auto_v1 = cand;
              break;
            }
          }
          if (auto_v1.empty()) {
            const std::array<std::filesystem::path, 6> bf16_v1_cands = {
                parent / (base_name + "-DFlash2-v1"),
                parent / "Qwen4-35B-A3B-MIVFP4e-DFlash2-v1",
                parent / "Qwen4-35B-A3B-DFlash2-v1",
                parent / (base_name + "-DFlash2"),
                parent / "Qwen4-35B-A3B-MIVFP4e-DFlash2",
                parent / "Qwen4-35B-A3B-DFlash2",
            };
            for (const auto &cand : bf16_v1_cands) {
              if (has_draft_files(cand) &&
                  !same_canonical_path(cand, auto_v2)) {
                auto_v1 = cand;
                break;
              }
            }
          }
        }
        const bool has_explicit_pair =
            !options.draft_dir_v1.empty() || !options.draft_dir_v2.empty();
        const bool has_explicit_single =
            !options.draft_dir.empty() ||
            options.path_overrides.contains("draft_artifact");
        if (qwen4_draft_policy == "v1") {
          if (!options.draft_dir_v1.empty()) {
            effective_draft_dir = options.draft_dir_v1;
          } else if (!options.draft_dir.empty()) {
            effective_draft_dir = options.draft_dir;
          } else if (!auto_v1.empty()) {
            effective_draft_dir = auto_v1;
          } else if (has_draft_files(in_tree_df)) {
            effective_draft_dir = in_tree_df;
          } else if (!auto_v2.empty()) {
            effective_draft_dir = auto_v2;
          }
          primary_draft_is_v2 = false;
          effective_draft_dir_v2.clear();
        } else if (qwen4_draft_policy == "v2") {
          if (!options.draft_dir_v2.empty()) {
            effective_draft_dir = options.draft_dir_v2;
          } else if (!options.draft_dir.empty()) {
            effective_draft_dir = options.draft_dir;
          } else if (!auto_v2.empty()) {
            effective_draft_dir = auto_v2;
          } else if (has_draft_files(in_tree_df)) {
            effective_draft_dir = in_tree_df;
          } else if (!auto_v1.empty()) {
            effective_draft_dir = auto_v1;
          }
          primary_draft_is_v2 = true;
          effective_draft_dir_v2.clear();
        } else {
          // draft_policy == "auto"
          if (!has_explicit_pair && has_explicit_single) {
            primary_draft_is_v2 =
                looks_like_qwen4_v2_draft_path(effective_draft_dir);
            effective_draft_dir_v2.clear();
          } else {
            const std::filesystem::path cand_v1 =
                !options.draft_dir_v1.empty()
                    ? std::filesystem::path(options.draft_dir_v1)
                    : auto_v1;
            const std::filesystem::path cand_v2 =
                !options.draft_dir_v2.empty()
                    ? std::filesystem::path(options.draft_dir_v2)
                    : auto_v2;
            if (!cand_v1.empty() && !cand_v2.empty() &&
                !same_canonical_path(cand_v1, cand_v2)) {
              effective_draft_dir = cand_v1;
              effective_draft_dir_v2 = cand_v2;
              primary_draft_is_v2 = false;
            } else if (!cand_v1.empty()) {
              effective_draft_dir = cand_v1;
              primary_draft_is_v2 = false;
            } else if (!cand_v2.empty()) {
              effective_draft_dir = cand_v2;
              primary_draft_is_v2 = true;
            } else if (has_draft_files(in_tree_df)) {
              effective_draft_dir = in_tree_df;
              primary_draft_is_v2 =
                  looks_like_qwen4_v2_draft_path(effective_draft_dir);
            }
          }
        }
      } else if (effective_draft_dir.empty() &&
                 (auto_comp_fn || auto_comp_27b || auto_comp_muse15)) {
        std::error_code df_ec;
        std::filesystem::path norm_dir = model_dir.lexically_normal();
        if (norm_dir.filename().empty() && norm_dir.has_parent_path()) {
          norm_dir = norm_dir.parent_path();
        }
        const auto parent = norm_dir.parent_path();
        const std::string base_name = norm_dir.filename().string();
        const auto has_draft_files = [&](const std::filesystem::path &cand) {
          return std::filesystem::is_regular_file(cand / "config.json", df_ec) &&
                 (std::filesystem::is_regular_file(cand / "model.miv", df_ec) ||
                  std::filesystem::is_regular_file(cand / "model.omlxm5",
                                                   df_ec));
        };
        const auto has_expected_causal = [&](const std::filesystem::path &cfg,
                                             bool expected) {
          std::ifstream in(cfg, std::ios::in | std::ios::binary);
          if (!in.is_open()) {
            return false;
          }
          const auto doc = nlohmann::json::parse(in, nullptr, false);
          return doc.is_object() && doc.contains("is_causal") &&
                 doc.at("is_causal").is_boolean() &&
                 doc.at("is_causal").get<bool>() == expected;
        };
        const auto in_tree_df = norm_dir / "dflash2";
        if (has_draft_files(in_tree_df)) {
          effective_draft_dir = in_tree_df;
        } else if (auto_comp_fn) {
          // [MODEL:Qwen3.8-Flash-Next]
          const std::array<std::filesystem::path, 4> fn_q8_cands = {
              parent / (base_name + "-DFlash2-Q8"),
              parent / "Qwen3.8-Flash-Next-MIVFP4e-P3-DFlash2-Q8",
              parent / "Qwen3.8-Flash-Next-MIVFP4e-DFlash2-Q8",
              parent / "Qwen3.8-Flash-Next-DFlash2-Q8",
          };
          for (const auto &cand : fn_q8_cands) {
            if (has_draft_files(cand) &&
                has_expected_causal(cand / "config.json", false)) {
              effective_draft_dir = cand;
              break;
            }
          }
          if (effective_draft_dir.empty()) {
            const std::array<std::filesystem::path, 4> fn_bf16_cands = {
                parent / (base_name + "-DFlash2"),
                parent / "Qwen3.8-Flash-Next-MIVFP4e-P3-DFlash2",
                parent / "Qwen3.8-Flash-Next-MIVFP4e-DFlash2",
                parent / "Qwen3.8-Flash-Next-DFlash2",
            };
            for (const auto &cand : fn_bf16_cands) {
              if (has_draft_files(cand) &&
                  !has_expected_causal(cand / "config.json", true)) {
                effective_draft_dir = cand;
                break;
              }
            }
          }
        } else if (auto_comp_muse15) {
          // [MODEL:Muse-Glimmer-1.5-30B] Companion assistant uses is_causal=false.
          // Prefer MIVFP4 -> Q8 -> BF16.
          const std::array<std::filesystem::path, 3> muse_mivfp4_cands = {
              parent / (base_name + "-DFlash2-MIVFP4"),
              parent / "Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-MIVFP4",
              parent / "Muse-Glimmer-1.5-30B-DFlash2-MIVFP4",
          };
          for (const auto &cand : muse_mivfp4_cands) {
            if (has_draft_files(cand) &&
                has_expected_causal(cand / "config.json", false)) {
              effective_draft_dir = cand;
              break;
            }
          }
          if (effective_draft_dir.empty()) {
            const std::array<std::filesystem::path, 3> muse_q8_cands = {
                parent / (base_name + "-DFlash2-Q8"),
                parent / "Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-Q8",
                parent / "Muse-Glimmer-1.5-30B-DFlash2-Q8",
            };
            for (const auto &cand : muse_q8_cands) {
              if (has_draft_files(cand) &&
                  has_expected_causal(cand / "config.json", false)) {
                effective_draft_dir = cand;
                break;
              }
            }
          }
          if (effective_draft_dir.empty()) {
            const std::array<std::filesystem::path, 4> muse_bf16_cands = {
                parent / (base_name + "-DFlash2-BF16"),
                parent / "Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-BF16",
                parent / (base_name + "-DFlash2"),
                parent / "Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2",
            };
            for (const auto &cand : muse_bf16_cands) {
              if (has_draft_files(cand) &&
                  !has_expected_causal(cand / "config.json", true)) {
                effective_draft_dir = cand;
                break;
              }
            }
          }
        } else {
          // [MODEL:Qwen3.8-27B] Upstream z-lab/Qwen3.8-27B-DFlash2 uses `"is_causal": false`.
          // Prefer Dense 4-bit MIVFP4 -> Q8 -> BF16 based on Stage 0 Pareto measurements.
          const std::array<std::filesystem::path, 3> q27b_mivfp4_cands = {
              parent / (base_name + "-DFlash2-MIVFP4"),
              parent / "Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4",
              parent / "Qwen3.8-27B-DFlash2-MIVFP4",
          };
          for (const auto &cand : q27b_mivfp4_cands) {
            if (has_draft_files(cand) &&
                has_expected_causal(cand / "config.json", false)) {
              effective_draft_dir = cand;
              break;
            }
          }
          if (effective_draft_dir.empty()) {
            const std::array<std::filesystem::path, 3> q27b_q8_cands = {
                parent / (base_name + "-DFlash2-Q8"),
                parent / "Qwen3.8-27B-MIVFP4e-DFlash2-Q8",
                parent / "Qwen3.8-27B-DFlash2-Q8",
            };
            for (const auto &cand : q27b_q8_cands) {
              if (has_draft_files(cand) &&
                  has_expected_causal(cand / "config.json", false)) {
                effective_draft_dir = cand;
                break;
              }
            }
          }
          if (effective_draft_dir.empty()) {
            const std::array<std::filesystem::path, 3> q27b_bf16_cands = {
                parent / (base_name + "-DFlash2"),
                parent / "Qwen3.8-27B-MIVFP4e-DFlash2",
                parent / "Qwen3.8-27B-DFlash2",
            };
            for (const auto &cand : q27b_bf16_cands) {
              if (has_draft_files(cand) &&
                  !has_expected_causal(cand / "config.json", true)) {
                effective_draft_dir = cand;
                break;
              }
            }
          }
        }
      }
      draft_config =
          load_dflash2_model_config(effective_draft_dir / "config.json");
      // [MODEL:Muse-Glimmer-1.5-30B] Propagate target logit scaling/softcap to
      // shared lm_head draft evaluation so unary scores match target exactly.
      if (config.is_muse_glimmer) {
        draft_config.output_multiplier = float(config.output_multiplier);
        draft_config.final_logit_softcapping =
            float(config.final_logit_softcapping);
        if (const char *env_tap = std::getenv("OMLX_M5_MUSE15_TAP_OFFSET");
            env_tap != nullptr && *env_tap != '\0') {
          const int off = std::clamp<int>(int(std::strtol(env_tap, nullptr, 10)),
                                          -2, 2);
          if (off != 0) {
            const int max_l = std::max(0, int(config.num_hidden_layers) - 1);
            std::clog << "[miv] Muse15 tap_offset=" << off << " taps=[";
            for (std::size_t i = 0; i < draft_config.target_layer_ids.size();
                 ++i) {
              const int shifted = std::clamp<int>(
                  int(draft_config.target_layer_ids[i]) + off, 0, max_l);
              draft_config.target_layer_ids[i] = std::uint32_t(shifted);
              if (i)
                std::clog << ",";
              std::clog << shifted;
            }
            std::clog << "]\n";
          }
        }
      }
      const bool muse15_k15 =
          is_muse_glimmer_15_30b_config(config) && draft_config.block_size >= 16u;
      const std::uint32_t muse15_k_target = []() noexcept {
        if (const char *env = std::getenv("OMLX_M5_MUSE15_DFLASH_K");
            env != nullptr && *env != '\0') {
          const auto v = std::uint32_t(std::strtoul(env, nullptr, 10));
          return std::clamp<std::uint32_t>(v, 1U, 15U);
        }
        return 15U;
      }();
      const bool q27b_k15_enabled = []() noexcept {
        const char *env = std::getenv("OMLX_M5_ENABLE_Q27B_DFLASH_K15");
        return env != nullptr && std::string_view(env) == "1";
      }() && is_qwen38_27b_dense_config(config);
      const std::uint32_t q27b_k15_target = []() noexcept {
        if (const char *env = std::getenv("OMLX_M5_Q27B_DFLASH_K");
            env != nullptr && *env != '\0') {
          const auto v = std::uint32_t(std::strtoul(env, nullptr, 10));
          return std::clamp<std::uint32_t>(v, 7U, 15U);
        }
        return 15U;
      }();
      if (effective_dflash_draft_tokens == 0u) {
        const std::uint32_t block_cap =
            draft_config.block_size > 1u ? (draft_config.block_size - 1u) : 1u;
        const std::uint32_t upper =
            (q27b_k15_enabled || muse15_k15)
                ? 15u
                : std::min<std::uint32_t>(7u, block_cap);
        effective_dflash_draft_tokens =
            muse15_k15
                ? std::min(muse15_k_target, block_cap)
                : (q27b_k15_enabled
                       ? q27b_k15_target
                       : std::clamp<std::uint32_t>(
                             silicon_tuning.dflash_draft_tokens, 1u, upper));
      } else if (q27b_k15_enabled || muse15_k15) {
        effective_dflash_draft_tokens =
            std::clamp<std::uint32_t>(effective_dflash_draft_tokens, 1u, 15u);
      }
      if (draft_config.hidden_size != std::uint32_t(config.hidden_size) ||
          draft_config.vocabulary_size != std::uint32_t(config.vocab_size) ||
          ((!q27b_k15_enabled &&
            effective_dflash_draft_tokens + 1 > draft_config.block_size) ||
           (q27b_k15_enabled && effective_dflash_draft_tokens > 15u)) ||
          std::ranges::any_of(draft_config.target_layer_ids, [&](auto id) {
            return id >= std::uint32_t(config.num_hidden_layers);
          }))
        throw std::invalid_argument(
            "DFlash companion/target geometry mismatch");
      const auto found = options.path_overrides.find("draft_artifact");
      if (found != options.path_overrides.end()) {
        draft_path = std::filesystem::path(found->second);
      } else {
        const std::filesystem::path &draft_base = effective_draft_dir;
        std::error_code draft_ec;
        draft_path =
            std::filesystem::is_regular_file(draft_base / "model.miv", draft_ec) ||
                    !std::filesystem::is_regular_file(draft_base / "model.omlxm5",
                                                      draft_ec)
                ? draft_base / "model.miv"
                : draft_base / "model.omlxm5";
      }
      draft_artifact.emplace(ArtifactModel::open(draft_path, false));
      static_cast<void>(
          validate_dflash2_artifact(*draft_artifact, draft_config, false));
      draft_materialization.emplace(plan_model_materialization(
          *draft_artifact, context,
          {.components = {ModelComponent::speculative},
           .require_verified_payload = false}));
      for (const auto &obj : draft_artifact->objects()) {
        if (obj.name == "dflash2.fc.weight" || obj.name == "fc.weight") {
          draft_is_q8 = obj.format.starts_with("oq_affine_q8_");
          draft_is_mivfp4 = obj.format.starts_with("mivfp4_");
          break;
        }
      }
      std::clog << "[miv] DFlash2 companion draft: " << draft_path.string()
                << " (is_causal="
                << (draft_config.is_causal ? "true" : "false")
                << ", q8=" << (draft_is_q8 ? "true" : "false")
                << ", mivfp4=" << (draft_is_mivfp4 ? "true" : "false")
                << ")\n";
      if (is_qwen4_35b_a3b_config(config) && !effective_draft_dir_v2.empty()) {
        // [MODEL:Qwen4-35B-A3B] Validate secondary v2 draft for slot-0 dual residency.
        draft_config_v2 =
            load_dflash2_model_config(effective_draft_dir_v2 / "config.json");
        if (draft_config_v2.hidden_size != std::uint32_t(config.hidden_size) ||
            draft_config_v2.vocabulary_size !=
                std::uint32_t(config.vocab_size) ||
            draft_config_v2.block_size != draft_config.block_size ||
            draft_config_v2.target_layer_ids != draft_config.target_layer_ids) {
          throw std::invalid_argument(
              "DFlash2 v2 companion geometry mismatch with primary draft");
        }
        std::error_code draft_ec2;
        draft_path_v2 =
            std::filesystem::is_regular_file(
                effective_draft_dir_v2 / "model.miv", draft_ec2) ||
                    !std::filesystem::is_regular_file(
                        effective_draft_dir_v2 / "model.omlxm5", draft_ec2)
                ? effective_draft_dir_v2 / "model.miv"
                : effective_draft_dir_v2 / "model.omlxm5";
        draft_artifact_v2.emplace(ArtifactModel::open(draft_path_v2, false));
        static_cast<void>(validate_dflash2_artifact(
            *draft_artifact_v2, draft_config_v2, false));
      }
    }
    slot_draft_config = draft_config;
    slot_speculative = speculative;
    slot_dflash_draft_tokens = effective_dflash_draft_tokens;
    slot_mtp_enabled = mtp_enabled;
    slot_mtp_draft_tokens = mtp_draft_tokens;
    slot_gpu_verify = enable_gpu_verify;
    slot_attention_split = enable_attention_split;
    slot_route_override = diagnostic_route;
    slot_moe_override = moe_route;
    slot_libraries = libraries;
    // [MODEL:DeepSeek-V4.1-Flash] Default to official FP4 Main KV (~890 B/tok)
    // unless caller explicitly requests bf16/bfloat16. Global ninfer-metal.toml
    // defaults to "affine4_g128", so upgrade empty/fp4/affine4_g128 cleanly
    // for DeepSeek-V4.1's CSA2 head_dim=512 geometry.
    KvStorageFormat kv_format = parse_kv_storage_format(options.kv_dtype);
    const bool explicit_bf16 =
        kv_accel_detail::ascii_iequals(options.kv_dtype, "bf16") ||
        kv_accel_detail::ascii_iequals(options.kv_dtype, "bfloat16");
    if (config.is_deepseek_v41 && config.has_official_fp4_kv && !explicit_bf16 &&
        (options.kv_dtype.empty() || kv_format == KvStorageFormat::Fp4E2M1E4M3 ||
         kv_format == KvStorageFormat::Affine4Group128)) {
      kv_format = KvStorageFormat::Fp4E2M1E4M3;
    } else if (config.is_muse_glimmer && !explicit_bf16 &&
               kv_format == KvStorageFormat::Affine4Group128) {
      // [MODEL:Muse-Glimmer-1.5-30B] Stage 3: Default stays BF16 until
      // WI3.4 Pareto confirms Affine4_g128; opt-in via OMLX_M5_MUSE15_AFFINE4_KV=1.
      const char *env_a4 = std::getenv("OMLX_M5_MUSE15_AFFINE4_KV");
      const bool allow_muse_a4 =
          (env_a4 != nullptr && std::string_view(env_a4) == "1");
      if (!allow_muse_a4) {
        kv_format = KvStorageFormat::BFloat16;
      }
    } else if (kv_format == KvStorageFormat::Affine4Group128 &&
               config.head_dim != 64 && config.head_dim != 128 &&
               config.head_dim != 256) {
      kv_format = KvStorageFormat::BFloat16;
    }
    slot_kv_dtype = std::string(kv_storage_format_name(kv_format));

    const bool affine4_kv = (kv_format == KvStorageFormat::Affine4Group128);
    constexpr U32 secondary_ws_rows = 16U;
    const bool force_mtp_aff4 = []() noexcept {
      const char *e = std::getenv("OMLX_M5_FORCE_MTP_KV_AFFINE4");
      return e != nullptr && std::string_view(e) == "1";
    }();
    // Qwen4's 1-layer MTP draft head has zero GDN layers and a single 2-KV-head
    // QSA layer (2 KiB/tok BF16 = 64 MiB at 32K, 540 MiB at 270K, 1 GiB at 512K,
    // 2 GiB total / 1 GiB per plane at 1M). Keep MTP KV in lossless BF16 up to
    // native 1M on >= 128 GiB UMA (512K on >= 64 GiB, 272K unconditionally).
    // [MODEL:Qwen4-35B-A3B] Keep Qwen4 1-layer MTP QSA KV in BF16 up to native 1M on >=128 GiB UMA (512K on >=64 GiB)
    const bool has_128g_uma =
        capabilities.recommended_working_set_bytes >= (128ULL << 30) ||
        options.memory_budget_bytes >= (128ULL << 30);
    const bool has_64g_uma =
        has_128g_uma ||
        capabilities.recommended_working_set_bytes >= (64ULL << 30) ||
        options.memory_budget_bytes >= (64ULL << 30);
    const U32 mtp_bf16_max_context =
        has_128g_uma ? 1048576U : (has_64g_uma ? 524288U : 278528U);
    const KvStorageFormat mtp_kv_format =
        (config.is_qwen4_exp && max_context <= mtp_bf16_max_context &&
         (options.memory_budget_bytes == 0ULL ||
          options.memory_budget_bytes >= (64ULL << 30)) &&
         !force_mtp_aff4)
            ? KvStorageFormat::BFloat16
            : kv_format;
    const bool mtp_affine4_kv =
        (mtp_kv_format == KvStorageFormat::Affine4Group128);
    const std::string mtp_kv_dtype =
        std::string(kv_storage_format_name(mtp_kv_format));
    const bool coupled =
        sampling_contract == SamplingContract::PositionCoupledV1;
    const auto flash_nax_override =
        options.path_overrides.find("flash_nax_prefill");
    const bool nax_ready = capabilities.device.nax_available;
    const bool real_model_prefill_eligible =
        config.hidden_size >= 1024 && config.full_attention_layers() > 0 &&
        (affine4_kv
             ? ((config.head_dim == 256 ||
                 (config.head_dim == 128 && config.is_muse_glimmer)) &&
                std::filesystem::is_regular_file(
                    libraries / "omlx_m5_attention_affine4.metallib"))
             : ((config.head_dim == 256 || config.head_dim == 128 ||
                 config.head_dim == 64) &&
                std::filesystem::is_regular_file(
                    libraries / "omlx_m5_attention_nax_prefill.metallib")));
    const bool flash_nax_env_off = [&] {
      const char *v = std::getenv("OMLX_M5_DISABLE_FLASH_NAX_PREFILL");
      if (!v)
        return false;
      const std::string_view sv(v);
      return sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" ||
             sv == "ON";
    }();
    const bool flash_nax_explicit_off =
        flash_nax_env_off ||
        (flash_nax_override != options.path_overrides.end() &&
         (flash_nax_override->second == "0" ||
          flash_nax_override->second == "off" ||
          flash_nax_override->second == "false"));
    const bool flash_nax_explicit_on =
        options.prefill_engine == "flash_nax" ||
        (flash_nax_override != options.path_overrides.end() &&
         !flash_nax_explicit_off);
    const bool enable_flash_nax_prefill =
        !flash_nax_explicit_off &&
        (config.hidden_size >= 1024
             ? (real_model_prefill_eligible &&
                (nax_ready || flash_nax_explicit_on))
             : (!coupled && flash_nax_explicit_on));
    PrefillWorkspaceMode workspace_mode = PrefillWorkspaceMode::Performance;
    if (const auto ws_it = options.path_overrides.find("prefill_workspace_mode");
        ws_it != options.path_overrides.end() && !ws_it->second.empty()) {
      workspace_mode = parse_prefill_workspace_mode(ws_it->second);
    } else if (const char *env_ws =
                   std::getenv("OMLX_M5_PREFILL_WORKSPACE_MODE");
               env_ws != nullptr && *env_ws != '\0') {
      if (const auto parsed = try_parse_prefill_workspace_mode(env_ws)) {
        workspace_mode = *parsed;
      }
    }
    std::uint64_t phys_mem_override_bytes = 0ULL;
    if (const auto pm_it =
            options.path_overrides.find("physical_memory_override_bytes");
        pm_it != options.path_overrides.end()) {
      phys_mem_override_bytes =
          std::strtoull(pm_it->second.c_str(), nullptr, 10);
    }
    const auto primary_ws_rows = resolve_qwen_primary_workspace_rows(
        max_context, false, config.num_experts > 1, workspace_mode,
        qwen_allow_8k_prefill_workspace(config, phys_mem_override_bytes));
    this->primary_ws_rows = primary_ws_rows;
    layers = build_qwen_layer_catalog(
        *artifact, config, max_context, 64,
        ext_engram_artifact ? &*ext_engram_artifact : nullptr);
    {
      std::uint32_t emb_obj = UINT32_MAX;
      std::uint32_t head_obj = UINT32_MAX;
      for (const auto &st : layers.global_stages()) {
        if (st.role == "embedding")
          emb_obj = st.object_id;
        if (st.role == "lm_head")
          head_obj = st.object_id;
      }
      lm_head_tied = (emb_obj != UINT32_MAX && emb_obj == head_obj);
    }
    // Classify trunk linear quantization family and resolve W4A4 safe
    // auto-fallback BEFORE planning prefill workspaces / execution hashes.
    {
      std::size_t mivfp4_count = 0;
      std::size_t mxfp4_count = 0;
      std::size_t oq_affine_count = 0;
      std::size_t bf16_count = 0;
      std::size_t other_count = 0;
      bool saw_down_fwht64 =
          ((artifact->summary().container_flags & kArtifactFlagFwht64) != 0U);
      for (const auto &layer : layers.layers()) {
        for (const auto &st : layer.stages) {
          if (st.kind != LayerStageKind::linear || st.object_id == UINT32_MAX) {
            continue;
          }
          if (st.role == "gdn_a" || st.role == "gdn_b" ||
              st.role == "moe_router" || st.role == "moe_shared_gate") {
            continue;
          }
          const auto &obj = artifact->object(st.object_id);
          if (obj.format == "mivfp4_e2m1_g64_s16_v1" ||
              obj.format == "mivfp4_gauss_g64_s16_v1") {
            ++mivfp4_count;
          } else if (obj.format == "mxfp4_e2m1_g32_e8m0_v1") {
            ++mxfp4_count;
          } else if (obj.format.starts_with("oq_affine_")) {
            ++oq_affine_count;
          } else if (obj.format == "direct_bf16_v1" ||
                     obj.format == "direct_f16_v1") {
            ++bf16_count;
          } else {
            ++other_count;
          }
          if (st.role == "mlp_down" || st.role == "moe_expert_down") {
            if (obj.has_fwht64()) {
              saw_down_fwht64 = true;
            }
          }
        }
      }
      if (mivfp4_count > 0 && oq_affine_count == 0 && mxfp4_count == 0 &&
          bf16_count == 0 && other_count == 0) {
        model_quant_format = "mivfp4";
      } else if (mivfp4_count > 0 && oq_affine_count > 0 && mxfp4_count == 0 &&
                 other_count == 0) {
        model_quant_format = "mivfp4e";
      } else if (mivfp4_count > 0 && oq_affine_count == 0 && mxfp4_count == 0 &&
                 other_count == 0) {
        model_quant_format = "mivfp4";
      } else if (mxfp4_count > 0 && mivfp4_count == 0 && oq_affine_count == 0 &&
                 bf16_count == 0 && other_count == 0) {
        model_quant_format = "mxfp4";
      } else if (oq_affine_count > 0 && mivfp4_count == 0 && mxfp4_count == 0 &&
                 other_count == 0) {
        model_quant_format = "oq_affine";
      } else if (bf16_count > 0 && mivfp4_count == 0 && mxfp4_count == 0 &&
                 oq_affine_count == 0 && other_count == 0) {
        model_quant_format = "bf16";
      } else if (mivfp4_count > 0 || mxfp4_count > 0 || oq_affine_count > 0 ||
                 bf16_count > 0 || other_count > 0) {
        model_quant_format = "mixed";
      } else {
        model_quant_format.clear();
      }

      const bool has_quantized_trunk =
          (mivfp4_count > 0 || mxfp4_count > 0 || oq_affine_count > 0);
      const bool nax_hw_eligible = capabilities.device.nax_available;
      const bool w4a8_disabled_env = [] {
        const char *env = std::getenv("OMLX_M5_DISABLE_W4A8_NAX");
        return env != nullptr && std::string_view(env) == "1";
      }();
      const bool w4a4_disabled_env = [] {
        const char *env = std::getenv("OMLX_M5_DISABLE_W4A4_NAX");
        return env != nullptr && std::string_view(env) == "1";
      }();
      const bool allow_no_fwht64 = [] {
        const char *v = std::getenv("OMLX_M5_W4A4_ALLOW_NO_FWHT64");
        return v != nullptr && std::string_view(v) == "1";
      }();
      const bool w4a8_runtime_ok =
          nax_hw_eligible && !w4a8_disabled_env &&
          std::filesystem::is_regular_file(libraries /
                                           "omlx_m5_w4a8_nax.metallib");
      const bool w4a4_runtime_ok =
          nax_hw_eligible && !w4a4_disabled_env &&
          std::filesystem::is_regular_file(libraries /
                                           "omlx_m5_w4a4_nax.metallib");

      effective_linear_mode = options.prefill_linear_mode;
      prefill_linear_fallback = false;
      prefill_linear_fallback_reason.clear();
      if (options.prefill_linear_mode == PrefillLinearMode::Auto) {
        effective_linear_mode = (mivfp4_count > 0 && w4a8_runtime_ok)
                                    ? PrefillLinearMode::W4A8
                                    : PrefillLinearMode::BFloat16;
      } else if (options.prefill_linear_mode == PrefillLinearMode::W4A4) {
        if (model_quant_format != "mxfp4") {
          effective_linear_mode = (has_quantized_trunk && w4a8_runtime_ok)
                                      ? PrefillLinearMode::W4A8
                                      : PrefillLinearMode::BFloat16;
          prefill_linear_fallback = true;
          prefill_linear_fallback_reason = "requires_mxfp4_model";
        } else if (!saw_down_fwht64 && !allow_no_fwht64) {
          effective_linear_mode = w4a8_runtime_ok
                                      ? PrefillLinearMode::W4A8
                                      : PrefillLinearMode::BFloat16;
          prefill_linear_fallback = true;
          prefill_linear_fallback_reason = "requires_mxfp4_v2_fwht64";
        } else if (!w4a4_runtime_ok) {
          effective_linear_mode = w4a8_runtime_ok
                                      ? PrefillLinearMode::W4A8
                                      : PrefillLinearMode::BFloat16;
          prefill_linear_fallback = true;
          prefill_linear_fallback_reason = "nax_unavailable";
        }
      }
    }
    std::optional<LoadedLoraAdapter> loaded_lora;
    std::uint64_t est_lora_bytes = 0;
    if (!options.lora_adapter.empty()) {
      loaded_lora = load_lora_adapter_for_qwen(options.lora_adapter, config,
                                               lm_head_tied);
      align_lora_adapter_to_artifact(*loaded_lora, artifact->path(),
                                     artifact->summary(), config);
      if (shared_head_enabled) {
        for (const auto &u : loaded_lora->updates) {
          if (u.target.is_global && u.target.role == "lm_head") {
            throw std::invalid_argument(
                "batch_projection_prototype=on does not support lm_head LoRA "
                "adaptation");
          }
        }
      }
      est_lora_bytes = detail::lora_rt::estimate_lora_gpu_bytes(
          *loaded_lora, effective_lora_mode, primary_ws_rows,
          std::uint32_t(options.max_concurrency));
    }
    const bool w4a4_keep_qk_a8 = []() {
      const char *v = std::getenv("OMLX_M5_W4A4_KEEP_QK_A8");
      if (!v)
        return true;
      const std::string_view sv(v);
      return !(sv == "0" || sv == "false" || sv == "FALSE" || sv == "off" ||
               sv == "OFF");
    }();
    const bool enable_w4a4_ws =
        (effective_linear_mode == PrefillLinearMode::W4A4);
    const bool enable_w4a8_ws =
        (effective_linear_mode == PrefillLinearMode::W4A8 ||
         (enable_w4a4_ws && w4a4_keep_qk_a8));
    kv_accel_config = load_options_kv_accel_config(options);
    rope_scaling_config = load_options_rope_scaling_config(options);
    const bool has_nvme_budget = [&]() {
      if (!options.kvmem_volumes.empty()) {
        for (const auto &v : options.kvmem_volumes) {
          if (v.enabled && v.disk_gb > 0.0) {
            return true;
          }
        }
        return false;
      }
      return kv_accel_config.kvmem_disk_gb > 0.0;
    }();
    const bool mount_nvme_tier =
        (kv_accel_uses_kvmem(kv_accel_config.mode) ||
         options.prefix_cache_nvme_spill) &&
        has_nvme_budget;
    this->max_context_tokens = max_context;
    const auto prelim_adapter = create_kv_architecture_adapter(config);
    const auto prelim_kv_res = prelim_adapter->resolve(KvAccelSupportQuery{
        .config = kv_accel_config,
        .kv_dtype = slot_kv_dtype,
        .max_context = max_context,
        .page_tokens = 64u,
        .memory_budget_bytes = options.memory_budget_bytes,
        .paged_latent_kernel_ready = true,
        .nvme_tier_ready = mount_nvme_tier,
        .speculative_dflash2 = speculative,
        .speculative_mtp = mtp_enabled,
    });

    const std::uint32_t logical_kv_pages = (max_context + 63u) / 64u;
    const std::uint64_t kv_page_b =
        config.full_attention_layers() > 0
            ? kv_page_bytes(kv_format, 64u,
                            std::uint32_t(config.num_key_value_heads),
                            std::uint32_t(config.head_dim))
            : 0ULL;
    const std::uint64_t kv_projs =
        2ULL * std::uint64_t(config.full_attention_layers());
    const std::uint64_t per_page_all_layers = kv_page_b * kv_projs;
    this->kv_per_page_all_layers_bytes = per_page_all_layers;

    std::uint64_t override_kv_tok = 0;
    if (const auto kv_it = options.path_overrides.find("kv_pool_tokens");
        kv_it != options.path_overrides.end()) {
      override_kv_tok = std::strtoull(kv_it->second.c_str(), nullptr, 10);
    } else if (const char *env_kv = std::getenv("OMLX_M5_KV_POOL_TOKENS")) {
      override_kv_tok = std::strtoull(env_kv, nullptr, 10);
    }
    std::uint32_t eff_cfg_chunk_rows = primary_ws_rows;
    if (const auto sz_it = options.path_overrides.find("prefill_chunk_size");
        sz_it != options.path_overrides.end()) {
      const auto v = std::strtoull(sz_it->second.c_str(), nullptr, 10);
      if (v >= 64 && v <= 8192) {
        eff_cfg_chunk_rows = std::min<std::uint32_t>(
            eff_cfg_chunk_rows, std::uint32_t(v));
      }
    }

    const std::uint64_t plane_hw_limit_bytes = std::min<std::uint64_t>(
        context.capabilities().max_buffer_length, 8ULL << 30);
    const std::uint64_t max_plane_pages =
        (kv_page_b > 0ULL) ? (plane_hw_limit_bytes / kv_page_b)
                           : std::uint64_t(UINT32_MAX - 1);

    std::uint32_t planned_kv_pool_pages = 0u;
    bool decoupled_kv_pool = false;
    if (prelim_kv_res.p1_actkv_enabled) {
      if (override_kv_tok > 0ULL) {
        const std::uint32_t req_pages = std::max<std::uint32_t>(
            8u, std::uint32_t((override_kv_tok + 63ULL) / 64ULL));
        if (req_pages < logical_kv_pages) {
          planned_kv_pool_pages = req_pages;
          decoupled_kv_pool = true;
        }
      } else if (max_plane_pages >= 16ULL &&
                 std::uint64_t(logical_kv_pages + 1u) > max_plane_pages) {
        planned_kv_pool_pages = std::uint32_t(
            std::min<std::uint64_t>(max_plane_pages, logical_kv_pages - 1u));
        decoupled_kv_pool = true;
      }
    }
    this->allow_decoupled_kv_pool = decoupled_kv_pool;

    const bool enable_minf_ws =
        (options.prefill_attention_mode == PrefillAttentionMode::Sage2 &&
         options.prefill_sparse_minference &&
         config.full_attention_layers() > 0 && config.head_dim == 256);
    auto memory = plan_qwen_forward_memory(
        config, max_context,
        std::uint32_t(draft_config.target_layer_ids.size()), false,
        any_speculative, enable_attention_split, coupled, coupled, false, 0u,
        primary_ws_rows, affine4_kv,
        decoupled_kv_pool ? planned_kv_pool_pages : 0u,
        enable_flash_nax_prefill, enable_w4a8_ws, enable_minf_ws, false,
        enable_w4a4_ws, decoupled_kv_pool);
    std::uint64_t per_slot_extra_ws = 0;
    std::uint64_t per_slot_extra_state = 0;
    std::uint64_t mtp_ws_per_slot = 0;
    std::uint64_t mtp_state_per_slot = 0;
    std::uint64_t mtp_verify_ws_per_slot = 0;
    std::uint64_t companion_weights = 0;
    const std::uint64_t vision_weight_est_bytes =
        (config.has_vision() && has_vision_weights(*artifact))
            ? estimate_vision_weight_bytes(*artifact)
            : 0ULL;
    bool mtp_decouple = false;
    std::uint32_t planned_mtp_kv_pages = 0u;
    if (speculative) {
      auto draft_memory = plan_dflash_forward_memory(draft_config, max_context);
      per_slot_extra_ws += draft_memory.workspace_bytes;
      memory.largest_buffer_bytes = std::max(memory.largest_buffer_bytes,
                                             draft_memory.largest_buffer_bytes);
      companion_weights = draft_materialization->resident_bytes;
      if (enable_gpu_verify) {
        const auto verify_bytes = target_gpu_verify_workspace_bytes(
            std::uint32_t(config.vocab_size), sampling_contract);
        per_slot_extra_ws += verify_bytes;
        memory.largest_buffer_bytes =
            std::max(memory.largest_buffer_bytes, verify_bytes);
      }
      per_slot_extra_ws +=
          (2ULL * draft_config.vocabulary_size + draft_config.hidden_size) *
          draft_config.selector_rank * 4;
    } else if (mtp_enabled) {
      const std::uint64_t mtp_page_b = kv_page_bytes(
          mtp_kv_format, 64u, std::uint32_t(config.num_key_value_heads),
          std::uint32_t(config.head_dim));
      const std::uint64_t full_mtp_slab_bytes =
          std::uint64_t(logical_kv_pages) * mtp_page_b;
      mtp_decouple =
          decoupled_kv_pool || (full_mtp_slab_bytes > (1536ULL << 20));
      if (mtp_decouple) {
        const std::uint32_t mtp_base_pages =
            (decoupled_kv_pool && planned_kv_pool_pages > 0u)
                ? std::max<std::uint32_t>(planned_kv_pool_pages, 8u)
                : std::max<std::uint32_t>(
                      256u,
                      (prelim_kv_res.resolved_budget_tokens +
                       prelim_kv_res.resolved_reserve_tokens + 63u) /
                              64u +
                          32u);
        const std::uint64_t max_mtp_2gib_pages =
            mtp_page_b > 0ULL
                ? std::min<std::uint64_t>(
                      context.capabilities().max_buffer_length,
                      1536ULL << 20) /
                      mtp_page_b
                : UINT64_MAX;
        planned_mtp_kv_pages = std::uint32_t(std::min<std::uint64_t>(
            {std::uint64_t(logical_kv_pages), std::uint64_t(mtp_base_pages),
             std::max<std::uint64_t>(16ULL, max_mtp_2gib_pages)}));
        if (planned_mtp_kv_pages >= logical_kv_pages) {
          mtp_decouple = false;
          planned_mtp_kv_pages = 0u;
        }
      }
      try {
        auto mtp_memory = plan_mtp_forward_memory(
            config, max_context, mtp_affine4_kv, planned_mtp_kv_pages,
            mtp_decouple);
        mtp_ws_per_slot = mtp_memory.workspace_bytes;
        mtp_state_per_slot = mtp_memory.state_bytes;
        per_slot_extra_ws += mtp_ws_per_slot;
        per_slot_extra_state += mtp_state_per_slot;
        memory.largest_buffer_bytes = std::max(
            memory.largest_buffer_bytes, mtp_memory.largest_buffer_bytes);
        if (ext_mtp_materialization.has_value()) {
          companion_weights = ext_mtp_materialization->resident_bytes;
        }
        if (enable_gpu_verify) {
          mtp_verify_ws_per_slot = target_gpu_verify_workspace_bytes(
              std::uint32_t(config.vocab_size), sampling_contract);
          per_slot_extra_ws += mtp_verify_ws_per_slot;
          memory.largest_buffer_bytes =
              std::max(memory.largest_buffer_bytes, mtp_verify_ws_per_slot);
        }
      } catch (const std::overflow_error &) {
        mtp_enabled = false;
        slot_mtp_enabled = false;
        any_speculative = speculative || pld_needs_verifier;
        mtp_decouple = false;
        planned_mtp_kv_pages = 0u;
        load_fallback_reason = "mtp_disabled_buffer_limit";
      }
    } else if (pld_needs_verifier && enable_gpu_verify) {
      const auto verify_bytes = target_gpu_verify_workspace_bytes(
          std::uint32_t(config.vocab_size), sampling_contract);
      per_slot_extra_ws += verify_bytes;
      memory.largest_buffer_bytes =
          std::max(memory.largest_buffer_bytes, verify_bytes);
    }
    this->mtp_decoupled_kv_pool = mtp_decouple;
    std::vector<ModelComponent> main_components{ModelComponent::text};
    if (mtp_enabled && !ext_mtp_path.has_value()) {
      main_components.push_back(ModelComponent::mtp);
    }
    const std::uint64_t live_wired_limit =
        query_live_metal_wired_limit_bytes();
    const std::uint64_t rec_ws_bytes =
        (live_wired_limit > 0ULL)
            ? live_wired_limit
            : context.capabilities().recommended_working_set_bytes;
    const std::uint64_t initial_alloc_bytes = context.current_allocated_bytes();
    // options.memory_budget_bytes is a per-model allocation budget (passed by
    // MultiModelHost as the remaining host UMA budget after already-loaded
    // models, or by the user as per-model memory_budget_gb). Convert it to a
    // total device working-set ceiling for qwen_load_budget() so already-loaded
    // in-process peers on the same MTLDevice are not subtracted twice.
    const std::uint64_t device_headroom_bytes =
        rec_ws_bytes > initial_alloc_bytes
            ? (rec_ws_bytes - initial_alloc_bytes)
            : 0ULL;
    const std::uint64_t uma_non_pinned_bytes = [&]() noexcept -> std::uint64_t {
      if (uma_arbiter == nullptr) {
        return UINT64_MAX;
      }
      const auto snap = uma_arbiter->snapshot();
      const std::uint64_t non_pinned =
          (snap.effective_budget_bytes > snap.pinned_bytes)
              ? (snap.effective_budget_bytes - snap.pinned_bytes)
              : 0ULL;
      if (snap.host_guard_enabled) {
        if (snap.pressure_level == UmaPressureLevel::Hard ||
            snap.pressure_level == UmaPressureLevel::Emergency) {
          return 0ULL;
        }
        return std::min<std::uint64_t>(non_pinned,
                                       snap.host_free_headroom_bytes);
      }
      return non_pinned;
    }();
    const std::uint64_t effective_opt_budget_bytes =
        options.memory_budget_bytes > 0ULL
            ? (options.uma_arbiter != nullptr
                   ? std::min<std::uint64_t>(options.memory_budget_bytes,
                                             uma_non_pinned_bytes)
                   : options.memory_budget_bytes)
            : (options.uma_arbiter != nullptr ? uma_non_pinned_bytes : 0ULL);
    const std::uint64_t per_model_budget_bytes =
        (effective_opt_budget_bytes > 0ULL || options.uma_arbiter != nullptr)
            ? std::min<std::uint64_t>(device_headroom_bytes,
                                      effective_opt_budget_bytes)
            : device_headroom_bytes;
    const std::uint64_t effective_ws_limit =
        ((effective_opt_budget_bytes > 0ULL ||
          options.uma_arbiter != nullptr) &&
         initial_alloc_bytes <= std::numeric_limits<std::uint64_t>::max() -
                                    effective_opt_budget_bytes)
            ? std::min<std::uint64_t>(rec_ws_bytes,
                                      initial_alloc_bytes +
                                          effective_opt_budget_bytes)
            : rec_ws_bytes;
    this->effective_ws_limit_bytes = effective_ws_limit;

    auto append_qwen4_hc_and_batch_workspaces =
        [&](QwenForwardMemoryPlan &plan_mem) {
          if (slot_batch_enabled && coupled) {
            const auto slots = std::uint64_t(options.max_concurrency),
                       vocab = std::uint64_t(config.vocab_size),
                       hidden = std::uint64_t(config.hidden_size);
            plan_mem.workspace_bytes +=
                slots * vocab * 2 + slots * (8 + 64 * 8 + 64 * 16);
            if (shared_head_enabled) {
              const auto rows = slots * 8;
              plan_mem.workspace_bytes +=
                  rows * (hidden + vocab) * 2 + rows * (hidden / 32) * 4 + 4;
              plan_mem.largest_buffer_bytes =
                  std::max(plan_mem.largest_buffer_bytes, rows * vocab * 2);
            }
          }
          if (config.is_qwen4_exp) {
            const std::uint64_t hc_w =
                std::uint64_t(config.hidden_size) *
                std::uint64_t(std::max<std::int32_t>(1, config.hc_count));
            // 4-stream HC FWHT scratch (24 * 4*H * 2) + sync slot buffer.
            plan_mem.workspace_bytes += 24ULL * hc_w * 2ULL + 128ULL * 64ULL;
            if (options.max_concurrency >= 2 && mtp_enabled) {
              // slot0_mtp_trunk_backup (1024 * 4*H * 2 = 20 MiB) + MtpForward
              // packed 4-stream HC pb_* workspace buffers.
              const std::uint64_t trunk_backup_b =
                  std::uint64_t(MtpForward::kMaxFoldTokens) * hc_w * 2ULL;
              const std::uint64_t pb_hc_b =
                  5ULL * 40ULL * hc_w * 2ULL +
                  8ULL * hc_w * 2ULL +
                  8ULL * std::uint64_t(config.vocab_size) * 2ULL;
              plan_mem.workspace_bytes += trunk_backup_b + pb_hc_b;
              plan_mem.largest_buffer_bytes =
                  std::max(plan_mem.largest_buffer_bytes, trunk_backup_b);
            }
          }
        };

    if (options.max_concurrency > 1) {
      // Secondary slots share slot[0]'s prefill workspace AND slot[0]'s
      // physical KV slabs (allocating small private scratch + 36L GDN state).
      const auto secondary = plan_qwen_forward_memory(
          config, max_context,
          std::uint32_t(draft_config.target_layer_ids.size()), false,
          any_speculative, enable_attention_split, coupled, coupled, false, 0u,
          secondary_ws_rows, affine4_kv, decoupled_kv_pool ? planned_kv_pool_pages : 0u,
          enable_flash_nax_prefill, false, false, false, false,
          decoupled_kv_pool);
      const auto extra_count = std::uint64_t(options.max_concurrency - 1);
      memory.workspace_bytes +=
          per_slot_extra_ws +
          extra_count * (secondary.workspace_bytes + per_slot_extra_ws);
      const std::uint32_t sec_kv_pages =
          decoupled_kv_pool ? planned_kv_pool_pages : (logical_kv_pages + 1u);
      const std::uint64_t secondary_kv_slabs =
          std::uint64_t(sec_kv_pages) * per_page_all_layers;
      const std::uint64_t secondary_state_only =
          secondary.state_bytes >= secondary_kv_slabs
              ? (secondary.state_bytes - secondary_kv_slabs)
              : 0ULL;
      memory.state_bytes +=
          per_slot_extra_state +
          extra_count * (secondary_state_only + per_slot_extra_state);
    } else {
      memory.workspace_bytes += per_slot_extra_ws;
      memory.state_bytes += per_slot_extra_state;
    }
    append_qwen4_hc_and_batch_workspaces(memory);

    std::size_t peer_model_count = 0U;
    if (options.uma_arbiter != nullptr) {
      peer_model_count = std::max<std::size_t>(
          peer_model_count, options.uma_arbiter->registered_client_count());
    }
    if (options.gpu_arbiter != nullptr) {
      peer_model_count = std::max<std::size_t>(
          peer_model_count, options.gpu_arbiter->registered_model_count());
    }
    if (const auto pmc_it = options.path_overrides.find("peer_model_count");
        pmc_it != options.path_overrides.end()) {
      peer_model_count = std::max<std::size_t>(
          peer_model_count,
          std::size_t(std::strtoull(pmc_it->second.c_str(), nullptr, 10)));
    }
    const std::uint64_t prefix_floor_bytes =
        std::min<std::uint64_t>(prefix_budget(options), 2ULL << 30);
    const std::uint64_t ple_runtime_overhead_bytes =
        memory.buffer_bytes() + companion_weights + vision_weight_est_bytes +
        est_lora_bytes + prefix_floor_bytes +
        std::uint64_t(options.max_concurrency) *
            QwenLoadBudget{}.runtime_reserve_bytes;
    double ple_hwm_ratio = 0.90;
    if (uma_arbiter != nullptr) {
      const auto ple_snap = uma_arbiter->snapshot();
      if (ple_snap.host_guard_enabled) {
        ple_hwm_ratio = uma_guard_tier_soft_ratio(ple_snap.tier);
      }
    }
    const std::uint64_t effective_ple_uma_budget = [&]() noexcept {
      if (phys_mem_override_bytes > 0ULL) {
        if (effective_opt_budget_bytes > 0ULL || options.uma_arbiter != nullptr) {
          return effective_opt_budget_bytes;
        }
        return compute_default_uma_memory_budget_bytes(phys_mem_override_bytes);
      }
      if (uma_arbiter != nullptr) {
        const auto ple_snap = uma_arbiter->snapshot();
        const std::uint64_t headroom = ple_snap.free_headroom_bytes;
        if (per_model_budget_bytes > 0ULL) {
          return std::min<std::uint64_t>(per_model_budget_bytes, headroom);
        }
        return headroom;
      }
      return per_model_budget_bytes;
    }();

    if (!options.cached_states.empty() && options.cached_states != "exact" &&
        options.cached_states != "int8") {
      throw std::invalid_argument("cached_states must be exact or int8");
    }
    std::string effective_ple_residency = options.ple_residency;
    auto planned_weights = plan_model_materialization(
        *artifact, context,
        {.components = main_components,
         .require_verified_payload = false,
         .ple_residency = effective_ple_residency,
         .memory_budget_bytes = effective_ple_uma_budget,
         .physical_memory_override_bytes = phys_mem_override_bytes,
         .runtime_overhead_bytes = ple_runtime_overhead_bytes,
         .max_concurrency = std::uint32_t(options.max_concurrency),
         .max_context = max_context,
         .peer_model_count = peer_model_count,
         .high_watermark_ratio = ple_hwm_ratio});
    if (effective_ple_residency == "auto") {
      bool any_ple_selected = false;
      bool any_ple_in_artifact = false;
      for (const auto &obj : artifact->objects()) {
        if (classify_model_component(obj.name) == ModelComponent::ple_ngram) {
          any_ple_in_artifact = true;
          if (std::ranges::find(planned_weights.object_ids, obj.id) !=
              planned_weights.object_ids.end()) {
            any_ple_selected = true;
          }
          break;
        }
      }
      if (any_ple_in_artifact) {
        effective_ple_residency = any_ple_selected ? "resident" : "mmap";
      } else if (ext_engram_materialization.has_value()) {
        std::uint64_t physical = phys_mem_override_bytes;
        if (physical == 0) {
#if defined(__APPLE__)
          std::size_t size = sizeof(physical);
          ::sysctlbyname("hw.memsize", &physical, &size, nullptr, 0);
#endif
        }
        const std::uint64_t base_plus_overhead =
            (ple_runtime_overhead_bytes <=
             std::numeric_limits<std::uint64_t>::max() -
                 planned_weights.resident_bytes)
                ? (planned_weights.resident_bytes + ple_runtime_overhead_bytes)
                : std::numeric_limits<std::uint64_t>::max();
        const bool select_ext_ple = resolve_auto_ple_residency({
            .physical_memory_bytes = physical,
            .available_uma_budget_bytes = effective_ple_uma_budget,
            .base_model_and_runtime_bytes = base_plus_overhead,
            .ple_table_bytes = ext_engram_materialization->resident_bytes,
            .max_concurrency = std::uint32_t(options.max_concurrency),
            .max_context = max_context,
            .peer_model_count = peer_model_count,
            .high_watermark_ratio = ple_hwm_ratio,
        });
        effective_ple_residency = select_ext_ple ? "resident" : "mmap";
      }
    }

    std::uint64_t ext_engram_resident_bytes =
        (ext_engram_materialization.has_value() &&
         effective_ple_residency == "resident")
            ? ext_engram_materialization->resident_bytes
            : 0ULL;
    auto base_budget = qwen_load_budget(
        planned_weights.resident_bytes + ext_engram_resident_bytes +
            companion_weights + vision_weight_est_bytes + est_lora_bytes,
        memory, effective_ws_limit, context.current_allocated_bytes());
    std::uint64_t base_required_bytes =
        base_budget.required_bytes +
        std::uint64_t(options.max_concurrency - 1) *
            base_budget.runtime_reserve_bytes;
    if (options.ple_residency == "auto" &&
        effective_ple_residency == "resident" &&
        base_required_bytes > base_budget.available_bytes) {
      if (ext_engram_resident_bytes > 0ULL) {
        effective_ple_residency = "mmap";
        ext_engram_resident_bytes = 0ULL;
        base_budget = qwen_load_budget(
            planned_weights.resident_bytes + companion_weights +
                vision_weight_est_bytes + est_lora_bytes,
            memory, effective_ws_limit, context.current_allocated_bytes());
        base_required_bytes =
            base_budget.required_bytes +
            std::uint64_t(options.max_concurrency - 1) *
                base_budget.runtime_reserve_bytes;
      } else {
        auto mmap_weights = plan_model_materialization(
            *artifact, context,
            {.components = main_components,
             .require_verified_payload = false,
             .ple_residency = "mmap",
             .memory_budget_bytes = per_model_budget_bytes});
        if (mmap_weights.resident_bytes < planned_weights.resident_bytes) {
          effective_ple_residency = "mmap";
          planned_weights = std::move(mmap_weights);
          base_budget = qwen_load_budget(
              planned_weights.resident_bytes + companion_weights +
                  vision_weight_est_bytes + est_lora_bytes,
              memory, effective_ws_limit, context.current_allocated_bytes());
          base_required_bytes =
              base_budget.required_bytes +
              std::uint64_t(options.max_concurrency - 1) *
                  base_budget.runtime_reserve_bytes;
        }
      }
    }

    auto compute_uma_avail_bytes = [&]() noexcept -> std::uint64_t {
      if (uma_arbiter == nullptr) {
        return base_budget.available_bytes;
      }
      return std::min<std::uint64_t>(base_budget.available_bytes,
                                     uma_arbiter->snapshot().free_headroom_bytes);
    };

    // Only decouple KvPagePool when UmaMemoryArbiter / memory_budget_bytes
    // genuinely cannot fit full logical_kv_pages (or override_kv_tok / 8 GiB
    // single-plane limit already requested decoupling).
    if (!decoupled_kv_pool && override_kv_tok == 0ULL &&
        prelim_kv_res.p1_actkv_enabled && logical_kv_pages > 8u &&
        base_required_bytes > compute_uma_avail_bytes()) {
      const std::uint32_t budget_p =
          (prelim_kv_res.resolved_budget_tokens + 63u) / 64u;
      const std::uint32_t reserve_p =
          (prelim_kv_res.resolved_reserve_tokens + 63u) / 64u;
      const std::uint32_t chunk_p = (eff_cfg_chunk_rows + 63u) / 64u;
      const std::uint32_t per_slot_stream =
          std::max<std::uint32_t>(16u, budget_p + reserve_p + chunk_p + 16u);
      std::uint64_t min_stream_p =
          std::uint64_t(options.max_concurrency) *
              std::uint64_t(per_slot_stream) +
          16ULL;
      if (max_plane_pages >= 8ULL) {
        min_stream_p = std::min<std::uint64_t>(min_stream_p, max_plane_pages);
      }
      if (min_stream_p < std::uint64_t(logical_kv_pages)) {
        planned_kv_pool_pages = std::uint32_t(min_stream_p);
        decoupled_kv_pool = true;
        this->allow_decoupled_kv_pool = true;
        memory = plan_qwen_forward_memory(
            config, max_context,
            std::uint32_t(draft_config.target_layer_ids.size()), false,
            any_speculative, enable_attention_split, coupled, coupled, false, 0u,
            primary_ws_rows, affine4_kv, planned_kv_pool_pages,
            enable_flash_nax_prefill, enable_w4a8_ws, enable_minf_ws, false,
            enable_w4a4_ws, true);
        if (options.max_concurrency > 1) {
          const auto secondary = plan_qwen_forward_memory(
              config, max_context,
              std::uint32_t(draft_config.target_layer_ids.size()), false,
              any_speculative, enable_attention_split, coupled, coupled, false,
              0u, secondary_ws_rows, affine4_kv, planned_kv_pool_pages,
              enable_flash_nax_prefill, false, false, false, false, true);
          const auto extra_count = std::uint64_t(options.max_concurrency - 1);
          memory.workspace_bytes +=
              per_slot_extra_ws +
              extra_count * (secondary.workspace_bytes + per_slot_extra_ws);
          const std::uint64_t secondary_kv_slabs =
              std::uint64_t(planned_kv_pool_pages) * per_page_all_layers;
          const std::uint64_t secondary_state_only =
              secondary.state_bytes >= secondary_kv_slabs
                  ? (secondary.state_bytes - secondary_kv_slabs)
                  : 0ULL;
          memory.state_bytes +=
              per_slot_extra_state +
              extra_count * (secondary_state_only + per_slot_extra_state);
        } else {
          memory.workspace_bytes += per_slot_extra_ws;
          memory.state_bytes += per_slot_extra_state;
        }
        append_qwen4_hc_and_batch_workspaces(memory);
        base_budget = qwen_load_budget(
            planned_weights.resident_bytes + ext_engram_resident_bytes +
                companion_weights + vision_weight_est_bytes + est_lora_bytes,
            memory, effective_ws_limit, context.current_allocated_bytes());
        base_required_bytes =
            base_budget.required_bytes +
            std::uint64_t(options.max_concurrency - 1) *
                base_budget.runtime_reserve_bytes;
      }
    }

    const std::uint64_t uma_avail_bytes = compute_uma_avail_bytes();
    const std::uint64_t rem_uma_headroom =
        (uma_avail_bytes > base_required_bytes)
            ? (uma_avail_bytes - base_required_bytes)
            : 0ULL;

    std::uint32_t shared_kv_pages = 0u;
    if (decoupled_kv_pool) {
      shared_kv_pages = planned_kv_pool_pages;
      if (override_kv_tok == 0ULL && per_page_all_layers > 0ULL &&
          logical_kv_pages > planned_kv_pool_pages + 1u) {
        const std::uint64_t ws_cap_pages =
            ((rem_uma_headroom * 3ULL) / 5ULL) / per_page_all_layers;
        const std::uint64_t max_decoupled_extra =
            std::uint64_t(logical_kv_pages - 1u - planned_kv_pool_pages);
        const std::uint64_t extra_pages =
            std::min<std::uint64_t>(ws_cap_pages, max_decoupled_extra);
        if (extra_pages > 0ULL) {
          shared_kv_pages = std::uint32_t(
              std::min<std::uint64_t>(
                  std::uint64_t(planned_kv_pool_pages) + extra_pages,
                  std::uint64_t(logical_kv_pages - 1u)));
        }
      }
      if (kv_page_b > 0ULL && max_plane_pages >= 8ULL) {
        shared_kv_pages = std::min<std::uint32_t>(
            shared_kv_pages, std::uint32_t(max_plane_pages));
      }
      if (shared_kv_pages > planned_kv_pool_pages &&
          per_page_all_layers > 0ULL) {
        memory.state_bytes +=
            std::uint64_t(shared_kv_pages - planned_kv_pool_pages) *
            per_page_all_layers;
        memory.largest_buffer_bytes = std::max(
            memory.largest_buffer_bytes,
            std::uint64_t(shared_kv_pages) * kv_page_b);
      }
    } else {
      const std::uint64_t cache_budget = prefix_budget(options);
      if (override_kv_tok > 0) {
        shared_kv_pages = std::max<std::uint32_t>(
            logical_kv_pages + 1u,
            std::uint32_t((override_kv_tok + 63ULL) / 64ULL));
      } else {
        const std::uint64_t ws_cap_pages =
            (per_page_all_layers > 0ULL)
                ? (((rem_uma_headroom * 3ULL) / 5ULL) / per_page_all_layers)
                : 0ULL;
        if (const auto init_it = options.path_overrides.find("initial_cache_blocks");
            init_it != options.path_overrides.end()) {
          const auto init_blocks =
              std::strtoull(init_it->second.c_str(), nullptr, 10);
          if (init_blocks > 0) {
            const std::uint64_t desired_init =
                std::uint64_t(logical_kv_pages) + 1ULL + init_blocks;
            shared_kv_pages = std::max<std::uint32_t>(
                shared_kv_pages,
                std::uint32_t(std::min<std::uint64_t>(desired_init, UINT32_MAX - 1)));
          }
        }
        if (options.max_concurrency > 1) {
          const auto b_slots = std::uint32_t(options.max_concurrency);
          const std::uint64_t ideal_multi =
              std::uint64_t(logical_kv_pages) * b_slots + b_slots;
          const std::uint64_t floor_multi = std::min<std::uint64_t>(
              ideal_multi,
              std::max<std::uint64_t>(logical_kv_pages + 8ULL * b_slots, 1088ULL));
          const std::uint64_t fit_multi = std::min<std::uint64_t>(
              ideal_multi, std::uint64_t(logical_kv_pages + 1u) + ws_cap_pages);
          shared_kv_pages = std::max<std::uint32_t>(
              shared_kv_pages,
              std::uint32_t(std::min<std::uint64_t>(
                  std::max(floor_multi, fit_multi), UINT32_MAX - 1)));
        }
        // Size physical KvPagePool arena for UMA resident prefix caching even
        // when max_concurrency == 1 (zero extra overhead when prefix_cache_bytes == 0).
        if (cache_budget > 0 && per_page_all_layers > 0ULL) {
          const std::uint64_t budget_pages = cache_budget / per_page_all_layers;
          const std::uint64_t elastic_pool_pages =
              !strict_prefix_cap
                  ? std::min<std::uint64_t>(
                        ws_cap_pages / 2ULL,
                        (16ULL << 30) / per_page_all_layers)
                  : 0ULL;
          const std::uint64_t extra_pages = std::min<std::uint64_t>(
              std::max(budget_pages, elastic_pool_pages), ws_cap_pages);
          if (extra_pages > 0) {
            const std::uint64_t desired =
                std::uint64_t(logical_kv_pages) + 1ULL + extra_pages;
            const std::uint32_t desired_u32 = std::uint32_t(
                std::min<std::uint64_t>(desired, UINT32_MAX - 1));
            shared_kv_pages =
                std::max<std::uint32_t>(shared_kv_pages, desired_u32);
          }
        }
      }
      if (shared_kv_pages > logical_kv_pages + 1u && kv_page_b > 0ULL &&
          max_plane_pages >= logical_kv_pages + 1u) {
        shared_kv_pages = std::min<std::uint32_t>(
            shared_kv_pages, std::uint32_t(max_plane_pages));
      }
      if (shared_kv_pages > logical_kv_pages + 1u && per_page_all_layers > 0ULL) {
        memory.state_bytes +=
            std::uint64_t(shared_kv_pages - (logical_kv_pages + 1u)) *
            per_page_all_layers;
        memory.largest_buffer_bytes = std::max(
            memory.largest_buffer_bytes,
            std::uint64_t(shared_kv_pages) * kv_page_b);
      }
    }
    const std::uint32_t max_shared_kv_pages = shared_kv_pages;
    std::uint32_t initial_shared_kv_pages = shared_kv_pages;
    const bool has_initial_cache_blocks = [&]() {
      const auto it = options.path_overrides.find("initial_cache_blocks");
      return it != options.path_overrides.end() &&
             std::strtoull(it->second.c_str(), nullptr, 10) > 0ULL;
    }();
    const bool dynamic_kv_slab_active =
        !decoupled_kv_pool && override_kv_tok == 0ULL &&
        !has_initial_cache_blocks &&
        !detail::q4_s10_6d_dynamic_kv_slab_disabled() &&
        max_shared_kv_pages > logical_kv_pages + 1U;
    if (dynamic_kv_slab_active) {
      initial_shared_kv_pages = logical_kv_pages + 1U;
    }
    std::uint64_t mtp_shared_extra_bytes = 0ULL;
    if (mtp_enabled && (prefix_cache.enabled() || mtp_decouple)) {
      // Enable CoW shared MTP KV arena for BOTH B=1 (multi-conversation /
      // pinned-prefix retention / decoupled 1M streaming) and B>=2 (cross-slot
      // sharing), strictly clamped to Apple10's 2 GiB single-buffer ICB limit.
      const auto slots = std::uint64_t(options.max_concurrency);
      const std::uint64_t mtp_page_bytes = kv_page_bytes(
          mtp_kv_format, 64U, std::uint32_t(config.num_key_value_heads),
          std::uint32_t(config.head_dim));
      const auto buffer_limit = std::min<std::uint64_t>(
          context.capabilities().max_buffer_length, 2ULL << 30);
      if (mtp_page_bytes > 0ULL) {
        const std::uint64_t max_buf_pages = buffer_limit / mtp_page_bytes;
        if (mtp_decouple) {
          const std::uint64_t baseline_mtp_pages =
              slots * std::uint64_t(planned_mtp_kv_pages);
          std::uint64_t desired_pages = std::max<std::uint64_t>(
              std::uint64_t(planned_mtp_kv_pages), 16ULL);
          if (prefix_cache.enabled()) {
            const std::uint64_t target_added_bytes =
                (shared_kv_pages > planned_kv_pool_pages &&
                 per_page_all_layers > 0ULL)
                    ? std::uint64_t(shared_kv_pages - planned_kv_pool_pages) *
                          per_page_all_layers
                    : 0ULL;
            const std::uint64_t used_before_mtp_extra =
                base_required_bytes + target_added_bytes;
            const std::uint64_t avail_for_mtp =
                base_budget.available_bytes > used_before_mtp_extra
                    ? (base_budget.available_bytes - used_before_mtp_extra)
                    : 0ULL;
            const std::uint64_t max_ws_pages =
                baseline_mtp_pages + avail_for_mtp / (2ULL * mtp_page_bytes);
            const std::uint64_t cache_headroom_pages =
                std::uint64_t(planned_mtp_kv_pages) * (slots + 1ULL) + 32ULL;
            desired_pages = std::max<std::uint64_t>(
                desired_pages,
                std::min<std::uint64_t>({cache_headroom_pages,
                                         std::uint64_t(logical_kv_pages),
                                         max_ws_pages}));
          }
          desired_pages = std::min<std::uint64_t>(
              desired_pages, std::max<std::uint64_t>(16ULL, max_buf_pages));
          if (desired_pages >= 8ULL && desired_pages <= UINT32_MAX - 1) {
            mtp_shared_kv_pages = std::uint32_t(desired_pages);
            if (desired_pages > baseline_mtp_pages) {
              mtp_shared_extra_bytes =
                  2ULL * (desired_pages - baseline_mtp_pages) * mtp_page_bytes;
              memory.state_bytes += mtp_shared_extra_bytes;
            }
            memory.largest_buffer_bytes = std::max(
                memory.largest_buffer_bytes, desired_pages * mtp_page_bytes);
          }
        } else {
          const std::uint64_t logical_pages = std::uint64_t(logical_kv_pages);
          // Module E.2.2 lossless 256K x B>=2 shared MTP arena floor:
          // Never drop to 0 when B * (logical + 1) slightly exceeds max_buf_pages
          // (e.g. 4 * 4097 = 16,388 > 16,384); allocate up to max_buf_pages!
          const std::uint64_t ideal_shared_pages = slots * (logical_pages + 1ULL);
          const std::uint64_t floor_pages = std::min<std::uint64_t>(
              {max_buf_pages, ideal_shared_pages,
               std::max<std::uint64_t>(logical_pages + 8ULL * slots, 1088ULL)});
          const std::uint64_t target_extra_pages =
              (shared_kv_pages > logical_kv_pages + 1u)
                  ? std::uint64_t(shared_kv_pages - (logical_kv_pages + 1u))
                  : 0ULL;
          if (floor_pages >= 8ULL && floor_pages <= max_buf_pages) {
            const std::uint64_t target_added_bytes =
                (shared_kv_pages > logical_kv_pages + 1u &&
                 per_page_all_layers > 0ULL)
                    ? std::uint64_t(shared_kv_pages - (logical_kv_pages + 1u)) *
                          per_page_all_layers
                    : 0ULL;
            const std::uint64_t used_before_mtp_extra =
                base_required_bytes + target_added_bytes;
            const std::uint64_t avail_for_mtp =
                base_budget.available_bytes > used_before_mtp_extra
                    ? (base_budget.available_bytes - used_before_mtp_extra)
                    : 0ULL;
            const std::uint64_t baseline_mtp_pages = slots * logical_pages;
            const std::uint64_t max_ws_pages =
                baseline_mtp_pages + avail_for_mtp / (2ULL * mtp_page_bytes);
            const std::uint64_t desired_pages = std::min<std::uint64_t>(
                {ideal_shared_pages + target_extra_pages, max_buf_pages,
                 std::max(floor_pages, max_ws_pages)});
            if (desired_pages >= floor_pages &&
                desired_pages <= UINT32_MAX - 1) {
              mtp_shared_kv_pages = std::uint32_t(desired_pages);
              if (desired_pages > baseline_mtp_pages) {
                mtp_shared_extra_bytes =
                    2ULL * (desired_pages - baseline_mtp_pages) * mtp_page_bytes;
                memory.state_bytes += mtp_shared_extra_bytes;
              }
              memory.largest_buffer_bytes = std::max(
                  memory.largest_buffer_bytes, desired_pages * mtp_page_bytes);
            }
          }
        }
      }
    }
    if (memory.largest_buffer_bytes > context.capabilities().max_buffer_length)
      throw std::invalid_argument("Qwen planned buffer exceeds device limit");
    auto budget = qwen_load_budget(
        planned_weights.resident_bytes + ext_engram_resident_bytes +
            companion_weights + vision_weight_est_bytes + est_lora_bytes,
        memory, effective_ws_limit, context.current_allocated_bytes());
    budget.required_bytes +=
        std::uint64_t(options.max_concurrency - 1) *
        budget.runtime_reserve_bytes; // per-slot ICB/pipeline parameter room
    budget.fits = budget.required_bytes <= budget.available_bytes;
    const std::uint64_t final_uma_avail = compute_uma_avail_bytes();
    if ((!budget.fits || budget.required_bytes > final_uma_avail) &&
        options.ple_residency == "auto" &&
        effective_ple_residency != "mmap") {
      if (ext_engram_resident_bytes > 0ULL) {
        effective_ple_residency = "mmap";
        ext_engram_resident_bytes = 0ULL;
        budget = qwen_load_budget(
            planned_weights.resident_bytes + companion_weights +
                vision_weight_est_bytes + est_lora_bytes,
            memory, effective_ws_limit, context.current_allocated_bytes());
        budget.required_bytes +=
            std::uint64_t(options.max_concurrency - 1) *
            budget.runtime_reserve_bytes;
        budget.fits = budget.required_bytes <= budget.available_bytes;
      } else {
        auto mmap_weights = plan_model_materialization(
            *artifact, context,
            {.components = main_components,
             .require_verified_payload = false,
             .ple_residency = "mmap",
             .memory_budget_bytes = per_model_budget_bytes});
        if (mmap_weights.resident_bytes < planned_weights.resident_bytes) {
          effective_ple_residency = "mmap";
          planned_weights = std::move(mmap_weights);
          budget = qwen_load_budget(
              planned_weights.resident_bytes + companion_weights +
                  vision_weight_est_bytes + est_lora_bytes,
              memory, effective_ws_limit, context.current_allocated_bytes());
          budget.required_bytes +=
              std::uint64_t(options.max_concurrency - 1) *
              budget.runtime_reserve_bytes;
          budget.fits = budget.required_bytes <= budget.available_bytes;
        }
      }
    }
    if (!budget.fits && mtp_enabled) {
      // Graceful 1M / tight-UMA degradation: drop optional MTP speculative head
      // and fall back cleanly to AR rather than aborting model load.
      const auto slots = std::uint64_t(options.max_concurrency);
      const std::uint64_t drop_ws =
          slots * (mtp_ws_per_slot + mtp_verify_ws_per_slot);
      const std::uint64_t drop_state =
          slots * mtp_state_per_slot + mtp_shared_extra_bytes;
      memory.workspace_bytes = memory.workspace_bytes > drop_ws
                                   ? (memory.workspace_bytes - drop_ws)
                                   : 0ULL;
      memory.state_bytes = memory.state_bytes > drop_state
                               ? (memory.state_bytes - drop_state)
                               : 0ULL;
      companion_weights = 0ULL;
      mtp_enabled = false;
      slot_mtp_enabled = false;
      any_speculative = speculative || pld_needs_verifier;
      mtp_shared_kv_pages = 0u;
      mtp_decouple = false;
      this->mtp_decoupled_kv_pool = false;
      load_fallback_reason = "mtp_disabled_memory_budget";
      main_components = {ModelComponent::text};
      const auto ar_weights =
          plan_model_materialization(*artifact, context,
                                     {.components = main_components,
                                      .require_verified_payload = false,
                                      .ple_residency = effective_ple_residency,
                                      .memory_budget_bytes = per_model_budget_bytes});
      budget = qwen_load_budget(
          ar_weights.resident_bytes + ext_engram_resident_bytes +
              vision_weight_est_bytes + est_lora_bytes,
          memory, effective_ws_limit, context.current_allocated_bytes());
      budget.required_bytes +=
          std::uint64_t(options.max_concurrency - 1) *
          budget.runtime_reserve_bytes;
      budget.fits = budget.required_bytes <= budget.available_bytes;
    }
    if (!budget.fits)
      throw std::runtime_error(
          "native Qwen load exceeds Metal working-set budget: required=" +
          std::to_string(budget.required_bytes) +
          " available=" + std::to_string(budget.available_bytes));
    if (options.uma_arbiter != nullptr) {
      const auto host_snap = options.uma_arbiter->snapshot();
      if (host_snap.host_guard_enabled &&
          (host_snap.pressure_level == UmaPressureLevel::Hard ||
           host_snap.pressure_level == UmaPressureLevel::Emergency ||
           budget.required_bytes > host_snap.host_free_headroom_bytes)) {
        throw std::runtime_error(
            "native Qwen load blocked by host UMA memory pressure (" +
            std::string(uma_pressure_level_name(host_snap.pressure_level)) +
            "): required=" + std::to_string(budget.required_bytes) +
            " headroom=" +
            std::to_string(host_snap.host_free_headroom_bytes));
      }
    }

    if (phys_mem_override_bytes == 0ULL &&
        ((config.is_deepseek_v41 && budget.required_bytes >= (64ULL << 30)) ||
         budget.required_bytes >= (128ULL << 30))) {
      UmaGuardTier preflight_tier = UmaGuardTier::Balanced;
      std::uint64_t arbiter_ram_budget = detect_physical_memory_bytes();
      if (options.uma_arbiter != nullptr) {
        const auto pf_snap = options.uma_arbiter->snapshot();
        if (pf_snap.host_guard_enabled) {
          preflight_tier = pf_snap.tier;
        }
        if (options.uma_arbiter->total_budget_bytes() > 0ULL) {
          arbiter_ram_budget = options.uma_arbiter->total_budget_bytes();
        }
      }
      const auto preflight_dsv41_policy =
          config.is_deepseek_v41
              ? dsv41::DeepSeekV41RuntimePolicy::resolve(
                    config, arbiter_ram_budget, options.kv_dtype,
                    effective_ple_residency,
                    std::uint32_t(options.max_concurrency), max_context,
                    kv_accel_config.mode)
              : dsv41::DeepSeekV41RuntimePolicy{};
      const HostLoadPreflightRequest pf_req{
          .required_metal_bytes = budget.required_bytes,
          .engram_page_cache_reserve_bytes =
              preflight_dsv41_policy.applicable
                  ? preflight_dsv41_policy.engram_page_cache_reserve_bytes
                  : 0ULL,
          .is_deepseek_v41 = config.is_deepseek_v41,
          .guard_tier = preflight_tier,
          .own_already_allocated_bytes = context.current_allocated_bytes(),
      };
      const auto preflight = run_host_load_preflight(pf_req);
      if (!preflight.ok) {
        throw std::runtime_error(preflight.summary);
      }
      if (!preflight.summary.empty()) {
        std::cerr << "[omlx-m5] " << preflight.summary << '\n';
      }
    }

    const LoadProgressTracker progress_tracker(options.progress_callback);
    const bool has_resident_engram =
        ext_engram_artifact.has_value() && effective_ple_residency == "resident";
    const bool has_spec_or_mtp =
        speculative || (mtp_enabled && ext_mtp_artifact.has_value());
    const bool has_companion_artifact = has_resident_engram || has_spec_or_mtp;
    const double verify_end = has_resident_engram
                                  ? (has_spec_or_mtp ? 0.36 : 0.38)
                                  : (has_spec_or_mtp ? 0.44 : 0.48);
    const double upload_end = has_resident_engram
                                  ? (has_spec_or_mtp ? 0.72 : 0.74)
                                  : (has_spec_or_mtp ? 0.86 : 0.92);
    progress_tracker.emit_phase("preparing", 0,
                                artifact->summary().payload_bytes, 0.02);
    artifact->verify_payload(
        progress_tracker.make_byte_callback("verifying", 0.03, verify_end));
    auto materialization =
        plan_model_materialization(*artifact, context,
                                   {.components = main_components,
                                    .require_verified_payload = true,
                                    .ple_residency = effective_ple_residency,
                                    .memory_budget_bytes = per_model_budget_bytes});
    const auto topology = describe_qwen_topology(
        *artifact, config, layers, max_context, 64,
        rope_scaling_config.mode != RopeScalingMode::off);
    artifact_id = artifact->summary().source_repo + "@" +
                  artifact->summary().source_revision;
    route_table_id = "qwen-forward-a16-v1:" + topology.signature;
    if (diagnostic_route)
      route_table_id += ":linear-ab-v1:" + diagnostic_route->object + ":w" +
                        std::to_string(diagnostic_route->capacity) + ":" +
                        diagnostic_route->choice;
    const std::string gpu_family_tag =
        "apple" + std::to_string(capabilities.device.apple_gpu_family);
    if (enable_attention_split)
      route_table_id += ":attention-split-diagnostic-" + gpu_family_tag;
    if (coupled)
      route_table_id +=
          ":numeric-linear-row-exact-v1:sampling-position_coupled_v1";
    if (moe_route)
      route_table_id += ":moe-ab-v1:" + moe_route->object + ":" +
                        moe_route->format + ":" + moe_route->layout + ":n" +
                        std::to_string(moe_route->n) + ":k" +
                        std::to_string(moe_route->k) + ":t" +
                        std::to_string(moe_route->capacity) + ":" +
                        moe_route->choice;
    const std::uint64_t main_upload_bytes = materialization.upload_bytes;
    std::uint64_t audit_prev_ctx = context.context_allocated_bytes();
    std::uint64_t audit_prev_dev = context.current_allocated_bytes();
    std::uint64_t audit_prev_fp = detail::current_phys_footprint_bytes();
    if (detail::dump_uma_breakdown_enabled()) {
      std::fprintf(stderr,
                   "[UMA_AUDIT] load_start ctx=%.3f GiB dev=%.3f GiB "
                   "phys=%.3f GiB max_ctx=%u max_conc=%d\n",
                   double(audit_prev_ctx) / double(1ULL << 30),
                   double(audit_prev_dev) / double(1ULL << 30),
                   double(audit_prev_fp) / double(1ULL << 30),
                   max_context, options.max_concurrency);
    }
    weights = materialize_model(
        *artifact, std::move(materialization), context,
        progress_tracker.make_byte_callback("uploading", verify_end,
                                            upload_end));
    detail::log_uma_snap("main_weights", context, audit_prev_ctx,
                         audit_prev_dev, audit_prev_fp);
    progress_tracker.emit_phase("initializing", main_upload_bytes,
                                main_upload_bytes,
                                has_companion_artifact ? 0.88 : 0.94);
    const auto model_digest = execution_artifact_digest(*artifact);
    std::string ext_engram_digest;
    if (ext_engram_artifact.has_value()) {
      if (has_resident_engram) {
        const double e_verify_end = has_spec_or_mtp ? 0.79 : 0.82;
        const double e_upload_end = has_spec_or_mtp ? 0.87 : 0.92;
        ext_engram_artifact->verify_payload(progress_tracker.make_byte_callback(
            "engram_verifying", upload_end, e_verify_end));
        engram_external_weights = materialize_model(
            *ext_engram_artifact,
            plan_model_materialization(
                *ext_engram_artifact, context,
                {.components = {ModelComponent::ple_ngram},
                 .require_verified_payload = true}),
            context,
            progress_tracker.make_byte_callback("engram_uploading",
                                                e_verify_end, e_upload_end));
        detail::log_uma_snap("ext_engram", context, audit_prev_ctx,
                             audit_prev_dev, audit_prev_fp);
        progress_tracker.emit_phase("initializing", main_upload_bytes,
                                    main_upload_bytes,
                                    has_spec_or_mtp ? 0.88 : 0.94);
      }
      ext_engram_digest =
          execution_artifact_manifest_digest(*ext_engram_artifact);
      ext_engram_artifact.reset();
    }
    engram_artifact_filename = ext_engram_filename;
    artifact_file_path = artifact->path();
    artifact_summary = artifact->summary();
    if (vision_weight_est_bytes > 0ULL) {
      vision_engine = QwenVisionEngine::create(context, *artifact, config,
                                               model_dir, libraries);
    }
    artifact.reset();

    if (mount_nvme_tier) {
      try {
        const std::uint32_t io_threads = std::clamp<std::uint32_t>(
            std::thread::hardware_concurrency() / 4U, 4U, 8U);
        NvmeKvTierConfig tier_cfg{
            .disk_path = kv_accel_config.kvmem_disk_path,
            .disk_gb = kv_accel_config.kvmem_disk_gb,
            .io_threads = io_threads,
            .persist_on_shutdown = options.prefix_cache_persist_on_shutdown,
            .startup_cold_ttl_seconds = options.kv_cold_ttl_seconds,
            .startup_cold_ttl_include_pinned =
                options.kv_cold_ttl_include_pinned,
            .model_digest = model_digest,
        };
        tier_cfg.volumes.reserve(options.kvmem_volumes.size());
        for (const auto &v : options.kvmem_volumes) {
          tier_cfg.volumes.push_back(NvmeVolumeConfig{
              .disk_path = v.disk_path,
              .disk_gb = v.disk_gb,
              .priority = v.priority,
              .enabled = v.enabled,
          });
        }
        auto tier = std::make_unique<NvmeKvTier>(std::move(tier_cfg));
        if (tier->ready()) {
          nvme_tier = std::move(tier);
        }
      } catch (...) {
        nvme_tier.reset();
      }
    }
    const bool kv_accel_nvme_ready =
        (nvme_tier != nullptr && nvme_tier->ready());

    if (loaded_lora.has_value()) {
      lora_adapter_path = options.lora_adapter;
      lora_mode_active = effective_lora_mode;
      if (effective_lora_mode == "merge") {
        merged_lora = detail::lora_rt::build_merged_lora_overrides(
            context, libraries, weights, layers, *loaded_lora);
        lora_buffer_bytes = merged_lora->buffer_bytes;
        lora_adapted_layers = merged_lora->adapted_layers;
      } else {
        bypass_lora = detail::lora_rt::build_bypass_lora_runtime(
            context, weights, layers, *loaded_lora);
        lora_adapted_layers = bypass_lora->adapted_layers;
      }
    }

    const auto lin_policy = coupled ? LinearNumericPolicy::RowExactPortableV1
                                    : LinearNumericPolicy::Legacy;
    const auto attn_policy =
        coupled ? AttentionNumericPolicy::RowExactV1
                : AttentionNumericPolicy::Legacy;
    const PrefillAneMode resolved_ane_mode =
        config.is_qwen4_exp ? PrefillAneMode::Off
                            : effective_load_prefill_ane_mode(options);
    QwenPrefillOptions primary_prefill_opts{
        .linear_mode = effective_linear_mode,
        .attention_mode = options.prefill_attention_mode,
        .sparse_minference = options.prefill_sparse_minference,
        .cache_blend = !config.is_qwen4_exp && options.prefill_cache_blend,
        .ane_offload = (resolved_ane_mode != PrefillAneMode::Off),
        .ane_mode = resolved_ane_mode,
        .artifact_digest = model_digest,
        .kv_accel_config = kv_accel_config,
        .kv_accel_nvme_ready = kv_accel_nvme_ready,
        .rope_scaling_config = rope_scaling_config,
        .allow_decoupled_kv_pool = decoupled_kv_pool,
        .workspace_mode = workspace_mode,
        .dflash2_qwen4_tap_mode =
            static_cast<std::uint8_t>(draft_config.qwen4_tap_mode),
        .physical_memory_override_bytes = phys_mem_override_bytes,
        .feature_ring_rows =
            (speculative && draft_config.sliding_window > 0 &&
             !detail::q4_s10_6d_trim_ckpt_fh_disabled())
                ? std::uint32_t(draft_config.sliding_window)
                : 0U,
        .max_kv_pool_pages =
            dynamic_kv_slab_active ? max_shared_kv_pages : 0U,
        .allow_qwen4_last_layer_prune = config.is_qwen4_exp && !mtp_enabled,
        .allow_muse_last_layer_prune = config.is_muse_glimmer,
        .cached_states_int8 = (options.cached_states == "int8"),
    };
    QwenPrefillOptions secondary_prefill_opts = primary_prefill_opts;
    secondary_prefill_opts.cache_blend = false;
    secondary_prefill_opts.ane_offload = false;
    secondary_prefill_opts.ane_mode = PrefillAneMode::Off;
    secondary_prefill_opts.defer_tree_verify_init = true;
    program = std::make_unique<QwenForward>(
        context, weights, layers, config, max_context, libraries,
        draft_config.target_layer_ids, false, any_speculative,
        diagnostic_route, enable_attention_split,
        slot_batch_enabled, moe_route, lin_policy, sampling_contract,
        attn_policy, false, slot_kv_dtype, nullptr, enable_flash_nax_prefill,
        initial_shared_kv_pages, merged_lora, bypass_lora, primary_prefill_opts,
        engram_external_weights.valid() ? &engram_external_weights : nullptr);
    detail::log_uma_snap("primary_program", context, audit_prev_ctx,
                         audit_prev_dev, audit_prev_fp);
    if (detail::dump_uma_breakdown_enabled()) {
      detail::log_uma_top_buffers("primary", program->memory_plan(), 20U);
      std::fprintf(stderr,
                   "[UMA_AUDIT]   shared_kv_pages=%u (max=%u dynamic=%d) "
                   "per_page=%.1f KiB kv_arena=%.3f GiB\n",
                   initial_shared_kv_pages, max_shared_kv_pages,
                   dynamic_kv_slab_active ? 1 : 0,
                   double(kv_per_page_all_layers_bytes) / 1024.0,
                   double(program->current_kv_arena_bytes()) /
                       double(1ULL << 30));
    }
    kv_accel_resolution = program->kv_accel_resolution();
    kv_arch_adapter_name = std::string(program->kv_arch_adapter().name());
    if (kv_accel_resolution.p1_actkv_enabled) {
      slot_actkv_managers.reserve(std::size_t(options.max_concurrency));
      slot_pending_cold_pages.resize(std::size_t(options.max_concurrency));
      slot_kv_active_ceiling_pages.assign(std::size_t(options.max_concurrency),
                                          0U);
      for (int s_idx = 0; s_idx < options.max_concurrency; ++s_idx) {
        slot_actkv_managers.push_back(std::make_unique<ActKvLiteManager>(
            kv_accel_config, kv_accel_resolution.resolved_budget_tokens,
            kv_accel_resolution.resolved_reserve_tokens, 64U));
      }
    }

    std::string draft_digest = "none";
    std::string ext_mtp_digest;
    if (speculative) {
      if (enable_gpu_verify)
        gpu_verifier = std::make_unique<TargetGpuVerifier>(
            context, program->verification_logits_buffer(),
            std::uint32_t(config.vocab_size), libraries, sampling_contract);
      draft_artifact->verify_payload(
          progress_tracker.make_byte_callback("draft_verifying", 0.89, 0.93));
      companion_id = draft_artifact->summary().source_repo + "@" +
                     draft_artifact->summary().source_revision + ":" +
                     std::to_string(slot_dflash_draft_tokens);
      draft_weights =
          materialize_model(*draft_artifact,
                            plan_model_materialization(
                                *draft_artifact, context,
                                {.components = {ModelComponent::speculative},
                                 .require_verified_payload = true}),
                            context,
                            progress_tracker.make_byte_callback(
                                "draft_uploading", 0.93, 0.97));
      progress_tracker.emit_phase("initializing", 0, 0, 0.98);
      draft_digest = execution_artifact_digest(*draft_artifact);
      draft_artifact.reset();
      auto draft_libraries = libraries;
      if (const auto it = options.path_overrides.find("dflash2_metallib");
          it != options.path_overrides.end())
        draft_libraries = std::filesystem::path(it->second).parent_path();
      slot_draft_libraries = draft_libraries;
      draft = std::make_unique<DFlashForward>(
          context, draft_weights, draft_config, max_context,
          program->embedding_weight(), program->head_weight(),
          program->feature_history(), draft_libraries,
          lin_policy, sampling_contract, slot_target_rotation_basis_path);
      sync_draft_target_ring(*draft, program->feature_ring_rows());
      if (draft_artifact_v2.has_value()) {
        // [MODEL:Qwen4-35B-A3B] Materialize secondary v2 draft for slot 0 only.
        draft_artifact_v2->verify_payload();
        draft_weights_v2 = materialize_model(
            *draft_artifact_v2,
            plan_model_materialization(
                *draft_artifact_v2, context,
                {.components = {ModelComponent::speculative},
                 .require_verified_payload = true}),
            context);
        draft_artifact_v2.reset();
        draft_v2 = std::make_unique<DFlashForward>(
            context, draft_weights_v2, draft_config_v2, max_context,
            program->embedding_weight(), program->head_weight(),
            program->feature_history(), draft_libraries,
            lin_policy, sampling_contract, slot_target_rotation_basis_path);
        sync_draft_target_ring(*draft_v2, program->feature_ring_rows());
      }
      if (is_qwen4_35b_a3b_config(config)) {
        std::fprintf(stderr,
                     "[miv] [MODEL:Qwen4-35B-A3B] draft_policy=%s dual_draft=%d "
                     "primary=%s secondary_v2=%s\n",
                     qwen4_draft_policy.c_str(), int(draft_v2 != nullptr),
                     draft_path.string().c_str(),
                     draft_v2 != nullptr ? draft_path_v2.string().c_str()
                                         : "none");
      }
      detail::log_uma_snap("draft_w+slot0", context, audit_prev_ctx,
                           audit_prev_dev, audit_prev_fp);
      route_table_id += "+dflash-forward-v1:selector-gpu-" + gpu_family_tag;
      route_table_id += gpu_verifier
                            ? ":verify-gpu-" + gpu_family_tag
                            : ":verify-cpu-diagnostic";
    } else if (mtp_enabled) {
      if (enable_gpu_verify) {
        gpu_verifier = std::make_unique<TargetGpuVerifier>(
            context, program->verification_logits_buffer(),
            std::uint32_t(config.vocab_size), libraries, sampling_contract);
      }
      if (ext_mtp_artifact.has_value()) {
        ext_mtp_artifact->verify_payload(
            progress_tracker.make_byte_callback("draft_verifying", 0.89, 0.93));
        companion_id = ext_mtp_artifact->summary().source_repo + "@" +
                       ext_mtp_artifact->summary().source_revision + ":mtp:" +
                       std::to_string(mtp_draft_tokens);
        mtp_external_weights = materialize_model(
            *ext_mtp_artifact,
            plan_model_materialization(
                *ext_mtp_artifact, context,
                {.components = {ModelComponent::mtp},
                 .require_verified_payload = true}),
            context,
            progress_tracker.make_byte_callback("draft_uploading", 0.93, 0.97));
        progress_tracker.emit_phase("initializing", 0, 0, 0.98);
        ext_mtp_digest = execution_artifact_digest(*ext_mtp_artifact);
        ext_mtp_artifact.reset();
      } else {
        companion_id = artifact_id + ":mtp:" + std::to_string(mtp_draft_tokens);
      }
      const MaterializedModel &active_mtp_weights =
          mtp_external_weights.valid() ? mtp_external_weights : weights;
      const std::optional<std::filesystem::path> mtp_rotation_basis =
          (artifact_summary.spinquant_r1 &&
           (artifact_summary.spinquant_mtp_unrotated ||
            mtp_external_weights.valid()))
              ? slot_target_rotation_basis_path
              : std::nullopt;
      mtp = std::make_unique<MtpForward>(
          context, active_mtp_weights, config, max_context,
          program->embedding_weight(), program->head_weight(),
          program->final_norm_weight(), program->trunk_hidden_buffer(),
          program->normalization_weight_offset(), libraries,
          lin_policy, sampling_contract, mtp_kv_dtype,
          &layers, &weights, nullptr, nullptr, mtp_shared_kv_pages,
          mtp_rotation_basis, rope_scaling_config, mtp_decoupled_kv_pool);
      route_table_id += "+mtp-forward-v1:k" + std::to_string(mtp_draft_tokens);
      route_table_id += gpu_verifier
                            ? ":verify-gpu-" + gpu_family_tag
                            : ":verify-cpu-diagnostic";
    } else if (pld_needs_verifier && enable_gpu_verify) {
      gpu_verifier = std::make_unique<TargetGpuVerifier>(
          context, program->verification_logits_buffer(),
          std::uint32_t(config.vocab_size), libraries, sampling_contract);
    }
    if (mtp_enabled) {
      const bool use_flash_next_mtp_model =
          config.is_qwen4_exp && config.hidden_size > 2048;
      const double mtp_marginal_ms =
          use_flash_next_mtp_model
              ? MtpDepthController::kDefaultMarginalMs
              : MtpDepthController::default_marginal_ms_for_hidden(
                    std::uint32_t(config.hidden_size));
      mtp_controllers.reserve(std::size_t(options.max_concurrency));
      for (int s_idx = 0; s_idx < options.max_concurrency; ++s_idx) {
        mtp_controllers.emplace_back(
            mtp_draft_tokens, mtp_depth_policy.fixed_depth,
            mtp_marginal_ms, MtpDepthController::kDefaultExitMargin,
            use_flash_next_mtp_model,
            silicon_tuning.bandwidth_scale_vs_ultra);
      }
    }

    lazy_secondary_slots =
        (options.max_concurrency > 1) && !detail::q4_s10_6d_lazy_slots_disabled();
    lazy_slot_cfg = LazyExtraSlotConfig{
        .max_context = max_context,
        .any_speculative = any_speculative,
        .enable_flash_nax_prefill = enable_flash_nax_prefill,
        .enable_gpu_verify = enable_gpu_verify,
        .pld_needs_verifier = pld_needs_verifier,
        .coupled = coupled,
        .lin_policy = lin_policy,
        .attn_policy = attn_policy,
        .secondary_prefill_opts = secondary_prefill_opts,
        .target_rotation_basis_path = slot_target_rotation_basis_path,
        .mtp_kv_dtype = mtp_kv_dtype,
        .mtp_decoupled_kv_pool = mtp_decoupled_kv_pool,
        .prime_prefix_leases = false,
        .prime_lease_count = 40U,
    };
    extra_slots.resize(
        std::size_t(options.max_concurrency > 1 ? options.max_concurrency - 1 : 0));
    staged_extra_slots.resize(extra_slots.size());
    slot_states.assign(std::size_t(std::max(1, options.max_concurrency)),
                       SlotBuildState::Unbuilt);
    slot_states[0] = SlotBuildState::Ready;
    configured_memory_budget_bytes = options.memory_budget_bytes;
    pso_primed =
        (program != nullptr) || !lazy_secondary_slots ||
        (options.max_concurrency <= 1);
    desired_total_slots =
        lazy_secondary_slots ? 1U : std::size_t(std::max(1, options.max_concurrency));

    std::int64_t extra_prog_ctx_delta = 0;
    std::int64_t extra_draft_ctx_delta = 0;
    if (!lazy_secondary_slots) {
      for (int index = 1; index < options.max_concurrency; ++index) {
        init_secondary_slot_core_locked(std::size_t(index), &extra_prog_ctx_delta,
                                        &extra_draft_ctx_delta);
        if (std::size_t(index) < slot_states.size() && slot_initialized(std::size_t(index))) {
          slot_states[std::size_t(index)] = SlotBuildState::Ready;
        }
      }
    }
    log_uma_snap("extra_slots_1..N", context, audit_prev_ctx,
                 audit_prev_dev, audit_prev_fp);
    if (dump_uma_breakdown_enabled()) {
      std::fprintf(stderr,
                   "[UMA_AUDIT]   extra_slots breakdown: program=%.3f GiB "
                   "draft=%.3f GiB (lazy=%d)\n",
                   double(extra_prog_ctx_delta) / double(1ULL << 30),
                   double(extra_draft_ctx_delta) / double(1ULL << 30),
                   int(lazy_secondary_slots));
      if (!extra_slots.empty() && extra_slots.front().program != nullptr) {
        log_uma_top_buffers(
            "extra_slot[1]", extra_slots.front().program->memory_plan(), 15U);
      }
    }

    disable_spec_chain = []() noexcept {
      const char *v = std::getenv("OMLX_M5_DISABLE_SPEC_CHAIN");
      return v != nullptr &&
             (std::string_view(v) == "1" || std::string_view(v) == "true");
    }();
    disable_packed_spec_chain = []() noexcept {
      const char *v = std::getenv("OMLX_M5_DISABLE_Q4_S10_PACKED_SPEC_CHAIN");
      return v != nullptr && v[0] != '\0' && std::string_view(v) != "0" &&
             std::string_view(v) != "false";
    }();
    disable_ple_async_chain = []() noexcept {
      const char *v = std::getenv("OMLX_M5_DISABLE_PLE_ASYNC_CHAIN");
      return v != nullptr &&
             (std::string_view(v) == "1" || std::string_view(v) == "true");
    }();
    draft_libraries_dir = slot_draft_libraries;
    if (speculative && context.capabilities().profile.compute_icb_eligible &&
        std::filesystem::is_regular_file(
            slot_draft_libraries / "omlx_m5_dflash_forward.metallib")) {
      slot_spec_bridges.resize(std::size_t(options.max_concurrency));
      for (std::size_t s = 0; s < slot_spec_bridges.size(); ++s) {
        if (slot_initialized(s))
          init_slot_spec_bridge_locked(s);
      }
      if (draft_v2 != nullptr) {
        init_slot0_spec_bridge_v2_locked();
      }
    }

    // [MODEL:Qwen3.8-27B] Phase 6B-2 (WI6.6): 16-row hybrid DFlash2 + PLD tree builder.
    if (speculative && context.capabilities().profile.compute_icb_eligible &&
        std::filesystem::is_regular_file(
            slot_draft_libraries / "omlx_m5_dflash_forward.metallib")) {
      slot_tree_bridges.resize(std::size_t(options.max_concurrency));
      std::size_t tree_ready_slots = 0U;
      if (slot_initialized(0U) && init_slot_tree_bridge_locked(0U)) {
        ++tree_ready_slots;
      }
      if (draft_v2 != nullptr) {
        static_cast<void>(init_slot0_tree_bridge_v2_locked());
      }
      if (tree_ready_slots > 0U) {
        std::fprintf(stderr,
                     "[miv] WI6.6 hybrid tree16 bridge ready: %zu/%zu slots\n",
                     tree_ready_slots, slot_tree_bridges.size());
      }
    }

    if (bypass_lora != nullptr) {
      std::uint64_t scratch_sum = program->lora_scratch_bytes();
      for (const auto &es : extra_slots) {
        if (es.program)
          scratch_sum += es.program->lora_scratch_bytes();
      }
      lora_buffer_bytes = bypass_lora->weight_buffer_bytes + scratch_sum;
    }

    // Preserve exact canonical execution_fields when default bf16 + standard
    // prefill_engine are used; isolate non-bf16 KV or flash_nax prefill in digest.
    execution_fields = {
        {"model", model_digest},
        {"model_config", execution_file_digest(model_dir / "config.json")},
        {"draft", draft_digest},
        {"draft_config",
         speculative ? execution_file_digest(effective_draft_dir / "config.json")
                     : "none"},
        {"numeric",
         coupled ? "linear_row_exact_portable_v1+attention.row_exact.v1+gdn."
                   "sequential.simd32.f32_state.conv_bf16.v1"
                 : "legacy_route_v1"},
        {"sampling", std::string(sampling_contract_name(sampling_contract))},
        {"chunk", std::string(prefill_chunk_policy_id(sampling_contract))},
        {"kernel", execution_kernel_bundle_digest(libraries)},
        {"draft_kernel",
         speculative ? execution_kernel_bundle_digest(slot_draft_libraries)
                     : "none"},
        {"source", std::string(execution_source_id())},
        {"route", route_table_id},
        {"device", context.capabilities().device_name},
        {"row_layout", "slot-local.W1-8.page64.v1"},
        {"batch_mode", slot_batch_enabled ? "grouped" : "off"},
        {"shared_projection", shared_head_enabled ? "head_rerun_v1" : "off"},
        {"slot_capacity", std::to_string(options.max_concurrency)},
        {"max_context", std::to_string(max_context)},
        {"draft_tokens", std::to_string(slot_dflash_draft_tokens)}};
    if (kv_format != KvStorageFormat::BFloat16) {
      execution_fields.emplace("kv_dtype", slot_kv_dtype);
    } else if (is_muse_glimmer_15_30b_config(config) &&
               config.head_dim == 128) {
      const char *hkv_dis = std::getenv("OMLX_M5_DISABLE_MUSE15_S56_HYBRID_KV");
      if (!(hkv_dis != nullptr && std::string_view(hkv_dis) == "1")) {
        execution_fields.emplace("kv_dtype", "bf16_swa_affine4_global");
      }
    }
    const bool gdn_state_fp16 = [&]() noexcept {
      if (config.linear_attention_layers() <= 0)
        return false;
      if (const char *env = std::getenv("OMLX_M5_GDN_STATE_DTYPE")) {
        const std::string_view sv(env);
        return sv == "fp16" || sv == "FP16" || sv == "f16" || sv == "F16" ||
               sv == "half" || sv == "HALF";
      }
      return false;
    }();
    if (gdn_state_fp16) {
      execution_fields.emplace("gdn_state_dtype", "fp16");
    }
    if (program != nullptr && program->cached_states_int8_active()) {
      execution_fields.emplace("cached_states", "int8");
    }
    if (enable_flash_nax_prefill) {
      execution_fields.emplace("prefill_attn", "flash_nax_v1");
    }
    const auto env_disabled = [](const char *name) noexcept {
      const char *value = std::getenv(name);
      return value != nullptr &&
             (std::string_view(value) == "0" ||
              std::string_view(value) == "false");
    };
    if (env_disabled("OMLX_M5_PUBLISH_WARM_ANCHOR") ||
        env_disabled("OMLX_M5_EXPERIMENT_PUBLISH_WARM_ANCHOR")) {
      publish_warm_anchor = false;
    }
    if (env_disabled("OMLX_M5_YIELD_FOR_WARM_ADMISSION") ||
        env_disabled("OMLX_M5_EXPERIMENT_YIELD_FOR_WARM_ADMISSION")) {
      yield_for_warm_admission = false;
    }
    if (!env_disabled("OMLX_M5_REUSE_COMMITTED_TOKENS") &&
        !env_disabled("OMLX_M5_EXPERIMENT_REUSE_COMMITTED_TOKENS")) {
      slot_committed_token_buffers.resize(std::size_t(options.max_concurrency));
    }
    if (rolling_prefix_cache) {
      execution_fields.emplace("prefix_mode", "rolling_uma_v1");
    }
    if (speculative && primary_prefill_opts.feature_ring_rows > 0U &&
        program != nullptr && program->feature_ring_rows() != 4096U) {
      execution_fields.emplace("feature_ring_rows",
                               std::to_string(program->feature_ring_rows()));
    }
    if (mtp_enabled) {
      execution_fields.emplace(
          "mtp", ext_mtp_digest.empty() ? "embedded" : ext_mtp_digest);
      execution_fields.emplace("mtp_draft_tokens",
                               std::to_string(mtp_draft_tokens));
    }
    if (!ext_engram_digest.empty()) {
      execution_fields.emplace("engram", ext_engram_digest);
    }
    if (loaded_lora.has_value()) {
      execution_fields.emplace("lora", loaded_lora->fingerprint);
      execution_fields.emplace("lora_mode", effective_lora_mode);
    }
    append_prefill_execution_identity_fields(options, execution_fields,
                                             effective_linear_mode);
    append_kv_accel_execution_identity_fields(options, execution_fields);
    append_rope_scaling_execution_identity_fields(options, execution_fields);
    execution_identity = execution_identity_digest(execution_fields);
    for (std::size_t index = 0; index < occupied.size(); ++index) {
      if (slot_initialized(index))
        program_at(index).bind_execution_identity(execution_identity);
    }

    {
      ExecutionIdentityFields nvme_fields = execution_fields;
      nvme_fields.erase("slot_capacity");
      nvme_fields.erase("batch_mode");
      nvme_fields.erase("shared_projection");
      nvme_fields.erase("mtp_draft_tokens");
      nvme_fields.erase("draft_tokens");
      nvme_fields.erase("route");
      nvme_compat_identity = execution_identity_digest(nvme_fields);
    }

    if ((kv_accel_resolution.p2_session_offload_enabled ||
         ((options.prefix_cache_nvme_spill || config.is_deepseek_v41) &&
          cache_budget_bytes > 0ULL)) &&
        nvme_tier != nullptr && nvme_tier->ready()) {
      prefix_cache.attach_nvme_tier(
          nvme_tier.get(),
          [this](const MtpPrefixCheckpoint &ckpt) -> std::vector<std::byte> {
            if (!mtp) {
              return {};
            }
            return mtp->serialize_prefix_checkpoint(ckpt);
          },
          nvme_compat_identity,
          // Resident Qwen4 keeps pinned checkpoints in UMA. Keep the tier for
          // actual eviction and orderly shutdown, not a duplicate on every pin.
          // [MODEL:Qwen3.8-Flash-Next] Also skip redundant online mirror on resident H=2560, E=512.
          /*online_mirror_shared_pinned=*/!kv_accel_uses_actkv(kv_accel_config.mode) &&
              !(config.is_qwen4_exp &&
                (options.max_concurrency <= 2 ||
                 (config.hidden_size == 2048 && config.num_experts == 256) ||
                 (config.hidden_size == 2560 && config.num_experts == 512)) &&
                effective_ple_residency == "resident" &&
                kv_accel_config.mode == KvAccelMode::off));
      const auto nvme_idx_t0 = std::chrono::steady_clock::now();
      const std::size_t loaded_entries = prefix_cache.import_persisted_cold_index(
          nvme_compat_identity, execution_identity);
      nvme_index_load_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - nvme_idx_t0)
              .count();
      nvme_index_entries = std::uint64_t(loaded_entries);
      std::clog << "[miv] NVMe prefix index loaded: " << nvme_index_entries
                << " entries in " << nvme_index_load_ms << " ms\n";
    }
    if ((kv_accel_resolution.p1_actkv_enabled ||
         kv_accel_resolution.p2_page_recall_enabled) &&
        nvme_tier != nullptr && nvme_tier->ready()) {
      nvme_tier->set_page_eviction_callback([this](std::uint64_t slot_id) {
        std::scoped_lock lock(kv_accel_cold_mutex);
        for (auto &mgr : slot_actkv_managers) {
          if (mgr) {
            mgr->remove_cold_page_by_slot(slot_id);
          }
        }
      });
    }

    if (options.prefill_cache_blend) {
      const std::uint64_t blend_budget = std::min<std::uint64_t>(
          cache_budget_bytes > 0ULL ? cache_budget_bytes : (2ULL << 30),
          64ULL << 30);
      blend_cache = std::make_unique<detail::ChunkBlendCache>(blend_budget);
      blend_model_exec_hash = detail::compute_blend_model_exec_hash(
          model_digest, slot_kv_dtype,
          prefill_linear_mode_to_string(effective_linear_mode),
          prefill_attention_mode_to_string(options.prefill_attention_mode),
          options.prefill_sparse_minference,
          prefill_ane_mode_to_string(resolved_ane_mode));
    }

    if (cache_budget_bytes || prefix_cache.nvme_tier_active()) {
      const char *prime_env = std::getenv("OMLX_M5_PRIME_PREFIX_LEASES");
      if (!prime_env)
        prime_env = std::getenv("OMLX_M5_EXPERIMENT_PRIME_PREFIX_LEASES");
      const bool prime_forced_on =
          prime_env != nullptr &&
          (std::string_view(prime_env) == "1" ||
           std::string_view(prime_env) == "true");
      const bool prime_disabled =
          prime_env != nullptr &&
          (std::string_view(prime_env) == "0" ||
           std::string_view(prime_env) == "false");
      const bool prime_default_on =
          rolling_prefix_cache && max_context >= 4096U &&
          (occupied.size() > 1U ||
           context.capabilities().recommended_working_set_bytes >=
               (48ULL << 30));
      if (!prime_disabled && (prime_forced_on || prime_default_on)) {
        lazy_slot_cfg.prime_prefix_leases = true;
        constexpr std::size_t kDefaultPrimedLeasesPerSlot = 40U;
        std::size_t reserved_bytes = 0;
        for (std::size_t slot = 0; slot < occupied.size(); ++slot) {
          if (!slot_initialized(slot))
            continue;
          if (auto *pool = program_at(slot).kv_page_pool())
            reserved_bytes +=
                pool->prime_prefix_lease_storage(kDefaultPrimedLeasesPerSlot);
        }
        if (trace_native_requests()) {
          std::fprintf(stderr, "miv prefix_lease_storage bytes=%zu slots=%zu\n",
                       reserved_bytes, occupied.size());
        }
      }
      anchor_logits.emplace(
          context.make_buffer(std::uint64_t(config.vocab_size) * 2));
      if (coupled) {
        coupled_anchor_sampler = std::make_unique<PositionKeyedSampler>(
            context, *anchor_logits, std::uint32_t(config.vocab_size), 1,
            slot_libraries);
      } else {
        legacy_anchor_sampler = std::make_unique<LegacyAnchorSampler>(
            context, *anchor_logits, std::uint32_t(config.vocab_size),
            slot_libraries);
      }
    }
    if (slot_batch_enabled && !lazy_secondary_slots) {
      refresh_batch_samplers_locked();
    }

    spec_controller = AdaptiveSpecController(SpecControllerConfig{
        .mode = resolve_spec_search_mode(options),
        .max_draft_tokens = slot_dflash_draft_tokens,
        .max_slots = std::uint32_t(options.max_concurrency),
        .hidden_size = std::uint32_t(config.hidden_size),
        .num_layers = std::uint32_t(config.num_hidden_layers),
        .full_attn_layers = std::uint32_t(config.full_attention_layers()),
        .num_experts = std::uint32_t(config.num_experts),
        .experts_per_token = std::uint32_t(config.num_experts_per_token),
        // [MODEL:Qwen4-35B-A3B] Allow up to 64 packed verify tokens (B=8 or B=4 x K=7 DFlash2) on >=64-core Ultra.
        .max_batch_verify_tokens =
            (silicon_tuning.gpu_cores >= 64U)
                ? 64U
                : ((silicon_tuning.gpu_cores >= 28U) ? 48U : 32U),
        .gpu_cores = silicon_tuning.gpu_cores,
        .bandwidth_scale_vs_ultra = silicon_tuning.bandwidth_scale_vs_ultra,
        .is_qwen4_exp = config.is_qwen4_exp,
        .qsa_kv_budget =
            config.is_qwen4_exp ? std::uint32_t(config.indexer_budget) : 0U,
        .draft_is_q8 = draft_is_q8,
        .draft_is_mivfp4 = draft_is_mivfp4,
        .is_muse_glimmer = config.is_muse_glimmer,
        // [MODEL:Qwen3.8-Flash-Next] Distinguish DFlash2 vs legacy 1L MTP in SpecController.
        .draft_is_dflash2 = speculative,
        .draft_narrow_vocab = (draft != nullptr && draft->supports_narrow_vocab()),
    });
    auto priority_mode = ContendedPrefillScheduler::PriorityMode::Balanced;
    if (const auto pit = options.path_overrides.find("concurrent_priority");
        pit != options.path_overrides.end()) {
      if (pit->second == "prefill") {
        priority_mode = ContendedPrefillScheduler::PriorityMode::Prefill;
      } else if (pit->second == "decode") {
        priority_mode = ContendedPrefillScheduler::PriorityMode::Decode;
      }
    }
    // Precompile GPU-side save/restore profiles for slot 0's post-verify trunk
    // hidden rows so secondary-slot delegated prefill preserves them with 0 CPU
    // readback/writeback (Module E.2.2).
    if (options.max_concurrency >= 2 && mtp_enabled && program != nullptr) {
      const auto &trunk_buf = program->trunk_hidden_buffer();
      const std::uint64_t row_cols =
          config.is_qwen4_exp
              ? (std::uint64_t(config.hidden_size) *
                 std::uint64_t(config.hc_count))
              : std::uint64_t(config.hidden_size);
      const std::uint64_t backup_bytes = std::min<std::uint64_t>(
          trunk_buf.size(),
          std::uint64_t(MtpForward::kMaxFoldTokens) * row_cols * 2ULL);
      if (backup_bytes > 0ULL) {
        slot0_mtp_trunk_backup.emplace(context.make_buffer(backup_bytes));
        auto build_copy_profile =
            [&](std::string key, const MetalBuffer &src,
                const MetalBuffer &dst) -> detail::forward::Profile {
          detail::forward::Encoder e(context, slot_libraries, 1U,
                                     std::move(key));
          e.begin_stage("trunk_backup");
          auto &d = e.emit("qwen_forward", "omlx_m5_forward_copy_bytes",
                           {.width = (backup_bytes + 15ULL) / 16ULL},
                           {.width = 256ULL},
                           {detail::forward::Ref{&src, 0ULL, backup_bytes},
                            detail::forward::Ref{&dst, 0ULL, backup_bytes}});
          (void)e.dynamic(d, 2U, detail::forward::words({U32(backup_bytes)}));
          return e.finish(true);
        };
        slot0_trunk_save_profile.emplace(build_copy_profile(
            "slot0.mtp_trunk.save", trunk_buf, *slot0_mtp_trunk_backup));
        slot0_trunk_restore_profile.emplace(build_copy_profile(
            "slot0.mtp_trunk.restore", *slot0_mtp_trunk_backup, trunk_buf));
      }
    }

    // Align default uncontended chunk ceiling with allocated primary_ws_rows
    // (4096U on qwen4_exp Performance, 2048U Balanced / Dense) so 512-expert
    // W4A8 MoE NAX MMA + gx32 swizzle runs at full peak throughput!
    configured_prefill_chunk_size = primary_ws_rows;
    if (const auto cit = options.path_overrides.find("chunked_prefill");
        cit != options.path_overrides.end()) {
      chunked_prefill_enabled = (cit->second != "off");
    }
    if (const auto sz_it = options.path_overrides.find("prefill_chunk_size");
        sz_it != options.path_overrides.end()) {
      const auto v = std::strtoull(sz_it->second.c_str(), nullptr, 10);
      if (v >= 64 && v <= 8192) {
        configured_prefill_chunk_size = std::uint32_t(v);
      }
    }
    if (const auto lpit = options.path_overrides.find("long_prompt_handling");
        lpit != options.path_overrides.end()) {
      long_prompt_speed_priority = (lpit->second == "speed");
    }
    const auto chunk_policy = ModelChunkPolicy::from_model(
        config,
        configured_prefill_chunk_size > 0U
            ? std::min<std::uint32_t>(primary_ws_rows,
                                      configured_prefill_chunk_size)
            : primary_ws_rows);
    // [MODEL:Qwen4-35B-A3B] Stage 6A (WI-S1): Cost-model dynamic contended
    // prefill chunking + 64-tok alignment.
    const bool is_q4_35b_cost = config.is_qwen4_exp &&
                                config.hidden_size == 2048 &&
                                config.num_experts == 256;
    const bool enable_cost_chunk =
        is_q4_35b_cost && !q4_s10_cost_model_chunk_disabled();
    // [MODEL:Qwen4-35B-A3B] Stage 6B (WI-S2): In-flight prefix fork mounting.
    inflight_prefix_share_enabled =
        !q4_s10_inflight_prefix_share_disabled() &&
        (is_q4_35b_cost || q4_s10_inflight_prefix_share_forced());
    const CommandAttentionReach cost_reach{
        .full_attention_layers =
            static_cast<std::uint32_t>(config.full_attention_layers()),
        .window_tokens = 0U,
        .dense_history_tokens =
            (config.is_qwen4_exp && config.indexer_budget > 0)
                ? static_cast<std::uint32_t>(config.indexer_budget)
                : 0U,
        .selected_tokens =
            (config.is_qwen4_exp && config.indexer_budget > 0)
                ? static_cast<std::uint32_t>(config.indexer_budget)
                : 0U,
        .block_tokens =
            (config.is_qwen4_exp && config.indexer_compress_ratio > 0)
                ? static_cast<std::uint32_t>(config.indexer_compress_ratio)
                : 4U,
        .include_indexer_pairs =
            (config.is_qwen4_exp && config.indexer_budget > 0),
    };
    scheduler = ContendedPrefillScheduler(
        std::size_t(options.max_concurrency),
        std::uint32_t(config.hidden_size), priority_mode, chunk_policy,
        enable_cost_chunk, cost_reach, q4_s10_cost_chunk_gap_ms(),
        q4_s10_cost_chunk_min_rows(), q4_s10_cost_decode_share());

    if (gpu_arbiter != nullptr) {
      const std::uint64_t resident_w =
          planned_weights.resident_bytes + ext_engram_resident_bytes +
          companion_weights;
      std::uint64_t active_w = resident_w;
      if (config.num_experts > 0 && config.num_experts_per_token > 0) {
        const double frac =
            std::min(1.0, (double(config.num_experts_per_token) /
                           double(config.num_experts)) +
                              0.08);
        active_w = std::uint64_t(double(resident_w) * frac);
      }
      const double slice_ms =
          (resident_w < (10ULL << 30))
              ? 22.0
              : ((resident_w < (40ULL << 30)) ? 35.0 : 50.0);
      gpu_arbiter_client_id = gpu_arbiter->register_model(
          artifact_id,
          ModelScaleProfile{
              .resident_weight_bytes = resident_w,
              .active_weight_bytes_per_step = active_w,
              .target_slice_ms = slice_ms,
              .fair_share_weight = 1.0,
          });
    }

    {
      refresh_live_rigid_uma_bytes();
      detail::log_uma_snap("load_complete", context, audit_prev_ctx,
                           audit_prev_dev, audit_prev_fp);
      {
        std::scoped_lock cache_lock(prefix_cache_mutex);
        refresh_prefix_uma_accounting_locked();
      }
      refresh_slot_kv_uma_accounting();
      if (uma_arbiter != nullptr && uma_gauges != nullptr &&
          uma_callback_gate != nullptr) {
        if (config.is_deepseek_v41) {
          dsv41_policy = dsv41::DeepSeekV41RuntimePolicy::resolve(
              config, uma_arbiter->total_budget_bytes(), options.kv_dtype,
              effective_ple_residency, std::uint32_t(options.max_concurrency),
              max_context, kv_accel_config.mode);
          dsv41_registered_engram_reserve_bytes =
              dsv41_policy.engram_page_cache_reserve_bytes;
          if (dsv41_registered_engram_reserve_bytes > 0ULL) {
            uma_arbiter->set_engram_page_cache_reserve_bytes(
                uma_arbiter->engram_page_cache_reserve_bytes() +
                dsv41_registered_engram_reserve_bytes);
          }
        }
        auto gauges = uma_gauges;
        auto gate = uma_callback_gate;
        uma_arbiter_client_id = uma_arbiter->register_client(
            artifact_id.empty() ? std::string("native_qwen") : artifact_id,
            UmaMemoryClientCallbacks{
                .pinned_bytes =
                    [gauges]() noexcept -> std::uint64_t {
                  return gauges->rigid_bytes.load(std::memory_order_relaxed) +
                         gauges->effective_pinned_kv_and_prefix_bytes.load(
                             std::memory_order_relaxed);
                },
                .warm_bytes =
                    [gauges]() noexcept -> std::uint64_t {
                  return gauges->effective_warm_bytes.load(
                      std::memory_order_relaxed);
                },
                .reclaim_warm_bytes =
                    [gate](std::uint64_t target_bytes,
                           bool async_allowed) -> std::uint64_t {
                  std::scoped_lock gate_lock(gate->mutex);
                  if (gate->self == nullptr) {
                    return 0ULL;
                  }
                  return gate->self->reclaim_warm_bytes_impl(target_bytes,
                                                             async_allowed);
                },
            });
      }
    }
  }

  struct ExtraSlot {
    std::unique_ptr<QwenForward> program;
    std::unique_ptr<DFlashForward> draft;
    std::unique_ptr<MtpForward> mtp;
    std::unique_ptr<TargetGpuVerifier> verifier;
  };
  struct LazyExtraSlotConfig {
    std::uint32_t max_context = 0U;
    bool any_speculative = false;
    bool enable_flash_nax_prefill = false;
    bool enable_gpu_verify = false;
    bool pld_needs_verifier = false;
    bool coupled = false;
    LinearNumericPolicy lin_policy = LinearNumericPolicy::Legacy;
    AttentionNumericPolicy attn_policy = AttentionNumericPolicy::Legacy;
    QwenPrefillOptions secondary_prefill_opts{};
    std::optional<std::filesystem::path> target_rotation_basis_path;
    std::string mtp_kv_dtype = "bf16";
    bool mtp_decoupled_kv_pool = false;
    bool prime_prefix_leases = false;
    std::size_t prime_lease_count = 40U;
  };
  [[nodiscard]] bool slot_initialized(std::size_t index) const noexcept {
    if (index == 0U) {
      return program != nullptr;
    }
    return (index - 1U) < extra_slots.size() &&
           extra_slots[index - 1U].program != nullptr;
  }
  enum class SlotBuildState : std::uint8_t {
    Unbuilt = 0,
    Building = 1,
    Staged = 2,
    Ready = 3,
  };
  static std::uint64_t slot_safety_reserve_bytes() noexcept {
    if (const char *env = std::getenv("OMLX_M5_SLOT_RESERVE_BYTES")) {
      char *end = nullptr;
      const unsigned long long v = std::strtoull(env, &end, 10);
      if (end != env) {
        return static_cast<std::uint64_t>(v);
      }
    }
    return 1ULL << 30; // 1 GiB default UMA safety reserve.
  }
  [[nodiscard]] std::uint64_t estimate_extra_slot_bytes() const noexcept {
    {
      std::scoped_lock lk(slot_builder_mutex);
      if (per_extra_slot_bytes > 0ULL) {
        return per_extra_slot_bytes;
      }
    }
    if (program != nullptr) {
      const auto &mp = program->memory_plan();
      const std::uint64_t kv_arena = program->current_kv_arena_bytes();
      const std::uint64_t total_non_kv =
          (mp.workspace_bytes + mp.state_bytes > kv_arena)
              ? (mp.workspace_bytes + mp.state_bytes - kv_arena)
              : 0ULL;
      if (config.is_qwen4_exp && config.hidden_size == 2048 &&
          config.num_experts == 256) {
        return std::max<std::uint64_t>(total_non_kv, 2400ULL << 20);
      }
      return total_non_kv;
    }
    return 0ULL;
  }
  void build_extra_slot_into(
      ExtraSlot &slot, std::size_t index,
      std::int64_t *prog_ctx_delta = nullptr,
      std::int64_t *draft_ctx_delta = nullptr) {
    (void)index;
    const std::uint64_t c0 = context.context_allocated_bytes();
    slot.program = std::make_unique<QwenForward>(
        context, weights, layers, config, lazy_slot_cfg.max_context,
        slot_libraries, slot_draft_config.target_layer_ids, false,
        lazy_slot_cfg.any_speculative, slot_route_override,
        slot_attention_split, slot_batch_enabled, slot_moe_override,
        lazy_slot_cfg.lin_policy, sampling_contract, lazy_slot_cfg.attn_policy,
        false, slot_kv_dtype, program.get(),
        lazy_slot_cfg.enable_flash_nax_prefill, 0U, merged_lora, bypass_lora,
        lazy_slot_cfg.secondary_prefill_opts,
        engram_external_weights.valid() ? &engram_external_weights : nullptr);
    if (prog_ctx_delta != nullptr) {
      *prog_ctx_delta +=
          std::int64_t(context.context_allocated_bytes()) - std::int64_t(c0);
    }
    if (slot_speculative) {
      if (slot_gpu_verify) {
        slot.verifier = std::make_unique<TargetGpuVerifier>(
            context, slot.program->verification_logits_buffer(),
            std::uint32_t(config.vocab_size), slot_libraries,
            sampling_contract);
      }
      const std::uint64_t dc0 = context.context_allocated_bytes();
      slot.draft = std::make_unique<DFlashForward>(
          context, draft_weights, slot_draft_config, lazy_slot_cfg.max_context,
          slot.program->embedding_weight(), slot.program->head_weight(),
          slot.program->feature_history(), slot_draft_libraries,
          lazy_slot_cfg.lin_policy, sampling_contract,
          lazy_slot_cfg.target_rotation_basis_path);
      sync_draft_target_ring(*slot.draft, slot.program->feature_ring_rows());
      if (draft_ctx_delta != nullptr) {
        *draft_ctx_delta +=
            std::int64_t(context.context_allocated_bytes()) - std::int64_t(dc0);
      }
    } else if (slot_mtp_enabled) {
      if (slot_gpu_verify) {
        slot.verifier = std::make_unique<TargetGpuVerifier>(
            context, slot.program->verification_logits_buffer(),
            std::uint32_t(config.vocab_size), slot_libraries,
            sampling_contract);
      }
      const MaterializedModel &active_mtp_weights =
          mtp_external_weights.valid() ? mtp_external_weights : weights;
      const std::optional<std::filesystem::path> slot_mtp_rotation_basis =
          (artifact_summary.spinquant_r1 &&
           (artifact_summary.spinquant_mtp_unrotated ||
            mtp_external_weights.valid()))
              ? lazy_slot_cfg.target_rotation_basis_path
              : std::nullopt;
      slot.mtp = std::make_unique<MtpForward>(
          context, active_mtp_weights, config, lazy_slot_cfg.max_context,
          slot.program->embedding_weight(), slot.program->head_weight(),
          slot.program->final_norm_weight(),
          slot.program->trunk_hidden_buffer(),
          slot.program->normalization_weight_offset(), slot_libraries,
          lazy_slot_cfg.lin_policy, sampling_contract,
          lazy_slot_cfg.mtp_kv_dtype, &layers, &weights,
          &program->trunk_hidden_buffer(),
          mtp_shared_kv_pages != 0U ? mtp.get() : nullptr, 0U,
          slot_mtp_rotation_basis, rope_scaling_config,
          lazy_slot_cfg.mtp_decoupled_kv_pool);
      if (mtp_shared_kv_pages != 0U && slot.mtp && mtp_kv_reclaimer_fn) {
        slot.mtp->set_kv_reclaimer(mtp_kv_reclaimer_fn);
      }
    } else if (lazy_slot_cfg.pld_needs_verifier && slot_gpu_verify) {
      slot.verifier = std::make_unique<TargetGpuVerifier>(
          context, slot.program->verification_logits_buffer(),
          std::uint32_t(config.vocab_size), slot_libraries, sampling_contract);
    }
  }
  void init_secondary_slot_core_locked(
      std::size_t index, std::int64_t *prog_ctx_delta = nullptr,
      std::int64_t *draft_ctx_delta = nullptr) {
    if (index == 0U || (index - 1U) >= extra_slots.size() ||
        extra_slots[index - 1U].program != nullptr) {
      return;
    }
    build_extra_slot_into(extra_slots[index - 1U], index, prog_ctx_delta,
                          draft_ctx_delta);
  }
  void init_slot_spec_bridge_locked(std::size_t s) {
    if (s >= slot_spec_bridges.size() || slot_spec_bridges[s].has_value() ||
        !slot_initialized(s)) {
      return;
    }
    auto *df = draft_at(s);
    auto *vf = verifier_at(s);
    if (df == nullptr || vf == nullptr || !vf->can_enqueue_select(true))
      return;
    const auto df_hb = df->handoff_buffers();
    const auto vf_hb = vf->handoff_buffers();
    const auto &q_toks = program_at(s).token_ids_buffer();
    if (!df_hb.sel_tokens || !df_hb.sel_ids || !df_hb.sel_probs ||
        !df_hb.sel_fallback || !vf_hb.proposal_tokens ||
        !vf_hb.proposal_ids || !vf_hb.proposal_q)
      return;
    SpecBridgeProfile sb;
    sb.selector_top_k = df_hb.selector_top_k;
    sb.max_proposal_k = vf_hb.max_proposal_k;
    detail::forward::Encoder e(
        context, slot_draft_libraries, 1U,
        "dflash.to.verify.handoff.s" + std::to_string(s) + ".v" +
            std::to_string(config.vocab_size));
    e.begin_stage("draft_to_verify_handoff");
    const DraftToVerifyHandoffParamsHost init_p{
        .vocab = std::uint32_t(config.vocab_size),
        .selector_top_k = sb.selector_top_k,
        .max_proposal_k = sb.max_proposal_k};
    const auto init_raw = std::as_bytes(std::span(&init_p, 1));
    auto &d = e.emit(
        "dflash_forward", "omlx_m5_draft_to_verify_handoff",
        {.width = 32U}, {.width = 32U},
        {detail::forward::Ref{df_hb.sel_tokens, 0ULL, df_hb.sel_tokens->size()},
         detail::forward::Ref{df_hb.sel_ids, 0ULL, df_hb.sel_ids->size()},
         detail::forward::Ref{df_hb.sel_probs, 0ULL, df_hb.sel_probs->size()},
         detail::forward::Ref{df_hb.sel_fallback, 0ULL,
                              df_hb.sel_fallback->size()},
         detail::forward::Ref{&q_toks, 0ULL, q_toks.size()},
         detail::forward::Ref{vf_hb.proposal_tokens, 0ULL,
                              vf_hb.proposal_tokens->size()},
         detail::forward::Ref{vf_hb.proposal_ids, 0ULL,
                              vf_hb.proposal_ids->size()},
         detail::forward::Ref{vf_hb.proposal_q, 0ULL,
                              vf_hb.proposal_q->size()}});
    sb.params_offset = e.dynamic(
        d, 8U, std::vector<std::byte>(init_raw.begin(), init_raw.end()));
    sb.profile = e.finish(true);
    if (sb.profile.icb.has_value()) {
      slot_spec_bridges[s] = std::move(sb);
    }
  }
  bool init_slot_tree_bridge_locked(std::size_t s) {
    if (s >= slot_tree_bridges.size() || !slot_initialized(s)) {
      return false;
    }
    if (slot_tree_bridges[s].has_value()) {
      return true;
    }
    auto &qw = program_at(s);
    auto *df = draft_at(s);
    auto *vf = verifier_at(s);
    if (!qw.supports_tree_verify() || df == nullptr ||
        !df->supports_tree_draft() || vf == nullptr)
      return false;
    const auto df_hb = df->handoff_buffers();
    const auto q_hb = qw.tree_handoff_buffers();
    if (!df_hb.sel_ids || !df_hb.sel_scores || !df_hb.sel_projected ||
        !df_hb.predecessor_codebook || !df_hb.successor_codebook ||
        !q_hb.tokens || !q_hb.tree_rows || !q_hb.rope_positions ||
        !q_hb.kv_positions || !q_hb.accepted_path ||
        df_hb.selector_rank == 0 || df_hb.selector_top_k == 0)
      return false;
    if (config.is_muse_glimmer_15_30b() &&
        muse15_s4_tree_mode() == Muse15TreeMode::Linear) {
      return false;
    }
    const bool is_q4 = qw.supports_q4_deferred_tree();
    const bool is_muse_opt_a =
        !is_q4 && qw.supports_muse_tree_option_a() &&
        muse15_s4_tree_mode() == Muse15TreeMode::OptionA;
    const bool use_opt_a_tree = is_q4 || is_muse_opt_a;
    SlotTreeBridge tb;
    tb.is_q4_tree = is_q4;
    tb.is_muse_opt_a = is_muse_opt_a;
    tb.selector_rank = df_hb.selector_rank;
    tb.selector_top_k = df_hb.selector_top_k;
    const std::uint32_t max_draft_rows = std::clamp<std::uint32_t>(
        std::uint32_t(df_hb.sel_ids->size() /
                      (std::max<std::uint64_t>(1ULL, tb.selector_top_k) *
                       4ULL)),
        8U, 16U);
    tb.draft_width = max_draft_rows;
    tb.edge_energies = std::make_unique<MetalBuffer>(
        context.make_buffer(15ULL * 16ULL * 16ULL * 4ULL));
    tb.edge_energies->zero();
    tb.edge_energies_ptr = tb.edge_energies.get();

    if (use_opt_a_tree) {
      tb.tree_obs = std::make_unique<MetalBuffer>(
          context.make_buffer(16ULL * sizeof(Qwen4TreeNodeObs)));
      tb.tree_obs->zero();
      tb.tree_obs_ptr = tb.tree_obs.get();
      tb.tree_cand_ids =
          std::make_unique<MetalBuffer>(context.make_buffer(320ULL * 4ULL));
      tb.tree_cand_ids->zero();
      tb.tree_cand_ids_ptr = tb.tree_cand_ids.get();
      tb.tree_cand_q =
          std::make_unique<MetalBuffer>(context.make_buffer(320ULL * 4ULL));
      tb.tree_cand_q->zero();
      tb.tree_cand_q_ptr = tb.tree_cand_q.get();
      tb.suffix_tokens =
          std::make_unique<MetalBuffer>(context.make_buffer(16ULL * 4ULL));
      tb.suffix_tokens->zero();
      tb.suffix_tokens_ptr = tb.suffix_tokens.get();
      tb.suffix_scores =
          std::make_unique<MetalBuffer>(context.make_buffer(64ULL * 4ULL));
      tb.suffix_scores->zero();
      tb.suffix_scores_ptr = tb.suffix_scores.get();
      vf->bind_q4_tree_inputs(q_hb.tokens, q_hb.tree_rows, tb.tree_obs_ptr,
                              tb.tree_cand_ids_ptr, tb.tree_cand_q_ptr,
                              q_hb.accepted_path);
      if (!vf->can_enqueue_q4_tree_select(true))
        return false;
    } else {
      vf->bind_tree_inputs(q_hb.tokens, q_hb.tree_rows, q_hb.accepted_path);
      if (!vf->can_enqueue_tree_select(true))
        return false;
    }
    const auto vf_hb = vf->tree_handoff_buffers();
    if (!vf_hb.sample_rows || !vf_hb.tree_meta)
      return false;
    if (((is_q4 && !q4_s10_r7_draft_ahead_disabled()) ||
         (is_muse_opt_a && !muse15_s4_draft_ahead_disabled())) &&
        vf_hb.meta != nullptr && vf_hb.licensed != nullptr &&
        q_hb.verify_features != nullptr && q_hb.accepted_path != nullptr) {
      df->bind_q4_tree_draft_ahead(DFlashTreeAheadInputs{
          .verifier_meta = vf_hb.meta,
          .verifier_licensed = vf_hb.licensed,
          .accepted_path_slots = q_hb.accepted_path,
          .verify_features = q_hb.verify_features,
          .verify_features_offset = q_hb.verify_features_offset,
          .verify_features_bytes = q_hb.verify_features_bytes,
          .verify_max_rows = 16U,
      });
    }

    detail::forward::Encoder e(
        context, slot_draft_libraries, 16U,
        std::string(is_q4 ? "dflash.q4.hybrid.tree16.s"
                          : (is_muse_opt_a ? "dflash.muse.opt_a.hybrid.tree16.s"
                                           : "dflash.hybrid.tree16.s")) +
            std::to_string(s) + ".w" +
            std::to_string(max_draft_rows) + ".k" +
            std::to_string(tb.selector_top_k) + ".v" +
            std::to_string(config.vocab_size));
    e.begin_stage("selector_tree_edges");
    const SelectorTreeEdgesParamsHost init_ep{
        .vocab = std::uint32_t(config.vocab_size),
        .rank = tb.selector_rank,
        .top_k = tb.selector_top_k,
        .width = max_draft_rows,
    };
    const auto ep_raw = std::as_bytes(std::span(&init_ep, 1));
    auto &ed = e.emit(
        "dflash_forward", "omlx_m5_selector_tree_edges",
        {.width = 256ULL,
         .height = std::uint64_t(max_draft_rows - 1U) * 16ULL},
        {.width = 256ULL},
        {detail::forward::Ref{df_hb.sel_ids, 0ULL, df_hb.sel_ids->size()},
         detail::forward::Ref{df_hb.sel_scores, 0ULL, df_hb.sel_scores->size()},
         detail::forward::Ref{df_hb.sel_projected, 0ULL,
                              df_hb.sel_projected->size()},
         detail::forward::Ref{df_hb.predecessor_codebook,
                              df_hb.predecessor_offset,
                              df_hb.predecessor_bytes},
         detail::forward::Ref{df_hb.successor_codebook, df_hb.successor_offset,
                              df_hb.successor_bytes},
         detail::forward::Ref{tb.edge_energies.get(), 0ULL,
                              tb.edge_energies->size()}});
    tb.edges_params_offset = e.dynamic(
        ed, 6U, std::vector<std::byte>(ep_raw.begin(), ep_raw.end()));

    if (is_muse_opt_a) {
      e.begin_stage("muse_build_hybrid_tree16_option_a");
      const Qwen4HybridTreeBuildParams init_bp{};
      const auto bp_raw = std::as_bytes(std::span(&init_bp, 1));
      auto &bt = e.emit(
          "dflash_forward", "omlx_m5_muse_build_hybrid_tree16_option_a",
          {.width = 32ULL, .height = 1ULL}, {.width = 32ULL},
          {detail::forward::Ref{df_hb.sel_ids, 0ULL, df_hb.sel_ids->size()},
           detail::forward::Ref{df_hb.sel_scores, 0ULL,
                                df_hb.sel_scores->size()},
           detail::forward::Ref{tb.edge_energies.get(), 0ULL,
                                tb.edge_energies->size()},
           detail::forward::Ref{tb.suffix_tokens.get(), 0ULL,
                                tb.suffix_tokens->size()},
           detail::forward::Ref{tb.suffix_scores.get(), 0ULL,
                                tb.suffix_scores->size()},
           detail::forward::Ref{q_hb.tokens, 0ULL, q_hb.tokens->size()},
           detail::forward::Ref{q_hb.tree_rows, 0ULL, q_hb.tree_rows->size()},
           detail::forward::Ref{vf_hb.tree_meta, 0ULL, vf_hb.tree_meta->size()},
           detail::forward::Ref{tb.tree_obs.get(), 0ULL, tb.tree_obs->size()},
           detail::forward::Ref{vf_hb.sample_rows, 0ULL,
                                vf_hb.sample_rows->size()},
           detail::forward::Ref{tb.tree_cand_ids.get(), 0ULL,
                                tb.tree_cand_ids->size()},
           detail::forward::Ref{tb.tree_cand_q.get(), 0ULL,
                                tb.tree_cand_q->size()},
           detail::forward::Ref{q_hb.rope_positions, 0ULL,
                                q_hb.rope_positions->size()}});
      tb.build_params_offset = e.dynamic(
          bt, 13U, std::vector<std::byte>(bp_raw.begin(), bp_raw.end()));
    } else if (is_q4) {
      e.begin_stage("q4_build_hybrid_tree16");
      const Qwen4HybridTreeBuildParams init_bp{};
      const auto bp_raw = std::as_bytes(std::span(&init_bp, 1));
      auto &bt = e.emit(
          "dflash_forward", "omlx_m5_q4_build_hybrid_tree16",
          {.width = 32ULL, .height = 1ULL}, {.width = 32ULL},
          {detail::forward::Ref{df_hb.sel_ids, 0ULL, df_hb.sel_ids->size()},
           detail::forward::Ref{df_hb.sel_scores, 0ULL,
                                df_hb.sel_scores->size()},
           detail::forward::Ref{tb.edge_energies.get(), 0ULL,
                                tb.edge_energies->size()},
           detail::forward::Ref{tb.suffix_tokens.get(), 0ULL,
                                tb.suffix_tokens->size()},
           detail::forward::Ref{tb.suffix_scores.get(), 0ULL,
                                tb.suffix_scores->size()},
           detail::forward::Ref{q_hb.tokens, 0ULL, q_hb.tokens->size()},
           detail::forward::Ref{q_hb.tree_rows, 0ULL, q_hb.tree_rows->size()},
           detail::forward::Ref{vf_hb.tree_meta, 0ULL, vf_hb.tree_meta->size()},
           detail::forward::Ref{tb.tree_obs.get(), 0ULL, tb.tree_obs->size()},
           detail::forward::Ref{vf_hb.sample_rows, 0ULL,
                                vf_hb.sample_rows->size()},
           detail::forward::Ref{tb.tree_cand_ids.get(), 0ULL,
                                tb.tree_cand_ids->size()},
           detail::forward::Ref{tb.tree_cand_q.get(), 0ULL,
                                tb.tree_cand_q->size()}});
      tb.build_params_offset = e.dynamic(
          bt, 12U, std::vector<std::byte>(bp_raw.begin(), bp_raw.end()));
    } else {
      e.begin_stage("selector_build_hybrid_tree16");
      const HybridTreeBuildParams init_bp{};
      const auto bp_raw = std::as_bytes(std::span(&init_bp, 1));
      auto &bt = e.emit(
          "dflash_forward", "omlx_m5_selector_build_hybrid_tree16",
          {.width = 32ULL, .height = 1ULL}, {.width = 32ULL},
          {detail::forward::Ref{df_hb.sel_ids, 0ULL, df_hb.sel_ids->size()},
           detail::forward::Ref{tb.edge_energies.get(), 0ULL,
                                tb.edge_energies->size()},
           detail::forward::Ref{q_hb.tokens, 0ULL, q_hb.tokens->size()},
           detail::forward::Ref{q_hb.tree_rows, 0ULL, q_hb.tree_rows->size()},
           detail::forward::Ref{q_hb.rope_positions, 0ULL,
                                q_hb.rope_positions->size()},
           detail::forward::Ref{q_hb.kv_positions, 0ULL,
                                q_hb.kv_positions->size()},
           detail::forward::Ref{vf_hb.sample_rows, 0ULL,
                                vf_hb.sample_rows->size()},
           detail::forward::Ref{vf_hb.tree_meta, 0ULL,
                                vf_hb.tree_meta->size()}});
      tb.build_params_offset = e.dynamic(
          bt, 8U, std::vector<std::byte>(bp_raw.begin(), bp_raw.end()));
    }
    tb.profile = e.finish(true);
    if (tb.profile.icb.has_value()) {
      slot_tree_bridges[s] = std::move(tb);
      return true;
    }
    return false;
  }
  // [MODEL:Qwen4-35B-A3B] Secondary v2 draft bridges on slot 0.
  void init_slot0_spec_bridge_v2_locked() {
    if (slot0_spec_bridge_v2.has_value() || draft_v2 == nullptr ||
        !slot_initialized(0U)) {
      return;
    }
    auto *df = draft_v2.get();
    auto *vf = verifier_at(0U);
    if (vf == nullptr || !vf->can_enqueue_select(true))
      return;
    const auto df_hb = df->handoff_buffers();
    const auto vf_hb = vf->handoff_buffers();
    const auto &q_toks = program_at(0U).token_ids_buffer();
    if (!df_hb.sel_tokens || !df_hb.sel_ids || !df_hb.sel_probs ||
        !df_hb.sel_fallback || !vf_hb.proposal_tokens ||
        !vf_hb.proposal_ids || !vf_hb.proposal_q)
      return;
    SpecBridgeProfile sb;
    sb.selector_top_k = df_hb.selector_top_k;
    sb.max_proposal_k = vf_hb.max_proposal_k;
    detail::forward::Encoder e(
        context, slot_draft_libraries, 1U,
        "dflash.to.verify.handoff.s0.v2.v" +
            std::to_string(config.vocab_size));
    e.begin_stage("draft_to_verify_handoff");
    const DraftToVerifyHandoffParamsHost init_p{
        .vocab = std::uint32_t(config.vocab_size),
        .selector_top_k = sb.selector_top_k,
        .max_proposal_k = sb.max_proposal_k};
    const auto init_raw = std::as_bytes(std::span(&init_p, 1));
    auto &d = e.emit(
        "dflash_forward", "omlx_m5_draft_to_verify_handoff",
        {.width = 32U}, {.width = 32U},
        {detail::forward::Ref{df_hb.sel_tokens, 0ULL, df_hb.sel_tokens->size()},
         detail::forward::Ref{df_hb.sel_ids, 0ULL, df_hb.sel_ids->size()},
         detail::forward::Ref{df_hb.sel_probs, 0ULL, df_hb.sel_probs->size()},
         detail::forward::Ref{df_hb.sel_fallback, 0ULL,
                              df_hb.sel_fallback->size()},
         detail::forward::Ref{&q_toks, 0ULL, q_toks.size()},
         detail::forward::Ref{vf_hb.proposal_tokens, 0ULL,
                              vf_hb.proposal_tokens->size()},
         detail::forward::Ref{vf_hb.proposal_ids, 0ULL,
                              vf_hb.proposal_ids->size()},
         detail::forward::Ref{vf_hb.proposal_q, 0ULL,
                              vf_hb.proposal_q->size()}});
    sb.params_offset = e.dynamic(
        d, 8U, std::vector<std::byte>(init_raw.begin(), init_raw.end()));
    sb.profile = e.finish(true);
    if (sb.profile.icb.has_value()) {
      slot0_spec_bridge_v2 = std::move(sb);
    }
  }
  bool init_slot0_tree_bridge_v2_locked() {
    if (slot0_tree_bridge_v2.has_value()) {
      return true;
    }
    if (draft_v2 == nullptr || slot_tree_bridges.empty() ||
        !slot_tree_bridges[0].has_value() || !slot_initialized(0U)) {
      return false;
    }
    auto &primary_tb = *slot_tree_bridges[0];
    if (!primary_tb.is_q4_tree || !primary_tb.edge_energies_ptr ||
        !primary_tb.tree_obs_ptr || !primary_tb.tree_cand_ids_ptr ||
        !primary_tb.tree_cand_q_ptr || !primary_tb.suffix_tokens_ptr ||
        !primary_tb.suffix_scores_ptr) {
      return false;
    }
    auto &qw = program_at(0U);
    auto *df = draft_v2.get();
    auto *vf = verifier_at(0U);
    if (!qw.supports_tree_verify() || !df->supports_tree_draft() ||
        vf == nullptr || !vf->can_enqueue_q4_tree_select(true)) {
      return false;
    }
    const auto df_hb = df->handoff_buffers();
    const auto q_hb = qw.tree_handoff_buffers();
    const auto vf_hb = vf->tree_handoff_buffers();
    if (!df_hb.sel_ids || !df_hb.sel_scores || !df_hb.sel_projected ||
        !df_hb.predecessor_codebook || !df_hb.successor_codebook ||
        !q_hb.tokens || !q_hb.tree_rows || !q_hb.accepted_path ||
        !vf_hb.sample_rows || !vf_hb.tree_meta ||
        df_hb.selector_rank == 0 || df_hb.selector_top_k == 0) {
      return false;
    }
    SlotTreeBridge tb;
    tb.is_q4_tree = true;
    tb.selector_rank = df_hb.selector_rank;
    tb.selector_top_k = df_hb.selector_top_k;
    const std::uint32_t max_draft_rows = std::clamp<std::uint32_t>(
        std::uint32_t(df_hb.sel_ids->size() /
                      (std::max<std::uint64_t>(1ULL, tb.selector_top_k) *
                       4ULL)),
        8U, 16U);
    tb.draft_width = max_draft_rows;
    // Share scratch buffers owned by slot_tree_bridges[0] so TargetGpuVerifier never rebinds.
    tb.edge_energies_ptr = primary_tb.edge_energies_ptr;
    tb.tree_obs_ptr = primary_tb.tree_obs_ptr;
    tb.tree_cand_ids_ptr = primary_tb.tree_cand_ids_ptr;
    tb.tree_cand_q_ptr = primary_tb.tree_cand_q_ptr;
    tb.suffix_tokens_ptr = primary_tb.suffix_tokens_ptr;
    tb.suffix_scores_ptr = primary_tb.suffix_scores_ptr;

    if (!q4_s10_r7_draft_ahead_disabled() && vf_hb.meta != nullptr &&
        vf_hb.licensed != nullptr && q_hb.verify_features != nullptr &&
        q_hb.accepted_path != nullptr) {
      df->bind_q4_tree_draft_ahead(DFlashTreeAheadInputs{
          .verifier_meta = vf_hb.meta,
          .verifier_licensed = vf_hb.licensed,
          .accepted_path_slots = q_hb.accepted_path,
          .verify_features = q_hb.verify_features,
          .verify_features_offset = q_hb.verify_features_offset,
          .verify_features_bytes = q_hb.verify_features_bytes,
          .verify_max_rows = 16U,
      });
    }

    detail::forward::Encoder e(
        context, slot_draft_libraries, 16U,
        "dflash.q4.hybrid.tree16.s0.v2.w" + std::to_string(max_draft_rows) +
            ".k" + std::to_string(tb.selector_top_k) + ".v" +
            std::to_string(config.vocab_size));
    e.begin_stage("selector_tree_edges");
    const SelectorTreeEdgesParamsHost init_ep{
        .vocab = std::uint32_t(config.vocab_size),
        .rank = tb.selector_rank,
        .top_k = tb.selector_top_k,
        .width = max_draft_rows,
    };
    const auto ep_raw = std::as_bytes(std::span(&init_ep, 1));
    auto &ed = e.emit(
        "dflash_forward", "omlx_m5_selector_tree_edges",
        {.width = 256ULL,
         .height = std::uint64_t(max_draft_rows - 1U) * 16ULL},
        {.width = 256ULL},
        {detail::forward::Ref{df_hb.sel_ids, 0ULL, df_hb.sel_ids->size()},
         detail::forward::Ref{df_hb.sel_scores, 0ULL, df_hb.sel_scores->size()},
         detail::forward::Ref{df_hb.sel_projected, 0ULL,
                              df_hb.sel_projected->size()},
         detail::forward::Ref{df_hb.predecessor_codebook,
                              df_hb.predecessor_offset,
                              df_hb.predecessor_bytes},
         detail::forward::Ref{df_hb.successor_codebook, df_hb.successor_offset,
                              df_hb.successor_bytes},
         detail::forward::Ref{tb.edge_energies_ptr, 0ULL,
                              tb.edge_energies_ptr->size()}});
    tb.edges_params_offset = e.dynamic(
        ed, 6U, std::vector<std::byte>(ep_raw.begin(), ep_raw.end()));

    e.begin_stage("q4_build_hybrid_tree16");
    const Qwen4HybridTreeBuildParams init_bp{};
    const auto bp_raw = std::as_bytes(std::span(&init_bp, 1));
    auto &bt = e.emit(
        "dflash_forward", "omlx_m5_q4_build_hybrid_tree16",
        {.width = 32ULL, .height = 1ULL}, {.width = 32ULL},
        {detail::forward::Ref{df_hb.sel_ids, 0ULL, df_hb.sel_ids->size()},
         detail::forward::Ref{df_hb.sel_scores, 0ULL, df_hb.sel_scores->size()},
         detail::forward::Ref{tb.edge_energies_ptr, 0ULL,
                              tb.edge_energies_ptr->size()},
         detail::forward::Ref{tb.suffix_tokens_ptr, 0ULL,
                              tb.suffix_tokens_ptr->size()},
         detail::forward::Ref{tb.suffix_scores_ptr, 0ULL,
                              tb.suffix_scores_ptr->size()},
         detail::forward::Ref{q_hb.tokens, 0ULL, q_hb.tokens->size()},
         detail::forward::Ref{q_hb.tree_rows, 0ULL, q_hb.tree_rows->size()},
         detail::forward::Ref{vf_hb.tree_meta, 0ULL, vf_hb.tree_meta->size()},
         detail::forward::Ref{tb.tree_obs_ptr, 0ULL, tb.tree_obs_ptr->size()},
         detail::forward::Ref{vf_hb.sample_rows, 0ULL,
                              vf_hb.sample_rows->size()},
         detail::forward::Ref{tb.tree_cand_ids_ptr, 0ULL,
                              tb.tree_cand_ids_ptr->size()},
         detail::forward::Ref{tb.tree_cand_q_ptr, 0ULL,
                              tb.tree_cand_q_ptr->size()}});
    tb.build_params_offset = e.dynamic(
        bt, 12U, std::vector<std::byte>(bp_raw.begin(), bp_raw.end()));

    tb.profile = e.finish(true);
    if (tb.profile.icb.has_value()) {
      slot0_tree_bridge_v2 = std::move(tb);
      return true;
    }
    return false;
  }
  void refresh_batch_samplers_locked() {
    if (!slot_batch_enabled) {
      return;
    }
    std::vector<QwenForward *> rows;
    rows.reserve(occupied.size());
    for (std::size_t i = 0; i < occupied.size(); ++i) {
      rows.push_back(slot_initialized(i) ? &program_at(i) : program.get());
    }
    coupled_batch_sampler.reset();
    shared_head.reset();
    batch_sampler.reset();
    if (lazy_slot_cfg.coupled) {
      coupled_batch_sampler = std::make_unique<CoupledBatchSampler>(
          context, rows, slot_libraries);
      if (shared_head_enabled) {
        shared_head = std::make_unique<SharedHeadProjection>(context, rows,
                                                             slot_libraries);
      }
    } else {
      batch_sampler = std::make_unique<NativeBatchSampler>(
          context, rows, slot_libraries, lazy_slot_cfg.max_context);
    }
  }
  void ensure_slot_tree_ready_on_owner(std::size_t s) {
    if (s == 0U || !slot_initialized(s) || !slot_speculative) {
      return;
    }
    auto &prog = program_at(s);
    if (!prog.tree_verify_eligible()) {
      return;
    }
    bool changed = false;
    if (!prog.supports_tree_verify()) {
      prog.ensure_tree_verify_ready();
      changed = true;
    }
    if (slot_tree_bridges.size() < occupied.size()) {
      slot_tree_bridges.resize(occupied.size());
    }
    if (s < slot_tree_bridges.size() && !slot_tree_bridges[s].has_value() &&
        context.capabilities().profile.compute_icb_eligible &&
        std::filesystem::is_regular_file(
            slot_draft_libraries / "omlx_m5_dflash_forward.metallib")) {
      (void)init_slot_tree_bridge_locked(s);
      changed = true;
    }
    if (changed) {
      refresh_live_rigid_uma_bytes();
      recompute_effective_uma_gauges();
    }
  }
  bool check_headroom_for_extra_slot(std::uint64_t *out_shortfall = nullptr,
                                     bool *out_recommend_mmap = nullptr,
                                     std::vector<ExternalMemoryProcess> *out_procs = nullptr,
                                     std::string *out_warning = nullptr) {
    const std::uint64_t est_slot = estimate_extra_slot_bytes();
    const std::uint64_t reserve = slot_safety_reserve_bytes();
    const std::uint64_t need_bytes = est_slot + reserve;
    auto available_headroom =
        [&](const UmaMemorySnapshot &snap) -> std::optional<std::uint64_t> {
      if (snap.host_guard_enabled) {
        return std::min(snap.free_headroom_bytes,
                        snap.host_free_headroom_bytes);
      }
      if (snap.effective_budget_bytes > 0ULL || snap.total_budget_bytes > 0ULL) {
        return snap.free_headroom_bytes;
      }
      return std::nullopt;
    };
    auto has_pressure = [&](const UmaMemorySnapshot &snap) -> bool {
      if (snap.pressure_level >= UmaPressureLevel::Soft) {
        return true;
      }
      if (const auto avail = available_headroom(snap);
          avail.has_value() && *avail < need_bytes) {
        return true;
      }
      if (configured_memory_budget_bytes > 0ULL) {
        const std::uint64_t cur_ctx = context.context_allocated_bytes();
        if (cur_ctx + need_bytes > configured_memory_budget_bytes) {
          return true;
        }
      }
      return false;
    };
    if (uma_arbiter != nullptr) {
      UmaMemorySnapshot snap = uma_arbiter->snapshot();
      if (has_pressure(snap)) {
        (void)uma_arbiter->reclaim_warm(need_bytes, /*async_allowed=*/false);
        snap = uma_arbiter->snapshot();
      }
      if (has_pressure(snap)) {
        std::uint64_t shortfall = 0ULL;
        if (const auto avail = available_headroom(snap);
            avail.has_value() && *avail < need_bytes) {
          shortfall = need_bytes - *avail;
        } else if (configured_memory_budget_bytes > 0ULL) {
          const std::uint64_t cur_ctx = context.context_allocated_bytes();
          const std::uint64_t req_tot = cur_ctx + need_bytes;
          shortfall = (req_tot > configured_memory_budget_bytes)
                          ? (req_tot - configured_memory_budget_bytes)
                          : reserve;
        } else {
          shortfall = need_bytes;
        }
        bool ple_resident = false;
        std::uint64_t ple_res_bytes = 0ULL;
        if (config.is_qwen4_exp) {
          for (const auto &layer : layers.layers()) {
            if (!layer.ple) continue;
            const auto &table = *layer.ple;
            const MaterializedModel &ple_w =
                table.from_external_engram ? engram_external_weights : weights;
            if (ple_w.valid() &&
                ple_w.has_object(table.shards.front().object_id)) {
              ple_resident = true;
              ple_res_bytes +=
                  table.shards.back().end_row * table.row_bytes();
            }
          }
        }
        const bool rec_mmap = ple_resident && ple_res_bytes >= shortfall;
        auto procs = sample_top_external_memory_processes(
            3U, uma_arbiter->tracked_pids());
        const double short_gib = double(shortfall) / double(1ULL << 30);
        char buf[256];
        std::snprintf(
            buf, sizeof(buf),
            "Insufficient UMA headroom to expand slot (shortfall %.2f GiB)%s",
            short_gib,
            rec_mmap ? "; consider switching PLE residency to mmap" : "");
        if (out_shortfall) *out_shortfall = shortfall;
        if (out_recommend_mmap) *out_recommend_mmap = rec_mmap;
        if (out_procs) *out_procs = procs;
        if (out_warning) *out_warning = buf;
        {
          std::scoped_lock lk(slot_builder_mutex);
          slot_memory_capped = true;
          slot_shortfall_bytes = shortfall;
          slot_recommend_mmap_ple = rec_mmap;
          top_external_processes = std::move(procs);
          slot_capacity_warning = buf;
          last_cap_probe_at = std::chrono::steady_clock::now();
        }
        return false;
      }
    }
    {
      std::scoped_lock lk(slot_builder_mutex);
      slot_memory_capped = false;
      slot_shortfall_bytes = 0ULL;
      slot_recommend_mmap_ple = false;
      slot_capacity_warning.clear();
      top_external_processes.clear();
    }
    return true;
  }
  void slot_builder_worker_loop() {
    for (;;) {
      std::size_t pick = 0U;
      {
        std::unique_lock lk(slot_builder_mutex);
        slot_builder_cv.wait(lk, [this] {
          if (slot_builder_stop.load(std::memory_order_acquire)) {
            return true;
          }
          if (slot_memory_capped) {
            return false;
          }
          const std::size_t limit =
              std::min(desired_total_slots, slot_states.size());
          std::size_t inflight = 0U;
          for (std::size_t s = 1U; s < slot_states.size(); ++s) {
            if (slot_states[s] == SlotBuildState::Building) {
              ++inflight;
            }
          }
          if (!pso_primed && inflight >= 1U) {
            return false;
          }
          for (std::size_t s = 1U; s < limit; ++s) {
            if (slot_states[s] == SlotBuildState::Unbuilt) {
              return true;
            }
          }
          return false;
        });
        if (slot_builder_stop.load(std::memory_order_acquire)) {
          return;
        }
        const std::size_t limit =
            std::min(desired_total_slots, slot_states.size());
        for (std::size_t s = 1U; s < limit; ++s) {
          if (slot_states[s] == SlotBuildState::Unbuilt) {
            pick = s;
            slot_states[s] = SlotBuildState::Building;
            break;
          }
        }
      }
      if (pick == 0U) {
        continue;
      }
      if (!check_headroom_for_extra_slot()) {
        std::function<void()> cb;
        {
          std::scoped_lock lk(slot_builder_mutex);
          if (pick < slot_states.size() &&
              slot_states[pick] == SlotBuildState::Building) {
            slot_states[pick] = SlotBuildState::Unbuilt;
          }
          cb = slot_ready_cb;
        }
        if (cb) cb();
        continue;
      }
      ExtraSlot local_slot;
      const std::uint64_t before_ctx = context.context_allocated_bytes();
      bool ok = false;
      try {
        build_extra_slot_into(local_slot, pick);
        ok = (local_slot.program != nullptr);
      } catch (const std::exception &ex) {
        const std::uint64_t est = estimate_extra_slot_bytes();
        std::fprintf(stderr,
                     "[miv][slot_builder] slot %zu build exception: %s\n",
                     pick, ex.what());
        std::scoped_lock lk(slot_builder_mutex);
        slot_memory_capped = true;
        slot_shortfall_bytes = est;
        slot_capacity_warning =
            std::string("Secondary slot build failed: ") + ex.what();
        last_cap_probe_at = std::chrono::steady_clock::now();
      } catch (...) {
        const std::uint64_t est = estimate_extra_slot_bytes();
        std::fprintf(stderr,
                     "[miv][slot_builder] slot %zu build unknown exception\n",
                     pick);
        std::scoped_lock lk(slot_builder_mutex);
        slot_memory_capped = true;
        slot_shortfall_bytes = est;
        slot_capacity_warning = "Secondary slot build failed: unknown error";
        last_cap_probe_at = std::chrono::steady_clock::now();
      }
      const std::uint64_t after_ctx = context.context_allocated_bytes();
      std::function<void()> cb;
      {
        std::scoped_lock lk(slot_builder_mutex);
        if (ok && (pick - 1U) < staged_extra_slots.size()) {
          staged_extra_slots[pick - 1U] = std::move(local_slot);
          slot_states[pick] = SlotBuildState::Staged;
          if (after_ctx > before_ctx) {
            per_extra_slot_bytes = after_ctx - before_ctx;
          }
          if (pick == 1U) {
            pso_primed = true;
          }
          has_staged_slots.store(true, std::memory_order_release);
          cb = slot_ready_cb;
        } else {
          if (pick < slot_states.size() &&
              slot_states[pick] == SlotBuildState::Building) {
            slot_states[pick] = SlotBuildState::Unbuilt;
          }
          cb = slot_ready_cb;
        }
      }
      slot_builder_cv.notify_all();
      if (cb) {
        cb();
      }
    }
  }
  void ensure_slot_builder_threads_started_locked() {
    if (slot_builder_stop.load(std::memory_order_acquire) ||
        slot_states.size() <= 1U || !slot_builder_threads.empty()) {
      return;
    }
    const std::size_t n_threads =
        std::min<std::size_t>(4U, slot_states.size() - 1U);
    slot_builder_threads.reserve(n_threads);
    for (std::size_t i = 0; i < n_threads; ++i) {
      slot_builder_threads.emplace_back([this] { slot_builder_worker_loop(); });
    }
  }
  void stop_slot_builder() noexcept {
    slot_builder_stop.store(true, std::memory_order_release);
    slot_builder_cv.notify_all();
    std::vector<std::thread> to_join;
    {
      std::scoped_lock lk(slot_builder_mutex);
      to_join.swap(slot_builder_threads);
    }
    for (auto &t : to_join) {
      if (t.joinable()) {
        t.join();
      }
    }
    std::vector<ExtraSlot> staged_discard;
    {
      std::scoped_lock lk(slot_builder_mutex);
      staged_discard.swap(staged_extra_slots);
    }
    staged_discard.clear();
  }
  [[nodiscard]] std::size_t ready_slot_capacity() const noexcept {
    std::scoped_lock lk(slot_builder_mutex);
    std::size_t n = 0U;
    for (const auto st : slot_states) {
      if (st == SlotBuildState::Ready) {
        ++n;
      }
    }
    return std::max<std::size_t>(1U, n);
  }
  void request_slot_expansion(std::size_t target_slots,
                              bool force_clear_cap = false) {
    if (slot_states.size() <= 1U) {
      return;
    }
    ensure_kv_awake_on_start();
    const std::size_t clamped = std::clamp<std::size_t>(
        target_slots == 0U ? slot_states.size() : target_slots, 1U,
        slot_states.size());
    {
      std::scoped_lock lk(slot_builder_mutex);
      if (clamped > desired_total_slots) {
        desired_total_slots = clamped;
      }
      if (slot_memory_capped) {
        const auto now = std::chrono::steady_clock::now();
        if (force_clear_cap ||
            now - last_cap_probe_at >= std::chrono::seconds(10)) {
          slot_memory_capped = false;
        }
      }
      ensure_slot_builder_threads_started_locked();
    }
    slot_builder_cv.notify_all();
  }
  std::size_t commit_staged_slots_on_owner() {
    const std::uint64_t pending_shrink =
        pending_off_owner_slot_shrink_bytes.exchange(0ULL,
                                                     std::memory_order_acq_rel);
    if (pending_shrink > 0ULL) {
      (void)shrink_idle_secondary_slots_on_owner(pending_shrink);
    }
    if (!has_staged_slots.load(std::memory_order_acquire)) {
      return 0U;
    }
    std::vector<std::pair<std::size_t, ExtraSlot>> committed;
    {
      std::scoped_lock lk(slot_builder_mutex);
      for (std::size_t s = 1U; s < slot_states.size(); ++s) {
        if (slot_states[s] == SlotBuildState::Staged &&
            (s - 1U) < staged_extra_slots.size() &&
            staged_extra_slots[s - 1U].program != nullptr) {
          committed.emplace_back(s, std::move(staged_extra_slots[s - 1U]));
          staged_extra_slots[s - 1U] = {};
          slot_states[s] = SlotBuildState::Ready;
        }
      }
      has_staged_slots.store(false, std::memory_order_release);
    }
    if (committed.empty()) {
      return 0U;
    }
    std::scoped_lock init_lock(slot_init_mutex);
    for (auto &[s, es] : committed) {
      extra_slots.at(s - 1U) = std::move(es);
      auto &slot = extra_slots.at(s - 1U);
      if (slot.program) {
        slot.program->bind_execution_identity(execution_identity);
        if (lazy_slot_cfg.prime_prefix_leases) {
          if (auto *pool = slot.program->kv_page_pool()) {
            (void)pool->prime_prefix_lease_storage(
                lazy_slot_cfg.prime_lease_count);
          }
        }
        if (bypass_lora != nullptr) {
          lora_buffer_bytes += slot.program->lora_scratch_bytes();
        }
      }
      if (slot_speculative &&
          context.capabilities().profile.compute_icb_eligible &&
          std::filesystem::is_regular_file(
              slot_draft_libraries / "omlx_m5_dflash_forward.metallib")) {
        if (slot_spec_bridges.size() < occupied.size()) {
          slot_spec_bridges.resize(occupied.size());
        }
        init_slot_spec_bridge_locked(s);
      }
    }
    // Hoist batch sampler rebuild once per commit wave.
    refresh_batch_samplers_locked();
    refresh_live_rigid_uma_bytes();
    recompute_effective_uma_gauges();
    refresh_slot_kv_uma_accounting();
    return committed.size();
  }
  SlotControlReport shrink_idle_secondary_slots_on_owner(
      std::uint64_t target_free_bytes) {
    SlotControlReport rep;
    rep.action = "shrink_idle";
    rep.configured_max_concurrency = std::int32_t(occupied.size());
    const std::uint64_t before_alloc = context.context_allocated_bytes();
    {
      std::scoped_lock lk(slot_builder_mutex);
      std::size_t active_n = 1U;
      for (std::size_t s = 1U; s < occupied.size(); ++s) {
        if (occupied[s]) {
          ++active_n;
        }
      }
      desired_total_slots = std::min(desired_total_slots, active_n);
    }
    std::int32_t shrunk = 0;
    std::vector<ExtraSlot> to_destroy;
    {
      std::scoped_lock init_lock(slot_init_mutex);
      std::scoped_lock occ_lock(uma_reclaim_mutex);
      for (std::size_t s = occupied.size(); s > 1U; --s) {
        const std::size_t idx = s - 1U;
        if (occupied[idx] || !slot_initialized(idx)) {
          continue;
        }
        if (idx < slot_actkv_managers.size() &&
            slot_actkv_managers[idx] != nullptr) {
          harvest_cold_page_writes(idx, /*wait_all=*/true);
          std::scoped_lock cold_lock(kv_accel_cold_mutex);
          slot_actkv_managers[idx]->reset();
        }
        program_at(idx).reset();
        if (idx < slot_dflash_prefix.size()) {
          slot_dflash_prefix[idx] = {};
        }
        if (idx < slot_mtp_post_frontier.size()) {
          slot_mtp_think_frontier[idx].clear();
          slot_mtp_post_frontier[idx].clear();
        }
        if (idx < slot_rolling_think_anchor_ids.size()) {
          slot_rolling_think_anchor_ids[idx] = 0ULL;
          slot_rolling_post_ids[idx] = 0ULL;
        }
        if (idx < slot_spec_bridges.size()) {
          slot_spec_bridges[idx].reset();
        }
        if (idx < slot_tree_bridges.size()) {
          slot_tree_bridges[idx].reset();
        }
        if (bypass_lora != nullptr && extra_slots[idx - 1U].program) {
          const std::uint64_t sb =
              extra_slots[idx - 1U].program->lora_scratch_bytes();
          lora_buffer_bytes =
              (lora_buffer_bytes > sb) ? (lora_buffer_bytes - sb) : 0ULL;
        }
        to_destroy.push_back(std::move(extra_slots[idx - 1U]));
        extra_slots[idx - 1U] = {};
        {
          std::scoped_lock lk(slot_builder_mutex);
          if (idx < slot_states.size()) {
            slot_states[idx] = SlotBuildState::Unbuilt;
          }
        }
        ++shrunk;
        if (target_free_bytes > 0ULL) {
          // Release current slot immediately to measure exact freed bytes.
          to_destroy.clear();
          const std::uint64_t now_alloc = context.context_allocated_bytes();
          if (before_alloc > now_alloc &&
              (before_alloc - now_alloc) >= target_free_bytes) {
            break;
          }
        }
      }
      to_destroy.clear();
      if (shrunk > 0) {
        refresh_batch_samplers_locked();
        refresh_live_rigid_uma_bytes();
        recompute_effective_uma_gauges();
        refresh_slot_kv_uma_accounting();
      }
    }
    const std::uint64_t after_alloc = context.context_allocated_bytes();
    rep.slots_changed = shrunk;
    rep.freed_bytes = (before_alloc > after_alloc) ? (before_alloc - after_alloc) : 0ULL;
    rep.resident_bytes = after_alloc;
    if (rep.freed_bytes > 0ULL && uma_arbiter != nullptr) {
      uma_arbiter->record_memory_release(rep.freed_bytes);
    }
    {
      std::scoped_lock lk(slot_builder_mutex);
      std::int32_t ready_n = 0;
      std::int32_t building_n = 0;
      for (const auto st : slot_states) {
        if (st == SlotBuildState::Ready) ++ready_n;
        else if (st == SlotBuildState::Building || st == SlotBuildState::Staged) ++building_n;
      }
      rep.ready_slots = std::max<std::int32_t>(1, ready_n);
      rep.building_slots = building_n;
      rep.memory_capped = slot_memory_capped;
      rep.shortfall_bytes = slot_shortfall_bytes;
      rep.warning = slot_capacity_warning;
      rep.recommend_mmap_ple = slot_recommend_mmap_ple;
      rep.top_external_processes = top_external_processes;
    }
    return rep;
  }
  SlotControlReport expand_slots_to_budget_on_owner(std::size_t target_slots) {
    SlotControlReport rep;
    rep.action = "expand";
    rep.configured_max_concurrency = std::int32_t(occupied.size());
    const std::size_t desired =
        std::clamp<std::size_t>(
            target_slots == 0U ? occupied.size() : target_slots, 1U,
            std::max<std::size_t>(1U, occupied.size()));
    const std::size_t cur_ready = ready_slot_capacity();
    if (desired > cur_ready &&
        check_headroom_for_extra_slot(&rep.shortfall_bytes,
                                      &rep.recommend_mmap_ple,
                                      &rep.top_external_processes,
                                      &rep.warning)) {
      request_slot_expansion(desired, /*force_clear_cap=*/true);
    }
    rep.resident_bytes = context.context_allocated_bytes();
    {
      std::scoped_lock lk(slot_builder_mutex);
      std::int32_t ready_n = 0;
      std::int32_t building_n = 0;
      for (const auto st : slot_states) {
        if (st == SlotBuildState::Ready) ++ready_n;
        else if (st == SlotBuildState::Building || st == SlotBuildState::Staged) ++building_n;
      }
      if (!slot_memory_capped && desired > std::size_t(ready_n) &&
          building_n == 0) {
        building_n = std::int32_t(desired - std::size_t(ready_n));
      }
      rep.ready_slots = std::max<std::int32_t>(1, ready_n);
      rep.building_slots = building_n;
      rep.memory_capped = slot_memory_capped;
      if (rep.shortfall_bytes == 0ULL) rep.shortfall_bytes = slot_shortfall_bytes;
      if (rep.warning.empty()) rep.warning = slot_capacity_warning;
      if (!rep.recommend_mmap_ple) rep.recommend_mmap_ple = slot_recommend_mmap_ple;
      if (rep.top_external_processes.empty()) {
        rep.top_external_processes = top_external_processes;
      }
    }
    return rep;
  }
  void ensure_slot_initialized(std::size_t index) {
    if (index == 0U || slot_initialized(index)) {
      return;
    }
    std::scoped_lock init_lock(slot_init_mutex);
    if (slot_initialized(index)) {
      return;
    }
    try {
      ensure_kv_awake_on_start();
      const std::uint64_t before_ctx = context.context_allocated_bytes();
      init_secondary_slot_core_locked(index);
      auto &slot = extra_slots.at(index - 1U);
      if (slot.program) {
        slot.program->bind_execution_identity(execution_identity);
        if (lazy_slot_cfg.prime_prefix_leases) {
          if (auto *pool = slot.program->kv_page_pool()) {
            (void)pool->prime_prefix_lease_storage(
                lazy_slot_cfg.prime_lease_count);
          }
        }
        if (bypass_lora != nullptr) {
          lora_buffer_bytes += slot.program->lora_scratch_bytes();
        }
      }
      if (slot_speculative &&
          context.capabilities().profile.compute_icb_eligible &&
          std::filesystem::is_regular_file(
              slot_draft_libraries / "omlx_m5_dflash_forward.metallib")) {
        if (slot_spec_bridges.size() < occupied.size()) {
          slot_spec_bridges.resize(occupied.size());
        }
        init_slot_spec_bridge_locked(index);
      }
      const std::uint64_t after_ctx = context.context_allocated_bytes();
      {
        std::scoped_lock lk(slot_builder_mutex);
        if (index < slot_states.size()) {
          slot_states[index] = SlotBuildState::Ready;
        }
        if (after_ctx > before_ctx) {
          per_extra_slot_bytes = after_ctx - before_ctx;
        }
        if (index == 1U) {
          pso_primed = true;
        }
      }
      refresh_batch_samplers_locked();
      refresh_live_rigid_uma_bytes();
    } catch (...) {
      if ((index - 1U) < extra_slots.size()) {
        extra_slots[index - 1U] = {};
      }
      if (index < slot_spec_bridges.size()) {
        slot_spec_bridges[index].reset();
      }
      if (index < slot_tree_bridges.size()) {
        slot_tree_bridges[index].reset();
      }
      throw;
    }
  }
  QwenForward &program_at(std::size_t index) {
    return index ? *extra_slots.at(index - 1).program : *program;
  }
  DFlashForward *draft_at(std::size_t index) {
    return index ? extra_slots.at(index - 1).draft.get() : draft.get();
  }
  MtpForward *mtp_at(std::size_t index) {
    return index ? extra_slots.at(index - 1).mtp.get() : mtp.get();
  }
  MtpDepthController *mtp_controller_at(std::size_t index) {
    return index < mtp_controllers.size() ? &mtp_controllers[index] : nullptr;
  }
  const MtpDepthController *mtp_controller_at(std::size_t index) const {
    return index < mtp_controllers.size() ? &mtp_controllers[index] : nullptr;
  }
  TargetGpuVerifier *verifier_at(std::size_t index) {
    return index ? extra_slots.at(index - 1).verifier.get()
                 : gpu_verifier.get();
  }
  const TargetGpuVerifier *verifier_at(std::size_t index) const {
    return index ? extra_slots.at(index - 1).verifier.get()
                 : gpu_verifier.get();
  }
  struct DraftToVerifyHandoffParamsHost {
    std::uint32_t anchor = 0;
    std::uint32_t width = 0;
    std::uint32_t qwen_capacity = 0;
    std::uint32_t vocab = 0;
    std::uint32_t selector_top_k = 0;
    std::uint32_t max_proposal_k = 0;
    std::uint32_t rejection = 0;
    std::uint32_t pad = 0;
  };
  static_assert(sizeof(DraftToVerifyHandoffParamsHost) == 32);
  struct PackedDraftToVerifyHandoffParamsHost {
    std::uint32_t slot_idx = 0;
    std::uint32_t row_offset = 0;
    std::uint32_t anchor = 0;
    std::uint32_t width = 0;
    std::uint32_t pad_begin = 0;
    std::uint32_t qwen_capacity = 0;
    std::uint32_t vocab = 0;
    std::uint32_t selector_top_k = 0;
    std::uint32_t max_proposal_k = 0;
    std::uint32_t rejection = 0;
    std::uint32_t pad0 = 0;
    std::uint32_t pad1 = 0;
  };
  static_assert(sizeof(PackedDraftToVerifyHandoffParamsHost) == 48);
  struct SpecBridgeProfile {
    detail::forward::Profile profile;
    std::uint64_t params_offset = 0;
    std::uint32_t selector_top_k = 0;
    std::uint32_t max_proposal_k = 0;
  };
  struct PackedMicroTree4SlotParamsHost {
    std::uint32_t base_pos = 0;
    std::uint32_t allow_121 = 0;
    std::uint32_t seed_lo = 0;
    std::uint32_t seed_hi = 0;
  };
  static_assert(sizeof(PackedMicroTree4SlotParamsHost) == 16);
  struct PackedSpecBridgeKey {
    std::vector<std::size_t> slots;
    std::uint64_t draft_workspace_gen = 0;
    bool conc_mt4 = false;
    bool operator==(const PackedSpecBridgeKey &) const = default;
  };
  struct PackedSpecBridgeProfile {
    PackedSpecBridgeKey key;
    detail::forward::Profile profile;
    std::vector<std::uint64_t> slot_param_offsets;
    std::vector<std::uint64_t> slot_mt4_param_offsets;
    std::uint32_t selector_top_k = 0;
    std::vector<std::uint32_t> max_proposal_k;
    bool conc_mt4 = false;
  };
  SpecBridgeProfile *spec_bridge_at(std::size_t index) noexcept {
    if (index >= slot_spec_bridges.size() ||
        !slot_spec_bridges[index].has_value()) {
      return nullptr;
    }
    return &(*slot_spec_bridges[index]);
  }
  SpecBridgeProfile *spec_bridge_v2() noexcept {
    return slot0_spec_bridge_v2.has_value() ? &(*slot0_spec_bridge_v2) : nullptr;
  }
  PackedSpecBridgeProfile *
  acquire_packed_spec_bridge(std::span<const std::size_t> slot_indices,
                             bool conc_mt4 = false) {
    if (slot_indices.size() < 2U || slot_indices.size() > 8U ||
        draft == nullptr || program == nullptr ||
        !context.capabilities().profile.compute_icb_eligible ||
        !std::filesystem::is_regular_file(draft_libraries_dir /
                                          "omlx_m5_dflash_forward.metallib")) {
      return nullptr;
    }
    const auto df_hb = draft->packed_handoff_buffers();
    if (!df_hb.sel_tokens || !df_hb.sel_ids || !df_hb.sel_probs ||
        !df_hb.sel_fallback || df_hb.max_batch < slot_indices.size()) {
      return nullptr;
    }
    const auto mt_bufs =
        conc_mt4 ? program->conc_microtree4_buffers()
                 : QwenConcMicroTree4Buffers{};
    if (conc_mt4 && (!mt_bufs.rope_positions || !mt_bufs.slot_tree_masks ||
                     !mt_bufs.slot_tree_meta || !mt_bufs.accepted_path_slots)) {
      conc_mt4 = false;
    }
    // Evict any cached bridges referencing prior pb_* MetalBuffer allocations.
    packed_spec_bridges.remove_if([&](const PackedSpecBridgeProfile &entry) {
      return entry.key.draft_workspace_gen != df_hb.workspace_generation;
    });

    PackedSpecBridgeKey key;
    key.slots.assign(slot_indices.begin(), slot_indices.end());
    key.draft_workspace_gen = df_hb.workspace_generation;
    key.conc_mt4 = conc_mt4;
    for (auto it = packed_spec_bridges.begin();
         it != packed_spec_bridges.end(); ++it) {
      if (it->key == key) {
        if (it != packed_spec_bridges.begin()) {
          packed_spec_bridges.splice(packed_spec_bridges.begin(),
                                     packed_spec_bridges, it);
        }
        return &packed_spec_bridges.front();
      }
    }

    const auto &q_toks = program->token_ids_buffer();
    std::string key_name =
        std::string(conc_mt4 ? "dflash.packed.handoff_mt4.g"
                             : "dflash.packed.handoff.g") +
        std::to_string(df_hb.workspace_generation);
    for (const std::size_t s : slot_indices) {
      key_name += ".s" + std::to_string(s);
    }
    key_name += ".v" + std::to_string(config.vocab_size);
    detail::forward::Encoder e(context, draft_libraries_dir, 1U, key_name);
    e.begin_stage("packed_draft_to_verify_handoff");

    PackedSpecBridgeProfile psb;
    psb.key = std::move(key);
    psb.conc_mt4 = conc_mt4;
    psb.selector_top_k = df_hb.selector_top_k;
    psb.slot_param_offsets.reserve(slot_indices.size());
    psb.slot_mt4_param_offsets.reserve(slot_indices.size());
    psb.max_proposal_k.reserve(slot_indices.size());

    for (std::size_t b = 0; b < slot_indices.size(); ++b) {
      auto *vf = verifier_at(slot_indices[b]);
      if (vf == nullptr || !vf->can_enqueue_select(true)) {
        return nullptr;
      }
      const auto vf_hb = vf->handoff_buffers();
      if (!vf_hb.proposal_tokens || !vf_hb.proposal_ids || !vf_hb.proposal_q) {
        return nullptr;
      }
      psb.max_proposal_k.push_back(vf_hb.max_proposal_k);
      const PackedDraftToVerifyHandoffParamsHost init_p{
          .slot_idx = std::uint32_t(b),
          .row_offset = 0U,
          .anchor = 0U,
          .width = 1U,
          .pad_begin = 1U,
          .qwen_capacity = 1U,
          .vocab = std::uint32_t(config.vocab_size),
          .selector_top_k = psb.selector_top_k,
          .max_proposal_k = vf_hb.max_proposal_k,
          .rejection = 0U,
          .pad0 = 0U,
          .pad1 = 0U};
      const auto init_raw = std::as_bytes(std::span(&init_p, 1));
      if (conc_mt4) {
        vf->bind_conc_microtree4_inputs(mt_bufs.slot_tree_meta,
                                        std::uint32_t(b),
                                        mt_bufs.accepted_path_slots);
        // Distinct per-slot initializer so Encoder::dynamic never deduplicates
        // slot_mt4_param_offsets across batch slots!
        const PackedMicroTree4SlotParamsHost init_mt{
            .base_pos = std::uint32_t(b)};
        const auto init_mt_raw = std::as_bytes(std::span(&init_mt, 1));
        auto &d = e.emit(
            "dflash_forward",
            "omlx_m5_packed_draft_to_verify_handoff_microtree4_slot",
            {.width = 32U}, {.width = 32U},
            {detail::forward::Ref{df_hb.sel_tokens, 0ULL,
                                  df_hb.sel_tokens->size()},
             detail::forward::Ref{df_hb.sel_ids, 0ULL, df_hb.sel_ids->size()},
             detail::forward::Ref{df_hb.sel_probs, 0ULL,
                                  df_hb.sel_probs->size()},
             detail::forward::Ref{df_hb.sel_fallback, 0ULL,
                                  df_hb.sel_fallback->size()},
             detail::forward::Ref{&q_toks, 0ULL, q_toks.size()},
             detail::forward::Ref{vf_hb.proposal_tokens, 0ULL,
                                  vf_hb.proposal_tokens->size()},
             detail::forward::Ref{vf_hb.proposal_ids, 0ULL,
                                  vf_hb.proposal_ids->size()},
             detail::forward::Ref{vf_hb.proposal_q, 0ULL,
                                  vf_hb.proposal_q->size()},
             detail::forward::Ref{mt_bufs.rope_positions, 0ULL,
                                  mt_bufs.rope_positions->size()},
             detail::forward::Ref{mt_bufs.slot_tree_masks, 0ULL,
                                  mt_bufs.slot_tree_masks->size()},
             detail::forward::Ref{mt_bufs.slot_tree_meta, 0ULL,
                                  mt_bufs.slot_tree_meta->size()}},
            (b > 0U ? std::optional<bool>{false} : std::nullopt));
        psb.slot_param_offsets.push_back(e.dynamic(
            d, 11U, std::vector<std::byte>(init_raw.begin(), init_raw.end())));
        psb.slot_mt4_param_offsets.push_back(e.dynamic(
            d, 12U,
            std::vector<std::byte>(init_mt_raw.begin(), init_mt_raw.end())));
      } else {
        auto &d = e.emit(
            "dflash_forward", "omlx_m5_packed_draft_to_verify_handoff_slot",
            {.width = 32U}, {.width = 32U},
            {detail::forward::Ref{df_hb.sel_tokens, 0ULL,
                                  df_hb.sel_tokens->size()},
             detail::forward::Ref{df_hb.sel_ids, 0ULL, df_hb.sel_ids->size()},
             detail::forward::Ref{df_hb.sel_probs, 0ULL,
                                  df_hb.sel_probs->size()},
             detail::forward::Ref{df_hb.sel_fallback, 0ULL,
                                  df_hb.sel_fallback->size()},
             detail::forward::Ref{&q_toks, 0ULL, q_toks.size()},
             detail::forward::Ref{vf_hb.proposal_tokens, 0ULL,
                                  vf_hb.proposal_tokens->size()},
             detail::forward::Ref{vf_hb.proposal_ids, 0ULL,
                                  vf_hb.proposal_ids->size()},
             detail::forward::Ref{vf_hb.proposal_q, 0ULL,
                                  vf_hb.proposal_q->size()}},
            (b > 0U ? std::optional<bool>{false} : std::nullopt));
        psb.slot_param_offsets.push_back(e.dynamic(
            d, 8U, std::vector<std::byte>(init_raw.begin(), init_raw.end())));
      }
    }
    psb.profile = e.finish(true);
    if (!psb.profile.icb.has_value()) {
      return nullptr;
    }
    if (packed_spec_bridges.size() >= 16U) {
      packed_spec_bridges.pop_back();
    }
    packed_spec_bridges.push_front(std::move(psb));
    return &packed_spec_bridges.front();
  }
  struct SelectorTreeEdgesParamsHost {
    std::uint32_t anchor = 0;
    std::uint32_t vocab = 0;
    std::uint32_t rank = 0;
    std::uint32_t top_k = 0;
    std::uint32_t width = 0;
    std::uint32_t pad0 = 0;
    std::uint32_t pad1 = 0;
    std::uint32_t pad2 = 0;
  };
  static_assert(sizeof(SelectorTreeEdgesParamsHost) == 32);
  struct SlotTreeBridge {
    detail::forward::Profile profile;
    bool is_q4_tree = false;
    bool is_muse_opt_a = false;
    std::unique_ptr<MetalBuffer> edge_energies;
    std::unique_ptr<MetalBuffer> tree_obs;
    std::unique_ptr<MetalBuffer> tree_cand_ids;
    std::unique_ptr<MetalBuffer> tree_cand_q;
    std::unique_ptr<MetalBuffer> suffix_tokens;
    std::unique_ptr<MetalBuffer> suffix_scores;
    MetalBuffer *edge_energies_ptr = nullptr;
    MetalBuffer *tree_obs_ptr = nullptr;
    MetalBuffer *tree_cand_ids_ptr = nullptr;
    MetalBuffer *tree_cand_q_ptr = nullptr;
    MetalBuffer *suffix_tokens_ptr = nullptr;
    MetalBuffer *suffix_scores_ptr = nullptr;
    std::uint64_t edges_params_offset = 0;
    std::uint64_t build_params_offset = 0;
    std::uint32_t selector_rank = 0;
    std::uint32_t selector_top_k = 0;
    std::uint32_t draft_width = 16;
  };
  SlotTreeBridge *tree_bridge_at(std::size_t index) noexcept {
    if (index >= slot_tree_bridges.size() ||
        !slot_tree_bridges[index].has_value()) {
      return nullptr;
    }
    return &(*slot_tree_bridges[index]);
  }
  SlotTreeBridge *tree_bridge_v2() noexcept {
    return slot0_tree_bridge_v2.has_value() ? &(*slot0_tree_bridge_v2) : nullptr;
  }
  [[nodiscard]] bool qwen4_dual_draft_active() const noexcept {
    // [MODEL:Qwen4-35B-A3B]
    return is_qwen4_35b_a3b_config(config) && qwen4_draft_policy == "auto" &&
           draft_v2 != nullptr;
  }
  RequestGpuSampler &request_sampler_at(std::size_t index, bool need_penalties) {
    auto &entry = slot_request_samplers.at(index);
    const auto vocabulary = std::uint32_t(config.vocab_size);
    const auto cap =
        need_penalties
            ? std::min<std::size_t>(kMaxRepetitionContextSize, vocabulary)
            : 0U;
    if (!entry) {
      entry = std::make_unique<RequestGpuSampler>(
          context, slot_libraries,
          program_at(index).verification_logits_buffer(), vocabulary, cap);
    } else if (need_penalties) {
      entry->ensure_penalty_capacity(cap);
    }
    return *entry;
  }
  [[nodiscard]] std::size_t active_occupied_count() const noexcept {
    std::size_t n = 0;
    for (bool occ : occupied)
      if (occ)
        ++n;
    return n;
  }

  [[nodiscard]] std::uint32_t
  dsv41_total_active_tokens(std::size_t current_slot,
                            std::uint32_t current_prompt_len) const noexcept {
    std::uint64_t total = 0ULL;
    for (std::size_t i = 0U; i < occupied.size(); ++i) {
      if (!occupied[i]) {
        continue;
      }
      const auto *prog =
          (i == 0U) ? program.get() : extra_slots.at(i - 1U).program.get();
      const std::uint32_t pos = (prog != nullptr) ? prog->position() : 0U;
      total += (i == current_slot) ? std::max(current_prompt_len, pos) : pos;
    }
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(total, UINT32_MAX));
  }

  ~NativeQwenState() {
    stop_slot_builder();
    if (dump_uma_breakdown_enabled()) {
      const double to_gib = 1.0 / double(1ULL << 30);
      const std::uint64_t ca = context.context_allocated_bytes();
      const std::uint64_t da = context.current_allocated_bytes();
      const std::uint64_t fp = current_phys_footprint_bytes();
      std::size_t p_entries = 0;
      std::uint64_t p_total = 0, p_pin = 0, p_warm = 0, p_nonkv = 0;
      {
        std::scoped_lock lock(prefix_cache_mutex);
        p_entries = prefix_cache.size();
        p_total = prefix_cache.cached_bytes();
        p_nonkv = prefix_cache.cached_non_kv_bytes();
        std::tie(p_pin, p_warm) = prefix_cache.split_pinned_and_warm_bytes();
      }
      const std::uint64_t pool_tot =
          program ? program->uma_checkpoint_pool_total_bytes() : 0ULL;
      const std::uint64_t pool_free =
          program ? program->uma_checkpoint_pool_free_bytes() : 0ULL;
      const std::uint64_t kv_arena =
          program ? program->current_kv_arena_bytes() : 0ULL;
      std::fprintf(stderr,
                   "[UMA_AUDIT] shutdown ctx=%.3f GiB dev=%.3f GiB "
                   "phys=%.3f GiB kv_arena=%.3f GiB pfx(n=%zu tot=%.3f "
                   "pin=%.3f warm=%.3f non_kv=%.3f) uma_pool=(tot=%.3f free=%.3f)\n",
                   double(ca) * to_gib, double(da) * to_gib,
                   double(fp) * to_gib, double(kv_arena) * to_gib, p_entries,
                   double(p_total) * to_gib, double(p_pin) * to_gib,
                   double(p_warm) * to_gib, double(p_nonkv) * to_gib,
                   double(pool_tot) * to_gib, double(pool_free) * to_gib);
    }
    if (uma_callback_gate) {
      std::scoped_lock gate_lock(uma_callback_gate->mutex);
      uma_callback_gate->self = nullptr;
    }
    if (uma_arbiter != nullptr && dsv41_registered_engram_reserve_bytes > 0ULL) {
      const std::uint64_t cur = uma_arbiter->engram_page_cache_reserve_bytes();
      uma_arbiter->set_engram_page_cache_reserve_bytes(
          cur > dsv41_registered_engram_reserve_bytes
              ? (cur - dsv41_registered_engram_reserve_bytes)
              : 0ULL);
      dsv41_registered_engram_reserve_bytes = 0ULL;
    }
    if (uma_arbiter != nullptr && uma_arbiter_client_id != 0U) {
      try {
        uma_arbiter->unregister_client(uma_arbiter_client_id);
      } catch (...) {
      }
      uma_arbiter_client_id = 0U;
    }
    if (gpu_arbiter != nullptr && gpu_arbiter_client_id != 0U) {
      try {
        gpu_arbiter->set_model_active(gpu_arbiter_client_id, false);
        gpu_arbiter->unregister_model(gpu_arbiter_client_id);
      } catch (...) {
      }
      gpu_arbiter_client_id = 0U;
    }
    {
      std::scoped_lock pend_lock(pending_cold_pages_mutex);
      for (auto &pending_vec : slot_pending_cold_pages) {
        for (auto &pw : pending_vec) {
          if (pw.handle_future.valid()) {
            try {
              (void)pw.handle_future.get();
            } catch (...) {
            }
          }
        }
        pending_vec.clear();
      }
    }
    prefix_cache_mutex.report_before_teardown();
    try {
      if (program) {
        program->abort_verify();
        for (std::size_t i = 1; i < occupied.size(); ++i) {
          if (slot_initialized(i))
            program_at(i).abort_verify();
        }
        std::scoped_lock lock(prefix_cache_mutex);
        static_cast<void>(prefix_cache.shutdown_for_teardown(
            [this](std::size_t s) -> QwenForward & { return program_at(s); },
            prefix_cache_persist_on_shutdown));
      }
    } catch (...) {
    }
    {
      std::scoped_lock lock(prefix_cache_mutex);
      prefix_cache.detach_nvme_tier();
    }
    if (nvme_tier) {
      try {
        nvme_tier->set_page_eviction_callback({});
        nvme_tier->shutdown();
      } catch (...) {
      }
    }
  }

  void update_arbiter_active() noexcept {
    const std::size_t active_n = active_occupied_count();
    const bool now_active = (active_n > 0U);
    if (!now_active) {
      last_idle_since_ = std::chrono::steady_clock::now();
    }
    if (gpu_arbiter == nullptr || gpu_arbiter_client_id == 0U) {
      return;
    }
    if (now_active != gpu_arbiter_active) {
      gpu_arbiter_active = now_active;
      try {
        gpu_arbiter->set_model_active(gpu_arbiter_client_id, now_active);
      } catch (...) {
      }
    }
  }

  [[nodiscard]] bool any_slot_building() const noexcept {
    std::scoped_lock lk(slot_builder_mutex);
    for (const auto st : slot_states) {
      if (st == SlotBuildState::Building || st == SlotBuildState::Staged) {
        return true;
      }
    }
    return false;
  }

  void ensure_kv_awake_on_start() {
    bool woke = false;
    if (program && (program->is_kv_hibernated() || program->is_scratch_released())) {
      program->expand_kv_pool_on_wake();
      woke = true;
    }
    if (mtp && mtp->is_kv_hibernated()) {
      mtp->expand_kv_pool_on_wake();
      woke = true;
    }
    if (woke) {
      refresh_live_rigid_uma_bytes();
      recompute_effective_uma_gauges();
      refresh_slot_kv_uma_accounting();
    }
    idle_scratch_armed_ = true;
    last_idle_since_ = std::chrono::steady_clock::now();
  }

  [[nodiscard]] SchedulerHint snapshot_scheduler_hint() const noexcept {
    std::scoped_lock lock(scheduler_hint_mutex);
    return last_scheduler_hint;
  }

  void save_slot0_trunk_gpu() {
    if (!slot0_trunk_save_profile) {
      return;
    }
    auto &prof = *slot0_trunk_save_profile;
    if (prof.icb) {
      static_cast<void>(context.replay_icb(*prof.icb));
    } else {
      const std::array calls{
          MetalCommandInvocation{.plan = &prof.plan,
                                 .bindings = prof.bindings,
                                 .parameters = &prof.parameters}};
      static_cast<void>(context.execute_batch(calls));
    }
  }

  void restore_slot0_trunk_gpu() noexcept {
    if (!slot0_trunk_restore_profile) {
      return;
    }
    try {
      auto &prof = *slot0_trunk_restore_profile;
      if (prof.icb) {
        static_cast<void>(context.replay_icb(*prof.icb));
      } else {
        const std::array calls{
            MetalCommandInvocation{.plan = &prof.plan,
                                   .bindings = prof.bindings,
                                   .parameters = &prof.parameters}};
        static_cast<void>(context.execute_batch(calls));
      }
    } catch (...) {
    }
  }

  PromptLookupDrafter &pld_drafter_at(std::size_t index) {
    return slot_pld_drafters.at(index);
  }

  std::uint32_t sample_anchor(std::span<const std::byte> logits_bytes,
                              std::size_t prompt_tokens,
                              const GpuSamplingOptions &sampling) {
    if (!anchor_logits ||
        logits_bytes.size() != std::uint64_t(config.vocab_size) * 2)
      throw std::logic_error("prefix anchor logits unavailable");
    anchor_logits->write(logits_bytes);
    if (sampling_contract == SamplingContract::PositionCoupledV1) {
      const std::array rows{make_position_sampling_row(
          make_target_coupling_key(sampling, sampling_contract),
          std::uint64_t(prompt_tokens))};
      return coupled_anchor_sampler->sample(rows).tokens.at(0);
    }
    return legacy_anchor_sampler->sample(prompt_tokens, sampling);
  }

  void refresh_pressure_owner(std::span<const std::size_t> decode_slots) {
    scheduler.progress_owner_slot.reset();
    bool under_severe_pressure = false;
    for (std::size_t s = 0; s < occupied.size(); ++s) {
      if (!occupied[s] || !slot_initialized(s))
        continue;
      if (const auto *pool = program_at(s).kv_page_pool()) {
        const std::uint32_t phys_p = pool->physical_pages();
        const std::uint32_t max_p = std::max<std::uint32_t>(
            phys_p, program_at(s).max_kv_pool_pages());
        const std::uint32_t eff_free =
            pool->free_pages() + (max_p > phys_p ? (max_p - phys_p) : 0U);
        if (max_p > 0U && eff_free * 100u < max_p * 8u) {
          under_severe_pressure = true;
          break;
        }
      }
    }
    if (!under_severe_pressure || decode_slots.empty())
      return;
    std::size_t best_slot = decode_slots.front();
    std::uint32_t max_pos = program_at(best_slot).position();
    for (std::size_t s : decode_slots) {
      const auto pos = program_at(s).position();
      if (pos > max_pos) {
        max_pos = pos;
        best_slot = s;
      }
    }
    scheduler.progress_owner_slot = best_slot;
  }

  [[nodiscard]] SamplingContract effective_prefill_contract() const noexcept {
    return (rolling_prefix_cache || prefix_cache.enabled())
               ? SamplingContract::LegacyRejectionV1
               : sampling_contract;
  }

  [[nodiscard]] EffectiveRopeScaling
  resolve_session_rope_scaling(std::size_t prompt_len,
                               std::int32_t requested_max_new_tokens = 0)
      const noexcept {
    return resolve_session_effective_rope_scaling(
        rope_scaling_config, prompt_len, requested_max_new_tokens,
        static_cast<std::uint32_t>(config.max_position_embeddings),
        max_context_tokens);
  }

  [[nodiscard]] std::string
  session_execution_identity_for(const EffectiveRopeScaling &scaling) const {
    if (!scaling.scaling_applied && scaling.tier_index == 0U) {
      return execution_identity;
    }
    return execution_identity + ":rope=" + rope_scaling_cache_tag(scaling);
  }

  struct UmaAtomicGauges {
    std::atomic<std::uint64_t> rigid_bytes{0};
    std::atomic<std::uint64_t> active_l0_kv_bytes{0};
    std::atomic<std::uint64_t> l1_parked_bytes{0};
    std::atomic<std::uint64_t> total_alloc_kv_bytes{0};
    std::atomic<std::uint64_t> prefix_pinned_bytes{0};
    std::atomic<std::uint64_t> prefix_warm_bytes{0};
    std::atomic<std::uint64_t> prefix_non_kv_bytes{0};
    std::atomic<std::uint64_t> uma_pool_in_use_bytes{0};
    std::atomic<std::uint64_t> uma_pool_free_bytes{0};
    std::atomic<std::uint64_t> effective_pinned_kv_and_prefix_bytes{0};
    std::atomic<std::uint64_t> effective_warm_bytes{0};
  };

  struct UmaCallbackGate {
    std::mutex mutex;
    NativeQwenState *self = nullptr;
  };

  void refresh_live_rigid_uma_bytes() noexcept {
    const std::uint64_t ctx_alloc_now = context.context_allocated_bytes();
    const std::uint64_t main_kv_arena_b =
        program != nullptr ? program->current_kv_arena_bytes() : 0ULL;
    const std::uint64_t mtp_kv_arena_b =
        (mtp != nullptr && mtp_shared_kv_pages > 0U)
            ? mtp->current_kv_arena_bytes()
            : 0ULL;
    const std::uint64_t uma_pool_total_b =
        program != nullptr ? program->uma_checkpoint_pool_total_bytes() : 0ULL;
    const std::uint64_t uma_pool_free_b =
        program != nullptr ? program->uma_checkpoint_pool_free_bytes() : 0ULL;
    const std::uint64_t uma_pool_in_use_b =
        (uma_pool_total_b > uma_pool_free_b)
            ? (uma_pool_total_b - uma_pool_free_b)
            : 0ULL;
    const std::uint64_t dynamic_arenas =
        main_kv_arena_b + mtp_kv_arena_b + uma_pool_total_b;
    rigid_model_and_workspace_bytes =
        (ctx_alloc_now > dynamic_arenas) ? (ctx_alloc_now - dynamic_arenas)
                                         : 0ULL;
    if (uma_gauges) {
      uma_gauges->rigid_bytes.store(rigid_model_and_workspace_bytes,
                                    std::memory_order_relaxed);
      uma_gauges->uma_pool_in_use_bytes.store(uma_pool_in_use_b,
                                              std::memory_order_relaxed);
      uma_gauges->uma_pool_free_bytes.store(uma_pool_free_b,
                                            std::memory_order_relaxed);
    }
  }

  void recompute_effective_uma_gauges() noexcept {
    if (!uma_gauges) {
      return;
    }
    const std::uint64_t total_kv_b =
        uma_gauges->total_alloc_kv_bytes.load(std::memory_order_relaxed);
    const std::uint64_t pref_non_kv = std::max(
        uma_gauges->prefix_non_kv_bytes.load(std::memory_order_relaxed),
        uma_gauges->uma_pool_in_use_bytes.load(std::memory_order_relaxed));
    const std::uint64_t pref_pin =
        uma_gauges->prefix_pinned_bytes.load(std::memory_order_relaxed);
    const std::uint64_t pref_warm =
        uma_gauges->prefix_warm_bytes.load(std::memory_order_relaxed);
    const std::uint64_t active_l0 =
        uma_gauges->active_l0_kv_bytes.load(std::memory_order_relaxed);
    const std::uint64_t raw_l1 =
        uma_gauges->l1_parked_bytes.load(std::memory_order_relaxed);
    const std::uint64_t pool_free =
        uma_gauges->uma_pool_free_bytes.load(std::memory_order_relaxed);

    const std::uint64_t total_pool_and_ckpt = total_kv_b + pref_non_kv;
    const std::uint64_t min_pinned = std::max(active_l0, pref_pin);
    const std::uint64_t max_warm_bound =
        (total_pool_and_ckpt > min_pinned) ? (total_pool_and_ckpt - min_pinned)
                                           : 0ULL;
    const std::uint64_t eff_warm_pool =
        std::min(raw_l1 + pref_warm, max_warm_bound);
    const std::uint64_t eff_pinned =
        (total_pool_and_ckpt > eff_warm_pool)
            ? (total_pool_and_ckpt - eff_warm_pool)
            : min_pinned;
    uma_gauges->effective_warm_bytes.store(eff_warm_pool + pool_free,
                                           std::memory_order_relaxed);
    uma_gauges->effective_pinned_kv_and_prefix_bytes.store(
        eff_pinned, std::memory_order_relaxed);
  }

  void refresh_prefix_uma_accounting_locked() noexcept {
    if (strict_prefix_cap && program != nullptr) {
      program->trim_uma_checkpoint_pool(2U);
    }
    if (!uma_gauges) {
      return;
    }
    refresh_live_rigid_uma_bytes();
    const auto [pin_b, warm_b] = prefix_cache.split_pinned_and_warm_bytes();
    uma_gauges->prefix_pinned_bytes.store(pin_b, std::memory_order_relaxed);
    uma_gauges->prefix_warm_bytes.store(warm_b, std::memory_order_relaxed);
    uma_gauges->prefix_non_kv_bytes.store(prefix_cache.cached_non_kv_bytes(),
                                          std::memory_order_relaxed);
    std::uint64_t total_kv_alloc_b = 0ULL;
    if (program != nullptr) {
      if (const auto *pool = program->kv_page_pool(); pool != nullptr) {
        const std::uint32_t phys = pool->physical_pages();
        const std::uint32_t free_p = pool->free_pages();
        const std::uint64_t alloc_p = (phys > free_p) ? (phys - free_p) : 0U;
        total_kv_alloc_b += alloc_p * kv_per_page_all_layers_bytes;
      }
    }
    if (mtp != nullptr && mtp_shared_kv_pages > 0U) {
      total_kv_alloc_b += mtp->kv_allocated_bytes();
    }
    uma_gauges->total_alloc_kv_bytes.store(total_kv_alloc_b,
                                           std::memory_order_relaxed);
    recompute_effective_uma_gauges();
  }

  void refresh_slot_kv_uma_accounting(bool notify_arbiter = false) noexcept {
    if (!uma_gauges) {
      return;
    }
    refresh_live_rigid_uma_bytes();
    std::uint64_t l0_pages = 0ULL;
    std::uint64_t l1_pages = 0ULL;
    std::uint64_t alloc_pages = 0ULL;
    if (program != nullptr) {
      if (const auto *pool0 = program->kv_page_pool(); pool0 != nullptr) {
        const std::uint32_t phys = pool0->physical_pages();
        const std::uint32_t free_p = pool0->free_pages();
        alloc_pages = (phys > free_p) ? (phys - free_p) : 0U;
        const auto residency = pool0->residency();
        l0_pages += residency.active_pages;
        l1_pages += residency.parked_pages;
      }
    }
    for (const auto &es : extra_slots) {
      if (es.program != nullptr) {
        if (const auto *pool_s = es.program->kv_page_pool();
            pool_s != nullptr) {
          const auto residency = pool_s->residency();
          l0_pages += residency.active_pages;
          l1_pages += residency.parked_pages;
        }
      }
    }
    std::uint64_t active_mtp_b = 0ULL;
    std::uint64_t total_mtp_b = 0ULL;
    if (mtp != nullptr && mtp_shared_kv_pages > 0U) {
      total_mtp_b = mtp->kv_allocated_bytes();
      const std::uint32_t phys_m = mtp->kv_physical_pool_pages();
      const std::uint64_t per_mtp_page_b =
          phys_m > 0U ? (mtp->current_kv_arena_bytes() / phys_m) : 0ULL;
      for (std::size_t s = 0; s < occupied.size(); ++s) {
        if (const auto *ms = mtp_at(s); ms != nullptr) {
          const std::uint64_t m_pages = (ms->kv_tokens() + 63U) / 64U;
          active_mtp_b += m_pages * per_mtp_page_b;
        }
      }
      active_mtp_b = std::min(active_mtp_b, total_mtp_b);
    }
    uma_gauges->active_l0_kv_bytes.store(
        l0_pages * kv_per_page_all_layers_bytes + active_mtp_b,
        std::memory_order_relaxed);
    uma_gauges->l1_parked_bytes.store(l1_pages * kv_per_page_all_layers_bytes,
                                      std::memory_order_relaxed);
    uma_gauges->total_alloc_kv_bytes.store(
        alloc_pages * kv_per_page_all_layers_bytes + total_mtp_b,
        std::memory_order_relaxed);
    recompute_effective_uma_gauges();
    if (notify_arbiter && uma_arbiter != nullptr &&
        uma_gauges->effective_warm_bytes.load(std::memory_order_relaxed) >
            0ULL &&
        uma_arbiter->above_high_watermark()) {
      uma_arbiter->notify_usage_changed();
    }
  }

  bool try_grow_kv_pool_for_free_pages(std::uint32_t min_free_pages) {
    if (!program || !program->can_grow_kv_pool()) {
      return false;
    }
    const auto *pool = program->kv_page_pool();
    if (!pool) {
      return false;
    }
    const std::uint32_t old_pages = pool->physical_pages();
    const std::uint32_t max_pages = program->max_kv_pool_pages();
    if (old_pages >= max_pages) {
      return false;
    }
    const std::uint32_t free_now = pool->free_pages();
    const std::uint32_t deficit =
        (min_free_pages > free_now) ? (min_free_pages - free_now) : 1U;
    std::uint32_t target = old_pages;
    const std::uint64_t needed_total =
        std::uint64_t(old_pages) + std::uint64_t(deficit);
    while (std::uint64_t(target) < needed_total && target < max_pages) {
      target = std::uint32_t(
          std::min<std::uint64_t>(std::uint64_t(target) * 2ULL, max_pages));
    }
    if (target <= old_pages) {
      return false;
    }
    const std::uint64_t add_bytes =
        std::uint64_t(target - old_pages) * kv_per_page_all_layers_bytes;
    if (uma_arbiter != nullptr) {
      const auto host_snap = uma_arbiter->snapshot();
      if (host_snap.host_guard_enabled &&
          (host_snap.pressure_level == UmaPressureLevel::Hard ||
           host_snap.pressure_level == UmaPressureLevel::Emergency ||
           add_bytes > host_snap.host_free_headroom_bytes)) {
        return false;
      }
    }
    if (!program->grow_kv_pool_for_free_pages(min_free_pages)) {
      return false;
    }
    refresh_slot_kv_uma_accounting();
    {
      std::scoped_lock lock(prefix_cache_mutex);
      refresh_prefix_uma_accounting_locked();
    }
    return true;
  }

  void set_owner_thread_id(std::thread::id tid) noexcept {
    owner_thread_id_.store(tid, std::memory_order_release);
    has_owner_thread_id_.store(true, std::memory_order_release);
  }

  [[nodiscard]] bool is_on_owner_thread() const noexcept {
    return has_owner_thread_id_.load(std::memory_order_acquire) &&
           owner_thread_id_.load(std::memory_order_acquire) ==
               std::this_thread::get_id();
  }

  struct PendingColdPageWrite {
    ColdKvPageSummary summary;
    std::future<NvmePageHandle> handle_future;
    bool is_l1_to_l2_transition = false;
    std::uint32_t original_rope_pos = 0;
  };

  [[nodiscard]] bool has_pending_cold_page_writes(
      std::size_t slot_idx) const noexcept {
    std::scoped_lock pend_lock(pending_cold_pages_mutex);
    return slot_idx < slot_pending_cold_pages.size() &&
           !slot_pending_cold_pages[slot_idx].empty();
  }

  void harvest_cold_page_writes(std::size_t slot_idx, bool wait_all) {
    if (slot_idx >= slot_actkv_managers.size() ||
        !slot_actkv_managers[slot_idx]) {
      return;
    }
    std::vector<PendingColdPageWrite> ready;
    {
      std::scoped_lock pend_lock(pending_cold_pages_mutex);
      if (slot_idx >= slot_pending_cold_pages.size() ||
          slot_pending_cold_pages[slot_idx].empty()) {
        return;
      }
      auto &vec = slot_pending_cold_pages[slot_idx];
      if (wait_all) {
        ready.swap(vec);
      } else {
        std::vector<PendingColdPageWrite> remaining;
        remaining.reserve(vec.size());
        for (auto &pw : vec) {
          if (!pw.handle_future.valid()) {
            continue;
          }
          if (pw.handle_future.wait_for(std::chrono::seconds(0)) !=
              std::future_status::ready) {
            remaining.push_back(std::move(pw));
          } else {
            ready.push_back(std::move(pw));
          }
        }
        vec = std::move(remaining);
      }
    }
    for (auto &pw : ready) {
      if (!pw.handle_future.valid()) {
        continue;
      }
      try {
        const NvmePageHandle h = pw.handle_future.get();
        std::scoped_lock lock(kv_accel_cold_mutex);
        auto &actkv = *slot_actkv_managers[slot_idx];
        if (pw.is_l1_to_l2_transition) {
          if (h.valid()) {
            if (!actkv.transition_l1_to_l2(pw.original_rope_pos, h) &&
                nvme_tier != nullptr) {
              (void)nvme_tier->remove_page_block(h);
            }
          } else {
            (void)actkv.remove_cold_page(pw.original_rope_pos);
          }
        } else if (h.valid()) {
          pw.summary.nvme_handle = h;
          actkv.register_cold_page(std::move(pw.summary));
        }
      } catch (...) {
        if (pw.is_l1_to_l2_transition) {
          std::scoped_lock lock(kv_accel_cold_mutex);
          (void)slot_actkv_managers[slot_idx]->remove_cold_page(
              pw.original_rope_pos);
        }
      }
    }
  }

  std::uint64_t offload_slot_l1_pages_to_l2(std::size_t slot_idx,
                                            std::uint32_t max_pages,
                                            bool wait_nvme) noexcept {
    if (max_pages == 0U || !kv_accel_resolution.p1_actkv_enabled ||
        slot_idx >= slot_actkv_managers.size() ||
        slot_actkv_managers[slot_idx] == nullptr) {
      return 0ULL;
    }
    auto &prog = program_at(slot_idx);
    auto *pool = prog.kv_page_pool();
    if (pool == nullptr || pool->l1_parked_pages() == 0U) {
      return 0ULL;
    }
    const std::uint64_t page_bytes_u64 = prog.kv_page_all_layers_bytes();
    std::vector<KvParkedPage> detached;
    try {
      detached = pool->take_coldest_l1_pages(max_pages);
    } catch (...) {
      return 0ULL;
    }
    if (detached.empty()) {
      return 0ULL;
    }
    auto &actkv = *slot_actkv_managers[slot_idx];
    std::uint64_t freed_pages = 0;
    const bool can_nvme =
        kv_accel_resolution.p2_page_recall_enabled &&
        (nvme_tier != nullptr && nvme_tier->ready() && page_bytes_u64 > 0ULL &&
         page_bytes_u64 <= std::numeric_limits<std::uint32_t>::max());
    if (!can_nvme) {
      for (const auto &p : detached) {
        try {
          freed_pages += pool->release_page(p.physical_slot);
        } catch (...) {
        }
        std::scoped_lock lock(kv_accel_cold_mutex);
        (void)actkv.remove_cold_page(p.meta.original_rope_pos);
      }
      refresh_slot_kv_uma_accounting();
      return freed_pages * page_bytes_u64;
    }

    const auto page_bytes_u32 = static_cast<std::uint32_t>(page_bytes_u64);
    const std::size_t cnt = detached.size();
    struct StagedL1Spill {
      NvmePreframedPageBuffer buffer;
      std::uint32_t crc = 0;
      RopeScalingMode rope_mode = RopeScalingMode::off;
      double yarn_factor = 1.0;
      bool ok = false;
    };
    std::vector<StagedL1Spill> staged(cnt);
    {
      std::scoped_lock lock(kv_accel_cold_mutex);
      const auto fallback_mode = actkv.active_rope_scaling_mode();
      const double fallback_factor = actkv.active_rope_yarn_factor();
      for (std::size_t i = 0; i < cnt; ++i) {
        staged[i].rope_mode = fallback_mode;
        staged[i].yarn_factor = fallback_factor;
        for (const auto &cs : actkv.cold_pages()) {
          if (cs.original_rope_pos == detached[i].meta.original_rope_pos) {
            staged[i].rope_mode = cs.rope_scaling_mode;
            staged[i].yarn_factor = cs.rope_yarn_factor;
            break;
          }
        }
      }
    }

    auto gather_one = [&](std::size_t idx) {
      try {
        NvmePreframedPageBuffer framed(page_bytes_u32);
        prog.gather_kv_physical_page_into(detached[idx].physical_slot,
                                          framed.payload_data(),
                                          page_bytes_u32);
        const std::uint32_t crc =
            NvmeKvTier::crc32({framed.payload_data(), page_bytes_u32});
        staged[idx].buffer = std::move(framed);
        staged[idx].crc = crc;
        staged[idx].ok = true;
      } catch (...) {
      }
    };
#if defined(__APPLE__)
    if (cnt >= 4U) {
      auto *fn_ptr = &gather_one;
      dispatch_apply(
          cnt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
          ^(std::size_t idx) { (*fn_ptr)(idx); });
    } else {
      for (std::size_t idx = 0; idx < cnt; ++idx) {
        gather_one(idx);
      }
    }
#else
    for (std::size_t idx = 0; idx < cnt; ++idx) {
      gather_one(idx);
    }
#endif

    // Release physical UMA slots IMMEDIATELY before NVMe background write!
    for (const auto &p : detached) {
      try {
        freed_pages += pool->release_page(p.physical_slot);
      } catch (...) {
      }
    }

    {
      std::scoped_lock pend_lock(pending_cold_pages_mutex);
      auto &pend_vec = slot_pending_cold_pages[slot_idx];
      pend_vec.reserve(pend_vec.size() + cnt);
      for (std::size_t idx = 0; idx < cnt; ++idx) {
        if (!staged[idx].ok) {
          std::scoped_lock lock(kv_accel_cold_mutex);
          (void)actkv.remove_cold_page(detached[idx].meta.original_rope_pos);
          continue;
        }
        try {
          auto fut = nvme_tier->write_preframed_page_block_async(
              std::move(staged[idx].buffer), staged[idx].crc,
              staged[idx].rope_mode, staged[idx].yarn_factor);
          pend_vec.push_back(PendingColdPageWrite{
              .summary = {},
              .handle_future = std::move(fut),
              .is_l1_to_l2_transition = true,
              .original_rope_pos = detached[idx].meta.original_rope_pos,
          });
        } catch (...) {
          std::scoped_lock lock(kv_accel_cold_mutex);
          (void)actkv.remove_cold_page(detached[idx].meta.original_rope_pos);
        }
      }
    }

    if (wait_nvme) {
      harvest_cold_page_writes(slot_idx, /*wait_all=*/true);
    }
    refresh_slot_kv_uma_accounting();
    return freed_pages * page_bytes_u64;
  }

  void service_uma_l1_pressure_on_owner_thread(
      std::size_t slot_idx, bool no_gpu_in_flight,
      std::uint32_t min_free_pages_slack = 0U) noexcept {
    if (!no_gpu_in_flight || !kv_accel_resolution.p1_actkv_enabled ||
        slot_idx >= slot_actkv_managers.size() ||
        slot_actkv_managers[slot_idx] == nullptr) {
      return;
    }
    harvest_cold_page_writes(slot_idx, /*wait_all=*/false);
    auto *pool = program_at(slot_idx).kv_page_pool();
    if (pool == nullptr || pool->l1_parked_pages() == 0U) {
      return;
    }
    const std::uint64_t page_b =
        std::max<std::uint64_t>(1ULL, kv_per_page_all_layers_bytes);
    std::uint64_t bytes_needed =
        pending_l1_reclaim_bytes_.exchange(0ULL, std::memory_order_acq_rel);
    if (uma_arbiter != nullptr) {
      const auto snap = uma_arbiter->snapshot();
      if (snap.above_high_watermark) {
        const std::uint64_t used =
            snap.pinned_bytes + snap.warm_reclaimable_bytes;
        const std::uint64_t target_total =
            std::max(snap.pinned_bytes, snap.low_watermark_bytes);
        if (used > target_total) {
          bytes_needed = std::max(bytes_needed, used - target_total);
        }
      }
    }
    std::uint32_t pages_to_offload = 0U;
    if (bytes_needed > 0ULL) {
      pages_to_offload = static_cast<std::uint32_t>(
          std::min<std::uint64_t>(pool->l1_parked_pages(),
                                  (bytes_needed + page_b - 1ULL) / page_b));
    }
    if (min_free_pages_slack > 0U && pool->free_pages() < min_free_pages_slack) {
      const std::uint32_t slack_deficit =
          min_free_pages_slack - pool->free_pages();
      pages_to_offload = std::max<std::uint32_t>(
          pages_to_offload,
          std::min<std::uint32_t>(pool->l1_parked_pages(), slack_deficit));
    }
    if (pages_to_offload > 0U) {
      const std::uint64_t freed =
          offload_slot_l1_pages_to_l2(slot_idx, pages_to_offload,
                                      /*wait_nvme=*/false);
      if (bytes_needed > freed) {
        pending_l1_reclaim_bytes_.fetch_add(bytes_needed - freed,
                                            std::memory_order_relaxed);
      }
    }
  }

  void service_uma_warm_pressure_on_owner_thread(std::size_t slot_idx,
                                                 bool no_gpu_in_flight) noexcept {
    if (!no_gpu_in_flight) {
      return;
    }
    if (kv_accel_resolution.p1_actkv_enabled) {
      service_uma_l1_pressure_on_owner_thread(slot_idx, true);
      return;
    }
    if (uma_arbiter != nullptr && uma_arbiter->above_high_watermark()) {
      (void)uma_arbiter->drain_if_above_high_watermark_sync(
          /*async_allowed=*/true);
    }
  }

  void reclaim_peer_l1_pages_on_owner_thread(
      std::size_t requester_slot, std::uint32_t target_free_pages) noexcept {
    if (!kv_accel_resolution.p1_actkv_enabled || target_free_pages == 0U ||
        requester_slot >= occupied.size()) {
      return;
    }
    auto *req_pool = program_at(requester_slot).kv_page_pool();
    if (req_pool == nullptr || req_pool->free_pages() >= target_free_pages) {
      return;
    }
    for (std::size_t s = 0; s < occupied.size(); ++s) {
      if (s == requester_slot || !slot_initialized(s) ||
          s >= slot_actkv_managers.size() ||
          slot_actkv_managers[s] == nullptr) {
        continue;
      }
      if (req_pool->free_pages() >= target_free_pages) {
        break;
      }
      harvest_cold_page_writes(s, /*wait_all=*/false);
      auto *peer_pool = program_at(s).kv_page_pool();
      if (peer_pool == nullptr || peer_pool->l1_parked_pages() == 0U) {
        continue;
      }
      const std::uint32_t deficit = target_free_pages - req_pool->free_pages();
      const std::uint32_t to_free =
          std::min<std::uint32_t>(peer_pool->l1_parked_pages(), deficit);
      if (to_free > 0U) {
        (void)offload_slot_l1_pages_to_l2(s, to_free, /*wait_nvme=*/false);
      }
    }
  }

  std::uint64_t reclaim_warm_bytes_impl(std::uint64_t target_bytes,
                                        bool async_allowed) noexcept {
    if (target_bytes == 0ULL) {
      return 0ULL;
    }
    std::uint64_t freed_total = 0ULL;
    {
      // The owner may be copying a hot payload with the metadata lock open.
      // For synchronous pressure/load reclaim off-owner, retry briefly so a
      // concurrent payload copy doesn't silently skip reclaim with 0 freed.
      std::unique_lock payload_lock(prefix_payload_mutex, std::try_to_lock);
      if (!payload_lock.owns_lock() && !async_allowed &&
          !is_on_owner_thread()) {
        for (int retry = 0; retry < 50 && !payload_lock.owns_lock(); ++retry) {
          std::this_thread::sleep_for(std::chrono::microseconds(500));
          payload_lock.try_lock();
        }
      }
      if (payload_lock.owns_lock()) {
        std::scoped_lock cache_lock(prefix_cache_mutex);
        auto [evicted, freed_pref] = prefix_cache.reclaim_for_uma_pressure(
            target_bytes, /*respect_guaranteed_floor=*/async_allowed,
            /*sync_release=*/!async_allowed,
            [this](std::size_t s) -> QwenForward & { return program_at(s); });
        (void)evicted;
        freed_total += freed_pref;
        refresh_prefix_uma_accounting_locked();
      }
    }
    if (freed_total < target_bytes && blend_cache && blend_cache->enabled()) {
      const std::uint64_t rem = target_bytes - freed_total;
      const std::uint64_t cur_blend = blend_cache->cached_bytes();
      const std::uint64_t target_blend =
          (cur_blend > rem) ? (cur_blend - rem) : 0ULL;
      freed_total += blend_cache->trim_to_bytes(target_blend);
    }
    if (freed_total < target_bytes && program != nullptr) {
      const std::uint64_t free_slabs_before =
          program->uma_checkpoint_pool_free_bytes();
      if (free_slabs_before > 0ULL) {
        program->trim_uma_checkpoint_pool(0U);
        const std::uint64_t free_slabs_after =
            program->uma_checkpoint_pool_free_bytes();
        if (free_slabs_before > free_slabs_after) {
          freed_total += (free_slabs_before - free_slabs_after);
        }
        refresh_live_rigid_uma_bytes();
        recompute_effective_uma_gauges();
      }
    }
    if (freed_total < target_bytes) {
      const std::uint64_t rem_slots = target_bytes - freed_total;
      if (is_on_owner_thread()) {
        const auto rep = shrink_idle_secondary_slots_on_owner(rem_slots);
        freed_total += rep.freed_bytes;
      } else {
        std::uint64_t cur =
            pending_off_owner_slot_shrink_bytes.load(std::memory_order_relaxed);
        while (cur < rem_slots &&
               !pending_off_owner_slot_shrink_bytes.compare_exchange_weak(
                   cur, rem_slots, std::memory_order_release,
                   std::memory_order_relaxed)) {
        }
        std::function<void()> cb;
        {
          std::scoped_lock lk(slot_builder_mutex);
          cb = slot_ready_cb;
        }
        if (cb) cb();
      }
    }
    if (freed_total >= target_bytes || !kv_accel_resolution.p1_actkv_enabled) {
      return freed_total;
    }

    const std::uint64_t rem_l1 = target_bytes - freed_total;
    const std::uint64_t page_b =
        std::max<std::uint64_t>(1ULL, kv_per_page_all_layers_bytes);
    const bool on_owner = is_on_owner_thread();
    bool any_occupied_with_l1 = false;
    {
      std::scoped_lock occ_lock(uma_reclaim_mutex);
      for (std::size_t s = 0; s < occupied.size() && freed_total < target_bytes;
           ++s) {
        if (!slot_initialized(s)) {
          continue;
        }
        if (occupied[s] && !on_owner) {
          if (const auto *pool = program_at(s).kv_page_pool();
              pool != nullptr && pool->l1_parked_pages() > 0U) {
            any_occupied_with_l1 = true;
          }
          continue;
        }
        auto *pool = program_at(s).kv_page_pool();
        if (pool == nullptr || pool->l1_parked_pages() == 0U) {
          continue;
        }
        const std::uint64_t still_needed = target_bytes - freed_total;
        const std::uint32_t max_p = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(
                pool->l1_parked_pages(),
                (still_needed + page_b - 1ULL) / page_b));
        freed_total += offload_slot_l1_pages_to_l2(
            s, max_p, /*wait_nvme=*/!async_allowed);
      }
    }
    if (freed_total < target_bytes && any_occupied_with_l1) {
      const std::uint64_t defer_bytes = std::min<std::uint64_t>(
          rem_l1,
          uma_gauges ? uma_gauges->l1_parked_bytes.load(
                           std::memory_order_relaxed)
                     : rem_l1);
      std::uint64_t cur =
          pending_l1_reclaim_bytes_.load(std::memory_order_relaxed);
      while (cur < defer_bytes &&
             !pending_l1_reclaim_bytes_.compare_exchange_weak(
                 cur, defer_bytes, std::memory_order_release,
                 std::memory_order_relaxed)) {
      }
    }
    return freed_total;
  }

  SamplingContract sampling_contract = SamplingContract::LegacyRejectionV1;
  bool rolling_prefix_cache = false;
  bool inflight_prefix_share_enabled = false;
  std::atomic<std::uint64_t> next_inflight_producer_id{1};
  bool prefix_cache_persist_on_shutdown = true;
  PromptLookupMode prompt_lookup_mode = PromptLookupMode::Auto;
  DFlashVerifyMode dflash_verify_mode = DFlashVerifyMode::Auto;
  bool chunked_prefill_enabled = true;
  bool publish_warm_anchor = true;
  bool yield_for_warm_admission = true;
  std::uint32_t configured_prefill_chunk_size = 0;
  bool long_prompt_speed_priority = false;
  KvAccelConfig kv_accel_config{};
  RopeScalingConfig rope_scaling_config{};
  std::uint32_t max_context_tokens = 0;
  bool allow_decoupled_kv_pool = false;
  bool mtp_decoupled_kv_pool = false;
  std::string load_fallback_reason;
  std::string kv_arch_adapter_name;
  KvAccelResolution kv_accel_resolution{};
  std::unique_ptr<NvmeKvTier> nvme_tier;
  mutable std::mutex kv_accel_cold_mutex;
  mutable std::mutex pending_cold_pages_mutex;
  mutable std::mutex uma_reclaim_mutex;
  mutable std::mutex dsv41_heavy_prefill_mutex;
  dsv41::DeepSeekV41RuntimePolicy dsv41_policy{};
  std::uint64_t dsv41_registered_engram_reserve_bytes = 0;
  // Only the owner and UMA eviction mutate checkpoint payloads/leases.
  mutable std::mutex prefix_payload_mutex;
  mutable prefix_detail::PrefixMetadataMutex prefix_cache_mutex;
  mutable std::mutex scheduler_hint_mutex;
  SchedulerHint last_scheduler_hint{};
  std::shared_ptr<UmaMemoryArbiter> uma_arbiter;
  std::uint32_t uma_arbiter_client_id = 0;
  std::shared_ptr<UmaAtomicGauges> uma_gauges;
  std::shared_ptr<UmaCallbackGate> uma_callback_gate;
  std::uint64_t rigid_model_and_workspace_bytes = 0;
  std::uint64_t kv_per_page_all_layers_bytes = 0;
  bool strict_prefix_cap = false;
  std::uint64_t elastic_prefix_max_bytes_manual = 0;
  std::atomic<std::uint64_t> pending_l1_reclaim_bytes_{0};
  std::atomic<bool> has_owner_thread_id_{false};
  std::atomic<std::thread::id> owner_thread_id_{};
  std::vector<std::unique_ptr<ActKvLiteManager>> slot_actkv_managers;
  std::vector<std::vector<PendingColdPageWrite>> slot_pending_cold_pages;
  std::vector<std::uint32_t> slot_kv_active_ceiling_pages;
  ExecutionIdentityFields execution_fields;
  std::string execution_identity;
  std::string nvme_compat_identity;
  double nvme_index_load_ms = 0.0;
  std::uint64_t nvme_index_entries = 0;
  std::uint64_t cache_budget_bytes = 0;
  std::size_t pin_prefix_min_tokens = 0;
  SharedPrefixCache<SamplingKey> prefix_cache;
  std::unique_ptr<detail::ChunkBlendCache> blend_cache;
  std::uint64_t blend_model_exec_hash = 0;
  std::string companion_id;
  MetalContext context;
  QwenModelConfig config;
  MaterializedModel weights, draft_weights, draft_weights_v2,
      mtp_external_weights, engram_external_weights;
  std::string engram_artifact_filename = "embedded";
  QwenLayerCatalog layers;
  std::unique_ptr<QwenForward> program;
  std::unique_ptr<DFlashForward> draft;
  std::unique_ptr<DFlashForward> draft_v2;
  std::unique_ptr<MtpForward> mtp;
// [P2-4] Bounded host-side LRU cache of ViT + PatchMerger output embeddings
// keyed by (image.sha256, grid_t, grid_h, grid_w) so repeated images in
// multi-turn conversations skip ViT re-encoding.
class VisionFeatureCache {
public:
  struct Key {
    std::array<std::uint8_t, 32> sha256{};
    std::int32_t grid_t = 0;
    std::int32_t grid_h = 0;
    std::int32_t grid_w = 0;
    bool operator==(const Key &) const noexcept = default;
  };

  struct KeyHash {
    std::size_t operator()(const Key &k) const noexcept {
      std::uint64_t h = 0;
      std::memcpy(&h, k.sha256.data(), sizeof(h));
      h ^= static_cast<std::uint64_t>(k.grid_t) * 0x9E3779B97F4A7C15ULL;
      h ^= (static_cast<std::uint64_t>(k.grid_h) << 32) ^
           static_cast<std::uint64_t>(k.grid_w);
      return static_cast<std::size_t>(h);
    }
  };

  explicit VisionFeatureCache(
      std::size_t max_entries = 64U,
      std::size_t max_bytes = 128ULL * 1024ULL * 1024ULL)
      : max_entries_(max_entries), max_bytes_(max_bytes) {}

  [[nodiscard]] std::optional<std::vector<std::byte>> get(const Key &k) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = map_.find(k);
    if (it == map_.end()) {
      return std::nullopt;
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    return it->second->embeds_bf16;
  }

  void put(const Key &k, std::vector<std::byte> embeds_bf16) {
    const std::size_t item_bytes = embeds_bf16.size();
    if (item_bytes == 0U || item_bytes > max_bytes_) {
      return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (auto it = map_.find(k); it != map_.end()) {
      total_bytes_ -= it->second->embeds_bf16.size();
      it->second->embeds_bf16 = std::move(embeds_bf16);
      total_bytes_ += item_bytes;
      lru_.splice(lru_.begin(), lru_, it->second);
    } else {
      lru_.push_front(Entry{k, std::move(embeds_bf16)});
      map_.emplace(k, lru_.begin());
      total_bytes_ += item_bytes;
    }
    while ((map_.size() > max_entries_ || total_bytes_ > max_bytes_) &&
           !lru_.empty()) {
      const auto &tail = lru_.back();
      total_bytes_ -= tail.embeds_bf16.size();
      map_.erase(tail.key);
      lru_.pop_back();
    }
  }

  struct Snapshot {
    std::uint64_t used_bytes = 0;
    std::uint64_t budget_bytes = 0;
    std::uint64_t entries = 0;
  };

  [[nodiscard]] Snapshot snapshot() const {
    std::lock_guard<std::mutex> lock(mu_);
    return Snapshot{
        .used_bytes = total_bytes_,
        .budget_bytes = max_bytes_,
        .entries = map_.size(),
    };
  }

  std::pair<std::uint64_t, std::uint64_t> clear_with_counts() {
    std::lock_guard<std::mutex> lock(mu_);
    const std::uint64_t evicted = map_.size();
    const std::uint64_t freed = total_bytes_;
    map_.clear();
    lru_.clear();
    total_bytes_ = 0U;
    return {evicted, freed};
  }

  std::uint64_t clear() { return clear_with_counts().second; }

private:
  struct Entry {
    Key key;
    std::vector<std::byte> embeds_bf16;
  };
  std::size_t max_entries_;
  std::size_t max_bytes_;
  std::size_t total_bytes_ = 0U;
  std::list<Entry> lru_;
  std::unordered_map<Key, typename std::list<Entry>::iterator, KeyHash> map_;
  mutable std::mutex mu_;
};

  std::unique_ptr<QwenVisionEngine> vision_engine;
  VisionFeatureCache vision_feature_cache;
  std::vector<MtpDepthController> mtp_controllers;
  std::unique_ptr<TargetGpuVerifier> gpu_verifier;

  [[nodiscard]] bool qwen4_needs_cpu_ple_staging() const noexcept {
    if (!config.is_qwen4_exp)
      return false;
    for (const auto &layer : layers.layers()) {
      if (layer.ple && !layer.ple->shards.empty()) {
        const MaterializedModel &ple_w =
            layer.ple->from_external_engram ? engram_external_weights : weights;
        if (!ple_w.valid() || !ple_w.has_object(layer.ple->shards.front().object_id)) {
          return true;
        }
      }
    }
    return false;
  }
  std::string artifact_id, route_table_id;
  DFlash2ModelConfig slot_draft_config;
  std::filesystem::path slot_libraries, slot_draft_libraries;
  std::optional<QwenLinearRouteOverride> slot_route_override;
  std::optional<QwenMoeRouteOverride> slot_moe_override;
  std::string slot_kv_dtype = "bf16";
  std::uint32_t slot_dflash_draft_tokens = 0;
  std::uint32_t slot_mtp_draft_tokens = 0;
  std::uint32_t mtp_shared_kv_pages = 0;
  std::uint64_t effective_ws_limit_bytes = 0;
  bool slot_speculative = false, slot_mtp_enabled = false,
       slot_gpu_verify = false, slot_attention_split = false,
       slot_batch_enabled = false, lazy_secondary_slots = false;
  LazyExtraSlotConfig lazy_slot_cfg{};
  std::function<bool()> mtp_kv_reclaimer_fn;
  mutable std::mutex slot_init_mutex;
  std::atomic<bool> external_gpu_contended{false};
  std::vector<ExtraSlot> extra_slots;
  mutable std::mutex slot_builder_mutex;
  std::condition_variable slot_builder_cv;
  std::atomic<bool> has_staged_slots{false};
  std::atomic<bool> slot_builder_stop{false};
  std::atomic<std::uint64_t> pending_off_owner_slot_shrink_bytes{0ULL};
  std::vector<SlotBuildState> slot_states;
  bool idle_scratch_armed_ = false;
  std::chrono::steady_clock::time_point last_idle_since_{};
  std::vector<ExtraSlot> staged_extra_slots;
  std::size_t desired_total_slots = 1U;
  bool pso_primed = false;
  std::uint64_t configured_memory_budget_bytes = 0ULL;
  bool slot_memory_capped = false;
  std::uint64_t slot_shortfall_bytes = 0ULL;
  std::uint64_t per_extra_slot_bytes = 0ULL;
  std::string slot_capacity_warning;
  bool slot_recommend_mmap_ple = false;
  std::vector<ExternalMemoryProcess> top_external_processes;
  std::chrono::steady_clock::time_point last_cap_probe_at{};
  std::function<void()> slot_ready_cb;
  std::vector<std::thread> slot_builder_threads;
  struct SlotMtpFrontierSnapshot {
    std::vector<std::uint32_t> tokens;
    std::vector<std::byte> pending_trunk;
    std::vector<std::byte> serialized_prefix;
    void clear() noexcept {
      tokens.clear();
      pending_trunk.clear();
      serialized_prefix.clear();
    }
  };
  std::vector<bool> occupied;
  std::vector<std::uint64_t> slot_last_session_hash;
  std::vector<SessionStreamRole> slot_last_stream_role;
  std::vector<std::uint64_t> slot_last_used_tick;
  std::uint64_t slot_lru_clock = 0;
  std::uint64_t next_anon_rolling_session_seq = 0;
  std::vector<PromptLookupDrafter> slot_pld_drafters;
  std::vector<Qwen4VerifyBudget> slot_q4_verify_budgets;
  Qwen4VerifyBudget slot0_q4_verify_budget_v2;
  std::optional<MetalBuffer> slot0_mtp_trunk_backup;
  std::optional<detail::forward::Profile> slot0_trunk_save_profile;
  std::optional<detail::forward::Profile> slot0_trunk_restore_profile;
  std::filesystem::path draft_libraries_dir;
  std::vector<std::optional<SpecBridgeProfile>> slot_spec_bridges;
  std::optional<SpecBridgeProfile> slot0_spec_bridge_v2;
  std::list<PackedSpecBridgeProfile> packed_spec_bridges;
  std::vector<std::optional<SlotTreeBridge>> slot_tree_bridges;
  std::optional<SlotTreeBridge> slot0_tree_bridge_v2;
  std::string qwen4_draft_policy = "auto";
  bool primary_draft_is_v2 = false;
  bool disable_spec_chain = false;
  bool disable_packed_spec_chain = false;
  bool disable_ple_async_chain = false;
  std::shared_ptr<GpuExecutionArbiter> gpu_arbiter;
  std::uint32_t gpu_arbiter_client_id = 0;
  bool gpu_arbiter_active = false;
  struct SlotDFlashPrefix {
    std::vector<std::uint32_t> tokens;
    std::uint64_t feature_epoch = 0;
    std::uint64_t restored_entry_id = 0;
    bool is_v2 = false;
  };
  std::vector<SlotDFlashPrefix> slot_dflash_prefix;
  std::vector<std::vector<std::uint32_t>> slot_committed_token_buffers;
  std::vector<SlotMtpFrontierSnapshot> slot_mtp_think_frontier;
  std::vector<SlotMtpFrontierSnapshot> slot_mtp_post_frontier;
  std::optional<std::pair<std::uint32_t, std::uint32_t>> think_token_ids;
  std::optional<std::pair<std::uint32_t, std::uint32_t>> tool_call_token_ids;
  std::vector<std::uint64_t> slot_rolling_think_anchor_ids;
  std::vector<std::uint64_t> slot_rolling_post_ids;
  std::unique_ptr<NativeBatchSampler> batch_sampler;
  std::unique_ptr<CoupledBatchSampler> coupled_batch_sampler;
  std::unique_ptr<SharedHeadProjection> shared_head;
  std::optional<MetalBuffer> anchor_logits;
  std::unique_ptr<PositionKeyedSampler> coupled_anchor_sampler;
  std::unique_ptr<LegacyAnchorSampler> legacy_anchor_sampler;
  std::vector<std::unique_ptr<RequestGpuSampler>> slot_request_samplers;
  bool shared_head_enabled = false;
  bool lm_head_tied = false;
  std::uint32_t primary_ws_rows = 1024;
  PrefillLinearMode effective_linear_mode = PrefillLinearMode::BFloat16;
  bool prefill_linear_fallback = false;
  std::string prefill_linear_fallback_reason;
  std::string model_quant_format;
  std::filesystem::path artifact_file_path;
  ArtifactSummary artifact_summary;
  std::string lora_adapter_path;
  std::string lora_mode_active;
  std::uint64_t lora_buffer_bytes = 0;
  std::uint32_t lora_adapted_layers = 0;
  std::shared_ptr<QwenMergedLoraOverrides> merged_lora;
  std::shared_ptr<QwenBypassLoraRuntime> bypass_lora;
  AdaptiveSpecController spec_controller;
  ContendedPrefillScheduler scheduler;
};

namespace {

std::filesystem::path
override_or_default(const LoadOptions &options, std::string_view key,
                    const std::filesystem::path &fallback) {
  const auto found = options.path_overrides.find(std::string(key));
  return found == options.path_overrides.end()
             ? fallback
             : std::filesystem::path(found->second);
}

[[nodiscard]] inline TokenLogprobStep
compute_logprob_step_f32(std::span<const float> logits,
                         std::int32_t chosen_token,
                         std::int32_t top_k) {
  TokenLogprobStep out;
  out.token_id = chosen_token;
  if (logits.empty()) {
    return out;
  }
  const std::size_t vocab = logits.size();
  float max_v = -std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < vocab; ++i) {
    const float v = logits[i];
    if (std::isfinite(v) && v > max_v) {
      max_v = v;
    }
  }
  if (!std::isfinite(max_v)) {
    return out;
  }
  double sum_exp = 0.0;
  for (std::size_t i = 0; i < vocab; ++i) {
    const float v = logits[i];
    if (std::isfinite(v)) {
      sum_exp += std::exp(static_cast<double>(v) - static_cast<double>(max_v));
    }
  }
  const double log_z =
      static_cast<double>(max_v) + (sum_exp > 0.0 ? std::log(sum_exp) : 0.0);
  if (chosen_token >= 0 && static_cast<std::size_t>(chosen_token) < vocab &&
      std::isfinite(logits[static_cast<std::size_t>(chosen_token)])) {
    out.logprob = static_cast<float>(
        static_cast<double>(logits[static_cast<std::size_t>(chosen_token)]) -
        log_z);
  }
  const std::size_t k = std::min<std::size_t>(
      static_cast<std::size_t>(std::clamp<std::int32_t>(top_k, 0, 20)), vocab);
  if (k > 0U) {
    struct Cand {
      float logit = -std::numeric_limits<float>::infinity();
      std::int32_t id = 0;
    };
    std::vector<Cand> top;
    top.reserve(k + 1U);
    auto worst = [&]() -> std::size_t {
      std::size_t idx = 0U;
      for (std::size_t j = 1U; j < top.size(); ++j) {
        if (top[j].logit < top[idx].logit ||
            (top[j].logit == top[idx].logit && top[j].id > top[idx].id)) {
          idx = j;
        }
      }
      return idx;
    };
    std::size_t worst_idx = 0U;
    for (std::size_t i = 0; i < vocab; ++i) {
      const float v = logits[i];
      if (!std::isfinite(v)) {
        continue;
      }
      if (top.size() < k) {
        top.push_back(Cand{v, static_cast<std::int32_t>(i)});
        if (top.size() == k) {
          worst_idx = worst();
        }
      } else if (v > top[worst_idx].logit) {
        top[worst_idx] = Cand{v, static_cast<std::int32_t>(i)};
        worst_idx = worst();
      }
    }
    std::sort(top.begin(), top.end(), [](const Cand &a, const Cand &b) {
      return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    });
    out.top_logprobs.reserve(top.size());
    for (const auto &c : top) {
      out.top_logprobs.push_back(TokenLogprobEntry{
          .token_id = c.id,
          .logprob = static_cast<float>(static_cast<double>(c.logit) - log_z),
      });
    }
  }
  return out;
}

class TokenPublisher final {
public:
  TokenPublisher(const std::vector<std::vector<std::int32_t>> &stop_sequences,
                 const std::vector<std::int32_t> &eos_token_ids,
                 const std::vector<std::int32_t> &think_start_tokens,
                 const std::vector<std::int32_t> &think_end_tokens,
                 bool think_in_prefill,
                 const EmitTokens &emit)
      : stop_sequences_(stop_sequences),
        eos_token_ids_(eos_token_ids),
        think_start_tokens_(think_start_tokens),
        think_end_tokens_(think_end_tokens),
        in_thinking_(think_in_prefill),
        emit_(emit) {
    max_think_len_ =
        std::max(think_start_tokens_.size(), think_end_tokens_.size());
    for (const auto &sequence : stop_sequences_) {
      maximum_stop_ = std::max(maximum_stop_, sequence.size());
    }
  }

  bool push(std::int32_t token,
            std::optional<TokenLogprobStep> lp = std::nullopt) {
    pending_.push_back(token);
    if (lp.has_value()) {
      pending_logprobs_.push_back(std::move(*lp));
    }
    if (max_think_len_ > 0U) {
      recent_.push_back(token);
      if (recent_.size() > max_think_len_) {
        recent_.erase(recent_.begin());
      }
    }
    if (std::find(eos_token_ids_.begin(), eos_token_ids_.end(), token) !=
        eos_token_ids_.end()) {
      matched_stop_len_ = 1U;
      pending_.pop_back();
      if (pending_logprobs_.size() > pending_.size()) {
        pending_logprobs_.resize(pending_.size());
      }
      flush_all();
      stopped_ = true;
      return false;
    }
    bool just_exited_thinking = false;
    if (!in_thinking_ && suffix_matches(recent_, think_start_tokens_)) {
      in_thinking_ = true;
    } else if (in_thinking_ && suffix_matches(recent_, think_end_tokens_)) {
      in_thinking_ = false;
      just_exited_thinking = true;
    }
    if (!in_thinking_ && !just_exited_thinking) {
      for (const auto &stop : stop_sequences_) {
        if (!stop.empty() && stop.size() <= pending_.size() &&
            std::equal(stop.rbegin(), stop.rend(), pending_.rbegin())) {
          matched_stop_len_ = stop.size();
          pending_.resize(pending_.size() - stop.size());
          if (pending_logprobs_.size() > pending_.size()) {
            pending_logprobs_.resize(pending_.size());
          }
          flush_all();
          stopped_ = true;
          return false;
        }
      }
    }
    const auto holdback =
        (!in_thinking_ && !just_exited_thinking && maximum_stop_ > 0U)
            ? (maximum_stop_ - 1U)
            : 0U;
    if (pending_.size() > holdback) {
      const auto count = pending_.size() - holdback;
      std::vector<TokenLogprobStep> lp_slice;
      if (pending_logprobs_.size() >= count) {
        lp_slice.assign(
            std::make_move_iterator(pending_logprobs_.begin()),
            std::make_move_iterator(pending_logprobs_.begin() +
                                    static_cast<std::ptrdiff_t>(count)));
        pending_logprobs_.erase(pending_logprobs_.begin(),
                                pending_logprobs_.begin() +
                                    static_cast<std::ptrdiff_t>(count));
      } else {
        pending_logprobs_.clear();
      }
      emit_({pending_.begin(),
             pending_.begin() + static_cast<std::ptrdiff_t>(count)},
            std::move(lp_slice));
      pending_.erase(pending_.begin(),
                     pending_.begin() + static_cast<std::ptrdiff_t>(count));
    }
    return true;
  }

  std::size_t preview_count(std::span<const std::int32_t> tokens) const {
    auto tail = pending_;
    auto sim_recent = recent_;
    bool sim_thinking = in_thinking_;
    std::size_t match_floor = 0U;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      const std::int32_t tok = tokens[i];
      tail.push_back(tok);
      if (max_think_len_ > 0U) {
        sim_recent.push_back(tok);
        if (sim_recent.size() > max_think_len_) {
          sim_recent.erase(sim_recent.begin());
        }
      }
      if (std::find(eos_token_ids_.begin(), eos_token_ids_.end(), tok) !=
          eos_token_ids_.end()) {
        return i + 1U;
      }
      bool just_exited = false;
      if (!sim_thinking && suffix_matches(sim_recent, think_start_tokens_)) {
        sim_thinking = true;
        match_floor = tail.size();
      } else if (sim_thinking && suffix_matches(sim_recent, think_end_tokens_)) {
        sim_thinking = false;
        just_exited = true;
        match_floor = tail.size();
      }
      if (!sim_thinking && !just_exited) {
        const std::size_t avail = tail.size() - match_floor;
        for (const auto &stop : stop_sequences_) {
          if (!stop.empty() && stop.size() <= avail &&
              std::equal(stop.rbegin(), stop.rend(), tail.rbegin())) {
            return i + 1U;
          }
        }
      }
    }
    return tokens.size();
  }
  void finish() { flush_all(); }
  [[nodiscard]] bool stopped() const { return stopped_; }
  [[nodiscard]] std::size_t matched_stop_length() const noexcept {
    return matched_stop_len_;
  }
  [[nodiscard]] std::size_t pending_count() const noexcept {
    return pending_.size();
  }

private:
  static bool suffix_matches(const std::vector<std::int32_t> &buf,
                             const std::vector<std::int32_t> &seq) noexcept {
    return !seq.empty() && seq.size() <= buf.size() &&
           std::equal(seq.rbegin(), seq.rend(), buf.rbegin());
  }

  void flush_all() {
    if (!pending_.empty()) {
      std::vector<TokenLogprobStep> lp_out;
      if (pending_logprobs_.size() == pending_.size()) {
        lp_out = std::move(pending_logprobs_);
      }
      pending_logprobs_.clear();
      emit_(std::move(pending_), std::move(lp_out));
      pending_.clear();
    } else {
      pending_logprobs_.clear();
    }
  }

  const std::vector<std::vector<std::int32_t>> &stop_sequences_;
  const std::vector<std::int32_t> &eos_token_ids_;
  const std::vector<std::int32_t> &think_start_tokens_;
  const std::vector<std::int32_t> &think_end_tokens_;
  std::size_t max_think_len_ = 0;
  bool in_thinking_ = false;
  const EmitTokens &emit_;
  std::vector<std::int32_t> pending_;
  std::vector<TokenLogprobStep> pending_logprobs_;
  std::vector<std::int32_t> recent_;
  std::size_t maximum_stop_ = 0;
  std::size_t matched_stop_len_ = 0;
  bool stopped_ = false;
};

GpuSamplingOptions sampling_options(
    const SamplingSpec &sampling,
    SamplingContract contract = SamplingContract::PositionCoupledV1,
    bool speculative_verify = false) {
  if (!std::isfinite(sampling.min_p) || sampling.min_p < 0.0F ||
      sampling.min_p > 1.0F || sampling.top_k < 0 ||
      std::uint32_t(sampling.top_k) > kMaxGpuTopK) {
    throw std::invalid_argument(
        "native backend supports min_p in [0,1] and top_k in [0,256] only");
  }
  if (contract == SamplingContract::LegacyRejectionV1 && speculative_verify &&
      sampling.temperature > 0.0F && sampling.top_k > int32_t(kMaxLegacyVerifyTopK)) {
    throw std::invalid_argument(
        "legacy speculative verify supports top_k <= 64 only");
  }
  return {.temperature = sampling.temperature,
          .top_k = static_cast<std::uint32_t>(sampling.top_k),
          .top_p = sampling.top_p,
          .seed = sampling.seed,
          .min_p = sampling.min_p};
}

TargetDistribution target_distribution(std::span<const float> logits,
                                       const GpuSamplingOptions &sampling) {
  std::vector<std::uint32_t> ids(logits.size());
  std::iota(ids.begin(), ids.end(), 0);
  for (auto value : logits)
    if (!std::isfinite(value))
      throw std::runtime_error("nonfinite target logits");
  const auto count =
      sampling.temperature > 0
          ? (sampling.top_k == 0U
                 ? ids.size()
                 : std::min<std::size_t>(sampling.top_k, ids.size()))
          : 1U;
  if (!count)
    throw std::invalid_argument("positive temperature requires target top-k");
  std::partial_sort(
      ids.begin(), ids.begin() + count, ids.end(), [&](auto a, auto b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
      });
  ids.resize(count);
  std::vector<float> scores;
  scores.reserve(count);
  for (auto id : ids)
    scores.push_back(logits[id]);
  auto dist = target_distribution_from_topk(
      ids, scores, std::uint32_t(logits.size()), sampling.temperature,
      sampling.top_p);
  if (sampling.temperature > 0.0F && sampling.min_p > 0.0F &&
      !scores.empty()) {
    const double max_score = double(scores[0]);
    for (std::size_t i = 1U; i < scores.size(); ++i) {
      const double rel =
          std::exp((double(scores[i]) - max_score) / double(sampling.temperature));
      if (rel < double(sampling.min_p)) {
        dist.probabilities[ids[i]] = 0.0F;
      }
    }
    double kept_sum = 0.0;
    for (auto id : ids) {
      kept_sum += double(dist.probabilities[id]);
    }
    if (kept_sum > 0.0 && std::isfinite(kept_sum)) {
      for (auto id : ids) {
        dist.probabilities[id] =
            float(double(dist.probabilities[id]) / kept_sum);
      }
    } else {
      dist.probabilities[ids[0]] = 1.0F;
    }
  }
  return dist;
}

[[nodiscard]] std::uint64_t
mix_stream_role_session_hash(std::uint64_t base_hash,
                             SessionStreamRole role) noexcept {
  if (base_hash == 0ULL || role == SessionStreamRole::MainInteractive) {
    return base_hash;
  }
  std::uint64_t h =
      base_hash ^
      (0x53545245414D524FULL + std::uint64_t(role) * 0x9E3779B97F4A7C15ULL);
  h = (h ^ (h >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  h = (h ^ (h >> 27U)) * 0x94D049BB133111EBULL;
  h ^= (h >> 31U);
  return (h == 0ULL) ? 1ULL : h;
}

[[nodiscard]] std::uint64_t
compute_request_session_hash(const SubmitRequest &req) noexcept {
  std::uint64_t h = req.session_id_hash;
  if (h == 0ULL && !req.session_id.empty()) {
    h = 14695981039346656037ULL;
    for (unsigned char ch : req.session_id) {
      h ^= std::uint64_t(ch);
      h *= 1099511628211ULL;
    }
  }
  return mix_stream_role_session_hash(h, req.stream_role);
}

} // namespace

// Unified single-slot & multi-slot request state machine (Ponytail P1-1).
// Both NativeBackend::execute (B=1) and stepped/batched concurrency route
// through NativeTask so telemetry, prefix caching, SpecSearch, and ReplaySSM
// stay in a single canonical implementation.
class NativeTask final : public BackendTask {
  friend class NativeBackend;

public:
  NativeTask(
      NativeBackend &backend, NativeQwenState &owner, std::size_t slot,
      SubmitRequest request, std::shared_ptr<std::atomic<bool>> cancelled,
      EmitTokens emit, GpuSamplingOptions sampling,
      std::shared_ptr<std::atomic<std::uint8_t>> cancel_flags = nullptr,
      std::optional<SharedPrefixCache<SamplingKey>::PreMatchedPrefix>
          pre_matched = std::nullopt)
      : backend_(backend), owner_(owner), slot_(slot),
        request_(std::move(request)), cancelled_(std::move(cancelled)),
        cancel_flags_(std::move(cancel_flags)), emit_(std::move(emit)),
        publisher_(request_.stop_token_seqs, request_.eos_token_ids,
                   request_.think_start_tokens, request_.think_end_tokens,
                   request_.think_in_prefill, emit_),
        sampling_(sampling) {
    if (!owner_.slot_committed_token_buffers.empty())
      committed_tokens_.swap(owner_.slot_committed_token_buffers.at(slot_));
    const auto borrowed_token_capacity = committed_tokens_.capacity();
    if (request_.sampling.has_penalties() || request_.thinking_budget ||
        request_.grammar_constraint != nullptr) {
      controls_.emplace(request_, std::uint32_t(owner_.config.vocab_size));
    }
    phase_temp_.init(request_.sampling, use_verify_parity_t1(),
                     controls_ && controls_->in_thinking());
    effective_session_id_hash_ = compute_request_session_hash(request_);
    if (slot_ < owner_.slot_last_session_hash.size()) {
      owner_.slot_last_session_hash[slot_] = effective_session_id_hash_;
      owner_.slot_last_stream_role[slot_] = request_.stream_role;
      owner_.slot_last_used_tick[slot_] = ++owner_.slot_lru_clock;
    }
    if (slot_ < owner_.slot_pld_drafters.size()) {
      owner_.pld_drafter_at(slot_).reset();
    }
    if (slot_ < owner_.slot_q4_verify_budgets.size()) {
      owner_.slot_q4_verify_budgets[slot_].reset();
    }
    if (slot_ == 0U) {
      owner_.slot0_q4_verify_budget_v2.reset();
    }
    owner_.update_arbiter_active();
    owner_.spec_controller.reset_slot(slot_, sampling_.temperature);
    if (slot_ < owner_.scheduler.bypass_skips.size())
      owner_.scheduler.bypass_skips[slot_] = 0;
    program().abort_verify();

    std::vector<std::uint32_t> prompt;
    prompt.reserve(request_.prompt_tokens.size());
    for (auto token : request_.prompt_tokens)
      prompt.push_back(std::uint32_t(token));
    prompt_owner_ = std::make_shared<const std::vector<std::uint32_t>>(std::move(prompt));
    prompt_ = *prompt_owner_;

    has_vision_input_ = request_.vision_input != nullptr &&
                        !request_.vision_input->images.empty();
    if (has_vision_input_) {
      if (owner_.vision_engine == nullptr) {
        throw std::invalid_argument(
            "Model does not have vision weights for image request");
      }
      vision_mrope_ = compute_qwen_mrope_positions(
          request_.prompt_tokens, owner_.config.vision_config,
          *request_.vision_input);
      for (const auto &sp : request_.vision_input->spans) {
        vision_last_end_offset_ = std::max<std::size_t>(
            vision_last_end_offset_, sp.token_offset + sp.token_count);
      }
      if (pre_matched.has_value() &&
          pre_matched->prompt_u32.size() == request_.prompt_tokens.size()) {
        prefix_key_owner_ = std::make_shared<const std::vector<std::uint32_t>>(
            std::move(pre_matched->prompt_u32));
      } else {
        prefix_key_owner_ =
            std::make_shared<const std::vector<std::uint32_t>>(
                build_prefix_cache_tokens(request_.prompt_tokens,
                                          request_.vision_input.get()));
      }
      prefix_key_ = *prefix_key_owner_;
    } else {
      prefix_key_owner_ = prompt_owner_;
      prefix_key_ = prompt_;
    }
    // [MODEL:Qwen3.8-27B] Stage 8 (WI8.1): Initialize thinking phase unconditionally
    // whenever think_token_ids are known (including Qwen3.8 prompt tail <think>\n).
    if (owner_.think_token_ids.has_value()) {
      if ((controls_ && controls_->in_thinking()) ||
          request_.sampling.start_in_thinking) {
        in_thinking_phase_ = true;
        saw_thinking_phase_ = true;
      } else if (!prompt_.empty()) {
        const auto [open_id, close_id] = *owner_.think_token_ids;
        const std::size_t tail = std::min<std::size_t>(8U, prompt_.size());
        bool saw_open = false;
        for (std::size_t i = prompt_.size() - tail; i < prompt_.size(); ++i) {
          if (prompt_[i] == open_id) {
            saw_open = true;
          } else if (prompt_[i] == close_id) {
            saw_open = false;
          }
        }
        in_thinking_phase_ = saw_open;
        if (saw_open) {
          saw_thinking_phase_ = true;
        }
      }
    } else if (is_muse_glimmer_15_30b_config(owner_.config) && !prompt_.empty()) {
      // [MODEL:Muse-Glimmer-1.5-30B] =self(19669)+<|message|>(200023) opens thinking; <|eom|>(200007) closes.
      constexpr std::uint32_t kMuseSelfTok = 19669U;
      constexpr std::uint32_t kMuseMsgTok = 200023U;
      constexpr std::uint32_t kMuseEomTok = 200007U;
      const std::size_t tail = std::min<std::size_t>(16U, prompt_.size());
      bool saw_open = false;
      std::uint32_t prev = 0U;
      for (std::size_t i = prompt_.size() - tail; i < prompt_.size(); ++i) {
        const std::uint32_t tok = prompt_[i];
        if (prev == kMuseSelfTok && tok == kMuseMsgTok) {
          saw_open = true;
        } else if (tok == kMuseEomTok) {
          saw_open = false;
        }
        prev = tok;
      }
      muse_prev_tok_ = prompt_.back();
      in_thinking_phase_ = saw_open;
      if (saw_open) {
        saw_thinking_phase_ = true;
      }
    }
    // [MODEL:Qwen4-35B-A3B] Select v2 for solo thinking on slot 0 when dual-draft auto is active.
    use_v2_draft_ = (slot_ == 0U) && owner_.qwen4_dual_draft_active() &&
                    (in_thinking_phase_ || request_.sampling.start_in_thinking) &&
                    (owner_.active_occupied_count() <= 1U);
    if (slot_ < owner_.slot_pld_drafters.size()) {
      owner_.pld_drafter_at(slot_).set_prompt_boundary(prompt_.size());
    }

    session_rope_scaling_ = owner_.resolve_session_rope_scaling(
        prompt_.size(), request_.max_new_tokens);
    session_execution_identity_ =
        owner_.session_execution_identity_for(session_rope_scaling_);
    program().configure_rope_scaling(session_rope_scaling_);
    if (mtp() && !is_structured_classifier()) {
      mtp()->configure_rope_scaling(session_rope_scaling_);
    }
    if (owner_.kv_accel_resolution.p1_actkv_enabled &&
        slot_ < owner_.slot_actkv_managers.size() &&
        owner_.slot_actkv_managers[slot_] != nullptr) {
      std::scoped_lock lock(owner_.kv_accel_cold_mutex);
      owner_.slot_actkv_managers[slot_]->set_active_rope_scaling(
          effective_session_kv_rope_mode(),
          session_rope_scaling_.effective_factor);
    }
    {
      std::scoped_lock lock(backend_.stats_mutex_);
      backend_.backend_stats_.rope_scaling_mode =
          std::string(rope_scaling_mode_to_string(session_rope_scaling_.mode));
      backend_.backend_stats_.rope_yarn_factor_effective =
          session_rope_scaling_.effective_factor;
      backend_.backend_stats_.rope_yarn_active = session_rope_scaling_.active;
    }

    const bool has_control_override =
        controls_ &&
        (request_.sampling.has_penalties() || controls_->is_grammar_active() ||
         controls_->forced_token().has_value());
    bool prefix_same_slot = false;
    std::uint64_t restored_feature_epoch = 0;
    bool restored_mtp_prefix = false;
    bool restored_is_pinned = false;
    std::vector<ColdKvPageSummary> restored_evicted_summaries;
    std::uint64_t matched_unpinned_session_hash = 0ULL;
    if (owner_.prefix_cache.enabled() &&
        (!request_.return_logprobs || prefix_key_.size() > 1U)) {
      prefix_detail::PayloadLock cache_lock(
          owner_.prefix_payload_mutex, owner_.prefix_cache_mutex, "restore",
          slot_, &request_stats_.prefix_payload_cpu_ms);
      owner_.prefix_cache.drain_completed_archives(&cache_lock);
      const std::span<const std::uint32_t> lookup_key =
          request_.return_logprobs
              ? prefix_key_.first(prefix_key_.size() - 1U)
              : prefix_key_;
      std::optional<SharedPrefixCache<SamplingKey>::MatchResult> match;
      std::optional<SharedPrefixCache<SamplingKey>::ColdMatchResult> cold_match;
      if (!request_.return_logprobs && pre_matched.has_value()) {
        if (pre_matched->hot_match.has_value()) {
          if (const auto idx = owner_.prefix_cache.find_entry_index_by_id(
                  pre_matched->hot_match->entry_id);
              idx.has_value()) {
            match = pre_matched->hot_match;
            match->entry_index = *idx;
          } else {
            match = owner_.prefix_cache.find_best_prehashed(
                session_execution_identity_, lookup_key,
                pre_matched->page_hashes, owner_.effective_prefill_contract(),
                !has_vision_input_ && owner_.mtp_shared_kv_pages != 0U);
          }
        }
        if (pre_matched->cold_match.has_value()) {
          cold_match = pre_matched->cold_match;
        } else if (owner_.prefix_cache.nvme_tier_active()) {
          cold_match = owner_.prefix_cache.find_best_cold_prehashed(
              session_execution_identity_, lookup_key,
              pre_matched->page_hashes, owner_.effective_prefill_contract(),
              !has_vision_input_ && owner_.mtp_shared_kv_pages != 0U);
        }
        pre_matched_page_hashes_ = std::move(pre_matched->page_hashes);
      } else {
        auto page_hashes = prefix_detail::compute_page_hashes(lookup_key);
        match = owner_.prefix_cache.find_best_prehashed(
            session_execution_identity_, lookup_key, page_hashes,
            owner_.effective_prefill_contract(),
            !has_vision_input_ && owner_.mtp_shared_kv_pages != 0U);
        if (owner_.prefix_cache.nvme_tier_active()) {
          cold_match = owner_.prefix_cache.find_best_cold_prehashed(
              session_execution_identity_, lookup_key, page_hashes,
              owner_.effective_prefill_contract(),
              !has_vision_input_ && owner_.mtp_shared_kv_pages != 0U);
        }
        pre_matched_page_hashes_ = std::move(page_hashes);
      }
      if (match.has_value() &&
          is_strictly_inside_image_span(match->matched_tokens)) {
        match.reset();
      }
      if (cold_match.has_value() &&
          is_strictly_inside_image_span(cold_match->matched_tokens)) {
        cold_match.reset();
      }
      bool restored_from_cold = false;
      if (cold_match.has_value() &&
          (!match.has_value() ||
           cold_match->matched_tokens > match->matched_tokens)) {
        auto cold = owner_.prefix_cache.restore_cold_into_slot(
            cold_match->session_key, slot_,
            [&](std::size_t s) -> QwenForward & { return owner_.program_at(s); },
            /*promote_pinned_to_uma=*/true, &cache_lock);
        if (cold.restored) {
          restored_from_cold = true;
          prefix_same_slot = false;
          restored_is_pinned = cold.pinned;
          offset_ = cold.tokens.size();
          if (cold.has_mtp && mtp() != nullptr && !cold.mtp_serialized.empty()) {
            try {
              restored_mtp_prefix = mtp()->restore_serialized_prefix(
                  cold.mtp_serialized, std::uint32_t(offset_ - 1U));
            } catch (...) {
              restored_mtp_prefix = false;
            }
          }
          if (restored_mtp_prefix && cold.promoted_entry_id != 0ULL &&
              owner_.mtp_shared_kv_pages != 0U && mtp() != nullptr &&
              mtp()->committed_tokens() + 1U == std::uint32_t(offset_) &&
              mtp()->has_pending_trunk()) {
            try {
              if (auto ckpt = mtp()->checkpoint_prefix()) {
                static_cast<void>(owner_.prefix_cache.attach_mtp_to_entry(
                    cold.promoted_entry_id, std::move(*ckpt)));
              }
            } catch (...) {
            }
          }
          matched_tokens_ = offset_;
          matched_entry_id_ = cold.promoted_entry_id;
          transfer_active_junction_lease_locked(matched_entry_id_);
          matched_pinned_prefix_ = cold.pinned && (offset_ < prompt_.size());
          matched_checkpoint_kind_ = cold.kind;
          if (!cold.pinned && cold.session_id_hash != 0ULL) {
            matched_unpinned_session_hash = cold.session_id_hash;
          }
          committed_tokens_ = std::move(cold.tokens);
          if (offset_ == prompt_.size()) {
            if (!has_control_override &&
                cold.sampled_key == make_sampling_key(request_.sampling)) {
              step_.token = cold.sampled_token;
            } else {
              pending_anchor_logits_ = std::move(cold.last_logits);
              needs_anchor_resample_ = true;
            }
          }
          std::scoped_lock lock(backend_.stats_mutex_);
          ++backend_.backend_stats_.prefix_hits;
          if (offset_ < prompt_.size())
            ++backend_.backend_stats_.prefix_partial_hits;
          backend_.backend_stats_.prefix_restored_tokens += offset_;
          ++backend_.backend_stats_.kvmem_session_restores_total;
        }
      }
      if (!restored_from_cold && match.has_value()) {
        bool cross_slot = false;
        auto &hit = owner_.prefix_cache.restore_into_slot(
            match->entry_index, slot_,
            [&](std::size_t s) -> QwenForward & { return owner_.program_at(s); },
            cross_slot, &cache_lock);
        prefix_same_slot = !cross_slot;
        restored_feature_epoch = hit.continuation.source_feature_epoch;
        restored_hot_entry_id_ = hit.id;
        restored_is_pinned = hit.pinned;
        offset_ = hit.token_span().size();
        matched_tokens_ = offset_;
        matched_entry_id_ = hit.id;
        transfer_active_junction_lease_locked(matched_entry_id_);
        matched_pinned_prefix_ = hit.pinned && (offset_ < prompt_.size());
        matched_checkpoint_kind_ = hit.kind;
        if (!hit.pinned && hit.session_id_hash != 0ULL) {
          matched_unpinned_session_hash = hit.session_id_hash;
        }
        if (offset_ == prompt_.size()) {
          if (!has_control_override &&
              hit.sampled_key == make_sampling_key(request_.sampling)) {
            step_.token = hit.sampled_token;
          } else {
            needs_anchor_resample_ = true;
          }
        }
        {
          prefix_detail::PayloadLock::Unlocked unlocked(&cache_lock,
                                                       "hot_restore_payload");
          // The matched prefix was compared token-for-token with this request.
          committed_tokens_.assign(prefix_key_.begin(),
                                   prefix_key_.begin() + std::ptrdiff_t(offset_));
          unlocked.finish_phase("restore_committed_tokens");
          if (!restored_is_pinned)
            restored_evicted_summaries = hit.continuation.kv_evicted_summaries;
          if (needs_anchor_resample_)
            pending_anchor_logits_ = hit.last_logits;
          unlocked.finish_phase("restore_summaries_and_logits");
          if (hit.mtp && owner_.mtp_shared_kv_pages != 0U) {
            mtp()->restore_prefix(*hit.mtp, std::uint32_t(offset_ - 1U));
            restored_mtp_prefix = true;
          }
          unlocked.finish_phase("restore_mtp");
        }
        std::scoped_lock lock(backend_.stats_mutex_);
        ++backend_.backend_stats_.prefix_hits;
        if (cross_slot)
          ++backend_.backend_stats_.prefix_shared_hits;
        if (offset_ < prompt_.size())
          ++backend_.backend_stats_.prefix_partial_hits;
        backend_.backend_stats_.prefix_restored_tokens += offset_;
      } else if (!restored_from_cold) {
        {
          prefix_detail::PayloadLock::Unlocked unlocked(&cache_lock, "cold_reset");
          program().reset();
        }
        matched_entry_id_ = 0;
        committed_tokens_.clear();
        owner_.prefix_cache.record_miss(
            prefix_detail::finish_prompt_hash(prefix_key_,
                                              pre_matched_page_hashes_));
        std::scoped_lock lock(backend_.stats_mutex_);
        ++backend_.backend_stats_.prefix_misses;
      }
      owner_.refresh_prefix_uma_accounting_locked();
    } else {
      program().reset();
      matched_entry_id_ = 0;
      committed_tokens_.clear();
    }
    restored_pinned_prefix_ = restored_is_pinned;
    if (trace_native_requests() && borrowed_token_capacity != 0 && offset_ != 0) {
      std::fprintf(stderr, "miv committed_token_buffer slot=%zu capacity=%zu "
                           "restored=%zu\n",
                   slot_, borrowed_token_capacity, offset_);
    }
    if (!is_structured_classifier() && owner_.rolling_prefix_cache &&
        effective_session_id_hash_ == 0ULL) {
      if (request_.stream_role == SessionStreamRole::MainInteractive &&
          matched_unpinned_session_hash != 0ULL) {
        effective_session_id_hash_ = matched_unpinned_session_hash;
      } else {
        const std::uint64_t seq = ++owner_.next_anon_rolling_session_seq;
        std::uint64_t raw_hash = 0x9E3779B97F4A7C15ULL ^ seq;
        if (raw_hash == 0ULL) {
          raw_hash = 1ULL;
        }
        effective_session_id_hash_ =
            mix_stream_role_session_hash(raw_hash, request_.stream_role);
      }
      if (slot_ < owner_.slot_last_session_hash.size()) {
        owner_.slot_last_session_hash[slot_] = effective_session_id_hash_;
      }
    }
    if (has_vision_input_) {
      if (auto *df = owner_.draft_at(slot_); df != nullptr) {
        if (slot_ < owner_.slot_dflash_prefix.size()) {
          owner_.slot_dflash_prefix[slot_] = {};
        }
        df->reset();
      }
      if (slot_ == 0U && owner_.draft_v2 != nullptr) {
        owner_.draft_v2->reset();
      }
      if (offset_ >= vision_last_end_offset_) {
        program().set_mrope_position_delta(vision_mrope_.mrope_position_delta);
      } else {
        const auto &images = request_.vision_input->images;
        const bool uma_soft_or_higher =
            owner_.uma_arbiter != nullptr &&
            owner_.uma_arbiter->last_pressure_level() >=
                UmaPressureLevel::Soft;
        if (uma_soft_or_higher) {
          (void)owner_.vision_feature_cache.clear();
          vision_encoded_ = owner_.vision_engine->encode_images(images);
        } else {
          const auto &vc = owner_.vision_engine->config();
          const std::size_t row_bytes =
              static_cast<std::size_t>(vc.out_hidden_size) *
              sizeof(std::uint16_t);
          std::vector<std::optional<std::vector<std::byte>>> per_image(
              images.size());
          std::vector<std::size_t> miss_indices;
          std::vector<PreprocessedVisionImage> missed_images;
          miss_indices.reserve(images.size());
          missed_images.reserve(images.size());
          for (std::size_t idx = 0; idx < images.size(); ++idx) {
            const auto &im = images[idx];
            const NativeQwenState::VisionFeatureCache::Key fkey{
                im.sha256, im.grid_t, im.grid_h, im.grid_w};
            if (auto cached = owner_.vision_feature_cache.get(fkey)) {
              const std::size_t expected_bytes =
                  im.num_visual_tokens(vc.spatial_merge_size) * row_bytes;
              if (cached->size() == expected_bytes) {
                per_image[idx] = std::move(cached);
                continue;
              }
            }
            miss_indices.push_back(idx);
            missed_images.push_back(im);
          }
          if (miss_indices.size() == images.size()) {
            MetalBuffer encoded = owner_.vision_engine->encode_images(images);
            std::size_t off = 0;
            for (std::size_t idx = 0; idx < images.size(); ++idx) {
              const auto &im = images[idx];
              const std::size_t img_bytes =
                  im.num_visual_tokens(vc.spatial_merge_size) * row_bytes;
              if (img_bytes > 0U) {
                const auto span = encoded.view(off, img_bytes);
                owner_.vision_feature_cache.put(
                    NativeQwenState::VisionFeatureCache::Key{
                        im.sha256, im.grid_t, im.grid_h, im.grid_w},
                    std::vector<std::byte>(span.begin(), span.end()));
                off += img_bytes;
              }
            }
            vision_encoded_ = std::move(encoded);
          } else {
            if (!missed_images.empty()) {
              MetalBuffer missed_encoded =
                  owner_.vision_engine->encode_images(missed_images);
              std::size_t off = 0;
              for (const std::size_t orig_idx : miss_indices) {
                const auto &im = images[orig_idx];
                const std::size_t img_bytes =
                    im.num_visual_tokens(vc.spatial_merge_size) * row_bytes;
                std::vector<std::byte> bytes;
                if (img_bytes > 0U) {
                  const auto span = missed_encoded.view(off, img_bytes);
                  bytes.assign(span.begin(), span.end());
                  off += img_bytes;
                  owner_.vision_feature_cache.put(
                      NativeQwenState::VisionFeatureCache::Key{
                          im.sha256, im.grid_t, im.grid_h, im.grid_w},
                      bytes);
                }
                per_image[orig_idx] = std::move(bytes);
              }
            }
            std::size_t total_bytes = 0;
            for (const auto &entry : per_image) {
              if (entry.has_value()) {
                total_bytes += entry->size();
              }
            }
            if (total_bytes > 0U) {
              MetalBuffer combined = owner_.context.make_buffer(total_bytes);
              std::size_t dst_off = 0;
              for (const auto &entry : per_image) {
                if (entry.has_value() && !entry->empty()) {
                  owner_.context.upload_into(combined, *entry, dst_off);
                  dst_off += entry->size();
                }
              }
              vision_encoded_ = std::move(combined);
            }
          }
        }
        if (offset_ == 0U) {
          program().set_mrope_position_delta(0);
        }
      }
    }
    plan_checkpoint_targets();
    register_inflight_producer_if_eligible();
    request_stats_.slot_id = static_cast<std::int32_t>(slot_);
    request_stats_.prefix_restored_tokens = matched_tokens_;
    request_stats_.prefix_created_tokens = prefix_created_tokens_;
    request_stats_.matched_checkpoint_kind = matched_checkpoint_kind_;
    on_prefix_restored(offset_, restored_is_pinned, restored_evicted_summaries);
    sync_prefill_progress();
    if (draft()) {
      sync_draft_target_ring(*draft(), program().feature_ring_rows());
      auto &cached = owner_.slot_dflash_prefix.at(slot_);
      if (prefix_same_slot && cached.is_v2 == use_v2_draft_ && offset_ > 0U &&
          restored_hot_entry_id_ != 0ULL &&
          (cached.restored_entry_id == restored_hot_entry_id_ ||
           (cached.feature_epoch != 0ULL &&
            cached.feature_epoch == restored_feature_epoch))) {
        const auto comparable =
            std::min({cached.tokens.size(), offset_, prompt_.size(),
                      std::size_t(draft()->cached_context())});
        const auto common_end =
            std::mismatch(cached.tokens.begin(),
                          cached.tokens.begin() + std::ptrdiff_t(comparable),
                          prompt_.begin()).first;
        pending_draft_common_end_ =
            std::uint32_t(common_end - cached.tokens.begin());
      }
      cached = {};
      if (pending_draft_common_end_ == 0U)
        draft()->reset();
    }
    if (!request_.return_logprobs && !has_vision_input_ && mtp() &&
        !is_structured_classifier()) {
      if (auto *mc = mtp_controller())
        mc->on_new_request(std::uint32_t(prompt_.size()), sampling_.temperature);
      bool reused_mtp_kv = restored_mtp_prefix;
      if (!reused_mtp_kv && owner_.mtp_shared_kv_pages == 0U && offset_ > 0U &&
          slot_ < owner_.slot_mtp_post_frontier.size()) {
        if (prefix_same_slot) {
          auto try_restore_mtp =
              [&](const NativeQwenState::SlotMtpFrontierSnapshot &snap) {
                if (snap.tokens.size() == offset_ &&
                    !snap.pending_trunk.empty() &&
                    std::equal(snap.tokens.begin(), snap.tokens.end(),
                               prompt_.begin())) {
                  try {
                    mtp()->restore_frontier(std::uint32_t(offset_ - 1U),
                                            snap.pending_trunk);
                    return true;
                  } catch (...) {
                    if (!snap.serialized_prefix.empty()) {
                      try {
                        return mtp()->restore_serialized_prefix(
                            snap.serialized_prefix, std::uint32_t(offset_ - 1U));
                      } catch (...) {
                      }
                    }
                    return false;
                  }
                }
                return false;
              };
          reused_mtp_kv =
              try_restore_mtp(owner_.slot_mtp_post_frontier[slot_]) ||
              try_restore_mtp(owner_.slot_mtp_think_frontier[slot_]);
          if (reused_mtp_kv) {
            if (owner_.slot_mtp_post_frontier[slot_].tokens.size() > offset_)
              owner_.slot_mtp_post_frontier[slot_].clear();
            if (owner_.slot_mtp_think_frontier[slot_].tokens.size() > offset_)
              owner_.slot_mtp_think_frontier[slot_].clear();
          }
        } else {
          auto try_restore_cross_slot =
              [&](const NativeQwenState::SlotMtpFrontierSnapshot &snap) {
                if (snap.tokens.size() == offset_ &&
                    !snap.serialized_prefix.empty() &&
                    std::equal(snap.tokens.begin(), snap.tokens.end(),
                               prompt_.begin())) {
                  try {
                    return mtp()->restore_serialized_prefix(
                        snap.serialized_prefix, std::uint32_t(offset_ - 1U));
                  } catch (...) {
                    return false;
                  }
                }
                return false;
              };
          for (std::size_t s = 0U;
               s < owner_.slot_mtp_post_frontier.size() && !reused_mtp_kv;
               ++s) {
            if (s == slot_)
              continue;
            reused_mtp_kv =
                try_restore_cross_slot(owner_.slot_mtp_post_frontier[s]) ||
                try_restore_cross_slot(owner_.slot_mtp_think_frontier[s]);
          }
        }
      }
      if (!reused_mtp_kv) {
        if (slot_ < owner_.slot_mtp_post_frontier.size()) {
          owner_.slot_mtp_think_frontier[slot_].clear();
          owner_.slot_mtp_post_frontier[slot_].clear();
        }
        mtp()->reset();
      }
      mtp_primed_ = (offset_ == 0U) || reused_mtp_kv;
      mtp_exited_ = false;
      mtp_committed_tokens_.clear();
      last_mtp_round_committed_.clear();
    }
  }

  ~NativeTask() override {
    unregister_inflight_producer_safe();
    sync_prefill_progress(3U);
    if (phase_timing::enabled() && pt_.published > 0) {
      try {
        emit_phase_receipt();
      } catch (...) {
      }
    }
    if (detail::dump_q4_tree_stats_enabled() && q4_tree_dump_.rounds > 0ULL &&
        slot_ < owner_.slot_q4_verify_budgets.size()) {
      try {
        const auto &vb = q4_verify_budget();
        const auto &st = vb.state_for(q4_tree_dump_.last_greedy);
        nlohmann::json j = {
            {"prompt_tokens", prompt_.size()},
            {"produced", produced_},
            {"temp", sampling_.temperature},
            {"greedy", q4_tree_dump_.last_greedy},
            {"rounds", q4_tree_dump_.rounds},
            {"mean_al", double(q4_tree_dump_.sum_al) / double(q4_tree_dump_.rounds)},
            {"mean_root_deg", double(q4_tree_dump_.sum_root_deg) / double(q4_tree_dump_.rounds)},
            {"mean_max_depth", double(q4_tree_dump_.sum_max_depth) / double(q4_tree_dump_.rounds)},
            {"gumbel_inversions", q4_tree_dump_.gumbel_inversions},
            {"multi_child_root", q4_tree_dump_.multi_child_root},
            {"pld_mo4", q4_tree_dump_.pld_mo4},
            {"pld_mo8", q4_tree_dump_.pld_mo8},
            {"pld_mo12", q4_tree_dump_.pld_mo12},
            {"mean_pld_cnt", double(q4_tree_dump_.sum_pld_cnt) / double(q4_tree_dump_.rounds)},
            {"w_hist", q4_tree_dump_.w_hist},
            {"acc_depth_hist", q4_tree_dump_.acc_depth_hist},
            {"slot_hit_hist", q4_tree_dump_.slot_hit_hist},
            {"slope", st.slope},
            {"intercepts", st.intercepts},
            {"ewma_al", st.ewma_al},
        };
        std::fprintf(stderr, "miv q4_tree_dump %s\n", j.dump().c_str());
      } catch (...) {
      }
    }
    if (!moe_unique_dbg_.all_round_means.empty()) {
      try {
        auto stats_d = [](std::vector<double> v) -> nlohmann::json {
          if (v.empty()) {
            return nlohmann::json::object();
          }
          std::sort(v.begin(), v.end());
          auto pct = [&](double q) -> double {
            const double idx = q * double(v.size() - 1U);
            const std::size_t lo = std::size_t(idx);
            const std::size_t hi = std::min(lo + 1U, v.size() - 1U);
            const double f = idx - double(lo);
            return v[lo] * (1.0 - f) + v[hi] * f;
          };
          double s = 0.0;
          for (double x : v) s += x;
          return {{"n", v.size()},
                  {"mean", s / double(v.size())},
                  {"min", v.front()},
                  {"p10", pct(0.10)},
                  {"p50", pct(0.50)},
                  {"p90", pct(0.90)},
                  {"p99", pct(0.99)},
                  {"max", v.back()}};
        };
        auto to_d = [](const std::vector<std::uint16_t> &u) {
          std::vector<double> out;
          out.reserve(u.size());
          for (auto x : u) out.push_back(double(x));
          return out;
        };
        nlohmann::json wh = nlohmann::json::object();
        for (const auto &[w, cnt] : moe_unique_dbg_.width_rounds) {
          wh[std::to_string(w)] = cnt;
        }
        const auto &pl_src = !moe_unique_dbg_.w8_round_means.empty()
                                 ? moe_unique_dbg_.w8_per_layer
                                 : moe_unique_dbg_.all_per_layer;
        nlohmann::json pl_mean = nlohmann::json::array();
        nlohmann::json pl_p50 = nlohmann::json::array();
        nlohmann::json pl_p90 = nlohmann::json::array();
        for (const auto &lv : pl_src) {
          const auto st = stats_d(to_d(lv));
          if (!st.empty()) {
            pl_mean.push_back(st["mean"]);
            pl_p50.push_back(st["p50"]);
            pl_p90.push_back(st["p90"]);
          }
        }
        nlohmann::json j = {
            {"prompt_tokens", prompt_.size()},
            {"produced", produced_},
            {"width_rounds", wh},
            {"all_round_mean", stats_d(moe_unique_dbg_.all_round_means)},
            {"all_layer_samples", stats_d(to_d(moe_unique_dbg_.all_layer_samples))},
            {"w8_round_mean", stats_d(moe_unique_dbg_.w8_round_means)},
            {"w8_layer_samples", stats_d(to_d(moe_unique_dbg_.w8_layer_samples))},
            {"per_layer_scope",
             !moe_unique_dbg_.w8_round_means.empty() ? "w8" : "all"},
            {"per_layer_mean", std::move(pl_mean)},
            {"per_layer_p50", std::move(pl_p50)},
            {"per_layer_p90", std::move(pl_p90)},
        };
        std::fprintf(stderr, "miv q4_moe_unique %s\n", j.dump().c_str());
      } catch (...) {
      }
    }
    const bool unwinding = std::uncaught_exceptions() > 0;
    const bool hard_aborted = is_hard_aborted();
    const bool discard_spec_state = unwinding || hard_aborted || failed_;
    try {
      drain_in_flight_prefill();
      drain_in_flight_ar();
      drain_in_flight_draft_ahead(!discard_spec_state);
      drain_in_flight_commit();
      if (!unwinding && hard_aborted && !failed_ &&
          prefix_detail::q4_s10_junction_pin_enabled() &&
          !aborted_prefill_anchor_saved_ &&
          (offset_ < prompt_.size() ||
           (offset_ == prompt_.size() && produced_ == 0U &&
            !saved_pre_gen_checkpoint_))) {
        maybe_save_aborted_prefill_anchor();
      }
      program().abort_verify();
      if (draft()) {
        const bool keep_draft =
            !discard_spec_state && pending_draft_common_end_ == 0U &&
            draft()->target_feature_epoch() == program().feature_epoch() &&
            owner_.prefix_cache.enabled() &&
            slot_ < owner_.slot_dflash_prefix.size();
        const std::size_t df_front =
            keep_draft ? std::size_t(draft()->cached_context()) : 0U;
        if (keep_draft && df_front > 0U &&
            df_front <= committed_tokens_.size()) {
          auto &cached = owner_.slot_dflash_prefix[slot_];
          cached.tokens.assign(
              committed_tokens_.begin(),
              committed_tokens_.begin() + std::ptrdiff_t(df_front));
          cached.feature_epoch = program().feature_epoch();
          cached.restored_entry_id = restored_hot_entry_id_;
          cached.is_v2 = use_v2_draft_;
        } else {
          if (slot_ < owner_.slot_dflash_prefix.size())
            owner_.slot_dflash_prefix[slot_] = {};
          draft()->reset();
        }
      }
      program().reset();
      if (discard_spec_state && slot_ < owner_.slot_actkv_managers.size() &&
          owner_.slot_actkv_managers[slot_] != nullptr) {
        owner_.harvest_cold_page_writes(slot_, /*wait_all=*/true);
        std::scoped_lock cold_lock(owner_.kv_accel_cold_mutex);
        owner_.slot_actkv_managers[slot_]->reset();
      }
      if (mtp() && !is_structured_classifier()) {
        const bool keep_mtp =
            !has_vision_input_ && owner_.mtp_shared_kv_pages == 0U &&
            !discard_spec_state &&
            owner_.prefix_cache.enabled() &&
            slot_ < owner_.slot_mtp_post_frontier.size() &&
            (!owner_.slot_mtp_post_frontier[slot_].tokens.empty() ||
             !owner_.slot_mtp_think_frontier[slot_].tokens.empty());
        if (!keep_mtp) {
          if (slot_ < owner_.slot_mtp_post_frontier.size()) {
            owner_.slot_mtp_think_frontier[slot_].clear();
            owner_.slot_mtp_post_frontier[slot_].clear();
          }
          mtp()->reset();
        }
      }
    } catch (...) {
    }
    // Other slots never borrow this allocation. Publish the empty buffer
    // before releasing the slot, and leave oversized growth request-local.
    if (!owner_.slot_committed_token_buffers.empty() &&
        committed_tokens_.capacity() <= std::size_t(backend_.options_.max_context)) {
      committed_tokens_.clear();
      committed_tokens_.swap(owner_.slot_committed_token_buffers[slot_]);
    }
    if (owner_.scheduler.progress_owner_slot == slot_)
      owner_.scheduler.progress_owner_slot.reset();
    if (active_junction_lease_id_ != 0ULL) {
      try {
        std::scoped_lock cache_lock(owner_.prefix_cache_mutex);
        static_cast<void>(owner_.prefix_cache.release_active_junction_lease(
            active_junction_lease_id_));
      } catch (...) {
      }
      active_junction_lease_id_ = 0ULL;
    }
    {
      std::scoped_lock occ_lock(owner_.uma_reclaim_mutex);
      owner_.occupied.at(slot_) = false;
    }
    owner_.refresh_slot_kv_uma_accounting();
    owner_.update_arbiter_active();
  }

  [[nodiscard]] std::uint8_t load_cancel_flags() const noexcept {
    return cancel_flags_ ? cancel_flags_->load(std::memory_order_acquire)
                         : CancelFlags::kNone;
  }

  [[nodiscard]] bool is_hard_aborted() const noexcept {
    const auto flags = load_cancel_flags();
    return ((flags & CancelFlags::kHardAbort) != 0U) ||
           (cancelled_ != nullptr &&
            cancelled_->load(std::memory_order_acquire));
  }

  [[nodiscard]] bool is_soft_stopped() const noexcept {
    return !is_hard_aborted() &&
           ((load_cancel_flags() & CancelFlags::kSoftStop) != 0U);
  }

  ExecutionResult handle_soft_stop() {
    drain_in_flight_prefill();
    rollback_in_flight_ar(0U);
    drain_in_flight_draft_ahead(false);
    drain_in_flight_commit();
    try {
      program().flush_deferred_gdn_tree_state();
    } catch (...) {
    }
    if (pending_verify_) {
      try {
        program().abort_verify();
      } catch (...) {
      }
      pending_verify_ = false;
    }
    flush_pending_post_ttft_prefix_save();
    if (offset_ < prompt_.size() ||
        (prefix_detail::q4_s10_junction_pin_enabled() &&
         offset_ == prompt_.size() && produced_ == 0U &&
         !saved_pre_gen_checkpoint_)) {
      maybe_save_aborted_prefill_anchor();
    }
    publisher_.finish();
    return finish_task(ExecutionResult{.kind = EventKind::finished,
                                       .finish_reason = "stop"});
  }

  [[nodiscard]] PromptLookupMode effective_prompt_lookup_mode() const noexcept {
    return request_.prompt_lookup.value_or(owner_.prompt_lookup_mode);
  }

  [[nodiscard]] bool is_qwen4_35b_a3b() const noexcept {
    return owner_.config.is_qwen4_exp && owner_.config.hidden_size == 2048 &&
           owner_.config.num_experts == 256;
  }

  // [MODEL:Qwen3.8-Flash-Next] Exact architecture predicate (H=2560, E=512).
  [[nodiscard]] bool is_qwen38_flash_next() const noexcept {
    return owner_.config.is_qwen4_exp && owner_.config.hidden_size == 2560 &&
           owner_.config.num_experts == 512;
  }

  // [MODEL:Qwen3.8-27B] Exact architecture+geometry predicate (Dense 64L, H=5120, F=17408).
  [[nodiscard]] bool is_qwen38_27b_dense() const noexcept {
    return is_qwen38_27b_dense_config(owner_.config);
  }

  [[nodiscard]] bool dflash_auto_pld_allowed() const noexcept {
    // [MODEL:Qwen3.8-27B] Under lossless PositionCoupledV1 verify, allow
    // high-confidence Auto-PLD alongside DFlash2 across T <= 1.0F.
    const auto disable_q27b_t_pos_pld = []() noexcept {
      const char *env = std::getenv("OMLX_M5_DISABLE_Q27B_T_POS_AUTO_PLD");
      return env != nullptr && std::string_view(env) == "1";
    }();
    if ((is_qwen38_27b_dense() ||
         (is_muse_glimmer_15_30b_config(owner_.config) &&
          !muse15_s4_spec_unlock_disabled())) &&
        owner_.sampling_contract == SamplingContract::PositionCoupledV1 &&
        sampling_.temperature <= 1.0F && !disable_q27b_t_pos_pld) {
      return true;
    }
    // [MODEL:Qwen4-35B-A3B] Allow Auto PLD strictly at greedy (temperature <= 0.0F)
    // or lossless low-temp <tool_call> phase (in_tool_call && temperature <= 0.25F).
    return phase_temp_.tool_call_auto_pld_allowed(sampling_.temperature);
  }

  [[nodiscard]] bool auto_pld_allowed() const noexcept {
    if (draft() != nullptr) {
      return dflash_auto_pld_allowed();
    }
    if (mtp_active()) {
      const bool low_temp_ok =
          phase_temp_.tool_call_auto_pld_allowed(sampling_.temperature);
      // [MODEL:Qwen4-35B-A3B] Gate Auto PLD alongside MTP on Qwen4-35B-A3B to greedy (temp <= 0) or low-temp <tool_call> (<= 0.25).
      if (is_qwen4_35b_a3b() && !low_temp_ok) {
        return false;
      }
      return !owner_.config.is_qwen4_exp || low_temp_ok;
    }
    // Pure AR (--spec-backend none or exited MTP): do not hijack AR or disable solo_async in Auto mode.
    return false;
  }

  [[nodiscard]] bool should_index_prompt_lookup() const noexcept {
    const auto mode = effective_prompt_lookup_mode();
    if (slot_ >= owner_.slot_pld_drafters.size() ||
        mode == PromptLookupMode::Off) {
      return false;
    }
    if (mode == PromptLookupMode::Auto) {
      const bool has_companion = (draft() != nullptr) || mtp_active();
      return auto_pld_allowed() ||
             phase_temp_.should_preindex_auto_pld(
                 has_companion, request_.sampling.temp_phase_tool_call);
    }
    return true;
  }

  [[nodiscard]] RopeScalingMode effective_session_kv_rope_mode() const noexcept {
    return (session_rope_scaling_.scaling_applied ||
            session_rope_scaling_.tier_index > 0U)
               ? session_rope_scaling_.mode
               : RopeScalingMode::off;
  }

  [[nodiscard]] bool use_verify_parity_t1() const noexcept {
    return owner_.sampling_contract == SamplingContract::PositionCoupledV1 &&
           !request_.sampling.auto_generated_seed &&
           (request_.sampling.explicit_seed || sampling_.seed != 0ULL);
  }

  [[nodiscard]] std::size_t trunk_row_bytes() const noexcept {
    const std::size_t cols =
        owner_.config.is_qwen4_exp
            ? (std::size_t(owner_.config.hidden_size) *
               std::size_t(owner_.config.hc_count))
            : std::size_t(owner_.config.hidden_size);
    return cols * 2U;
  }

  void flush_deferred_pld_to_mtp() {
    if (deferred_pld_tokens_.empty()) {
      return;
    }
    if (!mtp_active()) {
      deferred_pld_tokens_.clear();
      deferred_pld_trunk_bytes_.clear();
      return;
    }
    flush_in_flight_commit();
    const std::size_t row_bytes = trunk_row_bytes();
    const std::size_t total = deferred_pld_tokens_.size();
    if (row_bytes == 0U ||
        deferred_pld_trunk_bytes_.size() != total * row_bytes ||
        !mtp()->has_pending_trunk()) {
      deferred_pld_tokens_.clear();
      deferred_pld_trunk_bytes_.clear();
      return;
    }
    const std::size_t local_max_rows =
        program().trunk_hidden_buffer().size() / row_bytes;
    const std::size_t chunk_cap =
        std::min<std::size_t>(local_max_rows, slot_ == 0U ? 1024U : 32U);
    if (chunk_cap == 0U) {
      deferred_pld_tokens_.clear();
      deferred_pld_trunk_bytes_.clear();
      return;
    }
    double flush_gpu_ms = 0.0;
    std::size_t off = 0U;
    while (off < total) {
      const std::size_t chunk_n = std::min<std::size_t>(chunk_cap, total - off);
      const std::span<const std::byte> chunk_bytes(
          deferred_pld_trunk_bytes_.data() + off * row_bytes,
          chunk_n * row_bytes);
      const_cast<MetalBuffer &>(program().trunk_hidden_buffer())
          .write(chunk_bytes, 0U);
      const auto sub = mtp()->prime_prefill_chunk(
          std::span<const std::uint32_t>(deferred_pld_tokens_)
              .subspan(off, chunk_n),
          /*is_first_chunk=*/false, /*use_icb=*/true, /*trunk_row_offset=*/0U,
          /*force_delegated=*/false);
      flush_gpu_ms += sub.timing.gpu_ms;
      off += chunk_n;
    }
    if (flush_gpu_ms > 0.0) {
      std::scoped_lock lock(backend_.stats_mutex_);
      backend_.backend_stats_.spec_draft_gpu_ms += flush_gpu_ms;
    }
    deferred_pld_tokens_.clear();
    deferred_pld_trunk_bytes_.clear();
    pld_streak_bridge_misses_ = 0U;
    last_mtp_round_committed_.clear();
    if (produced_ > 0U) {
      mtp_committed_tokens_.assign(1U, anchor_);
    }
  }

  [[nodiscard]] bool is_structured_classifier() const noexcept {
    return request_.stream_role == SessionStreamRole::StructuredClassifier;
  }

  [[nodiscard]] std::vector<ColdKvPageSummary>
  snapshot_evicted_summaries_for_checkpoint(bool pin_entry,
                                            std::size_t token_limit) {
    std::vector<ColdKvPageSummary> out;
    if (pin_entry || !owner_.kv_accel_resolution.p1_actkv_enabled ||
        slot_ >= owner_.slot_actkv_managers.size() ||
        owner_.slot_actkv_managers[slot_] == nullptr) {
      return out;
    }
    if (owner_.has_pending_cold_page_writes(slot_)) {
      owner_.harvest_cold_page_writes(slot_, /*wait_all=*/true);
    }
    std::scoped_lock lock(owner_.kv_accel_cold_mutex);
    const auto cold = owner_.slot_actkv_managers[slot_]->cold_pages();
    out.reserve(cold.size());
    for (const auto &s : cold) {
      if (s.has_backing() && s.original_rope_pos < token_limit) {
        out.push_back(s);
      }
    }
    return out;
  }

  void transfer_active_junction_lease_locked(
      std::uint64_t new_entry_id) noexcept {
    if (new_entry_id == active_junction_lease_id_) {
      return;
    }
    if (active_junction_lease_id_ != 0ULL) {
      static_cast<void>(owner_.prefix_cache.release_active_junction_lease(
          active_junction_lease_id_));
      active_junction_lease_id_ = 0ULL;
    }
    if (new_entry_id != 0ULL &&
        owner_.prefix_cache.acquire_active_junction_lease(new_entry_id)) {
      active_junction_lease_id_ = new_entry_id;
    }
  }

  void maybe_save_aborted_prefill_anchor() {
    if (aborted_prefill_anchor_saved_) {
      return;
    }
    const bool jpin = prefix_detail::q4_s10_junction_pin_enabled();
    const UmaPressureLevel pressure_limit =
        jpin ? UmaPressureLevel::Emergency : UmaPressureLevel::Hard;
    if (failed_ ||
        (owner_.uma_arbiter != nullptr &&
         owner_.uma_arbiter->last_pressure_level() >= pressure_limit)) {
      return;
    }
    const bool len_invalid = jpin
                                 ? (offset_ == 0U || offset_ > prompt_.size() ||
                                    (offset_ == prompt_.size() && produced_ > 0U))
                                 : (offset_ >= prompt_.size());
    if (is_structured_classifier() || !owner_.prefix_cache.enabled() ||
        program().has_sparse_cold_kv() ||
        len_invalid || offset_ < matched_tokens_ + 512U ||
        committed_tokens_.size() != offset_ ||
        (jpin && program().position() != offset_)) {
      return;
    }
    if (const auto *pool = program().kv_page_pool();
        pool != nullptr && pool->is_physical_decoupled() &&
        !owner_.prefix_cache.nvme_tier_active() && pool->free_pages() < 4U) {
      return;
    }
    try {
      const auto sub =
          std::span<const std::uint32_t>(committed_tokens_).first(offset_);
      const auto zero_copy_owner =
          (jpin && offset_ <= prefix_key_.size() &&
           std::equal(sub.begin(), sub.end(), prefix_key_.begin()))
              ? prefix_key_owner_
              : std::shared_ptr<const std::vector<std::uint32_t>>{};
      const auto evicted_sums =
          snapshot_evicted_summaries_for_checkpoint(/*pin_entry=*/false, offset_);
      std::uint64_t evicted = 0;
      std::uint64_t pinned_after = 0;
      {
        prefix_detail::PayloadLock cache_lock(
            owner_.prefix_payload_mutex, owner_.prefix_cache_mutex,
            "aborted_prefill", slot_, &request_stats_.prefix_payload_cpu_ms);
        evicted = owner_.prefix_cache.insert_checkpoint(
            slot_, session_execution_identity_, sub, SamplingKey{}, 0u,
            /*include_anchor_logits=*/false, /*pin_entry=*/false,
            [&](std::size_t s) -> QwenForward & { return owner_.program_at(s); },
            nullptr, /*supersede_entry_id=*/0ULL, checkpoint_mtp(offset_),
            PrefixCheckpointKind::SessionAnchor, effective_session_id_hash_,
            evicted_sums, &cache_lock, zero_copy_owner);
        aborted_prefill_anchor_saved_ = true;
        pinned_after = owner_.prefix_cache.pinned_count();
        owner_.refresh_prefix_uma_accounting_locked();
      }
      owner_.refresh_slot_kv_uma_accounting();
      std::scoped_lock lock(backend_.stats_mutex_);
      backend_.backend_stats_.prefix_evictions += evicted;
      backend_.backend_stats_.prefix_pinned_entries = pinned_after;
    } catch (...) {
      // Saving aborted prefill progress is best-effort.
    }
  }

  [[nodiscard]] std::optional<RequestStats> consume_started_event() override {
    if (!request_.emit_started_event || started_event_consumed_) {
      return std::nullopt;
    }
    started_event_consumed_ = true;
    return request_stats();
  }

  template <class Operation> auto with_page_pressure(Operation operation) {
    for (;;) {
      try {
        return operation();
      } catch (const std::overflow_error &error) {
        if (std::string_view(error.what()) !=
            "KV physical page pool exhausted") {
          throw;
        }
        // [MODEL:Muse-Glimmer-1.5-30B] Stage 5.5 (P0-A): Flush deferred/in-flight
        // commit before KV pool growth or prefix eviction can reset its ICB profile
        // or migrate KV slabs out from under it.
        if (has_pending_commit()) {
          flush_in_flight_commit();
        }
        if (auto *pool = program().kv_page_pool();
            pool != nullptr && owner_.try_grow_kv_pool_for_free_pages(
                                   pool->free_pages() + 64U)) {
          continue;
        }
        bool evicted_any = false;
        std::uint64_t pinned_after = 0;
        {
          std::scoped_lock cache_lock(owner_.prefix_cache_mutex);
          evicted_any = owner_.prefix_cache.evict_for_page_pressure(
              slot_, [&](std::size_t s) -> QwenForward & {
                return owner_.program_at(s);
              });
          pinned_after = owner_.prefix_cache.pinned_count();
          if (evicted_any) {
            owner_.refresh_prefix_uma_accounting_locked();
          }
        }
        if (evicted_any) {
          if (owner_.program != nullptr) {
            owner_.program->trim_uma_checkpoint_pool(0U);
          }
          owner_.refresh_slot_kv_uma_accounting();
          std::scoped_lock lock(backend_.stats_mutex_);
          ++backend_.backend_stats_.prefix_evictions;
          backend_.backend_stats_.prefix_pinned_entries = pinned_after;
          continue;
        }
        if (owner_.kv_accel_resolution.p1_actkv_enabled &&
            !pending_verify_ && !pending_mtp_verify_ &&
            !in_flight_ar_.has_value() && !in_flight_prefill_.has_value() &&
            !has_pending_commit()) {
          if (auto *pool = program().kv_page_pool(); pool != nullptr) {
            const std::uint32_t free_before = pool->free_pages();
            if (pool->l1_parked_pages() > 0U) {
              owner_.service_uma_l1_pressure_on_owner_thread(
                  slot_, /*no_gpu_in_flight=*/true,
                  free_before + std::max<std::uint32_t>(4U, pool->l1_parked_pages() / 2U));
              if (pool->free_pages() > free_before) {
                continue;
              }
            }
            if (pool->active_pages() > 0U) {
              const std::uint32_t before = pool->active_pages();
              const std::uint32_t target =
                  before > 4U ? (before - std::max<std::uint32_t>(2U, before / 4U))
                              : 1U;
              maybe_run_kv_accel_boundary(KvEvictionBoundary::PrefillChunk,
                                          target);
              if (pool->free_pages() < free_before + 1U &&
                  pool->l1_parked_pages() > 0U) {
                owner_.service_uma_l1_pressure_on_owner_thread(
                    slot_, /*no_gpu_in_flight=*/true, free_before + 4U);
              }
              if (pool->active_pages() < before ||
                  pool->free_pages() > free_before) {
                continue;
              }
            }
            owner_.reclaim_peer_l1_pages_on_owner_thread(slot_,
                                                         free_before + 4U);
            if (pool->free_pages() > free_before) {
              continue;
            }
          }
        }
        throw;
      }
    }
  }

  [[nodiscard]] PositionSamplingRow controlled_row(
      std::uint64_t position, bool valid = true) const {
    return make_position_sampling_row(
        make_target_coupling_key(sampling_, SamplingContract::PositionCoupledV1),
        position, valid);
  }

  // [MODEL:Qwen4-35B-A3B] Selects Option A (provably distribution-lossless
  // stochastic rejection sampling: min(1, p_target(x)/q_draft(x)) + normalized
  // residual (p_target - q_draft)_+ with aligned top_k/top_p/min_p target &
  // draft distributions) vs Option B (PositionCoupledV1 Gumbel coupling) for
  // DFlash2 temp > 0 verification. Toggle via OMLX_M5_DFLASH_VERIFY_MODE.
  [[nodiscard]] bool use_dflash_rejection_verify() const noexcept {
    if (owner_.sampling_contract != SamplingContract::PositionCoupledV1 ||
        draft() == nullptr || verifier() == nullptr ||
        sampling_.temperature <= 0.0F || use_verify_parity_t1()) {
      return false;
    }
    if (owner_.dflash_verify_mode == DFlashVerifyMode::Coupled) {
      return false;
    }
    if (owner_.dflash_verify_mode == DFlashVerifyMode::Rejection) {
      return true;
    }
    // [MODEL:Qwen3.8-Flash-Next] Stage 4 WI4.3 A/B: Option A beats Coupled by
    // +2.7% on W1 (T=0.2) and +8.6% on W2 (T=0.6) unseeded; enable by default.
    // [MODEL:Qwen3.8-27B] Stage 1 WI1.1a: Unlock Option A GPU lossless rejection verify.
    return is_qwen4_35b_a3b() || is_qwen38_flash_next() ||
           (is_qwen38_27b_dense() && !q27b_option_a_disabled()) ||
           (is_muse_glimmer_15_30b_config(owner_.config) &&
            !muse15_s4_spec_unlock_disabled());
  }

  [[nodiscard]] bool dflash_tokens_only() const noexcept {
    return owner_.sampling_contract == SamplingContract::PositionCoupledV1 &&
           verifier() != nullptr && !use_dflash_rejection_verify();
  }

  [[nodiscard]] DFlashVocabTier dflash_vocab_tier() const noexcept {
    if (!draft() || !draft()->supports_narrow_vocab())
      return DFlashVocabTier::Full;
    const bool is_muse = (owner_.config.vocab_size == 202048U);
    const std::uint32_t kTier1Upper = is_muse ? 98304U : 95744U;
    const std::uint32_t kTier2Upper = is_muse ? 147456U : 148288U;
    const std::uint32_t kSpecialStart = is_muse ? 200000U : 248000U;
    constexpr std::size_t kWindow = 32U;
    std::uint32_t max_tok = (anchor_ < kSpecialStart) ? anchor_ : 0U;
    const std::span<const std::uint32_t> src =
        !committed_tokens_.empty()
            ? std::span<const std::uint32_t>(committed_tokens_)
            : prompt_;
    const std::size_t start = src.size() > kWindow ? (src.size() - kWindow) : 0U;
    for (std::size_t i = start; i < src.size(); ++i) {
      const std::uint32_t tok = src[i];
      if (tok < kSpecialStart && tok > max_tok) {
        max_tok = tok;
      }
    }
    if (max_tok < kTier1Upper)
      return DFlashVocabTier::Tier1;
    if (max_tok < kTier2Upper)
      return DFlashVocabTier::Tier2;
    return DFlashVocabTier::Full;
  }

  [[nodiscard]] SamplingCouplingKey draft_coupling_key() const noexcept {
    auto key = make_target_coupling_key(sampling_, owner_.sampling_contract,
                                        /*legacy_draft=*/true);
    if (use_dflash_rejection_verify()) {
      key.top_k |= 0x80000000U;
    }
    return key;
  }

  [[nodiscard]] VerificationResult verify_cpu_fallback(
      std::span<const SelectorStep> steps, std::size_t width) {
    auto logits = program().read_logits(std::uint32_t(width));
    {
      std::scoped_lock lock(backend_.stats_mutex_);
      backend_.backend_stats_.spec_host_read_bytes += logits.size() * 2;
    }
    const std::size_t vocab = owner_.config.vocab_size;
    if (owner_.sampling_contract == SamplingContract::PositionCoupledV1) {
      if (width != steps.size() + 1U) {
        throw std::invalid_argument("target verification width mismatch");
      }
      for (float v : logits) {
        if (!std::isfinite(v)) {
          throw std::runtime_error("nonfinite target logits");
        }
      }
      std::vector<std::uint32_t> all_ids(vocab);
      std::iota(all_ids.begin(), all_ids.end(), 0U);
      const SamplingCouplingKey ckey = make_target_coupling_key(
          sampling_, SamplingContract::PositionCoupledV1);
      const std::uint64_t abs_pos = program().position();
      VerificationResult out;
      for (std::size_t r = 0; r < steps.size(); ++r) {
        if (steps[r].token < 0 || std::size_t(steps[r].token) >= vocab) {
          throw std::invalid_argument("position proposal token invalid");
        }
        const auto row_logits =
            std::span<const float>(logits).subspan(r * vocab, vocab);
        const std::uint32_t sampled = position_sample_candidates(
            all_ids, row_logits,
            make_position_sampling_row(ckey, abs_pos + r + 1ULL));
        out.licensed_outputs.push_back(std::int32_t(sampled));
        if (std::int32_t(sampled) != steps[r].token) {
          out.used_correction = true;
          return out;
        }
        ++out.accepted_proposals;
      }
      const auto bonus_logits =
          std::span<const float>(logits).subspan(steps.size() * vocab, vocab);
      const std::uint32_t bonus = position_sample_candidates(
          all_ids, bonus_logits,
          make_position_sampling_row(ckey, abs_pos + steps.size() + 1ULL));
      out.licensed_outputs.push_back(std::int32_t(bonus));
      return out;
    }
    std::vector<TargetDistribution> distributions;
    distributions.reserve(width);
    for (std::size_t row = 0; row < width; ++row) {
      distributions.push_back(target_distribution(
          std::span<const float>(logits).subspan(row * vocab, vocab),
          sampling_));
    }
    return verify_speculative(steps, distributions,
                              request_.sampling.temperature,
                              request_.sampling.seed, program().position());
  }

  RequestGpuSampler &controlled_sampler() {
    return owner_.request_sampler_at(slot_, controls_->max_penalty_tokens() > 0);
  }

  void apply_controlled_sample(QwenForwardResult &result, bool cached = false) {
    if (!controls_)
      return;
    if (const auto forced = controls_->forced_token()) {
      result.token = *forced;
      return;
    }
    std::vector<std::uint32_t> mask_words;
    std::size_t mask_words_per_row = 0;
    const std::uint32_t active_mask =
        controls_->prepare_grammar_bitmasks({}, mask_words, mask_words_per_row);
    if (!request_.sampling.has_penalties() && active_mask == 0U)
      return;
    std::vector<RequestPenaltyToken> penalties;
    if (request_.sampling.has_penalties()) {
      controls_->append_penalties(penalties);
    }
    const auto row = controlled_row(program().position());
    const std::array<std::uint32_t, 2> range{0U, std::uint32_t(penalties.size())};
    auto selected =
        cached ? controlled_sampler().sample_cached(
                     row, pending_anchor_logits_, penalties, mask_words,
                     mask_words_per_row, active_mask)
               : controlled_sampler().sample(std::span(&row, 1),
                                             std::span(&range, 1), penalties,
                                             program().last_logits_row(),
                                             mask_words, mask_words_per_row,
                                             active_mask);
    result.token = selected.tokens.front();
    result.host_read_bytes += selected.host_read_bytes;
    result.submission.dispatch_count += selected.submission.dispatch_count;
    result.submission.timing.gpu_ms += selected.submission.timing.gpu_ms;
    result.submission.timing.wall_ms += selected.submission.timing.wall_ms;
  }

  void resolve_anchor_if_needed() {
    const bool controlled_sample =
        controls_ &&
        (request_.sampling.has_penalties() || controls_->is_grammar_active() ||
         controls_->forced_token().has_value());
    if (controlled_sample) {
      apply_controlled_sample(step_, needs_anchor_resample_);
      pending_anchor_logits_.clear();
      needs_anchor_resample_ = false;
      if (request_.return_logprobs && !pending_step_logprob_.has_value()) {
        auto logits = program().read_logits(1U);
        if (!logits.empty()) {
          pending_step_logprob_ = compute_logprob_step_f32(
              logits, std::int32_t(step_.token), request_.top_logprobs);
        }
      }
      return;
    }
    if (needs_anchor_resample_) {
      step_.token = owner_.sample_anchor(pending_anchor_logits_, prompt_.size(),
                                         sampling_);
      const auto skey = make_sampling_key(request_.sampling);
      {
        std::scoped_lock cache_lock(owner_.prefix_cache_mutex);
        owner_.prefix_cache.update_anchor_sample(session_execution_identity_,
                                                 prompt_, skey, step_.token);
      }
      pending_anchor_logits_.clear();
      needs_anchor_resample_ = false;
    }
    if (request_.return_logprobs && !pending_step_logprob_.has_value()) {
      auto logits = program().read_logits(1U);
      if (!logits.empty()) {
        pending_step_logprob_ = compute_logprob_step_f32(
            logits, std::int32_t(step_.token), request_.top_logprobs);
      }
    }
  }

  bool publish_token(std::int32_t token,
                     std::optional<TokenLogprobStep> lp = std::nullopt) {
    if (trace_native_requests() && produced_ <= 1) {
      const auto now = std::chrono::steady_clock::now().time_since_epoch();
      std::fprintf(stderr, "miv native_token slot=%zu prompt=%zu prior=%zu "
                           "at_ms=%.3f\n",
                   slot_, prompt_.size(), std::size_t(produced_),
                   std::chrono::duration<double, std::milli>(now).count());
    }
    const bool was_in_thinking = controls_ && controls_->in_thinking();
    if (phase_timing::enabled())
      phase_timing::note_emit();
    const bool continued = publisher_.push(token, std::move(lp));
    if (phase_timing::enabled())
      pt_.note_publish(phase_timing::now_us());
    if (controls_ && continued)
      controls_->accept(token);
    if (continued) {
      const bool exited_controls_thinking =
          was_in_thinking && !controls_->in_thinking();
      const bool emitted_muse_think_open =
          is_muse_glimmer_15_30b_config(owner_.config) && token >= 0 &&
          muse_prev_tok_ == 19669U && std::uint32_t(token) == 200023U;
      const bool emitted_muse_think_close =
          is_muse_glimmer_15_30b_config(owner_.config) && token >= 0 &&
          std::uint32_t(token) == 200007U;
      if (is_muse_glimmer_15_30b_config(owner_.config) && token >= 0) {
        muse_prev_tok_ = std::uint32_t(token);
      }
      const bool emitted_think_open_token =
          (owner_.think_token_ids.has_value() && token >= 0 &&
           std::uint32_t(token) == owner_.think_token_ids->first) ||
          emitted_muse_think_open;
      const bool emitted_think_close_token =
          (owner_.think_token_ids.has_value() && token >= 0 &&
           std::uint32_t(token) == owner_.think_token_ids->second) ||
          emitted_muse_think_close;
      // [MODEL:Qwen3.8-27B] Stage 8 (WI8.1): Update unconditional thinking phase state.
      if (owner_.think_token_ids.has_value() ||
          is_muse_glimmer_15_30b_config(owner_.config)) {
        if (emitted_think_open_token) {
          in_thinking_phase_ = true;
          saw_thinking_phase_ = true;
        }
        if (exited_controls_thinking || emitted_think_close_token) {
          in_thinking_phase_ = false;
        }
      }
      const bool temp_changed = phase_temp_.on_token(
          token, owner_.think_token_ids, owner_.tool_call_token_ids,
          exited_controls_thinking, request_.sampling, sampling_.temperature);
      if (exited_controls_thinking || emitted_think_close_token) {
        // [MODEL:Qwen4-35B-A3B] Immediately reset SpecController slot backoff to full K=max_k on </think> phase exit.
        owner_.spec_controller.on_thinking_phase_exit(slot_,
                                                      sampling_.temperature);
      }
      if (temp_changed && in_flight_ar_.has_value()) {
        rollback_in_flight_ar(0U);
      }
    }
    return continued;
  }

  [[nodiscard]] bool should_pin_prefix(std::size_t token_len) const noexcept {
    return request_.pin_prefix ||
           (owner_.pin_prefix_min_tokens > 0 &&
            token_len >= owner_.pin_prefix_min_tokens);
  }

  [[nodiscard]] std::size_t pre_tail_anchor_offset() const noexcept {
    if (prompt_.size() < 2048)
      return 0;
    const std::size_t pre_tail = (prompt_.size() / 1024) * 1024;
    return (pre_tail < prompt_.size()) ? pre_tail : 0;
  }

  [[nodiscard]] bool should_save_prefix() const noexcept {
    if (!owner_.prefix_cache.enabled() || is_hard_aborted())
      return false;
    if (is_structured_classifier() && !request_.pin_prefix)
      return false;
    // Skip redundant full-prompt save + read_last_logits_bf16 on unpinned warm
    // tail hits extending an already-pinned shared prefix (B=1 / B=4 CoW and
    // 2K..64K warm decode scaling), re-enabling 1-CB fused sampling!
    if (!request_.pin_prefix && matched_pinned_prefix_)
      return false;
    // In rolling UMA mode, unpinned multi-token turns defer full-prompt
    // anchor-logits checkpointing to decode-end (save_post_decode_prefix),
    // while explicit checkpoint_targets (SharedPinned/PreGenHistory/SessionAnchor)
    // are still saved along the prefill path.
    if (owner_.rolling_prefix_cache && !request_.pin_prefix &&
        (request_.max_new_tokens > 1 ||
         (defer_max1_prefix_save_enabled() && request_.max_new_tokens == 1)))
      return false;
    return true;
  }

  [[nodiscard]] bool will_save_sparse_anchor(std::size_t next_offset) const {
    if (!owner_.prefix_cache.enabled() || is_hard_aborted())
      return false;
    if (const auto *pool = program().kv_page_pool();
        pool != nullptr && pool->is_physical_decoupled() &&
        !owner_.prefix_cache.nvme_tier_active() && pool->free_pages() < 4U)
      return false;
    const std::size_t pre_tail = pre_tail_anchor_offset();
    if (pre_tail == 0 || next_offset != pre_tail || matched_tokens_ >= pre_tail)
      return false;
    if (!request_.pin_prefix && matched_pinned_prefix_)
      return false;
    if (owner_.rolling_prefix_cache && !request_.pin_prefix &&
        (request_.max_new_tokens > 1 ||
         (defer_max1_prefix_save_enabled() && request_.max_new_tokens == 1)))
      return false;
    if (owner_.prefix_cache.nvme_tier_active())
      return true;
    std::uint64_t est_pages = (std::uint64_t(pre_tail) + 63ULL) / 64ULL;
    if (owner_.kv_accel_resolution.p1_actkv_enabled) {
      const std::uint64_t hard_cap_pages =
          (std::uint64_t(owner_.kv_accel_resolution.resolved_budget_tokens) +
           std::uint64_t(owner_.kv_accel_resolution.resolved_reserve_tokens) +
           63ULL) /
          64ULL;
      if (hard_cap_pages > 0ULL) {
        est_pages = std::min<std::uint64_t>(est_pages, hard_cap_pages);
      }
    }
    const std::uint64_t est_kv =
        est_pages * program().kv_page_all_layers_bytes();
    return owner_.prefix_cache.elastic_ceiling_bytes() >=
           program().non_kv_checkpoint_bytes() + est_kv;
  }

  [[nodiscard]] bool can_fit_auto_pinned_anchor(std::size_t anchor_tok) const {
    if (!owner_.prefix_cache.enabled() || is_hard_aborted() || anchor_tok == 0U)
      return false;
    if (const auto *pool = program().kv_page_pool();
        pool != nullptr && pool->is_physical_decoupled() &&
        !owner_.prefix_cache.nvme_tier_active() && pool->free_pages() < 4U)
      return false;
    if (owner_.prefix_cache.nvme_tier_active())
      return true;
    std::uint64_t est_pages = (std::uint64_t(anchor_tok) + 63ULL) / 64ULL;
    if (owner_.kv_accel_resolution.p1_actkv_enabled) {
      const std::uint64_t hard_cap_pages =
          (std::uint64_t(owner_.kv_accel_resolution.resolved_budget_tokens) +
           std::uint64_t(owner_.kv_accel_resolution.resolved_reserve_tokens) +
           63ULL) /
          64ULL;
      if (hard_cap_pages > 0ULL) {
        est_pages = std::min<std::uint64_t>(est_pages, hard_cap_pages);
      }
    }
    const std::uint64_t est_kv =
        est_pages * program().kv_page_all_layers_bytes();
    return owner_.prefix_cache.elastic_ceiling_bytes() >=
           program().non_kv_checkpoint_bytes() + est_kv;
  }

  void plan_checkpoint_targets() {
    planned_checkpoint_targets_.clear();
    prefix_created_tokens_ = 0;
    pinned_zone_tokens_ = restored_pinned_prefix_ ? matched_tokens_ : 0U;
    for (const auto &t : request_.checkpoint_targets) {
      if ((t.pin || t.kind == PrefixCheckpointKind::SharedPinned) &&
          std::size_t(t.token_offset) <= prompt_.size()) {
        pinned_zone_tokens_ =
            std::max<std::size_t>(pinned_zone_tokens_, t.token_offset);
      }
    }
    if (!owner_.prefix_cache.enabled() || prompt_.empty()) {
      if (request_.pin_prefix) {
        pinned_zone_tokens_ =
            std::max<std::size_t>(pinned_zone_tokens_, prompt_.size());
      }
      return;
    }
    const bool decoupled =
        (program().kv_page_pool() != nullptr &&
         program().kv_page_pool()->is_physical_decoupled());
    const bool classifier = is_structured_classifier();
    const std::size_t think_anchor =
        classifier ? 0U : open_thinking_anchor_offset();
    const bool rolling_unpinned_multi_tok =
        !classifier && owner_.rolling_prefix_cache && !request_.pin_prefix &&
        (request_.max_new_tokens > 1 ||
         (defer_max1_prefix_save_enabled() &&
          request_.max_new_tokens == 1));
    bool has_explicit_pre_gen = false;
    bool has_near_think_anchor = false;
    std::size_t history_len = prompt_.size();
    for (const auto &raw_t : request_.checkpoint_targets) {
      PrefixCheckpointTarget t = raw_t;
      const bool target_pinned =
          t.pin || t.kind == PrefixCheckpointKind::SharedPinned;
      if (classifier && !target_pinned) {
        continue;
      }
      if (!t.pin && t.token_offset < prompt_.size() && prompt_.size() < 64U) {
        continue;
      }
      if (!target_pinned && t.kind == PrefixCheckpointKind::PreGenHistory &&
          rolling_unpinned_multi_tok && think_anchor == 0U &&
          t.token_offset < prompt_.size() &&
          std::size_t(t.token_offset) + 16U >= prompt_.size()) {
        // Non-open-think turn (e.g. thinking=disabled): coalesce trailing
        // unpinned PreGenHistory (typically prompt_.size() - 3..7) to
        // prompt_.size() so prefill never splits for a tiny tail pass and the
        // checkpoint save defers cleanly until immediately after TTFT token #1.
        t.token_offset = static_cast<std::uint32_t>(prompt_.size());
      }
      if (t.token_offset > matched_tokens_ &&
          t.token_offset <= prompt_.size()) {
        planned_checkpoint_targets_.push_back(t);
        if (t.kind == PrefixCheckpointKind::PreGenHistory) {
          has_explicit_pre_gen = true;
          history_len = std::min<std::size_t>(history_len, t.token_offset);
        }
        if (think_anchor > 0U &&
            std::size_t(t.token_offset) <= think_anchor + 16U &&
            think_anchor <= std::size_t(t.token_offset) + 32U) {
          has_near_think_anchor = true;
          history_len = std::min<std::size_t>(history_len, t.token_offset);
        }
      }
    }
    if (!classifier) {
      if (prompt_.size() >= 64U && think_anchor > matched_tokens_ &&
          think_anchor < prompt_.size() && !has_explicit_pre_gen &&
          !has_near_think_anchor) {
        planned_checkpoint_targets_.push_back(PrefixCheckpointTarget{
            .token_offset = static_cast<std::uint32_t>(think_anchor),
            .kind = PrefixCheckpointKind::PreGenHistory,
            .pin = false,
        });
        history_len = std::min<std::size_t>(history_len, think_anchor);
      }
      if (!decoupled && effective_session_id_hash_ != 0ULL) {
        std::optional<std::uint32_t> dyn_lcp;
        {
          std::scoped_lock cache_lock(owner_.prefix_cache_mutex);
          dyn_lcp = owner_.prefix_cache.compute_dynamic_lcp_anchor(
              effective_session_id_hash_, prefix_key_, matched_tokens_,
              history_len);
        }
        if (dyn_lcp.has_value() && *dyn_lcp > matched_tokens_ &&
            *dyn_lcp < prompt_.size()) {
          planned_checkpoint_targets_.push_back(PrefixCheckpointTarget{
              .token_offset = *dyn_lcp,
              .kind = PrefixCheckpointKind::SessionAnchor,
              .pin = false,
          });
        }
      }
      if (!decoupled && owner_.rolling_prefix_cache && !request_.pin_prefix &&
          prompt_.size() > matched_tokens_ + 8192U) {
        const std::size_t first_off =
            ((matched_tokens_ / 8192U) + 1U) * 8192U;
        if (first_off + 512U < prompt_.size()) {
          const std::size_t last_off =
              ((prompt_.size() - 513U) / 8192U) * 8192U;
          const std::size_t start_off =
              (last_off > first_off + 8192U) ? (last_off - 8192U) : first_off;
          for (std::size_t off = start_off;
               off + 512U < prompt_.size(); off += 8192U) {
            if (off > matched_tokens_) {
              const bool near_existing = std::any_of(
                  planned_checkpoint_targets_.begin(),
                  planned_checkpoint_targets_.end(),
                  [off](const PrefixCheckpointTarget &et) {
                    const std::size_t eoff = std::size_t(et.token_offset);
                    return (eoff > off ? (eoff - off) : (off - eoff)) < 512U;
                  });
              if (!near_existing) {
                planned_checkpoint_targets_.push_back(PrefixCheckpointTarget{
                    .token_offset = static_cast<std::uint32_t>(off),
                    .kind = PrefixCheckpointKind::SessionAnchor,
                    .pin = false,
                });
              }
            }
          }
        }
      }
    }
    const std::size_t pre_tail = pre_tail_anchor_offset();
    if (pre_tail > matched_tokens_ && pre_tail < prompt_.size() &&
        will_save_sparse_anchor(pre_tail)) {
      const bool pin_pre = should_pin_prefix(pre_tail);
      if (!classifier || pin_pre) {
        planned_checkpoint_targets_.push_back(PrefixCheckpointTarget{
            .token_offset = static_cast<std::uint32_t>(pre_tail),
            .kind = pin_pre ? PrefixCheckpointKind::SharedPinned
                            : PrefixCheckpointKind::SessionAnchor,
            .pin = pin_pre,
        });
      }
    }
    if (pre_matched_page_hashes_.size() >= 16U) {
      std::size_t global_anchor_tok = 0U;
      bool already_covered = false;
      {
        std::scoped_lock cache_lock(owner_.prefix_cache_mutex);
        const std::size_t raw_anchor =
            owner_.prefix_cache.compute_global_prefix_anchor(
                pre_matched_page_hashes_, 1024U);
        if (raw_anchor >= 1024U) {
          global_anchor_tok =
              (raw_anchor < prompt_.size())
                  ? raw_anchor
                  : (((prompt_.size() - 1U) / 64U) * 64U);
          if (global_anchor_tok >= 1024U &&
              global_anchor_tok < prompt_.size()) {
            already_covered = owner_.prefix_cache.has_shared_pinned_covering(
                session_execution_identity_, prefix_key_,
                pre_matched_page_hashes_, global_anchor_tok);
          }
        }
      }
      if (global_anchor_tok >= 1024U && global_anchor_tok > matched_tokens_ &&
          global_anchor_tok < prompt_.size() && !already_covered) {
        const bool planned_covers = std::any_of(
            planned_checkpoint_targets_.begin(),
            planned_checkpoint_targets_.end(),
            [global_anchor_tok](const PrefixCheckpointTarget &t) {
              return (t.pin || t.kind == PrefixCheckpointKind::SharedPinned) &&
                     std::size_t(t.token_offset) >= global_anchor_tok;
            });
        if (!planned_covers && can_fit_auto_pinned_anchor(global_anchor_tok)) {
          planned_checkpoint_targets_.push_back(PrefixCheckpointTarget{
              .token_offset = static_cast<std::uint32_t>(global_anchor_tok),
              .kind = PrefixCheckpointKind::SharedPinned,
              .pin = true,
          });
        }
      }
    }
    auto kind_rank = [](PrefixCheckpointKind k) noexcept -> int {
      switch (k) {
      case PrefixCheckpointKind::SharedPinned:
        return 3;
      case PrefixCheckpointKind::PreGenHistory:
        return 2;
      case PrefixCheckpointKind::PostDecode:
        return 1;
      case PrefixCheckpointKind::SessionAnchor:
        return 0;
      }
      return 0;
    };
    std::sort(planned_checkpoint_targets_.begin(),
              planned_checkpoint_targets_.end(),
              [](const PrefixCheckpointTarget &a,
                 const PrefixCheckpointTarget &b) {
                return a.token_offset < b.token_offset;
              });
    std::vector<PrefixCheckpointTarget> deduped;
    deduped.reserve(planned_checkpoint_targets_.size());
    for (const auto &t : planned_checkpoint_targets_) {
      if (is_strictly_inside_image_span(t.token_offset)) {
        continue;
      }
      if (!deduped.empty() && deduped.back().token_offset == t.token_offset) {
        auto &prev = deduped.back();
        prev.pin = prev.pin || t.pin;
        if (kind_rank(t.kind) > kind_rank(prev.kind)) {
          prev.kind = t.kind;
        }
        if (prev.pin && prev.kind == PrefixCheckpointKind::SessionAnchor) {
          prev.kind = PrefixCheckpointKind::SharedPinned;
        }
      } else {
        deduped.push_back(t);
      }
    }
    planned_checkpoint_targets_ = std::move(deduped);

    std::size_t max_save_offset = matched_tokens_;
    bool has_planned_pre_tail_pin = false;
    for (const auto &t : planned_checkpoint_targets_) {
      max_save_offset =
          std::max<std::size_t>(max_save_offset, std::size_t(t.token_offset));
      if (t.pin || t.kind == PrefixCheckpointKind::SharedPinned) {
        pinned_zone_tokens_ = std::max<std::size_t>(
            pinned_zone_tokens_, std::size_t(t.token_offset));
        if (pre_tail > 0U && std::size_t(t.token_offset) == pre_tail) {
          has_planned_pre_tail_pin = true;
        }
      }
    }
    if (!has_planned_pre_tail_pin && should_save_prefix() &&
        should_pin_prefix(prompt_.size())) {
      pinned_zone_tokens_ =
          std::max<std::size_t>(pinned_zone_tokens_, prompt_.size());
    }
    if ((!classifier && owner_.rolling_prefix_cache) || should_save_prefix()) {
      max_save_offset = std::max<std::size_t>(max_save_offset, prompt_.size());
    }
    prefix_created_tokens_ =
        (max_save_offset > matched_tokens_)
            ? (max_save_offset - matched_tokens_)
            : 0U;
  }

  [[nodiscard]] bool has_inflight_awaited_offset(std::size_t off) const noexcept {
    return std::find(inflight_awaited_offsets_.begin(),
                     inflight_awaited_offsets_.end(),
                     off) != inflight_awaited_offsets_.end();
  }

  void register_inflight_producer_if_eligible() {
    if (!owner_.inflight_prefix_share_enabled ||
        q4_s10_inflight_prefix_share_disabled() ||
        !owner_.prefix_cache.enabled() || has_vision_input_ ||
        program().has_sparse_cold_kv() ||
        offset_ >= prompt_.size()) {
      return;
    }
    const std::size_t align =
        (owner_.effective_prefill_contract() == SamplingContract::PositionCoupledV1)
            ? 1024U
            : 64U;
    const std::size_t min_gain =
        std::max<std::size_t>(kMinInflightPrefixShareTokens, align);
    if (prompt_.size() <= offset_ + min_gain) {
      return;
    }
    inflight_producer_id_ =
        owner_.next_inflight_producer_id.fetch_add(1ULL, std::memory_order_relaxed);
    inflight_committed_offset_ = offset_;
    std::scoped_lock cache_lock(owner_.prefix_cache_mutex);
    owner_.prefix_cache.register_inflight_producer(
        SharedPrefixCache<SamplingKey>::InFlightPrefillAnchor{
            .producer_id = inflight_producer_id_,
            .slot = slot_,
            .identity = session_execution_identity_,
            .token_owner = prefix_key_owner_,
            .current_offset = offset_,
            .committed_offset = inflight_committed_offset_,
            .has_in_flight_async = false,
        });
  }

  void sync_inflight_producer_registry() noexcept {
    if (inflight_producer_id_ == 0ULL) {
      return;
    }
    try {
      std::scoped_lock cache_lock(owner_.prefix_cache_mutex);
      if (is_hard_aborted() || is_soft_stopped() || failed_ ||
          inflight_committed_offset_ >= prompt_.size()) {
        owner_.prefix_cache.unregister_inflight_producer(inflight_producer_id_);
        inflight_producer_id_ = 0ULL;
      } else {
        owner_.prefix_cache.update_inflight_producer(
            inflight_producer_id_, offset_, inflight_committed_offset_,
            in_flight_prefill_.has_value());
      }
    } catch (...) {
    }
  }

  void unregister_inflight_producer_safe() noexcept {
    if (inflight_producer_id_ == 0ULL) {
      return;
    }
    try {
      std::scoped_lock cache_lock(owner_.prefix_cache_mutex);
      owner_.prefix_cache.unregister_inflight_producer(inflight_producer_id_);
      inflight_producer_id_ = 0ULL;
    } catch (...) {
    }
  }

  bool register_inflight_checkpoint_target(std::size_t boundary,
                                           bool requires_flush) {
    if (is_hard_aborted() || is_soft_stopped() || failed_ ||
        has_vision_input_ || boundary == 0U || boundary > prompt_.size() ||
        is_strictly_inside_image_span(boundary) ||
        !can_fit_auto_pinned_anchor(boundary)) {
      return false;
    }
    if (requires_flush) {
      if (!in_flight_prefill_.has_value() || offset_ != boundary) {
        return false;
      }
      pending_inflight_flush_save_offset_ = boundary;
    } else if (boundary <= offset_) {
      return false;
    }
    auto it = std::lower_bound(
        planned_checkpoint_targets_.begin(), planned_checkpoint_targets_.end(),
        boundary, [](const PrefixCheckpointTarget &t, std::size_t off) {
          return std::size_t(t.token_offset) < off;
        });
    if (it == planned_checkpoint_targets_.end() ||
        std::size_t(it->token_offset) != boundary) {
      planned_checkpoint_targets_.insert(
          it, PrefixCheckpointTarget{
                  .token_offset = static_cast<std::uint32_t>(boundary),
                  .kind = PrefixCheckpointKind::SessionAnchor,
                  .pin = false,
              });
    }
    if (!has_inflight_awaited_offset(boundary)) {
      inflight_awaited_offsets_.push_back(boundary);
    }
    return true;
  }

  [[nodiscard]] std::optional<PrefixCheckpointTarget>
  next_mid_checkpoint_target(std::size_t pos) const noexcept {
    for (const auto &t : planned_checkpoint_targets_) {
      if (t.token_offset > pos && t.token_offset < prompt_.size()) {
        return t;
      }
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<PrefixCheckpointTarget>
  find_checkpoint_target_at(std::size_t pos) const noexcept {
    for (const auto &t : planned_checkpoint_targets_) {
      if (t.token_offset == pos) {
        return t;
      }
    }
    return std::nullopt;
  }

  void save_checkpoint_target(const PrefixCheckpointTarget &target) {
    if (!owner_.prefix_cache.enabled() || is_hard_aborted() ||
        program().has_sparse_cold_kv() ||
        offset_ == 0U || offset_ > prompt_.size()) {
      return;
    }
    if (const auto *pool = program().kv_page_pool();
        pool != nullptr && pool->is_physical_decoupled() &&
        !owner_.prefix_cache.nvme_tier_active() && pool->free_pages() < 4U) {
      return;
    }
    const auto sub =
        std::span<const std::uint32_t>(prefix_key_).first(offset_);
    const auto *pool = program().kv_page_pool();
    const bool pin_entry = (!pool || pool->dense_history()) &&
        (target.pin || target.kind == PrefixCheckpointKind::SharedPinned ||
         (offset_ == pre_tail_anchor_offset() && should_pin_prefix(offset_)));
    const PrefixCheckpointKind effective_kind =
        pin_entry ? PrefixCheckpointKind::SharedPinned
                  : target.kind == PrefixCheckpointKind::SharedPinned
                        ? PrefixCheckpointKind::SessionAnchor : target.kind;
    if (pin_entry) {
      pinned_zone_tokens_ = std::max<std::size_t>(pinned_zone_tokens_, offset_);
      apply_pinned_zone_to_pool(offset_);
    }
    const auto evicted_sums =
        snapshot_evicted_summaries_for_checkpoint(pin_entry, offset_);
    bool inserted = false;
    std::uint64_t evicted = 0;
    std::uint64_t inserted_id = 0;
    std::uint64_t pinned_after = 0;
    {
      prefix_detail::PayloadLock cache_lock(
          owner_.prefix_payload_mutex, owner_.prefix_cache_mutex,
          "checkpoint_target", slot_, &request_stats_.prefix_payload_cpu_ms);
      evicted = owner_.prefix_cache.insert_checkpoint(
          slot_, session_execution_identity_, sub, SamplingKey{}, 0u,
          /*include_anchor_logits=*/false, pin_entry,
          [&](std::size_t s) -> QwenForward & { return owner_.program_at(s); },
          &inserted, /*supersede_entry_id=*/0ULL, checkpoint_mtp(offset_),
          effective_kind, effective_session_id_hash_, evicted_sums, &cache_lock,
          prefix_key_owner_);
      inserted_id = owner_.prefix_cache.last_inserted_id();
      pinned_after = owner_.prefix_cache.pinned_count();
      if (inserted && inserted_id != 0ULL && offset_ > matched_tokens_ &&
          (effective_kind == PrefixCheckpointKind::SessionAnchor ||
           effective_kind == PrefixCheckpointKind::SharedPinned)) {
        transfer_active_junction_lease_locked(inserted_id);
      }
      owner_.refresh_prefix_uma_accounting_locked();
      cache_lock.mark_metadata_stage("refresh_uma_accounting");
    }
    owner_.refresh_slot_kv_uma_accounting();
    if (pin_entry && inserted && offset_ == pre_tail_anchor_offset()) {
      pre_tail_pinned_ = true;
    }
    if (inserted &&
        (effective_kind == PrefixCheckpointKind::PreGenHistory ||
         offset_ + 32U >= prompt_.size())) {
      saved_pre_gen_checkpoint_ = true;
    }
    if (inserted && effective_kind == PrefixCheckpointKind::PreGenHistory) {
      saved_think_anchor_id_ = inserted_id;
      if (slot_ < owner_.slot_rolling_think_anchor_ids.size()) {
        owner_.slot_rolling_think_anchor_ids[slot_] = inserted_id;
      }
      if (owner_.mtp_shared_kv_pages == 0U &&
          slot_ < owner_.slot_mtp_think_frontier.size()) {
        owner_.slot_mtp_think_frontier[slot_].clear();
        if (mtp_active() && offset_ > 0U &&
            mtp()->committed_tokens() + 1U == std::uint32_t(offset_) &&
            mtp()->has_pending_trunk()) {
          auto snap = mtp()->snapshot_pending_trunk();
          if (!snap.empty()) {
            owner_.slot_mtp_think_frontier[slot_].tokens.assign(
                prompt_.begin(), prompt_.begin() + std::ptrdiff_t(offset_));
            owner_.slot_mtp_think_frontier[slot_].pending_trunk =
                std::move(snap);
            if (owner_.slot_mtp_post_frontier[slot_].tokens.size() > offset_) {
              owner_.slot_mtp_post_frontier[slot_].clear();
            }
          }
        }
      }
    }
    {
      std::scoped_lock lock(backend_.stats_mutex_);
      backend_.backend_stats_.prefix_evictions += evicted;
      backend_.backend_stats_.prefix_pinned_entries = pinned_after;
    }
  }

  void maybe_save_sparse_anchor() {
    if (is_strictly_inside_image_span(offset_)) {
      return;
    }
    if (const auto target = find_checkpoint_target_at(offset_)) {
      save_checkpoint_target(*target);
      return;
    }
  }

  // Returns the exact prompt index immediately BEFORE an unclosed trailing
  // `<think>` tag (e.g. `<|im_start|>assistant\n` before `<think>\n`).
  // Saving at `open_pos` rather than `prompt_.size()` guarantees an exact match
  // on the next turn whether the chat template strips `<think>...</think>`
  // completely OR renders `<think>\n\n</think>\n\n` (where BPE merges `\n\n`
  // into token 271 instead of single `\n` 198).
  [[nodiscard]] std::size_t open_thinking_anchor_offset() const noexcept {
    if (!owner_.rolling_prefix_cache || !owner_.prefix_cache.enabled() ||
        request_.pin_prefix || request_.max_new_tokens <= 1 ||
        !owner_.think_token_ids.has_value() || prompt_.size() < 2U) {
      return 0U;
    }
    const auto [open_id, close_id] = *owner_.think_token_ids;
    const std::size_t tail = std::min<std::size_t>(8U, prompt_.size());
    std::size_t open_pos = 0U;
    bool saw_open = false;
    for (std::size_t i = prompt_.size() - tail; i < prompt_.size(); ++i) {
      if (prompt_[i] == open_id) {
        open_pos = i;
        saw_open = true;
      } else if (prompt_[i] == close_id) {
        saw_open = false;
      }
    }
    return (saw_open && open_pos > matched_tokens_ && open_pos < prompt_.size())
               ? open_pos
               : 0U;
  }

  void save_rolling_thinking_anchor(std::size_t prefix_len) {
    if (program().has_sparse_cold_kv()) {
      return;
    }
    const auto sub =
        std::span<const std::uint32_t>(prefix_key_).first(prefix_len);
    const auto evicted_sums = snapshot_evicted_summaries_for_checkpoint(
        /*pin_entry=*/false, prefix_len);
    bool inserted = false;
    std::uint64_t evicted = 0;
    std::uint64_t inserted_id = 0;
    std::uint64_t pinned_after = 0;
    {
      prefix_detail::PayloadLock cache_lock(
          owner_.prefix_payload_mutex, owner_.prefix_cache_mutex, "pre_gen",
          slot_, &request_stats_.prefix_payload_cpu_ms);
      evicted = owner_.prefix_cache.insert_checkpoint(
          slot_, session_execution_identity_, sub, SamplingKey{}, 0u,
          /*include_anchor_logits=*/false, /*pin_entry=*/false,
          [&](std::size_t s) -> QwenForward & { return owner_.program_at(s); },
          &inserted, /*supersede_entry_id=*/0ULL, checkpoint_mtp(prefix_len),
          PrefixCheckpointKind::PreGenHistory, effective_session_id_hash_,
          evicted_sums, &cache_lock, prefix_key_owner_);
      inserted_id = owner_.prefix_cache.last_inserted_id();
      pinned_after = owner_.prefix_cache.pinned_count();
      owner_.refresh_prefix_uma_accounting_locked();
    }
    owner_.refresh_slot_kv_uma_accounting();
    if (inserted && slot_ < owner_.slot_rolling_think_anchor_ids.size()) {
      saved_think_anchor_id_ = inserted_id;
      owner_.slot_rolling_think_anchor_ids[slot_] = saved_think_anchor_id_;
      if (owner_.mtp_shared_kv_pages == 0U &&
          slot_ < owner_.slot_mtp_think_frontier.size()) {
        owner_.slot_mtp_think_frontier[slot_].clear();
        if (mtp_active() && prefix_len == offset_ && offset_ > 0U &&
            mtp()->committed_tokens() + 1U == std::uint32_t(offset_) &&
            mtp()->has_pending_trunk()) {
          auto snap = mtp()->snapshot_pending_trunk();
          if (!snap.empty()) {
            owner_.slot_mtp_think_frontier[slot_].tokens.assign(
                prompt_.begin(), prompt_.begin() + std::ptrdiff_t(prefix_len));
            owner_.slot_mtp_think_frontier[slot_].pending_trunk =
                std::move(snap);
            if (owner_.slot_mtp_post_frontier[slot_].tokens.size() >
                prefix_len) {
              owner_.slot_mtp_post_frontier[slot_].clear();
            }
          }
        }
      }
    }
    std::scoped_lock lock(backend_.stats_mutex_);
    backend_.backend_stats_.prefix_evictions += evicted;
    backend_.backend_stats_.prefix_pinned_entries = pinned_after;
  }

  [[nodiscard]] bool has_open_thinking_turn() const noexcept {
    if (!owner_.think_token_ids.has_value())
      return false;
    const auto [open_id, close_id] = *owner_.think_token_ids;
    if (step_.token == open_id)
      return true;
    const std::size_t tail = std::min<std::size_t>(8U, prompt_.size());
    bool saw_open = false;
    for (std::size_t i = prompt_.size() - tail; i < prompt_.size(); ++i) {
      if (prompt_[i] == open_id)
        saw_open = true;
      else if (prompt_[i] == close_id)
        saw_open = false;
    }
    return saw_open;
  }

  void release_prior_slot_rolling_pair_if_matched() {
    if (is_structured_classifier() || matched_entry_id_ == 0ULL ||
        slot_ >= owner_.slot_rolling_think_anchor_ids.size())
      return;
    const std::uint64_t prev_think =
        owner_.slot_rolling_think_anchor_ids[slot_];
    const std::uint64_t prev_post = owner_.slot_rolling_post_ids[slot_];
    if (matched_entry_id_ != prev_think && matched_entry_id_ != prev_post)
      return;
    auto prog_fn = [&](std::size_t s) -> QwenForward & {
      return owner_.program_at(s);
    };
    (void)owner_.prefix_cache.release_unpinned_slot_entry_by_id(
        prev_think, slot_, session_execution_identity_, prog_fn);
    if (prev_post != prev_think) {
      (void)owner_.prefix_cache.release_unpinned_slot_entry_by_id(
          prev_post, slot_, session_execution_identity_, prog_fn);
    }
    owner_.slot_rolling_think_anchor_ids[slot_] = 0ULL;
    owner_.slot_rolling_post_ids[slot_] = 0ULL;
  }

  void flush_pending_post_ttft_prefix_save() {
    if (!pending_post_ttft_prefix_save_) {
      return;
    }
    pending_post_ttft_prefix_save_ = false;
    if (!is_hard_aborted() && offset_ == prompt_.size() &&
        std::size_t(program().position()) == prompt_.size()) {
      save_prefix();
    }
  }

  void save_prefix() {
    if (offset_ != prompt_.size() || program().has_sparse_cold_kv())
      return;
    const auto end_target = find_checkpoint_target_at(prompt_.size());
    if (!should_save_prefix()) {
      if (end_target.has_value()) {
        save_checkpoint_target(*end_target);
        return;
      }
      if (!is_structured_classifier() && saved_think_anchor_id_ == 0ULL &&
          !saved_pre_gen_checkpoint_ && owner_.rolling_prefix_cache &&
          owner_.prefix_cache.enabled() && !is_hard_aborted() &&
          !request_.pin_prefix && request_.max_new_tokens > 1) {
        save_rolling_thinking_anchor(prompt_.size());
      }
      return;
    }
    // If pre_tail was already pinned as the shared prefix target on this seed
    // request, save the full prompt (+tail) unpinned so only the shared prefix
    // consumes pinned budget.
    const auto *pool = program().kv_page_pool();
    const bool pin_entry = (!pool || pool->dense_history()) &&
        ((end_target.has_value() &&
          (end_target->pin ||
           end_target->kind == PrefixCheckpointKind::SharedPinned)) ||
         (!pre_tail_pinned_ && should_pin_prefix(prompt_.size())));
    const PrefixCheckpointKind save_kind =
        pin_entry ? PrefixCheckpointKind::SharedPinned
                  : (end_target.has_value() &&
                     end_target->kind != PrefixCheckpointKind::SharedPinned
                         ? end_target->kind
                         : PrefixCheckpointKind::PreGenHistory);
    if (pin_entry) {
      pinned_zone_tokens_ =
          std::max<std::size_t>(pinned_zone_tokens_, prompt_.size());
      apply_pinned_zone_to_pool(prompt_.size());
    }
    const auto evicted_sums =
        snapshot_evicted_summaries_for_checkpoint(pin_entry, prompt_.size());
    std::uint64_t evicted = 0;
    std::uint64_t pinned_after = 0;
    {
      prefix_detail::PayloadLock cache_lock(
          owner_.prefix_payload_mutex, owner_.prefix_cache_mutex, "save_prefix",
          slot_, &request_stats_.prefix_payload_cpu_ms);
      evicted = owner_.prefix_cache.insert_checkpoint(
          slot_, session_execution_identity_, prefix_key_,
          make_sampling_key(request_.sampling), step_.token, true, pin_entry,
          [&](std::size_t s) -> QwenForward & { return owner_.program_at(s); },
          nullptr, /*supersede_entry_id=*/0ULL, checkpoint_mtp(offset_),
          save_kind, effective_session_id_hash_, evicted_sums, &cache_lock,
          prefix_key_owner_);
      pinned_after = owner_.prefix_cache.pinned_count();
      owner_.refresh_prefix_uma_accounting_locked();
    }
    owner_.refresh_slot_kv_uma_accounting();
    {
      std::scoped_lock lock(backend_.stats_mutex_);
      backend_.backend_stats_.prefix_evictions += evicted;
      backend_.backend_stats_.prefix_pinned_entries = pinned_after;
    }
  }

  std::optional<MtpPrefixCheckpoint> checkpoint_mtp(std::size_t target_pos) {
    if (owner_.mtp_shared_kv_pages == 0U || !mtp_active() || target_pos == 0U ||
        mtp()->committed_tokens() + 1U != target_pos ||
        !mtp()->has_pending_trunk()) {
      return std::nullopt;
    }
    return mtp()->checkpoint_prefix();
  }

  void seal_mtp_after_decode(std::size_t pos) {
    flush_deferred_pld_to_mtp();
    if (mtp_active() && pos > 0U &&
        !(mtp()->committed_tokens() + 1U == pos && mtp()->has_pending_trunk()) &&
        !last_mtp_round_committed_.empty() &&
        mtp()->committed_tokens() + last_mtp_round_committed_.size() == pos) {
      try {
        (void)mtp()->seal_post_verify_frontier(last_mtp_round_committed_, true);
      } catch (...) {
        // A failed optional cache save does not invalidate the result.
      }
    }
  }

  void save_post_decode_prefix() {
    if (is_structured_classifier() || !owner_.rolling_prefix_cache ||
        !owner_.prefix_cache.enabled() || is_hard_aborted() ||
        program().has_sparse_cold_kv() ||
        request_.pin_prefix || post_decode_saved_)
      return;
    post_decode_saved_ = true;
    drain_in_flight_commit();
    drain_in_flight_ar();
    drain_in_flight_prefill();
    const auto pos = std::size_t(program().position());
    if (pos <= matched_tokens_ || committed_tokens_.size() != pos)
      return;
    std::uint64_t supersede_id = 0ULL;
    if (const auto *pool = program().kv_page_pool();
        pool != nullptr && pool->has_evicted_history() &&
        saved_think_anchor_id_ == 0ULL) {
      supersede_id = matched_entry_id_;
    }
    if (owner_.mtp_shared_kv_pages != 0U)
      seal_mtp_after_decode(pos);
    const auto evicted_sums =
        snapshot_evicted_summaries_for_checkpoint(/*pin_entry=*/false, pos);
    bool inserted = false;
    std::uint64_t evicted = 0;
    std::uint64_t inserted_id = 0;
    std::uint64_t pinned_after = 0;
    {
      prefix_detail::PayloadLock cache_lock(
          owner_.prefix_payload_mutex, owner_.prefix_cache_mutex, "post_decode",
          slot_, &request_stats_.prefix_payload_cpu_ms);
      evicted = owner_.prefix_cache.insert_checkpoint(
          slot_, session_execution_identity_, committed_tokens_, SamplingKey{},
          0u,
          /*include_anchor_logits=*/false, /*pin_entry=*/false,
          [&](std::size_t s) -> QwenForward & { return owner_.program_at(s); },
          &inserted, /*supersede_entry_id=*/supersede_id, checkpoint_mtp(pos),
          PrefixCheckpointKind::PostDecode, effective_session_id_hash_,
          evicted_sums, &cache_lock);
      inserted_id = owner_.prefix_cache.last_inserted_id();
      pinned_after = owner_.prefix_cache.pinned_count();
      owner_.refresh_prefix_uma_accounting_locked();
    }
    owner_.refresh_slot_kv_uma_accounting();
    if (inserted && slot_ < owner_.slot_rolling_post_ids.size()) {
      owner_.slot_rolling_post_ids[slot_] = inserted_id;
      if (owner_.mtp_shared_kv_pages == 0U &&
          slot_ < owner_.slot_mtp_post_frontier.size()) {
        owner_.slot_mtp_post_frontier[slot_].clear();
        if (mtp_active() && pos > 0U) {
          seal_mtp_after_decode(pos);
          if (mtp()->committed_tokens() + 1U == std::uint32_t(pos) &&
              mtp()->has_pending_trunk()) {
            auto snap = mtp()->snapshot_pending_trunk();
            if (!snap.empty()) {
              owner_.slot_mtp_post_frontier[slot_].tokens = committed_tokens_;
              owner_.slot_mtp_post_frontier[slot_].pending_trunk =
                  std::move(snap);
              if (owner_.slot_mtp_post_frontier.size() > 1U) {
                owner_.slot_mtp_post_frontier[slot_].serialized_prefix =
                    mtp()->serialize_live_prefix();
              }
            }
          }
        }
      }
    }
    {
      std::scoped_lock lock(backend_.stats_mutex_);
      backend_.backend_stats_.prefix_evictions += evicted;
      backend_.backend_stats_.prefix_pinned_entries = pinned_after;
    }
  }

  [[nodiscard]] std::uint32_t kv_accel_evict_ceiling_pages() const noexcept {
    if (!owner_.kv_accel_resolution.p1_actkv_enabled) {
      return UINT32_MAX;
    }
    const std::uint32_t budget_pages =
        (owner_.kv_accel_resolution.resolved_budget_tokens + 63U) / 64U;
    if (slot_ < owner_.slot_kv_active_ceiling_pages.size()) {
      return std::max(budget_pages, owner_.slot_kv_active_ceiling_pages[slot_]);
    }
    return budget_pages;
  }

  [[nodiscard]] bool kv_accel_eviction_due() const noexcept {
    if (!owner_.kv_accel_resolution.p1_actkv_enabled) {
      return false;
    }
    const auto *pool = program().kv_page_pool();
    if (pool == nullptr) {
      return false;
    }
    return pool->active_pages() > kv_accel_evict_ceiling_pages();
  }

  [[nodiscard]] std::uint32_t effective_uncontended_prefill_cap() const noexcept {
    const std::uint32_t primary_ws_rows =
        owner_.program_at(0).memory_plan().workspace_rows;
    std::uint32_t uncontended_cap =
        (program().ane_offload_active() && program().ane_chunk_tokens() > 0U)
            ? std::min<std::uint32_t>(primary_ws_rows,
                                      program().ane_chunk_tokens())
            : primary_ws_rows;
    if (owner_.configured_prefill_chunk_size > 0U) {
      uncontended_cap = std::min<std::uint32_t>(
          uncontended_cap, owner_.configured_prefill_chunk_size);
    }
    if (owner_.gpu_arbiter != nullptr &&
        owner_.gpu_arbiter->registered_model_count() > 1U) {
      uncontended_cap = std::min<std::uint32_t>(uncontended_cap, 512U);
    }
    if (owner_.kv_accel_resolution.p1_actkv_enabled) {
      if (const auto *pool = program().kv_page_pool();
          pool != nullptr && pool->is_physical_decoupled()) {
        const std::uint32_t protected_pages =
            owner_.kv_accel_resolution.resolved_sink_pages +
            (owner_.kv_accel_resolution.resolved_reserve_tokens + 63U) / 64U +
            1U;
        if (pool->physical_pages() > protected_pages) {
          const std::uint32_t max_chunk_pages =
              pool->physical_pages() - protected_pages;
          const std::uint32_t max_chunk_tok =
              std::max<std::uint32_t>(64U, max_chunk_pages * 64U);
          uncontended_cap =
              std::min<std::uint32_t>(uncontended_cap, max_chunk_tok);
        }
      }
    }
    if (!owner_.long_prompt_speed_priority) {
      if (const auto *pool = program().kv_page_pool();
          pool != nullptr && pool->physical_pages() > 0U &&
          !pool->is_physical_decoupled()) {
        const std::uint32_t phys_p = pool->physical_pages();
        const std::uint32_t max_p = std::max<std::uint32_t>(
            phys_p, program().max_kv_pool_pages());
        const std::uint32_t eff_free =
            pool->free_pages() + (max_p > phys_p ? (max_p - phys_p) : 0U);
        const std::size_t free_pct = (eff_free * 100U) / max_p;
        if (free_pct < 12U) {
          uncontended_cap = std::min<std::uint32_t>(uncontended_cap, 128U);
        } else if (free_pct < 25U) {
          uncontended_cap = std::min<std::uint32_t>(uncontended_cap, 512U);
        }
      }
    }
    if (owner_.uma_arbiter != nullptr) {
      const auto level = owner_.uma_arbiter->last_pressure_level();
      if (level >= UmaPressureLevel::Hard) {
        uncontended_cap = std::max<std::uint32_t>(
            64U, std::min<std::uint32_t>(uncontended_cap, 128U));
      } else if (level >= UmaPressureLevel::Soft) {
        uncontended_cap = std::max<std::uint32_t>(
            64U, std::min<std::uint32_t>(uncontended_cap, 512U));
      }
    }
    if (owner_.config.is_deepseek_v41) {
      // [MODEL:DeepSeek-V4.1-Flash] Cap concurrent prefill chunk size on
      // B>=2 (>8K tokens) so transient workspace + logits stay <= 2.5 GiB.
      const std::uint32_t active_slots = std::max<std::uint32_t>(
          1U, static_cast<std::uint32_t>(owner_.active_occupied_count()));
      const std::uint32_t total_active_tokens =
          owner_.dsv41_total_active_tokens(
              slot_, static_cast<std::uint32_t>(prompt_.size()));
      uncontended_cap = dsv41::DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(
          uncontended_cap, active_slots, total_active_tokens);
    }
    return uncontended_cap;
  }

  void maybe_reclaim_uma_for_prefill_chunk(std::uint32_t chunk_pages_needed,
                                           bool had_active_decodes) {
    owner_.refresh_slot_kv_uma_accounting();
    if (owner_.uma_arbiter == nullptr) {
      return;
    }
    const std::uint64_t chunk_kv_bytes =
        std::uint64_t(chunk_pages_needed) * owner_.kv_per_page_all_layers_bytes;
    const auto snap = owner_.uma_arbiter->snapshot();
    const std::uint64_t used = snap.pinned_bytes + snap.warm_reclaimable_bytes;
    const std::uint64_t projected =
        (chunk_kv_bytes <= std::numeric_limits<std::uint64_t>::max() - used)
            ? (used + chunk_kv_bytes)
            : std::numeric_limits<std::uint64_t>::max();
    if (snap.warm_reclaimable_bytes > 0ULL &&
        (snap.above_high_watermark || projected > snap.high_watermark_bytes ||
         (snap.host_guard_enabled &&
          snap.pressure_level != UmaPressureLevel::Ok))) {
      if (in_flight_prefill_.has_value() || in_flight_mtp_prime_.has_value()) {
        flush_in_flight_prefill(had_active_decodes);
      }
      const bool hard_breach =
          (projected > snap.effective_budget_bytes) ||
          (snap.host_guard_enabled &&
           snap.pressure_level >= UmaPressureLevel::Hard);
      const std::uint64_t target_total =
          std::max(snap.pinned_bytes, snap.low_watermark_bytes);
      const std::uint64_t need_warm =
          (projected > target_total) ? (projected - target_total) : 0ULL;
      if (need_warm > 0ULL) {
        (void)owner_.uma_arbiter->reclaim_warm(
            need_warm, /*async_allowed=*/!hard_breach);
        owner_.refresh_slot_kv_uma_accounting();
      }
    }
  }

  [[nodiscard]] std::optional<ExecutionResult>
  check_uma_emergency_abort(bool in_prefill) {
    if (owner_.uma_arbiter == nullptr ||
        owner_.uma_arbiter->last_pressure_level() !=
            UmaPressureLevel::Emergency) {
      return std::nullopt;
    }
    const auto snap = owner_.uma_arbiter->snapshot();
    if (!snap.host_guard_enabled || snap.abort_limit_bytes == 0ULL ||
        snap.own_phys_footprint_bytes <= snap.abort_limit_bytes) {
      return std::nullopt;
    }
    failed_ = true;
    drain_in_flight_prefill();
    drain_in_flight_ar();
    drain_in_flight_commit();
    if (pending_verify_) {
      try {
        program().abort_verify();
      } catch (...) {
      }
      pending_verify_ = false;
    }
    return ExecutionResult{
        .kind = EventKind::failed,
        .finish_reason = "error",
        .error = in_prefill
                     ? "prefill_memory_aborted: process memory exceeded emergency abort limit"
                     : "decode_memory_aborted: process memory exceeded emergency abort limit",
    };
  }

  void apply_pinned_zone_to_pool(std::size_t upto_tokens) {
    if (pinned_zone_tokens_ == 0U) {
      return;
    }
    auto *pool = program().kv_page_pool();
    if (pool == nullptr || !pool->dense_history() || pool->active_pages() == 0U) {
      return;
    }
    const std::uint32_t pinned_zone_pages =
        static_cast<std::uint32_t>(pinned_zone_tokens_ / 64U);
    if (pinned_zone_pages == 0U) {
      return;
    }
    const std::uint32_t sink_pages =
        owner_.kv_accel_resolution.resolved_sink_pages;
    const std::uint32_t reserve_pages =
        (owner_.kv_accel_resolution.resolved_reserve_tokens + 63U) / 64U;
    std::uint32_t chunk_rows = program().memory_plan().workspace_rows;
    if (owner_.configured_prefill_chunk_size > 0U) {
      chunk_rows = std::min(chunk_rows, owner_.configured_prefill_chunk_size);
    }
    if (pool->is_physical_decoupled()) {
      const std::uint32_t protected_p = sink_pages + reserve_pages + 1U;
      const std::uint32_t max_dec_p =
          (pool->physical_pages() > protected_p)
              ? (pool->physical_pages() - protected_p)
              : 1U;
      chunk_rows = std::min<std::uint32_t>(
          chunk_rows, std::max<std::uint32_t>(64U, max_dec_p * 64U));
    }
    const std::uint32_t min_stream_headroom_pages =
        sink_pages + reserve_pages + (chunk_rows + 63U) / 64U + 2U;
    const std::uint32_t slot_count = std::max<std::uint32_t>(
        1U, static_cast<std::uint32_t>(owner_.occupied.size()));
    const std::uint32_t slot_phys_cap =
        pool->is_physical_decoupled() ? (pool->physical_pages() / slot_count)
                                      : pool->physical_pages();
    if (slot_phys_cap < pinned_zone_pages + min_stream_headroom_pages) {
      return;
    }
    if (owner_.kv_accel_resolution.p1_actkv_enabled &&
        pool->is_physical_decoupled()) {
      const std::uint32_t budget_pages =
          (owner_.kv_accel_resolution.resolved_budget_tokens + 63U) / 64U;
      if (budget_pages < pinned_zone_pages + sink_pages + reserve_pages + 2U) {
        return;
      }
    }
    const std::size_t clamped_tok =
        std::min<std::size_t>(upto_tokens, pinned_zone_tokens_);
    const std::uint32_t target_pages = std::min<std::uint32_t>(
        static_cast<std::uint32_t>(clamped_tok / 64U), pool->active_pages());
    if (target_pages > 0U) {
      pool->pin_prefix_pages(target_pages);
    }
  }

  void on_prefix_restored(
      std::size_t restored_tokens, bool is_pinned,
      std::span<const ColdKvPageSummary> evicted_summaries) {
    if (restored_tokens > 0U && !committed_tokens_.empty() &&
        should_index_prompt_lookup()) {
      owner_.pld_drafter_at(slot_).ingest(committed_tokens_);
    }
    if (restored_tokens > 0U && (is_pinned || pinned_zone_tokens_ > 0U)) {
      apply_pinned_zone_to_pool(restored_tokens);
    }
    if (owner_.kv_accel_resolution.p1_actkv_enabled &&
        slot_ < owner_.slot_actkv_managers.size() &&
        owner_.slot_actkv_managers[slot_] != nullptr) {
      if (slot_ < owner_.slot_kv_active_ceiling_pages.size()) {
        owner_.slot_kv_active_ceiling_pages[slot_] = 0U;
      }
      owner_.harvest_cold_page_writes(slot_, /*wait_all=*/true);
      auto &actkv = *owner_.slot_actkv_managers[slot_];
      const auto *pool = program().kv_page_pool();
      std::vector<ColdKvPageSummary> valid_sums;
      if (!is_pinned && restored_tokens > 0U && !evicted_summaries.empty()) {
        valid_sums.reserve(evicted_summaries.size());
        for (const auto &s : evicted_summaries) {
          if (s.original_rope_pos >= restored_tokens) {
            continue;
          }
          if (s.is_l1_parked) {
            if (pool != nullptr) {
              if (const auto page = pool->find_l1_parked_page(s.original_rope_pos)) {
                valid_sums.push_back(s);
                valid_sums.back().l1_physical_slot = page->physical_slot;
              }
            }
          } else if (s.nvme_handle.valid()) {
            if (owner_.nvme_tier != nullptr && owner_.nvme_tier->ready() &&
                owner_.nvme_tier->is_page_handle_valid(s.nvme_handle)) {
              valid_sums.push_back(s);
            }
          }
        }
      }
      {
        std::scoped_lock lock(owner_.kv_accel_cold_mutex);
        if (valid_sums.empty()) {
          actkv.reset();
        } else {
          actkv.restore_evicted_summaries(valid_sums);
        }
      }
    }
    owner_.refresh_slot_kv_uma_accounting();
  }

  void sync_prefill_progress(std::uint8_t phase_override = 255U) noexcept {
    if (request_.prefill_progress == nullptr) {
      return;
    }
    const auto total = static_cast<std::uint32_t>(prompt_.size());
    const auto processed = static_cast<std::uint32_t>(
        std::min<std::size_t>(offset_, prompt_.size()));
    const auto cached = static_cast<std::uint32_t>(
        std::min<std::size_t>(matched_tokens_, prompt_.size()));
    request_.prefill_progress->total_tokens.store(
        total, std::memory_order_relaxed);
    request_.prefill_progress->cached_tokens.store(
        cached, std::memory_order_relaxed);
    request_.prefill_progress->processed_tokens.store(
        processed, std::memory_order_relaxed);
    const std::uint8_t phase =
        phase_override <= 3U
            ? phase_override
            : static_cast<std::uint8_t>(offset_ < prompt_.size() ? 1U : 2U);
    request_.prefill_progress->phase.store(phase, std::memory_order_release);
  }

  void on_prefill_chunk(std::span<const std::uint32_t> chunk,
                        bool is_last_chunk, bool save_final_prefix) {
    sync_prefill_progress(is_last_chunk ? 2U : 1U);
    if (!chunk.empty()) {
      const std::size_t chunk_start = committed_tokens_.size();
      if (chunk_start + chunk.size() <= prefix_key_.size()) {
        const auto key_chunk = prefix_key_.subspan(chunk_start, chunk.size());
        committed_tokens_.insert(committed_tokens_.end(), key_chunk.begin(),
                                 key_chunk.end());
      } else {
        committed_tokens_.insert(committed_tokens_.end(), chunk.begin(),
                                 chunk.end());
      }
      if (should_index_prompt_lookup()) {
        owner_.pld_drafter_at(slot_).ingest(committed_tokens_);
      }
    }
    apply_pinned_zone_to_pool(offset_);
    const bool no_gpu_in_flight =
        !in_flight_ar_.has_value() && !in_flight_prefill_.has_value() &&
        !in_flight_mtp_prime_.has_value() && !has_pending_commit();
    if (is_last_chunk) {
      if (no_gpu_in_flight && !prefill_kv_boundary_done_ &&
          owner_.kv_accel_resolution.p1_actkv_enabled) {
        if (const auto *pool = program().kv_page_pool(); pool != nullptr) {
          prefill_kv_boundary_done_ = true;
          maybe_run_kv_accel_boundary(KvEvictionBoundary::PrefillEnd);
        }
      } else {
        if (no_gpu_in_flight) {
          owner_.service_uma_warm_pressure_on_owner_thread(slot_, true);
        }
        owner_.refresh_slot_kv_uma_accounting();
      }
      if (save_final_prefix) {
        const bool defer_prefix_save =
            request_.max_new_tokens > 1 ||
            (defer_max1_prefix_save_enabled() &&
             request_.max_new_tokens == 1 && !is_structured_classifier() &&
             !is_hard_aborted());
        if (!should_save_prefix() && defer_prefix_save &&
            !has_inflight_awaited_offset(prompt_.size())) {
          pending_post_ttft_prefix_save_ = true;
        } else {
          save_prefix();
        }
      }
      return;
    }

    if (!no_gpu_in_flight) {
      owner_.refresh_slot_kv_uma_accounting();
      return;
    }
    maybe_save_sparse_anchor();
    bool ran_boundary = false;
    if (owner_.kv_accel_resolution.p1_actkv_enabled &&
        slot_ < owner_.slot_actkv_managers.size() &&
        owner_.slot_actkv_managers[slot_] != nullptr) {
      if (const auto *pool = program().kv_page_pool(); pool != nullptr) {
        const auto &actkv = *owner_.slot_actkv_managers[slot_];
        const std::uint32_t hard_cap_pages =
            (owner_.kv_accel_resolution.resolved_budget_tokens +
             owner_.kv_accel_resolution.resolved_reserve_tokens + 63U) /
            64U;
        const std::uint32_t uncontended_cap =
            effective_uncontended_prefill_cap();
        const std::size_t next_est = std::min<std::size_t>(
            prompt_.size() - offset_, std::size_t(uncontended_cap));
        const std::uint32_t next_pages =
            pool->pages_needed_for_append(std::uint32_t(next_est));
        const std::uint32_t raw_free_slack =
            (pool->free_pages() > next_pages + 16U)
                ? (pool->free_pages() - next_pages - 16U)
                : 0U;
        const std::uint32_t active_slots = std::max<std::uint32_t>(
            1U, static_cast<std::uint32_t>(owner_.active_occupied_count()));
        const std::uint32_t free_slack =
            pool->is_physical_decoupled() ? (raw_free_slack / active_slots)
                                          : raw_free_slack;
        const std::uint32_t stream_hysteresis = std::min<std::uint32_t>(
            std::max<std::uint32_t>(256U, hard_cap_pages), free_slack);
        const std::uint32_t stream_watermark =
            hard_cap_pages + stream_hysteresis;
        if (pool->active_pages() > stream_watermark ||
            !pool->can_append(std::uint32_t(next_est)) ||
            (pool->is_physical_decoupled() &&
             pool->free_pages() < next_pages + 2U)) {
          const std::uint32_t target = actkv.streaming_eviction_target_pages(
              *pool, std::uint32_t(next_est), 2U);
          maybe_run_kv_accel_boundary(KvEvictionBoundary::PrefillChunk, target);
          ran_boundary = true;
        }
      }
    }
    if (!ran_boundary) {
      owner_.service_uma_warm_pressure_on_owner_thread(slot_, true);
      owner_.refresh_slot_kv_uma_accounting();
    }
  }

  void on_decode_settled(std::span<const std::uint32_t> newly_committed,
                         bool allow_sync_kv_boundary) {
    if (!newly_committed.empty()) {
      committed_tokens_.insert(committed_tokens_.end(), newly_committed.begin(),
                               newly_committed.end());
      if (should_index_prompt_lookup()) {
        owner_.pld_drafter_at(slot_).ingest(committed_tokens_);
      }
    }
    const bool no_gpu_in_flight =
        allow_sync_kv_boundary && !in_flight_ar_.has_value() &&
        !in_flight_prefill_.has_value() && !has_pending_commit();
    if (no_gpu_in_flight && kv_accel_eviction_due()) {
      maybe_run_kv_accel_boundary(KvEvictionBoundary::VerifyCommit);
    } else {
      if (no_gpu_in_flight) {
        owner_.service_uma_warm_pressure_on_owner_thread(slot_, true);
      }
      owner_.refresh_slot_kv_uma_accounting();
    }
  }

  void maybe_run_kv_accel_boundary(
      KvEvictionBoundary boundary,
      std::uint32_t target_max_active_pages = 0U) {
    if (!owner_.kv_accel_resolution.p1_actkv_enabled ||
        boundary == KvEvictionBoundary::DraftVerifyInProgress) {
      return;
    }
    if (slot_ >= owner_.slot_actkv_managers.size() ||
        owner_.slot_actkv_managers[slot_] == nullptr) {
      return;
    }
    auto *pool = program().kv_page_pool();
    if (pool == nullptr || pool->active_pages() == 0U) {
      return;
    }
    // Never mutate GPU kv_page_table while async GPU work is in flight.
    if (in_flight_ar_.has_value() || in_flight_prefill_.has_value() ||
        has_pending_commit()) {
      return;
    }

    if (boundary == KvEvictionBoundary::PrefillChunk ||
        boundary == KvEvictionBoundary::PrefillEnd) {
      apply_pinned_zone_to_pool(program().logical_rope_tokens());
    }

    auto &actkv = *owner_.slot_actkv_managers[slot_];
    const std::uint32_t budget_pages = actkv.max_budget_pages();
    const std::uint32_t hard_cap_pages =
        (owner_.kv_accel_resolution.resolved_budget_tokens +
          owner_.kv_accel_resolution.resolved_reserve_tokens + 63U) /
        64U;

    // Harvest pre-existing completed cold-page writes from PRIOR turns /
    // earlier PrefillChunk boundaries BEFORE any eviction in this call, so
    // pages evicted right now are never immediately harvested and re-recalled
    // in the same boundary call.
    if (owner_.has_pending_cold_page_writes(slot_)) {
      const bool wait_all_writes =
          (boundary == KvEvictionBoundary::PrefillEnd);
      owner_.harvest_cold_page_writes(slot_, wait_all_writes);
    }
    std::size_t pre_existing_cold_cnt = 0U;
    {
      std::scoped_lock lock(owner_.kv_accel_cold_mutex);
      pre_existing_cold_cnt = actkv.cold_page_count();
    }

    const bool is_prefill_chunk =
        (boundary == KvEvictionBoundary::PrefillChunk);
    const bool allow_evict =
        is_prefill_chunk || (boundary == KvEvictionBoundary::PrefillEnd) ||
        (pool->active_pages() > kv_accel_evict_ceiling_pages());
    const std::uint32_t trigger_cap =
        (target_max_active_pages > 0U) ? target_max_active_pages
                                       : actkv.effective_budget_pages(0U);
    const bool eviction_may_trigger =
        allow_evict && (pool->active_pages() > trigger_cap);

    const auto scores =
        program().read_and_reset_kv_page_scores(eviction_may_trigger);
    const bool any_score = std::any_of(
        scores.begin(), scores.end(),
        [](float s) { return std::isfinite(s) && s > 0.0F; });
    if (any_score) {
      actkv.observe_page_scores(scores, *pool);
    }

    const auto &adapter = program().kv_arch_adapter();
    const bool supports_cold_recall =
        adapter.allows_intra_session_cold_kv_recall();

    if (allow_evict) {
      const auto plan =
          actkv.plan_eviction(*pool, boundary, target_max_active_pages);
      if (plan.should_evict && !plan.evict_logical_pages.empty()) {
        struct PreparedEvictSummary {
          std::uint32_t old_lp = UINT32_MAX;
          std::uint32_t phys_slot = UINT32_MAX;
          std::uint32_t valid_tok = 64U;
          ColdKvPageSummary summary{};
          bool from_cache = false;
          bool ok = false;
        };
        std::vector<PreparedEvictSummary> prepared;
        if (supports_cold_recall) {
          const auto kv_rope_mode = effective_session_kv_rope_mode();
          const double yarn_factor = session_rope_scaling_.effective_factor;
          const auto n_evict_layers =
              static_cast<std::uint32_t>(adapter.evictable_layers().size());

          prepared.reserve(plan.evict_logical_pages.size());
          std::vector<std::uint32_t> uncached_phys_slots;
          std::vector<std::uint32_t> uncached_valid_toks;
          std::vector<std::size_t> uncached_item_indices;
          uncached_phys_slots.reserve(plan.evict_logical_pages.size());
          uncached_valid_toks.reserve(plan.evict_logical_pages.size());
          uncached_item_indices.reserve(plan.evict_logical_pages.size());

          for (const std::uint32_t lp : plan.evict_logical_pages) {
            try {
              const std::uint32_t phys = pool->physical_slot(lp);
              const auto &meta = pool->page_meta(lp);
              const std::uint32_t valid_tok =
                  meta.token_count ? meta.token_count : 64U;
              PreparedEvictSummary item{};
              item.old_lp = lp;
              item.phys_slot = phys;
              item.valid_tok = valid_tok;
              if (valid_tok == 64U) {
                std::scoped_lock lock(owner_.kv_accel_cold_mutex);
                if (const ColdKvPageSummary *cached =
                        actkv.find_cached_full_page_summary(
                            meta.original_rope_pos, kv_rope_mode, yarn_factor);
                    cached != nullptr) {
                  item.summary = *cached;
                  item.summary.action_span = meta.action_span;
                  item.summary.last_lrfu_score = meta.lrfu_score;
                  item.from_cache = true;
                  item.ok = true;
                }
              }
              const std::size_t item_idx = prepared.size();
              prepared.push_back(std::move(item));
              if (!prepared.back().from_cache) {
                uncached_phys_slots.push_back(phys);
                uncached_valid_toks.push_back(valid_tok);
                uncached_item_indices.push_back(item_idx);
              }
            } catch (...) {
            }
          }

          if (!uncached_phys_slots.empty()) {
            QwenForward::KvPageBatchOffloadSummaries batch_sums;
            try {
              batch_sums = program().extract_kv_pages_offload_summaries_gpu(
                  uncached_phys_slots, uncached_valid_toks);
            } catch (...) {
              batch_sums = {};
            }

            for (std::size_t b = 0; b < uncached_item_indices.size(); ++b) {
              auto &item = prepared[uncached_item_indices[b]];
              try {
                const auto &meta = pool->page_meta(item.old_lp);
                ColdKvPageSummary cold_sum;
                cold_sum.original_rope_pos = meta.original_rope_pos;
                cold_sum.token_count = item.valid_tok;
                cold_sum.action_span = meta.action_span;
                cold_sum.last_lrfu_score = meta.lrfu_score;
                cold_sum.rope_scaling_mode = kv_rope_mode;
                cold_sum.rope_yarn_factor = yarn_factor;
                cold_sum.layer_count = n_evict_layers;

                if (batch_sums.has_subband && batch_sums.layer_count > 0U &&
                    batch_sums.kv_heads > 0U) {
                  const std::size_t heads_per_page =
                      std::size_t(batch_sums.layer_count) *
                      std::size_t(batch_sums.kv_heads);
                  cold_sum.kv_heads = batch_sums.kv_heads;
                  cold_sum.subband_minmax_f16.reserve(heads_per_page * 16U);
                  const auto *s_ptr = batch_sums.subband_summaries.data() +
                                      b * heads_per_page;
                  for (std::size_t h = 0; h < heads_per_page; ++h) {
                    for (std::size_t sb = 0; sb < 8U; ++sb) {
                      cold_sum.subband_minmax_f16.push_back(
                          s_ptr[h].subband_min_f16[sb]);
                    }
                    for (std::size_t sb = 0; sb < 8U; ++sb) {
                      cold_sum.subband_minmax_f16.push_back(
                          s_ptr[h].subband_max_f16[sb]);
                    }
                  }
                } else {
                  auto summaries = program().extract_kv_page_summaries(
                      item.phys_slot, item.valid_tok, false);
                  cold_sum.kv_heads =
                      (cold_sum.layer_count > 0U && !summaries.empty())
                          ? static_cast<std::uint32_t>(summaries.size() /
                                                       cold_sum.layer_count)
                          : 0U;
                  cold_sum.subband_minmax_f16.reserve(summaries.size() * 16U);
                  for (const auto &s : summaries) {
                    for (std::size_t sb = 0; sb < 8U; ++sb) {
                      cold_sum.subband_minmax_f16.push_back(
                          s.subband_min_f16[sb]);
                    }
                    for (std::size_t sb = 0; sb < 8U; ++sb) {
                      cold_sum.subband_minmax_f16.push_back(
                          s.subband_max_f16[sb]);
                    }
                  }
                }

                if (batch_sums.has_perdim && batch_sums.head_dim > 0U) {
                  const std::size_t heads_per_page =
                      std::size_t(batch_sums.layer_count) *
                      std::size_t(batch_sums.kv_heads);
                  const std::size_t dims_per_page =
                      heads_per_page * std::size_t(batch_sums.head_dim);
                  cold_sum.perdim_head_dim = batch_sums.head_dim;
                  cold_sum.perdim_scales.assign(
                      batch_sums.perdim_scales.data() + b * heads_per_page,
                      batch_sums.perdim_scales.data() +
                          (b + 1U) * heads_per_page);
                  cold_sum.perdim_kmin_i8.assign(
                      batch_sums.perdim_kmin_i8.data() + b * dims_per_page,
                      batch_sums.perdim_kmin_i8.data() +
                          (b + 1U) * dims_per_page);
                  cold_sum.perdim_kmax_i8.assign(
                      batch_sums.perdim_kmax_i8.data() + b * dims_per_page,
                      batch_sums.perdim_kmax_i8.data() +
                          (b + 1U) * dims_per_page);
                } else {
                  (void)program().extract_kv_page_perdim_box_cpu(
                      item.phys_slot, item.valid_tok, cold_sum.perdim_head_dim,
                      cold_sum.perdim_scales, cold_sum.perdim_kmin_i8,
                      cold_sum.perdim_kmax_i8);
                }

                item.summary = std::move(cold_sum);
                item.ok = true;
              } catch (...) {
              }
            }
          }
        }

        const KvCompactionResult comp =
            supports_cold_recall
                ? pool->demote_active_pages_to_l1(
                      plan.keep_logical_pages,
                      owner_.kv_accel_resolution.resolved_sink_pages,
                      owner_.kv_accel_resolution.resolved_reserve_tokens)
                : pool->compact_active_pages(
                      plan.keep_logical_pages,
                      owner_.kv_accel_resolution.resolved_sink_pages,
                      owner_.kv_accel_resolution.resolved_reserve_tokens);

        if (supports_cold_recall && !comp.evicted_pages.empty()) {
          std::scoped_lock lock(owner_.kv_accel_cold_mutex);
          std::size_t cursor = 0U;
          for (const auto &ev : comp.evicted_pages) {
            while (cursor < prepared.size() &&
                   prepared[cursor].old_lp < ev.old_logical_page) {
              ++cursor;
            }
            if (cursor < prepared.size() &&
                prepared[cursor].old_lp == ev.old_logical_page &&
                prepared[cursor].ok) {
              auto cold_sum = std::move(prepared[cursor].summary);
              cold_sum.is_l1_parked = true;
              cold_sum.l1_physical_slot = ev.physical_slot;
              cold_sum.nvme_handle.reset();
              if (cold_sum.token_count == 64U && !prepared[cursor].from_cache) {
                actkv.cache_full_page_summary(cold_sum);
              }
              actkv.register_cold_page(std::move(cold_sum));
              ++cursor;
            }
          }
        }

        if (comp.evicted_page_count > 0U) {
          if (slot_ < owner_.slot_kv_active_ceiling_pages.size()) {
            owner_.slot_kv_active_ceiling_pages[slot_] = budget_pages;
          }
          if (has_vision_input_ && owner_.draft_at(slot_) != nullptr) {
          if (slot_ < owner_.slot_dflash_prefix.size())
            owner_.slot_dflash_prefix[slot_] = {};
          owner_.draft_at(slot_)->reset();
          if (slot_ == 0U && owner_.draft_v2 != nullptr)
            owner_.draft_v2->reset();
        }
        if (draft()) {
            draft()->align_after_target_kv_update(program().position(),
                                                  program().feature_epoch());
          }
          {
            std::scoped_lock lock(backend_.stats_mutex_);
            backend_.backend_stats_.kv_evicted_pages_total +=
                comp.evicted_page_count;
          }
        }
      }
      std::uint32_t needed_slack = 0U;
      if (boundary == KvEvictionBoundary::PrefillChunk) {
        if (offset_ < prompt_.size()) {
          const std::uint32_t uncontended_cap =
              effective_uncontended_prefill_cap();
          const std::size_t next_est = std::min<std::size_t>(
              prompt_.size() - offset_, std::size_t(uncontended_cap));
          needed_slack =
              pool->pages_needed_for_append(std::uint32_t(next_est)) + 2U;
        } else {
          needed_slack = 4U;
        }
      } else if (boundary == KvEvictionBoundary::PrefillEnd ||
                 boundary == KvEvictionBoundary::VerifyCommit) {
        needed_slack = pool->is_physical_decoupled() ? 2U : 1U;
      }
      owner_.service_uma_l1_pressure_on_owner_thread(
          slot_, /*no_gpu_in_flight=*/true, needed_slack);
      if (needed_slack > 0U && pool->free_pages() < needed_slack) {
        owner_.reclaim_peer_l1_pages_on_owner_thread(slot_, needed_slack);
      }
      owner_.refresh_slot_kv_uma_accounting(/*notify_arbiter=*/true);
    }

    // Quest cold-page recall runs ONLY at PrefillEnd across BOTH L1 (in-place
    // UMA zero-copy) and L2 (NVMe zero-copy read) using strictly pre-existing
    // cold pages from prior turns / earlier boundaries.
    if (owner_.kv_accel_resolution.p1_actkv_enabled && supports_cold_recall &&
        boundary == KvEvictionBoundary::PrefillEnd &&
        pre_existing_cold_cnt > 0U) {
      const std::uint32_t cur_pages = pool->active_pages();
      const std::uint32_t decode_margin =
          ((pool->active_kv_tokens() % 64U) == 0U && hard_cap_pages > cur_pages)
              ? 1U
              : 0U;
      const std::uint32_t recall_cap_pages =
          (hard_cap_pages > decode_margin) ? (hard_cap_pages - decode_margin)
                                           : hard_cap_pages;
      const std::uint32_t headroom =
          (recall_cap_pages > cur_pages) ? (recall_cap_pages - cur_pages) : 0U;
      const std::uint32_t max_recall = std::min<std::uint32_t>(
          headroom, owner_.kv_accel_config.kvmem_recall_top_pages);
      if (max_recall > 0U) {
        std::vector<ColdRecallCandidate> candidates;
        if (owner_.config.is_qwen4_exp &&
            !program().qsa_logical_page_scores().empty()) {
          std::scoped_lock lock(owner_.kv_accel_cold_mutex);
          candidates = actkv.screen_cold_pages_by_logical_scores(
              program().qsa_logical_page_scores(),
              program().logical_rope_tokens(), pool, max_recall);
        }
        TailQueryVectors tail_q;
        if (candidates.empty() &&
            program().read_last_tail_query_vectors(
                tail_q.layer_count, tail_q.query_heads, tail_q.kv_heads,
                tail_q.head_dim, tail_q.window_tokens, tail_q.q_f32)) {
          std::scoped_lock lock(owner_.kv_accel_cold_mutex);
          candidates = actkv.screen_cold_pages(
              tail_q, program().logical_rope_tokens(), pool, max_recall);
        }
        if (candidates.empty()) {
          const auto raw_q = program().read_last_query_subband_profiles();
          if (!raw_q.empty()) {
            std::vector<QuerySubbandHeadProfile> q_profiles;
            q_profiles.reserve(raw_q.size());
            for (const auto &arr : raw_q) {
              QuerySubbandHeadProfile qp{};
              for (std::size_t sb = 0; sb < 8U; ++sb) {
                qp.q_pos[sb] = arr[sb];
                qp.q_neg[sb] = arr[8U + sb];
              }
              q_profiles.push_back(qp);
            }
            std::scoped_lock lock(owner_.kv_accel_cold_mutex);
            candidates = actkv.screen_cold_pages(
                q_profiles, program().logical_rope_tokens(), pool, max_recall);
          }
        }

        if (!candidates.empty()) {
          std::vector<std::uint32_t> l1_positions;
          std::vector<std::pair<std::uint32_t, float>> l1_scores;
          std::vector<ColdRecallCandidate> l2_candidates;
          l1_positions.reserve(candidates.size());
          l1_scores.reserve(candidates.size());
          l2_candidates.reserve(candidates.size());

          for (const auto &cand : candidates) {
            if (cand.is_l1_parked) {
              if (pool->find_l1_parked_page(cand.original_rope_pos)
                      .has_value()) {
                l1_positions.push_back(cand.original_rope_pos);
                l1_scores.emplace_back(cand.original_rope_pos,
                                       cand.screen_score);
              } else {
                std::scoped_lock lock(owner_.kv_accel_cold_mutex);
                (void)actkv.remove_cold_page(cand.original_rope_pos);
              }
            } else if (cand.nvme_handle.valid()) {
              l2_candidates.push_back(cand);
            }
          }

          std::uint32_t promoted_l1 = 0U;
          if (!l1_positions.empty()) {
            try {
              promoted_l1 = pool->promote_l1_pages_to_l0(
                  l1_positions, owner_.kv_accel_resolution.resolved_sink_pages);
            } catch (...) {
              promoted_l1 = 0U;
            }
            if (promoted_l1 > 0U) {
              const auto active_metas = pool->active_page_meta();
              for (std::uint32_t lp = 0U; lp < active_metas.size(); ++lp) {
                for (const auto &[pos, sc] : l1_scores) {
                  if (active_metas[lp].original_rope_pos == pos) {
                    pool->set_page_lrfu_score(lp, sc);
                    break;
                  }
                }
              }
              {
                std::scoped_lock lock(owner_.kv_accel_cold_mutex);
                for (const std::uint32_t pos : l1_positions) {
                  if (!pool->find_l1_parked_page(pos).has_value()) {
                    (void)actkv.remove_cold_page(pos);
                  }
                }
                actkv.record_recalled_pages(promoted_l1);
              }
              std::scoped_lock lock(backend_.stats_mutex_);
              backend_.backend_stats_.kv_l1_recalled_pages_total += promoted_l1;
            }
          }

          std::uint32_t spliced_l2 = 0U;
          const std::uint64_t page_bytes = program().kv_page_all_layers_bytes();
          if (!l2_candidates.empty() && owner_.nvme_tier != nullptr &&
              owner_.nvme_tier->ready() && page_bytes > 0ULL) {
            std::vector<KvRecalledPage> recalled;
            std::vector<std::uint64_t> recalled_slot_ids;
            recalled.reserve(l2_candidates.size());
            recalled_slot_ids.reserve(l2_candidates.size());
            for (const auto &cand : l2_candidates) {
              if (pool->free_pages() <= 1U && pool->l1_parked_pages() > 0U) {
                (void)owner_.offload_slot_l1_pages_to_l2(slot_, 2U, false);
              }
              if (pool->free_pages() <= 1U) {
                break;
              }
              const auto phys_opt = pool->try_allocate_physical_page();
              if (!phys_opt.has_value()) {
                break;
              }
              bool write_ok = false;
              const bool read_ok =
                  (cand.nvme_handle.byte_size == page_bytes) &&
                  owner_.nvme_tier->read_page_block_zerocopy(
                      cand.nvme_handle,
                      [&](std::span<const std::byte> payload) {
                        program().write_kv_physical_page_all_layers(*phys_opt,
                                                                    payload);
                        write_ok = true;
                      },
                      effective_session_kv_rope_mode(),
                      session_rope_scaling_.effective_factor);
              if (!read_ok || !write_ok) {
                pool->release_page(*phys_opt);
                if (!read_ok) {
                  std::scoped_lock lock(owner_.kv_accel_cold_mutex);
                  (void)actkv.remove_cold_page_by_slot(cand.nvme_handle.slot_id);
                }
                continue;
              }
              KvPageMeta meta;
              meta.original_rope_pos = cand.original_rope_pos;
              meta.token_count = cand.token_count ? cand.token_count : 64U;
              meta.lrfu_score = cand.screen_score;
              meta.action_span = cand.action_span;
              meta.nvme_handle = cand.nvme_handle;
              meta.flags = kv_page_flag::kRecalledFromNvme;
              recalled.push_back(KvRecalledPage{
                  .physical_slot = *phys_opt,
                  .meta = meta,
                  .transfer_ownership = true,
              });
              recalled_slot_ids.push_back(cand.nvme_handle.slot_id);
            }
            if (!recalled.empty()) {
              try {
                spliced_l2 = pool->splice_recalled_pages(
                    recalled, owner_.kv_accel_resolution.resolved_sink_pages);
                {
                  std::scoped_lock lock(owner_.kv_accel_cold_mutex);
                  for (const auto sid : recalled_slot_ids) {
                    (void)actkv.remove_cold_page_by_slot(sid);
                  }
                  actkv.record_recalled_pages(spliced_l2);
                }
                std::scoped_lock lock(backend_.stats_mutex_);
                backend_.backend_stats_.kvmem_recalled_pages_total += spliced_l2;
              } catch (...) {
                for (const auto &rp : recalled) {
                  try {
                    pool->release_page(rp.physical_slot);
                  } catch (...) {
                  }
                }
                spliced_l2 = 0U;
              }
            }
          }

          if (promoted_l1 + spliced_l2 > 0U) {
            if (slot_ < owner_.slot_kv_active_ceiling_pages.size()) {
              const std::uint32_t hysteresis =
                  ((pool->active_kv_tokens() % 64U) == 0U) ? 1U : 0U;
              owner_.slot_kv_active_ceiling_pages[slot_] =
                  std::min<std::uint32_t>(
                      hard_cap_pages,
                      std::max<std::uint32_t>(budget_pages,
                                              pool->active_pages() + hysteresis));
            }
            if (has_vision_input_ && owner_.draft_at(slot_) != nullptr) {
          if (slot_ < owner_.slot_dflash_prefix.size())
            owner_.slot_dflash_prefix[slot_] = {};
          owner_.draft_at(slot_)->reset();
          if (slot_ == 0U && owner_.draft_v2 != nullptr)
            owner_.draft_v2->reset();
        }
        if (draft()) {
              draft()->align_after_target_kv_update(program().position(),
                                                    program().feature_epoch());
            }
            owner_.refresh_slot_kv_uma_accounting();
          }
        }
      }
    }

    if (boundary == KvEvictionBoundary::TurnBoundary &&
        owner_.has_pending_cold_page_writes(slot_)) {
      owner_.harvest_cold_page_writes(slot_, /*wait_all=*/true);
    }
  }

  ExecutionResult finish_task(ExecutionResult res) {
    if (res.kind == EventKind::finished) {
      drain_in_flight_commit();
      drain_in_flight_ar();
      drain_in_flight_prefill();
      maybe_run_kv_accel_boundary(KvEvictionBoundary::TurnBoundary);
      save_post_decode_prefix();
    }
    return res;
  }

  [[nodiscard]] bool batchable() const {
    if (!owner_.slot_batch_enabled)
      return false;
    if (request_.return_logprobs)
      return false;
    if (owner_.config.is_qwen4_exp && qwen4_packed_batch_disabled())
      return false;
    if (is_hard_aborted() || is_soft_stopped() ||
        in_flight_ar_.has_value() || in_flight_prefill_.has_value() ||
        in_flight_mtp_prime_.has_value())
      return false;
    if (offset_ < prompt_.size()) {
      if (use_verify_parity_t1() && prompt_.size() - offset_ == 1U)
        return false;
      if (controls_ && controls_->needs_intervention_within(1U))
        return false;
      if (next_mid_checkpoint_target(offset_).has_value())
        return false;
      const std::size_t max_tail = std::min<std::size_t>(
          owner_.config.is_qwen4_exp ? 1U : (owner_.shared_head ? 8U : 64U),
          program().memory_plan().workspace_rows);
      return prompt_.size() - offset_ <= max_tail;
    }
    if (mtp_active()) {
      if (controls_ &&
          controls_->needs_intervention_within(owner_.slot_mtp_draft_tokens + 1U))
        return false;
      if (!use_verify_parity_t1()) {
        if (const auto *mc = owner_.mtp_controller_at(slot_);
            mc && mc->should_exit())
          return false;
      }
      return produced_ > 0;
    }
    if (draft()) {
      if (controls_ &&
          controls_->needs_intervention_within(
              backend_.options_.speculative.draft_tokens + 1U))
        return false;
      return produced_ > 0;
    }
    if (use_verify_parity_t1())
      return false;
    if (controls_ && controls_->needs_intervention_within(2U))
      return false;
    return true;
  }

  [[nodiscard]] bool is_spec_verify_ready() const {
    return !is_hard_aborted() && !is_soft_stopped() &&
           offset_ >= prompt_.size() && draft() != nullptr && produced_ > 0;
  }

  [[nodiscard]] SpecSlotQuery make_spec_query() const {
    const auto remaining = std::uint32_t(request_.max_new_tokens) - produced_;
    const auto available =
        std::uint32_t(backend_.options_.max_context) - program().position();
    if (!available)
      throw std::out_of_range("DFlash target context exhausted");
    const auto raw_max_k =
        std::min({backend_.options_.speculative.draft_tokens, remaining - 1,
                  available - 1});
    const auto max_k =
        (controls_ && controls_->needs_intervention_within(raw_max_k + 1U))
            ? std::min<std::uint32_t>(raw_max_k, 7U)
            : raw_max_k;
    return SpecSlotQuery{
        .slot = slot_,
        .max_k = max_k,
        .context_tokens = program().position(),
        .temperature = sampling_.temperature,
    };
  }

  std::optional<ExecutionResult>
  prepare_batch_row(bool *out_wants_dflash_draft = nullptr,
                    bool *out_wants_mtp_draft = nullptr,
                    std::optional<SpecSlotDecision> assigned_spec = std::nullopt,
                    std::uint32_t batch_slots_hint = 1U,
                    std::uint32_t mtp_slots_hint = 1U,
                    std::optional<std::uint32_t> assigned_mtp_k = std::nullopt,
                    bool heterogeneous_mtp = false) {
    if (out_wants_dflash_draft)
      *out_wants_dflash_draft = false;
    if (out_wants_mtp_draft)
      *out_wants_mtp_draft = false;
    if (is_hard_aborted())
      return ExecutionResult{.kind = EventKind::aborted,
                             .finish_reason = "cancelled"};
    if (is_soft_stopped())
      return handle_soft_stop();
    pending_input_.clear();
    pending_mtp_probe_ = false;
    pending_forced_draft_skip_ = false;
    pending_mtp_heterogeneous_ = heterogeneous_mtp;
    pending_prefill_ = offset_ < prompt_.size();
    pending_was_first_chunk_ = pending_prefill_ && (offset_ == 0);
    if (!pending_prefill_)
      resolve_anchor_if_needed();
    pending_mtp_verify_ = !pending_prefill_ && mtp_active();
    if (pending_mtp_verify_) {
      auto *ctrl = mtp_controller();
      if (!use_verify_parity_t1() && ctrl && ctrl->should_exit()) {
        mtp_exited_ = true;
        last_mtp_round_committed_.clear();
        deferred_pld_tokens_.clear();
        deferred_pld_trunk_bytes_.clear();
        note_fallback("mtp_adaptive_exit");
        pending_mtp_verify_ = false;
        pending_verify_ = (draft() != nullptr);
        step_.token = anchor_;
        if (!pending_verify_) {
          pending_input_.push_back(anchor_);
          return std::nullopt;
        }
      }
    }
    pending_verify_ = !pending_prefill_ && (draft() != nullptr || mtp_active());
    if (pending_prefill_) {
      const auto count = prompt_.size() - offset_;
      if (count > 64)
        throw std::logic_error("P10 large prefill not batchable");
      pending_input_.insert(pending_input_.end(), prompt_.begin() + offset_,
                            prompt_.end());
    } else if (!pending_verify_) {
      const auto token = std::int32_t(step_.token);
      if (!publish_token(token)) {
        if (produced_ == 0U) {
          flush_pending_post_ttft_prefix_save();
        }
        return finish_task(ExecutionResult{.finish_reason = "stop"});
      }
      ++produced_;
      if (produced_ == std::uint32_t(request_.max_new_tokens)) {
        if (produced_ == 1U) {
          flush_pending_post_ttft_prefix_save();
        }
        publisher_.finish();
        return finish_task(ExecutionResult{});
      }
      if (produced_ == 1U) {
        flush_pending_post_ttft_prefix_save();
      }
      pending_input_.push_back(std::uint32_t(token));
    }
    if (pending_mtp_verify_) {
      flush_deferred_pld_to_mtp();
      const auto remaining = std::uint32_t(request_.max_new_tokens) - produced_;
      const auto available =
          std::uint32_t(backend_.options_.max_context) - program().position();
      if (!available)
        throw std::out_of_range("MTP target context exhausted");
      const std::uint32_t max_allowed_k = std::min(
          {owner_.slot_mtp_draft_tokens, remaining - 1U, available - 1U});
      auto *ctrl = mtp_controller();
      const bool det_spec = use_verify_parity_t1();
      const bool was_probing =
          !det_spec && ctrl &&
          ctrl->is_probing(batch_slots_hint, heterogeneous_mtp);
      pending_max_k_ = max_allowed_k;
      if (det_spec) {
        pending_k_ = max_allowed_k;
      } else if (assigned_mtp_k.has_value()) {
        pending_k_ = std::min(*assigned_mtp_k, max_allowed_k);
      } else {
        pending_k_ = ctrl ? ctrl->select_depth(max_allowed_k, batch_slots_hint,
                                               heterogeneous_mtp)
                          : max_allowed_k;
        if (owner_.config.is_qwen4_exp && mtp_slots_hint >= 2U &&
            !(ctrl && ctrl->fixed_depth())) {
          pending_k_ = std::min<std::uint32_t>(
              pending_k_, detail::qwen4_symmetric_max_k(mtp_slots_hint));
        }
      }
      pending_mtp_probe_ =
          (pending_k_ == 0U && max_allowed_k > 0U && was_probing);
      if (pending_k_ == 0U && max_allowed_k > 0U) {
        std::scoped_lock lock(backend_.stats_mutex_);
        if (pending_mtp_probe_) {
          ++backend_.backend_stats_.spec_search_probe_rounds;
        } else {
          note_fallback("adaptive_gate");
          ++backend_.backend_stats_.spec_search_gated_rounds;
        }
      }
      pending_cost_ = std::make_unique<RoundCostRecorder>(
          backend_.backend_stats_, backend_.stats_mutex_, pending_k_);
      pending_proposal_ = {};
      if (pending_k_ > 0U) {
        if (out_wants_mtp_draft) {
          *out_wants_mtp_draft = true;
          return std::nullopt;
        }
        const bool tokens_only =
            owner_.sampling_contract == SamplingContract::PositionCoupledV1 &&
            verifier() != nullptr;
        pending_proposal_ =
            pending_cost_->measure(RoundCostRecorder::draft, [&] {
              return mtp()->propose(mtp_committed_tokens_, program().position(),
                                    pending_k_, sampling_, true, tokens_only);
            });
      } else if (available >= 1U &&
                 (remaining > 1U ||
                  (owner_.rolling_prefix_cache && owner_.prefix_cache.enabled()))) {
        pending_proposal_.submission =
            pending_cost_->measure(RoundCostRecorder::draft, [&] {
              return mtp()->fold_committed_only(mtp_committed_tokens_, true);
            });
      }
      pending_input_.push_back(anchor_);
      pending_input_.insert(pending_input_.end(),
                            pending_proposal_.selection.tokens.begin(),
                            pending_proposal_.selection.tokens.end());
    } else if (pending_verify_) {
      const auto query = make_spec_query();
      // [MODEL:Qwen4-35B-A3B] Stage 5B (WI-D4): Skip DFlash2 draft on deterministic
      // grammar / ThinkingBudget forced chains when cost-aware gate approves
      // (length >= 2, clamped to 7 for sampler).
      std::vector<std::uint32_t> forced_chain;
      bool grammar_forced_queried = false;
      bool is_thinking_forced = false;
      if (!q4_s10_grammar_skip_draft_disabled() &&
          owner_.sampling_contract == SamplingContract::PositionCoupledV1 &&
          controls_.has_value() && query.max_k >= 2U) {
        is_thinking_forced = controls_->forced_token().has_value();
        if (is_thinking_forced || controls_->is_grammar_active()) {
          grammar_forced_queried = !is_thinking_forced;
          controls_->collect_forced_chain(
              std::min<std::uint32_t>(query.max_k, 7U),
              std::uint32_t(owner_.config.vocab_size), forced_chain);
        }
      }
      if (forced_chain.size() >= 2U &&
          owner_.spec_controller.should_skip_draft_for_forced_chain(
              query, static_cast<std::uint32_t>(forced_chain.size()),
              is_thinking_forced)) {
        pending_forced_draft_skip_ = true;
        pending_max_k_ = query.max_k;
        pending_k_ = static_cast<std::uint32_t>(forced_chain.size());
        pending_cost_ = std::make_unique<RoundCostRecorder>(
            backend_.backend_stats_, backend_.stats_mutex_, pending_k_);
        pending_proposal_ = {};
        pending_proposal_.selection.tokens.reserve(forced_chain.size());
        pending_proposal_.selection.steps.reserve(forced_chain.size());
        for (const auto ft : forced_chain) {
          pending_proposal_.selection.tokens.push_back(std::int32_t(ft));
          pending_proposal_.selection.steps.push_back(
              SelectorStep{.token = std::int32_t(ft)});
        }
        {
          std::scoped_lock lock(backend_.stats_mutex_);
          ++backend_.backend_stats_.spec_forced_draft_skip_rounds;
          backend_.backend_stats_.spec_forced_draft_skip_tokens += pending_k_;
        }
        pending_input_.push_back(anchor_);
        pending_input_.insert(pending_input_.end(),
                              pending_proposal_.selection.tokens.begin(),
                              pending_proposal_.selection.tokens.end());
        return std::nullopt;
      }
      const SpecSlotDecision decision =
          use_verify_parity_t1()
              ? SpecSlotDecision{.k = query.max_k}
              : (assigned_spec.has_value()
                     ? *assigned_spec
                     : owner_.spec_controller.select_single_depth(query));
      pending_max_k_ = query.max_k;
      pending_k_ = decision.k;
      if (decision.gated && pending_k_ == 0)
        note_fallback("adaptive_gate");
      if (decision.gated || decision.probe) {
        std::scoped_lock lock(backend_.stats_mutex_);
        if (decision.gated)
          ++backend_.backend_stats_.spec_search_gated_rounds;
        if (decision.probe)
          ++backend_.backend_stats_.spec_search_probe_rounds;
      }
      pending_cost_ = std::make_unique<RoundCostRecorder>(
          backend_.backend_stats_, backend_.stats_mutex_, pending_k_);
      pending_proposal_ = {};
      if (pending_k_) {
        prepare_draft_target();
        if (out_wants_dflash_draft) {
          *out_wants_dflash_draft = true;
          return std::nullopt;
        }
        const bool cpu_sel = false;
        const bool tokens_only = dflash_tokens_only();
        pending_proposal_ =
            pending_cost_->measure(RoundCostRecorder::draft, [&] {
              return invoke_draft_propose(
                  *draft(), anchor_, program().position(), pending_k_,
                  draft_coupling_key(), true, false, cpu_sel, tokens_only,
                  dflash_vocab_tier());
            });
      }
      inject_forced_draft_tokens(pending_proposal_, forced_chain,
                                 grammar_forced_queried);
      pending_input_.push_back(anchor_);
      pending_input_.insert(pending_input_.end(),
                            pending_proposal_.selection.tokens.begin(),
                            pending_proposal_.selection.tokens.end());
    }
    return std::nullopt;
  }

  void inject_forced_draft_tokens(
      DFlash2DraftResult &proposal,
      std::span<const std::uint32_t> precollected_grammar_forced = {},
      bool grammar_already_queried = false) const {
    static const bool disabled = []() noexcept {
      const char *v = std::getenv("OMLX_M5_DISABLE_Q27B_S9_FORCED_DRAFT");
      return v != nullptr && std::string_view(v) == "1";
    }();
    if (!controls_ || proposal.selection.tokens.empty()) {
      return;
    }
    bool thinking_forced = false;
    if (!disabled &&
        controls_->needs_intervention_within(
            proposal.selection.tokens.size() + 1U)) {
      auto trial = *controls_;
      for (std::size_t i = 0; i < proposal.selection.tokens.size(); ++i) {
        if (const auto forced = trial.forced_token()) {
          thinking_forced = true;
          proposal.selection.tokens[i] = *forced;
          if (i < proposal.selection.steps.size()) {
            proposal.selection.steps[i].token = std::int32_t(*forced);
            if (!proposal.selection.steps[i].candidate_ids.empty()) {
              proposal.selection.steps[i].candidate_ids = {
                  std::int32_t(*forced)};
              proposal.selection.steps[i].probabilities = {1.0F};
            }
          }
          trial.accept(std::int32_t(*forced));
        } else {
          trial.accept(std::int32_t(proposal.selection.tokens[i]));
        }
      }
    }
    // [MODEL:Qwen4-35B-A3B] Stage 5B (WI-D4): Inject deterministic grammar
    // forced-token prefix on non-skip rounds (e.g., m == 1 or below skip gate).
    if (!thinking_forced && !q4_s10_grammar_skip_draft_disabled() &&
        owner_.sampling_contract == SamplingContract::PositionCoupledV1 &&
        controls_->is_grammar_active() && !controls_->is_grammar_terminated()) {
      std::vector<std::uint32_t> gforced;
      std::span<const std::uint32_t> src = precollected_grammar_forced;
      if (!grammar_already_queried) {
        controls_->collect_forced_chain(
            proposal.selection.tokens.size(),
            std::uint32_t(owner_.config.vocab_size), gforced);
        src = gforced;
      }
      const std::size_t n =
          std::min(src.size(), proposal.selection.tokens.size());
      for (std::size_t i = 0U; i < n; ++i) {
        const auto ft = src[i];
        proposal.selection.tokens[i] = ft;
        if (i < proposal.selection.steps.size()) {
          proposal.selection.steps[i].token = std::int32_t(ft);
          if (!proposal.selection.steps[i].candidate_ids.empty()) {
            proposal.selection.steps[i].candidate_ids = {std::int32_t(ft)};
            proposal.selection.steps[i].probabilities = {1.0F};
          }
        }
      }
    }
  }

  void apply_draft_result(DFlash2DraftResult &&proposal) {
    pending_proposal_ = std::move(proposal);
    inject_forced_draft_tokens(pending_proposal_);
    pending_input_.push_back(anchor_);
    pending_input_.insert(pending_input_.end(),
                          pending_proposal_.selection.tokens.begin(),
                          pending_proposal_.selection.tokens.end());
  }

  void finish_deferred_draft(DFlashPreparedProposal &&prep, bool batched,
                             MetalSubmission batched_sub) {
    auto res = pending_cost_->measure(RoundCostRecorder::draft, [&] {
      return draft()->finish_propose(std::move(prep), batched, batched_sub);
    });
    apply_draft_result(std::move(res));
  }

  void finish_deferred_mtp_draft(MtpPreparedProposal &&prep, bool batched,
                                 MetalSubmission batched_sub) {
    auto res = pending_cost_->measure(RoundCostRecorder::draft, [&] {
      return mtp()->finish_propose(std::move(prep), batched, batched_sub);
    });
    apply_draft_result(std::move(res));
  }

  QwenPreparedStep prepare_gpu_batch() {
    return with_page_pressure([&] {
      return program().prepare_batch(pending_input_, sampling_, pending_verify_);
    });
  }

  void complete_batch_ar_result(QwenForwardResult &&res) {
    step_ = std::move(res);
    if (pending_prefill_) {
      offset_ += pending_input_.size();
      on_prefill_chunk(pending_input_, offset_ == prompt_.size(),
                       /*save_final_prefix=*/false);
    } else {
      record_ar_step();
      on_decode_settled(pending_input_, /*allow_sync_kv_boundary=*/true);
    }
    std::scoped_lock lock(backend_.stats_mutex_);
    auto &stats = backend_.backend_stats_;
    ++stats.ar_steps;
    stats.actual_t = stats.actual_m = step_.tokens;
    stats.actual_k = 0;
    stats.ar_layer_calls += step_.executed_layers;
    stats.short_matrix_calls += step_.short_matrix_calls;
    stats.short_lane_calls += step_.short_lane_calls;
    stats.ar_host_read_bytes += step_.host_read_bytes;
    ++stats.batched_ar_steps;
  }

  void complete_batch_ar(QwenPreparedStep &&prepared, std::uint32_t sampled) {
    complete_batch_ar_result(program().finish_batch(std::move(prepared), sampled));
  }

  struct PreparedCommit {
    VerificationResult verified;
    std::size_t count = 0;
    MetalIcbProfile *icb = nullptr;
    double verify_gpu_ms = 0.0;
    double selector_gpu_ms = 0.0;
    bool selector_timed = false;
    bool can_async = false;
    bool is_mt4_compact = false;
  };

  std::optional<ExecutionResult>
  record_batch_verify_result(QwenForwardResult &&res,
                             double verify_gpu_share_ms, bool packed,
                             std::size_t batch_size) {
    step_ = std::move(res);
    record_spec_step(pending_k_, pending_mtp_probe_ ? 0U : pending_max_k_);
    if (pending_k_ > 0U && batch_size >= 2U) {
      if (packed)
        ++request_stats_.packed_verify_rounds;
      else
        ++request_stats_.grouped_verify_rounds;
    }
    {
      std::scoped_lock lock(backend_.stats_mutex_);
      auto &stats = backend_.backend_stats_;
      ++stats.spec_rounds;
      if (!pending_mtp_verify_ && !pending_forced_draft_skip_ &&
          draft() != nullptr) {
        if (is_using_v2_draft()) {
          ++stats.spec_draft_v2_rounds;
        } else {
          ++stats.spec_draft_v1_rounds;
        }
      }
      ++stats.spec_target_verify_calls;
      ++stats.batched_verify_rounds;
      stats.spec_proposal_tokens += pending_k_;
      stats.short_matrix_calls +=
          pending_proposal_.short_matrix_calls + step_.short_matrix_calls;
      stats.short_lane_calls +=
          pending_proposal_.short_lane_calls + step_.short_lane_calls;
      stats.spec_context_rows_projected +=
          pending_proposal_.context_rows_projected;
      stats.spec_context_rows_reused += pending_proposal_.context_rows_reused;
      stats.spec_context_rows_launched +=
          pending_proposal_.context_rows_launched;
      stats.spec_host_read_bytes +=
          step_.host_read_bytes + pending_proposal_.host_read_bytes;
      stats.spec_draft_gpu_ms += pending_proposal_.submission.timing.gpu_ms;
      stats.spec_verify_gpu_ms += verify_gpu_share_ms;
      stats.actual_t = stats.actual_m = std::uint32_t(pending_input_.size());
      stats.actual_k = pending_k_;
    }
    if (is_hard_aborted()) {
      program().abort_verify();
      return ExecutionResult{.kind = EventKind::aborted,
                             .finish_reason = "cancelled"};
    }
    if (is_soft_stopped()) {
      program().abort_verify();
      return handle_soft_stop();
    }
    return std::nullopt;
  }

  std::optional<ExecutionResult>
  finish_batch_select_and_prepare_commit(
      std::optional<TargetGpuPreparedSelect> &&sel_prep, bool sel_batched,
      MetalSubmission sel_batched_sub, double verify_gpu_share_ms,
      PreparedCommit &out_commit) {
    out_commit.verify_gpu_ms = verify_gpu_share_ms;
    const auto sample_begin = RoundCostRecorder::Clock::now();
    VerificationResult verified;
    bool selector_timed = (verifier() == nullptr);
    double selector_gpu_ms = 0.0;
    try {
      if (verifier()) {
        TargetGpuVerifyDecision selected =
            sel_prep.has_value()
                ? (sel_prep->conc_mt4
                       ? verifier()->finish_prepared_select_conc_microtree4(
                             std::move(*sel_prep), sel_batched,
                             std::move(sel_batched_sub))
                       : verifier()->finish_prepared_select(
                             std::move(*sel_prep), sel_batched,
                             std::move(sel_batched_sub),
                             pending_proposal_.selection.steps, &sampling_))
                : verifier()->select(pending_proposal_.selection.steps,
                                     sampling_, program().position());
        const bool non_contig_path =
            std::any_of(selected.accepted_path.begin(),
                        selected.accepted_path.end(),
                        [idx = std::uint32_t(0)](std::uint32_t r) mutable {
                          return r != idx++;
                        });
        if (non_contig_path && !selected.accepted_path.empty()) {
          out_commit.is_mt4_compact = true;
          out_commit.verify_gpu_ms = verify_gpu_share_ms;
          // Store batch slot index inside sel_prep->q4_write_slot; read from
          // selected via verifier() or stash before move.
        }
        verified = std::move(selected.verification);
        selector_gpu_ms = selected.submission.timing.gpu_ms;
        selector_timed = selector_gpu_ms > 0.0;
        std::scoped_lock lock(backend_.stats_mutex_);
        backend_.backend_stats_.spec_host_read_bytes += selected.host_read_bytes;
        backend_.backend_stats_.spec_verify_selector_gpu_ms += selector_gpu_ms;
      } else {
        verified = verify_cpu_fallback(pending_proposal_.selection.steps,
                                       pending_input_.size());
      }
    } catch (...) {
      program().abort_verify();
      throw;
    }
    if (!sel_batched) {
      pending_cost_->add_select(RoundCostRecorder::milliseconds(sample_begin));
    }
    const auto count = publisher_.preview_count(verified.licensed_outputs);
    if (is_hard_aborted()) {
      program().abort_verify();
      return ExecutionResult{.kind = EventKind::aborted,
                             .finish_reason = "cancelled"};
    }
    if (is_soft_stopped()) {
      program().abort_verify();
      return handle_soft_stop();
    }
    const std::uint32_t mt4_slot_idx =
        (sel_prep.has_value() && sel_prep->conc_mt4) ? sel_prep->q4_write_slot
                                                     : 0U;
    out_commit.icb = pending_cost_->measure(RoundCostRecorder::replay, [&] {
      return out_commit.is_mt4_compact
                 ? program().prepare_commit_microtree4_slot(
                       std::uint32_t(count), mt4_slot_idx)
                 : program().prepare_commit_prefix(std::uint32_t(count));
    });
    const bool terminal_round =
        (count < verified.licensed_outputs.size()) ||
        (produced_ + count >= std::uint32_t(request_.max_new_tokens));
    const bool need_kv_evict_sync =
        owner_.kv_accel_resolution.p1_actkv_enabled &&
        program().kv_page_pool() != nullptr &&
        program().kv_page_pool()->active_kv_tokens() + std::uint32_t(count) >
            owner_.kv_accel_resolution.resolved_budget_tokens;
    const bool single_model_arb =
        owner_.gpu_arbiter == nullptr ||
        owner_.gpu_arbiter->registered_model_count() <= 1U;
    out_commit.can_async = single_model_arb && !terminal_round &&
                           !need_kv_evict_sync && (out_commit.icb != nullptr);
    out_commit.count = count;
    out_commit.selector_gpu_ms = selector_gpu_ms;
    out_commit.selector_timed = selector_timed;
    out_commit.verified = std::move(verified);
    return std::nullopt;
  }

  std::optional<ExecutionResult>
  finish_batch_verify_commit(PreparedCommit &&pc, bool batched_executed,
                             double batched_gpu_ms,
                             std::uint32_t batch_total_m,
                             std::uint32_t batch_slots = 1U,
                             std::optional<MetalPendingSubmission> async_pending =
                                 std::nullopt) {
    const auto count = pc.count;
    const bool async_committed = async_pending.has_value();
    const double slot_scale = double(std::max<std::uint32_t>(1U, batch_slots));
    auto commit = pending_cost_->measure(RoundCostRecorder::replay, [&] {
      return pc.is_mt4_compact
                 ? program().finish_commit_microtree4_slot(
                       std::uint32_t(count), batched_executed || async_committed)
                 : program().finish_commit_prefix(
                       std::uint32_t(count), batched_executed || async_committed);
    });
    if (pending_mtp_verify_) {
      if (count > 0) {
        // Packed verification leaves each slot's trunk rows in its own buffer.
        // Replaying the commit ICBs together does not change those rows.
        last_mtp_round_committed_.assign(
            pending_input_.begin(),
            pending_input_.begin() + std::ptrdiff_t(count));
      } else {
        last_mtp_round_committed_.clear();
      }
    }
    const bool other_timed =
        pc.verify_gpu_ms > 0.0 && pc.selector_timed &&
        (!pending_k_ || pending_forced_draft_skip_ ||
         pending_proposal_.submission.timing.gpu_ms > 0.0);
    double commit_est_gpu_ms = 0.0;
    if (async_committed) {
      in_flight_commit_ = InFlightCommit{
          .pending = std::move(*async_pending),
          .other_phases_gpu_timed = other_timed};
      commit_est_gpu_ms = last_commit_gpu_ms_;
    } else {
      if (batched_executed) {
        commit.timing.gpu_ms = batched_gpu_ms;
      }
      if (commit.timing.gpu_ms > 0.0) {
        last_commit_gpu_ms_ = commit.timing.gpu_ms;
      }
      commit_est_gpu_ms = commit.timing.gpu_ms;
    }
    pending_cost_->mark_committed(std::uint32_t(count));
    record_dflash_commit(pending_proposal_, pc.verified, count, batch_total_m,
                         async_committed, *pending_cost_);
    {
      std::scoped_lock lock(backend_.stats_mutex_);
      auto &stats = backend_.backend_stats_;
      ++stats.spec_replay_calls;
      if (!async_committed && other_timed &&
          (count == 0 || commit.timing.gpu_ms > 0.0))
        ++stats.spec_gpu_timed_rounds;
      const std::size_t acc_n =
          std::min(count, std::size_t(pc.verified.accepted_proposals));
      stats.spec_accepted_tokens += acc_n;
      ++stats.spec_accept_hist[std::min<std::size_t>(
          acc_n, stats.spec_accept_hist.size() - 1U)];
      if (!async_committed)
        stats.spec_commit_gpu_ms += commit.timing.gpu_ms;
    }
    on_decode_settled(std::span<const std::uint32_t>(pending_input_).first(count),
                      /*allow_sync_kv_boundary=*/!async_committed);
    const bool unclipped =
        (count == pc.verified.licensed_outputs.size()) &&
        (produced_ + count < std::uint32_t(request_.max_new_tokens));
    if (pending_mtp_verify_) {
      if (auto *ctrl = mtp_controller()) {
        const double cycle_gpu_ms = pending_proposal_.submission.timing.gpu_ms +
                                    pc.verify_gpu_ms + pc.selector_gpu_ms +
                                    commit_est_gpu_ms;
        const double cycle_wall_ms =
            pending_cost_->phase_ms(RoundCostRecorder::draft) +
            pending_cost_->phase_ms(RoundCostRecorder::verify) +
            pending_cost_->phase_ms(RoundCostRecorder::sampling) +
            pending_cost_->phase_ms(RoundCostRecorder::replay);
        ctrl->observe(pending_k_, std::uint32_t(pc.verified.accepted_proposals),
                      cycle_gpu_ms > 0.0 ? cycle_gpu_ms : cycle_wall_ms,
                      unclipped, batch_slots, pending_mtp_heterogeneous_);
      }
    } else if (!pending_forced_draft_skip_) {
      // [MODEL:Qwen3.8-Flash-Next] Align packed DFlash2 draft slot slope (0.15) with SpecController.
      const double draft_slope =
          (is_qwen38_flash_next() && draft() != nullptr) ? 0.15 : 0.35;
      const double draft_scale =
          slot_scale / (1.0 + draft_slope * (slot_scale - 1.0));
      const double commit_scale =
          slot_scale / (1.0 + 0.15 * (slot_scale - 1.0));
      owner_.spec_controller.observe_round(
          slot_, pending_k_, std::uint32_t(pc.verified.accepted_proposals),
          unclipped,
          pending_cost_->phase_ms(RoundCostRecorder::draft) * draft_scale,
          pending_cost_->phase_ms(RoundCostRecorder::verify) * slot_scale,
          (pending_cost_->phase_ms(RoundCostRecorder::sampling) +
           pending_cost_->phase_ms(RoundCostRecorder::replay)) *
              commit_scale,
          batch_total_m, pending_proposal_.context_rows_projected > 16U,
          batch_slots);
    }

    if (is_hard_aborted()) {
      drain_in_flight_commit();
      return ExecutionResult{.kind = EventKind::aborted,
                             .finish_reason = "cancelled"};
    }
    if (is_soft_stopped())
      return handle_soft_stop();
    const bool stopped = pending_cost_->measure(RoundCostRecorder::publish, [&] {
      for (std::size_t i = 0; i < count; ++i)
        if (!publish_token(pc.verified.licensed_outputs[i]))
          return true;
      if (produced_ + count == std::uint32_t(request_.max_new_tokens))
        publisher_.finish();
      return false;
    });
    pending_cost_->finish(std::uint32_t(count));
    pending_cost_.reset();
    if (stopped)
      return finish_task(ExecutionResult{.finish_reason = "stop"});
    produced_ += std::uint32_t(count);
    anchor_ = std::uint32_t(pc.verified.licensed_outputs.at(count - 1));
    if (pending_mtp_verify_) {
      mtp_committed_tokens_.clear();
      mtp_committed_tokens_.reserve(count);
      for (std::size_t i = 0; i < count; ++i) {
        mtp_committed_tokens_.push_back(
            std::uint32_t(pc.verified.licensed_outputs[i]));
      }
    }
    if (produced_ == std::uint32_t(request_.max_new_tokens)) {
      publisher_.finish();
      return finish_task(ExecutionResult{});
    }
    return std::nullopt;
  }

  std::optional<ExecutionResult> advance_contended(std::size_t contended_cap,
                                                   bool had_active_decodes) {
    const bool was_prefill = offset_ < prompt_.size();
    auto result = advance_contended_step(contended_cap, had_active_decodes);
    if (!result && was_prefill)
      return maybe_publish_warm_anchor(had_active_decodes, "single");
    return result;
  }

  std::optional<ExecutionResult>
  maybe_publish_warm_anchor(bool had_active_decodes, const char *source) {
    if (!owner_.publish_warm_anchor || !draft() ||
        owner_.kv_accel_resolution.effective_mode != KvAccelMode::off ||
        request_.stream_role != SessionStreamRole::MainInteractive ||
        request_.max_new_tokens <= 1 || produced_ != 0 ||
        offset_ != prompt_.size() || matched_tokens_ == 0 ||
        prompt_.size() - matched_tokens_ >= 1024U ||
        in_flight_prefill_ || in_flight_mtp_prime_) {
      return std::nullopt;
    }
    // The tail's sampling and checkpoint have finished and its GPU lease
    // has been released. Publish before submitting a peer's next prefill.
    if (trace_native_requests())
      std::fprintf(stderr, "miv warm_anchor_publish slot=%zu prompt=%zu source=%s\n",
                   slot_, prompt_.size(), source);
    return advance_contended_step(0U, had_active_decodes);
  }

  std::optional<ExecutionResult>
  advance_contended_step(std::size_t contended_cap, bool had_active_decodes) {
    if (is_hard_aborted()) {
      drain_in_flight_prefill();
      drain_in_flight_ar();
      drain_in_flight_commit();
      sync_inflight_producer_registry();
      if (offset_ < prompt_.size() ||
          (prefix_detail::q4_s10_junction_pin_enabled() &&
           offset_ == prompt_.size() && produced_ == 0U)) {
        maybe_save_aborted_prefill_anchor();
      }
      return ExecutionResult{.kind = EventKind::aborted,
                             .finish_reason = "cancelled"};
    }
    if (is_soft_stopped()) {
      sync_inflight_producer_registry();
      return handle_soft_stop();
    }
    {
      // Completed archives own leases, but their release changes no prefix
      // index entries. Keep it serialized with payload reclaim.
      std::scoped_lock payload_lock(owner_.prefix_payload_mutex);
      owner_.prefix_cache.drain_completed_archives();
    }
    if (has_pending_commit() && offset_ < prompt_.size()) {
      flush_in_flight_commit();
    }
    if (offset_ < prompt_.size()) {
      if (auto emergency = check_uma_emergency_abort(/*in_prefill=*/true)) {
        return emergency;
      }
      const bool uma_pressure_active =
          owner_.uma_arbiter != nullptr &&
          owner_.uma_arbiter->last_pressure_level() >= UmaPressureLevel::Soft;
      if (!uma_pressure_active && !has_vision_input_ && !blend_attempted_ &&
          owner_.blend_cache &&
          owner_.blend_cache->enabled() && program().cache_blend_eligible() &&
          (prompt_.size() - offset_) >= detail::kBlendDefaultMinSuffixTokens &&
          !had_active_decodes && owner_.active_occupied_count() == 1U &&
          !mtp_active() && !in_flight_prefill_.has_value()) {
        blend_attempted_ = true;
        GpuExecutionArbiter::Lease arb_lease;
        if (owner_.gpu_arbiter != nullptr && owner_.gpu_arbiter_client_id != 0U) {
          arb_lease = owner_.gpu_arbiter->acquire(
              owner_.gpu_arbiter_client_id, GpuWorkTier::Prefill,
              owner_.scheduler.ema_prefill_ms_per_tok *
                  double(prompt_.size() - offset_),
              cancel_flags_.get());
          if (arb_lease.cancelled()) {
            return ExecutionResult{.kind = EventKind::aborted,
                                   .finish_reason = "cancelled"};
          }
        }
        const auto pf_begin = RoundCostRecorder::Clock::now();
        step_ = with_page_pressure([&] {
          return program().run_blend_prefill(
              prompt_, static_cast<std::uint32_t>(offset_), *owner_.blend_cache,
              owner_.blend_model_exec_hash, sampling_, false);
        });
        const std::size_t consumed = prompt_.size() - offset_;
        const double pf_wall = RoundCostRecorder::milliseconds(pf_begin);
        prefill_tokens_computed_ += consumed;
        prefill_wall_ms_ += pf_wall;
        const double pf_ms =
            step_.submission.timing.gpu_ms > 0.0 ? step_.submission.timing.gpu_ms
                                                 : pf_wall;
        arb_lease.record_gpu_ms(pf_ms);
        owner_.scheduler.observe_prefill_chunk(consumed, pf_ms,
                                               had_active_decodes,
                                               request_.priority, offset_);
        const std::size_t prev_offset = offset_;
        offset_ = prompt_.size();
        on_prefill_chunk(
            std::span<const std::uint32_t>(prompt_).subspan(prev_offset,
                                                            consumed),
            /*is_last_chunk=*/true, /*save_final_prefix=*/true);
        inflight_committed_offset_ = offset_;
        sync_inflight_producer_registry();
        std::scoped_lock lock(backend_.stats_mutex_);
        auto &stats = backend_.backend_stats_;
        ++stats.ar_steps;
        stats.actual_t = stats.actual_m = step_.tokens;
        stats.actual_k = 0;
        stats.ar_layer_calls += step_.executed_layers;
        stats.short_matrix_calls += step_.short_matrix_calls;
        stats.short_lane_calls += step_.short_lane_calls;
        stats.ar_host_read_bytes += step_.host_read_bytes;
        accumulate_prefill_telemetry_locked(stats, step_.prefill_delta);
        if (step_.submission.timing.gpu_ms > 0) {
          ++stats.ar_gpu_timed_steps;
          stats.ar_prefill_gpu_ms += step_.submission.timing.gpu_ms;
        }
        return std::nullopt;
      }
      if (pending_inflight_flush_save_offset_ != 0U &&
          in_flight_prefill_.has_value() &&
          offset_ == pending_inflight_flush_save_offset_) {
        pending_inflight_flush_save_offset_ = 0U;
        flush_in_flight_prefill(had_active_decodes);
        maybe_save_sparse_anchor();
        sync_inflight_producer_registry();
        return std::nullopt;
      }
      const bool was_first_chunk = (offset_ == 0);
      const auto pf_contract = owner_.effective_prefill_contract();
      const auto canonical =
          prefill_next_chunk(offset_, prompt_.size(), pf_contract);
      const std::uint32_t primary_ws_rows =
          owner_.program_at(0).memory_plan().workspace_rows;
      const std::uint32_t uncontended_cap = effective_uncontended_prefill_cap();
      const bool use_contended =
          owner_.chunked_prefill_enabled &&
          (had_active_decodes || contended_cap != 0);
      const std::size_t effective_contended_cap =
          contended_cap == 0
              ? std::size_t(uncontended_cap)
              : std::min<std::size_t>(contended_cap,
                                      std::size_t(uncontended_cap));
      const bool cost_model_contended_active =
          use_contended && owner_.scheduler.cost_model_enabled() &&
          contended_cap > 0U;
      auto count =
          !use_contended
              ? prefill_next_uncontended_chunk(offset_, prompt_.size(),
                                               pf_contract, uncontended_cap)
              : (cost_model_contended_active
                     ? std::min<std::size_t>(prompt_.size() - offset_,
                                             effective_contended_cap)
                     : prefill_next_contended_chunk(offset_, prompt_.size(),
                                                    pf_contract,
                                                    effective_contended_cap));
      if (cost_model_contended_active && offset_ + count < prompt_.size() &&
          count > 64U && (count % 64U) != 0U) {
        count = (count / 64U) * 64U;
      }
      if (count > std::size_t(primary_ws_rows)) {
        count = std::size_t(primary_ws_rows);
      }
      if (program().ane_offload_active() &&
          program().ane_chunk_tokens() > 0U &&
          count > std::size_t(program().ane_chunk_tokens())) {
        count = std::size_t(program().ane_chunk_tokens());
      }
      const bool single_model_arb =
          (owner_.gpu_arbiter == nullptr ||
           owner_.gpu_arbiter->registered_model_count() <= 1U);
      // [MODEL:Qwen3.8-Flash-Next] Enable symmetric cold-start prefill coalescing
      // and single-chunk <=4096 prefill alongside Qwen4-35B-A3B.
      // [MODEL:Qwen3.8-27B] Stage 1 WI1.1b: Unlock SymCold coalescing for Dense 27B.
      const bool is_q4_sym_cold_model =
          is_qwen4_35b_a3b() || is_qwen38_flash_next() ||
          (is_qwen38_27b_dense() && !q27b_sym_cold_disabled()) ||
          (is_muse_glimmer_15_30b_config(owner_.config) &&
           !muse15_s4_spec_unlock_disabled());
      const bool sym_cold_prefill =
          is_q4_sym_cold_model && !qwen4_symmetric_cold_prefill_disabled();
      // [MODEL:Qwen4-35B-A3B] Preserve full 2048/4096 prefill chunks
      // symmetrically across uncontended cold-start slots (~185 ms per 2048 tok
      // on 80-core Apple10) so sibling concurrent requests are not fragmented
      // into 512-token chunks while keeping Decode-Protect 512 active whenever
      // had_active_decodes or use_contended is true.
      const bool skip_initial_512_split =
          !uma_pressure_active &&
          is_q4_sym_cold_model && !had_active_decodes && !use_contended &&
          single_model_arb &&
          (sym_cold_prefill ? true : (owner_.active_occupied_count() == 1U));
      // Guard first-1024-token 512-chunk split by prefix_cache.enabled() so
      // uncached benchmarks / runs do not split >=2048 prompts into 512 chunks
      // (applies identically to Qwen4-35B-A3B and Qwen3.8-Flash-Next).
      if (owner_.prefix_cache.enabled() && !skip_initial_512_split &&
          !cost_model_contended_active &&
          offset_ < matched_tokens_ + 1024U &&
          prompt_.size() > matched_tokens_ &&
          prompt_.size() - matched_tokens_ >= 2048U && count > 512U) {
        count = 512U;
      }
      const auto mid_target = next_mid_checkpoint_target(offset_);
      const std::size_t target_end =
          mid_target.has_value()
              ? std::min<std::size_t>(prompt_.size(),
                                      std::size_t(mid_target->token_offset))
              : prompt_.size();
      const std::size_t max_direct_chunk =
          std::min<std::size_t>(std::size_t(primary_ws_rows),
                                std::size_t(uncontended_cap));
      // [MODEL:Qwen4-35B-A3B] Coalesce uncontended <=4096-token spans (e.g.
      // 4K cold prefill, W3 ~970-token followup deltas straddling a 1024
      // boundary, and final <=4096 cold multi-slot waves) into a single
      // 40-layer forward pass instead of splitting into 2-3 sub-chunks.
      if (skip_initial_512_split && !program().ane_offload_active() &&
          target_end > offset_ && (target_end - offset_) <= max_direct_chunk) {
        count = target_end - offset_;
      } else if (mid_target.has_value() &&
                 offset_ + count > std::size_t(mid_target->token_offset)) {
        count = std::size_t(mid_target->token_offset) - offset_;
      }
      const bool chunk_needs_vision_mrope =
          has_vision_input_ && (offset_ < vision_last_end_offset_);
      const std::size_t max_mm_ws =
          std::size_t(program().memory_plan().workspace_rows);
      if (chunk_needs_vision_mrope && max_mm_ws > 0U && count > max_mm_ws) {
        count = max_mm_ws;
      }
      const auto chunk_span = std::span(prompt_).subspan(offset_, count);
      if (owner_.config.is_qwen4_exp && offset_ + count < prompt_.size()) {
        const size_t next = offset_ + count;
        const auto next_span = std::span(prompt_).subspan(
            next, std::min<size_t>(count, prompt_.size() - next));
        if (is_q4_s10_stage7b_model(owner_.config) &&
            owner_.qwen4_needs_cpu_ple_staging() &&
            !q4_s10_ple_layer0_prefetch_disabled() && count >= 16U) {
          program().set_next_ple_prefetch_hint(
              std::span(prompt_).first(next), next_span);
        } else {
          program().prefetch_ple(std::span(prompt_).first(next), next_span);
        }
      }
      const bool is_last_chunk = (offset_ + count == prompt_.size());
      const bool need_sync_anchor =
          find_checkpoint_target_at(offset_ + count).has_value();

      bool streaming_blocks_pipeline = uma_pressure_active;
      if (owner_.kv_accel_resolution.p1_actkv_enabled &&
          slot_ < owner_.slot_actkv_managers.size() &&
          owner_.slot_actkv_managers[slot_] != nullptr) {
        if (auto *pool = program().kv_page_pool(); pool != nullptr) {
          const auto &actkv = *owner_.slot_actkv_managers[slot_];
          const std::uint32_t hard_cap_pages =
              (owner_.kv_accel_resolution.resolved_budget_tokens +
               owner_.kv_accel_resolution.resolved_reserve_tokens + 63U) /
              64U;
          const std::uint32_t chunk_pages_needed =
              pool->pages_needed_for_append(std::uint32_t(count));
          maybe_reclaim_uma_for_prefill_chunk(chunk_pages_needed,
                                              had_active_decodes);
          const std::uint32_t raw_free_slack =
              (pool->free_pages() > chunk_pages_needed + 16U)
                  ? (pool->free_pages() - chunk_pages_needed - 16U)
                  : 0U;
          const std::uint32_t active_slots = std::max<std::uint32_t>(
              1U, static_cast<std::uint32_t>(owner_.active_occupied_count()));
          const std::uint32_t free_slack =
              pool->is_physical_decoupled() ? (raw_free_slack / active_slots)
                                            : raw_free_slack;
          const std::uint32_t stream_hysteresis = std::min<std::uint32_t>(
              std::max<std::uint32_t>(256U, hard_cap_pages), free_slack);
          const std::uint32_t stream_watermark =
              hard_cap_pages + stream_hysteresis;
          const bool need_pre_evict =
              pool->active_pages() > 0U &&
              (!pool->can_append(std::uint32_t(count)) ||
               (pool->is_physical_decoupled() &&
                pool->free_pages() < chunk_pages_needed + 2U) ||
               (pool->active_pages() + chunk_pages_needed > stream_watermark));
          if (need_pre_evict) {
            if (in_flight_prefill_.has_value() ||
                in_flight_mtp_prime_.has_value()) {
              flush_in_flight_prefill(had_active_decodes);
            }
            const std::uint32_t target = actkv.streaming_eviction_target_pages(
                *pool, std::uint32_t(count), 2U);
            maybe_run_kv_accel_boundary(KvEvictionBoundary::PrefillChunk,
                                        target);
            if (!pool->can_append(std::uint32_t(count))) {
              owner_.reclaim_peer_l1_pages_on_owner_thread(
                  slot_, chunk_pages_needed + 2U);
            }
            while (!pool->can_append(std::uint32_t(count))) {
              bool evicted_any = false;
              std::uint64_t pinned_after = 0;
              {
                std::scoped_lock cache_lock(owner_.prefix_cache_mutex);
                evicted_any = owner_.prefix_cache.evict_for_page_pressure(
                    slot_, [&](std::size_t s) -> QwenForward & {
                      return owner_.program_at(s);
                    });
                pinned_after = owner_.prefix_cache.pinned_count();
                if (evicted_any) {
                  owner_.refresh_prefix_uma_accounting_locked();
                }
              }
              if (!evicted_any)
                break;
              if (owner_.program != nullptr) {
                owner_.program->trim_uma_checkpoint_pool(0U);
              }
              owner_.refresh_slot_kv_uma_accounting();
              std::scoped_lock lock(backend_.stats_mutex_);
              ++backend_.backend_stats_.prefix_evictions;
              backend_.backend_stats_.prefix_pinned_entries = pinned_after;
            }
          }
          if (pool->is_physical_decoupled() ||
              pool->active_pages() + chunk_pages_needed * 2U >
                  stream_watermark) {
            streaming_blocks_pipeline =
                (pool->free_pages() < chunk_pages_needed * 2U + 4U) ||
                (pool->active_pages() + chunk_pages_needed * 2U >
                 stream_watermark);
          }
        }
      } else if (auto *pool = program().kv_page_pool(); pool != nullptr) {
        const std::uint32_t chunk_pages_needed =
            pool->pages_needed_for_append(std::uint32_t(count));
        const std::uint64_t chunk_kv_bytes =
            std::uint64_t(chunk_pages_needed) *
            owner_.kv_per_page_all_layers_bytes;
        maybe_reclaim_uma_for_prefill_chunk(chunk_pages_needed,
                                            had_active_decodes);
        auto needs_prefix_yield = [&]() noexcept -> bool {
          if (!pool->can_append(std::uint32_t(count)) ||
              (pool->is_physical_decoupled() &&
               pool->free_pages() < chunk_pages_needed + 2U)) {
            return true;
          }
          if (owner_.uma_arbiter != nullptr && owner_.uma_gauges != nullptr) {
            const std::uint64_t pref_bytes =
                owner_.uma_gauges->prefix_pinned_bytes.load(
                    std::memory_order_relaxed) +
                owner_.uma_gauges->prefix_warm_bytes.load(
                    std::memory_order_relaxed) +
                owner_.uma_gauges->prefix_non_kv_bytes.load(
                    std::memory_order_relaxed);
            if (pref_bytes > 0ULL) {
              const auto snap = owner_.uma_arbiter->snapshot();
              const std::uint64_t used =
                  snap.pinned_bytes + snap.warm_reclaimable_bytes;
              const std::uint64_t projected =
                  (chunk_kv_bytes <=
                   std::numeric_limits<std::uint64_t>::max() - used)
                      ? (used + chunk_kv_bytes)
                      : std::numeric_limits<std::uint64_t>::max();
              if (projected > snap.effective_budget_bytes) {
                return true;
              }
            }
          }
          return false;
        };
        if (needs_prefix_yield()) {
          if (in_flight_prefill_.has_value() ||
              in_flight_mtp_prime_.has_value()) {
            flush_in_flight_prefill(had_active_decodes);
          }
          if (!pool->can_append(std::uint32_t(count)) &&
              owner_.try_grow_kv_pool_for_free_pages(chunk_pages_needed + 4U)) {
            // Slab grew cleanly without evicting warm prefix checkpoints.
          }
          while (needs_prefix_yield()) {
            bool evicted_any = false;
            std::uint64_t pinned_after = 0;
            {
              std::scoped_lock cache_lock(owner_.prefix_cache_mutex);
              evicted_any = owner_.prefix_cache.evict_for_page_pressure(
                  slot_, [&](std::size_t s) -> QwenForward & {
                    return owner_.program_at(s);
                  });
              pinned_after = owner_.prefix_cache.pinned_count();
              if (evicted_any) {
                owner_.refresh_prefix_uma_accounting_locked();
              }
            }
            if (!evicted_any) {
              break;
            }
            if (owner_.program != nullptr) {
              owner_.program->trim_uma_checkpoint_pool(0U);
            }
            owner_.refresh_slot_kv_uma_accounting();
            std::scoped_lock lock(backend_.stats_mutex_);
            ++backend_.backend_stats_.prefix_evictions;
            backend_.backend_stats_.prefix_pinned_entries = pinned_after;
          }
        }
        if (pool->free_pages() < chunk_pages_needed * 2U + 4U) {
          streaming_blocks_pipeline = true;
        } else if (owner_.uma_arbiter != nullptr) {
          const auto snap = owner_.uma_arbiter->snapshot();
          const std::uint64_t used =
              snap.pinned_bytes + snap.warm_reclaimable_bytes;
          if (chunk_kv_bytes * 2ULL > snap.high_watermark_bytes ||
              used > snap.high_watermark_bytes - chunk_kv_bytes * 2ULL) {
            streaming_blocks_pipeline = true;
          }
        }
      }

      const bool mtp_pipe_ok =
          !mtp_active() ||
          mtp()->can_pipeline_mtp_prime(count, was_first_chunk, slot_ != 0U);
      // [MODEL:Qwen4-35B-A3B] On multi-slot servers, run chunk 0 synchronously
      // so sibling concurrent requests finishing tokenization within a few ms
      // are admitted before slot 0 pipelines chunk 1 into Decode phase.
      const bool hold_first_chunk_for_conc =
          sym_cold_prefill && was_first_chunk && owner_.occupied.size() > 1U;
      if (!chunk_needs_vision_mrope && !is_last_chunk && !had_active_decodes &&
          single_model_arb && !hold_first_chunk_for_conc &&
          (!owner_.prefix_cache.enabled() || skip_initial_512_split ||
           offset_ >= matched_tokens_ + 1024U) &&
          owner_.active_occupied_count() == 1U && mtp_pipe_ok &&
          !need_sync_anchor && !streaming_blocks_pipeline &&
          program().can_pipeline_prefill(count)) {
        const auto pf_pipe_begin = RoundCostRecorder::Clock::now();
        auto next_pf = with_page_pressure(
            [&] { return program().enqueue_prefill_step(chunk_span); });
        std::optional<MtpAsyncPrimeStep> next_mtp;
        if (mtp_active()) {
          next_mtp = mtp()->enqueue_prime_prefill_chunk(
              chunk_span, was_first_chunk, mtp_pipe_slot_, 0U, slot_ != 0U);
          mtp_pipe_slot_ ^= 1U;
        }
        if (in_flight_prefill_.has_value() ||
            in_flight_mtp_prime_.has_value()) {
          flush_in_flight_prefill(false, /*account_wall=*/false);
        }
        prefill_wall_ms_ += RoundCostRecorder::milliseconds(pf_pipe_begin);
        in_flight_prefill_ = std::move(next_pf);
        in_flight_mtp_prime_ = std::move(next_mtp);
        offset_ += count;
        on_prefill_chunk(chunk_span, /*is_last_chunk=*/false,
                         /*save_final_prefix=*/false);
        sync_inflight_producer_registry();
        std::scoped_lock lock(backend_.stats_mutex_);
        auto &stats = backend_.backend_stats_;
        ++stats.ar_steps;
        stats.actual_t = stats.actual_m = std::uint32_t(count);
        stats.actual_k = 0;
        stats.ar_layer_calls += std::uint32_t(owner_.config.num_hidden_layers);
        return std::nullopt;
      }

      if (in_flight_prefill_.has_value() || in_flight_mtp_prime_.has_value()) {
        flush_in_flight_prefill(had_active_decodes);
      }

      GpuExecutionArbiter::Lease arb_lease;
      if (owner_.gpu_arbiter != nullptr && owner_.gpu_arbiter_client_id != 0U) {
        arb_lease = owner_.gpu_arbiter->acquire(
            owner_.gpu_arbiter_client_id, GpuWorkTier::Prefill,
            owner_.scheduler.ema_prefill_ms_per_tok * double(count),
            cancel_flags_.get());
        if (arb_lease.cancelled()) {
          drain_in_flight_prefill();
          maybe_save_aborted_prefill_anchor();
          return ExecutionResult{.kind = EventKind::aborted,
                                 .finish_reason = "cancelled"};
        }
      }

      const auto pf_begin = RoundCostRecorder::Clock::now();
      MetalSubmission mtp_prime_sub{};
      bool split_for_token0_recall = false;
      if (chunk_needs_vision_mrope) {
        QwenForward::QwenMultimodalPrefillInput mm;
        mm.vision_embeds =
            vision_encoded_.has_value() ? &(*vision_encoded_) : nullptr;
        mm.total_visual_tokens =
            static_cast<std::uint32_t>(vision_mrope_.total_visual_tokens);
        mm.chunk_vision_token_idx =
            std::span<const std::int32_t>(vision_mrope_.vision_token_idx)
                .subspan(offset_, count);
        mm.full_mrope_pos_3xt = vision_mrope_.pos_3xt;
        mm.full_prompt_tokens = static_cast<std::uint32_t>(prompt_.size());
        step_ = with_page_pressure([&] {
          return program().run_multimodal_prefill_chunk(
              chunk_span, mm, sampling_, /*trunk_only=*/!is_last_chunk);
        });
        if (offset_ + count >= vision_last_end_offset_) {
          program().set_mrope_position_delta(vision_mrope_.mrope_position_delta);
          vision_encoded_.reset();
        }
      } else {
        if (is_last_chunk && count > 1U &&
            owner_.kv_accel_resolution.p1_actkv_enabled &&
            program().kv_arch_adapter().allows_intra_session_cold_kv_recall() &&
            slot_ < owner_.slot_actkv_managers.size() &&
            owner_.slot_actkv_managers[slot_] != nullptr) {
          bool has_cold_pages = owner_.has_pending_cold_page_writes(slot_);
          if (!has_cold_pages) {
            std::scoped_lock lock(owner_.kv_accel_cold_mutex);
            has_cold_pages =
                owner_.slot_actkv_managers[slot_]->cold_page_count() > 0U;
          }
          split_for_token0_recall = has_cold_pages;
        }

        {
          // [MODEL:DeepSeek-V4.1-Flash] Serialize heavy cold prefills when B>=2
          // so only one slot allocates a full prefill workspace slab at a time.
          std::unique_lock<std::mutex> dsv41_heavy_pf_lock;
          if (owner_.config.is_deepseek_v41) {
            const std::uint32_t active_slots =
                static_cast<std::uint32_t>(owner_.active_occupied_count());
            const std::uint32_t remaining =
                (prompt_.size() > offset_)
                    ? static_cast<std::uint32_t>(prompt_.size() - offset_)
                    : 0U;
            if (dsv41::DeepSeekV41RuntimePolicy::requires_heavy_prefill_serialization(
                    active_slots, remaining)) {
              dsv41_heavy_pf_lock =
                  std::unique_lock<std::mutex>(owner_.dsv41_heavy_prefill_mutex);
            }
          }
          // Delegated prefill on a secondary slot executes inside slot 0's shared
          // workspace (clobbering slot 0's trunk_hidden_buffer). Preserve slot 0's
          // post-verify trunk rows via GPU-side copy (0 CPU readback/writeback).
          struct PrimaryTrunkGuard {
            NativeQwenState *owner = nullptr;
            bool active = false;
            ~PrimaryTrunkGuard() {
              if (active && owner != nullptr) {
                owner->restore_slot0_trunk_gpu();
              }
            }
          } primary_trunk_guard;
          if (slot_ != 0U && count > program().memory_plan().workspace_rows &&
              owner_.mtp != nullptr && owner_.occupied.at(0) &&
              !owner_.mtp->has_pending_trunk() &&
              owner_.program_at(0).position() > 0U &&
              owner_.slot0_trunk_save_profile.has_value()) {
            owner_.save_slot0_trunk_gpu();
            primary_trunk_guard.owner = &owner_;
            primary_trunk_guard.active = true;
          }
          if (split_for_token0_recall) {
            // Prefill count - 1 tokens so question tail queries populate
            // kv_tail_q_ring, run PrefillEnd eviction + Quest cold-page recall,
            // then evaluate the final prompt token so Token 0 & the final GDN
            // step directly attend to recalled NVMe pages.
            const auto head_span = chunk_span.first(count - 1U);
            const auto tail_tok = chunk_span.last(1U);
            auto head_step = with_page_pressure(
                [&] { return program().run_trunk(head_span, true); });
            if (mtp_active()) {
              mtp_prime_sub =
                  mtp()->prime_prefill_chunk(head_span, was_first_chunk, true);
            }
            prefill_kv_boundary_done_ = true;
            maybe_run_kv_accel_boundary(KvEvictionBoundary::PrefillEnd);
            step_ = with_page_pressure([&] {
              return program().run(tail_tok, sampling_, false, true, false,
                                   use_verify_parity_t1());
            });
            if (mtp_active()) {
              const auto tail_mtp = mtp()->prime_prefill_chunk(
                  tail_tok, /*is_first_chunk=*/false, true);
              mtp_prime_sub.dispatch_count += tail_mtp.dispatch_count;
              mtp_prime_sub.timing.gpu_ms += tail_mtp.timing.gpu_ms;
              mtp_prime_sub.timing.wall_ms += tail_mtp.timing.wall_ms;
            }
            step_.tokens += head_step.tokens;
            step_.executed_layers += head_step.executed_layers;
            step_.short_matrix_calls += head_step.short_matrix_calls;
            step_.short_lane_calls += head_step.short_lane_calls;
            step_.host_read_bytes += head_step.host_read_bytes;
            step_.submission.dispatch_count +=
                head_step.submission.dispatch_count;
            step_.submission.timing.gpu_ms += head_step.submission.timing.gpu_ms;
            step_.submission.timing.wall_ms +=
                head_step.submission.timing.wall_ms;
            step_.prefill_delta.prefill_w4a8_tokens +=
                head_step.prefill_delta.prefill_w4a8_tokens;
            step_.prefill_delta.prefill_w4a4_tokens +=
                head_step.prefill_delta.prefill_w4a4_tokens;
            step_.prefill_delta.prefill_sage2_tokens +=
                head_step.prefill_delta.prefill_sage2_tokens;
            step_.prefill_delta.prefill_minference_blocks_skipped +=
                head_step.prefill_delta.prefill_minference_blocks_skipped;
            step_.prefill_delta.prefill_minference_blocks_total +=
                head_step.prefill_delta.prefill_minference_blocks_total;
            step_.prefill_delta.prefill_cache_blend_hit_tokens +=
                head_step.prefill_delta.prefill_cache_blend_hit_tokens;
            step_.prefill_delta.prefill_cache_blend_recomputed_tokens +=
                head_step.prefill_delta.prefill_cache_blend_recomputed_tokens;
            step_.prefill_delta.prefill_ane_offload_tokens +=
                head_step.prefill_delta.prefill_ane_offload_tokens;
            step_.prefill_delta.prefill_ane_fallback_tokens +=
                head_step.prefill_delta.prefill_ane_fallback_tokens;
          } else {
            step_ = with_page_pressure([&] {
              return is_last_chunk
                         ? program().run(chunk_span, sampling_, false, true,
                                         false,
                                         chunk_span.size() == 1U &&
                                             use_verify_parity_t1())
                         : program().run_trunk(chunk_span, true);
            });
            if (mtp_active()) {
              mtp_prime_sub =
                  mtp()->prime_prefill_chunk(chunk_span, was_first_chunk, true);
            }
          }
        }
      }
      const double pf_wall = RoundCostRecorder::milliseconds(pf_begin);
      if (trace_native_requests() && pf_wall >= 150.0) {
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        std::fprintf(stderr, "miv native_prefill slot=%zu offset=%zu count=%zu "
                             "remaining=%zu cap=%zu decode_ready=%d wall_ms=%.3f "
                             "gpu_ms=%.3f at_ms=%.3f\n",
                     slot_, offset_, count, prompt_.size() - offset_,
                     contended_cap, int(had_active_decodes), pf_wall,
                     step_.submission.timing.gpu_ms,
                     std::chrono::duration<double, std::milli>(now).count());
      }
      prefill_tokens_computed_ += count;
      prefill_wall_ms_ += pf_wall;
      const double pf_ms =
          step_.submission.timing.gpu_ms > 0.0
              ? (step_.submission.timing.gpu_ms + mtp_prime_sub.timing.gpu_ms)
              : pf_wall;
      arb_lease.record_gpu_ms(pf_ms);
      owner_.scheduler.observe_prefill_chunk(count, pf_ms, had_active_decodes,
                                             request_.priority, offset_);
      offset_ += count;
      on_prefill_chunk(chunk_span,
                       /*is_last_chunk=*/(offset_ == prompt_.size()),
                       /*save_final_prefix=*/true);
      inflight_committed_offset_ = offset_;
      sync_inflight_producer_registry();

      std::scoped_lock lock(backend_.stats_mutex_);
      auto &stats = backend_.backend_stats_;
      ++stats.ar_steps;
      if (count < canonical ||
          (cost_model_contended_active &&
           count < std::min<std::size_t>(prompt_.size() - (offset_ - count),
                                         std::size_t(uncontended_cap))))
        ++stats.contended_prefill_chunks;
      stats.actual_t = stats.actual_m = step_.tokens;
      stats.actual_k = 0;
      stats.ar_layer_calls += step_.executed_layers;
      stats.short_matrix_calls += step_.short_matrix_calls;
      stats.short_lane_calls += step_.short_lane_calls;
      stats.ar_host_read_bytes += step_.host_read_bytes;
      accumulate_prefill_telemetry_locked(stats, step_.prefill_delta);
      if (step_.submission.timing.gpu_ms > 0) {
        ++stats.ar_gpu_timed_steps;
        stats.ar_prefill_gpu_ms +=
            step_.submission.timing.gpu_ms + mtp_prime_sub.timing.gpu_ms;
      }
      return std::nullopt;
    }
    if (in_flight_prefill_.has_value() || in_flight_mtp_prime_.has_value()) {
      flush_in_flight_prefill(had_active_decodes);
    }
    if (!prefill_kv_boundary_done_) {
      apply_pinned_zone_to_pool(offset_);
      prefill_kv_boundary_done_ = true;
      maybe_run_kv_accel_boundary(KvEvictionBoundary::PrefillEnd);
    }
    if (produced_ == 0)
      resolve_anchor_if_needed();
    if ((produced_ & 15U) == 0U) {
      if (auto emergency = check_uma_emergency_abort(/*in_prefill=*/false)) {
        return emergency;
      }
    }
    GpuExecutionArbiter::Lease dec_lease;
    if (owner_.gpu_arbiter != nullptr && owner_.gpu_arbiter_client_id != 0U) {
      dec_lease = owner_.gpu_arbiter->acquire(
          owner_.gpu_arbiter_client_id, GpuWorkTier::Decode,
          owner_.scheduler.ema_decode_round_ms, cancel_flags_.get());
      if (dec_lease.cancelled()) {
        return ExecutionResult{.kind = EventKind::aborted,
                               .finish_reason = "cancelled"};
      }
    }
    const auto dec_begin = RoundCostRecorder::Clock::now();
    if (phase_timing::enabled()) {
      pt_dec_begin_us_ = phase_timing::now_us();
      pt_step_kind_ = draft() ? 2U : (mtp_active() ? 0U : 1U);
    }
    auto out = draft() ? advance_dflash()
                       : (mtp_active() ? advance_mtp() : advance_ar());
    if (phase_timing::enabled())
      pt_dec_end_us_ = phase_timing::now_us();
    const double dec_wall = RoundCostRecorder::milliseconds(dec_begin);
    dec_lease.record_gpu_ms(dec_wall);
    if (out.has_value() && out->kind == EventKind::finished) {
      drain_in_flight_commit();
      drain_in_flight_ar();
      drain_in_flight_prefill();
      maybe_run_kv_accel_boundary(KvEvictionBoundary::TurnBoundary);
      save_post_decode_prefix();
    }
    return out;
  }

  void mark_failed() noexcept override {
    failed_ = true;
    unregister_inflight_producer_safe();
  }

  std::optional<ExecutionResult> advance() override {
    const double pt_entry_us =
        phase_timing::enabled() ? phase_timing::now_us() : 0.0;
    const auto hint = owner_.snapshot_scheduler_hint();
    const bool ext_contended =
        owner_.external_gpu_contended.load(std::memory_order_acquire) ||
        hint.gpu_contended || hint.active_models > 1U;
    const std::size_t rem =
        offset_ < prompt_.size() ? (prompt_.size() - offset_) : 0U;
    const std::size_t cap =
        ext_contended ? owner_.scheduler.calibrated_contended_budget(
                            request_.priority, rem, hint, offset_,
                            effective_uncontended_prefill_cap())
                      : 0U;
    if (!phase_timing::enabled())
      return advance_contended(cap, ext_contended);
    pt_step_kind_ = 0U;
    auto out = advance_contended(cap, ext_contended);
    pt_end_advance(pt_entry_us);
    return out;
  }

  // [Stage2A] Closes one advance() call in the phase ledger: per-token/round
  // interval, engine-loop gap and the pre/post wrappers around the decode body.
  void pt_end_advance(double entry_us) noexcept {
    using namespace phase_timing;
    const double exit_us = now_us();
    if (pt_step_kind_ == 1U || pt_step_kind_ == 2U) {
      const bool ar = pt_step_kind_ == 1U;
      if (ar ? pt_.last_was_ar : pt_.last_was_spec) {
        pt_.add(ar ? ar_interval : sp_interval, entry_us - pt_.last_adv_entry_us);
        pt_.add(ar ? ar_sched_gap : sp_sched_gap,
                entry_us - pt_.last_adv_exit_us);
      }
      pt_.add(ar ? ar_pre : sp_pre, pt_dec_begin_us_ - entry_us);
      pt_.add(ar ? ar_post_outer : sp_post_outer, exit_us - pt_dec_end_us_);
    }
    pt_.last_was_ar = pt_step_kind_ == 1U;
    pt_.last_was_spec = pt_step_kind_ == 2U;
    pt_.last_adv_entry_us = entry_us;
    pt_.last_adv_exit_us = exit_us;
  }

  void emit_phase_receipt() const {
    using namespace phase_timing;
    nlohmann::json phases = nlohmann::json::object();
    for (std::size_t p = 0; p < kCount; ++p) {
      if (pt_.n[p] == 0)
        continue;
      phases[kNames[p]] = {{"n", pt_.n[p]},
                           {"sum_us", pt_.sum_us[p]},
                           {"mean_us", pt_.sum_us[p] / double(pt_.n[p])}};
    }
    const double span_us = pt_.last_publish_us - pt_.first_publish_us;
    nlohmann::json receipt = {
        {"slot", slot_},
        {"mode", draft() ? "dflash2" : (mtp() ? "mtp" : "ar")},
        {"prompt_tokens", prompt_.size()},
        {"produced", produced_},
        {"max_new_tokens", request_.max_new_tokens},
        {"temperature", sampling_.temperature},
        {"top_k", sampling_.top_k},
        {"top_p", sampling_.top_p},
        {"rejection_verify", use_dflash_rejection_verify()},
        {"published", pt_.published},
        {"first_publish_us", pt_.first_publish_us},
        {"last_publish_us", pt_.last_publish_us},
        {"publish_interval_us",
         pt_.published > 1 ? span_us / double(pt_.published - 1) : 0.0},
        {"ar_async_steps", pt_.ar_async_steps},
        {"ar_sync_steps", pt_.ar_sync_steps},
        {"solo_async_flags", pt_.solo_async_flags},
        {"k_hist", pt_.k_hist},
        {"gated", pt_.gated},
        {"probe", pt_.probe},
        {"accept_hist", pt_.accept_hist},
        {"spec_rounds", request_stats_.spec_rounds},
        {"ar_steps", request_stats_.ar_steps},
        {"draft_proposed", request_stats_.draft_proposed},
        {"draft_accepted", request_stats_.draft_accepted},
        {"draft_committed", request_stats_.draft_committed},
        {"draft_positions", request_stats_.draft_positions},
        {"first_draft_positions", request_stats_.first_draft_positions},
        {"thinking_draft_positions", request_stats_.thinking_draft_positions},
        {"fallback_reason", request_stats_.fallback_reason},
        {"phases", std::move(phases)},
    };
    std::fprintf(stderr, "miv phase_receipt %s\n", receipt.dump().c_str());
  }

  std::optional<RequestStats> request_stats() const override {
    RequestStats result = request_stats_;
    result.slot_id = static_cast<std::int32_t>(slot_);
    result.prefill_computed_tokens = prefill_tokens_computed_;
    result.prefill_tps =
        (prefill_tokens_computed_ > 0ULL && prefill_wall_ms_ > 0.0)
            ? (double(prefill_tokens_computed_) * 1000.0 / prefill_wall_ms_)
            : 0.0;
    result.prefix_restored_tokens = matched_tokens_;
    result.prefix_created_tokens = prefix_created_tokens_;
    result.matched_checkpoint_kind = matched_checkpoint_kind_;
    if (result.spec_rounds == 0)
      result.decode_mode = "ar";
    else if (result.ar_steps > 0)
      result.decode_mode = "mixed";
    else
      result.decode_mode = draft() ? "dflash2" : (mtp() ? "mtp" : "pld");
    return result;
  }

private:
  void note_fallback(const char *reason) {
    if (request_stats_.fallback_reason.empty())
      request_stats_.fallback_reason = reason;
  }

  void record_dflash_commit(const DFlash2DraftResult &proposal,
                            const VerificationResult &verified, std::size_t count,
                            std::uint32_t verify_rows, bool async_commit,
                            const RoundCostRecorder &cost) {
    auto &stats = request_stats_;
    const auto proposals = proposal.selection.steps.size();
    const bool eligible =
        count == verified.licensed_outputs.size() &&
        (!controls_ || !controls_->needs_intervention_within(proposals + 1));
    if (stats.draft_proposed == 0U && proposals != 0) {
      stats.draft_first_projected = proposal.context_rows_projected;
      stats.draft_first_reused = proposal.context_rows_reused;
      stats.first_draft_positions.observe(proposals, verified.accepted_proposals,
                                          verified.used_correction, eligible);
    }
    stats.draft_positions.observe(proposals, verified.accepted_proposals,
                                  verified.used_correction, eligible);
    if (controls_ && controls_->in_thinking()) {
      stats.thinking_draft_positions.observe(
          proposals, verified.accepted_proposals, verified.used_correction,
          eligible);
    }
    stats.draft_proposed += proposals;
    stats.draft_accepted += std::min(count, std::size_t(verified.accepted_proposals));
    stats.draft_committed += count;
    stats.max_verify_rows = std::max(stats.max_verify_rows, verify_rows);
    stats.async_commits += async_commit;
    stats.speculative_wall_ms += cost.wall_ms();
    stats.draft_wall_ms += cost.phase_ms(RoundCostRecorder::draft);
    stats.verify_wall_ms += cost.phase_ms(RoundCostRecorder::verify);
    stats.selector_wall_ms += cost.phase_ms(RoundCostRecorder::sampling);
    stats.replay_wall_ms += cost.phase_ms(RoundCostRecorder::replay);
  }

  void record_ar_step() {
    ++request_stats_.ar_steps;
    if (mtp() != nullptr && !mtp_primed_ && matched_tokens_ > 0)
      note_fallback("mtp_prefix_not_restored");
  }

  void record_spec_step(std::uint32_t depth, std::uint32_t max_k = 1U) {
    if (depth > 0U)
      ++request_stats_.spec_rounds;
    else if (max_k > 0U)
      record_ar_step();
  }

  [[nodiscard]] bool is_strictly_inside_image_span(std::size_t pos) const noexcept {
    if (!has_vision_input_ || request_.vision_input == nullptr) {
      return false;
    }
    for (const auto &sp : request_.vision_input->spans) {
      if (sp.token_offset < pos && pos < sp.token_offset + sp.token_count) {
        return true;
      }
    }
    return false;
  }

  QwenForward &program() { return owner_.program_at(slot_); }
  const QwenForward &program() const { return owner_.program_at(slot_); }
  DFlashForward *draft() {
    if (has_vision_input_ || request_.return_logprobs) {
      return nullptr;
    }
    return use_v2_draft_ ? owner_.draft_v2.get() : owner_.draft_at(slot_);
  }
  const DFlashForward *draft() const {
    if (has_vision_input_ || request_.return_logprobs) {
      return nullptr;
    }
    return use_v2_draft_ ? owner_.draft_v2.get() : owner_.draft_at(slot_);
  }
  NativeQwenState::SlotTreeBridge *tree_bridge() noexcept {
    return use_v2_draft_ ? owner_.tree_bridge_v2()
                         : owner_.tree_bridge_at(slot_);
  }
  NativeQwenState::SpecBridgeProfile *spec_bridge() noexcept {
    return use_v2_draft_ ? owner_.spec_bridge_v2()
                         : owner_.spec_bridge_at(slot_);
  }
  Qwen4VerifyBudget &q4_verify_budget() {
    return use_v2_draft_ ? owner_.slot0_q4_verify_budget_v2
                         : owner_.slot_q4_verify_budgets.at(slot_);
  }
  const Qwen4VerifyBudget &q4_verify_budget() const {
    return use_v2_draft_ ? owner_.slot0_q4_verify_budget_v2
                         : owner_.slot_q4_verify_budgets.at(slot_);
  }
  [[nodiscard]] bool is_using_v2_draft() const noexcept {
    return owner_.qwen4_dual_draft_active() ? use_v2_draft_
                                            : owner_.primary_draft_is_v2;
  }
  void fallback_v2_to_v1_for_batch() {
    if (!use_v2_draft_) {
      return;
    }
    drain_in_flight_draft_ahead(false);
    flush_in_flight_commit();
    if (auto *v2 = owner_.draft_v2.get()) {
      v2->reset();
    }
    use_v2_draft_ = false;
    pending_draft_common_end_ = 0U;
    if (slot_ < owner_.slot_dflash_prefix.size()) {
      owner_.slot_dflash_prefix[slot_] = {};
    }
    if (auto *df = owner_.draft_at(slot_)) {
      df->reset();
    }
  }
  bool use_v2_draft_ = false;
  MtpForward *mtp() { return owner_.mtp_at(slot_); }
  const MtpForward *mtp() const { return owner_.mtp_at(slot_); }
  MtpDepthController *mtp_controller() {
    return owner_.mtp_controller_at(slot_);
  }
  [[nodiscard]] bool mtp_active() const noexcept {
    return !has_vision_input_ && !request_.return_logprobs &&
           mtp() != nullptr && mtp_primed_ && !mtp_exited_;
  }
  TargetGpuVerifier *verifier() { return owner_.verifier_at(slot_); }
  const TargetGpuVerifier *verifier() const { return owner_.verifier_at(slot_); }

  void flush_in_flight_prefill(bool had_active_decodes,
                               bool account_wall = true) {
    if (!in_flight_prefill_.has_value() && !in_flight_mtp_prime_.has_value())
      return;
    const auto flush_begin = RoundCostRecorder::Clock::now();
    QwenForwardResult done{};
    bool had_target = false;
    if (in_flight_prefill_.has_value()) {
      done = program().finish_prefill_step(std::move(*in_flight_prefill_));
      in_flight_prefill_.reset();
      inflight_committed_offset_ = offset_;
      sync_inflight_producer_registry();
      had_target = true;
    }
    MetalSubmission mtp_done{};
    if (in_flight_mtp_prime_.has_value()) {
      if (mtp() != nullptr) {
        mtp_done = mtp()->drain_prime_prefill_step(
            std::move(*in_flight_mtp_prime_));
      }
      in_flight_mtp_prime_.reset();
    }
    if (account_wall) {
      prefill_wall_ms_ += RoundCostRecorder::milliseconds(flush_begin);
    }
    if (!had_target)
      return;
    prefill_tokens_computed_ += done.tokens;
    const double pf_ms =
        done.submission.timing.gpu_ms > 0.0
            ? (done.submission.timing.gpu_ms + mtp_done.timing.gpu_ms)
            : (done.submission.timing.wall_ms + mtp_done.timing.wall_ms);
    owner_.scheduler.observe_prefill_chunk(
        done.tokens, pf_ms, had_active_decodes, request_.priority,
        offset_ >= done.tokens ? (offset_ - done.tokens) : 0U);
    std::scoped_lock lock(backend_.stats_mutex_);
    auto &stats = backend_.backend_stats_;
    stats.short_matrix_calls += done.short_matrix_calls;
    stats.short_lane_calls += done.short_lane_calls;
    stats.ar_host_read_bytes += done.host_read_bytes;
    accumulate_prefill_telemetry_locked(stats, done.prefill_delta);
    if (done.submission.timing.gpu_ms > 0.0) {
      ++stats.ar_gpu_timed_steps;
      stats.ar_prefill_gpu_ms +=
          done.submission.timing.gpu_ms + mtp_done.timing.gpu_ms;
    }
  }

  void drain_in_flight_prefill() noexcept {
    if (in_flight_prefill_.has_value()) {
      try {
        program().drain_prefill_step(std::move(*in_flight_prefill_));
      } catch (...) {
      }
      in_flight_prefill_.reset();
    }
    if (in_flight_mtp_prime_.has_value()) {
      try {
        if (mtp() != nullptr) {
          static_cast<void>(mtp()->drain_prime_prefill_step(
              std::move(*in_flight_mtp_prime_)));
        }
      } catch (...) {
      }
      in_flight_mtp_prime_.reset();
    }
  }

  struct InFlightCommit {
    MetalPendingSubmission pending;
    bool other_phases_gpu_timed = false;
  };

  struct InFlightDraftAhead {
    MetalPendingSubmission pending;
    std::uint32_t base_pos = 0U;
    std::uint32_t expected_pos = 0U;
    std::uint32_t expected_anchor = 0U;
    std::uint64_t expected_epoch = 0ULL;
    std::uint32_t expected_rope_base = 0U;
    std::uint32_t committed_count = 0U;
    std::uint32_t ctx_cap = 0U;
    bool validated = false;
  };

  void drain_in_flight_draft_ahead(bool commit_if_validated) noexcept {
    if (!in_flight_draft_ahead_.has_value()) {
      return;
    }
    auto ahead = std::move(*in_flight_draft_ahead_);
    in_flight_draft_ahead_.reset();
    try {
      if (ahead.pending.valid()) {
        static_cast<void>(
            owner_.context.wait_submission(std::move(ahead.pending)));
      }
      if (draft() != nullptr) {
        if (commit_if_validated && ahead.validated &&
            ahead.expected_pos > ahead.base_pos) {
          draft()->record_ahead_projection(ahead.base_pos, ahead.expected_pos);
        } else {
          draft()->reset();
        }
      }
    } catch (...) {
      if (draft() != nullptr) {
        draft()->reset();
      }
    }
  }

  [[nodiscard]] bool has_pending_commit() const noexcept {
    return in_flight_commit_.has_value() || deferred_commit_icb_ != nullptr;
  }

  // [MODEL:Qwen3.8-27B] Optional (OFF by default per Phase 6B-1 A/B gate:
  // 26.15ms == 26.15ms matched sp_interval, W1 211.86 vs 222.49 with async overlap):
  // opt in with OMLX_M5_ENABLE_Q27B_DEFER_COMMIT_CHAIN=1.
  [[nodiscard]] bool q27b_defer_commit_chain_enabled() const noexcept {
    return (is_qwen38_27b_dense() ||
            (is_muse_glimmer_15_30b_config(owner_.config) &&
             !muse15_s4_spec_unlock_disabled())) &&
           owner_.active_occupied_count() == 1U &&
           program().feature_epoch() != 0U &&
           q27b_defer_commit_chain_enabled_flag();
  }

  void flush_in_flight_commit() {
    if (deferred_commit_icb_ != nullptr) {
      auto *icb = std::exchange(deferred_commit_icb_, nullptr);
      const bool other_timed =
          std::exchange(deferred_commit_other_timed_, false);
      auto done = owner_.context.replay_icb(*icb);
      if (phase_timing::enabled())
        pt_.add(phase_timing::sp_commit_gpu, done.timing.gpu_ms * 1000.0);
      if (done.timing.gpu_ms > 0.0) {
        last_commit_gpu_ms_ = done.timing.gpu_ms;
      }
      std::scoped_lock lock(backend_.stats_mutex_);
      auto &stats = backend_.backend_stats_;
      stats.spec_commit_gpu_ms += done.timing.gpu_ms;
      if (other_timed && done.timing.gpu_ms > 0.0) {
        ++stats.spec_gpu_timed_rounds;
      }
    }
    if (!in_flight_commit_.has_value())
      return;
    auto ic = std::move(*in_flight_commit_);
    in_flight_commit_.reset();
    auto done = owner_.context.wait_submission(std::move(ic.pending));
    if (phase_timing::enabled())
      pt_.add(phase_timing::sp_commit_gpu, done.timing.gpu_ms * 1000.0);
    if (done.timing.gpu_ms > 0.0) {
      last_commit_gpu_ms_ = done.timing.gpu_ms;
    }
    std::scoped_lock lock(backend_.stats_mutex_);
    auto &stats = backend_.backend_stats_;
    stats.spec_commit_gpu_ms += done.timing.gpu_ms;
    if (ic.other_phases_gpu_timed && done.timing.gpu_ms > 0.0) {
      ++stats.spec_gpu_timed_rounds;
    }
  }

  void drain_in_flight_commit() noexcept {
    if (has_pending_commit()) {
      try {
        flush_in_flight_commit();
      } catch (...) {
        in_flight_commit_.reset();
        deferred_commit_icb_ = nullptr;
        deferred_commit_other_timed_ = false;
      }
    }
  }

  template <class ProgT>
  static constexpr bool kProgramHasAsyncVerify = requires(
      ProgT &prog, std::span<const std::uint32_t> toks,
      const GpuSamplingOptions &samp) {
    static_cast<bool>(prog.can_enqueue_verify(toks.size()));
    prog.finish_verify(prog.enqueue_verify(toks, samp),
                       std::uint32_t(toks.size()));
  };
  static_assert(kProgramHasAsyncVerify<QwenForward>,
                "QwenForward must satisfy kProgramHasAsyncVerify");

  template <class ProgT>
  bool try_pipelined_verify_and_select(
      ProgT &prog, std::span<const std::uint32_t> input,
      std::span<const SelectorStep> steps, RoundCostRecorder &cost,
      TargetGpuVerifyDecision &out_selected) {
    if (controls_ &&
        (request_.sampling.has_penalties() ||
         request_.grammar_constraint != nullptr ||
         controls_->needs_intervention_within(steps.size() + 1U))) {
      auto trial = *controls_;
      std::array<PositionSamplingRow, 32> rows{};
      std::array<std::optional<std::uint32_t>, 32> forced{};
      std::array<std::array<std::uint32_t, 2>, 32> ranges{};
      std::vector<RequestPenaltyToken> penalties;
      std::vector<std::int32_t> draft_i32;
      draft_i32.reserve(steps.size());
      for (const auto &st : steps) {
        draft_i32.push_back(st.token);
      }
      std::vector<std::uint32_t> mask_words;
      std::size_t mask_words_per_row = 0;
      const std::uint32_t active_mask = controls_->prepare_grammar_bitmasks(
          draft_i32, mask_words, mask_words_per_row);
      const auto width = steps.size() + 1;
      const auto pos = prog.position();
      bool has_controls =
          request_.sampling.has_penalties() || (active_mask != 0U);
      bool needs_sample = false;
      for (std::size_t i = 0; i < width; ++i) {
        forced.at(i) = trial.forced_token();
        has_controls |= forced[i].has_value();
        needs_sample |= !forced[i];
        rows[i] = controlled_row(pos + i + 1, !forced[i]);
        ranges[i][0] = std::uint32_t(penalties.size());
        if (!forced[i] && request_.sampling.has_penalties())
          trial.append_penalties(penalties);
        ranges[i][1] = std::uint32_t(penalties.size()) - ranges[i][0];
        if (i < steps.size())
          trial.accept(steps[i].token);
      }
      if (has_controls) {
        step_ = cost.measure(RoundCostRecorder::verify, [&] {
          return with_page_pressure([&] { return prog.verify(input, sampling_); });
        });
        if (is_hard_aborted() || is_soft_stopped())
          return true;
        const auto sample_begin = RoundCostRecorder::Clock::now();
        PositionSamplingResult selected;
        try {
          if (needs_sample)
            selected = controlled_sampler().sample(
                std::span(rows).first(width), std::span(ranges).first(width),
                penalties, 0U, mask_words, mask_words_per_row, active_mask);
        } catch (...) {
          prog.abort_verify();
          throw;
        }
        out_selected.host_read_bytes = selected.host_read_bytes;
        out_selected.submission = std::move(selected.submission);
        auto &verified = out_selected.verification;
        for (std::size_t i = 0; i < width; ++i) {
          const auto token = forced[i] ? *forced[i] : selected.tokens[i];
          verified.licensed_outputs.push_back(std::int32_t(token));
          if (i == steps.size())
            break;
          if (std::int32_t(token) != steps[i].token) {
            verified.used_correction = true;
            break;
          }
          ++verified.accepted_proposals;
        }
        cost.add_select(RoundCostRecorder::milliseconds(sample_begin));
        return true;
      }
    }
    if constexpr (kProgramHasAsyncVerify<ProgT>) {
      if (owner_.active_occupied_count() == 1U && verifier() != nullptr &&
          verifier()->can_enqueue_select(true) &&
          prog.can_enqueue_verify(input.size())) {
        const auto verify_pos = prog.position();
        std::optional<TargetGpuPendingSelect> pend_sel;
        step_ = cost.measure(RoundCostRecorder::verify, [&] {
          auto pend_ver = with_page_pressure(
              [&] { return prog.enqueue_verify(input, sampling_); });
          try {
            pend_sel.emplace(
                verifier()->enqueue_select(steps, sampling_, verify_pos, true));
          } catch (...) {
            try {
              (void)prog.finish_verify(std::move(pend_ver),
                                       std::uint32_t(input.size()));
            } catch (...) {
            }
            prog.abort_verify();
            throw;
          }
          return prog.finish_verify(std::move(pend_ver),
                                    std::uint32_t(input.size()));
        });
        if (is_hard_aborted() || is_soft_stopped()) {
          if (pend_sel->async_icb) {
            (void)owner_.context.wait_submission(std::move(pend_sel->pending));
          }
          return true;
        }
        const auto sample_begin = RoundCostRecorder::Clock::now();
        try {
          out_selected = verifier()->finish_select(std::move(*pend_sel));
        } catch (...) {
          prog.abort_verify();
          throw;
        }
        cost.add_select(RoundCostRecorder::milliseconds(sample_begin));
        return true;
      }
    }
    (void)prog;
    (void)input;
    (void)steps;
    (void)cost;
    (void)out_selected;
    return false;
  }

  void drain_in_flight_ar() noexcept {
    if (in_flight_ar_.has_value()) {
      try {
        program().drain_ar_step(std::move(*in_flight_ar_));
      } catch (...) {
      }
      in_flight_ar_.reset();
      in_flight_ar_token_ = 0;
    }
  }

  void rollback_in_flight_ar(std::uint32_t extra_committed_steps = 0U) {
    const std::uint32_t pos_before = program().position();
    std::optional<QwenAsyncArStep> inflight = std::move(in_flight_ar_);
    in_flight_ar_.reset();
    in_flight_ar_token_ = 0U;
    if (!inflight.has_value() && extra_committed_steps == 0U) {
      return;
    }
    program().rollback_ar_overshoot(std::move(inflight), extra_committed_steps);
    const std::uint32_t pos_after = program().position();
    if (pos_after < pos_before &&
        committed_tokens_.size() == std::size_t(pos_before)) {
      committed_tokens_.resize(std::size_t(pos_after));
    }
  }

  std::optional<ExecutionResult>
  try_advance_prompt_lookup(bool for_mtp, bool &out_handled) {
    out_handled = false;
    if (effective_prompt_lookup_mode() == PromptLookupMode::Off ||
        verifier() == nullptr || slot_ >= owner_.slot_pld_drafters.size()) {
      return std::nullopt;
    }
    if (owner_.sampling_contract == SamplingContract::LegacyRejectionV1 &&
        sampling_.temperature > 0.0F &&
        sampling_.top_k > kMaxLegacyVerifyTopK) {
      return std::nullopt;
    }
    const auto remaining = std::uint32_t(request_.max_new_tokens) - produced_;
    const auto available =
        std::uint32_t(backend_.options_.max_context) - program().position();
    if (remaining <= 1U || available <= 1U) {
      return std::nullopt;
    }
    const bool has_neural_companion = for_mtp || (draft() != nullptr);
    const bool is_auto_mode =
        effective_prompt_lookup_mode() == PromptLookupMode::Auto;
    const bool auto_companion_gate = has_neural_companion && is_auto_mode;
    if (is_auto_mode) {
      if (!has_neural_companion) {
        return std::nullopt;
      }
      if (!for_mtp && draft() != nullptr && !dflash_auto_pld_allowed()) {
        return std::nullopt;
      }
      if (for_mtp && !auto_pld_allowed()) {
        return std::nullopt;
      }
    }
    if (auto_companion_gate && pld_cooldown_remaining_ > 0U) {
      --pld_cooldown_remaining_;
      return std::nullopt;
    }
    const std::uint32_t ws_rows = program().memory_plan().workspace_rows;
    const bool pld_controls_clean =
        !controls_ ||
        (!request_.sampling.has_penalties() &&
         request_.grammar_constraint == nullptr &&
         !controls_->needs_intervention_within(PromptLookupDrafter::kMaxDraft +
                                               1U));
    // [MODEL:Qwen4-35B-A3B] Allow full greedy PromptLookupDrafter::kMaxDraft (M=24)
    // when temperature <= 0.0F; only cap Auto PLD to BM=8 (k<=7) when temperature > 0.0F.
    const bool qwen4_auto_bm8_cap =
        auto_companion_gate && owner_.config.is_qwen4_exp &&
        sampling_.temperature > 0.0F;
    const bool q27b_auto_pos_pld =
        auto_companion_gate &&
        (is_qwen38_27b_dense() ||
         (is_muse_glimmer_15_30b_config(owner_.config) &&
          !muse15_s4_spec_unlock_disabled())) &&
        !for_mtp && draft() != nullptr &&
        owner_.sampling_contract == SamplingContract::PositionCoupledV1 &&
        ![]() noexcept {
          const char *env = std::getenv("OMLX_M5_DISABLE_Q27B_T_POS_AUTO_PLD");
          return env != nullptr && std::string_view(env) == "1";
        }();
    const std::uint32_t q27b_pos_temp_cap = []() noexcept {
      if (const char *env = std::getenv("OMLX_M5_Q27B_AUTO_PLD_CAP_K")) {
        const auto v = std::uint32_t(std::strtoul(env, nullptr, 10));
        if (v >= 7U && v <= PromptLookupDrafter::kMaxDraft) {
          return v;
        }
      }
      return 15U;
    }();
    const bool muse_pld_cap15 =
        is_muse_glimmer_15_30b_config(owner_.config) &&
        !muse15_s55_pld_cap15_disabled();
    const std::uint32_t verify_cap_k =
        (!qwen4_auto_bm8_cap &&
         owner_.sampling_contract == SamplingContract::PositionCoupledV1 &&
         pld_controls_clean)
            ? ((muse_pld_cap15 ||
                (q27b_auto_pos_pld && sampling_.temperature > 0.0F))
                   ? q27b_pos_temp_cap
                   : PromptLookupDrafter::kMaxDraft)
            : 7U;
    const std::uint32_t hw_cap_k =
        (ws_rows > 1U) ? std::min<std::uint32_t>(verify_cap_k, ws_rows - 1U)
                       : 0U;
    const std::uint32_t max_pld_k =
        std::min({hw_cap_k, remaining - 1U, available - 1U});
    if (max_pld_k == 0U ||
        (for_mtp && !mtp()->has_pending_trunk() &&
         last_mtp_round_committed_.empty())) {
      return std::nullopt;
    }

    auto &pld = owner_.pld_drafter_at(slot_);
    const auto proposal = pld.propose_with_meta(
        committed_tokens_, anchor_, max_pld_k, pld_draft_);
    if (proposal.count == 0U) {
      return std::nullopt;
    }
    if (auto_companion_gate) {
      // [MODEL:Qwen3.8-27B] Strict high-yield gate to beat DFlash2 while capturing
      // generated code/think blocks & long prompt spans cleanly without k=1 noise.
      const bool strong_proposal =
          qwen4_auto_bm8_cap
              ? (proposal.count >= std::min<std::uint32_t>(6U, max_pld_k) &&
                 proposal.matched_order >= PromptLookupDrafter::kLongN &&
                 (proposal.from_generated || proposal.raw_count >= 16U))
              : (q27b_auto_pos_pld
                     ? ((muse_pld_cap15 && sampling_.temperature > 0.0F &&
                         sampling_.temperature <= 0.2F)
                            ? (proposal.matched_order >= 6U &&
                               proposal.count >= 12U)
                            : (!q27b_pld_gen6_disabled()
                                   ? ((sampling_.temperature <= 0.0F)
                                          ? ((proposal.matched_order >= 6U &&
                                              proposal.count >= 6U &&
                                              proposal.raw_count >= 10U) ||
                                             (proposal.from_generated &&
                                              proposal.matched_order >= 5U &&
                                              proposal.count >= 8U))
                                          : (sampling_.temperature >= 0.40F &&
                                             proposal.count >= 8U &&
                                             (proposal.matched_order >=
                                                  PromptLookupDrafter::kLongN ||
                                              (proposal.from_generated &&
                                               proposal.matched_order >=
                                                   PromptLookupDrafter::kPrimaryN))))
                                   : ((sampling_.temperature <= 0.0F)
                                          ? (proposal.count >= 8U &&
                                             proposal.matched_order >= 6U &&
                                             proposal.raw_count >= 12U)
                                          : (sampling_.temperature >= 0.40F &&
                                             proposal.matched_order >=
                                                 PromptLookupDrafter::kLongN &&
                                             proposal.count >= 8U))))
                     : ((!for_mtp && draft() != nullptr)
                            ? (proposal.count >= 8U &&
                               proposal.matched_order >= 6U &&
                               proposal.raw_count >= 12U)
                            : (proposal.count >= 4U &&
                               (proposal.matched_order >= 5U ||
                                proposal.from_generated ||
                               proposal.raw_count >= 8U))));
      if (!strong_proposal) {
        return std::nullopt;
      }
    }
    const std::uint32_t k = proposal.count;
    if (k == 0U) {
      return std::nullopt;
    }
    pld_draft_.resize(k);
    out_handled = true;
    pld_streak_bridge_misses_ = 0U;

    flush_in_flight_commit();
    drain_in_flight_ar();
    RoundCostRecorder cost(backend_.backend_stats_, backend_.stats_mutex_, k);
    MetalSubmission fold_sub{};
    if (for_mtp && !mtp()->has_pending_trunk()) {
      // Seal any preceding unfolded MTP verify frontier ONCE before
      // program().verify() overwrites target_trunk_hidden so deferred PLD
      // streak folding via prime_prefill_chunk stays 100% aligned.
      if (!last_mtp_round_committed_.empty()) {
        fold_sub = cost.measure(RoundCostRecorder::draft, [&] {
          return mtp()->seal_post_verify_frontier(last_mtp_round_committed_,
                                                  true);
        });
        last_mtp_round_committed_.clear();
        mtp_committed_tokens_.clear();
      } else if (!mtp_committed_tokens_.empty()) {
        fold_sub = cost.measure(RoundCostRecorder::draft, [&] {
          return mtp()->fold_committed_only(mtp_committed_tokens_, true);
        });
        mtp_committed_tokens_.clear();
      }
    }

    std::vector<std::uint32_t> input;
    input.reserve(1U + k);
    input.push_back(anchor_);
    std::vector<SelectorStep> steps;
    steps.reserve(k);
    const bool empty_1hot_for_coupled =
        (owner_.sampling_contract == SamplingContract::PositionCoupledV1);
    for (std::uint32_t i = 0U; i < k; ++i) {
      const auto dtok = pld_draft_[i];
      input.push_back(dtok);
      if (empty_1hot_for_coupled) {
        steps.push_back(SelectorStep{
            .token = std::int32_t(dtok),
        });
      } else {
        steps.push_back(SelectorStep{
            .token = std::int32_t(dtok),
            .candidate_ids = {std::int32_t(dtok)},
            .probabilities = {1.0F},
        });
      }
    }

    TargetGpuVerifyDecision preselected{};
    const bool pipelined_vs = try_pipelined_verify_and_select(
        program(), input, steps, cost, preselected);
    record_spec_step(k, max_pld_k);
    if (!pipelined_vs) {
      step_ = cost.measure(RoundCostRecorder::verify, [&] {
        return with_page_pressure(
            [&] { return program().verify(input, sampling_); });
      });
    }
    {
      std::scoped_lock lock(backend_.stats_mutex_);
      auto &stats = backend_.backend_stats_;
      ++stats.spec_rounds;
      ++stats.spec_target_verify_calls;
      stats.spec_proposal_tokens += k;
      stats.short_matrix_calls += step_.short_matrix_calls;
      stats.short_lane_calls += step_.short_lane_calls;
      stats.spec_host_read_bytes += step_.host_read_bytes;
      stats.spec_draft_gpu_ms += fold_sub.timing.gpu_ms;
      stats.spec_verify_gpu_ms += step_.submission.timing.gpu_ms;
      stats.actual_t = stats.actual_m = std::uint32_t(input.size());
      stats.actual_k = k;
    }
    if (is_hard_aborted()) {
      program().abort_verify();
      return ExecutionResult{.kind = EventKind::aborted,
                             .finish_reason = "cancelled"};
    }
    if (is_soft_stopped()) {
      program().abort_verify();
      return handle_soft_stop();
    }

    VerificationResult verified;
    bool selector_timed = false;
    if (pipelined_vs) {
      verified = std::move(preselected.verification);
      selector_timed = preselected.submission.timing.gpu_ms > 0.0;
      std::scoped_lock lock(backend_.stats_mutex_);
      backend_.backend_stats_.spec_host_read_bytes +=
          preselected.host_read_bytes;
      backend_.backend_stats_.spec_verify_selector_gpu_ms +=
          preselected.submission.timing.gpu_ms;
    } else {
      const auto sample_begin = RoundCostRecorder::Clock::now();
      try {
        auto selected =
            verifier()->select(steps, sampling_, program().position());
        verified = std::move(selected.verification);
        selector_timed = selected.submission.timing.gpu_ms > 0.0;
        std::scoped_lock lock(backend_.stats_mutex_);
        backend_.backend_stats_.spec_host_read_bytes +=
            selected.host_read_bytes;
        backend_.backend_stats_.spec_verify_selector_gpu_ms +=
            selected.submission.timing.gpu_ms;
      } catch (...) {
        program().abort_verify();
        throw;
      }
      cost.add_select(RoundCostRecorder::milliseconds(sample_begin));
    }

    const auto count = publisher_.preview_count(verified.licensed_outputs);
    if (is_hard_aborted()) {
      program().abort_verify();
      return ExecutionResult{.kind = EventKind::aborted,
                             .finish_reason = "cancelled"};
    }
    if (is_soft_stopped()) {
      program().abort_verify();
      return handle_soft_stop();
    }

    const bool terminal_round =
        (count < verified.licensed_outputs.size()) ||
        (produced_ + count >= std::uint32_t(request_.max_new_tokens));
    const bool other_timed =
        step_.submission.timing.gpu_ms > 0.0 && selector_timed;
    const bool need_kv_evict_sync =
        owner_.kv_accel_resolution.p1_actkv_enabled &&
        program().kv_page_pool() != nullptr &&
        program().kv_page_pool()->active_kv_tokens() + std::uint32_t(count) >
            owner_.kv_accel_resolution.resolved_budget_tokens;
    const bool single_model_arb =
        owner_.gpu_arbiter == nullptr ||
        owner_.gpu_arbiter->registered_model_count() <= 1U;
    MetalIcbProfile *async_commit_icb = nullptr;
    if (!terminal_round && !need_kv_evict_sync && count > 0 &&
        single_model_arb) {
      async_commit_icb = cost.measure(RoundCostRecorder::replay, [&] {
        return program().prepare_commit_prefix(std::uint32_t(count));
      });
    }
    if (async_commit_icb != nullptr) {
      if (q27b_defer_commit_chain_enabled() && count <= 16U) {
        (void)cost.measure(RoundCostRecorder::replay, [&] {
          return program().finish_commit_prefix(std::uint32_t(count), true);
        });
        deferred_commit_icb_ = async_commit_icb;
        deferred_commit_other_timed_ = other_timed;
      } else {
        auto pend_c = cost.measure(RoundCostRecorder::replay, [&] {
          return owner_.context.replay_icb_async(*async_commit_icb);
        });
        (void)cost.measure(RoundCostRecorder::replay, [&] {
          return program().finish_commit_prefix(std::uint32_t(count), true);
        });
        in_flight_commit_ = InFlightCommit{
            .pending = std::move(pend_c), .other_phases_gpu_timed = other_timed};
      }
      cost.mark_committed(std::uint32_t(count));
      std::scoped_lock lock(backend_.stats_mutex_);
      auto &stats = backend_.backend_stats_;
      ++stats.spec_replay_calls;
      const std::size_t acc_n =
          std::min(count, std::size_t(verified.accepted_proposals));
      stats.spec_accepted_tokens += acc_n;
      ++stats.spec_accept_hist[std::min<std::size_t>(
          acc_n, stats.spec_accept_hist.size() - 1U)];
    } else {
      auto commit = cost.measure(RoundCostRecorder::replay, [&] {
        return program().commit_prefix(std::uint32_t(count));
      });
      if (commit.timing.gpu_ms > 0.0) {
        last_commit_gpu_ms_ = commit.timing.gpu_ms;
      }
      cost.mark_committed(std::uint32_t(count));
      std::scoped_lock lock(backend_.stats_mutex_);
      auto &stats = backend_.backend_stats_;
      ++stats.spec_replay_calls;
      if (other_timed && (count == 0 || commit.timing.gpu_ms > 0.0))
        ++stats.spec_gpu_timed_rounds;
      const std::size_t acc_n =
          std::min(count, std::size_t(verified.accepted_proposals));
      stats.spec_accepted_tokens += acc_n;
      ++stats.spec_accept_hist[std::min<std::size_t>(
          acc_n, stats.spec_accept_hist.size() - 1U)];
      stats.spec_commit_gpu_ms += commit.timing.gpu_ms;
    }
    if (for_mtp) {
      last_mtp_round_committed_.clear();
      if (count > 0U && mtp()->has_pending_trunk()) {
        const std::size_t row_bytes = trunk_row_bytes();
        const std::size_t copy_bytes = count * row_bytes;
        if (row_bytes > 0U &&
            copy_bytes <= program().trunk_hidden_buffer().size()) {
          const auto trunk_view =
              program().trunk_hidden_buffer().view(0U, copy_bytes);
          const std::size_t prev_bytes = deferred_pld_trunk_bytes_.size();
          deferred_pld_trunk_bytes_.resize(prev_bytes + copy_bytes);
          std::memcpy(deferred_pld_trunk_bytes_.data() + prev_bytes,
                      trunk_view.data(), copy_bytes);
          deferred_pld_tokens_.insert(deferred_pld_tokens_.end(), input.begin(),
                                      input.begin() + std::ptrdiff_t(count));
        }
      }
    }
    on_decode_settled(std::span<const std::uint32_t>(input).first(count),
                      /*allow_sync_kv_boundary=*/(async_commit_icb == nullptr));
    const std::size_t acc_draft =
        std::min<std::size_t>(count, std::size_t(verified.accepted_proposals));
    {
      auto &rstats = request_stats_;
      rstats.draft_proposed += k;
      rstats.draft_accepted += acc_draft;
      rstats.draft_committed += count;
      rstats.max_verify_rows =
          std::max(rstats.max_verify_rows, std::uint32_t(input.size()));
      rstats.async_commits += (async_commit_icb != nullptr);
      rstats.speculative_wall_ms += cost.wall_ms();
      rstats.draft_wall_ms += cost.phase_ms(RoundCostRecorder::draft);
      rstats.verify_wall_ms += cost.phase_ms(RoundCostRecorder::verify);
      rstats.selector_wall_ms += cost.phase_ms(RoundCostRecorder::sampling);
      rstats.replay_wall_ms += cost.phase_ms(RoundCostRecorder::replay);
    }
    if (acc_draft < std::size_t(k) && count > acc_draft) {
      const std::size_t extra_committed = count - (acc_draft + 1U);
      if (committed_tokens_.size() >= extra_committed + 1U) {
        const std::size_t ctx_len = committed_tokens_.size() - extra_committed;
        pld.record_rejection(
            std::span<const std::uint32_t>(committed_tokens_).first(ctx_len),
            pld_draft_[acc_draft]);
      }
    }
    if (auto_companion_gate) {
      if (acc_draft <= 1U && k >= 6U) {
        pld_backoff_level_ =
            std::min<std::uint32_t>(pld_backoff_level_ + 1U, 3U);
        pld_cooldown_remaining_ = (pld_backoff_level_ == 1U)   ? 2U
                                  : (pld_backoff_level_ == 2U) ? 4U
                                                               : 8U;
      } else if (acc_draft >= 4U) {
        pld_backoff_level_ = 0U;
        pld_cooldown_remaining_ = 0U;
      }
    }
    pld.record_accepted(std::uint64_t(acc_draft));
    if (trace_native_requests())
      std::fprintf(stderr, "miv prompt_lookup_round slot=%zu prompt=%zu "
                           "proposed=%u accepted=%zu committed=%zu order=%u verify_ms=%.3f\n",
                   slot_, prompt_.size(), k, acc_draft, count,
                   proposal.matched_order, cost.phase_ms(RoundCostRecorder::verify));
    if (is_hard_aborted()) {
      drain_in_flight_commit();
      return ExecutionResult{.kind = EventKind::aborted,
                             .finish_reason = "cancelled"};
    }
    if (is_soft_stopped()) {
      return handle_soft_stop();
    }

    if (has_neural_companion) {
      const bool stopped = cost.measure(RoundCostRecorder::publish, [&] {
        for (std::size_t i = 0; i < count; ++i)
          if (!publish_token(verified.licensed_outputs[i]))
            return true;
        if (produced_ + count == std::uint32_t(request_.max_new_tokens))
          publisher_.finish();
        return false;
      });
      cost.finish(std::uint32_t(count));
      if (stopped) {
        flush_in_flight_commit();
        return ExecutionResult{.finish_reason = "stop"};
      }
      produced_ += std::uint32_t(count);
      anchor_ = std::uint32_t(verified.licensed_outputs.at(count - 1));
      if (for_mtp) {
        mtp_committed_tokens_.assign(1U, anchor_);
      }
      if (produced_ == std::uint32_t(request_.max_new_tokens)) {
        flush_in_flight_commit();
        publisher_.finish();
        return ExecutionResult{};
      }
      if (for_mtp) {
        const std::size_t deferred_flush_limit = (slot_ == 0U ? 4096U : 256U);
        if (deferred_pld_tokens_.size() >= deferred_flush_limit) {
          flush_deferred_pld_to_mtp();
        }
      }
      return std::nullopt;
    }

    // Non-MTP AR path: anchor_ was already published at advance_ar() entry.
    // If terminal, publish all `count` outputs and finish; otherwise publish
    // outputs[0..count-2] and hand outputs[count-1] to step_.token for next turn.
    const std::size_t emit_n = terminal_round ? count : (count > 0 ? count - 1 : 0);
    const bool stopped = cost.measure(RoundCostRecorder::publish, [&] {
      for (std::size_t i = 0; i < emit_n; ++i)
        if (!publish_token(verified.licensed_outputs[i]))
          return true;
      if (terminal_round &&
          produced_ + count == std::uint32_t(request_.max_new_tokens)) {
        publisher_.finish();
      }
      return false;
    });
    cost.finish(std::uint32_t(count));
    if (stopped) {
      flush_in_flight_commit();
      return ExecutionResult{.finish_reason = "stop"};
    }
    produced_ += std::uint32_t(emit_n);
    if (terminal_round) {
      flush_in_flight_commit();
      publisher_.finish();
      return ExecutionResult{};
    }
    step_.token = std::uint32_t(verified.licensed_outputs.at(count - 1));
    return std::nullopt;
  }

  std::optional<ExecutionResult> advance_ar() {
    const auto token = std::int32_t(step_.token);
    const bool pt_on = phase_timing::enabled();
    const double pt_pub0 = pt_on ? phase_timing::now_us() : 0.0;
    if (!publish_token(token,
                       std::exchange(pending_step_logprob_, std::nullopt))) {
      if (produced_ == 0U) {
        flush_pending_post_ttft_prefix_save();
      }
      const std::size_t stop_len = publisher_.matched_stop_length();
      const std::uint32_t extra_rollback =
          (stop_len > 1U && produced_ > 0U)
              ? static_cast<std::uint32_t>(
                    std::min<std::size_t>(stop_len - 1U, produced_))
              : 0U;
      rollback_in_flight_ar(extra_rollback);
      return ExecutionResult{.finish_reason = "stop"};
    }
    if (pt_on)
      pt_.add(phase_timing::ar_publish, phase_timing::now_us() - pt_pub0);
    ++produced_;
    if (produced_ == std::uint32_t(request_.max_new_tokens)) {
      if (produced_ == 1U) {
        flush_pending_post_ttft_prefix_save();
      }
      rollback_in_flight_ar(0U);
      publisher_.finish();
      return ExecutionResult{};
    }
    if (produced_ == 1U) {
      flush_pending_post_ttft_prefix_save();
    }
    const bool pld_active =
        !request_.return_logprobs &&
        effective_prompt_lookup_mode() == PromptLookupMode::On &&
        verifier() != nullptr;
    if (!in_flight_ar_.has_value() && pld_active &&
        (!controls_ || (!controls_->forced_token().has_value() &&
                        !controls_->needs_intervention_within(2U)))) {
      anchor_ = std::uint32_t(token);
      bool pld_handled = false;
      auto pld_out = try_advance_prompt_lookup(/*for_mtp=*/false, pld_handled);
      if (pld_handled) {
        return pld_out;
      }
    }
    if (has_pending_commit()) {
      flush_in_flight_commit();
    }
    const auto ar_begin = RoundCostRecorder::Clock::now();
    const bool solo_async =
        !request_.return_logprobs &&
        owner_.active_occupied_count() == 1U &&
        !pld_active &&
        !use_verify_parity_t1() &&
        (!controls_ || !controls_->needs_intervention_within(2U)) &&
        program().can_pipeline_ar(sampling_);
    if (pt_on && pt_.solo_async_flags == 0U) {
      pt_.solo_async_flags =
          32U | (owner_.active_occupied_count() == 1U ? 1U : 0U) |
          (!pld_active ? 2U : 0U) | (!use_verify_parity_t1() ? 4U : 0U) |
          ((!controls_ || !controls_->needs_intervention_within(2U)) ? 8U
                                                                     : 0U) |
          (program().can_pipeline_ar(sampling_) ? 16U : 0U);
    }
    const auto max_ctx = std::uint32_t(backend_.options_.max_context);
    std::uint32_t settled_tok = std::uint32_t(token);
    // [Stage2A] phase timing: host encode, blocked wait, readback, sync run.
    const auto pt_enqueue = [&](bool seed_first, std::uint32_t first_token) {
      const double t0 = pt_on ? phase_timing::now_us() : 0.0;
      auto step = with_page_pressure([&] {
        return program().enqueue_ar_step(sampling_, seed_first, first_token);
      });
      if (pt_on)
        pt_.add(phase_timing::ar_encode, phase_timing::now_us() - t0);
      return step;
    };
    double pt_fin0 = 0.0;
    if (in_flight_ar_.has_value()) {
      settled_tok = in_flight_ar_token_;
      const bool kv_eviction_due = kv_accel_eviction_due();
      const bool rollback_refresh_due =
          publisher_.pending_count() == 0U &&
          program().ar_rollback_distance() >= 128U;
      std::optional<QwenAsyncArStep> next_ar;
      if (solo_async && !kv_eviction_due && !rollback_refresh_due &&
          produced_ + 1U < std::uint32_t(request_.max_new_tokens) &&
          program().ar_virtual_position() < max_ctx) {
        next_ar = pt_enqueue(false, 0U);
      }
      pt_fin0 = pt_on ? phase_timing::now_us() : 0.0;
      step_ = program().finish_ar_step(std::move(*in_flight_ar_));
      if (step_.ar_feed_diverged && next_ar.has_value()) {
        program().rollback_ar_step(std::move(*next_ar));
        next_ar.reset();
      }
      in_flight_ar_ = std::move(next_ar);
      in_flight_ar_token_ = in_flight_ar_.has_value() ? step_.token : 0U;
    } else if (solo_async && program().ar_virtual_position() < max_ctx) {
      if (kv_accel_eviction_due()) {
        maybe_run_kv_accel_boundary(KvEvictionBoundary::VerifyCommit);
      }
      auto first_ar = pt_enqueue(true, std::uint32_t(token));
      std::optional<QwenAsyncArStep> second_ar;
      if (!kv_accel_eviction_due() &&
          produced_ + 1U < std::uint32_t(request_.max_new_tokens) &&
          program().ar_virtual_position() < max_ctx) {
        second_ar = pt_enqueue(false, 0U);
      }
      pt_fin0 = pt_on ? phase_timing::now_us() : 0.0;
      step_ = program().finish_ar_step(std::move(first_ar));
      if (step_.ar_feed_diverged && second_ar.has_value()) {
        program().rollback_ar_step(std::move(*second_ar));
        second_ar.reset();
      }
      in_flight_ar_ = std::move(second_ar);
      in_flight_ar_token_ = in_flight_ar_.has_value() ? step_.token : 0U;
    } else {
      const std::array<std::uint32_t, 1> input{std::uint32_t(token)};
      const double t0 = pt_on ? phase_timing::now_us() : 0.0;
      step_ = with_page_pressure([&] {
        return program().run(input, sampling_, false, true, false,
                             use_verify_parity_t1());
      });
      if (pt_on) {
        pt_.add(phase_timing::ar_sync_run, phase_timing::now_us() - t0);
        ++pt_.ar_sync_steps;
      }
      apply_controlled_sample(step_);
      if (request_.return_logprobs) {
        auto logits = program().read_logits(1U);
        if (!logits.empty()) {
          pending_step_logprob_ = compute_logprob_step_f32(
              logits, std::int32_t(step_.token), request_.top_logprobs);
        }
      }
    }
    const double pt_post0 = pt_on ? phase_timing::now_us() : 0.0;
    if (pt_on) {
      const auto &t = step_.submission.timing;
      if (pt_fin0 > 0.0) {
        ++pt_.ar_async_steps;
        const double wake_us = t.host_wake_s * 1e6;
        if (t.host_wake_s > 0.0 && wake_us >= pt_fin0) {
          pt_.add(phase_timing::ar_finish_wait, wake_us - pt_fin0);
          pt_.add(phase_timing::ar_readback, pt_post0 - wake_us);
        } else {
          pt_.add(phase_timing::ar_finish_wait, pt_post0 - pt_fin0);
        }
      }
      pt_.add_gpu(phase_timing::ar_queue, phase_timing::ar_gpu,
                  phase_timing::ar_wake, t);
      if (pt_.prev_gpu_end_s > 0.0 && t.gpu_start_s >= pt_.prev_gpu_end_s)
        pt_.add(phase_timing::ar_gpu_idle,
                (t.gpu_start_s - pt_.prev_gpu_end_s) * 1e6);
      if (t.gpu_end_s > 0.0)
        pt_.prev_gpu_end_s = t.gpu_end_s;
    }
    record_ar_step();
    const std::array<std::uint32_t, 1> settled_arr{settled_tok};
    on_decode_settled(settled_arr,
                      /*allow_sync_kv_boundary=*/!in_flight_ar_.has_value());
    const double ar_wall = RoundCostRecorder::milliseconds(ar_begin);
    owner_.spec_controller.observe_ar_step(
        step_.submission.timing.gpu_ms > 0 ? step_.submission.timing.gpu_ms
                                           : ar_wall);
    std::scoped_lock lock(backend_.stats_mutex_);
    auto &stats = backend_.backend_stats_;
    ++stats.ar_steps;
    stats.actual_t = stats.actual_m = step_.tokens;
    stats.actual_k = 0;
    stats.ar_layer_calls += step_.executed_layers;
    stats.short_matrix_calls += step_.short_matrix_calls;
    stats.short_lane_calls += step_.short_lane_calls;
    stats.ar_host_read_bytes += step_.host_read_bytes;
    if (step_.submission.timing.gpu_ms > 0) {
      ++stats.ar_gpu_timed_steps;
      stats.ar_decode_gpu_ms += step_.submission.timing.gpu_ms;
    }
    if (pt_on)
      pt_.add(phase_timing::ar_post, phase_timing::now_us() - pt_post0);
    return std::nullopt;
  }

  void prepare_draft_target() {
    const auto epoch = program().feature_epoch();
    if (pending_draft_common_end_ != 0U) {
      const auto common_end = std::exchange(pending_draft_common_end_, 0U);
      const std::uint32_t context = program().position();
      const bool retained =
          draft()->try_retain_frontier(common_end, context, epoch);
      if (!retained)
        draft()->reset();
      if (trace_native_requests()) {
        std::fprintf(stderr, "miv draft_restore slot=%zu context=%u lcp=%u "
                             "retained=%d\n",
                     slot_, context, common_end, int(retained));
      }
    }
    sync_draft_target_epoch(*draft(), epoch);
  }

  std::optional<ExecutionResult> advance_dflash() {
    if (produced_ == 0) {
      pt_step_kind_ = 0U;
      anchor_ = step_.token;
      if (!publish_token(std::int32_t(anchor_))) {
        flush_pending_post_ttft_prefix_save();
        return ExecutionResult{.finish_reason = "stop"};
      }
      produced_ = 1;
      if (produced_ == std::uint32_t(request_.max_new_tokens)) {
        flush_pending_post_ttft_prefix_save();
        publisher_.finish();
        return ExecutionResult{};
      }
      return std::nullopt;
    }
    flush_pending_post_ttft_prefix_save();
    const bool pt_on = phase_timing::enabled();
    const bool cpu_sel = false;
    const bool has_tree_controls =
        controls_ &&
        (request_.sampling.has_penalties() ||
         request_.grammar_constraint != nullptr ||
         controls_->forced_token().has_value() ||
         (controls_->in_thinking() &&
          controls_->needs_intervention_within(16U)));
    const bool ple_staging_needed = owner_.qwen4_needs_cpu_ple_staging();
    const std::uint32_t eff_top_k = sampling_.top_k;
    const auto remaining_new_tokens =
        std::uint32_t(request_.max_new_tokens) - produced_;
    const std::uint32_t max_context_u32 =
        std::uint32_t(backend_.options_.max_context);
    const std::uint32_t kv_capacity_u32 =
        (program().kv_page_pool() != nullptr)
            ? program().kv_page_pool()->capacity_tokens()
            : max_context_u32;
    if (owner_.active_occupied_count() == 1U && slot_ >= 1U &&
        remaining_new_tokens >= 2U && !cpu_sel && !has_tree_controls) {
      owner_.ensure_slot_tree_ready_on_owner(slot_);
    }
    auto *tree_bridge = this->tree_bridge();
    const bool is_q4_tree = (tree_bridge != nullptr && tree_bridge->is_q4_tree);
    const bool is_muse_opt_a =
        (tree_bridge != nullptr && tree_bridge->is_muse_opt_a);
    const bool use_opt_a_tree = is_q4_tree || is_muse_opt_a;
    const std::uint32_t max_pos_headroom =
        (program().position() <= max_context_u32)
            ? (max_context_u32 - program().position())
            : 0U;
    const std::uint32_t max_kv_headroom =
        (program().active_kv_tokens() <= kv_capacity_u32)
            ? (kv_capacity_u32 - program().active_kv_tokens())
            : 0U;
    const std::uint32_t max_q4_headroom =
        std::min({std::uint32_t(16U), max_pos_headroom, max_kv_headroom});
    const bool q4_tree_eligible =
        is_q4_tree && verifier() != nullptr &&
        verifier()->can_enqueue_q4_tree_select(true) &&
        program().mrope_position_delta() == 0 && max_q4_headroom >= 4U;
    const bool muse_opt_a_eligible =
        is_muse_opt_a && verifier() != nullptr &&
        verifier()->can_enqueue_q4_tree_select(true) &&
        (program().position() + 16U <= max_context_u32) &&
        (program().active_kv_tokens() + 16U <= kv_capacity_u32);
    const std::uint32_t q27b_eff_top_k_cap =
        is_muse_glimmer_15_30b_config(owner_.config) ? 256U : 64U;
    const bool q27b_tree_eligible =
        (tree_bridge != nullptr && !use_opt_a_tree) && verifier() != nullptr &&
        verifier()->can_enqueue_tree_select(true) &&
        (sampling_.temperature <= 0.0F || eff_top_k <= q27b_eff_top_k_cap) &&
        (program().position() + 16U <= max_context_u32) &&
        (program().active_kv_tokens() + 16U <= kv_capacity_u32);
    // [MODEL:Qwen3.8-27B / Qwen4-35B-A3B] B=1 16-row hybrid DFlash2+PLD tree.
    const bool allow_explicit_seed_q4_tree =
        is_q4_tree && q4_tree_eligible && []() noexcept {
          const char *v = std::getenv("OMLX_M5_Q4_TREE_ALLOW_EXPLICIT_SEED");
          return v != nullptr && std::string_view(v) == "1";
        }();
    const bool tree_ple_async_chain =
        ple_staging_needed && is_q4_tree && !program().has_sparse_cold_kv() &&
        !owner_.disable_ple_async_chain && q4_s10_mmap_ple_overlap_enabled();
    const bool can_tree_spec =
        owner_.active_occupied_count() == 1U &&
        (!use_verify_parity_t1() || allow_explicit_seed_q4_tree) &&
        !cpu_sel && !has_tree_controls &&
        (!ple_staging_needed || tree_ple_async_chain) &&
        !owner_.disable_spec_chain && tree_bridge != nullptr &&
        tree_bridge->profile.icb.has_value() &&
        program().supports_tree_verify() && draft() != nullptr &&
        draft()->supports_tree_draft() && remaining_new_tokens >= 2U &&
        (q4_tree_eligible || muse_opt_a_eligible || q27b_tree_eligible);

    if (!can_tree_spec && pt_on && produced_ <= 1U &&
        []() noexcept {
          const char *v = std::getenv("OMLX_M5_DEBUG_SPEC_TREE");
          return v != nullptr && std::string_view(v) == "1";
        }()) {
      std::fprintf(stderr,
                   "[miv] wi66_tree16 OFF slot=%zu occ=%zu p1=%d cpu=%d htc=%d ple=%d dsc=%d tb=%d q4=%d vfs=%d qtv=%d dtd=%d tk=%u rem=%u\n",
                   slot_, owner_.active_occupied_count(),
                   int(use_verify_parity_t1()), int(cpu_sel),
                   int(has_tree_controls), int(ple_staging_needed),
                   int(owner_.disable_spec_chain),
                   int(tree_bridge != nullptr && tree_bridge->profile.icb.has_value()),
                   int(is_q4_tree),
                   int(is_q4_tree ? q4_tree_eligible : q27b_tree_eligible),
                   int(program().supports_tree_verify()),
                   int(draft() != nullptr && draft()->supports_tree_draft()),
                   eff_top_k, remaining_new_tokens);
    }
    if (can_tree_spec) {
      const bool is_greedy_tree =
          (sampling_.temperature <= 0.0F) || (eff_top_k == 1U);
      const bool disable_sam_pld = []() noexcept {
        const char *v = std::getenv("OMLX_M5_DISABLE_Q27B_SAM_PLD");
        return v != nullptr && std::string_view(v) == "1";
      }();
      std::uint32_t pld_count = 0U;
      std::uint32_t pld_match_order = 0U;
      std::uint32_t pld_from_generated = 0U;
      std::uint32_t pld_raw_count = 0U;
      std::uint32_t pld_emp_packed = 0U;
      std::uint32_t pld_first_tok = 0U;
      std::array<std::uint32_t, 16> pld_snap_tokens{};
      std::uint32_t pld_alt_count = 0U;
      std::uint32_t pld_alt_fork_depth = 0U;
      std::uint32_t pld_alt_match_order = 0U;
      std::uint32_t pld_alt_from_generated = 0U;
      std::array<std::uint32_t, 16> pld_alt_snap_tokens{};
      if (effective_prompt_lookup_mode() != PromptLookupMode::Off) {
        auto &pld = owner_.pld_drafter_at(slot_);
        const std::uint32_t max_pld_k =
            std::min<std::uint32_t>(15U, remaining_new_tokens - 1U);
        // [MODEL:Qwen3.8-27B] Stage 8B (WI8B.2): Tree-aware Suffix Automaton PLD
        // preserves 3..64-gram matches + secondary fork without 4-gram reject truncation.
        const bool disable_tree_pld_fork = []() noexcept {
          const char *v = std::getenv("OMLX_M5_DISABLE_Q27B_TREE_PLD_FORK");
          return v != nullptr && std::string_view(v) == "1";
        }();
        if (use_opt_a_tree || !disable_tree_pld_fork) {
          const auto tree_prop = pld.propose_for_tree(
              committed_tokens_, anchor_, max_pld_k, pld_draft_,
              !disable_sam_pld);
          pld_count = std::min<std::uint32_t>(tree_prop.primary.count, 15U);
          pld_match_order = tree_prop.primary.matched_order;
          pld_from_generated = tree_prop.primary.from_generated ? 1U : 0U;
          pld_emp_packed =
              !disable_sam_pld ? pld.pack_tree_empirical_counts(pld_match_order)
                               : 0U;
          pld_raw_count =
              !disable_sam_pld ? pld_emp_packed : tree_prop.primary.raw_count;
          for (std::uint32_t i = 0U; i < pld_count; ++i) {
            pld_snap_tokens[i] = pld_draft_[i];
          }
          pld_alt_count = std::min<std::uint32_t>(tree_prop.alt.count, 15U);
          pld_alt_fork_depth = tree_prop.alt_fork_depth;
          pld_alt_match_order = tree_prop.alt.matched_order;
          pld_alt_from_generated = tree_prop.alt.from_generated ? 1U : 0U;
          for (std::uint32_t i = 0U; i < pld_alt_count; ++i) {
            pld_alt_snap_tokens[i] = tree_prop.alt_tokens[i];
          }
        } else {
          const auto pld_prop = pld.propose_with_meta(
              committed_tokens_, anchor_, max_pld_k, pld_draft_);
          pld_count = std::min<std::uint32_t>(pld_prop.count, 15U);
          pld_match_order = pld_prop.matched_order;
          pld_from_generated = pld_prop.from_generated ? 1U : 0U;
          pld_raw_count = pld_prop.raw_count;
          for (std::uint32_t i = 0U; i < pld_count; ++i) {
            pld_snap_tokens[i] = pld_draft_[i];
          }
        }
        if (pld_count > 0U) {
          pld_first_tok = pld_snap_tokens[0];
        }
        // [MODEL:Muse-Glimmer-1.5-30B] Stage 5 (WI5.3): High-confidence long-PLD
        // copy fast path bypasses Tree16 build overhead on verbatim repeats (W4 copy).
        // [MODEL:Muse-Glimmer-1.5-30B] Stage 5.5 (Step 3.1): Cap high-confidence
        // long-PLD fast path to k<=15 (M<=16) and align T<=0.2 check with strong_proposal.
        const bool muse_pld_allow_temp =
            muse15_s55_pld_cap15_disabled()
                ? (is_greedy_tree || sampling_.temperature <= 0.2F)
                : is_greedy_tree;
        if (is_muse_opt_a && !muse15_s5_pld_fastpath_disabled() &&
            dflash_auto_pld_allowed() && pld_cooldown_remaining_ == 0U &&
            pld_match_order >= 6U && pld_count >= 12U && muse_pld_allow_temp) {
          if (in_flight_draft_ahead_.has_value()) {
            drain_in_flight_draft_ahead(false);
          }
          bool pld_handled = false;
          auto pld_out =
              try_advance_prompt_lookup(/*for_mtp=*/false, pld_handled);
          if (pld_handled) {
            return pld_out;
          }
        }
      }
      const std::uint32_t max_w_budget = std::min(
          max_q4_headroom, std::max<std::uint32_t>(4U, remaining_new_tokens));
      const std::uint32_t eff_tree_rows =
          is_muse_opt_a
              ? 16U
              : (is_q4_tree
                     ? q4_verify_budget().choose_width(
                           is_greedy_tree, program().position(), max_w_budget,
                           pld_match_order, pld_count, sampling_.temperature)
                     : 16U);
      const std::uint32_t eff_tree_proposals = eff_tree_rows - 1U;
      if (pt_on) {
        ++pt_.k_hist[eff_tree_proposals];
      }
      RoundCostRecorder cost(backend_.backend_stats_, backend_.stats_mutex_,
                             eff_tree_proposals);
      const bool tree_draft_ahead_allowed =
          (is_q4_tree && !q4_s10_r7_draft_ahead_disabled()) ||
          (is_muse_opt_a && !muse15_s4_draft_ahead_disabled());
      const bool use_draft_ahead_hit =
          tree_draft_ahead_allowed &&
          in_flight_draft_ahead_.has_value() &&
          in_flight_draft_ahead_->validated &&
          pending_draft_common_end_ == 0U &&
          in_flight_draft_ahead_->expected_pos == program().position() &&
          in_flight_draft_ahead_->expected_anchor == anchor_ &&
          in_flight_draft_ahead_->expected_epoch == program().feature_epoch() &&
          in_flight_draft_ahead_->expected_rope_base ==
              draft()->rope_anchor_base() &&
          draft()->tree_draft_head_icb(dflash_vocab_tier()) != nullptr;
      if (!use_draft_ahead_hit && in_flight_draft_ahead_.has_value()) {
        drain_in_flight_draft_ahead(true);
      }
      if (!use_draft_ahead_hit && deferred_commit_icb_ != nullptr &&
          (pending_draft_common_end_ != 0U ||
           !draft()->can_fuse_context_update(program().position(), false))) {
        flush_in_flight_commit();
      }
      const double pt_prep0 = pt_on ? phase_timing::now_us() : 0.0;
      if (!use_draft_ahead_hit) {
        prepare_draft_target();
      }
      const double pt_draft0 = pt_on ? phase_timing::now_us() : 0.0;
      if (pt_on) {
        pt_.add(phase_timing::sp_prepare_draft, pt_draft0 - pt_prep0);
        if (pt_.last_verify_end_us > 0.0)
          pt_.add(phase_timing::sp_verify_to_draft,
                  pt_draft0 - pt_.last_verify_end_us);
      }
      const auto chain_begin = RoundCostRecorder::Clock::now();
      const std::uint32_t base_rope_pos = program().position();
      const std::uint32_t base_kv_pos = program().active_kv_tokens();

      // [MODEL:Qwen3.8-27B] Stage 8B: Keep fast w=8 high-temp draft for both
      // active <think> AND pure non-thinking high-temp requests (e.g. Conc B=1),
      // switching to w=16 only after </think> closes in an actual thinking request.
      const bool disable_nonthink_w8 = []() noexcept {
        const char *v = std::getenv("OMLX_M5_DISABLE_Q27B_NONTHINK_W8");
        return v != nullptr && std::string_view(v) == "1";
      }();
      const bool use_high_temp_w8 =
          !use_opt_a_tree && !is_muse_glimmer_15_30b_config(owner_.config) &&
          (in_thinking_phase_ || (!disable_nonthink_w8 && !saw_thinking_phase_));
      DFlashPreparedProposal draft_prep{};
      if (use_draft_ahead_hit) {
        draft_prep.icb = draft()->tree_draft_head_icb(dflash_vocab_tier());
        draft_prep.anchor = anchor_;
        draft_prep.context_tokens = base_rope_pos;
        draft_prep.width = tree_bridge->draft_width;
        draft_prep.draft_tokens = draft_prep.width - 1U;
        draft_prep.sampling = draft_coupling_key();
        draft_prep.tokens_only = true;
        draft_prep.tree_mode = true;
      } else {
        draft_prep = cost.measure(RoundCostRecorder::draft, [&] {
          return (use_opt_a_tree ||
                  is_muse_glimmer_15_30b_config(owner_.config))
                     ? draft()->prepare_propose_tree_draft(
                           anchor_, base_rope_pos, draft_coupling_key(), true,
                           false, dflash_vocab_tier())
                     : draft()->prepare_propose_tree_draft(
                           anchor_, base_rope_pos, draft_coupling_key(), true,
                           use_high_temp_w8);
        });
      }
      std::uint32_t qwen_cap = eff_tree_rows;
      MetalIcbProfile *verify_icb = cost.measure(RoundCostRecorder::verify, [&] {
        return with_page_pressure([&] {
          return program().prepare_tree_verify_gpu_tokens(
              sampling_, &qwen_cap, eff_tree_rows, tree_ple_async_chain);
        });
      });
      struct TreeVerifyAbortGuard {
        QwenForward &prog;
        bool active = true;
        ~TreeVerifyAbortGuard() {
          if (active)
            prog.abort_verify();
        }
      } tree_verify_guard{program(), true};

      const NativeQwenState::SelectorTreeEdgesParamsHost ep{
          .anchor = anchor_,
          .vocab = std::uint32_t(owner_.config.vocab_size),
          .rank = tree_bridge->selector_rank,
          .top_k = tree_bridge->selector_top_k,
          .width = std::clamp<std::uint32_t>(draft_prep.width, 2U,
                                             tree_bridge->draft_width),
      };
      std::memcpy(tree_bridge->profile.parameter_data.data() +
                      tree_bridge->edges_params_offset,
                  &ep, sizeof(ep));

      const auto ckey = make_target_coupling_key(
          sampling_, SamplingContract::PositionCoupledV1);

      HybridTreeBuildParams bp{};
      bp.anchor = anchor_;
      bp.base_rope_pos = base_rope_pos;
      bp.base_kv_pos = base_kv_pos;
      bp.vocab = std::uint32_t(owner_.config.vocab_size);
      bp.top_k = tree_bridge->selector_top_k;
      bp.max_width = eff_tree_rows;
      bp.max_depth = std::min<std::uint32_t>(15U, remaining_new_tokens - 1U);
      bp.max_children = 4U;
      bp.pld_count = pld_count;
      bp.pld_match_order = pld_match_order;
      bp.pld_from_generated = pld_from_generated;
      bp.pld_raw_count = pld_raw_count;
      for (std::uint32_t i = 0U; i < pld_count; ++i) {
        bp.pld_tokens[i] = pld_snap_tokens[i];
      }
      bp.pld_alt_count = pld_alt_count;
      bp.pld_alt_fork_depth = pld_alt_fork_depth;
      bp.pld_alt_match_order = pld_alt_match_order;
      bp.pld_alt_from_generated = pld_alt_from_generated;
      for (std::uint32_t i = 0U; i < pld_alt_count; ++i) {
        bp.pld_alt_tokens[i] = pld_alt_snap_tokens[i];
      }
      if (use_opt_a_tree) {
        std::array<std::uint32_t, 16> suf_toks{};
        suf_toks.fill(0xFFFFFFFFU);
        for (std::uint32_t i = 0U; i < pld_count && i < 16U; ++i) {
          suf_toks[i] = pld_snap_tokens[i];
        }
        std::array<float, 64> suf_rates{};
        suf_rates.fill(0.0F);
        if (is_muse_opt_a) {
          // [MODEL:Muse-Glimmer-1.5-30B] Stage 5.5 (Step 3.2): Pack 16-depth
          // calibrated intercepts [0..15], pld_alt tokens [16..31], and meta [32..39].
          const std::uint32_t s55_flags = muse15_s55_tree_calib_flags();
          float m_ic[16]{};
          q4_verify_budget().fill_muse_intercepts(is_greedy_tree, m_ic);
          for (std::size_t i = 0; i < 16; ++i) {
            suf_rates[i] = m_ic[i];
          }
          const auto put_u32 = [&](std::size_t idx, std::uint32_t val) {
            float f = 0.0F;
            std::memcpy(&f, &val, sizeof(float));
            suf_rates[idx] = f;
          };
          for (std::size_t i = 0; i < 16; ++i) {
            put_u32(16 + i,
                    (i < pld_alt_count) ? pld_alt_snap_tokens[i] : 0xFFFFFFFFU);
          }
          put_u32(32, pld_alt_count);
          put_u32(33, pld_alt_fork_depth);
          put_u32(34, pld_alt_match_order);
          put_u32(35, pld_alt_from_generated);
          put_u32(36, pld_from_generated);
          put_u32(37, base_kv_pos);
          put_u32(38, in_thinking_phase_ ? 1U : 0U);
          put_u32(39, s55_flags);
        }
        tree_bridge->suffix_tokens_ptr->write(
            std::as_bytes(std::span(suf_toks)));
        tree_bridge->suffix_scores_ptr->write(
            std::as_bytes(std::span(suf_rates)));

        Qwen4HybridTreeBuildParams q4_bp{};
        q4_bp.temp = sampling_.temperature;
        q4_bp.top_p = sampling_.top_p;
        q4_bp.min_p = sampling_.min_p;
        q4_bp.sample_top_k = sampling_.top_k;
        q4_bp.selector_top_k = tree_bridge->selector_top_k;
        q4_bp.greedy = is_greedy_tree ? 1U : 0U;
        q4_bp.seed_lo = std::uint32_t(ckey.seed & 0xFFFFFFFFULL);
        q4_bp.seed_hi = std::uint32_t(ckey.seed >> 32ULL);
        q4_bp.step_index = tree_step_index_++;
        q4_bp.tree_width = eff_tree_rows;
        q4_bp.max_depth = std::clamp<std::uint32_t>(
            std::min<std::uint32_t>(draft_prep.width, remaining_new_tokens),
            2U, is_muse_opt_a ? 16U : 8U);
        q4_bp.max_rows =
            detail::q4_s10_r6_tree_opt_enabled() ? 16U : (16U | 0x80000000U);
        q4_bp.draft_vocab_size = std::uint32_t(owner_.config.vocab_size);
        q4_bp.suffix_len = std::min<std::uint32_t>(pld_count, 16U);
        q4_bp.anchor = anchor_;
        q4_bp.base_pos = base_rope_pos;
        q4_bp.base_kv_pos = base_kv_pos;
        q4_bp.suffix_match_order = pld_match_order;
        q4_verify_budget().fill_build_params(is_greedy_tree, q4_bp);
        q4_bp.min_branch_prob = 0.02F;
        q4_bp.suffix_prior_weight = q4_verify_budget().suffix_prior_weight(
            is_greedy_tree, sampling_.temperature, pld_match_order);
        q4_bp.suffix_prior_cap = 0.992F;
        q4_bp.max_tree_depth =
            std::min<std::uint32_t>(15U, remaining_new_tokens - 1U);
        q4_bp.suffix_emp_packed = pld_emp_packed;
        std::memcpy(tree_bridge->profile.parameter_data.data() +
                        tree_bridge->build_params_offset,
                    &q4_bp, sizeof(q4_bp));
      } else {
        bp.temperature = sampling_.temperature;
        bp.top_p = sampling_.top_p;
        bp.min_p = sampling_.min_p;
        bp.gumbel_sigma = []() noexcept {
          if (const char *v = std::getenv("OMLX_M5_Q27B_TREE_SIGMA")) {
            const float sv = std::strtof(v, nullptr);
            if (std::isfinite(sv) && sv >= 0.05F) {
              return sv;
            }
          }
          return 1.20F;
        }();
        bp.sample_top_k = sampling_.top_k;
        const bool disable_short_4gram = []() noexcept {
          const char *v = std::getenv("OMLX_M5_DISABLE_Q27B_PLD_4GRAM_SHORT");
          return v != nullptr && std::string_view(v) == "1";
        }();
        const bool enable_stage8_scoring = []() noexcept {
          const char *off = std::getenv("OMLX_M5_DISABLE_Q27B_STAGE8_TREE");
          if (off != nullptr && std::string_view(off) == "1") {
            return false;
          }
          const char *on = std::getenv("OMLX_M5_ENABLE_Q27B_STAGE8_SCORING");
          return on != nullptr && std::string_view(on) == "1";
        }();
        const bool disable_wi83_pld = []() noexcept {
          const char *off8 = std::getenv("OMLX_M5_DISABLE_Q27B_STAGE8_TREE");
          if (off8 != nullptr && std::string_view(off8) == "1") {
            return true;
          }
          const char *off = std::getenv("OMLX_M5_DISABLE_Q27B_WI83_PLD");
          return off != nullptr && std::string_view(off) == "1";
        }();
        const bool high_temp_pld_gate =
            in_thinking_phase_ ||
            (use_high_temp_w8 && sampling_.temperature >= 0.4F);
        bp.dflash_max_depth =
            std::clamp<std::uint32_t>(ep.width - 1U, 1U, 15U) |
            (disable_short_4gram ? 0x100U : 0U) |
            (!enable_stage8_scoring ? 0x200U : 0U) |
            (disable_wi83_pld ? 0x400U : 0U) |
            (high_temp_pld_gate ? 0x800U : 0U) |
            (disable_sam_pld ? 0x1000U : 0U);
        bp.seed = ckey.seed;
        bp.purpose = ckey.purpose;
        std::memcpy(tree_bridge->profile.parameter_data.data() +
                        tree_bridge->build_params_offset,
                    &bp, sizeof(bp));
      }
      tree_bridge->profile.parameters.write("step",
                                            tree_bridge->profile.parameter_data);

      const std::uint32_t max_emit =
          std::min<std::uint32_t>(eff_tree_rows, remaining_new_tokens);
      auto select_prep = cost.measure(RoundCostRecorder::sampling, [&] {
        return use_opt_a_tree
                   ? verifier()->prepare_select_tree_q4(
                         eff_tree_rows, max_emit,
                         is_q4_tree ? program().current_tree_write_slot() : 0U,
                         true)
                   : verifier()->prepare_select_tree16(max_emit, true);
      });

      MetalIcbProfile *commit_icb = std::exchange(deferred_commit_icb_, nullptr);
      const bool commit_other =
          std::exchange(deferred_commit_other_timed_, false);
      const double pt_sub0 = pt_on ? phase_timing::now_us() : 0.0;
      const bool single_model_arb_ahead =
          owner_.gpu_arbiter == nullptr ||
          owner_.gpu_arbiter->registered_model_count() <= 1U;
      const bool run_ahead_pipeline =
          !tree_ple_async_chain && !program().has_sparse_cold_kv() &&
          tree_draft_ahead_allowed && draft()->supports_tree_draft_ahead();
      // [MODEL:Qwen4-35B-A3B] Stage 9-1(a): hardware GPU timestamps for CB1 ICB batch.
      const bool want_cb1_ts =
          !tree_ple_async_chain && use_opt_a_tree &&
          !q4_s10_cb1_gpu_ts_disabled();
      MetalSubmission batch_sub{};
      double ahead_prev_gpu_ms = 0.0;
      std::uint64_t ahead_prev_dispatches = 0;
      std::uint32_t ahead_prev_rows = 0U;
      if (tree_ple_async_chain) {
        const std::uint32_t ple_split_idx =
            program().prepared_verify_ple_split_index().value_or(0U);
        std::array<MetalIcbProfile *, 3> pre_arr{};
        std::size_t pre_count = 0U;
        if (commit_icb != nullptr) {
          pre_arr[pre_count++] = commit_icb;
        }
        pre_arr[pre_count++] = draft_prep.icb;
        pre_arr[pre_count++] = &(*tree_bridge->profile.icb);
        std::array<MetalIcbProfile *, 1> post_arr{select_prep.icb};
        auto &prog_ref = program();
        std::function<void()> on_sub_fn;
        if (commit_icb == nullptr && q4_s10_mmap_ple_overlap_enabled()) {
          const auto anchor_hint = prog_ref.capture_ple_anchor_hint(anchor_);
          if (anchor_hint.prior_len > 0U) {
            on_sub_fn = [&prog_ref, anchor_hint]() {
              const std::array<PackedPleAnchorHint, 1> hints{anchor_hint};
              prog_ref.prefault_ple_anchor_hints(hints);
            };
          }
        }
        batch_sub = owner_.context.replay_icb_batch_with_async_host_stage(
            std::span<MetalIcbProfile *const>(pre_arr.data(), pre_count),
            *verify_icb, ple_split_idx, post_arr,
            [&]() {
              prog_ref.stage_ple_tree_from_gpu_tokens(eff_tree_rows,
                                                      base_rope_pos);
            },
            std::move(on_sub_fn));
        {
          std::scoped_lock lock(backend_.stats_mutex_);
          ++backend_.backend_stats_.spec_ple_async_chain_rounds;
        }
      } else if (run_ahead_pipeline) {
        auto pend_main =
            (commit_icb != nullptr)
                ? owner_.context.replay_icb_batch_async(
                      std::array<MetalIcbProfile *, 5>{
                          commit_icb, draft_prep.icb,
                          &(*tree_bridge->profile.icb), verify_icb,
                          select_prep.icb},
                      want_cb1_ts)
                : owner_.context.replay_icb_batch_async(
                      std::array<MetalIcbProfile *, 4>{
                          draft_prep.icb, &(*tree_bridge->profile.icb),
                          verify_icb, select_prep.icb},
                      want_cb1_ts);

        if (use_draft_ahead_hit) {
          auto ahead_prev = std::move(*in_flight_draft_ahead_);
          in_flight_draft_ahead_.reset();
          auto ahead_sub =
              owner_.context.wait_submission(std::move(ahead_prev.pending));
          ahead_prev_gpu_ms = ahead_sub.timing.gpu_ms;
          ahead_prev_dispatches = ahead_sub.dispatch_count;
          ahead_prev_rows = ahead_prev.committed_count;
          draft()->record_ahead_projection(ahead_prev.base_pos,
                                           ahead_prev.expected_pos);
        }

        const bool can_launch_next_ahead =
            single_model_arb_ahead && program().feature_epoch() != 0ULL &&
            remaining_new_tokens >= 2U &&
            (base_rope_pos + max_emit) <= max_context_u32 &&
            draft()->will_keep_rope_anchor_for(base_rope_pos + max_emit);
        if (can_launch_next_ahead) {
          auto ahead_prep = draft()->prepare_tree_draft_ahead(
              max_emit, base_rope_pos,
              is_q4_tree ? (program().current_tree_write_slot() * 16U) : 0U);
          auto pend_ahead = owner_.context.replay_icb_batch_async(
              std::array<MetalIcbProfile *, 2>{ahead_prep.patch_icb,
                                               ahead_prep.trunk_icb});
          in_flight_draft_ahead_ = InFlightDraftAhead{
              .pending = std::move(pend_ahead),
              .base_pos = base_rope_pos,
              .ctx_cap = ahead_prep.ctx_cap,
              .validated = false,
          };
        }

        batch_sub = owner_.context.wait_submission(std::move(pend_main));
      } else if (program().has_sparse_cold_kv()) {
        const MetalSubmission pre_sub =
            (commit_icb != nullptr)
                ? owner_.context.replay_icb_batch(
                      std::array<MetalIcbProfile *, 3>{
                          commit_icb, draft_prep.icb,
                          &(*tree_bridge->profile.icb)})
                : owner_.context.replay_icb_batch(
                      std::array<MetalIcbProfile *, 2>{
                          draft_prep.icb, &(*tree_bridge->profile.icb)});
        const MetalSubmission ver_sub = program().execute_prepared_verify_sparse();
        const MetalSubmission sel_sub =
            owner_.context.replay_icb(*select_prep.icb);
        batch_sub = pre_sub;
        batch_sub.timing.gpu_ms += ver_sub.timing.gpu_ms + sel_sub.timing.gpu_ms;
        batch_sub.timing.wall_ms += ver_sub.timing.wall_ms + sel_sub.timing.wall_ms;
        batch_sub.dispatch_count += ver_sub.dispatch_count + sel_sub.dispatch_count;
        batch_sub.shared_event_value = sel_sub.shared_event_value;
      } else {
        batch_sub =
            (commit_icb != nullptr)
                ? owner_.context.replay_icb_batch(
                      std::array<MetalIcbProfile *, 5>{
                          commit_icb, draft_prep.icb,
                          &(*tree_bridge->profile.icb), verify_icb,
                          select_prep.icb},
                      want_cb1_ts)
                : owner_.context.replay_icb_batch(
                      std::array<MetalIcbProfile *, 4>{
                          draft_prep.icb, &(*tree_bridge->profile.icb),
                          verify_icb, select_prep.icb},
                      want_cb1_ts);
      }
      const double pt_sub1 = pt_on ? phase_timing::now_us() : 0.0;
      flush_in_flight_commit();
      const double pt_flush1 = pt_on ? phase_timing::now_us() : 0.0;

      const std::size_t cb1_base_idx = (commit_icb != nullptr) ? 1U : 0U;
      const bool has_cb1_ts =
          want_cb1_ts &&
          batch_sub.profile_gpu_ms.size() == (cb1_base_idx + 4U) &&
          batch_sub.profile_gpu_ms[cb1_base_idx + 2U] > 0.0;
      const double cb1_gpu_ms = batch_sub.timing.gpu_ms;
      const double est_draft_ms =
          is_q4_tree
              ? (1.15 + 0.030 * double(draft_prep.draft_tokens))
              : (is_muse_opt_a
                     ? (std::max(2.4, owner_.spec_controller.ema_draft_base_ms()) +
                        0.030 * double(draft_prep.draft_tokens))
                     : (std::max(1.8, owner_.spec_controller.ema_draft_base_ms()) +
                        0.030 * double(draft_prep.draft_tokens)));
      const double est_cb1_draft_gpu_ms =
          use_draft_ahead_hit ? 0.60 : std::max(0.10, est_draft_ms - 0.30);
      const double commit_gpu_share =
          has_cb1_ts
              ? ((commit_icb != nullptr) ? batch_sub.profile_gpu_ms[0] : 0.0)
              : ((commit_icb != nullptr && cb1_gpu_ms > 0.0)
                     ? std::min(last_commit_gpu_ms_, cb1_gpu_ms * 0.05)
                     : 0.0);
      if (commit_icb != nullptr) {
        if (pt_on) {
          pt_.add(phase_timing::sp_commit_gpu, commit_gpu_share * 1000.0);
        }
        std::scoped_lock lock(backend_.stats_mutex_);
        auto &stats = backend_.backend_stats_;
        stats.spec_commit_gpu_ms += commit_gpu_share;
        if (commit_other && cb1_gpu_ms > 0.0) {
          ++stats.spec_gpu_timed_rounds;
        }
      }
      const double batch_wall_ms =
          pt_on ? ((pt_sub1 - pt_sub0) * 1e-3) : batch_sub.timing.wall_ms;
      const double cb1_avail_gpu_ms = std::max(0.0, cb1_gpu_ms - commit_gpu_share);
      const double cb1_tree_bridge_gpu_ms =
          has_cb1_ts ? batch_sub.profile_gpu_ms[cb1_base_idx + 1U] : 0.0;
      const double cb1_draft_gpu_share =
          has_cb1_ts
              ? (batch_sub.profile_gpu_ms[cb1_base_idx + 0U] +
                 cb1_tree_bridge_gpu_ms)
              : (cb1_avail_gpu_ms > 0.0
                     ? std::min(est_cb1_draft_gpu_ms,
                                cb1_avail_gpu_ms *
                                    (use_draft_ahead_hit ? 0.25 : 0.45))
                     : 0.0);
      const double draft_gpu_share = ahead_prev_gpu_ms + cb1_draft_gpu_share;
      const double select_gpu_share =
          has_cb1_ts
              ? batch_sub.profile_gpu_ms[cb1_base_idx + 3U]
              : (cb1_avail_gpu_ms > 0.0
                     ? std::min(0.14,
                                (cb1_avail_gpu_ms - cb1_draft_gpu_share) * 0.05)
                     : 0.0);
      const double verify_gpu_share =
          has_cb1_ts
              ? batch_sub.profile_gpu_ms[cb1_base_idx + 2U]
              : std::max(0.0, cb1_avail_gpu_ms - cb1_draft_gpu_share -
                                  select_gpu_share);

      DFlash2DraftResult proposal{};
      if (use_draft_ahead_hit) {
        proposal.submission.timing.gpu_ms = draft_gpu_share;
        proposal.submission.dispatch_count =
            batch_sub.dispatch_count + ahead_prev_dispatches;
        proposal.context_rows_projected = ahead_prev_rows;
        proposal.context_rows_launched = ahead_prev_rows;
        proposal.width = draft_prep.width;
        proposal.gpu_selector = true;
      } else {
        MetalSubmission draft_sub{};
        draft_sub.timing.gpu_ms = draft_gpu_share;
        draft_sub.dispatch_count = batch_sub.dispatch_count;
        proposal = cost.measure(RoundCostRecorder::draft, [&] {
          return draft()->finish_propose(std::move(draft_prep), true, draft_sub);
        });
      }

      const double chained_wall_ms =
          RoundCostRecorder::milliseconds(chain_begin);
      const double subtracted_non_verify_ms =
          cb1_avail_gpu_ms > 0.0
              ? (commit_gpu_share + cb1_draft_gpu_share + select_gpu_share)
              : std::min(est_cb1_draft_gpu_ms, chained_wall_ms * 0.45);
      const double chained_total_batch_ms =
          est_draft_ms + std::max(0.1, chained_wall_ms - subtracted_non_verify_ms);
      const double split_draft_ms = std::min(
          est_draft_ms, std::max(0.05, chained_wall_ms - 0.1));
      const double cur_draft_ms = cost.phase_ms(RoundCostRecorder::draft);
      const double added_draft_ms = std::max(0.0, split_draft_ms - cur_draft_ms);
      if (added_draft_ms > 0.0) {
        cost.add_draft(added_draft_ms);
      }
      cost.add_verify(std::max(0.0, batch_wall_ms - commit_gpu_share -
                                        cb1_draft_gpu_share - select_gpu_share));

      MetalSubmission ver_sub = batch_sub;
      ver_sub.timing.gpu_ms = verify_gpu_share;
      step_ = program().finish_prepared_verify(eff_tree_rows, std::move(ver_sub));
      if (!step_.moe_unique_experts_per_layer.empty()) {
        moe_unique_dbg_.record(eff_tree_rows,
                               step_.moe_unique_experts_per_layer);
      }
      tree_verify_guard.active = false;
      const double pt_sel0 = pt_on ? phase_timing::now_us() : 0.0;
      TargetGpuVerifyDecision preselected{};
      if (!is_hard_aborted() && !is_soft_stopped()) {
        MetalSubmission sel_sub{};
        sel_sub.timing.gpu_ms = select_gpu_share;
        try {
          preselected = cost.measure(RoundCostRecorder::sampling, [&] {
            return use_opt_a_tree
                       ? verifier()->finish_prepared_select_tree_q4(
                             std::move(select_prep), true, std::move(sel_sub))
                       : verifier()->finish_prepared_select_tree16(
                             std::move(select_prep), true, std::move(sel_sub));
          });
        } catch (...) {
          program().abort_verify();
          throw;
        }
      }
      if (pt_on) {
        const double pt_fin1 = phase_timing::now_us();
        const double sel_host_us = pt_fin1 - pt_sel0;
        const double net_host_us =
            std::max(0.0, (pt_fin1 - pt_draft0) - (pt_flush1 - pt_sub1) -
                              sel_host_us);
        const double draft_host_us =
            std::min(split_draft_ms * 1000.0, net_host_us);
        pt_.add(phase_timing::sp_draft_host, draft_host_us);
        pt_.add(phase_timing::sp_draft_gpu,
                proposal.submission.timing.gpu_ms * 1000.0);
        pt_.add(phase_timing::sp_draft_cb1_gpu, cb1_draft_gpu_share * 1000.0);
        pt_.add(phase_timing::sp_draft_cb2_gpu, ahead_prev_gpu_ms * 1000.0);
        if (has_cb1_ts) {
          pt_.add(phase_timing::sp_tree_bridge_gpu,
                  cb1_tree_bridge_gpu_ms * 1000.0);
        }
        pt_.add(phase_timing::sp_verify_host,
                std::max(0.0, net_host_us - draft_host_us));
        pt_.add(phase_timing::sp_select, sel_host_us);
        pt_.add(phase_timing::sp_select_gpu, select_gpu_share * 1000.0);
        pt_.add(phase_timing::sp_verify_gpu, verify_gpu_share * 1000.0);
        if (batch_sub.timing.host_commit_s > 0.0 &&
            batch_sub.timing.gpu_start_s >= batch_sub.timing.host_commit_s) {
          pt_.add(phase_timing::sp_verify_queue,
                  (batch_sub.timing.gpu_start_s -
                   batch_sub.timing.host_commit_s) *
                      1e6);
        }
        if (batch_sub.timing.gpu_end_s > 0.0 &&
            batch_sub.timing.host_wake_s >= batch_sub.timing.gpu_end_s) {
          pt_.add(phase_timing::sp_verify_wake,
                  (batch_sub.timing.host_wake_s - batch_sub.timing.gpu_end_s) *
                      1e6);
        }
        pt_.add(phase_timing::sp_flush_commit, pt_flush1 - pt_sub1);
        pt_.last_verify_end_us = pt_fin1;
      }
      record_spec_step(eff_tree_proposals, eff_tree_proposals);

      {
        std::scoped_lock lock(backend_.stats_mutex_);
        auto &stats = backend_.backend_stats_;
        ++stats.spec_rounds;
        if (owner_.slot_speculative && draft() != nullptr) {
          if (is_using_v2_draft()) {
            ++stats.spec_draft_v2_rounds;
          } else {
            ++stats.spec_draft_v1_rounds;
          }
        }
        ++stats.spec_target_verify_calls;
        stats.spec_proposal_tokens += eff_tree_proposals;
        stats.short_matrix_calls +=
            proposal.short_matrix_calls + step_.short_matrix_calls;
        stats.short_lane_calls +=
            proposal.short_lane_calls + step_.short_lane_calls;
        stats.spec_context_rows_projected += proposal.context_rows_projected;
        stats.spec_context_rows_reused += proposal.context_rows_reused;
        stats.spec_context_rows_launched += proposal.context_rows_launched;
        stats.spec_host_read_bytes += step_.host_read_bytes +
                                      proposal.host_read_bytes +
                                      preselected.host_read_bytes;
        stats.spec_draft_gpu_ms += proposal.submission.timing.gpu_ms;
        stats.spec_verify_gpu_ms += step_.submission.timing.gpu_ms;
        stats.spec_verify_selector_gpu_ms += preselected.submission.timing.gpu_ms;
        stats.actual_t = stats.actual_m = eff_tree_rows;
        stats.actual_k = eff_tree_proposals;
      }

      if (is_hard_aborted()) {
        drain_in_flight_draft_ahead(false);
        program().abort_verify();
        program().flush_deferred_gdn_tree_state();
        return ExecutionResult{.kind = EventKind::aborted,
                               .finish_reason = "cancelled"};
      }
      if (is_soft_stopped()) {
        program().abort_verify();
        return handle_soft_stop();
      }

      if (use_opt_a_tree) {
        std::array<SpecTreeRow, 16> rows_arr{};
        std::array<Qwen4TreeNodeObs, 16> obs_arr{};
        const auto q_hb = program().tree_handoff_buffers();
        if (q_hb.tree_rows != nullptr && tree_bridge->tree_obs_ptr != nullptr) {
          auto rv = q_hb.tree_rows->view(0, 16ULL * sizeof(SpecTreeRow));
          auto ov = tree_bridge->tree_obs_ptr->view(
              0, 16ULL * sizeof(Qwen4TreeNodeObs));
          std::memcpy(rows_arr.data(), rv.data(), rv.size());
          std::memcpy(obs_arr.data(), ov.data(), ov.size());
          q4_verify_budget().observe_round(
              is_greedy_tree, eff_tree_rows, rows_arr, obs_arr,
              preselected.accepted_path);
          if (detail::dump_q4_tree_stats_enabled()) {
            q4_tree_dump_.last_greedy = is_greedy_tree;
            ++q4_tree_dump_.rounds;
            for (std::size_t wi = 0; wi < Qwen4VerifyBudget::kWidths.size(); ++wi) {
              if (eff_tree_rows == Qwen4VerifyBudget::kWidths[wi]) {
                ++q4_tree_dump_.w_hist[wi];
                break;
              }
            }
            if (pld_match_order >= 4U) ++q4_tree_dump_.pld_mo4;
            if (pld_match_order >= 8U) ++q4_tree_dump_.pld_mo8;
            if (pld_match_order >= 12U) ++q4_tree_dump_.pld_mo12;
            q4_tree_dump_.sum_pld_cnt += pld_count;
            std::uint64_t rdeg = 0, md = 0;
            float q_d0 = -1.0F, q_d1 = -1.0F;
            for (std::uint32_t r = 1U; r < eff_tree_rows; ++r) {
              if ((obs_arr[r].pos_and_flags & 0x80000000U) == 0U) continue;
              md = std::max<std::uint64_t>(md, rows_arr[r].depth);
              if (rows_arr[r].parent == 0U) {
                ++rdeg;
                const std::uint32_t dord = (obs_arr[r].pos_and_flags >> 21U) & 0x7U;
                if (dord == 0U) q_d0 = obs_arr[r].q_prob;
                else if (dord == 1U) q_d1 = obs_arr[r].q_prob;
              }
            }
            if (rdeg >= 2ULL) {
              ++q4_tree_dump_.multi_child_root;
              if (q_d0 >= 0.0F && q_d1 > q_d0 + 1e-4F) {
                ++q4_tree_dump_.gumbel_inversions;
              }
            }
            q4_tree_dump_.sum_root_deg += rdeg;
            q4_tree_dump_.sum_max_depth += md;
            const std::size_t plen = preselected.accepted_path.size();
            q4_tree_dump_.sum_al += plen;
            if (!preselected.accepted_path.empty()) {
              const std::uint32_t last_s = preselected.accepted_path.back();
              if (last_s < 16U) {
                ++q4_tree_dump_.slot_hit_hist[last_s];
                ++q4_tree_dump_.acc_depth_hist[std::min<std::size_t>(rows_arr[last_s].depth, 15U)];
              }
            }
          }
        }
      }

      const auto &verified = preselected.verification;
      if (pld_count > 0U && !verified.licensed_outputs.empty() &&
          slot_ < owner_.slot_pld_drafters.size()) {
        if (!disable_sam_pld) {
          owner_.pld_drafter_at(slot_).observe_tree_round(
              pld_match_order,
              std::span<const std::uint32_t>(pld_snap_tokens.data(), pld_count),
              verified.licensed_outputs);
        } else if (std::uint32_t(verified.licensed_outputs[0]) !=
                   pld_first_tok) {
          std::array<std::uint32_t, PromptLookupDrafter::kFallbackN> pld_ctx{};
          const std::size_t take_n = std::min<std::size_t>(
              committed_tokens_.size(), PromptLookupDrafter::kFallbackN - 1U);
          const std::size_t tail_off = committed_tokens_.size() - take_n;
          for (std::size_t i = 0U; i < take_n; ++i) {
            pld_ctx[i] = committed_tokens_[tail_off + i];
          }
          pld_ctx[take_n] = anchor_;
          owner_.pld_drafter_at(slot_).record_rejection(
              std::span<const std::uint32_t>(pld_ctx).first(take_n + 1U),
              pld_first_tok);
        }
      }
      const double pt_commit_ms0 = cost.phase_ms(RoundCostRecorder::replay);
      auto count = publisher_.preview_count(verified.licensed_outputs);
      if (controls_ && count > 0U) {
        auto probe_ctrl = *controls_;
        for (std::size_t i = 0U; i < count; ++i) {
          probe_ctrl.accept(verified.licensed_outputs[i]);
          if (probe_ctrl.forced_token().has_value() ||
              (probe_ctrl.in_thinking() &&
               probe_ctrl.needs_intervention_within(1U))) {
            count = i + 1U;
            break;
          }
        }
      }
      const bool terminal_round =
          (count < verified.licensed_outputs.size()) ||
          (produced_ + count >= std::uint32_t(request_.max_new_tokens));
      const bool selector_timed = preselected.submission.timing.gpu_ms > 0.0;
      const bool other_timed =
          step_.submission.timing.gpu_ms > 0.0 && selector_timed &&
          proposal.submission.timing.gpu_ms > 0.0;
      const bool need_kv_evict_sync =
          owner_.kv_accel_resolution.p1_actkv_enabled &&
          program().kv_page_pool() != nullptr &&
          program().kv_page_pool()->active_kv_tokens() + std::uint32_t(count) >
              owner_.kv_accel_resolution.resolved_budget_tokens;
      // [MODEL:Qwen3.8-27B] Critical page-release guard: if accepted path stops
      // in an earlier 64-token page than row 15, finish_commit_tree_prefix
      // frees the tail page, so KV compaction must complete before page reuse.
      const bool kv_compact_needs_sync =
          (count > 1U) &&
          (((base_kv_pos + std::uint32_t(count) - 1U) >> 6U) <
           ((base_kv_pos + eff_tree_rows - 1U) >> 6U));
      const bool single_model_arb =
          owner_.gpu_arbiter == nullptr ||
          owner_.gpu_arbiter->registered_model_count() <= 1U;
      const bool defer_gdn_fold = (is_q4_tree && !is_muse_opt_a) && !terminal_round;
      MetalIcbProfile *async_commit_icb = nullptr;
      if (!terminal_round && !need_kv_evict_sync && !kv_compact_needs_sync &&
          count > 0 && single_model_arb) {
        async_commit_icb = cost.measure(RoundCostRecorder::replay, [&] {
          return program().prepare_commit_tree_prefix(std::uint32_t(count),
                                                      defer_gdn_fold);
        });
      }
      if (async_commit_icb != nullptr) {
        if (q27b_defer_commit_chain_enabled() ||
            in_flight_draft_ahead_.has_value()) {
          (void)cost.measure(RoundCostRecorder::replay, [&] {
            return program().finish_commit_tree_prefix(std::uint32_t(count),
                                                       true, defer_gdn_fold);
          });
          deferred_commit_icb_ = async_commit_icb;
          deferred_commit_other_timed_ = other_timed;
        } else {
          auto pend_c = cost.measure(RoundCostRecorder::replay, [&] {
            return owner_.context.replay_icb_async(*async_commit_icb);
          });
          (void)cost.measure(RoundCostRecorder::replay, [&] {
            return program().finish_commit_tree_prefix(std::uint32_t(count),
                                                       true, defer_gdn_fold);
          });
          in_flight_commit_ = InFlightCommit{
              .pending = std::move(pend_c),
              .other_phases_gpu_timed = other_timed};
        }
        cost.mark_committed(std::uint32_t(count));
        std::scoped_lock lock(backend_.stats_mutex_);
        auto &stats = backend_.backend_stats_;
        ++stats.spec_replay_calls;
        const std::size_t acc_n =
            std::min(count, std::size_t(verified.accepted_proposals));
        stats.spec_accepted_tokens += acc_n;
        ++stats.spec_accept_hist[std::min<std::size_t>(
            acc_n, stats.spec_accept_hist.size() - 1U)];
      } else {
        auto commit = cost.measure(RoundCostRecorder::replay, [&] {
          auto *icb = program().prepare_commit_tree_prefix(std::uint32_t(count),
                                                           defer_gdn_fold);
          (void)icb;
          return program().finish_commit_tree_prefix(std::uint32_t(count),
                                                     false, defer_gdn_fold);
        });
        if (commit.timing.gpu_ms > 0.0) {
          last_commit_gpu_ms_ = commit.timing.gpu_ms;
        }
        cost.mark_committed(std::uint32_t(count));
        std::scoped_lock lock(backend_.stats_mutex_);
        auto &stats = backend_.backend_stats_;
        ++stats.spec_replay_calls;
        if (other_timed && (count == 0 || commit.timing.gpu_ms > 0))
          ++stats.spec_gpu_timed_rounds;
        const std::size_t acc_n =
            std::min(count, std::size_t(verified.accepted_proposals));
        stats.spec_accepted_tokens += acc_n;
        ++stats.spec_accept_hist[std::min<std::size_t>(
            acc_n, stats.spec_accept_hist.size() - 1U)];
        stats.spec_commit_gpu_ms += commit.timing.gpu_ms;
        if (pt_on)
          pt_.add(phase_timing::sp_commit_gpu, commit.timing.gpu_ms * 1000.0);
      }
      if (pt_on) {
        ++pt_.accept_hist[std::min<std::size_t>(
            std::min(count, std::size_t(verified.accepted_proposals)), 15U)];
        pt_.add(phase_timing::sp_commit,
                (cost.phase_ms(RoundCostRecorder::replay) - pt_commit_ms0) *
                    1000.0);
      }
      const double pt_book0 = pt_on ? phase_timing::now_us() : 0.0;
      const std::size_t acc_n =
          std::min(count, std::size_t(verified.accepted_proposals));
      {
        auto &rstats = request_stats_;
        const bool eligible =
            count == verified.licensed_outputs.size() &&
            (!controls_ || !controls_->needs_intervention_within(16U));
        if (rstats.draft_proposed == 0U) {
          rstats.draft_first_projected = proposal.context_rows_projected;
          rstats.draft_first_reused = proposal.context_rows_reused;
          rstats.first_draft_positions.observe(eff_tree_proposals,
                                               verified.accepted_proposals,
                                               verified.used_correction,
                                               eligible);
        }
        rstats.draft_positions.observe(eff_tree_proposals,
                                       verified.accepted_proposals,
                                       verified.used_correction, eligible);
        if (in_thinking_phase_ || (controls_ && controls_->in_thinking())) {
          rstats.thinking_draft_positions.observe(eff_tree_proposals,
                                                  verified.accepted_proposals,
                                                  verified.used_correction,
                                                  eligible);
        }
        rstats.draft_proposed += eff_tree_proposals;
        rstats.draft_accepted += acc_n;
        rstats.draft_committed += count;
        rstats.max_verify_rows =
            std::max<std::uint32_t>(rstats.max_verify_rows, eff_tree_rows);
        rstats.async_commits += (async_commit_icb != nullptr);
        rstats.speculative_wall_ms += cost.wall_ms();
        rstats.draft_wall_ms += cost.phase_ms(RoundCostRecorder::draft);
        rstats.verify_wall_ms += cost.phase_ms(RoundCostRecorder::verify);
        rstats.selector_wall_ms += cost.phase_ms(RoundCostRecorder::sampling);
        rstats.replay_wall_ms += cost.phase_ms(RoundCostRecorder::replay);
      }

      std::vector<std::uint32_t> committed_step;
      committed_step.reserve(count);
      if (count > 0U) {
        committed_step.push_back(anchor_);
        for (std::size_t i = 1U; i < count; ++i) {
          committed_step.push_back(
              std::uint32_t(verified.licensed_outputs[i - 1U]));
        }
      }
      on_decode_settled(committed_step,
                        /*allow_sync_kv_boundary=*/(async_commit_icb == nullptr));
      const bool unclipped =
          (count == verified.licensed_outputs.size()) &&
          (produced_ + count < std::uint32_t(request_.max_new_tokens));
      const double obs_draft_ms = est_draft_ms;
      const double obs_verify_ms =
          std::max(0.1, chained_total_batch_ms - obs_draft_ms);
      if (!use_opt_a_tree) {
        owner_.spec_controller.observe_round(
            slot_, eff_tree_proposals, verified.accepted_proposals, unclipped,
            obs_draft_ms, obs_verify_ms,
            cost.phase_ms(RoundCostRecorder::sampling) +
                cost.phase_ms(RoundCostRecorder::replay),
            eff_tree_rows, proposal.context_rows_projected > 16U);
      }

      if (is_hard_aborted()) {
        drain_in_flight_draft_ahead(false);
        drain_in_flight_commit();
        program().flush_deferred_gdn_tree_state();
        return ExecutionResult{.kind = EventKind::aborted,
                               .finish_reason = "cancelled"};
      }
      if (is_soft_stopped()) {
        return handle_soft_stop();
      }
      const double pt_pub0 = pt_on ? phase_timing::now_us() : 0.0;
      if (pt_on)
        pt_.add(phase_timing::sp_bookkeep, pt_pub0 - pt_book0);
      const bool stopped = cost.measure(RoundCostRecorder::publish, [&] {
        for (std::size_t i = 0; i < count; ++i)
          if (!publish_token(verified.licensed_outputs[i]))
            return true;
        if (produced_ + count == std::uint32_t(request_.max_new_tokens))
          publisher_.finish();
        return false;
      });
      if (pt_on)
        pt_.add(phase_timing::sp_publish, phase_timing::now_us() - pt_pub0);
      cost.finish(std::uint32_t(count));
      const bool ahead_exact_match =
          in_flight_draft_ahead_.has_value() &&
          !preselected.compact_cpu_fallback &&
          count == verified.licensed_outputs.size() && count >= 1U &&
          count <= in_flight_draft_ahead_->ctx_cap &&
          std::uint32_t(verified.licensed_outputs.at(count - 1U)) <
              std::uint32_t(owner_.config.vocab_size);
      if (stopped) {
        drain_in_flight_draft_ahead(false);
        flush_in_flight_commit();
        program().flush_deferred_gdn_tree_state();
        return ExecutionResult{.finish_reason = "stop"};
      }
      produced_ += std::uint32_t(count);
      anchor_ = std::uint32_t(verified.licensed_outputs.at(count - 1));
      if (produced_ == std::uint32_t(request_.max_new_tokens)) {
        if (in_flight_draft_ahead_.has_value()) {
          in_flight_draft_ahead_->validated = ahead_exact_match;
          in_flight_draft_ahead_->expected_pos =
              base_rope_pos + std::uint32_t(count);
          drain_in_flight_draft_ahead(ahead_exact_match);
        }
        flush_in_flight_commit();
        program().flush_deferred_gdn_tree_state();
        publisher_.finish();
        return ExecutionResult{};
      }
      if (in_flight_draft_ahead_.has_value()) {
        if (ahead_exact_match && !terminal_round) {
          in_flight_draft_ahead_->validated = true;
          in_flight_draft_ahead_->expected_pos =
              base_rope_pos + std::uint32_t(count);
          in_flight_draft_ahead_->expected_anchor = anchor_;
          in_flight_draft_ahead_->expected_epoch = program().feature_epoch();
          in_flight_draft_ahead_->expected_rope_base =
              draft()->rope_anchor_base();
          in_flight_draft_ahead_->committed_count = std::uint32_t(count);
        } else {
          drain_in_flight_draft_ahead(ahead_exact_match);
        }
      }
      return std::nullopt;
    }

    if (in_flight_draft_ahead_.has_value()) {
      drain_in_flight_draft_ahead(true);
    }

    if (!use_verify_parity_t1() &&
        effective_prompt_lookup_mode() != PromptLookupMode::Off &&
        verifier() != nullptr &&
        (!controls_ || (!controls_->forced_token().has_value() &&
                        !controls_->needs_intervention_within(2U)))) {
      bool pld_handled = false;
      auto pld_out = try_advance_prompt_lookup(/*for_mtp=*/false, pld_handled);
      if (pld_handled) {
        return pld_out;
      }
    }
    const double pt_ctl0 = pt_on ? phase_timing::now_us() : 0.0;
    const auto spec_query = make_spec_query();
    // [MODEL:Qwen4-35B-A3B] Stage 5B (WI-D4): Skip 5L DFlash2 + lm_head when
    // GrammarConstraint or ThinkingBudget locks a deterministic chain (m >= 2)
    // and the cost-aware gate approves.
    bool forced_chain_skipped_draft = false;
    bool grammar_forced_queried = false;
    std::vector<std::uint32_t> forced_chain;
    if (!q4_s10_grammar_skip_draft_disabled() &&
        owner_.sampling_contract == SamplingContract::PositionCoupledV1 &&
        controls_.has_value() && spec_query.max_k >= 2U) {
      const bool is_thinking_forced = controls_->forced_token().has_value();
      if (is_thinking_forced || controls_->is_grammar_active()) {
        grammar_forced_queried = !is_thinking_forced;
        controls_->collect_forced_chain(
            std::min<std::uint32_t>(spec_query.max_k, 7U),
            std::uint32_t(owner_.config.vocab_size), forced_chain);
        if (forced_chain.size() >= 2U &&
            owner_.spec_controller.should_skip_draft_for_forced_chain(
                spec_query, static_cast<std::uint32_t>(forced_chain.size()),
                is_thinking_forced)) {
          forced_chain_skipped_draft = true;
        }
      }
    }
    SpecSlotDecision decision{};
    if (forced_chain_skipped_draft) {
      decision.k = static_cast<std::uint32_t>(forced_chain.size());
    } else {
      decision =
          use_verify_parity_t1()
              ? SpecSlotDecision{.k = spec_query.max_k}
              : owner_.spec_controller.select_single_depth(spec_query);
    }
    const auto k = decision.k;
    if (pt_on) {
      pt_.add(phase_timing::sp_controller, phase_timing::now_us() - pt_ctl0);
      ++pt_.k_hist[std::min<std::uint32_t>(k, 15U)];
      pt_.gated += decision.gated;
      pt_.probe += decision.probe;
    }
    if (decision.gated && k == 0)
      note_fallback("adaptive_gate");
    if (decision.gated || decision.probe) {
      std::scoped_lock lock(backend_.stats_mutex_);
      if (decision.gated)
        ++backend_.backend_stats_.spec_search_gated_rounds;
      if (decision.probe)
        ++backend_.backend_stats_.spec_search_probe_rounds;
    }

    RoundCostRecorder cost(backend_.backend_stats_, backend_.stats_mutex_, k);
    DFlash2DraftResult proposal;
    TargetGpuVerifyDecision preselected{};
    bool have_proposal = false;
    bool chained_done = false;
    bool pipelined_vs = false;
    double chained_total_batch_ms = 0.0;
    if (forced_chain_skipped_draft) {
      proposal.selection.tokens.reserve(forced_chain.size());
      proposal.selection.steps.reserve(forced_chain.size());
      for (const auto ft : forced_chain) {
        proposal.selection.tokens.push_back(std::int32_t(ft));
        proposal.selection.steps.push_back(
            SelectorStep{.token = std::int32_t(ft)});
      }
      have_proposal = true;
      std::scoped_lock lock(backend_.stats_mutex_);
      ++backend_.backend_stats_.spec_forced_draft_skip_rounds;
      backend_.backend_stats_.spec_forced_draft_skip_tokens += k;
    }

    const bool tokens_only = k ? dflash_tokens_only() : false;
    const bool has_controls =
        controls_ &&
        (request_.sampling.has_penalties() ||
         request_.grammar_constraint != nullptr ||
         controls_->needs_intervention_within(k + 1U));
    auto *bridge = this->spec_bridge();
    const bool ple_async_chain =
        ple_staging_needed && !owner_.disable_ple_async_chain;
    const bool can_chain_spec =
        !forced_chain_skipped_draft &&
        owner_.active_occupied_count() == 1U && k > 0U && !cpu_sel &&
        !has_controls && (!ple_staging_needed || ple_async_chain) &&
        verifier() != nullptr && verifier()->can_enqueue_select(true) &&
        program().can_enqueue_verify(k + 1U, ple_async_chain) &&
        (sampling_.temperature <= 0.0F || eff_top_k <= 64U) &&
        !owner_.disable_spec_chain && bridge != nullptr &&
        bridge->profile.icb.has_value();

    if (can_chain_spec) {
      if (deferred_commit_icb_ != nullptr &&
          (pending_draft_common_end_ != 0U ||
           !draft()->can_fuse_context_update(program().position(), false))) {
        flush_in_flight_commit();
      }
      const double pt_prep0 = pt_on ? phase_timing::now_us() : 0.0;
      prepare_draft_target();
      const double pt_draft0 = pt_on ? phase_timing::now_us() : 0.0;
      if (pt_on) {
        pt_.add(phase_timing::sp_prepare_draft, pt_draft0 - pt_prep0);
        if (pt_.last_verify_end_us > 0.0)
          pt_.add(phase_timing::sp_verify_to_draft,
                  pt_draft0 - pt_.last_verify_end_us);
      }
      const auto chain_begin = RoundCostRecorder::Clock::now();
      const auto verify_pos = program().position();
      const std::uint32_t width = k + 1U;
      const bool rejection = !tokens_only;
      auto draft_prep = cost.measure(RoundCostRecorder::draft, [&] {
        return draft()->prepare_propose(anchor_, verify_pos, k,
                                        draft_coupling_key(), true, false,
                                        false, tokens_only,
                                        dflash_vocab_tier());
      });
      std::uint32_t qwen_cap = width;
      MetalIcbProfile *verify_icb = cost.measure(RoundCostRecorder::verify, [&] {
        return with_page_pressure([&] {
          return program().prepare_verify_gpu_tokens(width, sampling_,
                                                     &qwen_cap,
                                                     ple_async_chain);
        });
      });
      struct VerifyAbortGuard {
        QwenForward &prog;
        bool active = true;
        ~VerifyAbortGuard() {
          if (active)
            prog.abort_verify();
        }
      } verify_guard{program(), true};

      const NativeQwenState::DraftToVerifyHandoffParamsHost hp{
          .anchor = anchor_,
          .width = width,
          .qwen_capacity = qwen_cap,
          .vocab = std::uint32_t(owner_.config.vocab_size),
          .selector_top_k = bridge->selector_top_k,
          .max_proposal_k = bridge->max_proposal_k,
          .rejection = rejection ? 1U : 0U,
          .pad = 0U,
      };
      std::memcpy(bridge->profile.parameter_data.data() + bridge->params_offset,
                  &hp, sizeof(hp));
      bridge->profile.parameters.write("step", bridge->profile.parameter_data);

      auto select_prep = cost.measure(RoundCostRecorder::sampling, [&] {
        return verifier()->prepare_select_gpu_proposals(
            width, sampling_, verify_pos, rejection, true);
      });

      MetalIcbProfile *commit_icb = std::exchange(deferred_commit_icb_, nullptr);
      const bool commit_other =
          std::exchange(deferred_commit_other_timed_, false);
      const double pt_sub0 = pt_on ? phase_timing::now_us() : 0.0;
      MetalSubmission batch_sub{};
      if (ple_async_chain) {
        const std::uint32_t ple_split_idx =
            program().prepared_verify_ple_split_index().value_or(0U);
        std::array<MetalIcbProfile *, 3> pre_arr{};
        std::size_t pre_count = 0U;
        if (commit_icb != nullptr) {
          pre_arr[pre_count++] = commit_icb;
        }
        pre_arr[pre_count++] = draft_prep.icb;
        pre_arr[pre_count++] = &(*bridge->profile.icb);
        std::array<MetalIcbProfile *, 1> post_arr{select_prep.icb};
        auto &prog_ref = program();
        std::function<void()> on_sub_fn;
        if (q4_s10_mmap_ple_overlap_enabled()) {
          const auto anchor_hint = prog_ref.capture_ple_anchor_hint(anchor_);
          if (anchor_hint.prior_len > 0U) {
            on_sub_fn = [&prog_ref, anchor_hint]() {
              const std::array<PackedPleAnchorHint, 1> hints{anchor_hint};
              prog_ref.prefault_ple_anchor_hints(hints);
            };
          }
        }
        batch_sub = owner_.context.replay_icb_batch_with_async_host_stage(
            std::span<MetalIcbProfile *const>(pre_arr.data(), pre_count),
            *verify_icb, ple_split_idx, post_arr,
            [&]() { prog_ref.stage_ple_from_gpu_tokens(width, verify_pos); },
            std::move(on_sub_fn));
        {
          std::scoped_lock lock(backend_.stats_mutex_);
          ++backend_.backend_stats_.spec_ple_async_chain_rounds;
        }
      } else {
        batch_sub =
            (commit_icb != nullptr)
                ? owner_.context.replay_icb_batch(
                      std::array<MetalIcbProfile *, 5>{
                          commit_icb, draft_prep.icb, &(*bridge->profile.icb),
                          verify_icb, select_prep.icb})
                : owner_.context.replay_icb_batch(
                      std::array<MetalIcbProfile *, 4>{
                          draft_prep.icb, &(*bridge->profile.icb), verify_icb,
                          select_prep.icb});
      }
      const double pt_sub1 = pt_on ? phase_timing::now_us() : 0.0;
      flush_in_flight_commit();
      const double pt_flush1 = pt_on ? phase_timing::now_us() : 0.0;

      const double est_draft_ms =
          owner_.spec_controller.ema_draft_base_ms() + 0.030 * double(k);
      const double est_draft_gpu_ms = std::max(0.10, est_draft_ms - 0.30);
      const double total_gpu_ms = batch_sub.timing.gpu_ms;
      const double commit_gpu_share =
          (commit_icb != nullptr && total_gpu_ms > 0.0)
              ? std::min(last_commit_gpu_ms_, total_gpu_ms * 0.05)
              : 0.0;
      if (commit_icb != nullptr) {
        if (pt_on) {
          pt_.add(phase_timing::sp_commit_gpu, commit_gpu_share * 1000.0);
        }
        std::scoped_lock lock(backend_.stats_mutex_);
        auto &stats = backend_.backend_stats_;
        stats.spec_commit_gpu_ms += commit_gpu_share;
        if (commit_other && total_gpu_ms > 0.0) {
          ++stats.spec_gpu_timed_rounds;
        }
      }
      const double batch_wall_ms =
          pt_on ? ((pt_sub1 - pt_sub0) * 1e-3) : batch_sub.timing.wall_ms;
      const double avail_gpu_ms = std::max(0.0, total_gpu_ms - commit_gpu_share);
      const double draft_gpu_share =
          avail_gpu_ms > 0.0 ? std::min(est_draft_gpu_ms, avail_gpu_ms * 0.45)
                             : 0.0;
      const double select_gpu_share =
          avail_gpu_ms > 0.0
              ? std::min(0.14, (avail_gpu_ms - draft_gpu_share) * 0.05)
              : 0.0;
      const double verify_gpu_share =
          std::max(0.0, avail_gpu_ms - draft_gpu_share - select_gpu_share);

      MetalSubmission draft_sub{};
      draft_sub.timing.gpu_ms = draft_gpu_share;
      draft_sub.dispatch_count = batch_sub.dispatch_count;
      proposal = cost.measure(RoundCostRecorder::draft, [&] {
        return draft()->finish_propose(std::move(draft_prep), true, draft_sub);
      });
      have_proposal = true;

      const double chained_wall_ms =
          RoundCostRecorder::milliseconds(chain_begin);
      const double subtracted_non_verify_ms =
          avail_gpu_ms > 0.0
              ? (commit_gpu_share + draft_gpu_share + select_gpu_share)
              : std::min(est_draft_gpu_ms, chained_wall_ms * 0.45);
      chained_total_batch_ms =
          est_draft_ms + std::max(0.1, chained_wall_ms - subtracted_non_verify_ms);
      const double split_draft_ms = std::min(
          est_draft_ms, std::max(0.05, chained_wall_ms - 0.1));
      const double cur_draft_ms = cost.phase_ms(RoundCostRecorder::draft);
      const double added_draft_ms = std::max(0.0, split_draft_ms - cur_draft_ms);
      if (added_draft_ms > 0.0) {
        cost.add_draft(added_draft_ms);
      }
      cost.add_verify(std::max(
          0.0, batch_wall_ms - commit_gpu_share - draft_gpu_share - select_gpu_share));

      if (proposal.compact_cpu_fallback) {
        verify_guard.active = false;
        program().abort_verify();
        if (pt_on) {
          pt_.add(phase_timing::sp_flush_commit, pt_flush1 - pt_sub1);
        }
      } else {
        MetalSubmission ver_sub = batch_sub;
        ver_sub.timing.gpu_ms = verify_gpu_share;
        step_ = program().finish_prepared_verify(width, std::move(ver_sub));
        verify_guard.active = false;
        const double pt_sel0 = pt_on ? phase_timing::now_us() : 0.0;
        if (!is_hard_aborted() && !is_soft_stopped()) {
          MetalSubmission sel_sub{};
          sel_sub.timing.gpu_ms = select_gpu_share;
          try {
            preselected = cost.measure(RoundCostRecorder::sampling, [&] {
              return verifier()->finish_prepared_select(
                  std::move(select_prep), true, std::move(sel_sub),
                  proposal.selection.steps, &sampling_);
            });
          } catch (...) {
            program().abort_verify();
            throw;
          }
        }
        if (pt_on) {
          const double pt_fin1 = phase_timing::now_us();
          const double sel_host_us = pt_fin1 - pt_sel0;
          const double net_host_us =
              std::max(0.0, (pt_fin1 - pt_draft0) - (pt_flush1 - pt_sub1) -
                                sel_host_us);
          const double draft_host_us =
              std::min(split_draft_ms * 1000.0, net_host_us);
          pt_.add(phase_timing::sp_draft_host, draft_host_us);
          pt_.add(phase_timing::sp_draft_gpu,
                  proposal.submission.timing.gpu_ms * 1000.0);
          pt_.add(phase_timing::sp_verify_host,
                  std::max(0.0, net_host_us - draft_host_us));
          pt_.add(phase_timing::sp_select, sel_host_us);
          pt_.add(phase_timing::sp_verify_gpu, verify_gpu_share * 1000.0);
          if (batch_sub.timing.host_commit_s > 0.0 &&
              batch_sub.timing.gpu_start_s >= batch_sub.timing.host_commit_s) {
            pt_.add(phase_timing::sp_verify_queue,
                    (batch_sub.timing.gpu_start_s -
                     batch_sub.timing.host_commit_s) *
                        1e6);
          }
          if (batch_sub.timing.gpu_end_s > 0.0 &&
              batch_sub.timing.host_wake_s >= batch_sub.timing.gpu_end_s) {
            pt_.add(phase_timing::sp_verify_wake,
                    (batch_sub.timing.host_wake_s -
                     batch_sub.timing.gpu_end_s) *
                        1e6);
          }
          pt_.add(phase_timing::sp_flush_commit, pt_flush1 - pt_sub1);
        }
        record_spec_step(k, spec_query.max_k);
        pipelined_vs = true;
        chained_done = true;
      }
    }

    if (!chained_done && k && !have_proposal) {
      if (deferred_commit_icb_ != nullptr) {
        flush_in_flight_commit();
      }
      const double pt_prep0 = pt_on ? phase_timing::now_us() : 0.0;
      prepare_draft_target();
      const double pt_draft0 = pt_on ? phase_timing::now_us() : 0.0;
      if (pt_on) {
        pt_.add(phase_timing::sp_prepare_draft, pt_draft0 - pt_prep0);
        if (pt_.last_verify_end_us > 0.0)
          pt_.add(phase_timing::sp_verify_to_draft,
                  pt_draft0 - pt_.last_verify_end_us);
      }
      proposal = cost.measure(RoundCostRecorder::draft, [&] {
        return invoke_draft_propose(
            *draft(), anchor_, program().position(), k,
            draft_coupling_key(), true, false, cpu_sel, tokens_only,
            dflash_vocab_tier());
      });
      const double pt_flush0 = pt_on ? phase_timing::now_us() : 0.0;
      flush_in_flight_commit();
      if (pt_on) {
        pt_.add(phase_timing::sp_draft_host, pt_flush0 - pt_draft0);
        pt_.add_gpu(phase_timing::sp_draft_queue, phase_timing::sp_draft_gpu,
                    phase_timing::sp_draft_wake, proposal.submission.timing);
        pt_.add(phase_timing::sp_flush_commit,
                phase_timing::now_us() - pt_flush0);
      }
    }
    if (!forced_chain_skipped_draft) {
      inject_forced_draft_tokens(proposal, forced_chain,
                                 grammar_forced_queried);
    }
    std::vector<std::uint32_t> input{anchor_};
    input.insert(input.end(), proposal.selection.tokens.begin(),
                 proposal.selection.tokens.end());
    if (!chained_done) {
      if (deferred_commit_icb_ != nullptr || forced_chain_skipped_draft) {
        flush_in_flight_commit();
      }
      const double pt_ver0 = pt_on ? phase_timing::now_us() : 0.0;
      const double pt_sel_ms0 = cost.phase_ms(RoundCostRecorder::sampling);
      pipelined_vs = try_pipelined_verify_and_select(
          program(), input, proposal.selection.steps, cost, preselected);
      record_spec_step(k, spec_query.max_k);
      if (!pipelined_vs) {
        step_ = cost.measure(RoundCostRecorder::verify, [&] {
          return with_page_pressure(
              [&] { return program().verify(input, sampling_); });
        });
      }
      const double pt_ver1 = pt_on ? phase_timing::now_us() : 0.0;
      flush_in_flight_commit();
      if (pt_on) {
        const double sel_in_verify_us =
            (cost.phase_ms(RoundCostRecorder::sampling) - pt_sel_ms0) * 1000.0;
        pt_.add(phase_timing::sp_verify_host,
                pt_ver1 - pt_ver0 - sel_in_verify_us);
        if (sel_in_verify_us > 0.0)
          pt_.add(phase_timing::sp_select, sel_in_verify_us);
        pt_.add_gpu(phase_timing::sp_verify_queue, phase_timing::sp_verify_gpu,
                    phase_timing::sp_verify_wake, step_.submission.timing);
        pt_.add(phase_timing::sp_flush_commit, phase_timing::now_us() - pt_ver1);
      }
    }
    {
      std::scoped_lock lock(backend_.stats_mutex_);
      auto &stats = backend_.backend_stats_;
      ++stats.spec_rounds;
      if (!forced_chain_skipped_draft && owner_.slot_speculative &&
          draft() != nullptr) {
        if (is_using_v2_draft()) {
          ++stats.spec_draft_v2_rounds;
        } else {
          ++stats.spec_draft_v1_rounds;
        }
      }
      ++stats.spec_target_verify_calls;
      stats.spec_proposal_tokens += k;
      stats.short_matrix_calls +=
          proposal.short_matrix_calls + step_.short_matrix_calls;
      stats.short_lane_calls +=
          proposal.short_lane_calls + step_.short_lane_calls;
      stats.spec_context_rows_projected += proposal.context_rows_projected;
      stats.spec_context_rows_reused += proposal.context_rows_reused;
      stats.spec_context_rows_launched += proposal.context_rows_launched;
      stats.spec_host_read_bytes +=
          step_.host_read_bytes + proposal.host_read_bytes;
      stats.spec_draft_gpu_ms += proposal.submission.timing.gpu_ms;
      stats.spec_verify_gpu_ms += step_.submission.timing.gpu_ms;
      stats.actual_t = stats.actual_m = std::uint32_t(input.size());
      stats.actual_k = k;
    }
    if (is_hard_aborted()) {
      program().abort_verify();
      return ExecutionResult{.kind = EventKind::aborted,
                             .finish_reason = "cancelled"};
    }
    if (is_soft_stopped()) {
      program().abort_verify();
      return handle_soft_stop();
    }
    VerificationResult verified;
    bool selector_timed = !verifier();
    if (pipelined_vs) {
      verified = std::move(preselected.verification);
      selector_timed = preselected.submission.timing.gpu_ms > 0;
      if (pt_on)
        pt_.add(phase_timing::sp_select_gpu,
                preselected.submission.timing.gpu_ms * 1000.0);
      std::scoped_lock lock(backend_.stats_mutex_);
      backend_.backend_stats_.spec_host_read_bytes +=
          preselected.host_read_bytes;
      backend_.backend_stats_.spec_verify_selector_gpu_ms +=
          preselected.submission.timing.gpu_ms;
    } else {
      const auto sample_begin = RoundCostRecorder::Clock::now();
      try {
        if (verifier()) {
          auto selected = verifier()->select(proposal.selection.steps, sampling_,
                                             program().position());
          verified = std::move(selected.verification);
          if (pt_on)
            pt_.add(phase_timing::sp_select_gpu,
                    selected.submission.timing.gpu_ms * 1000.0);
          std::scoped_lock lock(backend_.stats_mutex_);
          backend_.backend_stats_.spec_host_read_bytes +=
              selected.host_read_bytes;
          backend_.backend_stats_.spec_verify_selector_gpu_ms +=
              selected.submission.timing.gpu_ms;
          selector_timed = selected.submission.timing.gpu_ms > 0;
        } else {
          verified = verify_cpu_fallback(proposal.selection.steps, input.size());
        }
      } catch (...) {
        program().abort_verify();
        throw;
      }
      cost.add_select(RoundCostRecorder::milliseconds(sample_begin));
      if (pt_on)
        pt_.add(phase_timing::sp_select,
                RoundCostRecorder::milliseconds(sample_begin) * 1000.0);
    }
    if (pt_on)
      pt_.last_verify_end_us = phase_timing::now_us();
    const double pt_commit_ms0 = cost.phase_ms(RoundCostRecorder::replay);
    const auto count = publisher_.preview_count(verified.licensed_outputs);
    if (is_hard_aborted()) {
      program().abort_verify();
      return ExecutionResult{.kind = EventKind::aborted,
                             .finish_reason = "cancelled"};
    }
    if (is_soft_stopped()) {
      program().abort_verify();
      return handle_soft_stop();
    }
    const bool terminal_round =
        (count < verified.licensed_outputs.size()) ||
        (produced_ + count >= std::uint32_t(request_.max_new_tokens));
    const bool other_timed =
        step_.submission.timing.gpu_ms > 0 && selector_timed &&
        (!k || forced_chain_skipped_draft ||
         proposal.submission.timing.gpu_ms > 0);
    const bool need_kv_evict_sync =
        owner_.kv_accel_resolution.p1_actkv_enabled &&
        program().kv_page_pool() != nullptr &&
        program().kv_page_pool()->active_kv_tokens() + std::uint32_t(count) >
            owner_.kv_accel_resolution.resolved_budget_tokens;
    const bool single_model_arb =
        owner_.gpu_arbiter == nullptr ||
        owner_.gpu_arbiter->registered_model_count() <= 1U;
    MetalIcbProfile *async_commit_icb = nullptr;
    if (!terminal_round && !need_kv_evict_sync && count > 0 &&
        single_model_arb) {
      async_commit_icb = cost.measure(RoundCostRecorder::replay, [&] {
        return program().prepare_commit_prefix(std::uint32_t(count));
      });
    }
    if (async_commit_icb != nullptr) {
      if (q27b_defer_commit_chain_enabled()) {
        (void)cost.measure(RoundCostRecorder::replay, [&] {
          return program().finish_commit_prefix(std::uint32_t(count), true);
        });
        deferred_commit_icb_ = async_commit_icb;
        deferred_commit_other_timed_ = other_timed;
      } else {
        auto pend_c = cost.measure(RoundCostRecorder::replay, [&] {
          return owner_.context.replay_icb_async(*async_commit_icb);
        });
        (void)cost.measure(RoundCostRecorder::replay, [&] {
          return program().finish_commit_prefix(std::uint32_t(count), true);
        });
        in_flight_commit_ = InFlightCommit{
            .pending = std::move(pend_c), .other_phases_gpu_timed = other_timed};
      }
      cost.mark_committed(std::uint32_t(count));
      std::scoped_lock lock(backend_.stats_mutex_);
      auto &stats = backend_.backend_stats_;
      ++stats.spec_replay_calls;
      const std::size_t acc_n =
          std::min(count, std::size_t(verified.accepted_proposals));
      stats.spec_accepted_tokens += acc_n;
      ++stats.spec_accept_hist[std::min<std::size_t>(
          acc_n, stats.spec_accept_hist.size() - 1U)];
    } else {
      auto commit = cost.measure(RoundCostRecorder::replay, [&] {
        return program().commit_prefix(std::uint32_t(count));
      });
      if (commit.timing.gpu_ms > 0.0) {
        last_commit_gpu_ms_ = commit.timing.gpu_ms;
      }
      cost.mark_committed(std::uint32_t(count));
      std::scoped_lock lock(backend_.stats_mutex_);
      auto &stats = backend_.backend_stats_;
      ++stats.spec_replay_calls;
      if (other_timed && (count == 0 || commit.timing.gpu_ms > 0))
        ++stats.spec_gpu_timed_rounds;
      const std::size_t acc_n =
          std::min(count, std::size_t(verified.accepted_proposals));
      stats.spec_accepted_tokens += acc_n;
      ++stats.spec_accept_hist[std::min<std::size_t>(
          acc_n, stats.spec_accept_hist.size() - 1U)];
      stats.spec_commit_gpu_ms += commit.timing.gpu_ms;
      if (pt_on)
        pt_.add(phase_timing::sp_commit_gpu, commit.timing.gpu_ms * 1000.0);
    }
    if (pt_on) {
      ++pt_.accept_hist[std::min<std::size_t>(
          std::min(count, std::size_t(verified.accepted_proposals)), 15U)];
      pt_.add(phase_timing::sp_commit,
              (cost.phase_ms(RoundCostRecorder::replay) - pt_commit_ms0) *
                  1000.0);
    }
    const double pt_book0 = pt_on ? phase_timing::now_us() : 0.0;
    record_dflash_commit(proposal, verified, count, std::uint32_t(input.size()),
                         async_commit_icb != nullptr, cost);
    on_decode_settled(std::span<const std::uint32_t>(input).first(count),
                      /*allow_sync_kv_boundary=*/(async_commit_icb == nullptr));
    const bool unclipped =
        (count == verified.licensed_outputs.size()) &&
        (produced_ + count < std::uint32_t(request_.max_new_tokens));
    const double obs_draft_ms =
        chained_done
            ? (owner_.spec_controller.ema_draft_base_ms() + 0.030 * double(k))
            : cost.phase_ms(RoundCostRecorder::draft);
    const double obs_verify_ms =
        chained_done
            ? std::max(0.1, chained_total_batch_ms - obs_draft_ms)
            : cost.phase_ms(RoundCostRecorder::verify);
    if (!forced_chain_skipped_draft) {
      owner_.spec_controller.observe_round(
          slot_, k, std::uint32_t(verified.accepted_proposals), unclipped,
          obs_draft_ms, obs_verify_ms,
          cost.phase_ms(RoundCostRecorder::sampling) +
              cost.phase_ms(RoundCostRecorder::replay),
          std::uint32_t(input.size()), proposal.context_rows_projected > 16U);
    }

    if (is_hard_aborted()) {
      drain_in_flight_commit();
      return ExecutionResult{.kind = EventKind::aborted,
                             .finish_reason = "cancelled"};
    }
    if (is_soft_stopped()) {
      return handle_soft_stop();
    }
    const double pt_pub0 = pt_on ? phase_timing::now_us() : 0.0;
    if (pt_on)
      pt_.add(phase_timing::sp_bookkeep, pt_pub0 - pt_book0);
    const bool stopped = cost.measure(RoundCostRecorder::publish, [&] {
      for (std::size_t i = 0; i < count; ++i)
        if (!publish_token(verified.licensed_outputs[i]))
          return true;
      if (produced_ + count == std::uint32_t(request_.max_new_tokens))
        publisher_.finish();
      return false;
    });
    if (pt_on)
      pt_.add(phase_timing::sp_publish, phase_timing::now_us() - pt_pub0);
    cost.finish(std::uint32_t(count));
    if (stopped) {
      flush_in_flight_commit();
      return ExecutionResult{.finish_reason = "stop"};
    }
    produced_ += std::uint32_t(count);
    anchor_ = std::uint32_t(verified.licensed_outputs.at(count - 1));
    if (produced_ == std::uint32_t(request_.max_new_tokens)) {
      flush_in_flight_commit();
      publisher_.finish();
      return ExecutionResult{};
    }
    return std::nullopt;
  }

  std::optional<ExecutionResult> advance_mtp() {
    if (produced_ == 0) {
      anchor_ = step_.token;
      if (!publish_token(std::int32_t(anchor_))) {
        flush_pending_post_ttft_prefix_save();
        return ExecutionResult{.finish_reason = "stop"};
      }
      produced_ = 1;
      mtp_committed_tokens_.assign(1U, anchor_);
      if (produced_ == std::uint32_t(request_.max_new_tokens)) {
        flush_pending_post_ttft_prefix_save();
        publisher_.finish();
        return ExecutionResult{};
      }
      return std::nullopt;
    }
    flush_pending_post_ttft_prefix_save();

    const auto remaining = std::uint32_t(request_.max_new_tokens) - produced_;
    const auto available =
        std::uint32_t(backend_.options_.max_context) - program().position();
    if (!available)
      throw std::out_of_range("MTP target context exhausted");

    auto *ctrl = mtp_controller();
    if (!use_verify_parity_t1() && ctrl && ctrl->should_exit()) {
      mtp_exited_ = true;
      last_mtp_round_committed_.clear();
      deferred_pld_tokens_.clear();
      deferred_pld_trunk_bytes_.clear();
      note_fallback("mtp_adaptive_exit");
      record_ar_step();
      step_.token = anchor_;
      // Step anchor_ in AR and resume standard AR stream cleanly.
      const std::array<std::uint32_t, 1> input{anchor_};
      const auto ar_begin = RoundCostRecorder::Clock::now();
      step_ = with_page_pressure([&] {
        return program().run(input, sampling_, false, true, false,
                             use_verify_parity_t1());
      });
      apply_controlled_sample(step_);
      flush_in_flight_commit();
      on_decode_settled(input, /*allow_sync_kv_boundary=*/true);
      const double ar_wall = RoundCostRecorder::milliseconds(ar_begin);
      owner_.spec_controller.observe_ar_step(
          step_.submission.timing.gpu_ms > 0 ? step_.submission.timing.gpu_ms
                                             : ar_wall);
      std::scoped_lock lock(backend_.stats_mutex_);
      auto &stats = backend_.backend_stats_;
      ++stats.ar_steps;
      stats.actual_t = stats.actual_m = step_.tokens;
      stats.actual_k = 0;
      stats.ar_layer_calls += step_.executed_layers;
      stats.short_matrix_calls += step_.short_matrix_calls;
      stats.short_lane_calls += step_.short_lane_calls;
      stats.ar_host_read_bytes += step_.host_read_bytes;
      accumulate_prefill_telemetry_locked(stats, step_.prefill_delta);
      if (step_.submission.timing.gpu_ms > 0) {
        ++stats.ar_gpu_timed_steps;
        stats.ar_decode_gpu_ms += step_.submission.timing.gpu_ms;
      }
      return std::nullopt;
    }

    if (effective_prompt_lookup_mode() != PromptLookupMode::Off &&
        verifier() != nullptr &&
        (!controls_ || (!controls_->forced_token().has_value() &&
                        !controls_->needs_intervention_within(2U)))) {
      bool pld_handled = false;
      auto pld_out = try_advance_prompt_lookup(/*for_mtp=*/true, pld_handled);
      if (pld_handled) {
        return pld_out;
      }
      if (deferred_pld_tokens_.size() >= 12U &&
          pld_streak_bridge_misses_ < 2U && mtp()->has_pending_trunk()) {
        ++pld_streak_bridge_misses_;
        flush_in_flight_commit();
        drain_in_flight_ar();
        const std::array<std::uint32_t, 1> bridge_in{anchor_};
        step_ = with_page_pressure([&] {
          return program().run(bridge_in, sampling_, false, true, false,
                               use_verify_parity_t1());
        });
        apply_controlled_sample(step_);
        const std::size_t row_bytes = trunk_row_bytes();
        if (row_bytes > 0U &&
            row_bytes <= program().trunk_hidden_buffer().size()) {
          const auto trunk_view =
              program().trunk_hidden_buffer().view(0U, row_bytes);
          const std::size_t prev_bytes = deferred_pld_trunk_bytes_.size();
          deferred_pld_trunk_bytes_.resize(prev_bytes + row_bytes);
          std::memcpy(deferred_pld_trunk_bytes_.data() + prev_bytes,
                      trunk_view.data(), row_bytes);
          deferred_pld_tokens_.push_back(anchor_);
        } else {
          deferred_pld_tokens_.clear();
          deferred_pld_trunk_bytes_.clear();
        }
        last_mtp_round_committed_.clear();
        record_ar_step();
        on_decode_settled(bridge_in, /*allow_sync_kv_boundary=*/true);
        {
          std::scoped_lock lock(backend_.stats_mutex_);
          auto &stats = backend_.backend_stats_;
          ++stats.ar_steps;
          stats.actual_t = stats.actual_m = step_.tokens;
          stats.actual_k = 0;
          stats.ar_layer_calls += step_.executed_layers;
          stats.short_matrix_calls += step_.short_matrix_calls;
          stats.short_lane_calls += step_.short_lane_calls;
          stats.ar_host_read_bytes += step_.host_read_bytes;
          if (step_.submission.timing.gpu_ms > 0.0) {
            ++stats.ar_gpu_timed_steps;
            stats.ar_decode_gpu_ms += step_.submission.timing.gpu_ms;
          }
        }
        const auto next_tok = std::int32_t(step_.token);
        if (!publish_token(next_tok)) {
          return ExecutionResult{.finish_reason = "stop"};
        }
        ++produced_;
        anchor_ = step_.token;
        mtp_committed_tokens_.assign(1U, anchor_);
        if (produced_ == std::uint32_t(request_.max_new_tokens)) {
          publisher_.finish();
          return ExecutionResult{};
        }
        const std::size_t deferred_flush_limit = (slot_ == 0U ? 4096U : 256U);
        if (deferred_pld_tokens_.size() >= deferred_flush_limit) {
          flush_deferred_pld_to_mtp();
        }
        return std::nullopt;
      }
    }
    flush_deferred_pld_to_mtp();

    const std::uint32_t max_allowed_k =
        std::min({owner_.slot_mtp_draft_tokens, remaining - 1U, available - 1U});
    const bool det_spec = use_verify_parity_t1();
    const bool was_probing = !det_spec && ctrl && ctrl->is_probing(1U);
    const std::uint32_t k = (!det_spec && ctrl)
                                ? ctrl->select_depth(max_allowed_k, 1U)
                                : max_allowed_k;

    if (k == 0U) {
      if (max_allowed_k > 0U) {
        if (was_probing) {
          std::scoped_lock lock(backend_.stats_mutex_);
          ++backend_.backend_stats_.spec_search_probe_rounds;
        } else {
          record_ar_step();
          note_fallback("adaptive_gate");
          std::scoped_lock lock(backend_.stats_mutex_);
          ++backend_.backend_stats_.spec_search_gated_rounds;
        }
      }
      const auto k0_begin = RoundCostRecorder::Clock::now();
      MetalSubmission fold_sub{};
      const bool keep_rolling_mtp =
          owner_.rolling_prefix_cache && owner_.prefix_cache.enabled();
      if ((remaining > 1U || keep_rolling_mtp) && available >= 1U) {
        fold_sub = mtp()->fold_committed_only(mtp_committed_tokens_, true);
      }
      const std::array<std::uint32_t, 1> input{anchor_};
      step_ = with_page_pressure([&] {
        return program().run(input, sampling_, false, true, false,
                             use_verify_parity_t1());
      });
      apply_controlled_sample(step_);
      if ((remaining > 1U || keep_rolling_mtp) && available >= 1U) {
        last_mtp_round_committed_.assign(1U, anchor_);
      } else {
        last_mtp_round_committed_.clear();
      }
      flush_in_flight_commit();
      on_decode_settled(input, /*allow_sync_kv_boundary=*/true);
      const double k0_wall = RoundCostRecorder::milliseconds(k0_begin);
      const double k0_ms =
          step_.submission.timing.gpu_ms > 0.0
              ? (fold_sub.timing.gpu_ms + step_.submission.timing.gpu_ms)
              : k0_wall;
      if (ctrl && max_allowed_k > 0U) {
        ctrl->observe(0U, 0U, k0_ms, true);
      }
      {
        std::scoped_lock lock(backend_.stats_mutex_);
        auto &stats = backend_.backend_stats_;
        ++stats.ar_steps;
        stats.actual_t = stats.actual_m = step_.tokens;
        stats.actual_k = 0;
        stats.ar_layer_calls += step_.executed_layers;
        stats.short_matrix_calls += step_.short_matrix_calls;
        stats.short_lane_calls += step_.short_lane_calls;
        stats.ar_host_read_bytes += step_.host_read_bytes;
        if (step_.submission.timing.gpu_ms > 0) {
          ++stats.ar_gpu_timed_steps;
          stats.ar_decode_gpu_ms +=
              fold_sub.timing.gpu_ms + step_.submission.timing.gpu_ms;
        }
      }
      const auto next_tok = std::int32_t(step_.token);
      if (!publish_token(next_tok))
        return ExecutionResult{.finish_reason = "stop"};
      ++produced_;
      anchor_ = step_.token;
      mtp_committed_tokens_.assign(1U, anchor_);
      if (produced_ == std::uint32_t(request_.max_new_tokens)) {
        publisher_.finish();
        return ExecutionResult{};
      }
      return std::nullopt;
    }

    RoundCostRecorder cost(backend_.backend_stats_, backend_.stats_mutex_, k);
    const bool tokens_only =
        owner_.sampling_contract == SamplingContract::PositionCoupledV1 &&
        verifier() != nullptr;

    // ICB #1: MtpForward single-CB history fold (c = 1..5) + chained draft (d = 1..K-1)
    auto proposal = cost.measure(RoundCostRecorder::draft, [&] {
      return mtp()->propose(mtp_committed_tokens_, program().position(), k,
                            sampling_, true, tokens_only);
    });
    // Any previous round's async commit_prefix preceded propose on the serialized
    // Metal 4 queue, so harvesting its GPU timing here completes in 0 ns!
    flush_in_flight_commit();

    // ICB #2: Target QwenForward::verify([anchor, d_1..d_k]) + fused single-ICB
    // TargetGpuVerifier (64xT-TG sample + verify_equality) + pipelined commit_prefix
    inject_forced_draft_tokens(proposal);
    std::vector<std::uint32_t> input{anchor_};
    input.insert(input.end(), proposal.selection.tokens.begin(),
                 proposal.selection.tokens.end());
    TargetGpuVerifyDecision preselected{};
    const bool pipelined_vs = try_pipelined_verify_and_select(
        program(), input, proposal.selection.steps, cost, preselected);
    record_spec_step(k, max_allowed_k);
    if (!pipelined_vs) {
      step_ = cost.measure(RoundCostRecorder::verify, [&] {
        return with_page_pressure(
            [&] { return program().verify(input, sampling_); });
      });
    }
    {
      std::scoped_lock lock(backend_.stats_mutex_);
      auto &stats = backend_.backend_stats_;
      ++stats.spec_rounds;
      if (owner_.slot_speculative && draft() != nullptr) {
        if (is_using_v2_draft()) {
          ++stats.spec_draft_v2_rounds;
        } else {
          ++stats.spec_draft_v1_rounds;
        }
      }
      ++stats.spec_target_verify_calls;
      stats.spec_proposal_tokens += k;
      stats.short_matrix_calls +=
          proposal.short_matrix_calls + step_.short_matrix_calls;
      stats.short_lane_calls +=
          proposal.short_lane_calls + step_.short_lane_calls;
      stats.spec_host_read_bytes +=
          step_.host_read_bytes + proposal.host_read_bytes;
      stats.spec_draft_gpu_ms += proposal.submission.timing.gpu_ms;
      stats.spec_verify_gpu_ms += step_.submission.timing.gpu_ms;
      stats.actual_t = stats.actual_m = std::uint32_t(input.size());
      stats.actual_k = k;
    }
    if (cancelled_->load(std::memory_order_acquire)) {
      program().abort_verify();
      return ExecutionResult{.kind = EventKind::aborted,
                             .finish_reason = "cancelled"};
    }

    VerificationResult verified;
    bool selector_timed = !verifier();
    double sel_gpu_ms = 0.0;
    if (pipelined_vs) {
      verified = std::move(preselected.verification);
      sel_gpu_ms = preselected.submission.timing.gpu_ms;
      selector_timed = sel_gpu_ms > 0.0;
      std::scoped_lock lock(backend_.stats_mutex_);
      backend_.backend_stats_.spec_host_read_bytes +=
          preselected.host_read_bytes;
      backend_.backend_stats_.spec_verify_selector_gpu_ms += sel_gpu_ms;
    } else {
      const auto sample_begin = RoundCostRecorder::Clock::now();
      try {
        if (verifier()) {
          auto selected = verifier()->select(proposal.selection.steps, sampling_,
                                             program().position());
          verified = std::move(selected.verification);
          sel_gpu_ms = selected.submission.timing.gpu_ms;
          selector_timed = sel_gpu_ms > 0.0;
          std::scoped_lock lock(backend_.stats_mutex_);
          backend_.backend_stats_.spec_host_read_bytes +=
              selected.host_read_bytes;
          backend_.backend_stats_.spec_verify_selector_gpu_ms += sel_gpu_ms;
        } else {
          verified = verify_cpu_fallback(proposal.selection.steps, input.size());
        }
      } catch (...) {
        program().abort_verify();
        throw;
      }
      cost.add_select(RoundCostRecorder::milliseconds(sample_begin));
    }

    const auto count = publisher_.preview_count(verified.licensed_outputs);
    if (is_hard_aborted()) {
      program().abort_verify();
      return ExecutionResult{.kind = EventKind::aborted,
                             .finish_reason = "cancelled"};
    }
    if (is_soft_stopped()) {
      program().abort_verify();
      return handle_soft_stop();
    }
    const bool terminal_round =
        (count < verified.licensed_outputs.size()) ||
        (produced_ + count >= std::uint32_t(request_.max_new_tokens));
    const bool other_timed = step_.submission.timing.gpu_ms > 0 &&
                             selector_timed &&
                             proposal.submission.timing.gpu_ms > 0;
    const bool need_kv_evict_sync =
        owner_.kv_accel_resolution.p1_actkv_enabled &&
        program().kv_page_pool() != nullptr &&
        program().kv_page_pool()->active_kv_tokens() + std::uint32_t(count) >
            owner_.kv_accel_resolution.resolved_budget_tokens;
    const bool single_model_arb =
        owner_.gpu_arbiter == nullptr ||
        owner_.gpu_arbiter->registered_model_count() <= 1U;
    MetalIcbProfile *async_commit_icb = nullptr;
    if (!terminal_round && !need_kv_evict_sync && count > 0 &&
        single_model_arb) {
      async_commit_icb = cost.measure(RoundCostRecorder::replay, [&] {
        return program().prepare_commit_prefix(std::uint32_t(count));
      });
    }
    double commit_est_gpu_ms = 0.0;
    if (async_commit_icb != nullptr) {
      auto pend_c = cost.measure(RoundCostRecorder::replay, [&] {
        return owner_.context.replay_icb_async(*async_commit_icb);
      });
      (void)cost.measure(RoundCostRecorder::replay, [&] {
        return program().finish_commit_prefix(std::uint32_t(count), true);
      });
      in_flight_commit_ = InFlightCommit{
          .pending = std::move(pend_c), .other_phases_gpu_timed = other_timed};
      commit_est_gpu_ms = last_commit_gpu_ms_;
      cost.mark_committed(std::uint32_t(count));
      std::scoped_lock lock(backend_.stats_mutex_);
      auto &stats = backend_.backend_stats_;
      ++stats.spec_replay_calls;
      const std::size_t acc_n =
          std::min(count, std::size_t(verified.accepted_proposals));
      stats.spec_accepted_tokens += acc_n;
      ++stats.spec_accept_hist[std::min<std::size_t>(
          acc_n, stats.spec_accept_hist.size() - 1U)];
    } else {
      auto commit = cost.measure(RoundCostRecorder::replay, [&] {
        return program().commit_prefix(std::uint32_t(count));
      });
      if (commit.timing.gpu_ms > 0.0) {
        last_commit_gpu_ms_ = commit.timing.gpu_ms;
      }
      commit_est_gpu_ms = commit.timing.gpu_ms;
      cost.mark_committed(std::uint32_t(count));
      std::scoped_lock lock(backend_.stats_mutex_);
      auto &stats = backend_.backend_stats_;
      ++stats.spec_replay_calls;
      if (other_timed && (count == 0 || commit.timing.gpu_ms > 0))
        ++stats.spec_gpu_timed_rounds;
      const std::size_t acc_n =
          std::min(count, std::size_t(verified.accepted_proposals));
      stats.spec_accepted_tokens += acc_n;
      ++stats.spec_accept_hist[std::min<std::size_t>(
          acc_n, stats.spec_accept_hist.size() - 1U)];
      stats.spec_commit_gpu_ms += commit.timing.gpu_ms;
    }
    record_dflash_commit(proposal, verified, count, std::uint32_t(input.size()),
                         async_commit_icb != nullptr, cost);
    if (count > 0) {
      last_mtp_round_committed_.assign(input.begin(),
                                       input.begin() + std::ptrdiff_t(count));
    } else {
      last_mtp_round_committed_.clear();
    }
    on_decode_settled(std::span<const std::uint32_t>(input).first(count),
                      /*allow_sync_kv_boundary=*/(async_commit_icb == nullptr));
    const bool unclipped =
        (count == verified.licensed_outputs.size()) &&
        (produced_ + count < std::uint32_t(request_.max_new_tokens));
    if (ctrl) {
      const double cycle_gpu_ms = proposal.submission.timing.gpu_ms +
                                  step_.submission.timing.gpu_ms + sel_gpu_ms +
                                  commit_est_gpu_ms;
      const double cycle_wall_ms =
          cost.phase_ms(RoundCostRecorder::draft) +
          cost.phase_ms(RoundCostRecorder::verify) +
          cost.phase_ms(RoundCostRecorder::sampling) +
          cost.phase_ms(RoundCostRecorder::replay);
      ctrl->observe(k, std::uint32_t(verified.accepted_proposals),
                    cycle_gpu_ms > 0.0 ? cycle_gpu_ms : cycle_wall_ms,
                    unclipped);
    }

    if (is_hard_aborted()) {
      drain_in_flight_commit();
      return ExecutionResult{.kind = EventKind::aborted,
                             .finish_reason = "cancelled"};
    }
    if (is_soft_stopped()) {
      return handle_soft_stop();
    }
    const bool stopped = cost.measure(RoundCostRecorder::publish, [&] {
      for (std::size_t i = 0; i < count; ++i)
        if (!publish_token(verified.licensed_outputs[i]))
          return true;
      if (produced_ + count == std::uint32_t(request_.max_new_tokens))
        publisher_.finish();
      return false;
    });
    cost.finish(std::uint32_t(count));
    if (stopped) {
      flush_in_flight_commit();
      return ExecutionResult{.finish_reason = "stop"};
    }

    produced_ += std::uint32_t(count);
    anchor_ = std::uint32_t(verified.licensed_outputs.at(count - 1));
    mtp_committed_tokens_.clear();
    mtp_committed_tokens_.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      mtp_committed_tokens_.push_back(
          std::uint32_t(verified.licensed_outputs[i]));
    }
    if (produced_ == std::uint32_t(request_.max_new_tokens)) {
      flush_in_flight_commit();
      publisher_.finish();
      return ExecutionResult{};
    }
    return std::nullopt;
  }

  static void accumulate_prefill_telemetry_locked(
      StatsReport &stats, const QwenPrefillTelemetry &d) noexcept {
    stats.prefill_w4a8_tokens += d.prefill_w4a8_tokens;
    stats.prefill_w4a4_tokens += d.prefill_w4a4_tokens;
    stats.prefill_sage2_tokens += d.prefill_sage2_tokens;
    stats.prefill_minference_blocks_skipped +=
        d.prefill_minference_blocks_skipped;
    stats.prefill_minference_blocks_total += d.prefill_minference_blocks_total;
    stats.prefill_cache_blend_hit_tokens += d.prefill_cache_blend_hit_tokens;
    stats.prefill_cache_blend_recomputed_tokens +=
        d.prefill_cache_blend_recomputed_tokens;
    stats.prefill_ane_offload_tokens += d.prefill_ane_offload_tokens;
    stats.prefill_ane_fallback_tokens += d.prefill_ane_fallback_tokens;
    if (d.prefill_ane_active && !d.prefill_ane_mode_effective.empty() &&
        d.prefill_ane_mode_effective != "off") {
      stats.prefill_ane_mode_effective = d.prefill_ane_mode_effective;
    }
    if (!d.prefill_ane_inactive_reason.empty()) {
      stats.prefill_ane_inactive_reason = d.prefill_ane_inactive_reason;
    }
  }

  NativeBackend &backend_;
  NativeQwenState &owner_;
  std::size_t slot_;
  SubmitRequest request_;
  std::shared_ptr<std::atomic<bool>> cancelled_;
  std::shared_ptr<std::atomic<std::uint8_t>> cancel_flags_;
  EmitTokens emit_;
  TokenPublisher publisher_;
  GpuSamplingOptions sampling_;
  std::optional<RequestControlState> controls_;
  PhaseTemperatureState phase_temp_{};
  // [MODEL:Qwen3.8-27B] Stage 8 (WI8.1): Unconditional <think>..</think> phase flag
  // (works even when controls_ is nullopt) for w=8 -> w=16 tree draft switching.
  bool in_thinking_phase_ = false;
  bool saw_thinking_phase_ = false;
  std::uint32_t muse_prev_tok_ = 0U;
  QwenForwardResult step_;
  std::shared_ptr<const std::vector<std::uint32_t>> prompt_owner_;
  std::span<const std::uint32_t> prompt_;
  std::shared_ptr<const std::vector<std::uint32_t>> prefix_key_owner_;
  std::span<const std::uint32_t> prefix_key_;
  bool has_vision_input_ = false;
  std::size_t vision_last_end_offset_ = 0U;
  QwenMropePositions vision_mrope_{};
  std::optional<MetalBuffer> vision_encoded_;
  std::vector<std::uint32_t> pending_input_, mtp_committed_tokens_,
      last_mtp_round_committed_, committed_tokens_, pld_draft_,
      deferred_pld_tokens_;
  std::vector<std::byte> deferred_pld_trunk_bytes_;
  std::uint32_t pld_cooldown_remaining_ = 0U, pld_backoff_level_ = 0U,
                tree_step_index_ = 0U,
                pld_streak_bridge_misses_ = 0U;
  std::uint64_t inflight_producer_id_ = 0;
  std::size_t inflight_committed_offset_ = 0;
  std::size_t pending_inflight_flush_save_offset_ = 0;
  std::vector<std::size_t> inflight_awaited_offsets_;
  std::vector<PrefixCheckpointTarget> planned_checkpoint_targets_;
  std::vector<std::uint64_t> pre_matched_page_hashes_;
  EffectiveRopeScaling session_rope_scaling_{};
  std::string session_execution_identity_;
  std::vector<std::byte> pending_anchor_logits_;
  std::optional<TokenLogprobStep> pending_step_logprob_;
  bool pending_prefill_ = false, pending_was_first_chunk_ = false,
       pending_verify_ = false, pending_mtp_verify_ = false,
       pending_mtp_probe_ = false, pending_mtp_heterogeneous_ = false,
       pending_forced_draft_skip_ = false,
       needs_anchor_resample_ = false,
       mtp_primed_ = false, mtp_exited_ = false, matched_pinned_prefix_ = false,
       restored_pinned_prefix_ = false,
       pre_tail_pinned_ = false, post_decode_saved_ = false,
       saved_pre_gen_checkpoint_ = false,
       aborted_prefill_anchor_saved_ = false,
       pending_post_ttft_prefix_save_ = false,
       blend_attempted_ = false, prefill_kv_boundary_done_ = false,
       started_event_consumed_ = false, failed_ = false;
  std::uint64_t restored_hot_entry_id_ = 0;
  std::uint32_t pending_draft_common_end_ = 0;
  std::uint32_t pending_k_ = 0, pending_max_k_ = 0, mtp_pipe_slot_ = 0;
  DFlash2DraftResult pending_proposal_;
  std::unique_ptr<RoundCostRecorder> pending_cost_;
  RequestStats request_stats_;
  // [Stage2A] OMLX_M5_PHASE_TIMING=1 ledger (untouched when disabled).
  phase_timing::RequestLedger pt_;
  detail::Q4TreeDumpLedger q4_tree_dump_;
  detail::MoeUniqueDebugCollector moe_unique_dbg_;
  double pt_dec_begin_us_ = 0.0, pt_dec_end_us_ = 0.0;
  std::uint32_t pt_step_kind_ = 0U; // 0 other, 1 AR decode, 2 DFlash2 round
  std::size_t offset_ = 0, matched_tokens_ = 0, prefix_created_tokens_ = 0,
              pinned_zone_tokens_ = 0;
  std::uint64_t prefill_tokens_computed_ = 0;
  double prefill_wall_ms_ = 0.0;
  std::uint64_t matched_entry_id_ = 0, saved_think_anchor_id_ = 0,
                effective_session_id_hash_ = 0, active_junction_lease_id_ = 0;
  PrefixCheckpointKind matched_checkpoint_kind_ =
      PrefixCheckpointKind::SessionAnchor;
  std::uint32_t produced_ = 0, anchor_ = 0, in_flight_ar_token_ = 0;
  bool cold_wave_held_ = false;
  std::uint8_t cold_wave_hold_count_ = 0U;
  double last_commit_gpu_ms_ = 0.25;
  std::optional<QwenAsyncPrefillStep> in_flight_prefill_;
  std::optional<MtpAsyncPrimeStep> in_flight_mtp_prime_;
  std::optional<QwenAsyncArStep> in_flight_ar_;
  std::optional<InFlightDraftAhead> in_flight_draft_ahead_;
  std::optional<InFlightCommit> in_flight_commit_;
  MetalIcbProfile *deferred_commit_icb_ = nullptr;
  bool deferred_commit_other_timed_ = false;
};

NativeBackend::NativeBackend(const LoadOptions &options) : options_(options) {
  static_cast<void>(parse_sampling_contract(options.sampling_contract));
  if (options.max_context < 1024)
    throw std::invalid_argument("native backend requires max_context >= 1024");
  const std::filesystem::path model_dir(options.model_dir);
  std::error_code art_ec;
  const auto default_artifact =
      std::filesystem::is_regular_file(model_dir / "model.miv", art_ec) ||
              !std::filesystem::is_regular_file(model_dir / "model.omlxm5", art_ec)
          ? (model_dir / "model.miv")
          : (model_dir / "model.omlxm5");
  const auto artifact =
      override_or_default(options, "artifact", default_artifact);
  const auto metallib = override_or_default(
      options, "qwen_ar_metallib", model_dir / "omlx_m5_qwen_ar.metallib");
  const auto libraries =
      override_or_default(options, "kernel_directory", metallib.parent_path());
  ar_program_ = std::make_unique<NativeQwenState>(
      model_dir, artifact, libraries,
      static_cast<std::uint32_t>(options.max_context), options);
  if (ar_program_->mtp_shared_kv_pages != 0U) {
    auto reclaimer = [this] {
      bool evicted_any = false;
      std::uint64_t pinned_after = 0;
      {
        std::scoped_lock cache_lock(ar_program_->prefix_cache_mutex);
        evicted_any = ar_program_->prefix_cache.evict_for_mtp_page_pressure(
            [this](std::size_t s) -> QwenForward & {
              return ar_program_->program_at(s);
            });
        pinned_after = ar_program_->prefix_cache.pinned_count();
        if (evicted_any) {
          ar_program_->refresh_prefix_uma_accounting_locked();
        }
      }
      if (!evicted_any) {
        return false;
      }
      ar_program_->refresh_slot_kv_uma_accounting();
      std::scoped_lock lock(stats_mutex_);
      ++backend_stats_.prefix_evictions;
      backend_stats_.prefix_pinned_entries = pinned_after;
      return true;
    };
    ar_program_->mtp_kv_reclaimer_fn = reclaimer;
    for (std::size_t slot = 0; slot < ar_program_->occupied.size(); ++slot) {
      if (auto *ms = ar_program_->mtp_at(slot); ms != nullptr) {
        ms->set_kv_reclaimer(reclaimer);
      }
    }
  }
  if (options_.speculative.backend == SpeculativeBackend::dflash2) {
    options_.speculative.draft_tokens = ar_program_->slot_dflash_draft_tokens;
    if (options_.speculative.draft_tokens > 7U) {
      backend_stats_.spec_accept_hist.resize(16U, 0ULL);
    }
  }
  backend_stats_.backend_kind = "native";
  backend_stats_.model_execution_kind =
      ar_program_->config.num_experts ? "qwen_moe" : "qwen_dense";
  backend_stats_.artifact_id = ar_program_->artifact_id;
  backend_stats_.route_table_id = ar_program_->route_table_id;
  backend_stats_.sampling_contract_id =
      ar_program_->execution_fields.at("sampling");
  backend_stats_.numeric_contract_id =
      ar_program_->execution_fields.at("numeric");
  backend_stats_.chunk_policy_id = ar_program_->execution_fields.at("chunk");
  backend_stats_.execution_identity_id =
      execution_identity_digest(ar_program_->execution_fields);
  backend_stats_.compiled_execution_source_id =
      ar_program_->execution_fields.at("source");
  backend_stats_.kernel_bundle_id = ar_program_->execution_fields.at("kernel");
  backend_stats_.batch_execution_kind =
      ar_program_->shared_head_enabled
          ? "grouped_plus_shared_head_rerun_v1"
          : ar_program_->slot_batch_enabled ? "packed_shared_weights_v2"
                                            : "independent_slots_v1";
  if (options_.lora_mode.empty()) {
    options_.lora_mode = "merge";
  }
  backend_stats_.kernel_family = ar_program_->draft
                                     ? "qwen_dflash2_forward_a16_metal4"
                                     : ar_program_->mtp
                                           ? "qwen_mtp_forward_a16_metal4"
                                           : "qwen_forward_a16_metal4";
  backend_stats_.lora_adapter = ar_program_->lora_adapter_path;
  backend_stats_.lora_mode = ar_program_->lora_adapter_path.empty()
                                 ? std::string{}
                                 : ar_program_->lora_mode_active;
  backend_stats_.lora_buffer_bytes = ar_program_->lora_buffer_bytes;
  backend_stats_.lora_adapted_layers = ar_program_->lora_adapted_layers;
  populate_prefill_config_stats(options_, backend_stats_);
  backend_stats_.prefill_linear_mode_effective =
      prefill_linear_mode_to_string(ar_program_->effective_linear_mode);
  backend_stats_.prefill_linear_fallback = ar_program_->prefill_linear_fallback;
  backend_stats_.prefill_linear_fallback_reason =
      ar_program_->prefill_linear_fallback_reason;
  backend_stats_.model_quant_format = ar_program_->model_quant_format;
  backend_stats_.prefill_ane_active =
      ar_program_->program->ane_offload_active();
  backend_stats_.prefill_ane_split_alpha =
      ar_program_->program->ane_split_alpha();
  backend_stats_.prefill_ane_mode_effective =
      prefill_ane_mode_to_string(ar_program_->program->ane_mode_effective());
  backend_stats_.prefill_ane_inactive_reason =
      std::string(ar_program_->program->ane_inactive_reason());
  if (!backend_stats_.prefill_ane_active &&
      backend_stats_.prefill_ane_inactive_reason.empty() &&
      effective_load_prefill_ane_mode(options_) != PrefillAneMode::Off &&
      ar_program_->config.num_experts > 0) {
    backend_stats_.prefill_ane_inactive_reason = "moe_unsupported";
  }
  populate_kv_accel_config_stats(options_, backend_stats_);
  backend_stats_.kv_arch_adapter = ar_program_->kv_arch_adapter_name;
  backend_stats_.kv_accel_mode_effective = std::string(
      kv_accel_mode_to_string(ar_program_->kv_accel_resolution.effective_mode));
  backend_stats_.kv_accel_active = ar_program_->kv_accel_resolution.active;
  backend_stats_.kv_accel_inactive_reason =
      ar_program_->kv_accel_resolution.inactive_reason;
  populate_rope_scaling_config_stats(options_, backend_stats_);
  backend_stats_.rope_yarn_factor_effective =
      ar_program_->program->effective_rope_scaling().effective_factor;
  backend_stats_.rope_yarn_active =
      ar_program_->program->effective_rope_scaling().active;
  backend_stats_.kv_physical_pool_pages =
      ar_program_->program->kv_physical_pool_pages();
  backend_stats_.kv_logical_max_pages =
      ar_program_->program->kv_logical_max_pages();
  if (!ar_program_->load_fallback_reason.empty()) {
    backend_stats_.fallback_reason = ar_program_->load_fallback_reason;
  }
}

NativeBackend::~NativeBackend() {
  if (ar_program_) {
    ar_program_->stop_slot_builder();
  }
}

void NativeBackend::bind_owner(std::thread::id owner) {
  if (owner_.has_value() && *owner_ != owner) {
    throw std::logic_error("native backend owner may only be bound once");
  }
  owner_ = owner;
  if (ar_program_) {
    ar_program_->set_owner_thread_id(owner);
  }
}

void NativeBackend::assert_owner() const {
  if (!owner_.has_value() || *owner_ != std::this_thread::get_id()) {
    throw std::logic_error(
        "native backend mutation attempted outside the worker thread");
  }
}

ExecutionResult NativeBackend::execute(std::uint64_t /*request_id*/,
                                       const SubmitRequest &request,
                                       const std::atomic<bool> &cancelled,
                                       const EmitTokens &emit_tokens) {
  assert_owner();
  if (request.prompt_tokens.empty()) {
    return {.kind = EventKind::failed,
            .finish_reason = "error",
            .error = "native backend requires a non-empty prompt"};
  }
  if (std::ranges::any_of(request.prompt_tokens,
                          [](std::int32_t token) { return token < 0; })) {
    return {.kind = EventKind::failed,
            .finish_reason = "error",
            .error = "native backend prompt token is negative"};
  }
  GpuSamplingOptions sampling;
  try {
    const auto contract = parse_sampling_contract(options_.sampling_contract);
    const auto eff_pld =
        request.prompt_lookup.value_or(ar_program_->prompt_lookup_mode);
    const bool pld_may_verify =
        (ar_program_->gpu_verifier != nullptr) &&
        ((eff_pld == PromptLookupMode::On) ||
         (eff_pld == PromptLookupMode::Auto &&
          (ar_program_->slot_speculative || ar_program_->slot_mtp_enabled)));
    const bool spec_verify =
        ar_program_->slot_speculative || ar_program_->slot_mtp_enabled ||
        pld_may_verify;
    sampling = sampling_options(request.sampling, contract, spec_verify);
    sampling.contract = contract;
  } catch (...) {
    std::scoped_lock lock(stats_mutex_);
    backend_stats_.fallback_reason = "unsupported_sampling";
    throw;
  }
  {
    std::scoped_lock lock(stats_mutex_);
    backend_stats_.fallback_reason.clear();
  }
  if (cancelled.load(std::memory_order_acquire))
    return {.kind = EventKind::aborted, .finish_reason = "cancelled"};

  auto &owner = *ar_program_;
  (void)owner.commit_staged_slots_on_owner();
  owner.ensure_kv_awake_on_start();
  {
    std::scoped_lock occ_lock(owner.uma_reclaim_mutex);
    if (owner.occupied.at(0))
      throw std::logic_error("P09 active slot 0 already occupied");
    owner.occupied.at(0) = true;
  }
  struct Slot0Guard {
    NativeQwenState &owner;
    bool armed = true;
    ~Slot0Guard() {
      if (armed) {
        {
          std::scoped_lock occ_lock(owner.uma_reclaim_mutex);
          owner.occupied.at(0) = false;
        }
        owner.update_arbiter_active();
      }
    }
  } slot0_guard{owner};
  // Non-owning aliasing shared_ptr: task lives strictly on this stack frame.
  std::shared_ptr<std::atomic<bool>> cancel_alias(
      std::shared_ptr<std::atomic<bool>>{},
      const_cast<std::atomic<bool> *>(&cancelled));
  NativeTask task(*this, owner, 0, request, std::move(cancel_alias),
                  emit_tokens, sampling);
  slot0_guard.armed = false;
  for (;;) {
    if (auto out = task.advance()) {
      out->request_stats = task.request_stats();
      return *out;
    }
  }
}

std::unique_ptr<BackendTask>
NativeBackend::start(SubmitRequest request,
                     std::shared_ptr<std::atomic<bool>> cancelled,
                     EmitTokens emit) {
  return start(std::move(request), std::move(cancelled), nullptr,
               std::move(emit));
}

std::unique_ptr<BackendTask>
NativeBackend::start(SubmitRequest request,
                     std::shared_ptr<std::atomic<bool>> cancelled,
                     std::shared_ptr<std::atomic<std::uint8_t>> cancel_flags,
                     EmitTokens emit) {
  assert_owner();
  if (request.prompt_tokens.empty() ||
      std::ranges::any_of(request.prompt_tokens,
                          [](std::int32_t token) { return token < 0; }))
    throw std::invalid_argument("native backend requires nonnegative prompt");
  auto &owner = *ar_program_;
  GpuSamplingOptions sampling;
  try {
    const auto contract = parse_sampling_contract(options_.sampling_contract);
    const auto eff_pld =
        request.prompt_lookup.value_or(owner.prompt_lookup_mode);
    const bool pld_may_verify =
        (owner.gpu_verifier != nullptr) &&
        ((eff_pld == PromptLookupMode::On) ||
         (eff_pld == PromptLookupMode::Auto &&
          (owner.slot_speculative || owner.slot_mtp_enabled)));
    const bool spec_verify =
        owner.slot_speculative || owner.slot_mtp_enabled || pld_may_verify;
    sampling = sampling_options(request.sampling, contract, spec_verify);
    sampling.contract = contract;
  } catch (...) {
    std::scoped_lock lock(stats_mutex_);
    backend_stats_.fallback_reason = "unsupported_sampling";
    throw;
  }
  {
    std::scoped_lock lock(stats_mutex_);
    backend_stats_.fallback_reason.clear();
  }
  owner.ensure_kv_awake_on_start();
  bool any_free = false;
  for (bool occ : owner.occupied) {
    if (!occ) {
      any_free = true;
      break;
    }
  }
  if (!any_free)
    throw std::logic_error("P09 active slot admission exceeded");

  const std::uint64_t session_hash = compute_request_session_hash(request);
  const SessionStreamRole req_role = request.stream_role;

  std::optional<SharedPrefixCache<SamplingKey>::PreMatchedPrefix> pre_matched;
  std::optional<std::size_t> preferred_slot;
  if (owner.prefix_cache.enabled()) {
    const auto start_rope = owner.resolve_session_rope_scaling(
        request.prompt_tokens.size(), request.max_new_tokens);
    const auto start_exec_id =
        owner.session_execution_identity_for(start_rope);
    const auto key_tokens =
        build_prefix_cache_tokens(request.prompt_tokens, request.vision_input.get());
    auto prepared = owner.prefix_cache.prepare_match_u32(key_tokens);
    {
      std::scoped_lock payload_lock(owner.prefix_payload_mutex);
      owner.prefix_cache.drain_completed_archives();
    }
    std::scoped_lock cache_lock(owner.prefix_cache_mutex);
    pre_matched = owner.prefix_cache.pre_match(
        start_exec_id, std::move(prepared),
        owner.effective_prefill_contract(), owner.mtp_shared_kv_pages != 0U,
        /*include_cold=*/owner.prefix_cache.nvme_tier_active(),
        /*take_waiting_lease=*/false);
    if (pre_matched->hot_match.has_value()) {
      preferred_slot = pre_matched->hot_match->preferred_slot;
    }
  }

  const std::size_t num_slots = owner.occupied.size();
  const auto slot_role_at = [&](std::size_t s) noexcept -> SessionStreamRole {
    return (s < owner.slot_last_stream_role.size())
               ? owner.slot_last_stream_role[s]
               : SessionStreamRole::MainInteractive;
  };
  const auto slot_hash_at = [&](std::size_t s) noexcept -> std::uint64_t {
    return (s < owner.slot_last_session_hash.size())
               ? owner.slot_last_session_hash[s]
               : 0ULL;
  };
  const auto slot_tick_at = [&](std::size_t s) noexcept -> std::uint64_t {
    return (s < owner.slot_last_used_tick.size())
               ? owner.slot_last_used_tick[s]
               : 0ULL;
  };
  const auto slot_cold_frontier = [&](std::size_t s) noexcept -> bool {
    return (s >= owner.slot_dflash_prefix.size() ||
            owner.slot_dflash_prefix[s].tokens.empty()) &&
           (s >= owner.slot_mtp_post_frontier.size() ||
            (owner.slot_mtp_post_frontier[s].tokens.empty() &&
             owner.slot_mtp_think_frontier[s].tokens.empty()));
  };

  std::size_t slot = num_slots;
  if (req_role == SessionStreamRole::MainInteractive) {
    // MainInteractive slot selection:
    // 1. Warm MainInteractive session affinity (or same-role hot-match slot)
    // 2. Slot 0 when cold/free (or last used by auxiliary)
    // 3. Auxiliary-last-used idle slot before stealing another MainInteractive
    // 4. Cold-frontier LRU idle slot -> Global LRU idle slot
    if (session_hash != 0ULL) {
      std::uint64_t best_tick = 0ULL;
      for (std::size_t s = 0; s < num_slots; ++s) {
        if (owner.occupied[s])
          continue;
        if (owner.slot_initialized(s) && slot_hash_at(s) == session_hash &&
            slot_role_at(s) == SessionStreamRole::MainInteractive &&
            slot_tick_at(s) >= best_tick) {
          best_tick = slot_tick_at(s);
          slot = s;
        }
      }
    }
    if (slot >= num_slots && preferred_slot.has_value() &&
        *preferred_slot < num_slots && !owner.occupied[*preferred_slot] &&
        owner.slot_initialized(*preferred_slot) &&
        (*preferred_slot == 0U ||
         slot_role_at(*preferred_slot) == SessionStreamRole::MainInteractive)) {
      slot = *preferred_slot;
    }
    // [MODEL:Qwen4-35B-A3B] Keep uncontended solo MainInteractive requests (stateless or
    // auto-derived session IDs) on primary slot 0 so 4K..256K prefill uses slot 0's 4096-row
    // workspace directly and greedy Auto PLD gets full M=24 (k=23) verify scratch.
    // [MODEL:Qwen3.8-Flash-Next] Apply identical solo primary slot-0 routing to H=2560, E=512.
    const bool qwen4_solo_primary =
        owner.config.is_qwen4_exp &&
        ((owner.config.hidden_size == 2048 && owner.config.num_experts == 256) ||
         (owner.config.hidden_size == 2560 && owner.config.num_experts == 512)) &&
        owner.active_occupied_count() == 0U &&
        (owner.qwen4_dual_draft_active() || request.session_id.empty() ||
         std::string_view(request.session_id).starts_with("auto_"));
    if (slot >= num_slots && num_slots > 0U && !owner.occupied[0U] &&
        (slot_hash_at(0U) == 0ULL ||
         slot_role_at(0U) != SessionStreamRole::MainInteractive ||
         slot_cold_frontier(0U) || qwen4_solo_primary)) {
      slot = 0U;
    }
    if (slot >= num_slots) {
      std::uint64_t oldest_aux_tick = UINT64_MAX;
      std::size_t init_aux_slot = num_slots;
      std::uint64_t oldest_cold_tick = UINT64_MAX;
      std::size_t init_cold_slot = num_slots;
      std::uint64_t oldest_any_tick = UINT64_MAX;
      std::size_t init_any_slot = num_slots;
      std::size_t uninit_slot = num_slots;
      for (std::size_t s = 0; s < num_slots; ++s) {
        if (owner.occupied[s])
          continue;
        if (!owner.slot_initialized(s)) {
          if (uninit_slot == num_slots) {
            uninit_slot = s;
          }
          continue;
        }
        const std::uint64_t tick = slot_tick_at(s);
        if (slot_role_at(s) != SessionStreamRole::MainInteractive &&
            tick < oldest_aux_tick) {
          oldest_aux_tick = tick;
          init_aux_slot = s;
        }
        if (slot_cold_frontier(s) && tick < oldest_cold_tick) {
          oldest_cold_tick = tick;
          init_cold_slot = s;
        }
        if (tick < oldest_any_tick) {
          oldest_any_tick = tick;
          init_any_slot = s;
        }
      }
      if (init_aux_slot < num_slots) {
        slot = init_aux_slot;
      } else if (init_cold_slot < num_slots) {
        slot = init_cold_slot;
      } else if (init_any_slot < num_slots) {
        slot = init_any_slot;
      } else {
        slot = uninit_slot;
      }
    }
  } else {
    // StructuredClassifier / BoundedAuxiliary Slot 0 protection:
    // 1. Idle slot s >= 1 (or s == 0 only when 1..N-1 are all busy) matching
    //    (slot_last_session_hash[s] == session_hash && slot_last_stream_role[s] == req_role)
    // 2. Idle slot s >= 1 (from max_concurrency - 1 down to 1) whose
    //    slot_last_stream_role[s] != MainInteractive or slot_last_session_hash[s] == 0
    //    (or LRU idle s >= 1 if all idle s >= 1 hold warm MainInteractive state)
    // 3. Only use slot 0 if max_concurrency == 1 or all slots 1..N-1 are busy.
    if (session_hash != 0ULL && num_slots >= 2U) {
      std::uint64_t best_tick = 0ULL;
      for (std::size_t s = num_slots; s-- > 1U;) {
        if (owner.occupied[s])
          continue;
        if (owner.slot_initialized(s) && slot_hash_at(s) == session_hash &&
            slot_role_at(s) == req_role &&
            slot_tick_at(s) >= best_tick) {
          best_tick = slot_tick_at(s);
          slot = s;
        }
      }
    }
    if (slot >= num_slots && num_slots >= 2U) {
      // Stage 6D-A: prefer already-initialized idle secondary slots before
      // materializing fresh secondary slots (and walk ascending 1..num_slots-1
      // so low-concurrency bursts stay on a small initialized slot frontier).
      std::size_t init_non_main_slot = num_slots;
      std::uint64_t oldest_init_non_main_tick = UINT64_MAX;
      std::size_t uninit_non_main_slot = num_slots;
      std::size_t any_init_secondary_slot = num_slots;
      std::uint64_t oldest_init_secondary_tick = UINT64_MAX;
      std::size_t any_uninit_secondary_slot = num_slots;
      for (std::size_t s = 1U; s < num_slots; ++s) {
        if (owner.occupied[s])
          continue;
        const bool is_init = owner.slot_initialized(s);
        const std::uint64_t tick = slot_tick_at(s);
        if (slot_role_at(s) != SessionStreamRole::MainInteractive ||
            slot_hash_at(s) == 0ULL) {
          if (is_init) {
            if (tick < oldest_init_non_main_tick) {
              oldest_init_non_main_tick = tick;
              init_non_main_slot = s;
            }
          } else if (uninit_non_main_slot == num_slots) {
            uninit_non_main_slot = s;
          }
        }
        if (is_init) {
          if (tick < oldest_init_secondary_tick) {
            oldest_init_secondary_tick = tick;
            any_init_secondary_slot = s;
          }
        } else if (any_uninit_secondary_slot == num_slots) {
          any_uninit_secondary_slot = s;
        }
      }
      if (init_non_main_slot < num_slots) {
        slot = init_non_main_slot;
      } else if (any_init_secondary_slot < num_slots) {
        slot = any_init_secondary_slot;
      } else if (num_slots > 0U && !owner.occupied[0U] &&
                 owner.slot_initialized(0U)) {
        slot = 0U;
      } else if (uninit_non_main_slot < num_slots) {
        slot = uninit_non_main_slot;
      } else {
        slot = any_uninit_secondary_slot;
      }
    }
    if (slot >= num_slots) {
      slot = 0U;
    }
  }

  {
    std::scoped_lock occ_lock(owner.uma_reclaim_mutex);
    owner.occupied[slot] = true;
  }
  try {
    owner.ensure_slot_initialized(slot);
    return std::make_unique<NativeTask>(
        *this, owner, slot, std::move(request), std::move(cancelled),
        std::move(emit), sampling, std::move(cancel_flags),
        std::move(pre_matched));
  } catch (...) {
    {
      std::scoped_lock occ_lock(owner.uma_reclaim_mutex);
      owner.occupied[slot] = false;
    }
    owner.update_arbiter_active();
    throw;
  }
}

WaitingPrefixMatch NativeBackend::acquire_waiting_prefix_lease(
    std::span<const std::int32_t> prompt_tokens) {
  if (!ar_program_ || prompt_tokens.empty()) {
    return {};
  }
  auto &owner = *ar_program_;
  if (!owner.prefix_cache.enabled()) {
    return {};
  }
  const auto start_rope =
      owner.resolve_session_rope_scaling(prompt_tokens.size(), 0);
  const auto start_exec_id = owner.session_execution_identity_for(start_rope);
  auto prepared = owner.prefix_cache.prepare_match(prompt_tokens);
  std::scoped_lock cache_lock(owner.prefix_cache_mutex);
  const auto pm = owner.prefix_cache.pre_match(
      start_exec_id, std::move(prepared), owner.effective_prefill_contract(),
      owner.mtp_shared_kv_pages != 0U,
      /*include_cold=*/owner.prefix_cache.nvme_tier_active(),
      /*take_waiting_lease=*/true);
  std::size_t best_matched = 0;
  if (pm.hot_match.has_value()) {
    best_matched = std::max(best_matched, pm.hot_match->matched_tokens);
  }
  if (pm.cold_match.has_value()) {
    best_matched = std::max(best_matched, pm.cold_match->matched_tokens);
  }
  return WaitingPrefixMatch{
      .entry_id = pm.waiting_lease_entry_id,
      .matched_tokens = static_cast<std::uint32_t>(best_matched),
  };
}

void NativeBackend::release_waiting_prefix_lease(
    std::uint64_t entry_id) noexcept {
  if (!ar_program_ || entry_id == 0ULL) {
    return;
  }
  try {
    std::scoped_lock cache_lock(ar_program_->prefix_cache_mutex);
    static_cast<void>(ar_program_->prefix_cache.release_waiting_lease(entry_id));
  } catch (...) {
  }
}

bool NativeBackend::should_defer_for_inflight_prefix(
    std::span<BackendTask *const> active_tasks,
    const SubmitRequest &pending_request,
    std::size_t already_matched_tokens) {
  if (!ar_program_ || active_tasks.empty() ||
      pending_request.prompt_tokens.size() < 2U) {
    return false;
  }
  auto &owner = *ar_program_;
  if (!owner.inflight_prefix_share_enabled ||
      q4_s10_inflight_prefix_share_disabled() ||
      !owner.prefix_cache.enabled() ||
      !owner.prefix_cache.has_inflight_producers()) {
    return false;
  }
  if (pending_request.vision_input != nullptr &&
      !pending_request.vision_input->images.empty()) {
    return false;
  }
  const auto contract = owner.effective_prefill_contract();
  const std::size_t align =
      (contract == SamplingContract::PositionCoupledV1) ? 1024U : 64U;
  const std::size_t min_gain =
      std::max<std::size_t>(kMinInflightPrefixShareTokens, align);
  if (pending_request.prompt_tokens.size() <= already_matched_tokens + min_gain) {
    return false;
  }
  std::vector<std::uint32_t> waiter_u32;
  waiter_u32.reserve(pending_request.prompt_tokens.size());
  for (std::int32_t tok : pending_request.prompt_tokens) {
    if (tok < 0) {
      return false;
    }
    waiter_u32.push_back(static_cast<std::uint32_t>(tok));
  }
  const auto waiter_rope = owner.resolve_session_rope_scaling(
      waiter_u32.size(), pending_request.max_new_tokens);
  const auto waiter_exec_id =
      owner.session_execution_identity_for(waiter_rope);

  std::optional<SharedPrefixCache<SamplingKey>::InFlightPrefixMatch> match;
  {
    std::scoped_lock cache_lock(owner.prefix_cache_mutex);
    match = owner.prefix_cache.find_inflight_prefix_match(
        waiter_exec_id, waiter_u32, already_matched_tokens, contract, min_gain);
  }
  if (!match.has_value()) {
    return false;
  }
  for (BackendTask *bt : active_tasks) {
    auto *producer = static_cast<NativeTask *>(bt);
    if (producer != nullptr &&
        producer->inflight_producer_id_ == match->producer_id) {
      const bool registered = producer->register_inflight_checkpoint_target(
          match->shared_boundary, match->requires_flush_at_current);
      if (registered && trace_native_requests()) {
        std::fprintf(stderr,
                     "miv inflight_prefix_wait producer_slot=%zu boundary=%zu "
                     "producer_off=%zu flush=%d\n",
                     producer->slot_, match->shared_boundary,
                     producer->offset_,
                     int(match->requires_flush_at_current));
      }
      return registered;
    }
  }
  return false;
}

bool NativeBackend::batch_enabled() const {
  return ar_program_->slot_batch_enabled;
}

std::vector<std::optional<ExecutionResult>>
NativeBackend::advance_batch(std::span<BackendTask *const> tasks,
                             const std::function<bool()> &warm_admission_pending) {
  assert_owner();
  auto &owner = *ar_program_;
  struct BatchTrace {
    using Clock = std::chrono::steady_clock;
    Clock::time_point begin;
    std::size_t tasks;
    ~BatchTrace() {
      if (begin == Clock::time_point{})
        return;
      const auto end = Clock::now();
      const double wall =
          std::chrono::duration<double, std::milli>(end - begin).count();
      if (wall >= 150.0) {
        std::fprintf(stderr, "miv native_batch tasks=%zu wall_ms=%.3f "
                             "at_ms=%.3f\n",
                     tasks, wall, std::chrono::duration<double, std::milli>(
                                      end.time_since_epoch()).count());
      }
    }
  } batch_trace{trace_native_requests() ? BatchTrace::Clock::now()
                                       : BatchTrace::Clock::time_point{},
                tasks.size()};
  {
    std::scoped_lock payload_lock(owner.prefix_payload_mutex);
    owner.prefix_cache.drain_completed_archives();
  }
  std::vector<std::optional<ExecutionResult>> outcomes(tasks.size());
  std::vector<std::size_t> eligible;
  std::vector<std::size_t> decode_slots;
  std::vector<std::size_t> non_batchable;
  bool prefill_step_done = false;
  const auto should_yield_for_admission = [&] {
    if (!prefill_step_done || !owner.yield_for_warm_admission ||
        tasks.size() >= owner.occupied.size() || !warm_admission_pending ||
        !warm_admission_pending())
      return false;
    if (trace_native_requests())
      std::fprintf(stderr, "miv warm_admission_yield active=%zu\n", tasks.size());
    return true;
  };
  const auto flush_all_in_flight_commits = [&]() {
    for (std::size_t k = 0; k < tasks.size(); ++k) {
      if (outcomes[k].has_value())
        continue;
      auto *t = static_cast<NativeTask *>(tasks[k]);
      if (!t->has_pending_commit())
        continue;
      try {
        t->flush_in_flight_commit();
      } catch (const std::exception &error) {
        t->drain_in_flight_commit();
        outcomes[k] = ExecutionResult{.kind = EventKind::failed,
                                      .finish_reason = "error",
                                      .error = error.what()};
      }
    }
  };

  for (std::size_t i = 0; i < tasks.size(); ++i) {
    auto *task = dynamic_cast<NativeTask *>(tasks[i]);
    if (!task)
      throw std::logic_error("P10 nonnative batch task");
    if (task->is_hard_aborted()) {
      task->drain_in_flight_prefill();
      task->drain_in_flight_ar();
      task->drain_in_flight_draft_ahead(false);
      task->drain_in_flight_commit();
      if (task->pending_verify_) {
        try {
          task->program().abort_verify();
        } catch (...) {
        }
        task->pending_verify_ = false;
      }
      if (task->offset_ < task->prompt_.size() ||
          (prefix_detail::q4_s10_junction_pin_enabled() &&
           task->offset_ == task->prompt_.size() && task->produced_ == 0U)) {
        task->maybe_save_aborted_prefill_anchor();
      }
      outcomes[i] = ExecutionResult{.kind = EventKind::aborted,
                                    .finish_reason = "cancelled"};
      continue;
    }
    if (task->is_soft_stopped()) {
      try {
        outcomes[i] = task->handle_soft_stop();
      } catch (const std::exception &error) {
        outcomes[i] = ExecutionResult{.kind = EventKind::failed,
                                      .finish_reason = "error",
                                      .error = error.what()};
      }
      continue;
    }
    if (task->offset_ < task->prompt_.size() || (task->produced_ & 15U) == 0U) {
      if (auto emergency =
              task->check_uma_emergency_abort(task->offset_ < task->prompt_.size())) {
        outcomes[i] = std::move(*emergency);
        continue;
      }
    }
    if (tasks.size() >= 2) {
      try {
        // [MODEL:Qwen4-35B-A3B] Packed B>=2 batches must share v1 draft; drain v2 first.
        task->fallback_v2_to_v1_for_batch();
      } catch (const std::exception &error) {
        task->drain_in_flight_commit();
        outcomes[i] = ExecutionResult{.kind = EventKind::failed,
                                      .finish_reason = "error",
                                      .error = error.what()};
        continue;
      }
      if (task->in_flight_draft_ahead_.has_value()) {
        task->drain_in_flight_draft_ahead(true);
      }
      try {
        if (task->in_flight_prefill_.has_value() ||
            task->in_flight_mtp_prime_.has_value()) {
          task->flush_in_flight_prefill(false);
        }
      } catch (const std::exception &error) {
        task->drain_in_flight_prefill();
        task->drain_in_flight_commit();
        outcomes[i] = ExecutionResult{.kind = EventKind::failed,
                                      .finish_reason = "error",
                                      .error = error.what()};
        continue;
      }
      if (task->in_flight_ar_.has_value()) {
        const bool was_cancelled = task->is_hard_aborted();
        try {
          const auto dec_t0 = RoundCostRecorder::Clock::now();
          outcomes[i] = task->advance_contended(0, true);
          const double dec_ms = RoundCostRecorder::milliseconds(dec_t0);
          if (!was_cancelled) {
            owner.scheduler.observe_decode_round(1.0, dec_ms);
            std::scoped_lock lock(stats_mutex_);
            ++backend_stats_.batch_fallback_steps;
          }
          if (!outcomes[i].has_value()) {
            decode_slots.push_back(task->slot_);
          }
        } catch (const std::exception &error) {
          task->drain_in_flight_ar();
          outcomes[i] = ExecutionResult{.kind = EventKind::failed,
                                        .finish_reason = "error",
                                        .error = error.what()};
        }
        continue;
      }
    }
    if (!task->is_hard_aborted() && !task->is_soft_stopped() &&
        task->offset_ >= task->prompt_.size()) {
      decode_slots.push_back(task->slot_);
    }
    if (task->batchable()) {
      eligible.push_back(i);
    } else {
      non_batchable.push_back(i);
    }
  }

  // [MODEL:Qwen3.8-Flash-Next] Also covers Qwen4-35B-A3B under symmetric cold
  // [MODEL:Qwen3.8-27B] Also covers Qwen3.8-27B Dense under SymCold.
  // prefill: when >=1 coalesced cold slot finishes prefill (produced_ == 0)
  // slightly ahead of comparable cold siblings (<= primary_ws_rows), hold
  // first-token publication at-most-once so the cold burst finishes prefill
  // before anyone enters Decode and avoids Decode-Protect fragmentation.
  if (!qwen4_symmetric_cold_prefill_disabled() &&
      (owner.config.is_qwen4_exp ||
       (is_qwen38_27b_dense_config(owner.config) &&
        !q27b_sym_cold_disabled()) ||
       (is_muse_glimmer_15_30b_config(owner.config) &&
        !muse15_s4_spec_unlock_disabled())) &&
      !decode_slots.empty() && tasks.size() >= 2U) {
    const std::size_t primary_ws_rows =
        owner.program_at(0).memory_plan().workspace_rows;
    const std::size_t min_cold_prompt =
        std::min<std::size_t>(512U, primary_ws_rows);
    bool any_active_decode_produced = false;
    bool all_done_are_cold_coalesced = true;
    bool all_pending_comparable_cold = true;
    std::size_t max_done_prompt = 0U;
    std::size_t pending_cold_siblings = 0U;
    const bool muse_multi_hold =
        is_muse_glimmer_15_30b_config(owner.config) &&
        !muse15_s55_symcold_b4_disabled();
    const auto cold_uncached_len = [](const NativeTask *t) -> std::size_t {
      return (t->prompt_.size() > t->matched_tokens_)
                 ? (t->prompt_.size() - t->matched_tokens_)
                 : 0U;
    };
    const auto is_cold_prompt = [&](const NativeTask *t) -> bool {
      if (muse_multi_hold) {
        return t->matched_tokens_ * 4U <= t->prompt_.size();
      }
      return t->matched_tokens_ == 0U;
    };
    for (std::size_t idx = 0; idx < tasks.size(); ++idx) {
      if (outcomes[idx].has_value())
        continue;
      const auto *t = static_cast<const NativeTask *>(tasks[idx]);
      if (t->is_hard_aborted() || t->is_soft_stopped())
        continue;
      if (t->produced_ > 0U || t->in_flight_ar_.has_value()) {
        any_active_decode_produced = true;
        break;
      }
      if (t->offset_ >= t->prompt_.size()) {
        // [MODEL:Muse-Glimmer-1.5-30B] Stage 5.5 (P0-C): Hold finished cold slots
        // across multiple ticks until sibling slots finish prefill (bounded <= 7
        // holds) and allow >=75%-cold waves (e.g. 128-tok system prompt hits)
        // so Conc B=4 (8K) doesn't stagger after tick 1.
        const std::size_t max_hold_ticks =
            std::min<std::size_t>(7U, std::max<std::size_t>(1U, tasks.size() - 1U));
        const bool hold_exhausted =
            muse_multi_hold ? (std::size_t(t->cold_wave_hold_count_) >= max_hold_ticks)
                            : t->cold_wave_held_;
        const std::size_t eff_len =
            muse_multi_hold ? cold_uncached_len(t) : t->prompt_.size();
        if (hold_exhausted || !is_cold_prompt(t) ||
            eff_len < min_cold_prompt ||
            eff_len > primary_ws_rows) {
          all_done_are_cold_coalesced = false;
          break;
        }
        max_done_prompt = std::max(max_done_prompt, eff_len);
      } else {
        if (!is_cold_prompt(t) ||
            (t->prompt_.size() - t->offset_) > primary_ws_rows) {
          all_pending_comparable_cold = false;
          break;
        }
        ++pending_cold_siblings;
      }
    }
    bool pending_sizes_bounded = false;
    if (!any_active_decode_produced && all_done_are_cold_coalesced &&
        all_pending_comparable_cold && pending_cold_siblings > 0U &&
        max_done_prompt >= min_cold_prompt) {
      pending_sizes_bounded = true;
      for (std::size_t idx = 0; idx < tasks.size(); ++idx) {
        if (outcomes[idx].has_value())
          continue;
        const auto *t = static_cast<const NativeTask *>(tasks[idx]);
        if (t->is_hard_aborted() || t->is_soft_stopped() ||
            t->offset_ >= t->prompt_.size()) {
          continue;
        }
        const std::size_t pend_len =
            muse_multi_hold ? cold_uncached_len(t) : t->prompt_.size();
        if (pend_len > max_done_prompt * 2U) {
          pending_sizes_bounded = false;
          break;
        }
      }
    }
    if (pending_sizes_bounded) {
      for (std::size_t idx = 0; idx < tasks.size(); ++idx) {
        if (outcomes[idx].has_value())
          continue;
        auto *t = static_cast<NativeTask *>(tasks[idx]);
        if (!t->is_hard_aborted() && !t->is_soft_stopped() &&
            t->offset_ >= t->prompt_.size()) {
          t->cold_wave_held_ = true;
          if (t->cold_wave_hold_count_ < 255U) {
            ++t->cold_wave_hold_count_;
          }
        }
      }
      decode_slots.clear();
      const auto is_done_prefill_idx = [&](std::size_t idx) {
        const auto *t = static_cast<const NativeTask *>(tasks[idx]);
        return t->offset_ >= t->prompt_.size();
      };
      std::erase_if(eligible, is_done_prefill_idx);
      std::erase_if(non_batchable, is_done_prefill_idx);
    }
  }

  struct MtpPrimeSpec {
    NativeTask *task = nullptr;
    std::span<const std::uint32_t> chunk{};
    bool was_first_chunk = false;
    U32 row_off = 0U;
  };
  auto prime_mtp_tasks = [&](std::span<const MtpPrimeSpec> specs,
                             bool from_packed_primary) -> std::vector<double> {
    if (owner.config.is_qwen4_exp) {
      from_packed_primary = false;
    }
    std::vector<double> prime_gpu_ms(specs.size(), 0.0);
    std::vector<std::size_t> active;
    active.reserve(specs.size());
    for (std::size_t k = 0; k < specs.size(); ++k) {
      if (specs[k].task && specs[k].task->mtp_active() &&
          !specs[k].chunk.empty()) {
        active.push_back(k);
      }
    }
    if (active.empty()) {
      return prime_gpu_ms;
    }
    if (active.size() == 1U) {
      const std::size_t k = active[0];
      const auto &sp = specs[k];
      const bool force_delegated = from_packed_primary && (sp.task->slot_ != 0U);
      const U32 row_off = from_packed_primary ? sp.row_off : 0U;
      const auto sub = sp.task->mtp()->prime_prefill_chunk(
          sp.chunk, sp.was_first_chunk, true, row_off, force_delegated);
      prime_gpu_ms[k] = sub.timing.gpu_ms;
      return prime_gpu_ms;
    }

    std::vector<std::size_t> prepared_idx;
    std::vector<MtpPreparedPrime> prepared;
    std::vector<std::size_t> fallback_idx;
    bool all_first_chunk = true;
    for (std::size_t k : active) {
      const auto &sp = specs[k];
      const bool force_delegated = from_packed_primary && (sp.task->slot_ != 0U);
      const U32 row_off = from_packed_primary ? sp.row_off : 0U;
      auto prep = sp.task->mtp()->prepare_prime_prefill_chunk(
          sp.chunk, sp.was_first_chunk, true, row_off, force_delegated);
      if (prep.has_value()) {
        all_first_chunk = all_first_chunk && sp.was_first_chunk;
        prepared_idx.push_back(k);
        prepared.push_back(*prep);
      } else {
        fallback_idx.push_back(k);
      }
    }
    if (!prepared.empty()) {
      if (all_first_chunk) {
        std::vector<MetalIcbProfile *> icbs;
        icbs.reserve(prepared.size() * 2U);
        for (const auto &pr : prepared) {
          if (pr.prime_icb)
            icbs.push_back(pr.prime_icb);
          if (pr.save_icb)
            icbs.push_back(pr.save_icb);
        }
        const auto sub = owner.context.replay_icb_batch(icbs);
        const double share = sub.timing.gpu_ms / double(prepared.size());
        for (std::size_t k : prepared_idx)
          prime_gpu_ms[k] = share;
      } else {
        std::vector<MetalIcbProfile *> prime_icbs;
        std::vector<MetalIcbProfile *> save_icbs;
        prime_icbs.reserve(prepared.size());
        save_icbs.reserve(prepared.size());
        for (const auto &pr : prepared) {
          if (pr.prime_icb)
            prime_icbs.push_back(pr.prime_icb);
          if (pr.save_icb)
            save_icbs.push_back(pr.save_icb);
        }
        double total_ms = 0.0;
        if (!prime_icbs.empty())
          total_ms += owner.context.replay_icb_batch(prime_icbs).timing.gpu_ms;
        if (!save_icbs.empty())
          total_ms += owner.context.replay_icb_batch(save_icbs).timing.gpu_ms;
        const double share = total_ms / double(prepared.size());
        for (std::size_t k : prepared_idx)
          prime_gpu_ms[k] = share;
      }
    }
    for (std::size_t k : fallback_idx) {
      const auto &sp = specs[k];
      const bool force_delegated = from_packed_primary && (sp.task->slot_ != 0U);
      const U32 row_off = from_packed_primary ? sp.row_off : 0U;
      const auto sub = sp.task->mtp()->prime_prefill_chunk(
          sp.chunk, sp.was_first_chunk, true, row_off, force_delegated);
      prime_gpu_ms[k] = sub.timing.gpu_ms;
    }
    return prime_gpu_ms;
  };

  owner.refresh_pressure_owner(decode_slots);

  // StreamGate physical KV page watermark protection (Module E.4):
  // When free pages drop below active_decode_slots * 4 (256 tokens/slot), pause
  // prefill expansion so active decode streams finish and reclaim physical pages.
  bool stream_gate_pause_prefill = false;
  bool stream_gate_strict_owner = false;
  if (!decode_slots.empty() && owner.program != nullptr) {
    if (const auto *pool = owner.program->kv_page_pool();
        pool != nullptr && pool->physical_pages() > 0U) {
      const std::uint32_t free_p = pool->free_pages();
      const std::uint32_t growable_p =
          (owner.program->can_grow_kv_pool() &&
           owner.program->max_kv_pool_pages() > pool->physical_pages())
              ? (owner.program->max_kv_pool_pages() - pool->physical_pages())
              : 0U;
      const std::uint32_t eff_free_p = free_p + growable_p;
      const std::uint32_t dec_n = static_cast<std::uint32_t>(decode_slots.size());
      stream_gate_pause_prefill = (eff_free_p < dec_n * 4U);
      stream_gate_strict_owner = (dec_n > 1U && eff_free_p < dec_n * 2U);
      if (stream_gate_strict_owner &&
          !owner.scheduler.progress_owner_slot.has_value()) {
        std::size_t best_slot = decode_slots.front();
        std::uint32_t max_pos = owner.program_at(best_slot).position();
        for (std::size_t s : decode_slots) {
          const auto pos = owner.program_at(s).position();
          if (pos > max_pos) {
            max_pos = pos;
            best_slot = s;
          }
        }
        owner.scheduler.progress_owner_slot = best_slot;
      }
    }
  }
  if (stream_gate_strict_owner &&
      owner.scheduler.progress_owner_slot.has_value()) {
    const std::size_t owner_slot = *owner.scheduler.progress_owner_slot;
    std::erase_if(eligible, [&](std::size_t idx) {
      auto *t = static_cast<NativeTask *>(tasks[idx]);
      return t->slot_ != owner_slot;
    });
  }

  // Packed Multi-Slot TTFT Prefill: when no decodes are active and >= 2 fresh
  // single-chunk prefills fit inside the shared workspace_rows_ (up to ws_cap),
  // execute them together in 1 packed CB instead of 2B - 1 serial prefill CBs!
  if (owner.slot_batch_enabled &&
      (!owner.config.is_qwen4_exp || !qwen4_packed_batch_disabled()) &&
      decode_slots.empty() && !owner.shared_head && tasks.size() >= 2U) {
    const std::size_t ws_cap =
        owner.config.is_qwen4_exp
            ? std::min<std::size_t>(
                  owner.program->memory_plan().workspace_rows, 24U)
            : owner.program->memory_plan().workspace_rows;
    struct PrefillCand {
      std::size_t index = 0;
      NativeTask *task = nullptr;
      std::size_t old_offset = 0;
      std::size_t rem = 0;
    };
    std::vector<PrefillCand> cands;
    cands.reserve(tasks.size());
    for (std::size_t i = 0; i < tasks.size(); ++i) {
      auto *task = static_cast<NativeTask *>(tasks[i]);
      if (outcomes[i].has_value() || task->is_hard_aborted() ||
          task->is_soft_stopped() || task->in_flight_ar_.has_value() ||
          task->in_flight_prefill_.has_value() ||
          task->in_flight_mtp_prime_.has_value() ||
          task->has_pending_commit() ||
          task->offset_ >= task->prompt_.size()) {
        continue;
      }
      const std::size_t slot_ws_cap = std::min<std::size_t>(
          ws_cap, task->program().memory_plan().workspace_rows);
      const std::size_t rem = task->prompt_.size() - task->offset_;
      const std::size_t next_uncontended = prefill_next_uncontended_chunk(
          task->offset_, task->prompt_.size(),
          owner.effective_prefill_contract(), std::uint32_t(slot_ws_cap));
      if (rem == 0 || rem > slot_ws_cap || rem != next_uncontended ||
          task->program().has_sparse_cold_kv() ||
          task->next_mid_checkpoint_target(task->offset_).has_value()) {
        continue;
      }
      cands.push_back({i, task, task->offset_, rem});
    }
    std::sort(cands.begin(), cands.end(),
              [](const PrefillCand &a, const PrefillCand &b) {
                return a.task->slot_ < b.task->slot_;
              });
    std::vector<PrefillCand> prefill_group;
    std::size_t packed_pf_tokens = 0;
    bool any_rem_gt_8 = false;
    for (const auto &c : cands) {
      if (prefill_group.size() >= 8U || packed_pf_tokens + c.rem > ws_cap)
        continue;
      prefill_group.push_back(c);
      packed_pf_tokens += c.rem;
      if (c.rem > 8U)
        any_rem_gt_8 = true;
    }
    if (prefill_group.size() >= 2U &&
        (any_rem_gt_8 || owner.config.is_qwen4_exp ||
         is_qwen38_27b_dense_config(owner.config) ||
         (is_muse_glimmer_15_30b_config(owner.config) &&
          !muse15_s5_conc_opt_disabled()))) {
      prefill_step_done = true;
      std::vector<bool> consumed(tasks.size(), false);
      for (const auto &g : prefill_group)
        consumed[g.index] = true;
      try {
        GpuExecutionArbiter::Lease pf_arb_lease;
        if (owner.gpu_arbiter != nullptr && owner.gpu_arbiter_client_id != 0U) {
          pf_arb_lease = owner.gpu_arbiter->acquire(
              owner.gpu_arbiter_client_id, GpuWorkTier::Prefill,
              owner.scheduler.ema_prefill_ms_per_tok * double(packed_pf_tokens));
        }
        const auto pf_begin = RoundCostRecorder::Clock::now();
        std::vector<PackedSlotSlice> slices;
        std::vector<MtpPrimeSpec> mtp_specs;
        slices.reserve(prefill_group.size());
        mtp_specs.reserve(prefill_group.size());
        U32 row_off = 0U;
        for (const auto &g : prefill_group) {
          const auto span =
              std::span(g.task->prompt_).subspan(g.old_offset, g.rem);
          slices.push_back(PackedSlotSlice{
              .slot_program = &g.task->program(),
              .slot_index = U32(g.task->slot_),
              .tokens = span,
              .sampling = g.task->sampling_,
              .verify = false,
          });
          mtp_specs.push_back(MtpPrimeSpec{
              .task = g.task,
              .chunk = span,
              .was_first_chunk = (g.old_offset == 0U),
              .row_off = row_off,
          });
          row_off += U32(g.rem);
        }

        const bool any_wants_prefix_save = std::any_of(
            prefill_group.begin(), prefill_group.end(),
            [](const PrefillCand &g) { return g.task->should_save_prefix(); });
        const bool can_fuse_sample = !any_wants_prefix_save;
        const bool need_scatter_logits =
            any_wants_prefix_save ||
            !(owner.coupled_batch_sampler &&
              owner.coupled_batch_sampler->can_sample_contiguous());
        bool fused_sampled = false;
        auto packed_out = [&] {
          for (;;) {
            try {
              return invoke_packed_batch_maybe_sample(
                  *owner.program, slices, true, can_fuse_sample,
                  need_scatter_logits, fused_sampled);
            } catch (const std::overflow_error &error) {
              bool evicted_any = false;
              std::uint64_t pinned_after = 0;
              if (std::string_view(error.what()) ==
                  "KV physical page pool exhausted") {
                const std::uint32_t free_now =
                    (owner.program != nullptr &&
                     owner.program->kv_page_pool() != nullptr)
                        ? owner.program->kv_page_pool()->free_pages()
                        : 0U;
                bool grew =
                    owner.try_grow_kv_pool_for_free_pages(free_now + 64U);
                if (!grew && owner.program != nullptr &&
                    owner.program->can_grow_kv_pool()) {
                  flush_all_in_flight_commits();
                  for (std::size_t j = 0; j < tasks.size(); ++j) {
                    if (outcomes[j].has_value())
                      continue;
                    auto *peer = static_cast<NativeTask *>(tasks[j]);
                    if (peer->in_flight_prefill_.has_value() ||
                        peer->in_flight_mtp_prime_.has_value()) {
                      peer->flush_in_flight_prefill(!decode_slots.empty());
                    }
                  }
                  grew = owner.try_grow_kv_pool_for_free_pages(free_now + 64U);
                }
                if (grew) {
                  continue;
                }
                std::scoped_lock cache_lock(owner.prefix_cache_mutex);
                evicted_any = owner.prefix_cache.evict_for_page_pressure(
                    std::nullopt, [&](std::size_t s) -> QwenForward & {
                      return owner.program_at(s);
                    });
                pinned_after = owner.prefix_cache.pinned_count();
                if (evicted_any) {
                  owner.refresh_prefix_uma_accounting_locked();
                }
              }
              if (!evicted_any) {
                throw;
              }
              owner.refresh_slot_kv_uma_accounting();
              std::scoped_lock lock(stats_mutex_);
              ++backend_stats_.prefix_evictions;
              backend_stats_.prefix_pinned_entries = pinned_after;
            }
          }
        }();
        if (packed_out.slot_results.size() != prefill_group.size())
          throw std::logic_error("packed prefill result count mismatch");

        std::vector<U32> sampled_tokens(prefill_group.size(), 0U);
        double sample_gpu_ms = 0.0;
        std::uint64_t sample_read_bytes = 0U;
        std::uint64_t sample_fb_rows = 0U;
        bool sample_icb_used = false;

        if (fused_sampled) {
          for (std::size_t k = 0; k < prefill_group.size(); ++k)
            sampled_tokens[k] = packed_out.slot_results[k].token;
          sample_read_bytes = packed_sampling_host_read_bytes(packed_out);
          sample_fb_rows = packed_compact_fallback_rows(packed_out);
          sample_icb_used =
              owner.context.capabilities().profile.compute_icb_eligible;
        } else if (owner.coupled_batch_sampler) {
          std::vector<PositionSamplingRow> keys;
          std::vector<BatchRow> rows;
          keys.reserve(prefill_group.size());
          rows.reserve(prefill_group.size());
          for (const auto &g : prefill_group) {
            const bool valid = !g.task->is_hard_aborted();
            rows.push_back({U32(g.task->slot_), 1U, valid ? 1U : 0U});
            keys.push_back(make_position_sampling_row(
                make_target_coupling_key(g.task->sampling_,
                                         SamplingContract::PositionCoupledV1),
                std::uint64_t(g.task->program().position()), valid));
          }
          auto selected =
              owner.coupled_batch_sampler->can_sample_contiguous()
                  ? owner.coupled_batch_sampler->sample_contiguous(keys, true)
                  : owner.coupled_batch_sampler->sample(rows, keys);
          sampled_tokens = std::move(selected.tokens);
          sample_gpu_ms = selected.submission.timing.gpu_ms;
          sample_read_bytes = selected.host_read_bytes;
          sample_fb_rows = selected.compact_fallback_rows;
          sample_icb_used = owner.coupled_batch_sampler->uses_icb();
        } else {
          BatchSampleParams params{};
          params.context_envelope = U32(options_.max_context);
          params.count = U32(prefill_group.size());
          for (std::size_t k = 0; k < prefill_group.size(); ++k) {
            const auto &g = prefill_group[k];
            params.valid[k] = 1U;
            params.slot[k] = U32(g.task->slot_);
            params.width[k] = 1U;
            params.sampling[k] = {
                g.task->program().vocabulary_size(),
                g.task->sampling_.top_k,
                g.task->sampling_.temperature,
                g.task->sampling_.top_p,
                g.task->sampling_.seed,
                g.task->sampling_.stream,
                g.task->program().position() -
                    (owner.sampling_contract ==
                             SamplingContract::PositionCoupledV1
                         ? 0U
                         : 1U),
                g.task->sampling_.min_p,
                0U};
          }
          auto selected = owner.batch_sampler->sample(params);
          sampled_tokens = std::move(selected.first);
          sample_gpu_ms = selected.second.timing.gpu_ms;
          sample_icb_used = owner.batch_sampler->uses_icb();
        }

        // Prime any MTP slots directly from primary.hidden while untouched!
        const auto mtp_prime_ms = prime_mtp_tasks(mtp_specs, true);
        const double pf_wall_total = RoundCostRecorder::milliseconds(pf_begin);
        const double pf_wall_share = pf_wall_total /
                                     double(prefill_group.size());
        const double fwd_gpu_share =
            (packed_out.submission.timing.gpu_ms + sample_gpu_ms) /
            double(prefill_group.size());
        pf_arb_lease.record_gpu_ms(
            packed_out.submission.timing.gpu_ms > 0.0
                ? (packed_out.submission.timing.gpu_ms + sample_gpu_ms)
                : pf_wall_total);

        std::uint64_t slot_read_sum = 0U;
        for (std::size_t k = 0; k < prefill_group.size(); ++k) {
          auto &g = prefill_group[k];
          g.task->step_ = std::move(packed_out.slot_results[k]);
          g.task->step_.token = sampled_tokens[k];
          g.task->offset_ += g.rem;
          g.task->prefill_tokens_computed_ += g.rem;
          g.task->prefill_wall_ms_ += pf_wall_total;
          const auto span =
              std::span(g.task->prompt_).subspan(g.old_offset, g.rem);
          g.task->on_prefill_chunk(
              span,
              /*is_last_chunk=*/(g.task->offset_ == g.task->prompt_.size()),
              /*save_final_prefix=*/true);
          g.task->inflight_committed_offset_ = g.task->offset_;
          g.task->sync_inflight_producer_registry();
          slot_read_sum += g.task->step_.host_read_bytes;
          const double pf_ms =
              fwd_gpu_share > 0.0 ? (fwd_gpu_share + mtp_prime_ms[k])
                                  : pf_wall_share;
          owner.scheduler.observe_prefill_chunk(g.rem, pf_ms, false,
                                                g.task->request_.priority,
                                                g.old_offset);
        }

        {
          std::scoped_lock lock(stats_mutex_);
          auto &stats = backend_stats_;
          ++stats.packed_batch_calls;
          stats.packed_batch_tokens += packed_pf_tokens;
          ++stats.batch_submissions;
          stats.batch_rows += prefill_group.size();
          if (prefill_group.size() < stats.batch_size_counts.size())
            ++stats.batch_size_counts[prefill_group.size()];
          stats.batch_sampling_host_read_bytes += sample_read_bytes;
          stats.batch_compact_fallback_rows += sample_fb_rows;
          if (!fused_sampled || (slot_read_sum == 0U && sample_read_bytes > 0U))
            stats.ar_host_read_bytes += sample_read_bytes;
          stats.actual_b = U32(prefill_group.size());
          stats.actual_w = 1U;
          for (std::size_t k = 0; k < prefill_group.size(); ++k) {
            const auto &g = prefill_group[k];
            ++stats.ar_steps;
            ++stats.batched_ar_steps;
            stats.actual_t = stats.actual_m = g.task->step_.tokens;
            stats.actual_k = 0;
            stats.ar_layer_calls += g.task->step_.executed_layers;
            stats.short_matrix_calls += g.task->step_.short_matrix_calls;
            stats.short_lane_calls += g.task->step_.short_lane_calls;
            stats.ar_host_read_bytes += g.task->step_.host_read_bytes;
            if (g.rem < stats.batch_width_counts.size())
              ++stats.batch_width_counts[g.rem];
            stats.actual_w = std::max(stats.actual_w, U32(g.rem));
            if (fwd_gpu_share > 0.0) {
              ++stats.ar_gpu_timed_steps;
              stats.ar_prefill_gpu_ms += fwd_gpu_share + mtp_prime_ms[k];
            }
          }
          stats.batch_gpu_ms +=
              packed_out.submission.timing.gpu_ms + sample_gpu_ms;
          if (sample_icb_used)
            ++stats.batch_sampler_icb_replays;
        }
      } catch (const std::exception &error) {
        for (const auto &g : prefill_group) {
          outcomes[g.index] = ExecutionResult{.kind = EventKind::failed,
                                              .finish_reason = "error",
                                              .error = error.what()};
        }
      }
      std::erase_if(eligible, [&](std::size_t idx) { return consumed[idx]; });
      std::erase_if(non_batchable,
                    [&](std::size_t idx) { return consumed[idx]; });
      if (eligible.empty() && non_batchable.empty()) {
        return outcomes;
      }
    }
  }

  const bool has_active_decodes = !decode_slots.empty();
  const bool sym_cold_sched = !qwen4_symmetric_cold_prefill_disabled();
  const std::size_t max_slots =
      std::max<std::size_t>(1U, owner.occupied.size());
  const auto order_non_batchable_fair = [&](std::vector<std::size_t> &indices) {
    if (!sym_cold_sched || indices.size() < 2U)
      return;
    const std::size_t rot = static_cast<std::size_t>(
        owner.scheduler.prefill_round_cursor % max_slots);
    const auto is_active_prefill = [&](std::size_t idx) noexcept -> bool {
      if (outcomes[idx].has_value())
        return false;
      const auto *t = static_cast<const NativeTask *>(tasks[idx]);
      return !t->is_hard_aborted() && !t->is_soft_stopped() &&
             t->offset_ < t->prompt_.size();
    };
    std::stable_sort(
        indices.begin(), indices.end(), [&](std::size_t a, std::size_t b) {
          const bool ap = is_active_prefill(a);
          const bool bp = is_active_prefill(b);
          if (ap != bp)
            return !ap;
          if (!ap)
            return false;
          const auto *ta = static_cast<const NativeTask *>(tasks[a]);
          const auto *tb = static_cast<const NativeTask *>(tasks[b]);
          if (ta->offset_ != tb->offset_)
            return ta->offset_ < tb->offset_;
          const std::size_t ra = (ta->slot_ + rot) % max_slots;
          const std::size_t rb = (tb->slot_ + rot) % max_slots;
          return ra < rb;
        });
  };
  const auto sched_hint = owner.snapshot_scheduler_hint();
  const auto defer_prefill = [&](const NativeTask &task) {
    return has_active_decodes && task.offset_ < task.prompt_.size() &&
           owner.scheduler.should_defer_prefill(task.slot_);
  };
  const auto gate_prefill_for_page_budget = [&](NativeTask *task,
                                                std::size_t &inout_pf_cap,
                                                bool &out_contended) -> bool {
    if (task->offset_ >= task->prompt_.size()) {
      return false;
    }
    auto *pool = task->program().kv_page_pool();
    if (pool == nullptr || pool->physical_pages() == 0U) {
      return false;
    }
    const std::size_t rem = task->prompt_.size() - task->offset_;
    const std::size_t raw_cap = task->effective_uncontended_prefill_cap();
    const std::size_t est_tok =
        std::min<std::size_t>(rem, inout_pf_cap > 0U
                                       ? std::min(inout_pf_cap, raw_cap)
                                       : raw_cap);
    if (pool->can_append(std::uint32_t(est_tok))) {
      return false;
    }
    if (task->in_flight_prefill_.has_value() ||
        task->in_flight_mtp_prime_.has_value()) {
      task->flush_in_flight_prefill(has_active_decodes);
    }
    const std::uint32_t need_pages =
        pool->pages_needed_for_append(std::uint32_t(est_tok));
    if (owner.kv_accel_resolution.p1_actkv_enabled) {
      if (task->slot_ < owner.slot_actkv_managers.size() &&
          owner.slot_actkv_managers[task->slot_] != nullptr &&
          pool->active_pages() > 0U) {
        const auto &actkv = *owner.slot_actkv_managers[task->slot_];
        const std::uint32_t target = actkv.streaming_eviction_target_pages(
            *pool, std::uint32_t(est_tok), 2U);
        task->maybe_run_kv_accel_boundary(KvEvictionBoundary::PrefillChunk,
                                          target);
      }
      owner.service_uma_l1_pressure_on_owner_thread(task->slot_, true,
                                                    need_pages + 2U);
      owner.reclaim_peer_l1_pages_on_owner_thread(task->slot_, need_pages + 2U);
      if (!pool->can_append(std::uint32_t(est_tok))) {
        for (std::size_t j = 0; j < tasks.size(); ++j) {
          if (outcomes[j].has_value())
            continue;
          auto *peer = static_cast<NativeTask *>(tasks[j]);
          if (peer == task || peer->is_hard_aborted() ||
              peer->is_soft_stopped() || peer->in_flight_ar_.has_value() ||
              peer->in_flight_prefill_.has_value() ||
              peer->in_flight_mtp_prime_.has_value() ||
              peer->has_pending_commit()) {
            continue;
          }
          peer->maybe_run_kv_accel_boundary(KvEvictionBoundary::PrefillChunk);
        }
        owner.reclaim_peer_l1_pages_on_owner_thread(task->slot_,
                                                    need_pages + 2U);
      }
    }
    if (!pool->can_append(std::uint32_t(est_tok))) {
      const std::uint32_t need_free = need_pages + 4U;
      bool grew = owner.try_grow_kv_pool_for_free_pages(need_free);
      if (!grew && owner.program != nullptr &&
          owner.program->can_grow_kv_pool()) {
        flush_all_in_flight_commits();
        for (std::size_t j = 0; j < tasks.size(); ++j) {
          if (outcomes[j].has_value())
            continue;
          auto *peer = static_cast<NativeTask *>(tasks[j]);
          if (peer->in_flight_prefill_.has_value() ||
              peer->in_flight_mtp_prime_.has_value()) {
            peer->flush_in_flight_prefill(has_active_decodes);
          }
        }
        grew = owner.try_grow_kv_pool_for_free_pages(need_free);
      }
      if (grew && pool->can_append(std::uint32_t(est_tok))) {
        return false;
      }
    }
    while (!pool->can_append(std::uint32_t(est_tok))) {
      bool evicted_any = false;
      std::uint64_t pinned_after = 0;
      {
        std::scoped_lock cache_lock(owner.prefix_cache_mutex);
        evicted_any = owner.prefix_cache.evict_for_page_pressure(
            task->slot_,
            [&](std::size_t s) -> QwenForward & { return owner.program_at(s); });
        pinned_after = owner.prefix_cache.pinned_count();
        if (evicted_any) {
          owner.refresh_prefix_uma_accounting_locked();
        }
      }
      if (!evicted_any)
        break;
      owner.refresh_slot_kv_uma_accounting();
      std::scoped_lock lock(stats_mutex_);
      ++backend_stats_.prefix_evictions;
      backend_stats_.prefix_pinned_entries = pinned_after;
    }
    if (pool->can_append(std::uint32_t(est_tok))) {
      return false;
    }
    bool peer_strictly_ahead = false;
    for (std::size_t j = 0; j < tasks.size(); ++j) {
      if (outcomes[j].has_value())
        continue;
      auto *peer = static_cast<NativeTask *>(tasks[j]);
      if (peer == task || peer->is_hard_aborted() || peer->is_soft_stopped())
        continue;
      const bool peer_dec = peer->offset_ >= peer->prompt_.size();
      if (peer_dec || peer->offset_ > task->offset_ ||
          (peer->offset_ == task->offset_ && peer->slot_ < task->slot_)) {
        peer_strictly_ahead = true;
        break;
      }
    }
    if (peer_strictly_ahead) {
      return true;
    }
    if (pool->free_pages() > 0U && pool->can_append(64U)) {
      const std::size_t fit_tok = std::size_t(pool->free_pages()) * 64U;
      inout_pf_cap =
          inout_pf_cap > 0U ? std::min(inout_pf_cap, fit_tok) : fit_tok;
      out_contended = true;
    }
    return false;
  };

  // Case 1: Fewer than 2 batchable tasks -> advance ready decode/short tasks
  // FIRST so concurrent decodes never block behind a long prefill!
  if (eligible.size() < 2) {
    for (std::size_t i : eligible) {
      auto *task = static_cast<NativeTask *>(tasks[i]);
      const bool was_decode = task->offset_ >= task->prompt_.size();
      if (stream_gate_pause_prefill && !was_decode) {
        continue;
      }
      if (!was_decode) {
        flush_all_in_flight_commits();
        if (outcomes[i].has_value())
          continue;
        std::size_t el_cap = 0U;
        bool el_contended = false;
        if (gate_prefill_for_page_budget(task, el_cap, el_contended))
          continue;
      }
      try {
        const auto t0 = RoundCostRecorder::Clock::now();
        prefill_step_done |= !was_decode;
        outcomes[i] = task->advance();
        if (was_decode) {
          owner.scheduler.observe_decode_round(
              1.0, RoundCostRecorder::milliseconds(t0));
        }
        std::scoped_lock lock(stats_mutex_);
        ++backend_stats_.batch_fallback_steps;
      } catch (const std::exception &error) {
        outcomes[i] = ExecutionResult{.kind = EventKind::failed,
                                      .finish_reason = "error",
                                      .error = error.what()};
      }
    }
    const bool ext_contended =
        owner.external_gpu_contended.load(std::memory_order_acquire) ||
        sched_hint.gpu_contended || sched_hint.active_models > 1U;
    const bool prefill_contended = has_active_decodes || ext_contended;
    for (bool decode_pass : {true, false}) {
      bool cold_multi_prefill = false;
      std::size_t min_prefill_offset = std::numeric_limits<std::size_t>::max();
      if (!decode_pass && sym_cold_sched) {
        order_non_batchable_fair(non_batchable);
        if (!has_active_decodes) {
          std::size_t active_pf_count = 0U;
          for (std::size_t idx : non_batchable) {
            if (outcomes[idx].has_value())
              continue;
            const auto *cand = static_cast<const NativeTask *>(tasks[idx]);
            if (!cand->is_hard_aborted() && !cand->is_soft_stopped() &&
                cand->offset_ < cand->prompt_.size()) {
              ++active_pf_count;
              if (cand->offset_ < min_prefill_offset)
                min_prefill_offset = cand->offset_;
            }
          }
          cold_multi_prefill = (active_pf_count >= 2U);
        }
      }
      for (std::size_t i : non_batchable) {
        if (outcomes[i].has_value())
          continue;
        auto *task = static_cast<NativeTask *>(tasks[i]);
        const bool cancelled =
            task->is_hard_aborted() || task->is_soft_stopped();
        const bool was_decode =
            !cancelled && task->offset_ >= task->prompt_.size();
        if (was_decode != decode_pass)
          continue;
        if (stream_gate_pause_prefill && !was_decode && !cancelled) {
          continue;
        }
        if (cold_multi_prefill && !cancelled && !was_decode &&
            task->offset_ > min_prefill_offset) {
          continue;
        }
        if (!cancelled && !was_decode && should_yield_for_admission())
          return outcomes;
        if (!cancelled && defer_prefill(*task))
          continue;
        if (!cancelled && !was_decode) {
          flush_all_in_flight_commits();
          if (outcomes[i].has_value())
            continue;
        }
        const std::size_t rem =
            task->offset_ < task->prompt_.size()
                ? (task->prompt_.size() - task->offset_)
                : 0U;
        std::size_t pf_cap =
            prefill_contended
                ? owner.scheduler.calibrated_contended_budget(
                      task->request_.priority, rem, sched_hint, task->offset_,
                      task->effective_uncontended_prefill_cap())
                : 0U;
        bool task_contended = prefill_contended;
        if (!cancelled && !was_decode &&
            gate_prefill_for_page_budget(task, pf_cap, task_contended)) {
          continue;
        }
        try {
          const auto t0 = RoundCostRecorder::Clock::now();
          prefill_step_done |= !was_decode && !cancelled;
          outcomes[i] = task->advance_contended(pf_cap, task_contended);
          if (!was_decode && !cancelled) {
            ++owner.scheduler.prefill_round_cursor;
          }
          if (was_decode) {
            owner.scheduler.observe_decode_round(
                1.0, RoundCostRecorder::milliseconds(t0));
          }
          std::scoped_lock lock(stats_mutex_);
          ++backend_stats_.batch_fallback_steps;
        } catch (const std::exception &error) {
          outcomes[i] = ExecutionResult{.kind = EventKind::failed,
                                        .finish_reason = "error",
                                        .error = error.what()};
        }
        // Under cold multi-slot prefill, yield back to the admission loop
        // after each non-final chunk so late-arriving siblings join promptly;
        // on the final chunk wave (offset_ >= prompt_.size()), keep going so
        // all aligned lanes finish prefill together and enter Decode in lockstep.
        if (cold_multi_prefill && !cancelled && !was_decode &&
            !outcomes[i].has_value() && task->offset_ < task->prompt_.size()) {
          return outcomes;
        }
      }
    }
    return outcomes;
  }

  // Guard non-packed prepare_batch (max width 8): if any eligible task will run
  // speculative verify, demote >8-token prefill tails to non_batchable so mixed
  // batches never exceed prepare_batch width 8 when use_packed_batch is false.
  {
    bool any_eligible_verify = false;
    for (std::size_t i : eligible) {
      auto *t = static_cast<NativeTask *>(tasks[i]);
      if (t->offset_ >= t->prompt_.size() &&
          (t->draft() != nullptr || t->mtp_active())) {
        any_eligible_verify = true;
        break;
      }
    }
    if (any_eligible_verify) {
      std::vector<std::size_t> kept;
      kept.reserve(eligible.size());
      for (std::size_t i : eligible) {
        auto *t = static_cast<NativeTask *>(tasks[i]);
        if (t->offset_ < t->prompt_.size() &&
            (t->prompt_.size() - t->offset_) >
                (owner.config.is_qwen4_exp ? 1U : 8U)) {
          non_batchable.push_back(i);
        } else {
          kept.push_back(i);
        }
      }
      eligible = std::move(kept);
    }
  }

  // Case 2: >= 2 batchable tasks -> run the cross-slot packed batch FIRST,
  // then service non-batchable prefills under the #5164 decode-protect budget!
  std::vector<SpecSlotQuery> spec_queries;
  std::vector<std::size_t> spec_eligible_pos;
  for (std::size_t pos = 0; pos < eligible.size(); ++pos) {
    auto *task = static_cast<NativeTask *>(tasks[eligible[pos]]);
    if (task->is_spec_verify_ready() && !task->use_verify_parity_t1()) {
      try {
        spec_queries.push_back(task->make_spec_query());
        spec_eligible_pos.push_back(pos);
      } catch (const std::exception &error) {
        outcomes[eligible[pos]] = ExecutionResult{.kind = EventKind::failed,
                                                  .finish_reason = "error",
                                                  .error = error.what()};
      }
    }
  }
  const auto spec_decisions =
      spec_queries.empty()
          ? std::vector<SpecSlotDecision>{}
          : owner.spec_controller.select_batch_depths(spec_queries);

  struct DeferredRow {
    std::size_t index = 0;
    NativeTask *task = nullptr;
    bool wants_dflash_draft = false;
    bool wants_mtp_draft = false;
  };
  std::uint32_t mtp_ready_hint = 0U;
  std::uint32_t non_mtp_rows = 0U;
  std::vector<std::size_t> q4_mtp_eligible_pos;
  std::vector<detail::Qwen4MtpBatchSlotInput> q4_mtp_inputs;
  std::size_t spec_scan_cursor = 0U;
  for (std::size_t pos = 0; pos < eligible.size(); ++pos) {
    const std::size_t i = eligible[pos];
    const bool is_spec_pos =
        spec_scan_cursor < spec_eligible_pos.size() &&
        spec_eligible_pos[spec_scan_cursor] == pos;
    const std::size_t spec_idx = spec_scan_cursor;
    if (is_spec_pos) {
      ++spec_scan_cursor;
    }
    if (outcomes[i])
      continue;
    auto *t = static_cast<NativeTask *>(tasks[i]);
    if (t->offset_ < t->prompt_.size()) {
      non_mtp_rows += std::uint32_t(t->prompt_.size() - t->offset_);
    } else if (t->mtp_active()) {
      const auto *mc = owner.mtp_controller_at(t->slot_);
      if (t->use_verify_parity_t1() || !(mc && mc->should_exit())) {
        ++mtp_ready_hint;
        if (owner.config.is_qwen4_exp && eligible.size() >= 2U) {
          q4_mtp_eligible_pos.push_back(pos);
        }
      } else {
        ++non_mtp_rows; // exiting MTP falls back to T=1 AR row
      }
    } else if (is_spec_pos) {
      non_mtp_rows += spec_decisions[spec_idx].k + 1U;
    } else {
      ++non_mtp_rows; // T=1 non-speculative decode row
    }
  }
  const bool q4_heterogeneous_mtp =
      owner.config.is_qwen4_exp && eligible.size() >= 2U &&
      !q4_mtp_eligible_pos.empty() && non_mtp_rows > 0U;
  std::vector<std::uint32_t> q4_mtp_assigned_k;
  if (owner.config.is_qwen4_exp && eligible.size() >= 2U &&
      !q4_mtp_eligible_pos.empty()) {
    q4_mtp_inputs.reserve(q4_mtp_eligible_pos.size());
    const std::uint32_t batch_slots_u32 = std::uint32_t(eligible.size());
    for (const std::size_t pos : q4_mtp_eligible_pos) {
      auto *t = static_cast<NativeTask *>(tasks[eligible[pos]]);
      const auto *mc = owner.mtp_controller_at(t->slot_);
      const std::uint32_t rem =
          std::uint32_t(t->request_.max_new_tokens) > t->produced_
              ? (std::uint32_t(t->request_.max_new_tokens) - t->produced_)
              : 1U;
      const std::uint32_t avail =
          std::uint32_t(options_.max_context) > t->program().position()
              ? (std::uint32_t(options_.max_context) - t->program().position())
              : 1U;
      const std::uint32_t max_k =
          std::min({owner.slot_mtp_draft_tokens, rem - 1U, avail - 1U});
      const bool det_spec = t->use_verify_parity_t1();
      detail::Qwen4MtpBatchSlotInput slot_in;
      slot_in.max_allowed_k = max_k;
      slot_in.fixed_depth = det_spec || (mc != nullptr && mc->fixed_depth());
      slot_in.preferred_k =
          (!det_spec && mc != nullptr)
              ? mc->select_depth(max_k, batch_slots_u32, q4_heterogeneous_mtp)
              : max_k;
      for (std::uint32_t j = 0U; j < kMaxMtpDraftTokens; ++j) {
        slot_in.marginal_survival[j] =
            mc != nullptr ? mc->position_survival(j) : 0.72;
      }
      q4_mtp_inputs.push_back(slot_in);
    }
    q4_mtp_assigned_k = detail::allocate_qwen4_mtp_batch_depths(
        q4_mtp_inputs, non_mtp_rows, batch_slots_u32);
  }
  std::vector<DeferredRow> staged;
  staged.reserve(eligible.size());
  std::size_t spec_cursor = 0;
  std::size_t q4_mtp_cursor = 0;
  for (std::size_t pos = 0; pos < eligible.size(); ++pos) {
    const std::size_t i = eligible[pos];
    if (outcomes[i])
      continue;
    auto *task = static_cast<NativeTask *>(tasks[i]);
    std::optional<SpecSlotDecision> assigned;
    if (spec_cursor < spec_eligible_pos.size() &&
        spec_eligible_pos[spec_cursor] == pos) {
      assigned = spec_decisions[spec_cursor++];
    }
    std::optional<std::uint32_t> assigned_mtp_k;
    if (q4_mtp_cursor < q4_mtp_eligible_pos.size() &&
        q4_mtp_eligible_pos[q4_mtp_cursor] == pos) {
      assigned_mtp_k = q4_mtp_assigned_k[q4_mtp_cursor++];
    }
    try {
      bool wants_df = false;
      bool wants_mtp = false;
      outcomes[i] = task->prepare_batch_row(
          &wants_df, &wants_mtp, assigned, std::uint32_t(eligible.size()),
          mtp_ready_hint, assigned_mtp_k, q4_heterogeneous_mtp);
      if (outcomes[i])
        continue;
      staged.push_back({i, task, wants_df, wants_mtp});
    } catch (const std::exception &error) {
      outcomes[i] = ExecutionResult{.kind = EventKind::failed,
                                    .finish_reason = "error",
                                    .error = error.what()};
    }
  }

  // Canonical slot-ascending order guarantees slot 0 always starts at row_off 0
  // (0-copy in-place trunk hidden) and avoids B! packed ICB cache permutations.
  std::sort(staged.begin(), staged.end(),
            [](const DeferredRow &a, const DeferredRow &b) {
              return a.task->slot_ < b.task->slot_;
            });

  const auto with_packed_page_pressure = [&](auto &&fn) -> decltype(fn()) {
    for (;;) {
      try {
        return fn();
      } catch (const std::overflow_error &error) {
        bool evicted_any = false;
        std::uint64_t pinned_after = 0;
        if (std::string_view(error.what()) ==
            "KV physical page pool exhausted") {
          const std::uint32_t free_now =
              (owner.program != nullptr &&
               owner.program->kv_page_pool() != nullptr)
                  ? owner.program->kv_page_pool()->free_pages()
                  : 0U;
          bool grew = owner.try_grow_kv_pool_for_free_pages(free_now + 64U);
          if (!grew && owner.program != nullptr &&
              owner.program->can_grow_kv_pool()) {
            flush_all_in_flight_commits();
            for (std::size_t j = 0; j < tasks.size(); ++j) {
              if (outcomes[j].has_value())
                continue;
              auto *peer = static_cast<NativeTask *>(tasks[j]);
              if (peer->in_flight_prefill_.has_value() ||
                  peer->in_flight_mtp_prime_.has_value()) {
                peer->flush_in_flight_prefill(has_active_decodes);
              }
            }
            grew = owner.try_grow_kv_pool_for_free_pages(free_now + 64U);
          }
          if (grew) {
            continue;
          }
          std::scoped_lock cache_lock(owner.prefix_cache_mutex);
          evicted_any = owner.prefix_cache.evict_for_page_pressure(
              std::nullopt, [&](std::size_t s) -> QwenForward & {
                return owner.program_at(s);
              });
          pinned_after = owner.prefix_cache.pinned_count();
          if (evicted_any) {
            owner.refresh_prefix_uma_accounting_locked();
          }
        }
        if (!evicted_any) {
          throw;
        }
        owner.refresh_slot_kv_uma_accounting();
        std::scoped_lock lock(stats_mutex_);
        ++backend_stats_.prefix_evictions;
        backend_stats_.prefix_pinned_entries = pinned_after;
      }
    }
  };

  // 1. Batched DFlash2 draft proposal: packed [8*B, H] single-CB drafter +
  // shared target lm_head when >= 2 DFlash slots draft together!
  const bool pt_on = phase_timing::enabled();
  bool pt_had_packed_df = false;
  double pt_pk_draft_wall_us = 0.0, pt_pk_draft_gpu_us = 0.0;
  double pt_pk_draft_end_s = 0.0, pt_pk_draft_done_us = 0.0;
  bool chained_packed_done = false;
  double chained_wall_ms_total = 0.0;
  double chained_verify_gpu_share_ms = 0.0;
  GpuExecutionArbiter::Lease batch_arb_lease;
  RoundCostRecorder::Clock::time_point batch_round_begin{};
  MetalSubmission chained_forward_sub{};
  MetalSubmission chained_select_sub{};
  std::vector<QwenForwardResult> chained_packed_results;
  std::vector<std::optional<TargetGpuPreparedSelect>> chained_sel_preps;
  std::size_t chained_select_count = 0U;
  {
    std::vector<std::size_t> df_idxs;
    for (std::size_t s = 0; s < staged.size(); ++s) {
      if (staged[s].wants_dflash_draft)
        df_idxs.push_back(s);
    }
    const bool cpu_sel = false;
    const U32 df_ctx_cap = std::min<U32>(U32(options_.max_context), 1024U);
    const std::uint32_t qwen4_packed_max_tokens =
        (owner.config.hidden_size <= 2048 ||
         (owner.config.is_qwen4_exp && owner.config.hidden_size == 2560 &&
          owner.config.num_experts == 512) ||
         (is_muse_glimmer_15_30b_config(owner.config) &&
          !muse15_s5_conc_opt_disabled()))
            ? 64U
            : 24U;
    std::uint32_t packed_chain_total_m = 0U;
    const bool packed_ple_staging_needed =
        owner.qwen4_needs_cpu_ple_staging();
    const bool packed_ple_async_chain =
        packed_ple_staging_needed && !owner.disable_ple_async_chain &&
        q4_s10_mmap_ple_overlap_enabled();
    bool can_chain_packed_spec =
        !owner.disable_spec_chain && !owner.disable_packed_spec_chain &&
        owner.slot_batch_enabled && !owner.shared_head &&
        owner.draft != nullptr && owner.program != nullptr &&
        owner.program->can_prepare_packed_verify_gpu_tokens(
            packed_ple_async_chain) &&
        (!owner.config.is_qwen4_exp || !qwen4_packed_batch_disabled()) &&
        !cpu_sel && df_idxs.size() >= 2U && df_idxs.size() == staged.size() &&
        8U * df_idxs.size() <= df_ctx_cap;
    if (can_chain_packed_spec) {
      for (std::size_t s : df_idxs) {
        auto *task = staged[s].task;
        const bool has_controls =
            task->controls_ &&
            (task->request_.sampling.has_penalties() ||
             task->request_.grammar_constraint != nullptr ||
             task->controls_->needs_intervention_within(task->pending_k_ + 1U));
        if (outcomes[staged[s].index] || task->use_verify_parity_t1() ||
            task->program().has_sparse_cold_kv() ||
            task->pending_prefill_ || !task->pending_verify_ ||
            task->pending_mtp_verify_ || task->pending_k_ == 0U ||
            task->pending_k_ > 7U ||
            task->cancelled_->load(std::memory_order_acquire) ||
            has_controls || task->verifier() == nullptr ||
            !task->verifier()->can_enqueue_select(true) ||
            (task->sampling_.temperature > 0.0F &&
             task->sampling_.top_k > 64U)) {
          can_chain_packed_spec = false;
          break;
        }
        packed_chain_total_m += (task->pending_k_ + 1U);
      }
      if (packed_chain_total_m == 0U ||
          packed_chain_total_m > qwen4_packed_max_tokens) {
        can_chain_packed_spec = false;
      }
    }

    if (can_chain_packed_spec) {
      try {
        const std::size_t B = df_idxs.size();
        for (std::size_t s : df_idxs) {
          auto *task = staged[s].task;
          if ((task->program().feature_epoch() == 0U &&
               task->has_pending_commit()) ||
              (task->deferred_commit_icb_ != nullptr &&
               (task->pending_draft_common_end_ != 0U ||
                !task->draft()->can_fuse_context_update(
                    task->program().position(), false)))) {
            task->flush_in_flight_commit();
          }
        }
        std::vector<MetalIcbProfile *> deferred_commits;
        std::vector<NativeTask *> deferred_commit_tasks;
        std::vector<bool> deferred_commit_other_timed;
        for (std::size_t s : df_idxs) {
          auto *task = staged[s].task;
          if (task->deferred_commit_icb_ != nullptr) {
            deferred_commits.push_back(
                std::exchange(task->deferred_commit_icb_, nullptr));
            deferred_commit_tasks.push_back(task);
            deferred_commit_other_timed.push_back(
                std::exchange(task->deferred_commit_other_timed_, false));
          }
        }

        std::vector<DFlashPackedSlotSlice> df_slices;
        df_slices.reserve(B);
        std::vector<PackedVerifyGpuSlice> pv_slices;
        pv_slices.reserve(B);
        std::vector<std::size_t> slot_ids;
        slot_ids.reserve(B);
        for (std::size_t s : df_idxs) {
          auto *task = staged[s].task;
          const bool tokens_only = task->dflash_tokens_only();
          df_slices.push_back(DFlashPackedSlotSlice{
              .slot_draft = task->draft(),
              .anchor = task->anchor_,
              .context_tokens = task->program().position(),
              .draft_tokens = task->pending_k_,
              .sampling = task->draft_coupling_key(),
              .tokens_only = tokens_only,
              .vocab_tier = task->dflash_vocab_tier(),
          });
          pv_slices.push_back(PackedVerifyGpuSlice{
              .slot_program = &task->program(),
              .slot_index = U32(task->slot_),
              .width = task->pending_k_ + 1U,
              .sampling = task->sampling_,
          });
          slot_ids.push_back(task->slot_);
        }

        const double pt_d0 = pt_on ? phase_timing::now_us() : 0.0;
        const auto chain_begin = RoundCostRecorder::Clock::now();
        auto df_prep = owner.draft->prepare_propose_packed_batch(
            df_slices, true, false);
        std::optional<QwenPreparedPackedVerify> pv_prep;
        struct PackedVerifyAbortGuard {
          QwenForward *prog = nullptr;
          std::optional<QwenPreparedPackedVerify> *prep = nullptr;
          bool active = false;
          ~PackedVerifyAbortGuard() {
            if (active && prog && prep && prep->has_value()) {
              prog->abort_packed_verify(std::move(**prep));
              prep->reset();
            }
          }
        } pv_guard{owner.program.get(), &pv_prep, false};

        pv_prep = with_packed_page_pressure([&] {
          return owner.program->prepare_packed_verify_gpu_tokens(
              pv_slices, packed_ple_async_chain);
        });
        pv_guard.active = true;

        static const bool disable_s56_mt4 = [] {
          const char *v =
              std::getenv("OMLX_M5_DISABLE_MUSE15_S56_CONC_MICROTREE");
          return v != nullptr && std::string_view(v) == "1";
        }();
        const bool all_w_eq_4 =
            (B >= 2U) && (pv_prep->total_m <= 16U) &&
            std::all_of(pv_prep->widths.begin(), pv_prep->widths.end(),
                        [](std::uint32_t w) { return w == 4U; });
        const bool use_conc_mt4 =
            owner.config.is_muse_glimmer && !disable_s56_mt4 && all_w_eq_4;
        auto *pbridge = owner.acquire_packed_spec_bridge(slot_ids, use_conc_mt4);
        bool all_icb_ready = (df_prep.icb != nullptr) &&
                             (pv_prep->icb != nullptr) && (pbridge != nullptr) &&
                             pbridge->profile.icb.has_value() &&
                             (!packed_ple_async_chain ||
                              (pv_prep->ple_split_index.has_value() &&
                               *pv_prep->ple_split_index > 0U));
        std::vector<std::optional<TargetGpuPreparedSelect>> sel_preps(B);
        if (all_icb_ready) {
          for (std::size_t k = 0; k < B; ++k) {
            auto *task = staged[df_idxs[k]].task;
            const bool rejection = !df_slices[k].tokens_only;
            const NativeQwenState::PackedDraftToVerifyHandoffParamsHost hp{
                .slot_idx = std::uint32_t(k),
                .row_offset = pv_prep->row_offsets[k],
                .anchor = task->anchor_,
                .width = pv_prep->widths[k],
                .pad_begin =
                    (k + 1U == B) ? pv_prep->total_m : pv_prep->capacity,
                .qwen_capacity = pv_prep->capacity,
                .vocab = std::uint32_t(owner.config.vocab_size),
                .selector_top_k = pbridge->selector_top_k,
                .max_proposal_k = pbridge->max_proposal_k[k],
                .rejection = rejection ? 1U : 0U,
                .pad0 = df_prep.slot_stride,
                .pad1 = 0U,
            };
            std::memcpy(pbridge->profile.parameter_data.data() +
                            pbridge->slot_param_offsets[k],
                        &hp, sizeof(hp));
            if (pbridge->conc_mt4) {
              const auto base_pos = std::uint32_t(task->program().position());
              const bool allow_121 =
                  rejection && (task->sampling_.temperature >= 0.4F) &&
                  (pv_prep->widths[k] == 4U);
              const std::uint64_t seed = task->sampling_.seed;
              const NativeQwenState::PackedMicroTree4SlotParamsHost mp{
                  .base_pos = base_pos,
                  .allow_121 = allow_121 ? 1U : 0U,
                  .seed_lo = std::uint32_t(seed & 0xFFFFFFFFULL),
                  .seed_hi = std::uint32_t(seed >> 32U),
              };
              std::memcpy(pbridge->profile.parameter_data.data() +
                              pbridge->slot_mt4_param_offsets[k],
                          &mp, sizeof(mp));
              sel_preps[k] = task->verifier()->prepare_select_conc_microtree4(
                  pv_prep->widths[k], task->sampling_,
                  task->program().position(), rejection, true);
            } else {
              sel_preps[k] = task->verifier()->prepare_select_gpu_proposals(
                  pv_prep->widths[k], task->sampling_,
                  task->program().position(), rejection, true);
            }
            if (!sel_preps[k]->icb) {
              all_icb_ready = false;
              break;
            }
          }
        }

        if (!all_icb_ready) {
          pv_guard.active = false;
          owner.program->abort_packed_verify(std::move(*pv_prep));
          pv_prep.reset();
          if (!deferred_commits.empty()) {
            static_cast<void>(owner.context.replay_icb_batch(deferred_commits));
          }
          const auto draft_begin = RoundCostRecorder::Clock::now();
          auto packed_df = owner.draft->finish_propose_packed_batch(
              std::move(df_prep), false);
          if (pt_on) {
            pt_pk_draft_done_us = phase_timing::now_us();
            pt_pk_draft_wall_us = pt_pk_draft_done_us - pt_d0;
            pt_pk_draft_gpu_us =
                phase_timing::gpu_timing_us(packed_df.submission.timing);
            pt_pk_draft_end_s = packed_df.submission.timing.gpu_end_s;
            pt_had_packed_df = true;
          }
          const double draft_wall =
              RoundCostRecorder::milliseconds(draft_begin) / double(B);
          for (std::size_t k = 0; k < B; ++k) {
            auto *task = staged[df_idxs[k]].task;
            if (task->pending_cost_)
              task->pending_cost_->add_draft(draft_wall);
            task->apply_draft_result(std::move(packed_df.slot_results[k]));
          }
        } else {
          pbridge->profile.parameters.write("step",
                                            pbridge->profile.parameter_data);
          if (owner.gpu_arbiter != nullptr &&
              owner.gpu_arbiter_client_id != 0U) {
            batch_arb_lease = owner.gpu_arbiter->acquire(
                owner.gpu_arbiter_client_id, GpuWorkTier::Decode,
                owner.scheduler.ema_decode_round_ms);
          }
          batch_round_begin = chain_begin;
          double pt_sub0 = 0.0;
          double pt_sub1 = 0.0;
          MetalSubmission chain_sub{};
          if (packed_ple_async_chain) {
            std::vector<MetalIcbProfile *> pre_icbs;
            pre_icbs.reserve(deferred_commits.size() + 2U);
            for (auto *dc : deferred_commits) {
              pre_icbs.push_back(dc);
            }
            pre_icbs.push_back(df_prep.icb);
            pre_icbs.push_back(&(*pbridge->profile.icb));
            std::vector<MetalIcbProfile *> post_icbs;
            post_icbs.reserve(B);
            for (std::size_t k = 0; k < B; ++k) {
              post_icbs.push_back(sel_preps[k]->icb);
            }
            std::vector<PackedPleAnchorHint> anchor_hints;
            anchor_hints.reserve(B);
            for (std::size_t s : df_idxs) {
              auto *task = staged[s].task;
              const auto hint =
                  task->program().capture_ple_anchor_hint(task->anchor_);
              if (hint.prior_len > 0U) {
                anchor_hints.push_back(hint);
              }
            }
            std::function<void()> on_sub_fn;
            if (!anchor_hints.empty()) {
              on_sub_fn = [prog_ptr = owner.program.get(),
                           hints = std::move(anchor_hints)]() {
                prog_ptr->prefault_ple_anchor_hints(hints);
              };
            }
            pt_sub0 = pt_on ? phase_timing::now_us() : 0.0;
            chain_sub = owner.context.replay_icb_batch_with_async_host_stage(
                pre_icbs, *pv_prep->icb, *pv_prep->ple_split_index, post_icbs,
                [&]() { owner.program->stage_ple_packed_from_gpu_tokens(*pv_prep); },
                std::move(on_sub_fn));
            pt_sub1 = pt_on ? phase_timing::now_us() : 0.0;
            {
              std::scoped_lock lock(stats_mutex_);
              ++backend_stats_.spec_ple_async_chain_rounds;
            }
          } else {
            std::vector<MetalIcbProfile *> chain_icbs;
            chain_icbs.reserve(deferred_commits.size() + 3U + B);
            for (auto *dc : deferred_commits) {
              chain_icbs.push_back(dc);
            }
            chain_icbs.push_back(df_prep.icb);
            chain_icbs.push_back(&(*pbridge->profile.icb));
            chain_icbs.push_back(pv_prep->icb);
            for (std::size_t k = 0; k < B; ++k) {
              chain_icbs.push_back(sel_preps[k]->icb);
            }
            pt_sub0 = pt_on ? phase_timing::now_us() : 0.0;
            chain_sub = owner.context.replay_icb_batch(chain_icbs);
            pt_sub1 = pt_on ? phase_timing::now_us() : 0.0;
          }
          flush_all_in_flight_commits();

          const double total_gpu_ms = chain_sub.timing.gpu_ms;
          const double commit_gpu_share =
              (!deferred_commits.empty() && total_gpu_ms > 0.0)
                  ? std::min(0.20, total_gpu_ms * 0.03)
                  : 0.0;
          if (!deferred_commits.empty()) {
            const double per_dc =
                commit_gpu_share / double(deferred_commits.size());
            for (std::size_t dc_i = 0; dc_i < deferred_commit_tasks.size();
                 ++dc_i) {
              auto *dc_task = deferred_commit_tasks[dc_i];
              if (pt_on) {
                dc_task->pt_.add(phase_timing::sp_commit_gpu, per_dc * 1000.0);
              }
              std::scoped_lock lock(stats_mutex_);
              backend_stats_.spec_commit_gpu_ms += per_dc;
              if (deferred_commit_other_timed[dc_i] && total_gpu_ms > 0.0) {
                ++backend_stats_.spec_gpu_timed_rounds;
              }
            }
          }
          const double avail_gpu_ms =
              std::max(0.0, total_gpu_ms - commit_gpu_share);
          const double est_draft_gpu_ms =
              owner.spec_controller.ema_draft_base_ms() + 0.05 * double(B) +
              0.02 * double(packed_chain_total_m);
          const double draft_gpu_share =
              avail_gpu_ms > 0.0
                  ? std::min(est_draft_gpu_ms, avail_gpu_ms * 0.45)
                  : 0.0;
          const double select_gpu_share =
              avail_gpu_ms > 0.0
                  ? std::min(0.06 * double(B),
                             (avail_gpu_ms - draft_gpu_share) * 0.08)
                  : 0.0;
          const double verify_gpu_share = std::max(
              0.0, avail_gpu_ms - draft_gpu_share - select_gpu_share);

          MetalSubmission draft_sub = chain_sub;
          draft_sub.timing.gpu_ms = draft_gpu_share;
          auto packed_df = owner.draft->finish_propose_packed_batch(
              std::move(df_prep), /*already_executed=*/true, draft_sub);
          if (packed_df.slot_results.size() != B)
            throw std::logic_error("packed DFlash draft result count mismatch");

          const double total_chain_wall_ms =
              RoundCostRecorder::milliseconds(chain_begin);
          const double sub_wall_ms =
              pt_on ? ((pt_sub1 - pt_sub0) * 1e-3) : total_chain_wall_ms;
          const double wall_share = sub_wall_ms / double(B);
          const double draft_frac =
              (avail_gpu_ms > 0.0) ? (draft_gpu_share / avail_gpu_ms) : 0.15;
          const double select_frac =
              (avail_gpu_ms > 0.0) ? (select_gpu_share / avail_gpu_ms) : 0.05;
          const double verify_frac =
              std::max(0.0, 1.0 - draft_frac - select_frac);

          const bool any_df_fallback = std::any_of(
              packed_df.slot_results.begin(), packed_df.slot_results.end(),
              [](const DFlash2DraftResult &r) {
                return r.compact_cpu_fallback;
              });
          if (any_df_fallback) {
            pv_guard.active = false;
            owner.program->abort_packed_verify(std::move(*pv_prep));
            pv_prep.reset();
            if (pt_on) {
              pt_pk_draft_done_us = pt_sub1;
              pt_pk_draft_wall_us = (pt_sub1 - pt_d0) * draft_frac;
              pt_pk_draft_gpu_us = draft_gpu_share * 1000.0;
              pt_pk_draft_end_s = chain_sub.timing.gpu_end_s;
              pt_had_packed_df = true;
            }
            for (std::size_t k = 0; k < B; ++k) {
              auto *task = staged[df_idxs[k]].task;
              if (task->pending_cost_)
                task->pending_cost_->add_draft(wall_share * draft_frac);
              task->apply_draft_result(std::move(packed_df.slot_results[k]));
            }
          } else {
            pv_guard.active = false;
            MetalSubmission ver_sub = chain_sub;
            ver_sub.timing.gpu_ms = verify_gpu_share;
            auto packed_verify_out =
                owner.program->finish_prepared_packed_verify(
                    std::move(*pv_prep), ver_sub);
            pv_prep.reset();

            for (std::size_t k = 0; k < B; ++k) {
              auto *task = staged[df_idxs[k]].task;
              if (task->pending_cost_) {
                task->pending_cost_->add_draft(wall_share * draft_frac);
                task->pending_cost_->add_verify(wall_share * verify_frac);
                task->pending_cost_->add_select(wall_share * select_frac);
              }
              task->apply_draft_result(std::move(packed_df.slot_results[k]));
              if (pt_on) {
                task->pt_.add(phase_timing::sp_packed_draft_wall,
                              (pt_sub1 - pt_sub0) * draft_frac);
                task->pt_.add(phase_timing::sp_packed_draft_gpu,
                              draft_gpu_share * 1000.0);
                task->pt_.add(phase_timing::sp_packed_host_gap, 0.0);
                task->pt_.add(phase_timing::sp_packed_verify_gpu,
                              verify_gpu_share * 1000.0);
                task->pt_.add(phase_timing::sp_packed_select_gpu,
                              select_gpu_share * 1000.0);
              }
            }

            chained_forward_sub = ver_sub;
            chained_select_sub = chain_sub;
            chained_select_sub.timing.gpu_ms = select_gpu_share;
            chained_select_sub.timing.wall_ms = sub_wall_ms * select_frac;
            chained_packed_results = std::move(packed_verify_out.slot_results);
            chained_sel_preps = std::move(sel_preps);
            chained_select_count = B;
            chained_wall_ms_total = total_chain_wall_ms;
            chained_verify_gpu_share_ms = verify_gpu_share / double(B);
            chained_packed_done = true;
          }
        }
      } catch (const std::exception &error) {
        for (std::size_t s : df_idxs) {
          outcomes[staged[s].index] =
              ExecutionResult{.kind = EventKind::failed,
                              .finish_reason = "error",
                              .error = error.what()};
        }
      }
    }

    const bool any_df_verify_parity = std::any_of(
        df_idxs.begin(), df_idxs.end(),
        [&](std::size_t s) { return staged[s].task->use_verify_parity_t1(); });
    if (!can_chain_packed_spec && df_idxs.size() >= 2U &&
        owner.draft != nullptr && !any_df_verify_parity &&
        8U * df_idxs.size() <= df_ctx_cap) {
      try {
        std::vector<DFlashPackedSlotSlice> df_slices;
        df_slices.reserve(df_idxs.size());
        for (std::size_t s : df_idxs) {
          auto *task = staged[s].task;
          const bool tokens_only = task->dflash_tokens_only();
          df_slices.push_back(DFlashPackedSlotSlice{
              .slot_draft = task->draft(),
              .anchor = task->anchor_,
              .context_tokens = task->program().position(),
              .draft_tokens = task->pending_k_,
              .sampling = task->draft_coupling_key(),
              .tokens_only = tokens_only,
              .vocab_tier = task->dflash_vocab_tier(),
          });
        }
        const auto draft_begin = RoundCostRecorder::Clock::now();
        const double pt_d0 = pt_on ? phase_timing::now_us() : 0.0;
        auto packed_df =
            owner.draft->propose_packed_batch(df_slices, true, cpu_sel);
        if (pt_on) {
          pt_pk_draft_done_us = phase_timing::now_us();
          pt_pk_draft_wall_us = pt_pk_draft_done_us - pt_d0;
          pt_pk_draft_gpu_us = phase_timing::gpu_timing_us(packed_df.submission.timing);
          pt_pk_draft_end_s = packed_df.submission.timing.gpu_end_s;
          pt_had_packed_df = true;
        }
        const double draft_wall = RoundCostRecorder::milliseconds(draft_begin) /
                                  double(df_idxs.size());
        if (packed_df.slot_results.size() != df_idxs.size())
          throw std::logic_error("packed DFlash draft result count mismatch");
        for (std::size_t k = 0; k < df_idxs.size(); ++k) {
          auto *task = staged[df_idxs[k]].task;
          if (task->pending_cost_)
            task->pending_cost_->add_draft(draft_wall);
          task->apply_draft_result(std::move(packed_df.slot_results[k]));
        }
      } catch (const std::exception &error) {
        for (std::size_t s : df_idxs) {
          outcomes[staged[s].index] =
              ExecutionResult{.kind = EventKind::failed,
                              .finish_reason = "error",
                              .error = error.what()};
        }
      }
    } else if (!can_chain_packed_spec && df_idxs.size() >= 2U) {
      std::vector<std::optional<DFlashPreparedProposal>> preps(df_idxs.size());
      std::vector<MetalIcbProfile *> draft_icbs;
      std::vector<std::size_t> draft_icb_pos;
      for (std::size_t k = 0; k < df_idxs.size(); ++k) {
        auto *task = staged[df_idxs[k]].task;
        const bool tokens_only = task->dflash_tokens_only();
        try {
          preps[k] = task->pending_cost_->measure(RoundCostRecorder::draft, [&] {
            return invoke_draft_prepare_propose(
                *task->draft(), task->anchor_, task->program().position(),
                task->pending_k_, task->draft_coupling_key(), true, false,
                cpu_sel, tokens_only, task->dflash_vocab_tier());
          });
          if (preps[k]->icb) {
            draft_icbs.push_back(preps[k]->icb);
            draft_icb_pos.push_back(k);
          }
        } catch (const std::exception &error) {
          outcomes[staged[df_idxs[k]].index] =
              ExecutionResult{.kind = EventKind::failed,
                              .finish_reason = "error",
                              .error = error.what()};
        }
      }
      MetalSubmission batched_draft_sub;
      bool did_batch_draft = false;
      if (draft_icbs.size() >= 2U) {
        const auto draft_begin = RoundCostRecorder::Clock::now();
        batched_draft_sub = owner.context.replay_icb_batch(draft_icbs);
        const double draft_wall = RoundCostRecorder::milliseconds(draft_begin) /
                                  double(draft_icbs.size());
        for (std::size_t k : draft_icb_pos) {
          auto *task = staged[df_idxs[k]].task;
          if (task->pending_cost_)
            task->pending_cost_->add_draft(draft_wall);
        }
        did_batch_draft = true;
      }
      for (std::size_t k = 0; k < df_idxs.size(); ++k) {
        if (!preps[k])
          continue;
        try {
          const bool was_batched = did_batch_draft && (preps[k]->icb != nullptr);
          MetalSubmission per_sub = batched_draft_sub;
          if (was_batched) {
            per_sub.timing.gpu_ms /= double(draft_icbs.size());
            per_sub.dispatch_count /= draft_icbs.size();
          }
          staged[df_idxs[k]].task->finish_deferred_draft(
              std::move(*preps[k]), was_batched, per_sub);
        } catch (const std::exception &error) {
          outcomes[staged[df_idxs[k]].index] =
              ExecutionResult{.kind = EventKind::failed,
                              .finish_reason = "error",
                              .error = error.what()};
        }
      }
    } else if (df_idxs.size() == 1U) {
      auto *task = staged[df_idxs[0]].task;
      const bool tokens_only = task->dflash_tokens_only();
      try {
        auto res = task->pending_cost_->measure(RoundCostRecorder::draft, [&] {
          return invoke_draft_propose(
              *task->draft(), task->anchor_, task->program().position(),
              task->pending_k_, task->draft_coupling_key(), true, false,
              cpu_sel, tokens_only, task->dflash_vocab_tier());
        });
        task->apply_draft_result(std::move(res));
      } catch (const std::exception &error) {
        outcomes[staged[df_idxs[0]].index] =
            ExecutionResult{.kind = EventKind::failed,
                            .finish_reason = "error",
                            .error = error.what()};
      }
    }
  }

  // 2. Batched Native MTP draft proposal: packed multi-slot MTP Layer 0 +
  // shared [B, 248320] lm_head in 1 CB across all B slots!
  {
    std::vector<std::size_t> mtp_idxs;
    for (std::size_t s = 0; s < staged.size(); ++s) {
      if (staged[s].wants_mtp_draft && !outcomes[staged[s].index])
        mtp_idxs.push_back(s);
    }
    const bool any_mtp_verify_parity = std::any_of(
        mtp_idxs.begin(), mtp_idxs.end(),
        [&](std::size_t s) { return staged[s].task->use_verify_parity_t1(); });
    if (mtp_idxs.size() >= 2U && owner.mtp != nullptr &&
        !any_mtp_verify_parity &&
        owner.mtp->can_propose_packed_batch(U32(mtp_idxs.size()))) {
      try {
        std::vector<MtpPackedSlotSlice> mtp_slices;
        mtp_slices.reserve(mtp_idxs.size());
        for (std::size_t s : mtp_idxs) {
          auto *task = staged[s].task;
          const U32 d_eff = task->pending_k_;
          const bool tokens_only =
              owner.sampling_contract == SamplingContract::PositionCoupledV1 &&
              task->verifier() != nullptr;
          mtp_slices.push_back(MtpPackedSlotSlice{
              .slot_mtp = task->mtp(),
              .committed_tokens = task->mtp_committed_tokens_,
              .target_position = task->program().position(),
              .draft_tokens = d_eff,
              .sampling = task->sampling_,
              .tokens_only = tokens_only,
          });
        }
        const auto draft_begin = RoundCostRecorder::Clock::now();
        auto packed_mtp = owner.mtp->propose_packed_batch(mtp_slices, true);
        const double draft_wall = RoundCostRecorder::milliseconds(draft_begin) /
                                  double(mtp_idxs.size());
        if (packed_mtp.slot_results.size() != mtp_idxs.size())
          throw std::logic_error("packed MTP draft result count mismatch");
        for (std::size_t k = 0; k < mtp_idxs.size(); ++k) {
          auto *task = staged[mtp_idxs[k]].task;
          if (task->pending_cost_)
            task->pending_cost_->add_draft(draft_wall);
          task->apply_draft_result(std::move(packed_mtp.slot_results[k]));
        }
      } catch (const std::exception &error) {
        for (std::size_t s : mtp_idxs) {
          outcomes[staged[s].index] =
              ExecutionResult{.kind = EventKind::failed,
                              .finish_reason = "error",
                              .error = error.what()};
        }
      }
    } else if (mtp_idxs.size() >= 2U) {
      std::vector<std::optional<MtpPreparedProposal>> preps(mtp_idxs.size());
      std::vector<MetalIcbProfile *> mtp_icbs;
      std::vector<std::size_t> mtp_icb_pos;
      for (std::size_t k = 0; k < mtp_idxs.size(); ++k) {
        auto *task = staged[mtp_idxs[k]].task;
        const bool tokens_only =
            owner.sampling_contract == SamplingContract::PositionCoupledV1 &&
            task->verifier() != nullptr;
        try {
          preps[k] = task->pending_cost_->measure(RoundCostRecorder::draft, [&] {
            return task->mtp()->prepare_propose(
                task->mtp_committed_tokens_, task->program().position(),
                task->pending_k_, task->sampling_, true, tokens_only);
          });
          if (preps[k]->icb) {
            mtp_icbs.push_back(preps[k]->icb);
            mtp_icb_pos.push_back(k);
          }
        } catch (const std::exception &error) {
          outcomes[staged[mtp_idxs[k]].index] =
              ExecutionResult{.kind = EventKind::failed,
                              .finish_reason = "error",
                              .error = error.what()};
        }
      }
      MetalSubmission batched_mtp_sub;
      bool did_batch_mtp = false;
      if (mtp_icbs.size() >= 2U) {
        const auto draft_begin = RoundCostRecorder::Clock::now();
        batched_mtp_sub = owner.context.replay_icb_batch(mtp_icbs);
        const double draft_wall = RoundCostRecorder::milliseconds(draft_begin) /
                                  double(mtp_icbs.size());
        for (std::size_t k : mtp_icb_pos) {
          auto *task = staged[mtp_idxs[k]].task;
          if (task->pending_cost_)
            task->pending_cost_->add_draft(draft_wall);
        }
        did_batch_mtp = true;
      }
      for (std::size_t k = 0; k < mtp_idxs.size(); ++k) {
        if (!preps[k])
          continue;
        try {
          const bool was_batched = did_batch_mtp && (preps[k]->icb != nullptr);
          MetalSubmission per_sub = batched_mtp_sub;
          if (was_batched) {
            per_sub.timing.gpu_ms /= double(mtp_icbs.size());
            per_sub.dispatch_count /= mtp_icbs.size();
          }
          staged[mtp_idxs[k]].task->finish_deferred_mtp_draft(
              std::move(*preps[k]), was_batched, per_sub);
        } catch (const std::exception &error) {
          outcomes[staged[mtp_idxs[k]].index] =
              ExecutionResult{.kind = EventKind::failed,
                              .finish_reason = "error",
                              .error = error.what()};
        }
      }
    } else if (mtp_idxs.size() == 1U) {
      auto *task = staged[mtp_idxs[0]].task;
      const bool tokens_only =
          owner.sampling_contract == SamplingContract::PositionCoupledV1 &&
          task->verifier() != nullptr;
      try {
        auto res = task->pending_cost_->measure(RoundCostRecorder::draft, [&] {
          return task->mtp()->propose(task->mtp_committed_tokens_,
                                      task->program().position(),
                                      task->pending_k_, task->sampling_, true,
                                      tokens_only);
        });
        task->apply_draft_result(std::move(res));
      } catch (const std::exception &error) {
        outcomes[staged[mtp_idxs[0]].index] =
            ExecutionResult{.kind = EventKind::failed,
                            .finish_reason = "error",
                            .error = error.what()};
      }
    }
  }

  if (!chained_packed_done) {
    flush_all_in_flight_commits();
  }

  struct PendingItem {
    std::size_t index = 0;
    NativeTask *task = nullptr;
    std::optional<QwenPreparedStep> prepared;
    QwenForwardResult packed_result{};
    U32 row_off = 0U;
  };
  std::vector<PendingItem> pending;
  pending.reserve(staged.size());
  bool all_verify = true;
  bool none_verify = true;
  bool any_cancelled = false;
  std::uint32_t total_batch_tokens = 0;
  for (auto &row : staged) {
    if (outcomes[row.index])
      continue;
    if (row.task->pending_verify_)
      none_verify = false;
    else
      all_verify = false;
    if (row.task->cancelled_->load(std::memory_order_acquire))
      any_cancelled = true;
    pending.push_back(
        {row.index, row.task, std::nullopt, {}, total_batch_tokens});
    total_batch_tokens += std::uint32_t(row.task->pending_input_.size());
  }

  if (!pending.empty()) {
    prefill_step_done |= std::ranges::any_of(pending, [](const auto &item) {
      return item.task->pending_prefill_;
    });
    if (!chained_packed_done) {
      if (owner.gpu_arbiter != nullptr && owner.gpu_arbiter_client_id != 0U) {
        batch_arb_lease = owner.gpu_arbiter->acquire(
            owner.gpu_arbiter_client_id, GpuWorkTier::Decode,
            owner.scheduler.ema_decode_round_ms);
      }
      batch_round_begin = RoundCostRecorder::Clock::now();
    }
    try {
      const bool any_verify_parity = std::any_of(
          pending.begin(), pending.end(), [](const PendingItem &item) {
            return item.task->use_verify_parity_t1();
          });
      // [MODEL:Qwen4-35B-A3B] Allow up to 64 packed verify tokens for H<=2048 (B=4 x K=7 = 32, B=8 <= 64);
      // [MODEL:Qwen3.8-Flash-Next] Lift packed verify ceiling to 64 tokens for B=4 x K=7 = 32 / B=8 <= 64.
      const std::uint32_t qwen4_packed_max_tokens =
          (owner.config.hidden_size <= 2048 ||
           (owner.config.is_qwen4_exp && owner.config.hidden_size == 2560 &&
            owner.config.num_experts == 512) ||
           (is_muse_glimmer_15_30b_config(owner.config) &&
            !muse15_s5_conc_opt_disabled()))
              ? 64U
              : 24U;
      const bool qwen4_slices_eligible =
          total_batch_tokens <= qwen4_packed_max_tokens &&
          std::all_of(pending.begin(), pending.end(),
                      [](const PendingItem &item) {
                        const auto n = item.task->pending_input_.size();
                        return item.task->pending_verify_ ? (n >= 1U && n <= 8U)
                                                          : (n == 1U);
                      });
      const bool any_sparse_cold_kv = std::any_of(
          pending.begin(), pending.end(), [](const PendingItem &item) {
            return item.task->program().has_sparse_cold_kv();
          });
      const bool use_packed_batch =
          chained_packed_done ||
          (!any_verify_parity && !any_sparse_cold_kv &&
           owner.slot_batch_enabled &&
           pending.size() >= 2 && !owner.shared_head &&
           (owner.config.is_qwen4_exp
                ? (!qwen4_packed_batch_disabled() && qwen4_slices_eligible)
                : (all_verify || none_verify)));
      MetalSubmission forward;
      MetalSubmission projection;
      bool fused_sampled = false;
      std::uint64_t fused_sample_read_bytes = 0U;
      std::uint64_t fused_compact_fallback_rows = 0U;
      const auto shared_verify_begin = RoundCostRecorder::Clock::now();

      if (use_packed_batch) {
        if (chained_packed_done) {
          forward = std::move(chained_forward_sub);
          if (chained_packed_results.size() != pending.size())
            throw std::logic_error("chained packed batch result count mismatch");
          for (std::size_t p_i = 0; p_i < pending.size(); ++p_i)
            pending[p_i].packed_result = std::move(chained_packed_results[p_i]);
        } else {
          std::vector<PackedSlotSlice> slices;
          slices.reserve(pending.size());
          for (auto &item : pending) {
            slices.push_back(PackedSlotSlice{
                .slot_program = &item.task->program(),
                .slot_index = U32(item.task->slot_),
                .tokens = item.task->pending_input_,
                .sampling = item.task->sampling_,
                .verify = item.task->pending_verify_,
            });
          }
          const bool any_prefill_wants_save = std::any_of(
              pending.begin(), pending.end(), [](const PendingItem &item) {
                return item.task->pending_prefill_ &&
                       item.task->should_save_prefix();
              });
          const bool can_fuse_sample =
              none_verify && !any_cancelled && !any_prefill_wants_save;
          const bool scatter_slot_logits =
              !none_verify || any_prefill_wants_save ||
              !(owner.coupled_batch_sampler &&
                owner.coupled_batch_sampler->can_sample_contiguous());
          const double pt_v0 = pt_on ? phase_timing::now_us() : 0.0;
          auto packed_out = with_packed_page_pressure([&] {
            return invoke_packed_batch_maybe_sample(
                *owner.program, slices, true, can_fuse_sample,
                scatter_slot_logits, fused_sampled);
          });
          forward = std::move(packed_out.submission);
          if (pt_on && !none_verify) {
            const auto &vt = forward.timing;
            const double verify_gpu_us = phase_timing::gpu_timing_us(vt);
            const double gap_us =
                (pt_had_packed_df && vt.gpu_start_s > 0.0 &&
                 pt_pk_draft_end_s > 0.0 && vt.gpu_start_s >= pt_pk_draft_end_s)
                    ? (vt.gpu_start_s - pt_pk_draft_end_s) * 1e6
                    : (pt_v0 - pt_pk_draft_done_us);
            for (auto &item : pending) {
              if (!item.task->pending_verify_)
                continue;
              if (pt_had_packed_df) {
                item.task->pt_.add(phase_timing::sp_packed_draft_wall, pt_pk_draft_wall_us);
                item.task->pt_.add(phase_timing::sp_packed_draft_gpu, pt_pk_draft_gpu_us);
                item.task->pt_.add(phase_timing::sp_packed_host_gap, gap_us);
              }
              item.task->pt_.add(phase_timing::sp_packed_verify_gpu, verify_gpu_us);
            }
          }
          if (packed_out.slot_results.size() != pending.size())
            throw std::logic_error("packed batch result count mismatch");
          if (fused_sampled) {
            fused_sample_read_bytes = packed_sampling_host_read_bytes(packed_out);
            fused_compact_fallback_rows = packed_compact_fallback_rows(packed_out);
          }
          for (std::size_t p_i = 0; p_i < pending.size(); ++p_i)
            pending[p_i].packed_result = std::move(packed_out.slot_results[p_i]);
        }
        const bool is_mixed_packed =
            (!all_verify && !none_verify) ||
            std::adjacent_find(
                pending.begin(), pending.end(),
                [](const PendingItem &a, const PendingItem &b) {
                  return a.task->pending_input_.size() !=
                         b.task->pending_input_.size();
                }) != pending.end();
        {
          std::scoped_lock lock(stats_mutex_);
          ++backend_stats_.packed_batch_calls;
          backend_stats_.packed_batch_tokens += total_batch_tokens;
          if (is_mixed_packed) {
            ++backend_stats_.packed_mixed_batch_calls;
            // Two verify slices of different widths are mixed, but not MTP + classifier AR.
            if (!all_verify && !none_verify &&
                std::ranges::any_of(pending, [](const PendingItem &item) {
                  return item.task->pending_mtp_verify_ && item.task->pending_verify_;
                }) && std::ranges::any_of(pending, [](const PendingItem &item) {
                  return item.task->is_structured_classifier() && !item.task->pending_prefill_ &&
                         !item.task->pending_verify_ && item.task->pending_input_.size() == 1U;
                }))
              ++backend_stats_.packed_mtp_classifier_calls;
            backend_stats_.packed_mixed_batch_tokens += total_batch_tokens;
          }
        }
      } else {
        std::vector<MetalCommandInvocation> calls;
        std::vector<MetalIcbProfile *> forward_icbs;
        bool all_forward_icb = true;
        std::vector<PendingItem> active_pending;
        active_pending.reserve(pending.size());
        for (auto &item : pending) {
          const std::size_t non_packed_max_tokens =
              item.task->pending_verify_ ? 32U : 8U;
          if (item.task->pending_prefill_ &&
              item.task->pending_input_.size() > non_packed_max_tokens) {
            // prepare_batch_row() only staged pending_input_/flags for prefill
            // without mutating offset_ or program state; hand off cleanly to
            // the non_batchable prefill loop below instead of exceeding
            // QwenForward::prepare_batch()'s 8-token non-verify width limit.
            item.task->pending_input_.clear();
            item.task->pending_prefill_ = false;
            non_batchable.push_back(item.index);
            continue;
          }
          try {
            auto prep = item.task->prepare_gpu_batch();
            calls.push_back(prep.invocation());
            if (auto *icb = prep.icb_profile())
              forward_icbs.push_back(icb);
            else
              all_forward_icb = false;
            item.prepared.emplace(std::move(prep));
            active_pending.push_back(std::move(item));
          } catch (const std::exception &error) {
            outcomes[item.index] =
                ExecutionResult{.kind = EventKind::failed,
                                .finish_reason = "error",
                                .error = error.what()};
          }
        }
        pending = std::move(active_pending);
        if (!pending.empty()) {
          forward = (all_forward_icb && forward_icbs.size() == pending.size())
                        ? owner.context.replay_icb_batch(forward_icbs)
                        : owner.context.execute_batch(calls);
          if (owner.shared_head) {
            std::vector<BatchRow> projection_rows;
            projection_rows.reserve(pending.size());
            for (const auto &item : pending) {
              projection_rows.push_back(
                  {U32(item.task->slot_),
                   U32(item.task->pending_input_.size()),
                   item.task->cancelled_->load(std::memory_order_acquire)
                       ? 0U
                       : 1U});
            }
            projection = owner.shared_head->project(projection_rows);
          }
        }
      }

      if (!pending.empty()) {
        // Divide shared verify wall & GPU ms across active batch rows.
        const double shared_batch_wall_total =
            chained_packed_done
                ? chained_wall_ms_total
                : RoundCostRecorder::milliseconds(shared_verify_begin);
        const double shared_verify_wall =
            shared_batch_wall_total / double(pending.size());
        const double verify_gpu_share_ms =
            chained_packed_done
                ? chained_verify_gpu_share_ms
                : ((forward.timing.gpu_ms + projection.timing.gpu_ms) /
                   double(pending.size()));
        if (trace_native_requests() && all_verify) {
          const auto rounds = pending.front().task->request_stats_.spec_rounds;
          if (rounds == 0 || rounds == 16) {
            std::fprintf(stderr,
                         "miv verify_batch_path slots=%zu rows=%u packed=%d "
                         "parity_t1=%d shared_head=%d round=%llu wall_ms=%.3f gpu_ms=%.3f\n",
                         pending.size(), total_batch_tokens, int(use_packed_batch),
                         int(any_verify_parity), int(bool(owner.shared_head)),
                         static_cast<unsigned long long>(rounds),
                         shared_batch_wall_total,
                         forward.timing.gpu_ms + projection.timing.gpu_ms);
          }
        }
        if (!chained_packed_done) {
          for (auto &item : pending) {
            if (item.task->pending_cost_)
              item.task->pending_cost_->add_verify(shared_verify_wall);
          }
        }

        BatchSampleParams params{};
        params.context_envelope = std::uint32_t(options_.max_context);
        std::vector<std::size_t> ar_rows;
        std::vector<MtpPrimeSpec> ar_mtp_primes;
        std::uint64_t ar_slot_read_sum = 0U;
        for (auto &item : pending) {
          if (item.task->pending_verify_)
            continue;
          if (item.task->pending_prefill_) {
            item.task->prefill_tokens_computed_ +=
                item.task->pending_input_.size();
            item.task->prefill_wall_ms_ += shared_batch_wall_total;
          }
          if (use_packed_batch) {
            item.task->complete_batch_ar_result(std::move(item.packed_result));
          } else {
            item.task->complete_batch_ar(std::move(*item.prepared), 0);
          }
          ar_slot_read_sum += item.task->step_.host_read_bytes;
          if (item.task->pending_prefill_ && item.task->mtp_active()) {
            ar_mtp_primes.push_back(MtpPrimeSpec{
                .task = item.task,
                .chunk = item.task->pending_input_,
                .was_first_chunk = item.task->pending_was_first_chunk_,
                .row_off = item.row_off,
            });
          }
          const auto row = ar_rows.size();
          params.valid[row] = 1;
          params.slot[row] = std::uint32_t(item.task->slot_);
          params.width[row] = use_packed_batch ? 1U : item.task->step_.tokens;
          params.sampling[row] = {
              item.task->program().vocabulary_size(),
              item.task->sampling_.top_k,
              item.task->sampling_.temperature,
              item.task->sampling_.top_p,
              item.task->sampling_.seed,
              item.task->sampling_.stream,
              item.task->program().position() -
                  (owner.sampling_contract ==
                           SamplingContract::PositionCoupledV1
                       ? 0
                       : 1),
              item.task->sampling_.min_p,
              0U};
          ar_rows.push_back(item.index);
        }
        double sample_gpu_ms = 0;
        if (!ar_rows.empty()) {
          if (fused_sampled) {
            std::scoped_lock lock(stats_mutex_);
            backend_stats_.batch_sampling_host_read_bytes +=
                fused_sample_read_bytes;
            backend_stats_.batch_compact_fallback_rows +=
                fused_compact_fallback_rows;
            if (ar_slot_read_sum == 0U && fused_sample_read_bytes > 0U)
              backend_stats_.ar_host_read_bytes += fused_sample_read_bytes;
          } else {
            params.count = std::uint32_t(ar_rows.size());
            std::vector<U32> tokens;
            MetalSubmission sample;
            if (owner.coupled_batch_sampler) {
              std::vector<BatchRow> rows;
              std::vector<PositionSamplingRow> keys;
              rows.reserve(ar_rows.size());
              keys.reserve(ar_rows.size());
              for (U32 row = 0; row < ar_rows.size(); ++row) {
                auto *task = static_cast<NativeTask *>(tasks[ar_rows[row]]);
                const bool valid = !task->is_hard_aborted();
                rows.push_back(
                    {params.slot[row], params.width[row], valid ? 1U : 0U});
                const auto &key = params.sampling[row];
                keys.push_back(make_position_sampling_row(
                    make_target_coupling_key(
                        task->sampling_, SamplingContract::PositionCoupledV1),
                    key.absolute_position, valid));
              }
              auto selected =
                  (use_packed_batch && none_verify &&
                   owner.coupled_batch_sampler->can_sample_contiguous())
                      ? owner.coupled_batch_sampler->sample_contiguous(keys,
                                                                       true)
                      : owner.coupled_batch_sampler->sample(rows, keys);
              tokens = std::move(selected.tokens);
              sample = std::move(selected.submission);
              std::scoped_lock lock(stats_mutex_);
              backend_stats_.batch_sampling_host_read_bytes +=
                  selected.host_read_bytes;
              backend_stats_.batch_compact_fallback_rows +=
                  selected.compact_fallback_rows;
              backend_stats_.ar_host_read_bytes += selected.host_read_bytes;
            } else {
              auto selected = owner.batch_sampler->sample(params);
              tokens = std::move(selected.first);
              sample = std::move(selected.second);
            }
            sample_gpu_ms = sample.timing.gpu_ms;
            for (std::size_t row = 0; row < ar_rows.size(); ++row) {
              auto *task = static_cast<NativeTask *>(tasks[ar_rows[row]]);
              task->step_.token = tokens[row];
            }
          }
          if (!ar_mtp_primes.empty()) {
            (void)prime_mtp_tasks(ar_mtp_primes, use_packed_batch);
          }
          for (std::size_t row = 0; row < ar_rows.size(); ++row) {
            auto *task = static_cast<NativeTask *>(tasks[ar_rows[row]]);
            if (task->pending_prefill_)
              task->save_prefix();
          }
        }

        // Single-CB Multi-Slot TargetGpuVerifier (Phase A: prepare, Phase B:
        // 1 replay_icb_batch across all B slots, Phase C: finish + prepare commit).
        struct StagedSelect {
          std::size_t pending_idx = 0;
          std::optional<TargetGpuPreparedSelect> sel_prep;
        };
        std::vector<StagedSelect> staged_selects;
        std::vector<MetalIcbProfile *> select_icbs;
        for (std::size_t p_idx = 0; p_idx < pending.size(); ++p_idx) {
          auto &item = pending[p_idx];
          if (!item.task->pending_verify_)
            continue;
          try {
            QwenForwardResult vres =
                use_packed_batch
                    ? std::move(item.packed_result)
                    : item.task->program().finish_batch(
                          std::move(*item.prepared));
            outcomes[item.index] = item.task->record_batch_verify_result(
                std::move(vres), verify_gpu_share_ms, use_packed_batch, pending.size());
            if (outcomes[item.index])
              continue;
            std::optional<TargetGpuPreparedSelect> sp;
            if (chained_packed_done) {
              sp = std::move(chained_sel_preps[p_idx]);
            } else if (auto *ver = item.task->verifier()) {
              sp = ver->prepare_select(
                  item.task->pending_proposal_.selection.steps,
                  item.task->sampling_, item.task->program().position(), true);
              if (sp->icb)
                select_icbs.push_back(sp->icb);
            }
            staged_selects.push_back({p_idx, std::move(sp)});
          } catch (const std::exception &error) {
            item.task->drain_in_flight_commit();
            try {
              item.task->program().abort_verify();
            } catch (...) {
            }
            outcomes[item.index] =
                ExecutionResult{.kind = EventKind::failed,
                                .finish_reason = "error",
                                .error = error.what()};
          }
        }

        MetalSubmission batched_select_sub =
            chained_packed_done ? std::move(chained_select_sub)
                                : MetalSubmission{};
        const bool did_batch_select =
            chained_packed_done || (select_icbs.size() >= 2U);
        const std::size_t select_batch_count =
            chained_packed_done ? chained_select_count : select_icbs.size();
        if (!chained_packed_done && did_batch_select) {
          try {
            const auto sel_begin = RoundCostRecorder::Clock::now();
            batched_select_sub = owner.context.replay_icb_batch(select_icbs);
            const double sel_wall = RoundCostRecorder::milliseconds(sel_begin) /
                                    double(select_icbs.size());
            const double sel_gpu_us =
                pt_on ? phase_timing::gpu_timing_us(batched_select_sub.timing)
                      : 0.0;
            for (auto &ss : staged_selects) {
              auto &item = pending[ss.pending_idx];
              if (ss.sel_prep && ss.sel_prep->icb) {
                if (item.task->pending_cost_)
                  item.task->pending_cost_->add_select(sel_wall);
                if (pt_on)
                  item.task->pt_.add(phase_timing::sp_packed_select_gpu,
                                     sel_gpu_us);
              }
            }
          } catch (const std::exception &error) {
            for (auto &ss : staged_selects) {
              auto &item = pending[ss.pending_idx];
              try {
                item.task->program().abort_verify();
              } catch (...) {
              }
              outcomes[item.index] =
                  ExecutionResult{.kind = EventKind::failed,
                                  .finish_reason = "error",
                                  .error = error.what()};
            }
            staged_selects.clear();
          }
        }

        struct StagedCommit {
          std::size_t pending_idx;
          NativeTask::PreparedCommit pc;
        };
        std::vector<StagedCommit> staged_commits;
        std::vector<MetalIcbProfile *> commit_icbs;
        for (auto &ss : staged_selects) {
          auto &item = pending[ss.pending_idx];
          try {
            const bool sel_batched =
                did_batch_select && ss.sel_prep && (ss.sel_prep->icb != nullptr);
            MetalSubmission per_sel_sub = batched_select_sub;
            if (sel_batched && select_batch_count > 0U) {
              per_sel_sub.timing.gpu_ms /= double(select_batch_count);
              per_sel_sub.timing.wall_ms /= double(select_batch_count);
              per_sel_sub.dispatch_count /= select_batch_count;
            }
            NativeTask::PreparedCommit pc;
            outcomes[item.index] =
                item.task->finish_batch_select_and_prepare_commit(
                    std::move(ss.sel_prep), sel_batched, std::move(per_sel_sub),
                    verify_gpu_share_ms, pc);
            if (outcomes[item.index])
              continue;
            if (pc.icb)
              commit_icbs.push_back(pc.icb);
            staged_commits.push_back({ss.pending_idx, std::move(pc)});
          } catch (const std::exception &error) {
            outcomes[item.index] =
                ExecutionResult{.kind = EventKind::failed,
                                .finish_reason = "error",
                                .error = error.what()};
          }
        }

        const bool use_async_commits =
            !commit_icbs.empty() &&
            std::ranges::all_of(staged_commits, [](const StagedCommit &sc) {
              return sc.pc.icb == nullptr || sc.pc.can_async;
            });
        MetalSubmission batched_commit_sub;
        const bool did_batch_commit =
            !use_async_commits && commit_icbs.size() >= 2;
        if (did_batch_commit) {
          try {
            const auto commit_begin = RoundCostRecorder::Clock::now();
            batched_commit_sub = owner.context.replay_icb_batch(commit_icbs);
            const double commit_wall =
                RoundCostRecorder::milliseconds(commit_begin) /
                double(commit_icbs.size());
            for (auto &sc : staged_commits) {
              auto &item = pending[sc.pending_idx];
              if (sc.pc.icb && item.task->pending_cost_)
                item.task->pending_cost_->add_replay(commit_wall);
            }
          } catch (const std::exception &error) {
            for (auto &sc : staged_commits) {
              auto &item = pending[sc.pending_idx];
              try {
                item.task->program().abort_verify();
              } catch (...) {
              }
              outcomes[item.index] =
                  ExecutionResult{.kind = EventKind::failed,
                                  .finish_reason = "error",
                                  .error = error.what()};
            }
            staged_commits.clear();
          }
        }
        std::size_t total_committed_spec = 0;
        for (auto &sc : staged_commits) {
          auto &item = pending[sc.pending_idx];
          total_committed_spec += sc.pc.count;
          try {
            std::optional<MetalPendingSubmission> async_pend;
            if (use_async_commits && sc.pc.icb != nullptr) {
              async_pend = item.task->pending_cost_->measure(
                  RoundCostRecorder::replay,
                  [&] { return owner.context.replay_icb_async(*sc.pc.icb); });
            }
            const bool was_batched =
                did_batch_commit && (sc.pc.icb != nullptr);
            const double share_ms =
                was_batched ? (batched_commit_sub.timing.gpu_ms /
                               double(commit_icbs.size()))
                            : 0.0;
            outcomes[item.index] = item.task->finish_batch_verify_commit(
                std::move(sc.pc), was_batched, share_ms, total_batch_tokens,
                std::uint32_t(pending.size()), std::move(async_pend));
          } catch (const std::exception &error) {
            item.task->drain_in_flight_commit();
            try {
              item.task->program().abort_verify();
            } catch (...) {
            }
            outcomes[item.index] =
                ExecutionResult{.kind = EventKind::failed,
                                .finish_reason = "error",
                                .error = error.what()};
          }
        }

        std::size_t decode_streams_in_batch = 0;
        std::size_t decode_ar_tokens = 0;
        for (const auto &item : pending) {
          if (!item.task->pending_prefill_) {
            ++decode_streams_in_batch;
            if (!item.task->pending_verify_)
              ++decode_ar_tokens;
          }
        }
        const double batch_wall_ms =
            RoundCostRecorder::milliseconds(batch_round_begin);
        const double batch_gpu_ms_total =
            forward.timing.gpu_ms + projection.timing.gpu_ms + sample_gpu_ms;
        batch_arb_lease.record_gpu_ms(
            batch_gpu_ms_total > 0.0 ? batch_gpu_ms_total : batch_wall_ms);
        if (decode_streams_in_batch > 0) {
          const double avg_tok_per_stream =
              double(decode_ar_tokens + total_committed_spec) /
              double(decode_streams_in_batch);
          owner.scheduler.observe_decode_round(
              avg_tok_per_stream,
              batch_gpu_ms_total > 0.0 ? batch_gpu_ms_total : batch_wall_ms,
              batch_wall_ms);
        }

        std::scoped_lock lock(stats_mutex_);
        ++backend_stats_.batch_submissions;
        backend_stats_.batch_rows += pending.size();
        if (pending.size() < backend_stats_.batch_size_counts.size())
          ++backend_stats_.batch_size_counts[pending.size()];
        for (const auto &item : pending) {
          const auto w = item.task->pending_input_.size();
          if (w < backend_stats_.batch_width_counts.size())
            ++backend_stats_.batch_width_counts[w];
        }
        if (owner.shared_head && projection.dispatch_count) {
          ++backend_stats_.shared_head_projection_calls;
          if (owner.shared_head->last_rows() > 1)
            ++backend_stats_.shared_head_multirow_calls;
          backend_stats_.shared_head_projection_rows +=
              owner.shared_head->last_rows();
          backend_stats_.shared_head_projection_gpu_ms +=
              projection.timing.gpu_ms;
          backend_stats_.actual_m = owner.shared_head->last_rows();
        }
        backend_stats_.actual_b = std::uint32_t(pending.size());
        backend_stats_.actual_w = 1;
        for (const auto &item : pending)
          backend_stats_.actual_w =
              std::max(backend_stats_.actual_w,
                       std::uint32_t(item.task->pending_input_.size()));
        backend_stats_.batch_gpu_ms +=
            forward.timing.gpu_ms + projection.timing.gpu_ms + sample_gpu_ms;
        if (!ar_rows.empty() &&
            ((fused_sampled &&
              owner.context.capabilities().profile.compute_icb_eligible) ||
             (owner.batch_sampler && owner.batch_sampler->uses_icb()) ||
             (owner.coupled_batch_sampler &&
              owner.coupled_batch_sampler->uses_icb())))
          ++backend_stats_.batch_sampler_icb_replays;
      }
    } catch (const std::exception &error) {
      for (auto &item : pending) {
        if (item.task->pending_verify_) {
          try {
            item.task->program().abort_verify();
          } catch (...) {
          }
        }
        outcomes[item.index] = ExecutionResult{.kind = EventKind::failed,
                                               .finish_reason = "error",
                                               .error = error.what()};
      }
    }
  }

  if (owner.publish_warm_anchor) {
    for (auto &item : pending) {
      if (!item.task->pending_prefill_ || outcomes[item.index])
        continue;
      try {
        outcomes[item.index] =
            item.task->maybe_publish_warm_anchor(has_active_decodes, "batch");
      } catch (const std::exception &error) {
        outcomes[item.index] = ExecutionResult{.kind = EventKind::failed,
                                               .finish_reason = "error",
                                               .error = error.what()};
      }
    }
  }

  // Service non-batchable long prefill tasks AFTER the ready decode batch,
  // bounded by the model-scale-adaptive chunk policy + StreamGate watermark.
  const bool ext_contended =
      owner.external_gpu_contended.load(std::memory_order_acquire) ||
      sched_hint.gpu_contended || sched_hint.active_models > 1U;
  const bool prefill_contended = has_active_decodes || ext_contended;
  if (sym_cold_sched) {
    order_non_batchable_fair(non_batchable);
  }
  for (std::size_t i : non_batchable) {
    if (outcomes[i].has_value())
      continue;
    auto *task = static_cast<NativeTask *>(tasks[i]);
    const bool cancelled = task->is_hard_aborted() || task->is_soft_stopped();
    const bool was_decode = !cancelled && task->offset_ >= task->prompt_.size();
    if (stream_gate_pause_prefill && !was_decode && !cancelled) {
      continue;
    }
    if (!cancelled && !was_decode && should_yield_for_admission())
      return outcomes;
    if (!cancelled && defer_prefill(*task))
      continue;
    if (!cancelled && !was_decode) {
      flush_all_in_flight_commits();
      if (outcomes[i].has_value())
        continue;
    }
    const std::size_t rem =
        task->offset_ < task->prompt_.size()
            ? (task->prompt_.size() - task->offset_)
            : 0U;
    std::size_t pf_cap =
        prefill_contended
            ? owner.scheduler.calibrated_contended_budget(
                  task->request_.priority, rem, sched_hint, task->offset_,
                  task->effective_uncontended_prefill_cap())
            : 0U;
    bool task_contended = prefill_contended;
    if (!cancelled && !was_decode &&
        gate_prefill_for_page_budget(task, pf_cap, task_contended)) {
      continue;
    }
    try {
      const auto t0 = RoundCostRecorder::Clock::now();
      prefill_step_done |= !was_decode && !cancelled;
      outcomes[i] = task->advance_contended(pf_cap, task_contended);
      if (!was_decode && !cancelled) {
        ++owner.scheduler.prefill_round_cursor;
      }
      if (was_decode) {
        owner.scheduler.observe_decode_round(
            1.0, RoundCostRecorder::milliseconds(t0));
      }
      std::scoped_lock lock(stats_mutex_);
      ++backend_stats_.batch_fallback_steps;
    } catch (const std::exception &error) {
      outcomes[i] = ExecutionResult{.kind = EventKind::failed,
                                    .finish_reason = "error",
                                    .error = error.what()};
    }
  }
  return outcomes;
}

void NativeBackend::populate_stats(StatsReport &stats) const {
  UmaMemorySnapshot uma_snap{};
  if (ar_program_ != nullptr && ar_program_->uma_arbiter != nullptr) {
    uma_snap = ar_program_->uma_arbiter->snapshot();
  }
  {
    std::scoped_lock lock(stats_mutex_);
    stats.backend_kind = backend_stats_.backend_kind;
  if (ar_program_->slot_speculative) {
    stats.speculative_backend = "dflash2";
    stats.max_draft_tokens = ar_program_->slot_dflash_draft_tokens;
  } else if (ar_program_->slot_mtp_enabled) {
    stats.speculative_backend = "mtp";
    stats.max_draft_tokens = ar_program_->slot_mtp_draft_tokens;
  } else {
    stats.speculative_backend = "none";
  }
  if (ar_program_ && ar_program_->config.is_qwen4_exp) {
    for (const auto &layer : ar_program_->layers.layers()) {
      if (!layer.ple)
        continue;
      const auto &table = *layer.ple;
      const auto bytes = table.shards.back().end_row * table.row_bytes(),
                 rows = table.rows_read();
      const MaterializedModel &ple_w =
          table.from_external_engram ? ar_program_->engram_external_weights
                                     : ar_program_->weights;
      const bool resident =
          ple_w.valid() && ple_w.has_object(table.shards.front().object_id);
      stats.ple_residency_effective = resident ? "resident" : "mmap";
      if (stats.ple_format.empty()) {
        switch (table.row_format) {
        case PleNgramTable::PleRowFormat::RowInterleavedQ6:
          stats.ple_format = "q6";
          break;
        case PleNgramTable::PleRowFormat::RowInterleavedQ4:
          stats.ple_format = "q4";
          break;
        case PleNgramTable::PleRowFormat::RowInterleavedFp8:
          stats.ple_format = "fp8";
          break;
        case PleNgramTable::PleRowFormat::Split3Q8:
          stats.ple_format = "q8";
          break;
        case PleNgramTable::PleRowFormat::Split3Q4:
          stats.ple_format = "q4_split3";
          break;
        }
      }
      if (stats.ple_artifact_file.empty()) {
        stats.ple_artifact_file = table.from_external_engram
                                      ? ar_program_->engram_artifact_filename
                                      : std::string("embedded");
      }
      stats.ple_table_bytes += bytes;
      stats.ple_resident_bytes += resident ? bytes : 0;
      stats.ple_rows_read += rows;
      stats.ple_read_bytes += rows * table.row_bytes();
      stats.ple_disk_read_bytes += table.disk_bytes_read();
      stats.ple_cache_hits += table.cache_hits();
      stats.ple_cache_misses += table.cache_misses();
      stats.ple_cache_bytes += table.cache_bytes();
    }
  }
  stats.cached_states_effective =
      (ar_program_ && ar_program_->program &&
       ar_program_->program->cached_states_int8_active())
          ? "int8"
          : "exact";
  stats.model_execution_kind = backend_stats_.model_execution_kind;
  stats.batch_submissions = backend_stats_.batch_submissions;
  stats.batch_rows = backend_stats_.batch_rows;
  stats.batch_fallback_steps = backend_stats_.batch_fallback_steps;
  stats.batch_size_counts = backend_stats_.batch_size_counts;
  stats.batch_width_counts = backend_stats_.batch_width_counts;
  stats.batched_ar_steps = backend_stats_.batched_ar_steps;
  stats.batched_verify_rounds = backend_stats_.batched_verify_rounds;
  stats.batch_gpu_ms = backend_stats_.batch_gpu_ms;
  stats.batch_sampler_icb_replays = backend_stats_.batch_sampler_icb_replays;
  stats.batch_sampling_host_read_bytes =
      backend_stats_.batch_sampling_host_read_bytes;
  stats.batch_compact_fallback_rows =
      backend_stats_.batch_compact_fallback_rows;
  stats.shared_head_projection_calls =
      backend_stats_.shared_head_projection_calls;
  stats.shared_head_multirow_calls = backend_stats_.shared_head_multirow_calls;
  stats.shared_head_projection_rows =
      backend_stats_.shared_head_projection_rows;
  stats.shared_head_projection_gpu_ms =
      backend_stats_.shared_head_projection_gpu_ms;
  stats.actual_b = backend_stats_.actual_b;
  stats.actual_w = backend_stats_.actual_w;
  stats.prefix_hits = backend_stats_.prefix_hits;
  stats.prefix_partial_hits = backend_stats_.prefix_partial_hits;
  stats.prefix_misses = backend_stats_.prefix_misses;
  stats.prefix_evictions = backend_stats_.prefix_evictions;
  stats.prefix_restored_tokens = backend_stats_.prefix_restored_tokens;
  stats.ar_steps = backend_stats_.ar_steps;
  stats.ar_gpu_timed_steps = backend_stats_.ar_gpu_timed_steps;
  stats.ar_layer_calls = backend_stats_.ar_layer_calls;
  stats.ar_host_read_bytes = backend_stats_.ar_host_read_bytes;
  stats.ar_prefill_gpu_ms = backend_stats_.ar_prefill_gpu_ms;
  stats.ar_decode_gpu_ms = backend_stats_.ar_decode_gpu_ms;
  stats.spec_rounds = backend_stats_.spec_rounds;
  stats.spec_draft_v1_rounds = backend_stats_.spec_draft_v1_rounds;
  stats.spec_draft_v2_rounds = backend_stats_.spec_draft_v2_rounds;
  stats.spec_cost_completed_rounds = backend_stats_.spec_cost_completed_rounds;
  stats.spec_cost_aborted_rounds = backend_stats_.spec_cost_aborted_rounds;
  stats.spec_cost_committed_tokens = backend_stats_.spec_cost_committed_tokens;
  stats.spec_cost_round_wall_ms = backend_stats_.spec_cost_round_wall_ms;
  stats.spec_cost_phase_wall_ms = backend_stats_.spec_cost_phase_wall_ms;
  stats.spec_cost_depth_rounds = backend_stats_.spec_cost_depth_rounds;
  stats.spec_cost_depth_committed_tokens =
      backend_stats_.spec_cost_depth_committed_tokens;
  stats.spec_cost_depth_wall_ms = backend_stats_.spec_cost_depth_wall_ms;
  stats.spec_gpu_timed_rounds = backend_stats_.spec_gpu_timed_rounds;
  stats.spec_target_verify_calls = backend_stats_.spec_target_verify_calls;
  stats.spec_replay_calls = backend_stats_.spec_replay_calls;
  stats.spec_proposal_tokens = backend_stats_.spec_proposal_tokens;
  stats.spec_accepted_tokens = backend_stats_.spec_accepted_tokens;
  stats.spec_accept_hist = backend_stats_.spec_accept_hist;
  stats.spec_host_read_bytes = backend_stats_.spec_host_read_bytes;
  stats.spec_context_rows_projected =
      backend_stats_.spec_context_rows_projected;
  stats.spec_context_rows_reused = backend_stats_.spec_context_rows_reused;
  stats.spec_context_rows_launched = backend_stats_.spec_context_rows_launched;
  stats.short_matrix_calls = backend_stats_.short_matrix_calls;
  stats.short_lane_calls = backend_stats_.short_lane_calls;
  stats.spec_draft_gpu_ms = backend_stats_.spec_draft_gpu_ms;
  stats.spec_verify_gpu_ms = backend_stats_.spec_verify_gpu_ms;
  stats.spec_verify_selector_gpu_ms =
      backend_stats_.spec_verify_selector_gpu_ms;
  stats.spec_commit_gpu_ms = backend_stats_.spec_commit_gpu_ms;
  stats.sampling_contract_id = backend_stats_.sampling_contract_id;
  stats.numeric_contract_id = backend_stats_.numeric_contract_id;
  stats.chunk_policy_id = backend_stats_.chunk_policy_id;
  stats.execution_identity_id = backend_stats_.execution_identity_id;
  stats.compiled_execution_source_id =
      backend_stats_.compiled_execution_source_id;
  stats.kernel_bundle_id = backend_stats_.kernel_bundle_id;
  stats.batch_execution_kind = backend_stats_.batch_execution_kind;
  stats.artifact_id = backend_stats_.artifact_id;
  stats.route_table_id = backend_stats_.route_table_id;
  stats.actual_t = backend_stats_.actual_t;
  stats.actual_m = backend_stats_.actual_m;
  stats.actual_k = backend_stats_.actual_k;
  stats.kernel_family = backend_stats_.kernel_family;
  stats.fallback_reason = backend_stats_.fallback_reason;
  stats.spec_search_gated_rounds = backend_stats_.spec_search_gated_rounds;
  stats.spec_search_probe_rounds = backend_stats_.spec_search_probe_rounds;
  stats.spec_ple_async_chain_rounds =
      backend_stats_.spec_ple_async_chain_rounds;
  stats.spec_forced_draft_skip_rounds =
      backend_stats_.spec_forced_draft_skip_rounds;
  stats.spec_forced_draft_skip_tokens =
      backend_stats_.spec_forced_draft_skip_tokens;
  stats.prefix_shared_hits = backend_stats_.prefix_shared_hits;
  stats.prefix_pinned_entries = backend_stats_.prefix_pinned_entries;
  stats.contended_prefill_chunks = backend_stats_.contended_prefill_chunks;
  stats.packed_mtp_classifier_calls = backend_stats_.packed_mtp_classifier_calls;
  stats.packed_batch_calls = backend_stats_.packed_batch_calls;
  stats.packed_batch_tokens = backend_stats_.packed_batch_tokens;
  stats.packed_mixed_batch_calls = backend_stats_.packed_mixed_batch_calls;
  stats.packed_mixed_batch_tokens = backend_stats_.packed_mixed_batch_tokens;
  stats.lora_adapter = backend_stats_.lora_adapter;
  stats.lora_mode = backend_stats_.lora_mode;
  stats.lora_buffer_bytes = backend_stats_.lora_buffer_bytes;
  stats.lora_adapted_layers = backend_stats_.lora_adapted_layers;
  stats.prefill_linear_mode = backend_stats_.prefill_linear_mode;
  stats.prefill_linear_mode_effective =
      backend_stats_.prefill_linear_mode_effective;
  stats.prefill_linear_fallback = backend_stats_.prefill_linear_fallback;
  stats.prefill_linear_fallback_reason =
      backend_stats_.prefill_linear_fallback_reason;
  stats.model_quant_format = backend_stats_.model_quant_format;
  stats.prefill_attention_mode = backend_stats_.prefill_attention_mode;
  stats.prefill_sparse_minference = backend_stats_.prefill_sparse_minference;
  stats.prefill_sparse_minference_effective =
      backend_stats_.prefill_sparse_minference_effective;
  stats.prefill_sparse_minference_inactive_reason =
      backend_stats_.prefill_sparse_minference_inactive_reason;
  stats.prefill_cache_blend = backend_stats_.prefill_cache_blend;
  stats.prefill_ane_effective_reported = true;
  stats.prefill_ane_active_reported = true;
  stats.prefill_ane_reason_reported = true;
  stats.prefill_ane_mode = backend_stats_.prefill_ane_mode;
  stats.prefill_ane_mode_effective = backend_stats_.prefill_ane_mode_effective;
  stats.prefill_ane_inactive_reason =
      backend_stats_.prefill_ane_inactive_reason;
  stats.prefill_ane_offload = backend_stats_.prefill_ane_offload;
  stats.prefill_ane_active = backend_stats_.prefill_ane_active;
  stats.prefill_ane_split_alpha = backend_stats_.prefill_ane_split_alpha;
  stats.prefill_w4a8_tokens = backend_stats_.prefill_w4a8_tokens;
  stats.prefill_w4a4_tokens = backend_stats_.prefill_w4a4_tokens;
  stats.prefill_sage2_tokens = backend_stats_.prefill_sage2_tokens;
  stats.prefill_minference_blocks_skipped =
      backend_stats_.prefill_minference_blocks_skipped;
  stats.prefill_minference_blocks_total =
      backend_stats_.prefill_minference_blocks_total;
  stats.prefill_cache_blend_hit_tokens =
      backend_stats_.prefill_cache_blend_hit_tokens;
  stats.prefill_cache_blend_recomputed_tokens =
      backend_stats_.prefill_cache_blend_recomputed_tokens;
  stats.prefill_ane_offload_tokens = backend_stats_.prefill_ane_offload_tokens;
  stats.prefill_ane_fallback_tokens =
      backend_stats_.prefill_ane_fallback_tokens;
  stats.kv_arch_adapter_reported = true;
  stats.kv_accel_effective_reported = true;
  stats.kv_accel_active_reported = true;
  stats.kv_accel_reason_reported = true;
  stats.kv_accel_counters_reported = true;
  stats.kv_arch_adapter = backend_stats_.kv_arch_adapter;
  stats.kv_accel_mode = backend_stats_.kv_accel_mode;
  stats.kv_accel_mode_effective = backend_stats_.kv_accel_mode_effective;
  stats.kv_accel_active = backend_stats_.kv_accel_active;
  stats.kv_accel_inactive_reason = backend_stats_.kv_accel_inactive_reason;
  std::uint64_t live_active_pages = 0;
  std::uint64_t live_l1_parked_pages = 0;
  if (ar_program_ != nullptr) {
    if (ar_program_->program && ar_program_->program->kv_page_pool()) {
      const auto residency = ar_program_->program->kv_page_pool()->residency();
      live_active_pages += residency.active_pages;
      live_l1_parked_pages += residency.parked_pages;
    }
    for (const auto &es : ar_program_->extra_slots) {
      if (es.program && es.program->kv_page_pool()) {
        const auto residency = es.program->kv_page_pool()->residency();
        live_active_pages += residency.active_pages;
        live_l1_parked_pages += residency.parked_pages;
      }
    }
  }
  stats.kv_active_pages = live_active_pages;
  stats.kv_l1_parked_pages = live_l1_parked_pages;
  stats.kv_l1_recalled_pages_total = backend_stats_.kv_l1_recalled_pages_total;
  stats.kv_evicted_pages_total = backend_stats_.kv_evicted_pages_total;
  const auto nvme_stats =
      ar_program_ && ar_program_->nvme_tier && ar_program_->nvme_tier->ready()
          ? ar_program_->nvme_tier->stats()
          : NvmeKvTierStats{};
  stats.kvmem_offloaded_bytes = nvme_stats.used_bytes;
  stats.kvmem_written_bytes_total = nvme_stats.total_bytes_written;
  stats.kvmem_recalled_pages_total = backend_stats_.kvmem_recalled_pages_total;
  stats.kvmem_session_restores_total =
      backend_stats_.kvmem_session_restores_total;
  stats.kvmem_bytes_read_total = nvme_stats.total_bytes_read;
  stats.kvmem_sparse_kv_bytes_read_total = nvme_stats.sparse_kv_bytes_read;
  stats.kvmem_sparse_kv_bytes_full_total = nvme_stats.sparse_kv_bytes_full;
  stats.uma_pinned_bytes = uma_snap.pinned_bytes;
  stats.uma_warm_reclaimable_bytes = uma_snap.warm_reclaimable_bytes;
  stats.uma_free_headroom_bytes = uma_snap.free_headroom_bytes;
  stats.rope_scaling_mode_reported = true;
  stats.rope_yarn_effective_reported = true;
  stats.rope_yarn_active_reported = true;
  stats.kv_pool_geometry_reported = true;
  stats.rope_scaling_mode = backend_stats_.rope_scaling_mode;
  stats.rope_yarn_factor_effective = backend_stats_.rope_yarn_factor_effective;
  stats.rope_yarn_active = backend_stats_.rope_yarn_active;
  stats.kv_physical_pool_pages =
      (ar_program_ != nullptr && ar_program_->program)
          ? ar_program_->program->kv_physical_pool_pages()
          : backend_stats_.kv_physical_pool_pages;
  stats.kv_logical_max_pages =
      (ar_program_ != nullptr && ar_program_->program)
          ? ar_program_->program->kv_logical_max_pages()
          : backend_stats_.kv_logical_max_pages;
  stats.nvme_index_load_ms =
      ar_program_ != nullptr ? ar_program_->nvme_index_load_ms : 0.0;
  stats.nvme_index_entries =
      ar_program_ != nullptr ? ar_program_->nvme_index_entries : 0ULL;
  stats.mtp_shared_kv_pages =
      ar_program_ != nullptr ? std::uint64_t(ar_program_->mtp_shared_kv_pages)
                             : 0ULL;
  if (ar_program_ != nullptr) {
    stats.vision_max_pixels = ar_program_->config.vision_config.max_pixels;
    stats.image_token_id = ar_program_->config.vision_config.image_token_id;
    stats.vision_start_token_id =
        ar_program_->config.vision_config.vision_start_token_id;
    stats.vision_end_token_id =
        ar_program_->config.vision_config.vision_end_token_id;
    if (ar_program_->vision_engine != nullptr) {
      stats.has_vision = true;
      stats.vision_weight_bytes = ar_program_->vision_engine->weight_bytes();
    }
  }
  }
  if (ar_program_ != nullptr) {
    std::scoped_lock cache_lock(ar_program_->prefix_cache_mutex);
    const auto [pin_b, warm_b] =
        ar_program_->prefix_cache.split_pinned_and_warm_bytes();
    stats.prefix_cache_used_bytes = ar_program_->prefix_cache.cached_bytes();
    stats.prefix_cache_pinned_bytes = pin_b;
    stats.prefix_cache_warm_bytes = warm_b;
    stats.prefix_cache_budget_bytes =
        ar_program_->prefix_cache.budget_bytes();
    stats.prefix_cache_elastic_ceiling_bytes =
        ar_program_->prefix_cache.elastic_ceiling_bytes();
    stats.prefix_cache_entries = ar_program_->prefix_cache.size();
    stats.prefix_pinned_entries = ar_program_->prefix_cache.pinned_count();
    stats.prefix_cache_elastic_enabled =
        (!ar_program_->strict_prefix_cap &&
         ar_program_->cache_budget_bytes > 0ULL &&
         ar_program_->uma_arbiter != nullptr);
    const auto vsnap = ar_program_->vision_feature_cache.snapshot();
    stats.vision_feature_cache_used_bytes = vsnap.used_bytes;
    stats.vision_feature_cache_budget_bytes =
        ar_program_->vision_engine != nullptr ? vsnap.budget_bytes : 0ULL;
    stats.vision_feature_cache_entries = vsnap.entries;
    {
      std::scoped_lock slk(ar_program_->slot_builder_mutex);
      stats.configured_max_concurrency =
          std::int32_t(std::max<std::size_t>(1U, ar_program_->slot_states.size()));
      std::int32_t ready_n = 0;
      std::int32_t building_n = 0;
      for (const auto st : ar_program_->slot_states) {
        if (st == NativeQwenState::SlotBuildState::Ready) {
          ++ready_n;
        } else if (st == NativeQwenState::SlotBuildState::Building ||
                   st == NativeQwenState::SlotBuildState::Staged) {
          ++building_n;
        }
      }
      stats.ready_slots = std::max<std::int32_t>(1, ready_n);
      stats.building_slots = building_n;
      stats.slot_memory_capped = ar_program_->slot_memory_capped;
      stats.slot_shortfall_bytes = ar_program_->slot_shortfall_bytes;
      stats.per_extra_slot_bytes = ar_program_->per_extra_slot_bytes;
      stats.slot_capacity_warning = ar_program_->slot_capacity_warning;
      stats.slot_recommend_mmap_ple = ar_program_->slot_recommend_mmap_ple;
      stats.top_external_processes = ar_program_->top_external_processes;
    }
  }
}

std::uint64_t NativeBackend::resident_memory_bytes() const {
  return ar_program_ ? ar_program_->context.context_allocated_bytes() : 0ULL;
}

std::string NativeBackend::gpu_fault_error() const {
  return ar_program_ ? ar_program_->context.gpu_fault_error() : std::string{};
}

TrimCacheReport NativeBackend::trim_cache(std::uint64_t target_free_bytes) {
  assert_owner();
  if (!ar_program_ || !ar_program_->program) {
    return {};
  }
  auto &owner = *ar_program_;
  const std::uint64_t before_alloc = owner.context.context_allocated_bytes();
  auto prog_at = [&owner](std::size_t s) -> QwenForward & {
    return owner.program_at(s);
  };
  auto reset_idle_slots = [&](bool reset_program_kv) {
    std::scoped_lock occ_lock(owner.uma_reclaim_mutex);
    for (std::size_t s = 0; s < owner.occupied.size(); ++s) {
      if (owner.occupied[s] || !owner.slot_initialized(s)) {
        continue;
      }
      if (reset_program_kv) {
        owner.program_at(s).reset();
        if (s < owner.slot_actkv_managers.size() &&
            owner.slot_actkv_managers[s] != nullptr) {
          owner.harvest_cold_page_writes(s, /*wait_all=*/true);
          std::scoped_lock cold_lock(owner.kv_accel_cold_mutex);
          owner.slot_actkv_managers[s]->reset();
        }
      }
      if (s < owner.slot_dflash_prefix.size())
        owner.slot_dflash_prefix[s] = {};
      if (s < owner.slot_mtp_post_frontier.size()) {
        owner.slot_mtp_think_frontier[s].clear();
        owner.slot_mtp_post_frontier[s].clear();
      }
      if (s < owner.slot_rolling_think_anchor_ids.size()) {
        owner.slot_rolling_think_anchor_ids[s] = 0ULL;
        owner.slot_rolling_post_ids[s] = 0ULL;
      }
      if (auto *df = owner.draft_at(s))
        df->reset();
      if (s == 0U && owner.draft_v2 != nullptr)
        owner.draft_v2->reset();
      if (auto *mt = owner.mtp_at(s))
        mt->reset();
    }
  };
  std::uint64_t evicted = 0;
  std::uint64_t freed_cached = 0;
  std::uint64_t pinned_after = 0;
  if (target_free_bytes == 0ULL) {
    // Explicit /v1/cache/clear (hibernate=false): synchronously evict all
    // unpinned prefix-cache entries (preserving SharedPinned entries per
    // MIVR-2), clear blend_cache, reset idle slots (kv_active_pages -> 0),
    // and release pooled UMA checkpoint slabs WITHOUT shrinking primary Metal
    // KV buffers so post-clear TTFT stays hot.
    {
      std::scoped_lock cache_lock(owner.prefix_cache_mutex);
      std::tie(evicted, freed_cached) =
          owner.prefix_cache.trim_unpinned(0ULL, prog_at);
      pinned_after = owner.prefix_cache.pinned_count();
      owner.refresh_prefix_uma_accounting_locked();
    }
    if (owner.blend_cache && owner.blend_cache->enabled()) {
      freed_cached += owner.blend_cache->trim_to_bytes(0);
    }
    freed_cached += owner.vision_feature_cache.clear();
    reset_idle_slots(/*reset_program_kv=*/true);
    owner.program->trim_uma_checkpoint_pool(2);
    owner.refresh_slot_kv_uma_accounting();
  } else {
    {
      std::scoped_lock cache_lock(owner.prefix_cache_mutex);
      std::tie(evicted, freed_cached) =
          owner.prefix_cache.trim_unpinned(target_free_bytes, prog_at);
      pinned_after = owner.prefix_cache.pinned_count();
      owner.refresh_prefix_uma_accounting_locked();
    }
    if (owner.blend_cache && owner.blend_cache->enabled() &&
        freed_cached < target_free_bytes) {
      const std::uint64_t blend_now = owner.blend_cache->cached_bytes();
      const std::uint64_t need = target_free_bytes - freed_cached;
      const std::uint64_t target_blend =
          blend_now > need ? (blend_now - need) : 0ULL;
      const std::uint64_t blend_freed =
          owner.blend_cache->trim_to_bytes(target_blend);
      freed_cached += blend_freed;
    }
    if (freed_cached < target_free_bytes) {
      freed_cached += owner.vision_feature_cache.clear();
    }
    if (freed_cached < target_free_bytes &&
        owner.kv_accel_resolution.p1_actkv_enabled) {
      const std::uint64_t page_b =
          std::max<std::uint64_t>(1ULL, owner.kv_per_page_all_layers_bytes);
      for (std::size_t s = 0;
           s < owner.occupied.size() && freed_cached < target_free_bytes; ++s) {
        if (!owner.slot_initialized(s)) {
          continue;
        }
        if (const auto *pool = owner.program_at(s).kv_page_pool();
            pool != nullptr && pool->l1_parked_pages() > 0U) {
          const std::uint64_t rem = target_free_bytes - freed_cached;
          const std::uint32_t max_p = static_cast<std::uint32_t>(
              std::min<std::uint64_t>(pool->l1_parked_pages(),
                                      (rem + page_b - 1ULL) / page_b));
          freed_cached +=
              owner.offload_slot_l1_pages_to_l2(s, max_p, /*wait_nvme=*/false);
        }
      }
    }

    // Shrink unoccupied idle secondary slots before hibernating primary slot 0 KV arena.
    const std::uint64_t pre_hib_alloc = owner.context.context_allocated_bytes();
    const std::uint64_t pre_hib_freed =
        (before_alloc > pre_hib_alloc) ? (before_alloc - pre_hib_alloc) : 0ULL;
    if (std::max(pre_hib_freed, freed_cached) < target_free_bytes) {
      const std::uint64_t need_slots =
          target_free_bytes - std::max(pre_hib_freed, freed_cached);
      const auto slot_rep = owner.shrink_idle_secondary_slots_on_owner(need_slots);
      freed_cached += slot_rep.freed_bytes;
    }
    // Module F.3 Idle KV/UMA Hibernation: when all slots are idle and more UMA
    // must be reclaimed (e.g. UMA pressure or ?hibernate=true), spill remaining
    // leaf/pinned checkpoints to NVMe, reset idle slots, trim pooled GDN slabs,
    // and shrink primary KV & MTP arenas to standby capacity (64 pages) so
    // multi-GB UMA returns cleanly to macOS.
    const std::uint64_t mid_alloc = owner.context.context_allocated_bytes();
    const std::uint64_t mid_freed =
        (before_alloc > mid_alloc) ? (before_alloc - mid_alloc) : 0ULL;
    if (owner.active_occupied_count() == 0U &&
        std::max(mid_freed, freed_cached) < target_free_bytes) {
      {
        std::scoped_lock cache_lock(owner.prefix_cache_mutex);
        auto [extra_evicted, extra_freed] =
            owner.prefix_cache.trim_all_resident(prog_at);
        evicted += extra_evicted;
        freed_cached += extra_freed;
        pinned_after = owner.prefix_cache.pinned_count();
        owner.refresh_prefix_uma_accounting_locked();
      }
      reset_idle_slots(/*reset_program_kv=*/true);
      owner.program->trim_uma_checkpoint_pool(0);
      freed_cached += owner.program->shrink_kv_pool_when_idle(64U);
      if (owner.mtp) {
        freed_cached += owner.mtp->shrink_kv_pool_when_idle(64U);
      }
    } else if (evicted > 0) {
      reset_idle_slots(/*reset_program_kv=*/false);
    }
    owner.refresh_slot_kv_uma_accounting();
  }
  const std::uint64_t after_alloc = owner.context.context_allocated_bytes();
  const std::uint64_t freed_alloc =
      (before_alloc > after_alloc) ? (before_alloc - after_alloc) : 0ULL;
  if (evicted > 0) {
    std::scoped_lock lock(stats_mutex_);
    backend_stats_.prefix_evictions += evicted;
    backend_stats_.prefix_pinned_entries = pinned_after;
  }
  return TrimCacheReport{
      .freed_bytes = std::max<std::uint64_t>(freed_alloc, freed_cached),
      .resident_bytes = after_alloc,
      .evicted_entries = evicted,
  };
}

TrimCacheReport NativeBackend::clear_hot_cache(bool include_pinned) {
  assert_owner();
  if (!ar_program_ || !ar_program_->program) {
    return {};
  }
  auto &owner = *ar_program_;
  const std::uint64_t before_alloc = owner.context.context_allocated_bytes();
  auto prog_at = [&owner](std::size_t s) -> QwenForward & {
    return owner.program_at(s);
  };
  std::uint64_t evicted = 0;
  std::uint64_t freed_cached = 0;
  std::uint64_t pinned_after = 0;
  {
    prefix_detail::PayloadLock cache_lock(
        owner.prefix_payload_mutex, owner.prefix_cache_mutex,
        "clear_hot_cache", 0ULL);
    std::tie(evicted, freed_cached) =
        owner.prefix_cache.clear_hot_entries(include_pinned, prog_at);
    pinned_after = owner.prefix_cache.pinned_count();
    owner.refresh_prefix_uma_accounting_locked();
  }
  if (owner.blend_cache && owner.blend_cache->enabled()) {
    freed_cached += owner.blend_cache->trim_to_bytes(0);
  }
  {
    std::scoped_lock occ_lock(owner.uma_reclaim_mutex);
    for (std::size_t s = 0; s < owner.occupied.size(); ++s) {
      if (owner.occupied[s] || !owner.slot_initialized(s)) {
        continue;
      }
      owner.program_at(s).reset();
      if (s < owner.slot_dflash_prefix.size()) {
        owner.slot_dflash_prefix[s] = {};
      }
      if (s < owner.slot_mtp_post_frontier.size()) {
        owner.slot_mtp_think_frontier[s].clear();
        owner.slot_mtp_post_frontier[s].clear();
      }
      if (s < owner.slot_rolling_think_anchor_ids.size()) {
        owner.slot_rolling_think_anchor_ids[s] = 0ULL;
        owner.slot_rolling_post_ids[s] = 0ULL;
      }
      if (auto *df = owner.draft_at(s)) {
        df->reset();
      }
      if (s == 0U && owner.draft_v2 != nullptr) {
        owner.draft_v2->reset();
      }
      if (auto *mt = owner.mtp_at(s)) {
        mt->reset();
      }
    }
  }
  owner.program->trim_uma_checkpoint_pool(0U);
  owner.refresh_slot_kv_uma_accounting();
  const std::uint64_t after_alloc = owner.context.context_allocated_bytes();
  const std::uint64_t freed_alloc =
      (before_alloc > after_alloc) ? (before_alloc - after_alloc) : 0ULL;
  {
    std::scoped_lock lock(stats_mutex_);
    if (evicted > 0) {
      backend_stats_.prefix_evictions += evicted;
    }
    backend_stats_.prefix_pinned_entries = pinned_after;
  }
  return TrimCacheReport{
      .freed_bytes = std::max<std::uint64_t>(freed_alloc, freed_cached),
      .resident_bytes = after_alloc,
      .evicted_entries = evicted,
  };
}

TrimCacheReport NativeBackend::clear_vision_cache() {
  assert_owner();
  if (!ar_program_) {
    return {};
  }
  const auto [evicted, freed] = ar_program_->vision_feature_cache.clear_with_counts();
  return TrimCacheReport{
      .freed_bytes = freed,
      .resident_bytes = ar_program_->context.context_allocated_bytes(),
      .evicted_entries = evicted,
  };
}

namespace {

void populate_nvme_reap_usage(const NvmeKvTier &tier, KvCacheReapReport &out) {
  const NvmeKvTierStats st = tier.stats();
  out.cold_used_bytes_after = st.used_bytes;
  out.volumes.clear();
  out.volumes.reserve(st.volumes.size());
  std::uint64_t min_oldest = 0ULL;
  for (const auto &v : st.volumes) {
    if (v.oldest_session_unix_ms > 0ULL &&
        (min_oldest == 0ULL || v.oldest_session_unix_ms < min_oldest)) {
      min_oldest = v.oldest_session_unix_ms;
    }
    out.volumes.push_back(KvCacheVolumeUsage{
        .root_dir = v.root_dir,
        .mounted = v.mounted,
        .failure_reason = v.failure_reason,
        .quota_bytes = v.quota_bytes,
        .used_bytes = v.used_bytes,
        .page_used_bytes = v.page_used_bytes,
        .session_used_bytes = v.session_used_bytes,
        .active_sessions = v.active_sessions,
        .oldest_session_unix_ms = v.oldest_session_unix_ms,
    });
  }
  out.oldest_cold_session_unix_ms = min_oldest;
}

} // namespace

KvCacheReapReport
NativeBackend::reap_kv_cache(const KvCacheReapRequest &request) {
  assert_owner();
  KvCacheReapReport report{};
  if (!ar_program_ || !ar_program_->program) {
    return report;
  }
  auto &owner = *ar_program_;
  if (!owner.nvme_tier || !owner.nvme_tier->ready()) {
    return report;
  }

  if (!request.updated_volume_quotas_bytes.empty()) {
    owner.nvme_tier->set_volume_quotas(request.updated_volume_quotas_bytes);
  }

  const std::uint64_t now_ms = request.now_unix_ms_override > 0ULL
                                   ? request.now_unix_ms_override
                                   : prefix_detail::prefix_unix_now_ms();
  std::uint64_t pinned_after = 0ULL;
  {
    prefix_detail::PayloadLock cache_lock(
        owner.prefix_payload_mutex, owner.prefix_cache_mutex, "reap_kv_cache",
        0ULL);
    owner.prefix_cache.drain_completed_archives(&cache_lock);
    if ((request.cold_ttl_seconds > 0ULL ||
         request.target_cold_free_bytes > 0ULL) &&
        (request.now_unix_ms_override > 0ULL ||
         request.target_cold_free_bytes > 0ULL)) {
      {
        prefix_detail::PayloadLock::Unlocked unlocked(&cache_lock,
                                                      "reap_flush_cold");
        owner.prefix_cache.flush_cold_writes();
        owner.nvme_tier->flush();
      }
      owner.prefix_cache.drain_completed_archives(&cache_lock);
    }

    if (request.cold_ttl_seconds > 0ULL) {
      NvmeReapReport ttl_rep;
      {
        prefix_detail::PayloadLock::Unlocked unlocked(&cache_lock,
                                                      "reap_cold_ttl");
        ttl_rep = owner.nvme_tier->expire_cold_sessions(
            request.cold_ttl_seconds, request.include_pinned, now_ms);
      }
      (void)owner.prefix_cache.sync_removed_cold_scoped_keys(
          ttl_rep.removed_scoped_keys);
      report.cold_ttl_deleted_sessions = ttl_rep.evicted_sessions;
      report.cold_ttl_freed_bytes = ttl_rep.freed_bytes;
    }

    if (request.target_cold_free_bytes > 0ULL) {
      NvmeReapReport evict_rep;
      {
        prefix_detail::PayloadLock::Unlocked unlocked(&cache_lock,
                                                      "reap_cold_quota");
        evict_rep = owner.nvme_tier->evict_oldest_sessions_to_free(
            request.target_cold_free_bytes, request.target_volume_index,
            request.include_pinned);
      }
      (void)owner.prefix_cache.sync_removed_cold_scoped_keys(
          evict_rep.removed_scoped_keys);
      report.cold_quota_evicted_sessions = evict_rep.evicted_sessions;
      report.cold_quota_freed_bytes = evict_rep.freed_bytes;
    }

    pinned_after = owner.prefix_cache.pinned_count();
    if (request.hot_idle_demote_seconds > 0ULL) {
      auto prog_at = [&owner](std::size_t s) -> QwenForward & {
        return owner.program_at(s);
      };
      const auto idle_rep = owner.prefix_cache.demote_idle_hot_entries(
          request.hot_idle_demote_seconds, request.include_pinned, now_ms,
          request.max_demote_entries, request.max_demote_bytes, prog_at,
          &cache_lock);
      pinned_after = owner.prefix_cache.pinned_count();
      owner.refresh_prefix_uma_accounting_locked();
      report.hot_demoted_entries = idle_rep.demoted_entries;
      report.hot_demoted_uma_bytes = idle_rep.freed_uma_bytes;
      report.hot_dedup_dropped_entries = idle_rep.dedup_dropped_entries;
    }
  }

  if (report.hot_demoted_entries > 0ULL ||
      report.hot_dedup_dropped_entries > 0ULL) {
    {
      std::scoped_lock lock(stats_mutex_);
      backend_stats_.prefix_pinned_entries = pinned_after;
    }
    if (owner.active_occupied_count() == 0U &&
        report.hot_demoted_uma_bytes > 0ULL) {
      owner.program->trim_uma_checkpoint_pool(2);
      owner.refresh_slot_kv_uma_accounting();
    }
  }

  if (request.now_unix_ms_override > 0ULL && report.hot_demoted_entries > 0ULL) {
    owner.prefix_cache.flush_cold_writes();
    {
      prefix_detail::PayloadLock drain_lock(
          owner.prefix_payload_mutex, owner.prefix_cache_mutex, "reap_drain",
          0ULL);
      owner.prefix_cache.drain_completed_archives(&drain_lock);
    }
    owner.nvme_tier->flush();
  }

  populate_nvme_reap_usage(*owner.nvme_tier, report);
  return report;
}

KvCacheReapReport NativeBackend::clear_cold_cache(bool include_pinned) {
  assert_owner();
  KvCacheReapReport report{};
  if (!ar_program_ || !ar_program_->program || !ar_program_->nvme_tier ||
      !ar_program_->nvme_tier->ready()) {
    return report;
  }
  auto &owner = *ar_program_;
  NvmeReapReport rep{};
  {
    prefix_detail::PayloadLock cache_lock(
        owner.prefix_payload_mutex, owner.prefix_cache_mutex,
        "clear_cold_cache", 0ULL);
    {
      prefix_detail::PayloadLock::Unlocked unlocked(&cache_lock,
                                                    "clear_cold_flush");
      owner.prefix_cache.flush_cold_writes();
      owner.nvme_tier->flush();
    }
    owner.prefix_cache.drain_completed_archives(&cache_lock);
    {
      prefix_detail::PayloadLock::Unlocked unlocked(&cache_lock,
                                                    "clear_cold_sessions");
      rep = owner.nvme_tier->clear_all_sessions(include_pinned);
    }
    if (include_pinned) {
      (void)owner.prefix_cache.clear_cold_sessions_only(&cache_lock);
    } else {
      (void)owner.prefix_cache.sync_removed_cold_scoped_keys(
          rep.removed_scoped_keys);
    }
  }
  report.cold_quota_evicted_sessions = rep.evicted_sessions;
  report.cold_quota_freed_bytes = rep.freed_bytes;
  populate_nvme_reap_usage(*owner.nvme_tier, report);
  return report;
}

void NativeBackend::set_scheduler_hint(const SchedulerHint &hint) {
  if (ar_program_) {
    {
      std::scoped_lock lock(ar_program_->scheduler_hint_mutex);
      ar_program_->last_scheduler_hint = hint;
    }
    ar_program_->external_gpu_contended.store(
        hint.gpu_contended || hint.active_models > 1U,
        std::memory_order_release);
  }
}

void NativeBackend::set_slot_ready_callback(std::function<void()> cb) {
  if (ar_program_) {
    std::scoped_lock lk(ar_program_->slot_builder_mutex);
    ar_program_->slot_ready_cb = std::move(cb);
  }
}

std::size_t NativeBackend::ready_slot_capacity() const {
  return ar_program_ ? ar_program_->ready_slot_capacity() : 1U;
}

std::size_t NativeBackend::commit_staged_slots_on_owner() {
  assert_owner();
  return ar_program_ ? ar_program_->commit_staged_slots_on_owner() : 0U;
}

void NativeBackend::request_slot_expansion(std::size_t desired_total_slots) {
  assert_owner();
  if (ar_program_) {
    ar_program_->request_slot_expansion(desired_total_slots);
  }
}

SlotControlReport NativeBackend::shrink_idle_secondary_slots(
    std::uint64_t target_free_bytes) {
  assert_owner();
  return ar_program_
             ? ar_program_->shrink_idle_secondary_slots_on_owner(
                   target_free_bytes)
             : SlotControlReport{};
}

SlotControlReport NativeBackend::expand_slots_to_budget(
    std::size_t target_slots) {
  assert_owner();
  return ar_program_ ? ar_program_->expand_slots_to_budget_on_owner(target_slots)
                     : SlotControlReport{};
}

std::optional<std::chrono::milliseconds>
NativeBackend::idle_maintenance_timeout() const {
  if (!ar_program_ || !ar_program_->program) {
    return std::nullopt;
  }
  const auto &owner = *ar_program_;
  if (!is_q4_s10_stage7b_model(owner.config)) {
    return std::nullopt;
  }
  const std::uint64_t timeout_ms = q4_s10_idle_scratch_release_ms();
  if (timeout_ms == 0ULL || !owner.idle_scratch_armed_ ||
      owner.active_occupied_count() > 0U || owner.any_slot_building()) {
    return std::nullopt;
  }
  const auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - owner.last_idle_since_)
          .count();
  if (elapsed_ms >= static_cast<std::int64_t>(timeout_ms)) {
    return std::chrono::milliseconds(0);
  }
  return std::chrono::milliseconds(
      static_cast<std::int64_t>(timeout_ms) - std::max<std::int64_t>(0, elapsed_ms));
}

void NativeBackend::on_idle_timeout() {
  assert_owner();
  if (!ar_program_ || !ar_program_->program) {
    return;
  }
  auto &owner = *ar_program_;
  if (!is_q4_s10_stage7b_model(owner.config) ||
      q4_s10_idle_scratch_release_ms() == 0ULL ||
      !owner.idle_scratch_armed_ || owner.active_occupied_count() > 0U ||
      owner.any_slot_building()) {
    return;
  }
  const auto slot_rep = owner.shrink_idle_secondary_slots_on_owner(0ULL);
  const std::uint64_t scratch_freed = owner.program->release_idle_scratch(
      /*also_hibernate_empty_kv=*/true, /*standby_kv_pages=*/64U);
  owner.refresh_live_rigid_uma_bytes();
  owner.recompute_effective_uma_gauges();
  owner.refresh_slot_kv_uma_accounting();
  if (scratch_freed > 0ULL && owner.uma_arbiter != nullptr) {
    owner.uma_arbiter->record_memory_release(scratch_freed);
  }
  owner.idle_scratch_armed_ = false;
  (void)slot_rep;
}

bool NativeBackend::reload_lora(const std::string &lora_adapter,
                                const std::string &lora_mode,
                                std::string *error) {
  assert_owner();
  const std::string effective_mode =
      lora_mode.empty() ? std::string("merge") : lora_mode;
  if (effective_mode != "merge" && effective_mode != "bypass") {
    if (error != nullptr) {
      *error = "lora_mode must be merge or bypass";
    }
    return false;
  }
  if (!ar_program_ || !ar_program_->program) {
    if (error != nullptr) {
      *error = "native backend is not loaded";
    }
    return false;
  }
  if ((!ar_program_->lora_adapter_path.empty() &&
       ar_program_->lora_mode_active == "merge") ||
      (!lora_adapter.empty() && effective_mode == "merge")) {
    if (error != nullptr) {
      *error = "merge mode requires full backend reload";
    }
    return false;
  }
  if (ar_program_->active_occupied_count() != 0U) {
    if (error != nullptr) {
      *error = "cannot hot-swap LoRA while inference slots are active";
    }
    return false;
  }

  try {
    auto &owner = *ar_program_;
    std::shared_ptr<QwenBypassLoraRuntime> new_bypass;
    if (!lora_adapter.empty()) {
      LoadedLoraAdapter loaded = load_lora_adapter_for_qwen(
          lora_adapter, owner.config, owner.lm_head_tied);
      align_lora_adapter_to_artifact(loaded, owner.artifact_file_path,
                                     owner.artifact_summary, owner.config);
      if (owner.shared_head_enabled) {
        for (const auto &u : loaded.updates) {
          if (u.target.is_global && u.target.role == "lm_head") {
            throw std::invalid_argument(
                "batch_projection_prototype=on does not support lm_head LoRA "
                "adaptation");
          }
        }
      }
      const std::uint64_t new_lora_est =
          detail::lora_rt::estimate_lora_gpu_bytes(
              loaded, "bypass", owner.primary_ws_rows,
              std::uint32_t(owner.occupied.size()));
      const std::uint64_t rec_ws =
          owner.context.capabilities().recommended_working_set_bytes;
      const std::uint64_t ws_limit =
          owner.effective_ws_limit_bytes > 0
              ? std::min<std::uint64_t>(rec_ws, owner.effective_ws_limit_bytes)
              : rec_ws;
      const std::uint64_t cur_alloc = owner.context.current_allocated_bytes();
      const std::uint64_t base_alloc =
          cur_alloc > owner.lora_buffer_bytes
              ? (cur_alloc - owner.lora_buffer_bytes)
              : 0ULL;
      if (base_alloc + new_lora_est > ws_limit) {
        throw std::runtime_error(
            "LoRA bypass hot-swap exceeds Metal memory budget: required=" +
            std::to_string(base_alloc + new_lora_est) +
            " available=" + std::to_string(ws_limit));
      }
      new_bypass = detail::lora_rt::build_bypass_lora_runtime(
          owner.context, owner.weights, owner.layers, loaded);
    }

    const std::uint64_t prev_lora_bytes = owner.lora_buffer_bytes;
    {
      std::scoped_lock cache_lock(owner.prefix_cache_mutex);
      owner.prefix_cache.clear_all([&](std::size_t s) -> QwenForward & {
        return owner.program_at(s);
      });
      owner.refresh_prefix_uma_accounting_locked();
    }
    owner.execution_fields.erase("lora");
    owner.execution_fields.erase("lora_mode");
    if (new_bypass != nullptr) {
      owner.execution_fields.emplace("lora", new_bypass->fingerprint);
      owner.execution_fields.emplace("lora_mode", "bypass");
    }
    owner.execution_identity =
        execution_identity_digest(owner.execution_fields);

    for (std::size_t s = 0; s < owner.occupied.size(); ++s) {
      if (!owner.slot_initialized(s)) {
        continue;
      }
      owner.program_at(s).set_bypass_lora(new_bypass, owner.execution_identity);
      owner.spec_controller.reset_slot(s);
      if (auto *dr = owner.draft_at(s)) {
        dr->reset();
        sync_draft_target_ring(*dr, owner.program_at(s).feature_ring_rows());
      }
      if (s == 0U && owner.draft_v2 != nullptr) {
        owner.draft_v2->reset();
        sync_draft_target_ring(*owner.draft_v2,
                               owner.program_at(0U).feature_ring_rows());
      }
      if (auto *mt = owner.mtp_at(s)) {
        mt->reset();
      }
      if (s < owner.slot_mtp_post_frontier.size()) {
        owner.slot_mtp_think_frontier[s].clear();
        owner.slot_mtp_post_frontier[s].clear();
      }
      if (auto *mc = owner.mtp_controller_at(s)) {
        mc->on_new_request();
      }
    }

    std::uint64_t scratch_sum = 0;
    if (new_bypass != nullptr) {
      for (std::size_t s = 0; s < owner.occupied.size(); ++s) {
        if (!owner.slot_initialized(s)) {
          continue;
        }
        scratch_sum += owner.program_at(s).lora_scratch_bytes();
      }
    }
    owner.bypass_lora = new_bypass;
    owner.lora_adapter_path = lora_adapter;
    owner.lora_mode_active =
        lora_adapter.empty() ? std::string{} : std::string("bypass");
    owner.lora_buffer_bytes =
        new_bypass != nullptr ? (new_bypass->weight_buffer_bytes + scratch_sum)
                              : 0ULL;
    owner.lora_adapted_layers =
        new_bypass != nullptr ? new_bypass->adapted_layers : 0U;
    owner.rigid_model_and_workspace_bytes =
        (owner.rigid_model_and_workspace_bytes > prev_lora_bytes
             ? (owner.rigid_model_and_workspace_bytes - prev_lora_bytes)
             : 0ULL) +
        owner.lora_buffer_bytes;
    if (owner.uma_gauges) {
      owner.uma_gauges->rigid_bytes.store(owner.rigid_model_and_workspace_bytes,
                                          std::memory_order_relaxed);
    }
    owner.refresh_slot_kv_uma_accounting(/*notify_arbiter=*/true);

    options_.lora_adapter = lora_adapter;
    options_.lora_mode =
        lora_adapter.empty() ? std::string("merge") : std::string("bypass");
    {
      std::scoped_lock lock(stats_mutex_);
      backend_stats_.execution_identity_id = owner.execution_identity;
      backend_stats_.prefix_pinned_entries = 0;
      backend_stats_.lora_adapter = owner.lora_adapter_path;
      backend_stats_.lora_mode = owner.lora_mode_active;
      backend_stats_.lora_buffer_bytes = owner.lora_buffer_bytes;
      backend_stats_.lora_adapted_layers = owner.lora_adapted_layers;
    }
    return true;
  } catch (const std::exception &ex) {
    if (error != nullptr) {
      *error = ex.what();
    }
    return false;
  }
}

} // namespace omlx::m5::detail
