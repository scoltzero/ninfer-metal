#pragma once

#include "forward_plan.h"
#include "nax_common.h"

#include <cstdlib>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace omlx::m5::detail::forward {

inline constexpr U32 kGdnChunkNaxSize = 64U;
inline constexpr U32 kGdnChunkNaxCtrlStrideBytes = 33536U;
inline constexpr U32 kGdnChunkNaxCtrlStrideFloats = 8384U;
inline constexpr U32 kGdnChunkNaxDefaultMinTokens = 64U;

// Opt-in IEEE FP16 (`half`) GDN recurrent state storage (`OMLX_M5_GDN_STATE_DTYPE=fp16`).
// Default is `fp32` until 32K long-context promotion gate passes; BF16 is strictly banned.
[[nodiscard]] inline bool gdn_state_fp16_enabled() noexcept {
  if (const char *env = std::getenv("OMLX_M5_GDN_STATE_DTYPE")) {
    const std::string_view sv(env);
    return sv == "fp16" || sv == "FP16" || sv == "f16" || sv == "F16" ||
           sv == "half" || sv == "HALF";
  }
  return false;
}

[[nodiscard]] inline bool gdn_state_is_fp16(Ref state0, U32 gv,
                                            U32 key_dim) noexcept {
  return state0.buffer != nullptr && gv > 0U && key_dim > 0U &&
         state0.bytes == U64(gv) * U64(key_dim) * 2ULL;
}

[[nodiscard]] inline bool gdn_tb8_enabled() noexcept {
  if (const char *disable = std::getenv("OMLX_M5_DISABLE_GDN_TB8");
      disable && std::string_view(disable) == "1") {
    return false;
  }
  return true;
}

[[nodiscard]] inline bool gdn_chunk_nax_enabled() noexcept {
  if (const char *disable = std::getenv("OMLX_M5_DISABLE_GDN_CHUNK_NAX");
      disable && std::string_view(disable) == "1") {
    return false;
  }
  return true;
}

[[nodiscard]] inline bool gdn_chunk_nax_forced_by_env() noexcept {
  if (const char *force = std::getenv("OMLX_M5_FORCE_GDN_CHUNK_NAX");
      force && std::string_view(force) == "1") {
    return true;
  }
  return false;
}

[[nodiscard]] inline U32 gdn_chunk_nax_min_tokens() noexcept {
  if (const char *env = std::getenv("OMLX_M5_GDN_CHUNK_MIN_T")) {
    const unsigned long parsed = std::strtoul(env, nullptr, 10);
    if (parsed >= 1UL && parsed <= 4096UL) {
      return static_cast<U32>(parsed);
    }
  }
  return kGdnChunkNaxDefaultMinTokens;
}

// WP3.3 / WP-2 Adaptive Zero-Straggler GDN Stage 2 Scheduler (all 8 M5 SKUs: 8c..80c):
//   - `OMLX_M5_FAKE_GPU_CORES=<N>`: overrides `gpu_cores` for deterministic testing.
//   - `OMLX_M5_GDN_STAGE2_SLICE=16|16x8|16x10|32|32x4|32x5|64`: explicit slice override.
//   - `OMLX_M5_GDN_STAGE2_PERSISTENT=1`: caps `launch_tgs` to resident slots
//     (`gpu_cores * (use_dv16 ? 3 : 2)`) for persistent strided queue execution;
//     default launches `total_tasks` TGs directly (0 tail stragglers across M5 Base
//     8c/10c, Pro 16c/20c, Max 32c/40c, and Ultra 64c/80c; single-wave 384<=400 on 80c 27B).
struct GdnStage2Schedule {
  const char *kernel_conv = "omlx_m5_gdn_chunk_recurrence_conv_dv32_flex_c64";
  const char *kernel_noconv = "omlx_m5_gdn_chunk_recurrence_dv32_flex_c64";
  U32 slices_per_head = 4U; // K_dv (4, 5, 8, 10; or 2 for legacy dv64 override)
  U32 total_tasks = 0U;     // value_heads * slices_per_head
  U32 launch_tgs = 0U;      // grid.x threadgroups (1D flex) or value_heads (legacy dv64)
  bool use_dv16 = false;
  bool use_legacy_dv64 = false;
};

[[nodiscard]] inline U32
gdn_effective_gpu_cores(U32 detected_gpu_cores) noexcept {
  if (const char *env = std::getenv("OMLX_M5_FAKE_GPU_CORES")) {
    const unsigned long parsed = std::strtoul(env, nullptr, 10);
    if (parsed >= 1UL && parsed <= 512UL) {
      return static_cast<U32>(parsed);
    }
  }
  return detected_gpu_cores > 0U ? detected_gpu_cores : 80U;
}

// Adaptive zero-spill `dv16_flex_c64` schedule (`10.00 KiB` SRAM, `0 B` spills,
// up to 5 resident TGs/core = `cores * 5` slots) across all 8 official M5 SKUs:
//   - M5 Ultra 80c: Hv=48 -> K_dv=8  (384 <= 400, 1.00 wave);
//                   Hv=32 -> K_dv=10 (320 = 4*80, 1.00 exact wave)
//   - M5 Ultra 64c: Hv=48 -> K_dv=8  (384 = 6*64);  Hv=32 -> K_dv=8  (256 = 4*64)
//   - M5 Max   40c: Hv=48 -> K_dv=10 (480 = 12*40); Hv=32 -> K_dv=10 (320 = 8*40)
//   - M5 Max   32c: Hv=48 -> K_dv=8  (384 = 12*32); Hv=32 -> K_dv=8  (256 = 8*32)
//   - M5 Pro   20c: Hv=48 -> K_dv=10 (480 = 24*20); Hv=32 -> K_dv=10 (320 = 16*20)
//   - M5 Pro   16c: Hv=48 -> K_dv=8  (384 = 24*16); Hv=32 -> K_dv=8  (256 = 16*16)
//   - M5 Base  10c: Hv=48 -> K_dv=10 (480 = 48*10); Hv=32 -> K_dv=10 (320 = 32*10)
//   - M5 Base   8c: Hv=48 -> K_dv=8  (384 = 48*8);  Hv=32 -> K_dv=8  (256 = 32*8)
// (`dv32_flex` K_dv=4/5 and `dv16` K_dv=8/10 remain selectable via OMLX_M5_GDN_STAGE2_SLICE.)
[[nodiscard]] inline GdnStage2Schedule
select_gdn_stage2_schedule(U32 value_heads, U32 gpu_cores = 80U,
                           U32 value_dim = 128U,
                           bool qwen4_round_conv = false,
                           bool state_fp16 = false,
                           bool qwen4_hilo = false) noexcept {
  const U32 cores = gdn_effective_gpu_cores(gpu_cores);
  GdnStage2Schedule sched{};

  const char *disable_hilo_env =
      std::getenv("OMLX_M5_DISABLE_GDN_QWEN4_HILO");
  const bool disable_qwen4_hilo =
      disable_hilo_env != nullptr && std::string_view(disable_hilo_env) == "1";
  // [MODEL:Qwen4-35B-A3B] Gate dual-BF16 HiLo chunked GDN recurrence strictly on Qwen4 L2/round_conv flags
  const bool use_qwen4_hilo =
      (qwen4_round_conv || qwen4_hilo) && !state_fp16 && value_dim == 128U &&
      value_heads > 0U && !disable_qwen4_hilo;

  bool forced = false;
  if (const char *env = std::getenv("OMLX_M5_GDN_STAGE2_SLICE")) {
    const std::string_view sv(env);
    if (use_qwen4_hilo) {
      if (sv == "16x10" || sv == "32x5") {
        sched.use_dv16 = true;
        sched.slices_per_head = 10U;
        forced = true;
      } else if (sv == "16" || sv == "16x8" || sv == "32" || sv == "32x4" ||
                 sv == "64") {
        sched.use_dv16 = true;
        sched.slices_per_head = 8U;
        forced = true;
      }
    } else if (sv == "64") {
      sched.kernel_conv =
          state_fp16
              ? (qwen4_round_conv
                     ? "omlx_m5_qwen4_gdn_chunk_recurrence_conv_dv64_c64_f16state"
                     : "omlx_m5_gdn_chunk_recurrence_conv_dv64_c64_f16state")
              : (qwen4_round_conv
                     ? "omlx_m5_qwen4_gdn_chunk_recurrence_conv_dv64_c64"
                     : "omlx_m5_gdn_chunk_recurrence_conv_dv64_c64");
      sched.kernel_noconv =
          state_fp16 ? "omlx_m5_gdn_chunk_recurrence_dv64_c64_f16state"
                     : "omlx_m5_gdn_chunk_recurrence_dv64_c64";
      sched.slices_per_head = 2U;
      sched.total_tasks = value_heads * 2U;
      sched.launch_tgs = value_heads;
      sched.use_dv16 = false;
      sched.use_legacy_dv64 = true;
      return sched;
    } else if (sv == "16" || sv == "16x8") {
      sched.use_dv16 = true;
      sched.slices_per_head = 8U;
      forced = true;
    } else if (sv == "16x10") {
      sched.use_dv16 = true;
      sched.slices_per_head = 10U;
      forced = true;
    } else if (sv == "32" || sv == "32x4") {
      sched.use_dv16 = false;
      sched.slices_per_head = 4U;
      forced = true;
    } else if (sv == "32x5") {
      sched.use_dv16 = false;
      sched.slices_per_head = 5U;
      forced = true;
    }
  }

  if (!forced) {
    if (value_dim == 128U && value_heads > 0U) {
      sched.use_dv16 = true;
      const U32 slots_5x = cores * 5U;
      const U32 tasks8 = value_heads * 8U;
      const U32 tasks10 = value_heads * 10U;
      if (use_qwen4_hilo && value_heads == 32U) {
        // [MODEL:Qwen4-35B-A3B] Exact dv=16 slicing (K_dv=8, 256 tasks) beats
        // uneven K_dv=10 (13/12 split, +25% redundant Q/K/ctrl loads) across
        // all Apple10 SKUs (80c/64c/40c/20c).
        sched.slices_per_head = 8U;
      } else if (tasks8 <= slots_5x) {
        // Single-wave priority (preserves 100% identical behavior on 64c & 80c Ultra):
        if ((tasks8 % cores) == 0U) {
          sched.slices_per_head = 8U;
        } else if (tasks10 <= slots_5x && (tasks10 % cores) == 0U) {
          sched.slices_per_head = 10U;
        } else {
          sched.slices_per_head = 8U;
        }
      } else {
        // Multi-wave regime (Base 8c/10c, Pro 16c/20c, Max 32c/40c, Ultra 64c 27B):
        // prioritize exact divisibility by `cores` for zero tail stragglers.
        if ((tasks8 % cores) == 0U) {
          sched.slices_per_head = 8U;
        } else if ((tasks10 % cores) == 0U) {
          sched.slices_per_head = 10U;
        } else {
          const U32 waves8 = (tasks8 + slots_5x - 1U) / slots_5x;
          const U32 waves10 = (tasks10 + slots_5x - 1U) / slots_5x;
          const U32 waste8 = cores - (tasks8 % cores);
          const U32 waste10 = cores - (tasks10 % cores);
          sched.slices_per_head =
              (waves10 <= waves8 && waste10 < waste8) ? 10U : 8U;
        }
      }
    } else {
      sched.use_dv16 = false;
      sched.slices_per_head = 4U;
    }
  }

  if (state_fp16) {
    sched.kernel_conv =
        sched.use_dv16
            ? (qwen4_round_conv
                   ? "omlx_m5_qwen4_gdn_chunk_recurrence_conv_dv16_flex_c64_f16state"
                   : "omlx_m5_gdn_chunk_recurrence_conv_dv16_flex_c64_f16state")
            : (qwen4_round_conv
                   ? "omlx_m5_qwen4_gdn_chunk_recurrence_conv_dv32_flex_c64_f16state"
                   : "omlx_m5_gdn_chunk_recurrence_conv_dv32_flex_c64_f16state");
    sched.kernel_noconv =
        sched.use_dv16 ? "omlx_m5_gdn_chunk_recurrence_dv16_flex_c64_f16state"
                       : "omlx_m5_gdn_chunk_recurrence_dv32_flex_c64_f16state";
  } else {
    sched.kernel_conv =
        sched.use_dv16
            ? (qwen4_round_conv
                   ? "omlx_m5_qwen4_gdn_chunk_recurrence_conv_dv16_flex_c64"
                   : "omlx_m5_gdn_chunk_recurrence_conv_dv16_flex_c64")
            : (qwen4_round_conv
                   ? "omlx_m5_qwen4_gdn_chunk_recurrence_conv_dv32_flex_c64"
                   : "omlx_m5_gdn_chunk_recurrence_conv_dv32_flex_c64");
    sched.kernel_noconv =
        sched.use_dv16
            ? (use_qwen4_hilo ? "omlx_m5_qwen4_gdn_chunk_recurrence_dv16_flex_c64"
                              : "omlx_m5_gdn_chunk_recurrence_dv16_flex_c64")
            : "omlx_m5_gdn_chunk_recurrence_dv32_flex_c64";
  }
  sched.total_tasks = value_heads * sched.slices_per_head;
  sched.launch_tgs = sched.total_tasks;
  if (const char *pers = std::getenv("OMLX_M5_GDN_STAGE2_PERSISTENT");
      pers && std::string_view(pers) == "1") {
    const U32 resident_cap = cores * (sched.use_dv16 ? 3U : 2U);
    if (resident_cap > 0U && sched.launch_tgs > resident_cap) {
      sched.launch_tgs = resident_cap;
    }
  }
  return sched;
}

[[nodiscard]] inline bool gdn_stage2_use_dv64(U32 value_heads,
                                              U32 gpu_cores = 80U) noexcept {
  return select_gdn_stage2_schedule(value_heads, gpu_cores).use_legacy_dv64;
}

[[nodiscard]] inline std::vector<std::byte>
make_gdn_flex_params(const std::vector<std::byte> &base_params, U32 k_dv,
                     U32 total_tasks) {
  std::vector<std::byte> out = base_params;
  const U32 zero_w = 0U;
  auto push_u32 = [&](U32 v) {
    const auto *p = reinterpret_cast<const std::byte *>(&v);
    out.insert(out.end(), p, p + sizeof(U32));
  };
  if (out.size() == 8U * sizeof(U32)) {
    push_u32(zero_w); // mp placeholder -> 9 words
  }
  push_u32(k_dv);
  push_u32(total_tasks);
  push_u32(zero_w);
  return out;
}

struct GdnChunkWorkspaceLayout {
  U64 qk_bytes = 0;
  U64 ctrl_bytes = 0;
  U64 total_bytes = 0;
  U32 max_chunks = 0;
};

[[nodiscard]] inline GdnChunkWorkspaceLayout
gdn_chunk_nax_workspace_layout(U32 max_rows, U32 key_heads, U32 value_heads) {
  const U32 max_chunks = (max_rows + kGdnChunkNaxSize - 1U) / kGdnChunkNaxSize;
  const U64 qk_bytes = mul(mul(U64(max_chunks), U64(key_heads)),
                           2ULL * U64(kGdnChunkNaxSize) * 128ULL * 2ULL);
  const U64 ctrl_bytes = mul(mul(U64(max_chunks), U64(value_heads)),
                             U64(kGdnChunkNaxCtrlStrideBytes));
  if (ctrl_bytes > std::numeric_limits<U64>::max() - qk_bytes) {
    throw std::overflow_error("GDN chunk NAX workspace size overflow");
  }
  return {.qk_bytes = qk_bytes,
          .ctrl_bytes = ctrl_bytes,
          .total_bytes = qk_bytes + ctrl_bytes,
          .max_chunks = max_chunks};
}

[[nodiscard]] inline bool gdn_chunk_nax_runtime_eligible(
    const MetalContext &ctx, const std::filesystem::path &libs, U32 key_heads,
    U32 value_heads, U32 key_dim, U32 value_dim) {
  if (!gdn_chunk_nax_enabled()) {
    return false;
  }
  if (key_dim != 128U || value_dim != 128U || key_heads == 0U ||
      value_heads < key_heads || (value_heads % key_heads) != 0U) {
    return false;
  }
  if (nax_apple10_eligible(ctx, libs, "omlx_m5_gdn_chunk_nax.metallib",
                           "OMLX_M5_DISABLE_GDN_CHUNK_NAX")) {
    return true;
  }
  if (gdn_chunk_nax_forced_by_env()) {
    const auto &p = ctx.capabilities().profile.probe;
    return p.runtime_os_major >= 27 && p.metal4_compiler && p.tensor_api &&
           std::filesystem::is_regular_file(libs /
                                            "omlx_m5_gdn_chunk_nax.metallib");
  }
  return false;
}

// Emits GDN causal depthwise conv1d + SiLU:
// - T >= 4 and (conv_width % 4) == 0: coalesced bfloat4 x 8-token sliding-window
//   `omlx_m5_[qwen4_]gdn_conv_silu_vec4_t8` (0 B TG SRAM, 0 ULP bit-identical)
//   followed by `omlx_m5_gdn_commit_history`.
// - T >= 4 (unaligned conv_width): `omlx_m5_gdn_conv_silu_2d` + `commit_history`
//   (or `omlx_m5_qwen4_gdn_conv_silu` when `qwen4_round_conv` is true).
// - T == 1 and (conv_width % 4) == 0: `omlx_m5_[qwen4_]gdn_conv_silu_vec4_t1`.
// - Otherwise: single-dispatch `omlx_m5_[qwen4_]gdn_conv_silu`.
inline void emit_gdn_conv_silu(Encoder &e, U32 capacity, U32 conv_width,
                               Ref qkv, Ref conv_weight, Ref history,
                               Ref convolved,
                               const std::vector<std::byte> &params,
                               bool dynamic_tokens = true,
                               bool qwen4_round_conv = false) {
  const std::optional<U32> tok_word =
      dynamic_tokens ? std::optional<U32>{6U} : std::optional<U32>{};
  if (capacity >= 4U) {
    if ((conv_width % 4U) == 0U) {
      auto &conv_vec = e.emit(
          "gdn_layer",
          qwen4_round_conv ? "omlx_m5_qwen4_gdn_conv_silu_vec4_t8"
                           : "omlx_m5_gdn_conv_silu_vec4_t8",
          {.width = conv_width / 4U, .height = (capacity + 7U) / 8U},
          {.width = 64U, .height = 2U}, {qkv, conv_weight, history, convolved});
      e.dynamic(conv_vec, 4, params, tok_word);
    } else if (qwen4_round_conv) {
      auto &conv1d = e.emit("gdn_layer", "omlx_m5_qwen4_gdn_conv_silu",
                            {.width = conv_width}, {.width = 128},
                            {qkv, conv_weight, history, convolved});
      e.dynamic(conv1d, 4, params, tok_word);
      return;
    } else {
      auto &conv2d = e.emit("gdn_layer", "omlx_m5_gdn_conv_silu_2d",
                            {.width = conv_width, .height = capacity},
                            {.width = 64, .height = 4},
                            {qkv, conv_weight, history, convolved});
      e.dynamic(conv2d, 4, params, tok_word);
    }
    auto &commit_hist =
        e.emit("gdn_layer", "omlx_m5_gdn_commit_history", {.width = conv_width},
               {.width = 256}, {history, qkv});
    e.dynamic(commit_hist, 2, params, tok_word);
  } else if (capacity == 1U && (conv_width % 4U) == 0U) {
    auto &conv_t1 = e.emit(
        "gdn_layer",
        qwen4_round_conv ? "omlx_m5_qwen4_gdn_conv_silu_vec4_t1"
                         : "omlx_m5_gdn_conv_silu_vec4_t1",
        {.width = conv_width / 4U}, {.width = 64U},
        {qkv, conv_weight, history, convolved});
    e.dynamic(conv_t1, 4, params, tok_word);
  } else {
    auto &conv1d = e.emit(
        "gdn_layer",
        qwen4_round_conv ? "omlx_m5_qwen4_gdn_conv_silu"
                         : "omlx_m5_gdn_conv_silu",
        {.width = conv_width}, {.width = 256},
        {qkv, conv_weight, history, convolved});
    e.dynamic(conv1d, 4, params, tok_word);
  }
}

// Emits speculative verify GDN recurrence without mutating `state0` (reads
// `state0` as `device const float*`, eliminating 151 MiB/slot `.scratch` and
// 453 MiB/round copy+writeback traffic). Uses 4-value-row-per-SG fast path
// when `key_dim == 128 && (value_dim % 4) == 0` (0 ULP identical).
inline void emit_gdn_recurrent_verify(
    Encoder &e, U32 gv, U32 key_dim, U32 value_dim, Ref convolved, Ref a, Ref b,
    Ref a_log, Ref dt_bias, Ref state0, Ref recurrent, Ref replay_keys,
    Ref replay_decays, Ref replay_deltas,
    const std::vector<std::byte> &params, bool qwen4_l2 = false,
    bool state_fp16 = false) {
  const bool use_f16_state = state_fp16 || gdn_state_is_fp16(state0, gv, key_dim);
  if (key_dim == 128U && (value_dim % 4U) == 0U && (gv % 4U) == 0U) {
    const char *fn =
        use_f16_state
            ? (qwen4_l2 ? "omlx_m5_qwen4_gdn_recurrent_record_4row_f16state"
                        : "omlx_m5_gdn_recurrent_record_4row_f16state")
            : (qwen4_l2 ? "omlx_m5_qwen4_gdn_recurrent_record_4row"
                        : "omlx_m5_gdn_recurrent_record_4row");
    auto &rec = e.emit(
        "gdn_layer", fn,
        {.width = 32, .height = gv / 4U}, {.width = 32},
        {convolved, a, b, a_log, dt_bias, state0, recurrent, replay_keys,
         replay_decays, replay_deltas});
    e.dynamic(rec, 10, params, 6);
  } else {
    const char *fn =
        use_f16_state
            ? (qwen4_l2 ? "omlx_m5_qwen4_gdn_recurrent_record_f16state"
                        : "omlx_m5_gdn_recurrent_record_f16state")
            : (qwen4_l2 ? "omlx_m5_qwen4_gdn_recurrent_record"
                        : "omlx_m5_gdn_recurrent_record");
    auto &rec = e.emit(
        "gdn_layer", fn,
        {.width = 32, .height = gv}, {.width = 32},
        {convolved, a, b, a_log, dt_bias, state0, recurrent, replay_keys,
         replay_decays, replay_deltas});
    e.dynamic(rec, 10, params, 6);
  }
}

#define OMLX_M5_HAS_GDN_VERIFY_T8_MEGA 1

[[nodiscard]] inline bool gdn_verify_mega_enabled() noexcept {
  if (const char *disable = std::getenv("OMLX_M5_DISABLE_GDN_VERIFY_MEGA");
      disable && std::string_view(disable) == "1") {
    return false;
  }
  return true;
}

[[nodiscard]] inline U32 gdn_verify_mega_slices(U32 gpu_cores = 80U) noexcept {
  if (const char *env = std::getenv("OMLX_M5_GDN_VERIFY_SLICES")) {
    const int v = std::atoi(env);
    if (v == 4 || v == 8 || v == 16) {
      return U32(v);
    }
  }
  return (gpu_cores >= 64U) ? 8U : 4U;
}

[[nodiscard]] inline U64
gdn_verify_mega_rec_scratch_bytes(U32 value_heads) noexcept {
  return std::max<U64>(98304ULL, U64(value_heads) * 2048ULL);
}

[[nodiscard]] inline U64
gdn_verify_mega_done_buf_bytes(U32 value_heads, U32 key_heads = 0U) noexcept {
  return std::max<U64>(8192ULL, (U64(value_heads) + U64(key_heads)) * 128ULL);
}

[[nodiscard]] inline std::string
gdn_verify_t8_mega_kernel_name(U32 slices, bool qwen4_l2, bool sigmoid_gate,
                               bool out_f16, bool state_fp16) {
  std::string fn =
      qwen4_l2 ? "omlx_m5_qwen4_gdn_verify_t8_" : "omlx_m5_gdn_verify_t8_";
  fn += (slices == 8U) ? "s8_mega" : "s4_mega";
  if (qwen4_l2 && !sigmoid_gate) {
    fn += "_silu";
  }
  if (out_f16) {
    fn += "_f16";
  }
  if (state_fp16) {
    fn += "_f16state";
  }
  return fn;
}

[[nodiscard]] inline std::string
gdn_verify_t16_mega_kernel_name(bool qwen4_l2, bool sigmoid_gate, bool out_f16,
                                bool state_fp16) {
  std::string fn =
      qwen4_l2 ? "omlx_m5_qwen4_gdn_verify_t16_s8_mega"
               : "omlx_m5_gdn_verify_t16_s8_mega";
  if (qwen4_l2 && !sigmoid_gate) {
    fn += "_silu";
  }
  if (out_f16) {
    fn += "_f16";
  }
  if (state_fp16) {
    fn += "_f16state";
  }
  return fn;
}

[[nodiscard]] inline std::string
gdn_verify_t8_mega_kernel_name(U32 slices, bool sigmoid_gate, bool out_f16,
                               bool state_fp16) {
  return gdn_verify_t8_mega_kernel_name(slices, true, sigmoid_gate, out_f16,
                                        state_fp16);
}

// Stage-4 Node P5a: 1-Dispatch Qwen4 GDN Speculative Verify Mega-Kernel (`T=1..8`).
// Replaces `conv_silu_vec4_t8_verify_save` + `recurrent_record_4row` + `norm_gate`
// with 1 dispatch/layer (-72 dispatches, -72 barriers across 36 GDN layers).
// Auto-detects IEEE FP16 vs FP32 state via `gdn_state_is_fp16(state0, gv, key_dim)`,
// keeps committed `state0` and `state1` strictly read-only, and writes 0-ULP
// bit-exact `replay_qkv`, `replay_keys`, `replay_decays`, `replay_deltas`, and `dst_out`.
[[nodiscard]] inline bool try_emit_gdn_verify_t8_mega(
    Encoder &e, U32 capacity, U32 key_heads, U32 value_heads, U32 key_dim,
    U32 value_dim, U32 conv_width, U32 conv_kernel, Ref qkv, Ref conv_weight,
    Ref state1, Ref a, Ref b, Ref a_log, Ref dt_bias, Ref state0, Ref z,
    Ref norm_weight, Ref dst_out, bool out_f16, Ref replay_qkv,
    Ref replay_keys, Ref replay_decays, Ref replay_deltas, Ref rec_scratch,
    Ref done_buf, const std::vector<std::byte> &params, bool dynamic_tokens,
    bool qwen4_l2, bool sigmoid_gate, U32 gpu_cores = 80U,
    bool state_fp16 = false) {
  if (!qwen4_l2 || !gdn_verify_mega_enabled() || capacity < 1U ||
      capacity > 8U || key_dim != 128U || value_dim != 128U ||
      conv_kernel != 4U || key_heads == 0U || value_heads < key_heads ||
      (value_heads % key_heads) != 0U || params.size() < 8U * sizeof(U32)) {
    return false;
  }
  const U32 gv = value_heads * 128U;
  const U32 gk = key_heads * 128U;
  if (conv_width != 2U * gk + gv) {
    return false;
  }
  const bool use_f16_state =
      state_fp16 || gdn_state_is_fp16(state0, gv, key_dim);
  const U64 min_state0_bytes =
      U64(gv) * 128ULL * (use_f16_state ? 2ULL : 4ULL);
  const U64 min_rec_bytes = U64(value_heads) * 2048ULL;
  const U64 min_done_bytes = U64(value_heads) * 128ULL;
  const U64 min_dst_bytes = (out_f16 ? 8ULL : U64(capacity)) * U64(gv) * 2ULL;
  if (qkv.buffer == nullptr || conv_weight.buffer == nullptr ||
      state1.buffer == nullptr || a.buffer == nullptr || b.buffer == nullptr ||
      a_log.buffer == nullptr || dt_bias.buffer == nullptr ||
      state0.buffer == nullptr || z.buffer == nullptr ||
      norm_weight.buffer == nullptr || dst_out.buffer == nullptr ||
      replay_qkv.buffer == nullptr || replay_keys.buffer == nullptr ||
      replay_decays.buffer == nullptr || replay_deltas.buffer == nullptr ||
      rec_scratch.buffer == nullptr || done_buf.buffer == nullptr ||
      state0.bytes < min_state0_bytes ||
      state1.bytes < 3ULL * U64(conv_width) * 2ULL ||
      rec_scratch.bytes < min_rec_bytes || done_buf.bytes < min_done_bytes ||
      replay_qkv.bytes < U64(capacity) * U64(conv_width) * 2ULL ||
      replay_keys.bytes < U64(capacity) * U64(gk) * 4ULL ||
      replay_decays.bytes < U64(capacity) * U64(value_heads) * 4ULL ||
      replay_deltas.bytes < U64(capacity) * U64(gv) * 4ULL ||
      dst_out.bytes < min_dst_bytes) {
    return false;
  }
  U32 slices = gdn_verify_mega_slices(gpu_cores);
  if (slices == 16U) {
    slices = 8U;
  }
  const std::string fn = gdn_verify_t8_mega_kernel_name(
      slices, sigmoid_gate, out_f16, use_f16_state);
  const std::optional<U32> tok_word =
      dynamic_tokens ? std::optional<U32>{6U} : std::optional<U32>{};
  auto &d = e.emit(
      "gdn_layer", fn,
      {.width = U64(slices) * 128ULL, .height = U64(value_heads)},
      {.width = 128U},
      {qkv, conv_weight, state1, a, b, a_log, dt_bias, state0, z, norm_weight,
       dst_out, replay_qkv, replay_keys, replay_decays, replay_deltas,
       rec_scratch, done_buf});
  e.dynamic(d, 17, params, tok_word);
  return true;
}

// Monolithic Tier-1 GDN Prefill Subgraph (`C = 64`, `BF16-NAX + FP32/FP16-State`):
// Fuses causal Conv1D+SiLU(qkv, history) + shared-key-head Q/K norm & NAX solve +
// register-resident [128 x 128] FP32 recurrence + in-SRAM 0-ULP RMSNorm_128 * SiLU/Sigmoid(z)
// -> BF16 (`mixer`) or FP16 (`f16_scratch` + tail pad) or A8 (`qa/sa/ra`), eliminating
// BOTH `convolved` and `recurrent` DRAM round-trips and `gdn_norm_gate` launch across all GDN layers.
[[nodiscard]] inline bool try_emit_gdn_mega_prefill(
    Encoder &e, U32 capacity, U32 gv, U32 key_heads, U32 value_heads,
    U32 key_dim, U32 value_dim, U32 conv_width, Ref qkv, Ref conv_weight,
    Ref history, Ref a, Ref b, Ref a_log, Ref dt_bias, Ref state0, Ref z,
    Ref norm_weight, Ref dst_out, bool out_f16, Ref gdn_chunk_ws,
    bool allow_chunk_nax, const std::vector<std::byte> &params_8w,
    const std::vector<std::byte> &mega_params_9w, bool dynamic_tokens,
    U32 gpu_cores = 80U, Ref a8_qa = {}, Ref a8_sa = {}, Ref a8_ra = {},
    U32 a8_mp = 0U, bool a8_write_bf16 = false, float norm_eps = 1.0e-6f,
    Ref a4_codes = {}, Ref a4_scales = {}, U32 a4_mp = 0U,
    bool a4_write_bf16 = false, bool a8_fwht64 = false,
    bool a8_skip_ra = false, bool qwen4_l2 = false,
    bool sigmoid_gate = false, bool state_fp16 = false) {
  if (!allow_chunk_nax || gdn_chunk_ws.buffer == nullptr ||
      !gdn_chunk_nax_enabled() || capacity < gdn_chunk_nax_min_tokens() ||
      key_dim != 128U || value_dim != 128U || key_heads == 0U ||
      value_heads < key_heads || (value_heads % key_heads) != 0U ||
      gv != value_heads * value_dim) {
    return false;
  }
  const bool use_f16_state = state_fp16 || gdn_state_is_fp16(state0, gv, key_dim);
  const auto ws =
      gdn_chunk_nax_workspace_layout(capacity, key_heads, value_heads);
  if (ws.total_bytes > gdn_chunk_ws.bytes) {
    throw std::invalid_argument("GDN chunk NAX workspace buffer too small");
  }
  const std::optional<U32> tok_word =
      dynamic_tokens ? std::optional<U32>{6U} : std::optional<U32>{};
  const Ref qk_ref{gdn_chunk_ws.buffer, gdn_chunk_ws.offset, ws.qk_bytes};
  const Ref ctrl_ref{gdn_chunk_ws.buffer, gdn_chunk_ws.offset + ws.qk_bytes,
                     ws.ctrl_bytes};

  auto &prep = e.emit(
      "gdn_chunk_nax",
      qwen4_l2 ? "omlx_m5_qwen4_gdn_chunk_prepare_conv_c64"
               : "omlx_m5_gdn_chunk_prepare_conv_c64",
      {.width = U64(key_heads) * 128U, .height = ws.max_chunks},
      {.width = 128U},
      {qkv, conv_weight, history, a, b, a_log, dt_bias, qk_ref, ctrl_ref});
  e.dynamic(prep, 9, mega_params_9w, tok_word);

  const auto sched = select_gdn_stage2_schedule(value_heads, gpu_cores,
                                                value_dim, qwen4_l2,
                                                use_f16_state);
  if (sched.use_legacy_dv64) {
    auto &rec = e.emit(
        "gdn_chunk_nax", sched.kernel_conv,
        {.width = U64(value_heads) * 128U, .height = 2U}, {.width = 128U},
        {qkv, conv_weight, history, qk_ref, ctrl_ref, state0, dst_out});
    e.dynamic(rec, 7, mega_params_9w, tok_word);
  } else {
    auto flex_params = make_gdn_flex_params(
        mega_params_9w, sched.slices_per_head, sched.total_tasks);
    auto &rec = e.emit(
        "gdn_chunk_nax", sched.kernel_conv,
        {.width = U64(sched.launch_tgs) * 128U, .height = 1U}, {.width = 128U},
        {qkv, conv_weight, history, qk_ref, ctrl_ref, state0, dst_out});
    e.dynamic(rec, 7, std::move(flex_params), tok_word);
  }

  const bool use_w4a4_stage3 =
      (!out_f16 && !sigmoid_gate && a4_codes.buffer != nullptr &&
       a4_scales.buffer != nullptr);
  const bool use_w4a8_stage3 =
      (!out_f16 && !use_w4a4_stage3 && a8_qa.buffer != nullptr &&
       a8_sa.buffer != nullptr && (a8_ra.buffer != nullptr || a8_skip_ra));
  if (use_w4a4_stage3) {
    const U32 mp = a4_mp ? a4_mp : (((capacity + 63U) / 64U) * 64U);
    const U64 ng_heads = U64(mp) * U64(value_heads);
    auto &ng = e.emit(
        "w4a4_nax", "omlx_m5_gdn_chunk_norm_gate_inplace_a4_bm16_bk128_c64",
        {.width = 128U, .height = (ng_heads + 3U) / 4U}, {.width = 128U},
        {dst_out, z, norm_weight, a4_codes, a4_scales});
    e.dynamic(ng, 5,
              words({key_heads, value_heads, 128U, 128U, conv_width, 4U,
                     capacity, word(norm_eps), mp, a4_write_bf16 ? 1U : 0U}),
              tok_word);
  } else if (use_w4a8_stage3) {
    const U32 mp = a8_mp ? a8_mp : (((capacity + 63U) / 64U) * 64U);
    const U64 ng_heads = U64(mp) * U64(value_heads);
    const U32 a8_flags = (a8_write_bf16 ? 1U : 0U) | (a8_fwht64 ? 2U : 0U) |
                         (a8_skip_ra ? 4U : 0U) | (sigmoid_gate ? 8U : 0U);
    const Ref eff_ra = (a8_ra.buffer != nullptr) ? a8_ra : a8_sa;
    auto &ng = e.emit(
        "w4a8_nax", "omlx_m5_gdn_chunk_norm_gate_inplace_a8_g64_c64",
        {.width = 128U, .height = (ng_heads + 3U) / 4U}, {.width = 128U},
        {dst_out, z, norm_weight, a8_qa, a8_sa, eff_ra});
    e.dynamic(ng, 6,
              words({key_heads, value_heads, 128U, 128U, conv_width, 4U,
                     capacity, word(norm_eps), mp, a8_flags}),
              tok_word);
  } else {
    const U64 ng_rows =
        out_f16 ? U64(((capacity + 63U) / 64U) * 64U) : U64(capacity);
    const U64 ng_heads = ng_rows * U64(value_heads);
    const char *ng_fn =
        out_f16
            ? (sigmoid_gate
                   ? "omlx_m5_qwen4_gdn_chunk_norm_gate_inplace_f16_c64"
                   : "omlx_m5_gdn_chunk_norm_gate_inplace_f16_c64")
            : (sigmoid_gate
                   ? "omlx_m5_qwen4_gdn_chunk_norm_gate_inplace_bf16_c64"
                   : "omlx_m5_gdn_chunk_norm_gate_inplace_bf16_c64");
    auto &ng = e.emit(
        "gdn_chunk_nax", ng_fn,
        {.width = 128U, .height = (ng_heads + 3U) / 4U}, {.width = 128U},
        {dst_out, z, norm_weight});
    e.dynamic(ng, 3, mega_params_9w, tok_word);
  }

  auto &commit_hist =
      e.emit("gdn_layer", "omlx_m5_gdn_commit_history", {.width = conv_width},
             {.width = 256U}, {history, qkv});
  e.dynamic(commit_hist, 2, params_8w, tok_word);

  e.profile.gdn_numeric_contract_id =
      use_f16_state
          ? (use_w4a4_stage3 ? "gdn.chunk64_bf16_nax.f16_state.mega_a4_v1"
             : use_w4a8_stage3 ? "gdn.chunk64_bf16_nax.f16_state.mega_a8_v1"
                               : "gdn.chunk64_bf16_nax.f16_state.mega_v1")
          : (use_w4a4_stage3 ? "gdn.chunk64_bf16_nax.f32_state.mega_a4_v1"
             : use_w4a8_stage3 ? "gdn.chunk64_bf16_nax.f32_state.mega_a8_v1"
                               : "gdn.chunk64_bf16_nax.f32_state.mega_v1");
  return true;
}

// Emits standalone GDN forward/prefill recurrence (given pre-convolved QKV):
// - When `allow_chunk_nax` is true, `capacity >= gdn_chunk_nax_min_tokens()`
//   (default 64), and `key_dim == 128 && value_dim == 128`: emits two-stage
//   C=64 BF16-NAX + FP32/FP16-state GDN prefill (`omlx_m5_[qwen4_]gdn_chunk_prepare_c64` +
//   `omlx_m5_gdn_chunk_recurrence_*_c64[_f16state]`).
// - Else when `capacity >= tb8_min_tokens` (default 8) and `key_dim == 128` and
//   `(value_dim % 16) == 0`: emits exact-recurrence threadgroup-staged `TB=8`
//   `omlx_m5_[qwen4_]gdn_recurrent_tb8[_f16state]` (0 ULP bit-identical to scalar).
// - Otherwise: emits `omlx_m5_[qwen4_]gdn_recurrent[_f16state]`.
inline void emit_gdn_recurrent_forward(
    Encoder &e, U32 capacity, U32 gv, U32 key_dim, U32 value_dim, Ref convolved,
    Ref a, Ref b, Ref a_log, Ref dt_bias, Ref state0, Ref recurrent,
    const std::vector<std::byte> &params, U32 tb8_min_tokens = 8U,
    Ref gdn_chunk_ws = {}, bool allow_chunk_nax = false, U32 key_heads = 0U,
    U32 value_heads = 0U, bool dynamic_tokens = true, U32 gpu_cores = 80U,
    bool qwen4_l2 = false, bool state_fp16 = false) {
  const bool use_f16_state = state_fp16 || gdn_state_is_fp16(state0, gv, key_dim);
  const std::optional<U32> tok_word =
      dynamic_tokens ? std::optional<U32>{6U} : std::optional<U32>{};
  if (allow_chunk_nax && gdn_chunk_ws.buffer != nullptr &&
      gdn_chunk_nax_enabled() && capacity >= gdn_chunk_nax_min_tokens() &&
      key_dim == 128U && value_dim == 128U && key_heads > 0U &&
      value_heads >= key_heads && (value_heads % key_heads) == 0U &&
      gv == value_heads * value_dim) {
    const auto ws =
        gdn_chunk_nax_workspace_layout(capacity, key_heads, value_heads);
    if (ws.total_bytes > gdn_chunk_ws.bytes) {
      throw std::invalid_argument("GDN chunk NAX workspace buffer too small");
    }
    const Ref qk_ref{gdn_chunk_ws.buffer, gdn_chunk_ws.offset, ws.qk_bytes};
    const Ref ctrl_ref{gdn_chunk_ws.buffer, gdn_chunk_ws.offset + ws.qk_bytes,
                       ws.ctrl_bytes};
    auto &prep = e.emit(
        "gdn_chunk_nax",
        qwen4_l2 ? "omlx_m5_qwen4_gdn_chunk_prepare_c64"
                 : "omlx_m5_gdn_chunk_prepare_c64",
        {.width = U64(key_heads) * 128U, .height = ws.max_chunks},
        {.width = 128U},
        {convolved, a, b, a_log, dt_bias, qk_ref, ctrl_ref});
    e.dynamic(prep, 7, params, tok_word);
    const auto sched = select_gdn_stage2_schedule(
        value_heads, gpu_cores, value_dim, /*qwen4_round_conv=*/false,
        use_f16_state, /*qwen4_hilo=*/qwen4_l2);
    if (sched.use_legacy_dv64) {
      auto &rec = e.emit(
          "gdn_chunk_nax", sched.kernel_noconv,
          {.width = U64(value_heads) * 128U, .height = 2U}, {.width = 128U},
          {convolved, qk_ref, ctrl_ref, state0, recurrent});
      e.dynamic(rec, 5, params, tok_word);
    } else {
      auto flex_params = make_gdn_flex_params(
          params, sched.slices_per_head, sched.total_tasks);
      auto &rec = e.emit(
          "gdn_chunk_nax", sched.kernel_noconv,
          {.width = U64(sched.launch_tgs) * 128U, .height = 1U},
          {.width = 128U}, {convolved, qk_ref, ctrl_ref, state0, recurrent});
      e.dynamic(rec, 5, std::move(flex_params), tok_word);
    }
    e.profile.gdn_numeric_contract_id =
        use_f16_state ? "gdn.chunk64_bf16_nax.f16_state.conv_bf16.v1"
                      : "gdn.chunk64_bf16_nax.f32_state.conv_bf16.v1";
    return;
  }
  if (capacity >= tb8_min_tokens && key_dim == 128U &&
      (value_dim % 16U) == 0U && (gv % 16U) == 0U && gdn_tb8_enabled()) {
    const char *fn =
        use_f16_state
            ? (qwen4_l2 ? "omlx_m5_qwen4_gdn_recurrent_tb8_f16state"
                        : "omlx_m5_gdn_recurrent_tb8_f16state")
            : (qwen4_l2 ? "omlx_m5_qwen4_gdn_recurrent_tb8"
                        : "omlx_m5_gdn_recurrent_tb8");
    auto &rec = e.emit(
        "gdn_layer", fn,
        {.width = 128, .height = gv / 16U}, {.width = 128},
        {convolved, a, b, a_log, dt_bias, state0, recurrent});
    e.dynamic(rec, 7, params, tok_word);
  } else {
    const char *fn =
        use_f16_state
            ? (qwen4_l2 ? "omlx_m5_qwen4_gdn_recurrent_f16state"
                        : "omlx_m5_gdn_recurrent_f16state")
            : (qwen4_l2 ? "omlx_m5_qwen4_gdn_recurrent"
                        : "omlx_m5_gdn_recurrent");
    auto &rec = e.emit(
        "gdn_layer", fn,
        {.width = 32, .height = gv}, {.width = 32},
        {convolved, a, b, a_log, dt_bias, state0, recurrent});
    e.dynamic(rec, 7, params, tok_word);
  }
}

} // namespace omlx::m5::detail::forward
