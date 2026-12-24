#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "omlx_m5/kv_accel.h"
#include "omlx_m5/uma_memory_arbiter.h"
#include "omlx_m5/vision.h"
#include "../../kernels/spec_tree_shared.h"

namespace omlx::m5 {

namespace CancelFlags {
inline constexpr std::uint8_t kNone = 0x00;
inline constexpr std::uint8_t kSoftStop = 0x01;
inline constexpr std::uint8_t kHardAbort = 0x02;
} // namespace CancelFlags

inline constexpr char kDefaultServingSamplingContract[] = "position_coupled_v1";
inline constexpr std::uint32_t kMaxMtpDraftTokens = 5;
inline constexpr std::uint32_t kMaxDFlash2DraftTokens = 15;
inline constexpr std::int32_t kMaxRepetitionContextSize = 4096;

enum class PrefillLinearMode : std::uint8_t {
  BFloat16 = 0, // "bf16"
  W4A8 = 1,     // "w4a8"
  W4A4 = 2,     // "w4a4" (MXFP4-only)
  Auto = 3,     // "auto" (w4a8 on mivfp4/mivfp4e, bf16 on oQ4e/MXFP4/BF16)
};

enum class PrefillAttentionMode : std::uint8_t {
  ExactNax = 0, // "exact_nax"
  Sage2 = 1,    // "sage2"
};

enum class PrefillAneMode : std::uint8_t {
  Off = 0,             // "off"
  Auto = 1,            // "auto"
  CompactInt8 = 2,     // "compact_int8"
  UltraFp16SwiGlu = 3, // "ultra_fp16_swiglu"
};

namespace detail {
[[nodiscard]] constexpr char ascii_lower(char c) noexcept {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

[[nodiscard]] constexpr bool ascii_iequals(std::string_view a,
                                           std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (ascii_lower(a[i]) != ascii_lower(b[i])) {
      return false;
    }
  }
  return true;
}
} // namespace detail

[[nodiscard]] constexpr const char *
prefill_linear_mode_to_string(PrefillLinearMode mode) noexcept {
  switch (mode) {
  case PrefillLinearMode::BFloat16:
    return "bf16";
  case PrefillLinearMode::W4A8:
    return "w4a8";
  case PrefillLinearMode::W4A4:
    return "w4a4";
  case PrefillLinearMode::Auto:
    return "auto";
  }
  return "bf16";
}

[[nodiscard]] constexpr const char *
to_string(PrefillLinearMode mode) noexcept {
  return prefill_linear_mode_to_string(mode);
}

[[nodiscard]] constexpr const char *
prefill_attention_mode_to_string(PrefillAttentionMode mode) noexcept {
  switch (mode) {
  case PrefillAttentionMode::ExactNax:
    return "exact_nax";
  case PrefillAttentionMode::Sage2:
    return "sage2";
  }
  return "exact_nax";
}

[[nodiscard]] constexpr const char *
to_string(PrefillAttentionMode mode) noexcept {
  return prefill_attention_mode_to_string(mode);
}

[[nodiscard]] constexpr const char *
prefill_ane_mode_to_string(PrefillAneMode mode) noexcept {
  switch (mode) {
  case PrefillAneMode::Off:
    return "off";
  case PrefillAneMode::Auto:
    return "auto";
  case PrefillAneMode::CompactInt8:
    return "compact_int8";
  case PrefillAneMode::UltraFp16SwiGlu:
    return "ultra_fp16_swiglu";
  }
  return "off";
}

[[nodiscard]] constexpr const char *
to_string(PrefillAneMode mode) noexcept {
  return prefill_ane_mode_to_string(mode);
}

[[nodiscard]] constexpr std::optional<PrefillLinearMode>
try_parse_prefill_linear_mode(std::string_view value) noexcept {
  if (detail::ascii_iequals(value, "auto")) {
    return PrefillLinearMode::Auto;
  }
  if (detail::ascii_iequals(value, "bf16")) {
    return PrefillLinearMode::BFloat16;
  }
  if (detail::ascii_iequals(value, "w4a8")) {
    return PrefillLinearMode::W4A8;
  }
  if (detail::ascii_iequals(value, "w4a4")) {
    return PrefillLinearMode::W4A4;
  }
  return std::nullopt;
}

[[nodiscard]] inline PrefillLinearMode
parse_prefill_linear_mode(std::string_view value) {
  if (const auto parsed = try_parse_prefill_linear_mode(value)) {
    return *parsed;
  }
  throw std::invalid_argument(
      "prefill_linear_mode must be 'auto', 'bf16', 'w4a8', or 'w4a4', got: " +
      std::string(value));
}

[[nodiscard]] constexpr std::optional<PrefillAttentionMode>
try_parse_prefill_attention_mode(std::string_view value) noexcept {
  if (detail::ascii_iequals(value, "exact_nax")) {
    return PrefillAttentionMode::ExactNax;
  }
  if (detail::ascii_iequals(value, "sage2")) {
    return PrefillAttentionMode::Sage2;
  }
  return std::nullopt;
}

[[nodiscard]] inline PrefillAttentionMode
parse_prefill_attention_mode(std::string_view value) {
  if (const auto parsed = try_parse_prefill_attention_mode(value)) {
    return *parsed;
  }
  throw std::invalid_argument(
      "prefill_attention_mode must be 'exact_nax' or 'sage2', got: " +
      std::string(value));
}

[[nodiscard]] constexpr std::optional<PrefillAneMode>
try_parse_prefill_ane_mode(std::string_view value) noexcept {
  if (detail::ascii_iequals(value, "off")) {
    return PrefillAneMode::Off;
  }
  if (detail::ascii_iequals(value, "auto")) {
    return PrefillAneMode::Auto;
  }
  if (detail::ascii_iequals(value, "compact_int8")) {
    return PrefillAneMode::CompactInt8;
  }
  if (detail::ascii_iequals(value, "ultra_fp16_swiglu")) {
    return PrefillAneMode::UltraFp16SwiGlu;
  }
  return std::nullopt;
}

[[nodiscard]] inline PrefillAneMode
parse_prefill_ane_mode(std::string_view value) {
  if (const auto parsed = try_parse_prefill_ane_mode(value)) {
    return *parsed;
  }
  throw std::invalid_argument(
      "prefill_ane_mode must be 'off', 'auto', 'compact_int8', or "
      "'ultra_fp16_swiglu', got: " +
      std::string(value));
}

[[nodiscard]] constexpr PrefillAneMode
effective_requested_prefill_ane_mode(PrefillAneMode mode,
                                     bool legacy_ane_offload) noexcept {
  if (mode != PrefillAneMode::Off) {
    return mode;
  }
  return legacy_ane_offload ? PrefillAneMode::Auto : PrefillAneMode::Off;
}

[[nodiscard]] constexpr bool
prefill_sparse_minference_is_effective(PrefillAttentionMode attention_mode,
                                       bool sparse_minference) noexcept {
  return attention_mode == PrefillAttentionMode::Sage2 && sparse_minference;
}

enum class SpeculativeBackend {
  none,
  mtp,
  dflash,
  dflash2,
};

enum class PromptLookupMode : std::uint8_t {
  Off = 0,  // "off"
  Auto = 1, // "auto"
  On = 2,   // "on"
};

[[nodiscard]] constexpr const char *
prompt_lookup_mode_to_string(PromptLookupMode mode) noexcept {
  switch (mode) {
  case PromptLookupMode::Off:
    return "off";
  case PromptLookupMode::Auto:
    return "auto";
  case PromptLookupMode::On:
    return "on";
  }
  return "auto";
}

[[nodiscard]] constexpr const char *to_string(PromptLookupMode mode) noexcept {
  return prompt_lookup_mode_to_string(mode);
}

[[nodiscard]] constexpr std::optional<PromptLookupMode>
try_parse_prompt_lookup_mode(std::string_view value) noexcept {
  if (detail::ascii_iequals(value, "off") ||
      detail::ascii_iequals(value, "false") ||
      detail::ascii_iequals(value, "0")) {
    return PromptLookupMode::Off;
  }
  if (detail::ascii_iequals(value, "auto")) {
    return PromptLookupMode::Auto;
  }
  if (detail::ascii_iequals(value, "on") ||
      detail::ascii_iequals(value, "true") ||
      detail::ascii_iequals(value, "1")) {
    return PromptLookupMode::On;
  }
  return std::nullopt;
}

[[nodiscard]] inline PromptLookupMode
parse_prompt_lookup_mode(std::string_view value) {
  if (const auto parsed = try_parse_prompt_lookup_mode(value)) {
    return *parsed;
  }
  throw std::invalid_argument(
      "prompt_lookup must be 'off', 'auto', or 'on', got: " +
      std::string(value));
}

struct SpeculativeOptions {
  SpeculativeBackend backend = SpeculativeBackend::none;
  std::uint32_t draft_tokens = 0;
  PromptLookupMode prompt_lookup = PromptLookupMode::Auto;
};

enum class EventKind {
  started,
  tokens,
  finished,
  aborted,
  failed,
};

enum class PrefixCheckpointKind : std::uint8_t {
  SharedPinned = 0,
  SessionAnchor = 1,
  PreGenHistory = 2,
  PostDecode = 3,
};

[[nodiscard]] constexpr const char *
prefix_checkpoint_kind_to_string(PrefixCheckpointKind kind) noexcept {
  switch (kind) {
  case PrefixCheckpointKind::SharedPinned:
    return "shared_pinned";
  case PrefixCheckpointKind::SessionAnchor:
    return "session_anchor";
  case PrefixCheckpointKind::PreGenHistory:
    return "pre_gen_history";
  case PrefixCheckpointKind::PostDecode:
    return "post_decode";
  }
  return "session_anchor";
}

[[nodiscard]] constexpr const char *
to_string(PrefixCheckpointKind kind) noexcept {
  return prefix_checkpoint_kind_to_string(kind);
}

struct PrefixCheckpointTarget {
  std::uint32_t token_offset = 0;
  PrefixCheckpointKind kind = PrefixCheckpointKind::SessionAnchor;
  bool pin = false;
};

enum class RequestPriority : std::uint8_t {
  Interactive = 0,
  Normal = 1,
  Background = 2,
};

[[nodiscard]] constexpr const char *
request_priority_to_string(RequestPriority priority) noexcept {
  switch (priority) {
  case RequestPriority::Interactive:
    return "interactive";
  case RequestPriority::Normal:
    return "normal";
  case RequestPriority::Background:
    return "background";
  }
  return "normal";
}

class GrammarConstraint {
public:
  virtual ~GrammarConstraint() = default;
  [[nodiscard]] virtual std::size_t mask_words() const noexcept = 0;
  [[nodiscard]] virtual bool is_active() const noexcept = 0;
  [[nodiscard]] virtual bool is_terminated() const noexcept = 0;
  virtual void fill_lookahead_bitmasks(
      std::span<const std::int32_t> draft_tokens,
      std::span<std::uint32_t> out_words,
      std::uint32_t &out_active_rows_bitmask) = 0;
  virtual void accept_committed(
      std::span<const std::int32_t> committed_tokens) = 0;
  // [MODEL:Qwen4-35B-A3B] Stage 5B (WI-D4): Non-mutating deterministic
  // forced-token chain query (fast-forward tokens or singleton bitmask rows).
  virtual std::size_t compute_forced_tokens(
      std::size_t max_tokens, std::uint32_t vocab_size,
      std::vector<std::uint32_t> &out_tokens) {
    out_tokens.clear();
    if (max_tokens == 0U || is_terminated() || !is_active()) {
      return 0U;
    }
    const std::size_t words = mask_words();
    if (words == 0U) {
      return 0U;
    }
    const std::size_t cap = std::min<std::size_t>(max_tokens, 31U);
    std::vector<std::int32_t> draft;
    draft.reserve(cap);
    std::vector<std::uint32_t> buf;
    for (std::size_t step = 0U; step < cap; ++step) {
      const std::size_t rows = step + 1U;
      buf.assign(rows * words, 0xFFFFFFFFU);
      std::uint32_t active = 0U;
      fill_lookahead_bitmasks(draft, buf, active);
      if ((active & (1U << step)) == 0U) {
        break;
      }
      const std::size_t row_off = step * words;
      std::uint32_t found_tok = 0U;
      std::size_t bit_count = 0U;
      for (std::size_t w = 0U; w < words; ++w) {
        std::uint32_t word = buf[row_off + w];
        if (vocab_size > 0U) {
          const std::uint64_t base = static_cast<std::uint64_t>(w) * 32ULL;
          if (base >= vocab_size) {
            word = 0U;
          } else if (base + 32ULL > vocab_size) {
            const std::uint32_t rem = static_cast<std::uint32_t>(vocab_size - base);
            word &= (std::uint32_t{1U} << rem) - 1U;
          }
        }
        const auto pop = static_cast<std::size_t>(std::popcount(word));
        if (pop == 0U) {
          continue;
        }
        bit_count += pop;
        if (bit_count > 1U) {
          break;
        }
        found_tok = static_cast<std::uint32_t>(w * 32U) +
                    static_cast<std::uint32_t>(std::countr_zero(word));
      }
      if (bit_count != 1U) {
        break;
      }
      out_tokens.push_back(found_tok);
      draft.push_back(static_cast<std::int32_t>(found_tok));
    }
    return out_tokens.size();
  }
};

class GpuExecutionArbiter;
class UmaMemoryArbiter;

struct LoadProgress {
  std::string phase;             // "preparing" | "verifying" | "uploading" | "initializing" | "draft_verifying" | "draft_uploading" | "ready"
  std::uint64_t bytes_done = 0;
  std::uint64_t bytes_total = 0;
  double progress = 0.0;         // 0.0 ... 1.0
  double bytes_per_second = 0.0; // smoothed transfer throughput in bytes/sec
};

using LoadProgressCallback = std::function<void(const LoadProgress &)>;

struct LoadOptions {
  std::string model_dir;
  std::string draft_dir;
  std::string draft_policy = "auto"; // "auto" | "v1" | "v2" ([MODEL:Qwen4-35B-A3B] only)
  std::string draft_dir_v1;
  std::string draft_dir_v2;
  std::int32_t max_concurrency = 1;
  std::int32_t max_context = 32768;
  SpeculativeOptions speculative;
  std::string kv_dtype = "bf16";
  std::string ple_residency = "auto";
  // [MODEL:Qwen4-35B-A3B] Stage 7C (opt-in): "exact" (default) | "int8".
  std::string cached_states = "exact";
  std::string prefill_engine = "auto";
  PrefillLinearMode prefill_linear_mode = PrefillLinearMode::BFloat16;
  PrefillAttentionMode prefill_attention_mode = PrefillAttentionMode::ExactNax;
  bool prefill_sparse_minference = false;
  bool prefill_cache_blend = false;
  PrefillAneMode prefill_ane_mode = PrefillAneMode::Off;
  bool prefill_ane_offload = false;
  std::map<std::string, std::string> path_overrides;
  std::string sampling_contract = "legacy_rejection_v1";
  std::string spec_search = "auto";
  std::uint64_t memory_budget_bytes = 0;
  std::string lora_adapter;
  std::string lora_mode = "merge";
  KvAccelMode kv_accel_mode = KvAccelMode::off;
  std::uint32_t actkv_budget_tokens = 0;
  std::uint32_t actkv_reserve_tokens = 2048;
  std::uint32_t actkv_sink_pages = 2;
  bool actkv_adaptive_budget = true;
  float actkv_lrfu_decay = 0.95F;
  std::string kvmem_disk_path;
  double kvmem_disk_gb = 32.0;
  std::uint32_t kvmem_recall_top_pages = 16;

  RopeScalingMode rope_scaling_mode = RopeScalingMode::off;
  double rope_yarn_factor = 0.0;
  std::uint32_t rope_yarn_original_max_position_embeddings = 0;
  double rope_yarn_beta_fast = 32.0;
  double rope_yarn_beta_slow = 1.0;
  double rope_yarn_mscale = 0.0;

  LoadProgressCallback progress_callback;

  bool prefix_cache_nvme_spill = true;
  bool prefix_cache_persist_on_shutdown = true;
  struct NvmeVolumeSpec {
    std::string disk_path;
    double disk_gb = 0.0;
    std::uint32_t priority = 0;
    bool enabled = true;
  };
  std::vector<NvmeVolumeSpec> kvmem_volumes;
  std::uint64_t kv_cold_ttl_seconds = 0;
  bool kv_cold_ttl_include_pinned = false;
  // [VISION:Qwen-VL] Per-model maximum input pixel budget (0 = model default 2073600).
  std::int64_t vision_max_pixels = 0;
  std::shared_ptr<GpuExecutionArbiter> gpu_arbiter;
  std::shared_ptr<UmaMemoryArbiter> uma_arbiter;
};

struct TrimCacheReport {
  std::uint64_t freed_bytes = 0;
  std::uint64_t resident_bytes = 0;
  std::uint64_t evicted_entries = 0;
};

struct SlotControlReport {
  std::string action; // "shrink_idle" | "expand"
  std::int32_t configured_max_concurrency = 1;
  std::int32_t ready_slots = 1;
  std::int32_t building_slots = 0;
  std::int32_t slots_changed = 0;
  std::uint64_t freed_bytes = 0;
  std::uint64_t resident_bytes = 0;
  bool memory_capped = false;
  std::uint64_t shortfall_bytes = 0;
  std::string warning;
  bool recommend_mmap_ple = false;
  std::vector<ExternalMemoryProcess> top_external_processes;
};

struct KvCacheVolumeUsage {
  std::string root_dir;
  bool mounted = true;
  std::string failure_reason;
  std::uint64_t quota_bytes = 0;
  std::uint64_t used_bytes = 0;
  std::uint64_t page_used_bytes = 0;
  std::uint64_t session_used_bytes = 0;
  std::uint64_t active_sessions = 0;
  std::uint64_t oldest_session_unix_ms = 0;
};

struct KvCacheReapRequest {
  std::uint64_t hot_idle_demote_seconds = 0;
  std::uint64_t cold_ttl_seconds = 0;
  std::uint64_t target_cold_free_bytes = 0;
  std::optional<std::size_t> target_volume_index;
  bool include_pinned = false;
  std::uint32_t max_demote_entries = 4;
  std::uint64_t max_demote_bytes = 512ULL << 20;
  std::uint64_t now_unix_ms_override = 0;
  std::vector<std::uint64_t> updated_volume_quotas_bytes;
};

struct KvCacheReapReport {
  std::uint64_t hot_demoted_entries = 0;
  std::uint64_t hot_demoted_uma_bytes = 0;
  std::uint64_t hot_dedup_dropped_entries = 0;
  std::uint64_t cold_ttl_deleted_sessions = 0;
  std::uint64_t cold_ttl_freed_bytes = 0;
  std::uint64_t cold_quota_evicted_sessions = 0;
  std::uint64_t cold_quota_freed_bytes = 0;
  std::uint64_t cold_used_bytes_after = 0;
  std::uint64_t oldest_cold_session_unix_ms = 0;
  std::vector<KvCacheVolumeUsage> volumes;
};

struct SchedulerHint {
  bool gpu_contended = false;
  std::uint32_t active_models = 1;
  double target_gpu_slice_ms = 0.0;
  std::uint32_t max_prefill_chunk_tokens = 0;
  double fair_share_weight = 1.0;
};

struct SamplingSpec {
  float temperature = 0.0F;
  float top_p = 1.0F;
  float min_p = 0.0F;
  std::int32_t top_k = 0;
  std::uint64_t seed = 0;
  float repetition_penalty = 1.0F;
  float presence_penalty = 0.0F;
  float frequency_penalty = 0.0F;
  std::int32_t repetition_context_size = 20;
  bool explicit_seed = false;
  bool auto_generated_seed = false;
  bool phase_temp_enabled = false;
  float temp_phase_thinking = 0.65F;
  float temp_phase_answer = 0.4F;
  float temp_phase_tool_call = 0.2F;
  bool start_in_thinking = false;

  [[nodiscard]] bool has_penalties() const noexcept {
    return repetition_penalty != 1.0F || presence_penalty != 0.0F ||
           frequency_penalty != 0.0F;
  }

  [[nodiscard]] constexpr bool has_any_positive_temperature() const noexcept {
    return temperature > 0.0F ||
           (phase_temp_enabled &&
            (temp_phase_thinking > 0.0F || temp_phase_answer > 0.0F ||
             temp_phase_tool_call > 0.0F));
  }
};

struct PhaseTemperatureState {
  bool in_thinking = false;
  bool in_tool_call = false;
  bool active = false;

  constexpr void init(const SamplingSpec &spec, bool verify_parity_t1,
                      bool controls_in_thinking = false) noexcept {
    active = spec.phase_temp_enabled && !verify_parity_t1;
    in_thinking = spec.start_in_thinking || controls_in_thinking;
    in_tool_call = false;
  }

  bool on_token(
      std::int32_t token,
      const std::optional<std::pair<std::uint32_t, std::uint32_t>> &think_ids,
      const std::optional<std::pair<std::uint32_t, std::uint32_t>>
          &tool_call_ids,
      bool exited_controls_thinking, const SamplingSpec &spec,
      float &temperature) noexcept {
    if (!active) {
      return false;
    }
    const float prev = temperature;
    const bool is_think_open =
        think_ids.has_value() && token >= 0 &&
        static_cast<std::uint32_t>(token) == think_ids->first;
    const bool is_think_close =
        think_ids.has_value() && token >= 0 &&
        static_cast<std::uint32_t>(token) == think_ids->second;
    if (is_think_open) {
      in_thinking = true;
      in_tool_call = false;
      temperature = spec.temp_phase_thinking;
    } else if (is_think_close || exited_controls_thinking) {
      in_thinking = false;
      temperature =
          in_tool_call ? spec.temp_phase_tool_call : spec.temp_phase_answer;
    } else if (!in_thinking && tool_call_ids.has_value() && token >= 0) {
      const auto tok = static_cast<std::uint32_t>(token);
      if (tok == tool_call_ids->first) {
        in_tool_call = true;
        temperature = spec.temp_phase_tool_call;
      } else if (tok == tool_call_ids->second) {
        in_tool_call = false;
        temperature = spec.temp_phase_answer;
      }
    }
    return temperature != prev;
  }

  bool on_token(
      std::int32_t token,
      const std::optional<std::pair<std::uint32_t, std::uint32_t>> &think_ids,
      const std::optional<std::pair<std::uint32_t, std::uint32_t>>
          &tool_call_ids,
      bool exited_controls_thinking, SamplingSpec &spec) noexcept {
    return on_token(token, think_ids, tool_call_ids, exited_controls_thinking,
                    spec, spec.temperature);
  }

  [[nodiscard]] constexpr bool
  tool_call_auto_pld_allowed(float temp) const noexcept {
    return temp <= 0.0F || (in_tool_call && temp <= 0.25F);
  }

  [[nodiscard]] constexpr bool
  should_preindex_auto_pld(bool has_companion,
                           float temp_phase_tool_call) const noexcept {
    return has_companion && active && temp_phase_tool_call <= 0.25F;
  }
};

struct ThinkingBudget {
  std::int32_t budget = 0;
  bool start_in_thinking = false;
  std::vector<std::int32_t> start_token_ids;
  std::vector<std::int32_t> end_token_ids;
  std::vector<std::int32_t> force_token_ids;
};

enum class SessionStreamRole : std::uint8_t {
  MainInteractive = 0,
  StructuredClassifier = 1,
  BoundedAuxiliary = 2,
};

struct PrefillProgressState {
  std::atomic<std::uint32_t> processed_tokens{0};
  std::atomic<std::uint32_t> total_tokens{0};
  std::atomic<std::uint32_t> cached_tokens{0};
  // 0 = queued, 1 = prefill, 2 = generating, 3 = done
  std::atomic<std::uint8_t> phase{0};
};

struct SubmitRequest {
  std::vector<std::int32_t> prompt_tokens;
  std::int32_t max_new_tokens = 1;
  SamplingSpec sampling;
  std::vector<std::vector<std::int32_t>> stop_token_seqs;
  std::vector<std::int32_t> eos_token_ids;
  std::vector<std::int32_t> think_start_tokens;
  std::vector<std::int32_t> think_end_tokens;
  bool think_in_prefill = false;
  bool pin_prefix = false;
  std::optional<ThinkingBudget> thinking_budget;
  bool emit_started_event = false;
  RequestPriority priority = RequestPriority::Normal;
  std::string session_id;
  std::uint64_t session_id_hash = 0;
  SessionStreamRole stream_role = SessionStreamRole::MainInteractive;
  std::vector<PrefixCheckpointTarget> checkpoint_targets;
  std::shared_ptr<GrammarConstraint> grammar_constraint;
  std::optional<PromptLookupMode> prompt_lookup;
  // [VISION:Qwen-VL] Preprocessed images + prompt token spans (nullptr for text-only).
  std::shared_ptr<const VisionRequestInput> vision_input;
  // Lock-free CPU prefill progress shared with control plane /health telemetry.
  std::shared_ptr<PrefillProgressState> prefill_progress;
  // [P2-5] On-demand token logprobs & top_logprobs (clamped 0..20 at API boundary).
  bool return_logprobs = false;
  std::int32_t top_logprobs = 0;
};

struct DraftPositionStats {
  // A rejected proposal ends the licensed chain. Later positions still count
  // toward offered width, but are not individual rejection observations.
  std::array<std::uint64_t, kMaxDFlash2DraftTokens> offered{};
  std::array<std::uint64_t, kMaxDFlash2DraftTokens> reached{};
  std::array<std::uint64_t, kMaxDFlash2DraftTokens> accepted{};
  std::uint64_t excluded_rounds = 0;

  void observe(std::size_t proposals, std::size_t accepted_prefix,
               bool used_correction, bool eligible) noexcept {
    if (proposals == 0)
      return;
    if (!eligible || proposals > offered.size() || accepted_prefix > proposals ||
        (accepted_prefix < proposals) != used_correction) {
      ++excluded_rounds;
      return;
    }
    for (std::size_t j = 0; j < proposals; ++j) {
      ++offered[j];
      reached[j] += j <= accepted_prefix;
      accepted[j] += j < accepted_prefix;
    }
  }
};

struct RequestStats {
  std::uint64_t prefix_restored_tokens = 0;
  std::uint64_t spec_rounds = 0;
  std::uint64_t ar_steps = 0;
  std::string decode_mode;
  std::string fallback_reason;
  std::uint64_t prefix_created_tokens = 0;
  PrefixCheckpointKind matched_checkpoint_kind =
      PrefixCheckpointKind::SessionAnchor;
  std::int32_t slot_id = -1;
  double prefill_tps = 0.0;
  std::uint64_t prefill_computed_tokens = 0;
  std::uint64_t draft_proposed = 0;
  std::uint64_t draft_accepted = 0;
  std::uint64_t draft_committed = 0;
  std::uint32_t draft_first_projected = 0;
  std::uint32_t draft_first_reused = 0;
  std::uint32_t max_verify_rows = 0;
  std::uint64_t packed_verify_rounds = 0;
  std::uint64_t grouped_verify_rounds = 0;
  std::uint64_t async_commits = 0;
  double speculative_wall_ms = 0.0;
  double draft_wall_ms = 0.0;
  double verify_wall_ms = 0.0;
  double selector_wall_ms = 0.0;
  double replay_wall_ms = 0.0;
  DraftPositionStats draft_positions;
  DraftPositionStats first_draft_positions;
  DraftPositionStats thinking_draft_positions;
  double prefix_payload_cpu_ms = 0.0;
};

struct TokenLogprobEntry {
  std::int32_t token_id = 0;
  float logprob = 0.0F;
};

struct TokenLogprobStep {
  std::int32_t token_id = 0;
  float logprob = 0.0F;
  std::vector<TokenLogprobEntry> top_logprobs;
};

struct TokenEvent {
  std::uint64_t request_id = 0;
  std::vector<std::int32_t> tokens;
  std::vector<TokenLogprobStep> logprobs;
  EventKind kind = EventKind::tokens;
  std::string finish_reason;
  std::string error;
  std::optional<RequestStats> request_stats;
};

struct CapacityReport {
  std::int32_t max_concurrency = 1;
  std::int32_t active_requests = 0;
  std::int32_t queued_requests = 0;
  bool accepting = true;
};

struct StatsReport {
  std::uint64_t submitted = 0;
  std::uint64_t completed = 0;
  std::uint64_t aborted = 0;
  std::uint64_t failed = 0;
  std::uint64_t emitted_tokens = 0;
  std::string backend_kind;
  std::int32_t max_context = 0;
  std::int32_t max_concurrency = 0;
  std::string kv_dtype;
  std::string ple_residency_effective;
  std::string cached_states_effective;
  std::string ple_format;
  std::string ple_artifact_file;
  std::uint64_t ple_table_bytes = 0, ple_resident_bytes = 0, ple_rows_read = 0,
                ple_read_bytes = 0, ple_disk_read_bytes = 0,
                ple_cache_hits = 0, ple_cache_misses = 0, ple_cache_bytes = 0;
  std::string speculative_backend;
  std::uint32_t max_draft_tokens = 0;
  // Execution identity is independent of native transport and artifact size.
  // "control_fixture" never qualifies as Qwen model execution.
  std::string model_execution_kind = "unverified";
  std::string sampling_contract_id;
  std::string numeric_contract_id;
  std::string chunk_policy_id;
  std::string execution_identity_id;
  std::string compiled_execution_source_id;
  std::string kernel_bundle_id;
  std::string batch_execution_kind;

  // Cumulative real AR observations. GPU totals require complete feedback:
  // ar_gpu_timed_steps == ar_steps > 0.
  std::uint64_t batch_submissions = 0;
  std::uint64_t batch_rows = 0;
  std::uint64_t batch_fallback_steps = 0;
  std::vector<std::uint64_t> batch_size_counts =
      std::vector<std::uint64_t>(9);
  std::vector<std::uint64_t> batch_width_counts =
      std::vector<std::uint64_t>(9);
  std::uint64_t batched_ar_steps = 0;
  std::uint64_t batched_verify_rounds = 0;
  double batch_gpu_ms = 0.0;
  std::uint64_t batch_sampler_icb_replays = 0;
  std::uint64_t batch_sampling_host_read_bytes = 0;
  std::uint64_t batch_compact_fallback_rows = 0;
  std::uint64_t shared_head_projection_calls = 0;
  std::uint64_t shared_head_multirow_calls = 0;
  std::uint64_t shared_head_projection_rows = 0;
  double shared_head_projection_gpu_ms = 0.0;
  std::uint32_t actual_b = 1;
  std::uint32_t actual_w = 1;
  std::uint64_t prefix_hits = 0;
  std::uint64_t prefix_partial_hits = 0;
  std::uint64_t prefix_misses = 0;
  std::uint64_t prefix_evictions = 0;
  std::uint64_t prefix_restored_tokens = 0;
  std::uint64_t ar_steps = 0;
  std::uint64_t ar_gpu_timed_steps = 0;
  std::uint64_t ar_layer_calls = 0;
  std::uint64_t ar_host_read_bytes = 0;
  double ar_prefill_gpu_ms = 0.0;
  double ar_decode_gpu_ms = 0.0;
  std::uint64_t spec_rounds = 0;
  std::uint64_t spec_draft_v1_rounds = 0;
  std::uint64_t spec_draft_v2_rounds = 0;
  // Wall phases: draft, verify, sampling, Replay/commit, publish, control/queue gap.
  std::uint64_t spec_cost_completed_rounds = 0;
  std::uint64_t spec_cost_aborted_rounds = 0;
  std::uint64_t spec_cost_committed_tokens = 0;
  double spec_cost_round_wall_ms = 0.0;
  std::vector<double> spec_cost_phase_wall_ms = std::vector<double>(6);
  std::vector<std::uint64_t> spec_cost_depth_rounds = std::vector<std::uint64_t>(8);
  std::vector<std::uint64_t> spec_cost_depth_committed_tokens = std::vector<std::uint64_t>(8);
  std::vector<double> spec_cost_depth_wall_ms = std::vector<double>(8);
  std::uint64_t spec_gpu_timed_rounds = 0;
  std::uint64_t spec_target_verify_calls = 0;
  std::uint64_t spec_replay_calls = 0;
  std::uint64_t spec_proposal_tokens = 0;
  std::uint64_t spec_accepted_tokens = 0;
  std::vector<std::uint64_t> spec_accept_hist = std::vector<std::uint64_t>(8);
  std::uint64_t spec_host_read_bytes = 0;
  std::uint64_t spec_context_rows_projected = 0;
  std::uint64_t spec_context_rows_reused = 0;
  std::uint64_t spec_context_rows_launched = 0;
  std::uint64_t short_matrix_calls = 0;
  std::uint64_t short_lane_calls = 0;
  double spec_draft_gpu_ms = 0.0;
  double spec_verify_gpu_ms = 0.0;
  // GPU distribution/acceptance pass after the single target forward.
  double spec_verify_selector_gpu_ms = 0.0;
  double spec_commit_gpu_ms = 0.0;
  std::string artifact_id;
  std::string route_table_id;
  std::uint32_t actual_t = 0;
  std::uint32_t actual_m = 0;
  std::uint32_t actual_k = 0;
  std::string kernel_family;
  std::string fallback_reason;
  std::uint64_t spec_search_gated_rounds = 0;
  std::uint64_t spec_search_probe_rounds = 0;
  std::uint64_t spec_ple_async_chain_rounds = 0;
  std::uint64_t spec_forced_draft_skip_rounds = 0;
  std::uint64_t spec_forced_draft_skip_tokens = 0;
  std::uint64_t prefix_shared_hits = 0;
  std::uint64_t prefix_pinned_entries = 0;
  std::uint64_t prefix_cache_used_bytes = 0;
  std::uint64_t prefix_cache_pinned_bytes = 0;
  std::uint64_t prefix_cache_warm_bytes = 0;
  std::uint64_t prefix_cache_budget_bytes = 0;
  std::uint64_t prefix_cache_elastic_ceiling_bytes = 0;
  std::uint64_t prefix_cache_entries = 0;
  bool prefix_cache_elastic_enabled = false;
  std::uint64_t contended_prefill_chunks = 0;
  std::uint64_t packed_batch_calls = 0;
  std::uint64_t packed_batch_tokens = 0;
  std::uint64_t packed_mixed_batch_calls = 0;
  std::uint64_t packed_mixed_batch_tokens = 0;
  std::uint64_t packed_mtp_classifier_calls = 0;
  std::string lora_adapter;
  std::string lora_mode;
  std::uint64_t lora_buffer_bytes = 0;
  std::uint32_t lora_adapted_layers = 0;

  std::string prefill_linear_mode = "bf16";
  std::string prefill_linear_mode_effective = "bf16";
  bool prefill_linear_fallback = false;
  std::string prefill_linear_fallback_reason;
  std::string model_quant_format;
  std::string prefill_attention_mode = "exact_nax";
  bool prefill_sparse_minference = false;
  bool prefill_sparse_minference_effective = false;
  std::string prefill_sparse_minference_inactive_reason;
  bool prefill_cache_blend = false;
  std::string prefill_ane_mode = "off";
  std::string prefill_ane_mode_effective = "off";
  std::string prefill_ane_inactive_reason;
  bool prefill_ane_offload = false;
  bool prefill_ane_active = false;
  double prefill_ane_split_alpha = 0.0;
  std::uint64_t prefill_w4a8_tokens = 0;
  std::uint64_t prefill_w4a4_tokens = 0;
  std::uint64_t prefill_sage2_tokens = 0;
  std::uint64_t prefill_minference_blocks_skipped = 0;
  std::uint64_t prefill_minference_blocks_total = 0;
  std::uint64_t prefill_cache_blend_hit_tokens = 0;
  std::uint64_t prefill_cache_blend_recomputed_tokens = 0;
  std::uint64_t prefill_ane_offload_tokens = 0;
  std::uint64_t prefill_ane_fallback_tokens = 0;

  // Old SPI providers may report activity without reporting an effective mode.
  // Keep field presence independent of the default values used by existing callers.
  bool prefill_ane_effective_reported = false;
  bool prefill_ane_active_reported = false;
  bool prefill_ane_reason_reported = false;

  std::string kv_arch_adapter;
  std::string kv_accel_mode = "off";
  std::string kv_accel_mode_effective = "off";
  bool kv_accel_active = false;
  std::string kv_accel_inactive_reason;
  std::uint64_t kv_active_pages = 0;
  std::uint64_t kv_evicted_pages_total = 0;
  std::uint64_t kvmem_offloaded_bytes = 0;
  std::uint64_t kvmem_written_bytes_total = 0;
  std::uint64_t kvmem_recalled_pages_total = 0;
  std::uint64_t kvmem_session_restores_total = 0;
  std::uint64_t kvmem_bytes_read_total = 0;
  std::uint64_t kvmem_sparse_kv_bytes_read_total = 0;
  std::uint64_t kvmem_sparse_kv_bytes_full_total = 0;

  bool kv_arch_adapter_reported = false;
  bool kv_accel_effective_reported = false;
  bool kv_accel_active_reported = false;
  bool kv_accel_reason_reported = false;
  bool kv_accel_counters_reported = false;

  std::string rope_scaling_mode = "off";
  double rope_yarn_factor_effective = 1.0;
  bool rope_yarn_active = false;
  std::uint64_t kv_physical_pool_pages = 0;
  std::uint64_t kv_logical_max_pages = 0;

  bool rope_scaling_mode_reported = false;
  bool rope_yarn_effective_reported = false;
  bool rope_yarn_active_reported = false;
  bool kv_pool_geometry_reported = false;

  double nvme_index_load_ms = 0.0;
  std::uint64_t nvme_index_entries = 0;
  std::uint64_t mtp_shared_kv_pages = 0;

  std::uint64_t kv_l1_parked_pages = 0;
  std::uint64_t kv_l1_recalled_pages_total = 0;
  std::uint64_t uma_pinned_bytes = 0;
  std::uint64_t uma_warm_reclaimable_bytes = 0;
  std::uint64_t uma_free_headroom_bytes = 0;

  // [VISION:Qwen-VL] Multimodal capability and per-model pixel budget.
  bool has_vision = false;
  std::int64_t vision_max_pixels = 0;
  std::uint64_t vision_weight_bytes = 0;
  std::uint64_t vision_feature_cache_used_bytes = 0;
  std::uint64_t vision_feature_cache_budget_bytes = 0;
  std::uint64_t vision_feature_cache_entries = 0;
  std::int32_t image_token_id = -1;
  std::int32_t vision_start_token_id = -1;
  std::int32_t vision_end_token_id = -1;

  // Streaming slot expansion & UMA headroom telemetry.
  std::int32_t configured_max_concurrency = 1;
  std::int32_t ready_slots = 1;
  std::int32_t building_slots = 0;
  bool slot_memory_capped = false;
  std::uint64_t slot_shortfall_bytes = 0;
  std::uint64_t per_extra_slot_bytes = 0;
  std::string slot_capacity_warning;
  bool slot_recommend_mmap_ple = false;
  std::vector<ExternalMemoryProcess> top_external_processes;
};

using RuntimeStats = StatsReport;

[[nodiscard]] constexpr PrefillAneMode
effective_load_prefill_ane_mode(const LoadOptions &options) noexcept {
  return effective_requested_prefill_ane_mode(options.prefill_ane_mode,
                                              options.prefill_ane_offload);
}

inline void append_prefill_execution_identity_fields(
    const LoadOptions &options,
    std::map<std::string, std::string> &execution_fields,
    std::optional<PrefillLinearMode> effective_linear_mode = std::nullopt) {
  const PrefillLinearMode linear_mode =
      effective_linear_mode.value_or(options.prefill_linear_mode);
  if (linear_mode != PrefillLinearMode::BFloat16) {
    execution_fields.emplace("prefill_linear_mode",
                             prefill_linear_mode_to_string(linear_mode));
  }
  if (options.prefill_attention_mode != PrefillAttentionMode::ExactNax) {
    execution_fields.emplace(
        "prefill_attention_mode",
        prefill_attention_mode_to_string(options.prefill_attention_mode));
    if (options.prefill_sparse_minference) {
      execution_fields.emplace("prefill_sparse_minference", "1");
    }
  }
  const PrefillAneMode ane_mode = effective_load_prefill_ane_mode(options);
  if (ane_mode != PrefillAneMode::Off) {
    execution_fields.emplace("prefill_ane_mode",
                             prefill_ane_mode_to_string(ane_mode));
  }
}

inline void populate_prefill_config_stats(const LoadOptions &options,
                                          StatsReport &stats) {
  const PrefillAneMode ane_mode = effective_load_prefill_ane_mode(options);
  stats.prefill_linear_mode =
      prefill_linear_mode_to_string(options.prefill_linear_mode);
  stats.prefill_linear_mode_effective = stats.prefill_linear_mode;
  stats.prefill_linear_fallback = false;
  stats.prefill_linear_fallback_reason.clear();
  stats.prefill_attention_mode =
      prefill_attention_mode_to_string(options.prefill_attention_mode);
  stats.prefill_sparse_minference = options.prefill_sparse_minference;
  stats.prefill_sparse_minference_effective =
      prefill_sparse_minference_is_effective(options.prefill_attention_mode,
                                             options.prefill_sparse_minference);
  stats.prefill_sparse_minference_inactive_reason =
      (options.prefill_sparse_minference &&
       !stats.prefill_sparse_minference_effective)
          ? std::string("requires_sage2")
          : std::string{};
  stats.prefill_cache_blend = options.prefill_cache_blend;
  stats.prefill_ane_mode = prefill_ane_mode_to_string(ane_mode);
  stats.prefill_ane_offload = (ane_mode != PrefillAneMode::Off);
}

[[nodiscard]] inline KvAccelConfig
load_options_kv_accel_config(const LoadOptions &options) noexcept {
  return KvAccelConfig{
      .mode = options.kv_accel_mode,
      .actkv_budget_tokens = options.actkv_budget_tokens,
      .actkv_reserve_tokens = options.actkv_reserve_tokens,
      .actkv_sink_pages = options.actkv_sink_pages,
      .actkv_adaptive_budget = options.actkv_adaptive_budget,
      .actkv_lrfu_decay = options.actkv_lrfu_decay,
      .kvmem_disk_path = options.kvmem_disk_path,
      .kvmem_disk_gb = options.kvmem_disk_gb,
      .kvmem_recall_top_pages = options.kvmem_recall_top_pages,
  };
}

inline void append_kv_accel_execution_identity_fields(
    const LoadOptions &options,
    std::map<std::string, std::string> &execution_fields) {
  if (options.kv_accel_mode == KvAccelMode::off) {
    return;
  }
  execution_fields.emplace("kv_accel_mode",
                           kv_accel_mode_to_string(options.kv_accel_mode));
  if (kv_accel_uses_actkv(options.kv_accel_mode)) {
    execution_fields.emplace("actkv_budget_tokens",
                             std::to_string(options.actkv_budget_tokens));
    execution_fields.emplace("actkv_reserve_tokens",
                             std::to_string(options.actkv_reserve_tokens));
    execution_fields.emplace("actkv_sink_pages",
                             std::to_string(options.actkv_sink_pages));
    execution_fields.emplace("actkv_adaptive_budget",
                             options.actkv_adaptive_budget ? "1" : "0");
    execution_fields.emplace("actkv_lrfu_decay",
                             std::to_string(std::bit_cast<std::uint32_t>(
                                 options.actkv_lrfu_decay)));
    execution_fields.emplace("kvmem_recall_top_pages",
                             std::to_string(options.kvmem_recall_top_pages));
  }
}

inline void populate_kv_accel_config_stats(const LoadOptions &options,
                                           StatsReport &stats) {
  stats.kv_accel_mode = kv_accel_mode_to_string(options.kv_accel_mode);
  stats.kv_accel_mode_effective = "off";
  stats.kv_accel_active = false;
  stats.kv_accel_inactive_reason.clear();
}

[[nodiscard]] inline RopeScalingConfig
load_options_rope_scaling_config(const LoadOptions &options) noexcept {
  return RopeScalingConfig{
      .mode = options.rope_scaling_mode,
      .yarn_factor = static_cast<float>(options.rope_yarn_factor),
      .original_max_position_embeddings =
          options.rope_yarn_original_max_position_embeddings,
      .beta_fast = static_cast<float>(options.rope_yarn_beta_fast),
      .beta_slow = static_cast<float>(options.rope_yarn_beta_slow),
      .mscale = static_cast<float>(options.rope_yarn_mscale),
  };
}

inline void append_rope_scaling_execution_identity_fields(
    const LoadOptions &options,
    std::map<std::string, std::string> &execution_fields) {
  if (options.rope_scaling_mode == RopeScalingMode::off) {
    return;
  }
  execution_fields.emplace("rope_scaling_mode",
                           rope_scaling_mode_to_string(options.rope_scaling_mode));
  if (options.rope_yarn_factor > 0.0) {
    execution_fields.emplace(
        "rope_yarn_factor",
        std::to_string(std::llround(options.rope_yarn_factor * 1'000'000.0)));
  }
  if (options.rope_yarn_original_max_position_embeddings > 0U) {
    execution_fields.emplace(
        "rope_yarn_orig_max",
        std::to_string(options.rope_yarn_original_max_position_embeddings));
  }
  execution_fields.emplace(
      "rope_yarn_beta_fast",
      std::to_string(std::llround(options.rope_yarn_beta_fast * 1'000'000.0)));
  execution_fields.emplace(
      "rope_yarn_beta_slow",
      std::to_string(std::llround(options.rope_yarn_beta_slow * 1'000'000.0)));
  if (options.rope_yarn_mscale > 0.0) {
    execution_fields.emplace(
        "rope_yarn_mscale",
        std::to_string(std::llround(options.rope_yarn_mscale * 1'000'000.0)));
  }
}

inline void populate_rope_scaling_config_stats(const LoadOptions &options,
                                               StatsReport &stats) {
  stats.rope_scaling_mode =
      rope_scaling_mode_to_string(options.rope_scaling_mode);
  stats.rope_yarn_factor_effective = 1.0;
  stats.rope_yarn_active = false;
  stats.kv_logical_max_pages =
      options.max_context > 0
          ? (static_cast<std::uint64_t>(options.max_context) + 63ULL) / 64ULL
          : 0ULL;
  stats.rope_scaling_mode_reported = true;
}

struct FakeBackendOptions {
  std::int32_t event_batch_size = 1;
  std::int32_t step_delay_us = 0;
  std::int32_t fail_after_tokens = -1;
  bool fail_before_first = false;
  std::int32_t vocab_size = 248320;
};

} // namespace omlx::m5
