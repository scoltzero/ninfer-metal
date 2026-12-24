#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "omlx_m5/kv_accel.h"
#include "omlx_m5/layer_schedule.h"
#include "omlx_m5/materialization.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/row_exact.h"
#include "omlx_m5/types.h"
#include "omlx_m5/vocab.h"
#include "omlx_m5/attention.h"

namespace omlx::m5 {

namespace detail {
class ChunkBlendCache;
struct BlendSegmentConfig;
} // namespace detail

class KvPagePool;
class NvmeSparseKvReader;
class QwenForward;
struct QwenMergedLoraOverrides;
struct QwenBypassLoraRuntime;

enum class PrefillWorkspaceMode : std::uint8_t {
  Performance = 0, // "performance" (default: Dense 2048 / MoE 4096)
  Balanced = 1,    // "balanced" (Dense 1024 / MoE 2048)
  Memory = 2,      // "memory" (Dense 512 / MoE 1024)
};

[[nodiscard]] constexpr const char *
prefill_workspace_mode_to_string(PrefillWorkspaceMode mode) noexcept {
  switch (mode) {
  case PrefillWorkspaceMode::Performance:
    return "performance";
  case PrefillWorkspaceMode::Balanced:
    return "balanced";
  case PrefillWorkspaceMode::Memory:
    return "memory";
  }
  return "performance";
}

[[nodiscard]] constexpr const char *
to_string(PrefillWorkspaceMode mode) noexcept {
  return prefill_workspace_mode_to_string(mode);
}

[[nodiscard]] constexpr std::optional<PrefillWorkspaceMode>
try_parse_prefill_workspace_mode(std::string_view value) noexcept {
  if (detail::ascii_iequals(value, "performance")) {
    return PrefillWorkspaceMode::Performance;
  }
  if (detail::ascii_iequals(value, "balanced")) {
    return PrefillWorkspaceMode::Balanced;
  }
  if (detail::ascii_iequals(value, "memory")) {
    return PrefillWorkspaceMode::Memory;
  }
  return std::nullopt;
}

[[nodiscard]] inline PrefillWorkspaceMode
parse_prefill_workspace_mode(std::string_view value) {
  if (const auto parsed = try_parse_prefill_workspace_mode(value)) {
    return *parsed;
  }
  throw std::invalid_argument(
      "prefill_workspace_mode must be 'performance', 'balanced', or "
      "'memory', got: " +
      std::string(value));
}

struct QwenPrefillOptions {
  PrefillLinearMode linear_mode = PrefillLinearMode::BFloat16;
  PrefillAttentionMode attention_mode = PrefillAttentionMode::ExactNax;
  bool sparse_minference = false;
  bool cache_blend = false;
  bool ane_offload = false;
  PrefillAneMode ane_mode = PrefillAneMode::Off;
  std::string artifact_digest;
  // Optional override for Dual-ANE fixed chunk tokens (0 => mode default).
  std::uint32_t ane_chunk_tokens = 0;
  // Optional KV acceleration config (default off = zero behavior/perf change).
  KvAccelConfig kv_accel_config = {};
  bool kv_accel_nvme_ready = false;
  // Optional Dynamic/Static YaRN RoPE scaling config (default off = 0-ULP).
  RopeScalingConfig rope_scaling_config = {};
  // When true and kv_pool_pages > 0, decouples physical UMA page slabs & split
  // workspaces from logical max_context pages (512K/1M small-UMA streaming).
  bool allow_decoupled_kv_pool = false;
  PrefillWorkspaceMode workspace_mode = PrefillWorkspaceMode::Performance;
  // Qwen4 DFlash2 feature tap mode: 0=Auto (H=2048,E=256 -> L+1 post-PLE attn_hc_read;
  // Flash-Next H=2560,E=512 -> 4-stream HC mean), 1=HcStreamMean, 2=PostPleAttnHcReadLPlus1.
  std::uint8_t dflash2_qwen4_tap_mode = 0;
  std::uint64_t physical_memory_override_bytes = 0;
  // Optional cap on cyclic feature_history ring rows (0 => default min(max_ctx, 4096)).
  std::uint32_t feature_ring_rows = 0;
  // Optional dynamic shared KV slab upper bound in physical pages (0 => fixed at initial size).
  std::uint32_t max_kv_pool_pages = 0;
  // Defer Tree16 verify buffer allocation & profile compilation until solo B=1
  // straggler activation via QwenForward::ensure_tree_verify_ready().
  bool defer_tree_verify_init = false;
  // When true (and MTP is disabled so full-row trunk_hidden_buffer() is not
  // consumed), prune Qwen4 Layer L-1 dead-row MLP work during prefill:
  // - trunk_only chunks skip Layer L-1 mlp_hc_read + mlp + hc_write entirely.
  // - final chunks with extract_last_row_head (capacity > 1) inject only the
  //   last active row (p.rows - 1) into row 0 and execute Layer L-1 mlp at M=1.
  // Default false keeps standalone QwenForward tests inspecting all rows of
  // hc_hidden / trunk_hidden_buffer() 100% unchanged.
  bool allow_qwen4_last_layer_prune = false;
  // [MODEL:Muse-Glimmer-1.5-30B] Opt-in Layer L-1 dead-row MLP prune for
  // production serving (default false keeps standalone inspect_tensors/PPL
  // callers scoring full-row hidden[0..t-1] intact).
  bool allow_muse_last_layer_prune = false;
  // [MODEL:Qwen4-35B-A3B] Stage 7C (opt-in): store cached GDN fp32 recurrent
  // states as block-32 symmetric int8 + bf16 scale. Default false = exact.
  bool cached_states_int8 = false;
};

struct QwenPrefillTelemetry {
  std::uint64_t prefill_w4a8_tokens = 0;
  std::uint64_t prefill_w4a4_tokens = 0;
  std::uint64_t prefill_sage2_tokens = 0;
  std::uint64_t prefill_minference_blocks_skipped = 0;
  std::uint64_t prefill_minference_blocks_total = 0;
  bool prefill_ane_active = false;
  std::string prefill_ane_mode_effective = "off";
  std::string prefill_ane_inactive_reason;
  double prefill_ane_split_alpha = 0.0;
  std::uint64_t prefill_ane_offload_tokens = 0;
  std::uint64_t prefill_ane_fallback_tokens = 0;
  std::uint64_t prefill_cache_blend_hit_tokens = 0;
  std::uint64_t prefill_cache_blend_recomputed_tokens = 0;
};

// P02-TF controls Linear arithmetic only. Attention/GDN/sampling qualification
// is separate; selecting this does not claim a whole-Program exact contract.
enum class LinearNumericPolicy { Legacy, RowExactPortableV1 };

enum class QwenKvDtype { BF16, Affine4Group128 };

struct QwenBufferPlan {
  std::string name;
  std::uint64_t bytes = 0;
  bool state = false;
  bool clear_on_reset = false;
};

struct QwenForwardMemoryPlan {
  std::vector<QwenBufferPlan> buffers;
  std::uint64_t workspace_bytes = 0;
  std::uint64_t state_bytes = 0;
  std::uint64_t largest_buffer_bytes = 0;
  std::uint64_t sage2_kv_workspace_bytes = 0;
  std::uint32_t feature_ring_rows = 0;
  std::uint32_t workspace_rows = 1024;
  [[nodiscard]] std::uint64_t buffer_bytes() const;
};

// [MODEL:Qwen3.8-Flash-Next] Allow 8192-row primary prefill workspace on >=192 GiB UMA hosts.
[[nodiscard]] bool qwen_allow_8k_prefill_workspace(
    const QwenModelConfig &config,
    std::uint64_t physical_memory_bytes = 0) noexcept;

// The same allocation list is consumed by the executor and the preflight.
[[nodiscard]] std::uint32_t resolve_qwen_primary_workspace_rows(
    std::uint32_t max_context, bool inspect_tensors = false,
    bool sparse_moe = false,
    PrefillWorkspaceMode workspace_mode =
        PrefillWorkspaceMode::Performance,
    bool allow_8k_workspace = false) noexcept;

[[nodiscard]] QwenForwardMemoryPlan
plan_qwen_forward_memory(const QwenModelConfig &, std::uint32_t max_context,
                         std::uint32_t feature_count = 0,
                         bool inspect_routes = false, bool speculative = false,
                         bool split_attention = false,
                         bool position_sampling = false,
                         bool exact_attention = false,
                         bool inspect_tensors = false,
                         std::uint32_t feature_ring_rows = 0,
                         std::uint32_t workspace_rows = 1024,
                         bool affine4_kv = false,
                         std::uint32_t kv_pool_pages = 0,
                         bool flash_nax_prefill = false,
                         bool enable_w4a8_workspace = false,
                         bool enable_minference_workspace = false,
                         bool enable_sage2_kv_workspace = false,
                         bool enable_w4a4_workspace = false,
                         bool allow_decoupled_kv_pool = false);

struct QwenLoadBudget {
  std::uint64_t required_bytes = 0;
  std::uint64_t available_bytes = 0;
  // Reservation, not a measured allocation: pipelines, ICBs and parameter
  // tables.
  std::uint64_t runtime_reserve_bytes = 64ULL * 1024 * 1024;
  bool fits = false;
};
[[nodiscard]] QwenLoadBudget qwen_load_budget(std::uint64_t weight_bytes,
                                              const QwenForwardMemoryPlan &,
                                              std::uint64_t recommended_bytes,
                                              std::uint64_t allocated_bytes);

struct QwenProfileStage {
  std::string name;
  std::uint32_t dispatch_count = 0;
};
struct QwenProfileWeightRoute {
  std::string stage, object, format, library, function, family, source,
      fallback_reason;
  std::uint32_t n = 0, k = 0, capacity = 0;
  MetalDispatchSize grid, threads_per_threadgroup;
  std::string numeric_contract_id = "legacy_route_v1";
  std::string row_exact_group = {};
  bool row_exact_eligible = false;
};
// P12 exact diagnostic only. Never a production fallback threshold.
struct QwenMoeRouteOverride {
  std::string object, format, layout, choice;
  std::uint32_t n = 0, k = 0, capacity = 0;
};
// Diagnostic A/B on one exact weight and one installed profile. The override
// requires Apple10+ and cannot silently change another shape or width.
struct QwenLinearRouteOverride {
  std::string object, format, choice;
  std::uint32_t n = 0, k = 0, capacity = 0;
};
struct QwenProfileDescription {
  std::uint32_t capacity = 0;
  bool verify = false;
  std::uint64_t dispatch_count = 0;
  std::uint64_t barrier_count = 0;
  std::vector<QwenProfileStage> stages;
  std::vector<QwenProfileWeightRoute> weights;
  bool split_attention = false;
  std::uint32_t split_count = 0;
  std::uint32_t context_envelope = 0;
  std::uint64_t split_workspace_bytes = 0;
  std::string attention_kernel, attention_merge_kernel;
  MetalDispatchSize attention_grid, attention_merge_grid;
  std::string numeric_contract_id = "legacy_route_v1";
  bool whole_program_row_exact_qualified = false;
  std::string sampling_contract_id = "legacy_rejection_v1";
  std::string attention_numeric_contract_id = "legacy_attention_v1";
  bool attention_row_exact_eligible = false;
  std::string gdn_numeric_contract_id = "gdn.sequential.simd32.f32_state.conv_bf16.v1";
  bool gdn_row_exact_eligible = false;
};
struct QwenStageTiming {
  std::string stage;
  double gpu_ms = 0.0, wall_ms = 0.0;
  std::uint64_t dispatch_count = 0;
};

struct QwenMoeRouteSnapshot {
  std::uint32_t layer = 0, tokens = 0, start_position = 0;
  std::uint64_t readback_bytes = 0;
  std::vector<std::uint32_t> expert_ids;
  std::vector<std::uint16_t> scores_bf16;
};

struct QwenForwardResult {
  std::uint32_t token = 0;
  std::uint32_t tokens = 0;
  std::uint32_t executed_layers = 0;
  std::uint64_t host_read_bytes = 0;
  std::uint32_t short_matrix_calls = 0;
  std::uint32_t short_lane_calls = 0;
  bool ar_feed_diverged = false;
  MetalSubmission submission;
  // Diagnostic ICB range replay adds a commit per stage. These timings are not
  // interchangeable with the normal one-commit production profile.
  std::vector<QwenStageTiming> stage_timings;
  // Populated only by explicit numerical inspection; serving reads one token.
  std::vector<float> hidden;
  std::vector<float> logits;
  std::vector<float> layer_features;
  // Explicit inspection of the last GDN call's scratch tensors.
  std::map<std::string, std::vector<float>> gdn_inspection;
  std::vector<std::uint32_t> layer_routes;
  std::vector<float> router_logits;
  std::vector<float> router_scores;
  // Populated only when OMLX_M5_Q4_DEBUG_MOE_UNIQUE=1 on Qwen4-35B-A3B.
  std::vector<std::uint16_t> moe_unique_experts_per_layer;
  QwenPrefillTelemetry prefill_delta;
};

// A complete, committed C1 continuation. The KV lease pins GPU pages;
// recurrent and feature bytes are bounded host snapshots. Only the owning
// QwenForward may restore or release it via restore()/release(), before that
// owner is destroyed; cross-slot COW sharing uses restore_shared() or
// QwenSharedPrefixState.
struct QwenContinuation {
  std::string execution_identity;
  std::string payload_digest;
  std::uint64_t owner_id = 0;
  std::uint32_t position = 0;
  std::int64_t mrope_position_delta = 0;
  std::uint64_t kv_lease = 0;
  std::vector<std::vector<std::byte>> recurrent;
  std::vector<std::byte> feature_history;
  std::uint64_t accounted_bytes = 0;
};

// Zero-move UMA-resident C1 continuation: GDN recurrent states and active
// feature_history live in a single pooled MTLStorageModeShared GPU MetalBuffer
// copied via one GPU command buffer (zero CPU memcpy, zero software SHA-256),
// while KV pages are retained in KvPagePool by zero-copy physical page lease.
struct QwenUmaContinuation {
  std::string execution_identity;
  std::uint64_t owner_id = 0;
  std::uint64_t uma_epoch_id = 0;
  std::uint64_t source_feature_epoch = 0;
  std::uint32_t position = 0;
  std::int64_t mrope_position_delta = 0;
  std::uint32_t active_kv_tokens = 0;
  bool dense_history = true;
  std::uint64_t kv_lease = 0;
  std::vector<std::uint32_t> kv_pages;
  std::vector<std::uint32_t> kv_page_rope_positions;
  std::vector<KvParkedPage> kv_l1_parked_pages;
  std::vector<ColdKvPageSummary> kv_evicted_summaries;
  std::uint64_t recurrent_bytes = 0;
  std::uint64_t feature_bytes = 0;
  std::uint64_t slab_bytes = 0;
  std::shared_ptr<MetalBuffer> uma_slab;
  std::uint64_t accounted_bytes = 0;
  bool cached_states_int8 = false;
};

struct QwenSharedPrefixState {
  std::string execution_identity;
  std::uint32_t position = 0;
  std::int64_t mrope_position_delta = 0;
  std::vector<std::uint32_t> kv_pages;
  std::vector<std::vector<std::byte>> kv_blocks;
  std::vector<std::vector<std::byte>> recurrent;
  std::vector<std::byte> feature_history;
  std::uint64_t accounted_bytes = 0;
};

struct PackedSlotSlice {
  QwenForward *slot_program = nullptr;
  std::uint32_t slot_index = 0;
  std::span<const std::uint32_t> tokens{};
  GpuSamplingOptions sampling{};
  bool verify = false;
};

struct PackedBatchResult {
  MetalSubmission submission;
  std::vector<QwenForwardResult> slot_results;
  std::uint64_t sampling_host_read_bytes = 0;
  std::uint32_t compact_fallback_rows = 0;
};
using QwenPackedBatchResult = PackedBatchResult;

struct PackedVerifyGpuSlice {
  QwenForward *slot_program = nullptr;
  std::uint32_t slot_index = 0;
  std::uint32_t width = 0;
  GpuSamplingOptions sampling{};
};

struct QwenConcMicroTree4Buffers {
  MetalBuffer *rope_positions = nullptr;
  MetalBuffer *slot_tree_masks = nullptr;
  MetalBuffer *slot_tree_meta = nullptr;
  MetalBuffer *accepted_path_slots = nullptr;
};

struct QwenPreparedPackedVerify {
  MetalIcbProfile *icb = nullptr;
  std::uint32_t capacity = 0;
  std::uint32_t total_m = 0;
  std::uint32_t short_matrix_calls = 0;
  std::uint32_t short_lane_calls = 0;
  bool use_packed_verify_logits = false;
  std::optional<std::uint32_t> ple_split_index;
  std::vector<QwenForward *> slot_programs;
  std::vector<std::uint32_t> widths;
  std::vector<std::uint32_t> row_offsets;
};

struct PackedPleAnchorHint {
  std::array<std::uint32_t, 4> prior{};
  std::uint32_t prior_len = 0;
  std::uint32_t anchor = 0;
};

// One prepared row in a P10 multi-invocation command buffer. Destruction
// rolls back a reserved KV append if the batch was not completed.
class QwenPreparedStep final {
public:
  QwenPreparedStep(QwenPreparedStep &&) noexcept;
  QwenPreparedStep &operator=(QwenPreparedStep &&) noexcept;
  QwenPreparedStep(const QwenPreparedStep &) = delete;
  QwenPreparedStep &operator=(const QwenPreparedStep &) = delete;
  ~QwenPreparedStep();
  [[nodiscard]] MetalCommandInvocation invocation() const;
  [[nodiscard]] MetalIcbProfile *icb_profile() const;
  [[nodiscard]] std::uint32_t width() const;
  [[nodiscard]] bool verifying() const;
private:
  struct Impl;
  friend class QwenForward;
  explicit QwenPreparedStep(std::unique_ptr<Impl>);
  std::unique_ptr<Impl> impl_;
};

// Move-only handle for a pipelined T=1 pure-AR GPU decode step submitted via
// replay_icb_async; destructor safely drains the in-flight submission if unharvested.
class QwenAsyncArStep final {
public:
  QwenAsyncArStep() noexcept;
  QwenAsyncArStep(QwenAsyncArStep &&) noexcept;
  QwenAsyncArStep &operator=(QwenAsyncArStep &&) noexcept;
  QwenAsyncArStep(const QwenAsyncArStep &) = delete;
  QwenAsyncArStep &operator=(const QwenAsyncArStep &) = delete;
  ~QwenAsyncArStep();
  [[nodiscard]] bool valid() const noexcept;
private:
  struct Impl;
  friend class QwenForward;
  explicit QwenAsyncArStep(std::unique_ptr<Impl>);
  std::unique_ptr<Impl> impl_;
};

// Move-only handle for a double-buffered trunk-only prefill chunk submitted via
// replay_icb_async; destructor safely drains the in-flight submission if unharvested.
class QwenAsyncPrefillStep final {
public:
  QwenAsyncPrefillStep() noexcept;
  QwenAsyncPrefillStep(QwenAsyncPrefillStep &&) noexcept;
  QwenAsyncPrefillStep &operator=(QwenAsyncPrefillStep &&) noexcept;
  QwenAsyncPrefillStep(const QwenAsyncPrefillStep &) = delete;
  QwenAsyncPrefillStep &operator=(const QwenAsyncPrefillStep &) = delete;
  ~QwenAsyncPrefillStep();
  [[nodiscard]] bool valid() const noexcept;
  [[nodiscard]] std::uint32_t width() const noexcept;
private:
  struct Impl;
  friend class QwenForward;
  explicit QwenAsyncPrefillStep(std::unique_ptr<Impl>);
  std::unique_ptr<Impl> impl_;
};

// Fixed Qwen mathematics over stored weight planes. Context and weights must
// outlive this owner. Mutable state and all profiles are private to this
// object.
class QwenForward final {
public:
  [[nodiscard]] static bool supports_config(const QwenModelConfig &config,
                                            std::string *reason = nullptr);

  QwenForward(const MetalContext &, const MaterializedModel &,
              const QwenLayerCatalog &, QwenModelConfig,
              std::uint32_t max_context,
              const std::filesystem::path &library_directory,
              std::span<const std::uint32_t> feature_layers = {},
              bool inspect_routes = false, bool speculative = false,
              std::optional<QwenLinearRouteOverride> diagnostic_override = {},
              bool enable_attention_split = false,
              bool enable_batch = false,
              std::optional<QwenMoeRouteOverride> moe_override = {},
              LinearNumericPolicy linear_policy = LinearNumericPolicy::Legacy,
              SamplingContract sampling_contract = SamplingContract::LegacyRejectionV1,
              AttentionNumericPolicy attention_policy = AttentionNumericPolicy::Legacy,
              bool inspect_tensors_workspace = false,
              std::string_view kv_dtype = "bf16",
              QwenForward *shared_primary = nullptr,
              bool enable_flash_nax_prefill = false,
              std::uint32_t kv_pool_pages = 0,
              std::shared_ptr<const QwenMergedLoraOverrides> merged_lora = nullptr,
              std::shared_ptr<const QwenBypassLoraRuntime> bypass_lora = nullptr,
              QwenPrefillOptions prefill_options = {},
              const MaterializedModel *engram_weights = nullptr);
  ~QwenForward();
  QwenForward(QwenForward &&) noexcept;
  QwenForward &operator=(QwenForward &&) noexcept;
  QwenForward(const QwenForward &) = delete;
  QwenForward &operator=(const QwenForward &) = delete;

  [[nodiscard]] QwenForwardResult run(std::span<const std::uint32_t>,
                                      const GpuSamplingOptions & = {},
                                      bool inspect_tensors = false,
                                      bool use_icb = true,
                                      bool profile_stages = false,
                                      bool verify_parity_t1 = false);
  struct QwenMultimodalPrefillInput {
    const MetalBuffer *vision_embeds = nullptr;
    std::uint32_t total_visual_tokens = 0;
    std::span<const std::int32_t> chunk_vision_token_idx{};
    std::span<const std::int32_t> full_mrope_pos_3xt{};
    std::uint32_t full_prompt_tokens = 0;
  };
  [[nodiscard]] QwenForwardResult run_multimodal_prefill_chunk(
      std::span<const std::uint32_t> tokens,
      const QwenMultimodalPrefillInput &mm,
      const GpuSamplingOptions &sampling = {}, bool trunk_only = false);
  void set_mrope_position_delta(std::int64_t delta) noexcept;
  [[nodiscard]] std::int64_t mrope_position_delta() const noexcept;

  [[nodiscard]] QwenForwardResult
  run_trunk(std::span<const std::uint32_t> tokens, bool use_icb = true);
  [[nodiscard]] QwenForwardResult run_blend_prefill(
      std::span<const std::uint32_t> prompt, std::uint32_t prefix_tokens,
      detail::ChunkBlendCache &blend_cache, std::uint64_t model_exec_hash,
      const GpuSamplingOptions &sampling = {}, bool inspect_tensors = false,
      const detail::BlendSegmentConfig *seg_cfg = nullptr);
  [[nodiscard]] QwenPrefillTelemetry prefill_telemetry() const noexcept;
  [[nodiscard]] bool ane_offload_active() const noexcept;
  [[nodiscard]] PrefillAneMode ane_mode_effective() const noexcept;
  [[nodiscard]] std::string_view ane_inactive_reason() const noexcept;
  [[nodiscard]] double ane_split_alpha() const noexcept;
  [[nodiscard]] std::uint32_t ane_chunk_tokens() const noexcept;
  [[nodiscard]] bool cache_blend_eligible() const noexcept;
  [[nodiscard]] bool can_pipeline_prefill(std::size_t count) const noexcept;
  [[nodiscard]] QwenAsyncPrefillStep
  enqueue_prefill_step(std::span<const std::uint32_t> tokens);
  [[nodiscard]] QwenForwardResult
  finish_prefill_step(QwenAsyncPrefillStep &&step);
  void drain_prefill_step(QwenAsyncPrefillStep &&step);
  [[nodiscard]] bool
  can_pipeline_ar(const GpuSamplingOptions &sampling) const noexcept;
  [[nodiscard]] std::uint32_t ar_virtual_position() const noexcept;
  [[nodiscard]] std::uint32_t ar_rollback_distance() const noexcept;
  [[nodiscard]] QwenAsyncArStep
  enqueue_ar_step(const GpuSamplingOptions &sampling, bool seed_first = false,
                  std::uint32_t first_token = 0);
  [[nodiscard]] QwenForwardResult finish_ar_step(QwenAsyncArStep &&step);
  void drain_ar_step(QwenAsyncArStep &&step);
  void rollback_ar_step(QwenAsyncArStep &&step,
                        std::uint32_t extra_committed_steps = 0);
  void rollback_ar_overshoot(std::optional<QwenAsyncArStep> &&in_flight,
                             std::uint32_t extra_committed_steps = 0);
  // Cross-slot packed shared-weight execution (M = sum(tokens.size())).
  // Reads all shared model weights once while updating each slice's slot state.
  // When scatter_slot_logits == false, callers can read contiguous packed
  // logits directly from packed_logits_buffer().
  [[nodiscard]] PackedBatchResult
  run_packed_batch(std::span<const PackedSlotSlice> slices,
                   bool use_icb = true,
                   bool scatter_slot_logits = true);
  // Single-CB cross-slot packed AR forward + in-ICB batched GPU sampling over
  // primary's contiguous logits[0..B-1] (skips per-slot last_logits scatter).
  [[nodiscard]] PackedBatchResult
  run_packed_batch_and_sample(std::span<const PackedSlotSlice> slices,
                              bool use_icb = true);
  [[nodiscard]] bool can_prepare_packed_verify_gpu_tokens(
      bool allow_ple_staging = false) const noexcept;
  [[nodiscard]] QwenPreparedPackedVerify
  prepare_packed_verify_gpu_tokens(std::span<const PackedVerifyGpuSlice> slices,
                                   bool allow_ple_staging = false);
  void stage_ple_packed_from_gpu_tokens(const QwenPreparedPackedVerify &prep);
  [[nodiscard]] PackedBatchResult
  finish_prepared_packed_verify(QwenPreparedPackedVerify &&prepared,
                                MetalSubmission submission);
  void abort_packed_verify(QwenPreparedPackedVerify &&prepared) noexcept;
  [[nodiscard]] const MetalBuffer &packed_logits_buffer() const;
  // P10 multi-row submit: call prepare for every row, submit all invocations
  // once on the shared context, then finish each row. W>8 uses the old path.
  [[nodiscard]] QwenPreparedStep
  prepare_batch(std::span<const std::uint32_t>,
                const GpuSamplingOptions & = {}, bool verify = false);
  [[nodiscard]] QwenForwardResult finish_batch(QwenPreparedStep &&,
                                                std::uint32_t sampled_token = 0);
  [[nodiscard]] const MetalBuffer &batch_logits_buffer() const;
  // Internal diagnostic projection views over actual final-normalized rows.
  [[nodiscard]] const MetalBuffer &batch_projection_input_buffer() const;
  [[nodiscard]] const MetalBuffer &batch_projection_output_buffer() const;
  [[nodiscard]] std::uint32_t vocabulary_size() const;
  [[nodiscard]] QwenForwardResult verify(std::span<const std::uint32_t>,
                                         const GpuSamplingOptions & = {},
                                         bool inspect_tensors = false,
                                         bool profile_stages = false);
  [[nodiscard]] bool
  can_enqueue_verify(std::size_t count,
                     bool allow_ple_staging = false) const noexcept;
  [[nodiscard]] MetalPendingSubmission
  enqueue_verify(std::span<const std::uint32_t> tokens,
                 const GpuSamplingOptions &sampling = {});
  [[nodiscard]] QwenForwardResult
  finish_verify(MetalPendingSubmission &&pending, std::uint32_t count);
  [[nodiscard]] std::shared_ptr<const Q5High1Cache>
  q5_high1_cache() const noexcept;
  [[nodiscard]] std::optional<RowExactPlaneSlice>
  q5_high1_plane(std::uint32_t object_id) const;
  [[nodiscard]] std::optional<RowExactPlaneSlice>
  affine_sb_tiled_plane(std::uint32_t object_id) const;
  [[nodiscard]] std::optional<ResolvedKl32Mxfp4Planes>
  resolve_kl32_mxfp4(const MaterializedWeightView &w) const;
  [[nodiscard]] std::optional<ResolvedKl32AffinePlanes>
  resolve_kl32_affine(const MaterializedWeightView &w) const;
  [[nodiscard]] QwenProfileDescription
  inspect_profile(std::uint32_t tokens, bool verify = false) const;
  [[nodiscard]] QwenProfileDescription
  inspect_split_profile(std::uint32_t tokens, std::uint32_t context,
                        bool verify = false) const;
  // Explicit diagnostic readback for small fixture state comparisons only.
  [[nodiscard]] std::vector<std::byte>
  inspect_state(std::uint64_t max_bytes = 16ULL << 20) const;
  [[nodiscard]] MetalSubmission commit_prefix(std::uint32_t count);
  [[nodiscard]] MetalIcbProfile *prepare_commit_prefix(std::uint32_t count);
  [[nodiscard]] MetalSubmission finish_commit_prefix(std::uint32_t count,
                                                     bool already_executed);
  // [MODEL:Qwen3.8-27B] Phase 6B-2 (WI6.6): 16-row hybrid speculative tree verify
  // and accepted-path-only fold/compaction commit.
  struct QwenTreeHandoffBuffers {
    MetalBuffer *tokens = nullptr;
    MetalBuffer *tree_rows = nullptr;
    MetalBuffer *rope_positions = nullptr;
    MetalBuffer *kv_positions = nullptr;
    MetalBuffer *accepted_path = nullptr;
    const MetalBuffer *verify_features = nullptr;
    std::uint64_t verify_features_offset = 0;
    std::uint64_t verify_features_bytes = 0;
  };
  [[nodiscard]] bool supports_tree_verify() const noexcept;
  [[nodiscard]] bool tree_verify_eligible() const noexcept;
  void ensure_tree_verify_ready();
  [[nodiscard]] bool supports_q4_deferred_tree() const noexcept;
  [[nodiscard]] bool supports_muse_tree_option_a() const noexcept;
  [[nodiscard]] std::uint32_t current_tree_write_slot() const noexcept;
  void flush_deferred_gdn_tree_state();
  [[nodiscard]] QwenTreeHandoffBuffers tree_handoff_buffers() const noexcept;
  [[nodiscard]] MetalIcbProfile *
  prepare_commit_tree_prefix(std::uint32_t count, bool defer_gdn_fold = false);
  [[nodiscard]] MetalSubmission
  finish_commit_tree_prefix(std::uint32_t count, bool already_executed,
                            bool defer_gdn_fold = false);
  [[nodiscard]] MetalSubmission commit_tree_prefix(std::uint32_t count);
  void abort_verify();
  [[nodiscard]] const MetalBuffer &feature_history() const;
  [[nodiscard]] std::uint64_t feature_epoch() const noexcept;
  [[nodiscard]] std::uint32_t feature_ring_rows() const noexcept;
  [[nodiscard]] KvPagePool *kv_page_pool() noexcept;
  [[nodiscard]] const KvPagePool *kv_page_pool() const noexcept;
  [[nodiscard]] const KvArchitectureAdapter &kv_arch_adapter() const noexcept;
  [[nodiscard]] const KvAccelResolution &kv_accel_resolution() const noexcept;
  [[nodiscard]] const RopeScalingConfig &rope_scaling_config() const noexcept;
  [[nodiscard]] const EffectiveRopeScaling &
  effective_rope_scaling() const noexcept;
  void configure_rope_scaling(const EffectiveRopeScaling &scaling);
  [[nodiscard]] EffectiveRopeScaling
  configure_rope_scaling_for_sequence(std::uint32_t seq_len);
  [[nodiscard]] std::uint32_t kv_physical_pool_pages() const noexcept;
  [[nodiscard]] std::uint32_t kv_logical_max_pages() const noexcept;
  [[nodiscard]] bool is_kv_pool_decoupled() const noexcept;
  [[nodiscard]] std::uint32_t active_kv_tokens() const noexcept;
  [[nodiscard]] std::uint32_t logical_rope_tokens() const noexcept;
  [[nodiscard]] std::vector<float>
  read_and_reset_kv_page_scores(bool allow_obs_window_fallback = true);
  [[nodiscard]] std::span<const float>
  qsa_logical_page_scores() const noexcept;
  [[nodiscard]] std::vector<std::byte>
  read_kv_physical_page_all_layers(std::uint32_t physical_slot) const;
  void gather_kv_physical_page_into(std::uint32_t physical_slot,
                                    std::byte *dst,
                                    std::size_t dst_bytes) const;
  void write_kv_physical_page_all_layers(std::uint32_t physical_slot,
                                         std::span<const std::byte> data);
  void refresh_kv_page_summaries_gpu(
      std::span<const std::uint32_t> physical_slots,
      std::span<const std::uint32_t> valid_tokens);
  struct KvPageBatchOffloadSummaries {
    std::uint32_t num_pages = 0;
    std::uint32_t layer_count = 0;
    std::uint32_t kv_heads = 0;
    std::uint32_t head_dim = 0;
    bool has_subband = false;
    bool has_perdim = false;
    // Flattened page-major: [num_pages][layer_count * kv_heads]
    std::vector<KvAffine4PageSummary> subband_summaries;
    // Flattened page-major: [num_pages][layer_count * kv_heads]
    std::vector<float> perdim_scales;
    // Flattened page-major: [num_pages][layer_count * kv_heads * head_dim]
    std::vector<std::int8_t> perdim_kmin_i8;
    std::vector<std::int8_t> perdim_kmax_i8;
  };
  [[nodiscard]] KvPageBatchOffloadSummaries
  extract_kv_pages_offload_summaries_gpu(
      std::span<const std::uint32_t> physical_slots,
      std::span<const std::uint32_t> valid_tokens);
  [[nodiscard]] std::vector<KvAffine4PageSummary>
  extract_kv_page_summaries(std::uint32_t physical_slot,
                            std::uint32_t valid_tokens = 64U,
                            bool use_precomputed_affine4_summary = false) const;
  [[nodiscard]] bool extract_kv_page_perdim_box(
      std::uint32_t physical_slot, std::uint32_t valid_tokens,
      std::uint32_t &out_head_dim, std::vector<float> &out_scales,
      std::vector<std::int8_t> &out_kmin_i8,
      std::vector<std::int8_t> &out_kmax_i8) const;
  [[nodiscard]] bool extract_kv_page_perdim_box_cpu(
      std::uint32_t physical_slot, std::uint32_t valid_tokens,
      std::uint32_t &out_head_dim, std::vector<float> &out_scales,
      std::vector<std::int8_t> &out_kmin_i8,
      std::vector<std::int8_t> &out_kmax_i8) const;
  [[nodiscard]] std::vector<std::array<float, 16>>
  read_last_query_subband_profiles() const;
  [[nodiscard]] bool read_last_tail_query_vectors(
      std::uint32_t &out_layer_count, std::uint32_t &out_query_heads,
      std::uint32_t &out_kv_heads, std::uint32_t &out_head_dim,
      std::uint32_t &out_window_tokens, std::vector<float> &out_q_f32) const;
  [[nodiscard]] std::vector<std::byte>
  read_kv_pages_blob(std::span<const std::uint32_t> physical_slots) const;
  void gather_kv_pages_into(std::span<const std::uint32_t> physical_slots,
                            std::byte *dst, std::size_t dst_bytes) const;
  [[nodiscard]] std::vector<std::byte>
  read_uma_slab_blob(const QwenUmaContinuation &snapshot) const;
  void copy_uma_slab_into(const QwenUmaContinuation &snapshot, std::byte *dst,
                          std::size_t dst_bytes) const;
  void restore_from_cold_session_blobs(
      std::uint32_t logical_position, std::uint32_t active_kv_tokens,
      std::uint32_t kv_page_count, std::uint64_t kv_page_bytes,
      std::span<const std::byte> kv_pages_blob,
      std::span<const std::byte> uma_slab_blob,
      std::span<const std::uint32_t> kv_page_rope_positions = {},
      bool dense_history = true);
  // [MODEL:Qwen4-35B-A3B] Stage 7A (WI-S3): Layer-major v3 NVMe KV gather,
  // full restore, and exact QSA top_blocks=512 sparse demand-paged restore.
  [[nodiscard]] bool supports_sparse_nvme_restore() const noexcept;
  [[nodiscard]] static std::uint32_t sparse_nvme_min_pages() noexcept;
  [[nodiscard]] std::uint32_t kv_full_attention_layer_count() const noexcept;
  [[nodiscard]] std::uint64_t kv_page_layer_bytes() const;
  void gather_kv_pages_layer_major_into(
      std::span<const std::uint32_t> physical_slots, std::byte *dst,
      std::size_t dst_bytes, std::uint64_t layer_stride_bytes) const;
  void restore_from_cold_session_blobs_layer_major(
      std::uint32_t logical_position, std::uint32_t active_kv_tokens,
      std::uint32_t kv_page_count, std::uint32_t kv_layer_count,
      std::uint64_t kv_page_layer_bytes, std::uint64_t kv_layer_stride_bytes,
      std::span<const std::byte> kv_pages_blob,
      std::span<const std::byte> uma_slab_blob,
      std::span<const std::uint32_t> kv_page_rope_positions = {},
      bool dense_history = true);
  void restore_from_sparse_cold_session(
      std::uint32_t logical_position, std::uint32_t kv_page_count,
      std::uint32_t kv_layer_count, std::uint64_t kv_page_layer_bytes,
      std::shared_ptr<NvmeSparseKvReader> kv_reader,
      std::span<const std::byte> uma_slab_blob,
      std::span<const std::uint32_t> kv_page_rope_positions = {});
  [[nodiscard]] bool has_sparse_cold_kv() const noexcept;
  void materialize_all_sparse_cold_kv();
  [[nodiscard]] MetalSubmission execute_prepared_verify_sparse();
  void share_prefill_workspace(QwenForward &donor);
  void share_kv_arena(QwenForward &primary);
  [[nodiscard]] const MaterializedWeightView &embedding_weight() const;
  [[nodiscard]] const MaterializedWeightView &head_weight() const;
  [[nodiscard]] std::vector<float> read_logits(std::uint32_t count) const;
  [[nodiscard]] std::vector<std::byte> read_last_logits_bf16() const;
  [[nodiscard]] std::map<std::uint32_t, std::vector<std::uint32_t>>
  read_qsa_selected_blocks() const;
  // Shared BF16 verify output; valid after verify and before commit/abort.
  [[nodiscard]] const MetalBuffer &verification_logits_buffer() const;
  [[nodiscard]] std::uint32_t last_logits_row() const;
  [[nodiscard]] const MetalBuffer &normed_hidden_buffer() const;
  [[nodiscard]] const MetalBuffer &trunk_hidden_buffer() const;
  [[nodiscard]] const MaterializedWeightView &final_norm_weight() const;
  [[nodiscard]] float normalization_weight_offset() const noexcept;
  // Test-only state inspection, never used by the serving implementation.
  [[nodiscard]] std::vector<std::byte> inspect_recurrent_state() const;
  [[nodiscard]] std::vector<std::uint32_t> inspect_kv_page_table() const;
  // Explicit route-only diagnostic after a committed run. Reads route IDs and
  // raw BF16 scores, never full hidden/router logits in the serving loop.
  [[nodiscard]] QwenMoeRouteSnapshot
  read_moe_route_trace(std::uint32_t layer) const;
  // Diagnostic KV-only lease. It does not snapshot GDN/conv/RNG and is not a
  // reusable prefix checkpoint; P08 owns that complete contract.
  [[nodiscard]] std::uint64_t diagnostic_retain_kv_pages();
  void diagnostic_release_kv_pages(std::uint64_t lease);
  [[nodiscard]] std::uint64_t checkpoint_bytes() const;
  [[nodiscard]] std::uint64_t non_kv_checkpoint_bytes() const;
  [[nodiscard]] std::uint64_t kv_page_all_layers_bytes() const;
  [[nodiscard]] QwenContinuation checkpoint() const;
  [[nodiscard]] QwenUmaContinuation checkpoint_uma() const;
  void drain_uma_checkpoint_sync() const;
  // Bind once at installation, before the first forward or checkpoint.
  void bind_execution_identity(std::string);
  [[nodiscard]] std::string_view execution_identity() const;
  void set_bypass_lora(std::shared_ptr<const QwenBypassLoraRuntime> bypass_lora,
                       std::string context_execution_identity = {});
  [[nodiscard]] std::uint64_t lora_scratch_bytes() const noexcept;
  void restore(const QwenContinuation &);
  void restore_shared(const QwenContinuation &,
                      QwenForward *source_owner = nullptr);
  void restore_uma(const QwenUmaContinuation &, bool mark_pinned = false);
  void restore_shared_uma(const QwenUmaContinuation &,
                          QwenForward *source_owner = nullptr,
                          bool mark_pinned = false);
  [[nodiscard]] QwenSharedPrefixState
  export_shared_prefix(bool include_recurrent = true) const;
  void import_shared_prefix(const QwenSharedPrefixState &);
  void release(QwenContinuation &);
  void release_uma(QwenUmaContinuation &);
  void trim_uma_checkpoint_pool(std::size_t max_pooled_slabs = 0) noexcept;
  [[nodiscard]] std::uint64_t uma_checkpoint_pool_total_bytes() const noexcept;
  [[nodiscard]] std::uint64_t uma_checkpoint_pool_free_bytes() const noexcept;
  [[nodiscard]] std::uint64_t current_kv_arena_bytes() const noexcept;
  [[nodiscard]] std::uint32_t max_kv_pool_pages() const noexcept;
  [[nodiscard]] bool can_grow_kv_pool() const noexcept;
  [[nodiscard]] bool grow_kv_pool_for_free_pages(std::uint32_t min_free_pages);
  std::uint64_t shrink_kv_pool_when_idle(std::uint32_t standby_pages = 64);
  void expand_kv_pool_on_wake();
  [[nodiscard]] bool is_kv_hibernated() const noexcept;
  // [MODEL:Qwen4-35B-A3B] Stage 7B (WI-S4): idle scratch release & unified wake.
  std::uint64_t release_idle_scratch(bool also_hibernate_empty_kv = true,
                                     std::uint32_t standby_kv_pages = 64);
  void ensure_scratch_awake();
  [[nodiscard]] bool is_scratch_released() const noexcept;
  void reset();
  void prefetch_ple(std::span<const std::uint32_t> preceding,
                    std::span<const std::uint32_t> upcoming) const;
  void set_next_ple_prefetch_hint(std::span<const std::uint32_t> preceding,
                                  std::span<const std::uint32_t> upcoming);
  [[nodiscard]] std::uint64_t ple_layer0_overlap_chunks() const noexcept;
  [[nodiscard]] bool cached_states_int8_active() const noexcept;
  [[nodiscard]] std::uint32_t position() const;
  [[nodiscard]] const QwenForwardMemoryPlan &memory_plan() const;
  [[nodiscard]] const MetalBuffer &token_ids_buffer() const;
  [[nodiscard]] QwenConcMicroTree4Buffers conc_microtree4_buffers() const noexcept;
  [[nodiscard]] MetalIcbProfile *
  prepare_commit_microtree4_slot(std::uint32_t count, std::uint32_t slot_idx);
  [[nodiscard]] MetalSubmission
  finish_commit_microtree4_slot(std::uint32_t count, bool already_executed);
  [[nodiscard]] MetalIcbProfile *
  prepare_verify_gpu_tokens(std::uint32_t count,
                            const GpuSamplingOptions &sampling = {},
                            std::uint32_t *out_capacity = nullptr,
                            bool allow_ple_staging = false);
  [[nodiscard]] std::optional<std::uint32_t>
  prepared_verify_ple_split_index() const noexcept;
  void stage_ple_from_gpu_tokens(std::uint32_t count, std::uint32_t position);
  void stage_ple_tree_from_gpu_tokens(std::uint32_t count,
                                      std::uint32_t position);
  [[nodiscard]] PackedPleAnchorHint
  capture_ple_anchor_hint(std::uint32_t anchor) const;
  void prefault_ple_anchor_hints(
      std::span<const PackedPleAnchorHint> hints) const;
  [[nodiscard]] MetalIcbProfile *
  prepare_tree_verify_gpu_tokens(const GpuSamplingOptions &sampling = {},
                                 std::uint32_t *out_capacity = nullptr,
                                 std::uint32_t target_width = 16U,
                                 bool allow_ple_staging = false);
  [[nodiscard]] QwenForwardResult
  finish_prepared_verify(std::uint32_t count, MetalSubmission submission);

private:
  friend class QwenAsyncArStep;
  friend class QwenAsyncPrefillStep;
  QwenForwardResult execute(std::span<const std::uint32_t>,
                            const GpuSamplingOptions &, bool, bool, bool, bool,
                            bool verify_parity_t1 = false);
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace omlx::m5
