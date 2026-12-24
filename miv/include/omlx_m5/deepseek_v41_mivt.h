#pragma once

// [MODEL:DeepSeek-V4.1-Flash] Stage 5 Tri-State MIVT2.5e Metal 4 Dispatch Engine,
// Numeric-Policy Router, Orthogonality Rollback Flags, and Single-CB MTLSharedEvent
// Engram Offload Bridge (WI5.1-WI5.4).

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "omlx_m5/artifact.h"
#include "omlx_m5/deepseek_engram.h"
#include "omlx_m5/metal.h"

namespace omlx::m5::dsv41 {

enum class MivtFormatId : std::uint8_t {
  t2 = 0,
  t2p5 = 1,
  t3 = 2,
};

enum class MivtNumericPolicy : std::uint8_t {
  position_coupled_v1 = 0,
  row_exact_portable_v1 = 1,
};

enum class MivtDecodeVariant : std::uint8_t {
  four_lane = 0,
};

enum class MivtRegime : std::uint8_t {
  row_exact_reference = 0,
  decode_m1 = 1,
  verify_nax = 2,
  wxa8_prefill = 3,
};

struct MivtRuntimeFlags {
  bool disable_decode = false;
  bool disable_verify = false;
  bool disable_wxa8 = false;
  bool disable_hetero_bm = false;
  bool disable_shared_event_engram = false;

  [[nodiscard]] static MivtRuntimeFlags from_env();
  [[nodiscard]] std::string plan_key_suffix(MivtFormatId w13_fmt,
                                            MivtFormatId w2_fmt,
                                            std::uint32_t rows,
                                            MivtNumericPolicy policy) const;
};

[[nodiscard]] MivtFormatId parse_mivt_format_id(std::string_view fmt_name);
[[nodiscard]] std::string_view mivt_format_name(MivtFormatId id) noexcept;
[[nodiscard]] std::uint32_t mivt_words_per_tile(MivtFormatId id) noexcept;
[[nodiscard]] float mivt_syav_unit(MivtFormatId id) noexcept;

struct MivtExpertLayerGpu {
  MivtFormatId w13_format = MivtFormatId::t2p5;
  MivtFormatId w2_format = MivtFormatId::t3;
  std::uint32_t num_experts = 0;
  std::uint32_t hidden_size = 0;
  std::uint32_t intermediate_size = 0;
  std::uint32_t top_k = 6;
  bool share_w1_w3_isign = true;
  bool share_w2_isign = true;
  float swiglu_limit = 10.0F;

  MetalBuffer w1_words;
  MetalBuffer w1_rscale;
  MetalBuffer w1_osign;
  MetalBuffer w3_words;
  MetalBuffer w3_rscale;
  MetalBuffer w3_osign;
  MetalBuffer w2_words;
  MetalBuffer w2_rscale;
  MetalBuffer w2_osign;
  MetalBuffer w13_isign;
  MetalBuffer w2_isign;
};

struct MivtMoeRunStats {
  MivtRegime regime = MivtRegime::row_exact_reference;
  std::uint32_t hot_tiles_bm64 = 0;
  std::uint32_t tail_tiles_bm16 = 0;
  double gpu_ms = 0.0;
  std::string plan_key;
};

struct MivtColdDramProbeResult {
  std::string label;
  double p50_us = 0.0;
  double p10_us = 0.0;
  double p90_us = 0.0;
  double cold_gb_s = 0.0;
  double effective_tflops = 0.0;
  std::uint64_t bytes_per_dispatch = 0;
};

// CPU exact 0-ULP reference matching ArtifactModel::decode_syav_tile_row + RHT64/H16 + SwiGLU.
[[nodiscard]] MivtExpertLayerGpu upload_mivt_expert_layer_from_artifact(
    const MetalContext &ctx, const ArtifactModel &artifact,
    std::string_view layer_prefix, std::uint32_t max_experts_to_load = 0);

[[nodiscard]] MivtExpertLayerGpu upload_mivt_expert_layer_from_vectors(
    const MetalContext &ctx, MivtFormatId w13_fmt, MivtFormatId w2_fmt,
    std::uint32_t num_experts, std::uint32_t hidden_size,
    std::uint32_t intermediate_size, std::uint32_t top_k,
    std::span<const std::uint32_t> w1_words,
    std::span<const std::uint16_t> w1_rscale,
    std::span<const std::uint8_t> w1_osign,
    std::span<const std::uint32_t> w3_words,
    std::span<const std::uint16_t> w3_rscale,
    std::span<const std::uint8_t> w3_osign,
    std::span<const std::uint32_t> w2_words,
    std::span<const std::uint16_t> w2_rscale,
    std::span<const std::uint8_t> w2_osign,
    std::span<const std::uint8_t> w13_isign,
    std::span<const std::uint8_t> w2_isign, bool share_w2_isign = true,
    float swiglu_limit = 10.0F);

[[nodiscard]] std::vector<float> cpu_reference_mivt_moe_f32(
    const MivtExpertLayerGpu &layer, std::span<const float> x_f32,
    std::span<const std::int32_t> topk_indices,
    std::span<const float> route_weights, std::uint32_t rows);

// Physical Apple10 Tri-State MIVT2.5e GPU Execution Engine (WI5.1-WI5.3).
class DeepSeekV41MivtEngine final {
public:
  DeepSeekV41MivtEngine(const MetalContext &context,
                        const std::filesystem::path &libraries_dir,
                        MivtRuntimeFlags flags = MivtRuntimeFlags::from_env());
  ~DeepSeekV41MivtEngine();
  DeepSeekV41MivtEngine(DeepSeekV41MivtEngine &&) noexcept;
  DeepSeekV41MivtEngine &operator=(DeepSeekV41MivtEngine &&) noexcept;
  DeepSeekV41MivtEngine(const DeepSeekV41MivtEngine &) = delete;
  DeepSeekV41MivtEngine &operator=(const DeepSeekV41MivtEngine &) = delete;

  [[nodiscard]] const MivtRuntimeFlags &flags() const noexcept { return flags_; }
  [[nodiscard]] bool is_apple10() const noexcept;

  // Routes M=1 -> Decode (v3 direct), M=2..8 -> V4 r_pair2 BM=8, M=9..16 -> Verify NAX BM=16,
  // M>=17 -> Hetero W(2.5-3)A8 NAX (BM=64 + BM=16), or RowExactPortableV1.
  [[nodiscard]] std::vector<float> forward(
      const MivtExpertLayerGpu &layer, std::span<const float> x_f32,
      std::span<const std::int32_t> topk_indices,
      std::span<const float> route_weights, std::uint32_t rows,
      MivtNumericPolicy policy = MivtNumericPolicy::position_coupled_v1,
      MivtDecodeVariant decode_variant = MivtDecodeVariant::four_lane,
      MivtMoeRunStats *stats_out = nullptr) const;

  // Explicit regime entrypoints for targeted testing & benchmarking.
  [[nodiscard]] std::vector<float> forward_decode_m1(
      const MivtExpertLayerGpu &layer, std::span<const float> x_f32,
      std::span<const std::int32_t> topk_indices,
      std::span<const float> route_weights, MivtDecodeVariant variant,
      MivtMoeRunStats *stats_out = nullptr) const;

  [[nodiscard]] std::vector<float> forward_verify_nax(
      const MivtExpertLayerGpu &layer, std::span<const float> x_f32,
      std::span<const std::int32_t> topk_indices,
      std::span<const float> route_weights, std::uint32_t rows,
      MivtMoeRunStats *stats_out = nullptr) const;

  [[nodiscard]] std::vector<float> forward_wxa8_prefill(
      const MivtExpertLayerGpu &layer, std::span<const float> x_f32,
      std::span<const std::int32_t> topk_indices,
      std::span<const float> route_weights, std::uint32_t rows,
      bool hetero_bm = true, MivtMoeRunStats *stats_out = nullptr) const;

  // Step 4 cold-DRAM micro-probes (>= 30 iters median, >128 MB pool).
  [[nodiscard]] MivtColdDramProbeResult probe_cold_decode(
      const MivtExpertLayerGpu &pool_layer, MivtDecodeVariant variant,
      std::uint32_t iters = 32, std::uint32_t warmup = 4) const;

  [[nodiscard]] MivtColdDramProbeResult probe_cold_verify(
      const MivtExpertLayerGpu &pool_layer, std::uint32_t rows,
      std::uint32_t iters = 32, std::uint32_t warmup = 4) const;

  [[nodiscard]] MivtColdDramProbeResult probe_cold_prefill(
      const MivtExpertLayerGpu &pool_layer, std::uint32_t rows, bool use_wxa8,
      bool hetero_bm, std::uint32_t iters = 30, std::uint32_t warmup = 3) const;

private:
  class Impl;
  MivtRuntimeFlags flags_;
  std::unique_ptr<Impl> impl_;
};

// [MODEL:DeepSeek-V4.1-Flash] Single continuous MTLCommandBuffer + MTLSharedEvent
// L1/L14 Engram SSD-to-UMA staging bridge (preserves can_chain_spec & ar_pipe).
class DeepSeekEngramSharedEventBridge final {
public:
  DeepSeekEngramSharedEventBridge(
      const MetalContext &context, const std::filesystem::path &libraries_dir,
      std::vector<std::shared_ptr<const DeepSeekEngramTable>> layer_tables,
      std::size_t max_rows_per_layer = 256,
      bool disable_shared_event = false,
      bool enable_overlap_opt = true);
  ~DeepSeekEngramSharedEventBridge();
  DeepSeekEngramSharedEventBridge(const DeepSeekEngramSharedEventBridge &) = delete;
  DeepSeekEngramSharedEventBridge &
  operator=(const DeepSeekEngramSharedEventBridge &) = delete;

  // Schedules L1-first -> L14 async SSD pread into ring-buffered UMA staging
  // slot `(step_id & 3)` and signals MTLSharedEvent per layer upon completion.
  void begin_step_async(std::uint64_t step_id,
                        std::vector<std::vector<std::int64_t>> layer_row_ids);

  // Encodes wait(event, signal_for(step_id, layer_slot)) + Engram dequant-to-BF16
  // directly inside caller-owned single MTLCommandBuffer `mtl_command_buffer`.
  void encode_wait_and_dequant_into_cb(void *mtl_command_buffer,
                                       std::uint64_t step_id,
                                       std::size_t layer_slot,
                                       const MetalBuffer &dst_bf16_buffer);

  // Blocks until background staging for `step_id` finishes (used to drain
  // cancelled/mismatched lookahead prefetches before ring-slot reuse).
  void wait_step_complete(std::uint64_t step_id) const;

  // Drops bookkeeping for a step that was prefetched but never consumed.
  void discard_step(std::uint64_t step_id);

  [[nodiscard]] bool overlap_opt_enabled() const noexcept;
  [[nodiscard]] std::uint64_t metal_staging_uma_bytes() const noexcept;
  [[nodiscard]] double last_step_io_ms() const noexcept;
  [[nodiscard]] double last_step_l1_io_ms() const noexcept;
  [[nodiscard]] double last_step_l14_io_ms() const noexcept;
  [[nodiscard]] std::uint64_t last_step_rows_read() const noexcept;
  [[nodiscard]] double step_io_ms(std::uint64_t step_id) const noexcept;
  [[nodiscard]] double step_l1_io_ms(std::uint64_t step_id) const noexcept;
  [[nodiscard]] double step_l14_io_ms(std::uint64_t step_id) const noexcept;
  [[nodiscard]] std::uint64_t step_rows_read(std::uint64_t step_id) const noexcept;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace omlx::m5::dsv41
