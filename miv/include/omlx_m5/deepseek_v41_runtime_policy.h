#pragma once

// [MODEL:DeepSeek-V4.1-Flash] Isolated 256 GiB B=2/4 multi-session UMA, KV,
// SharedPinned, NvmeKvTier, and transient-workspace hardening policy.

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>

#include "omlx_m5/kv_accel.h"
#include "omlx_m5/kv_page_pool.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/uma_memory_arbiter.h"

namespace omlx::m5::dsv41 {

struct DeepSeekV41RuntimePolicy {
  bool applicable = false;
  UmaGuardTier default_guard_tier = UmaGuardTier::Balanced; // 243 GiB on 256 GiB
  std::uint64_t steady_state_green_limit_bytes = 218ULL << 30;
  std::uint64_t peak_phys_footprint_limit_bytes = 232ULL << 30;
  std::uint64_t engram_page_cache_reserve_bytes = 0ULL;
  KvStorageFormat effective_kv_format = KvStorageFormat::Fp4E2M1E4M3;
  std::string effective_kv_dtype = "fp4";
  double prefix_cache_gb = 4.0;
  double prefix_cache_elastic_max_gb = 10.0; // in 8-12 GiB band
  std::uint64_t shared_pinned_max_bytes = 4ULL << 30; // <= 4-6 GiB sub-cap
  bool spill_inactive_shared_pinned_on_soft_pressure = true;
  bool enable_nvme_kv_tier = true;
  double default_kvmem_disk_gb = 32.0;
  bool enable_actkv_by_default = false;
  std::uint32_t max_concurrent_heavy_prefill_chunk = 512U;
  std::uint32_t moderate_concurrent_prefill_chunk = 1024U;
  std::uint64_t transient_workspace_budget_bytes =
      (25ULL * (1ULL << 30)) / 10ULL; // 2.5 GiB

  [[nodiscard]] static constexpr std::uint32_t effective_prefill_chunk_cap(
      std::uint32_t base_cap, std::uint32_t active_slots,
      std::uint64_t total_active_tokens) noexcept {
    if (base_cap == 0U) {
      base_cap = 2048U;
    }
    std::uint32_t tier_cap = 4096U;
    if (active_slots >= 3U ||
        (active_slots >= 2U && total_active_tokens > 32768ULL)) {
      tier_cap = 512U;
    } else if (active_slots == 2U) {
      tier_cap = 1024U;
    }
    return std::min(base_cap, tier_cap);
  }

  [[nodiscard]] static constexpr bool requires_heavy_prefill_serialization(
      std::uint32_t active_slots, std::uint32_t remaining_tokens) noexcept {
    return active_slots >= 2U && remaining_tokens > 1024U;
  }

  [[nodiscard]] static constexpr std::uint32_t
  lm_head_output_rows(std::uint32_t batch_size, std::uint32_t seq_len,
                      std::uint32_t verify_rows, bool full_logits) noexcept {
    if (batch_size == 0U) {
      return 0U;
    }
    if (full_logits) {
      return batch_size * std::max<std::uint32_t>(1U, seq_len);
    }
    const std::uint32_t rows_per_seq = (verify_rows > 0U) ? verify_rows : 1U;
    return batch_size * rows_per_seq;
  }

  [[nodiscard]] static std::uint64_t estimate_transient_workspace_bytes(
      const QwenModelConfig &cfg, std::uint32_t active_slots,
      std::uint32_t prefill_chunk_tokens,
      std::uint32_t verify_rows = 1U) noexcept {
    const std::uint64_t dim =
        cfg.hidden_size > 0 ? static_cast<std::uint64_t>(cfg.hidden_size)
                            : 5120ULL;
    const std::uint64_t hc =
        cfg.hc_mult > 0 ? static_cast<std::uint64_t>(cfg.hc_mult) : 4ULL;
    const std::uint64_t n_heads =
        cfg.num_attention_heads > 0
            ? static_cast<std::uint64_t>(cfg.num_attention_heads)
            : 64ULL;
    const std::uint64_t hd =
        cfg.head_dim > 0 ? static_cast<std::uint64_t>(cfg.head_dim) : 512ULL;
    const std::uint64_t inter =
        cfg.intermediate_size > 0
            ? static_cast<std::uint64_t>(cfg.intermediate_size)
            : 1536ULL;
    const std::uint64_t top_k =
        cfg.num_experts_per_token > 0
            ? static_cast<std::uint64_t>(cfg.num_experts_per_token)
            : 6ULL;
    const std::uint64_t vocab =
        cfg.vocab_size > 0 ? static_cast<std::uint64_t>(cfg.vocab_size)
                           : 129280ULL;

    const std::uint64_t m = std::max<std::uint64_t>(1ULL, prefill_chunk_tokens);
    // Serialization ensures at most 1 heavy prefill chunk runs concurrently;
    // remaining active decode/verify slots hold small M <= verify_rows buffers.
    const std::uint64_t decode_slots =
        active_slots > 1U ? static_cast<std::uint64_t>(active_slots - 1U) : 0ULL;
    const std::uint64_t decode_m =
        decode_slots * std::max<std::uint64_t>(1ULL, verify_rows);

    // 4-stream HC residual + norm scratch (BF16=2B) + INT8 NAX activations +
    // MoE sorted token-expert pairs + last-row lm_head logits (NO [M, vocab]!).
    const std::uint64_t hc_stream_bytes = m * hc * dim * 2ULL * 2ULL;
    const std::uint64_t mla_scratch_bytes = m * n_heads * hd * 2ULL;
    const std::uint64_t moe_act_bytes =
        m * top_k * (dim + inter * 2ULL) * 2ULL;
    const std::uint64_t lm_head_rows =
        lm_head_output_rows(std::max<std::uint32_t>(1U, active_slots),
                            static_cast<std::uint32_t>(m), verify_rows,
                            /*full_logits=*/false);
    const std::uint64_t logits_bytes = lm_head_rows * vocab * 4ULL;
    const std::uint64_t decode_scratch_bytes =
        decode_m * (hc * dim * 4ULL + top_k * inter * 2ULL);
    return hc_stream_bytes + mla_scratch_bytes + moe_act_bytes + logits_bytes +
           decode_scratch_bytes;
  }

  [[nodiscard]] static DeepSeekV41RuntimePolicy resolve(
      const QwenModelConfig &cfg, std::uint64_t host_ram_bytes,
      std::string_view requested_kv_dtype,
      std::string_view effective_ple_residency, std::uint32_t max_concurrency,
      std::uint32_t max_context,
      KvAccelMode requested_kv_accel = KvAccelMode::off) noexcept {
    DeepSeekV41RuntimePolicy policy{};
    if (!cfg.is_deepseek_v41) {
      return policy;
    }
    policy.applicable = true;
    constexpr std::uint64_t kGiB = 1ULL << 30;
    const bool mmap_engram =
        (effective_ple_residency.empty() || effective_ple_residency == "mmap" ||
         effective_ple_residency == "auto");
    if (mmap_engram) {
      policy.engram_page_cache_reserve_bytes =
          (host_ram_bytes >= 240ULL * kGiB || host_ram_bytes == 0ULL)
              ? (16ULL * kGiB)
              : (12ULL * kGiB);
    }

    const bool forced_bf16 =
        kv_accel_detail::ascii_iequals(requested_kv_dtype, "bf16") ||
        kv_accel_detail::ascii_iequals(requested_kv_dtype, "bfloat16");
    if (!forced_bf16 && cfg.has_official_fp4_kv) {
      policy.effective_kv_format = KvStorageFormat::Fp4E2M1E4M3;
      policy.effective_kv_dtype = "fp4";
    } else {
      policy.effective_kv_format = KvStorageFormat::BFloat16;
      policy.effective_kv_dtype = "bf16";
    }

    policy.enable_actkv_by_default =
        kv_accel_uses_actkv(requested_kv_accel) ||
        DeepSeekV41Csa2Adapter::is_actkv_recommended(
            policy.effective_kv_format, max_context, max_concurrency);
    return policy;
  }
};

} // namespace omlx::m5::dsv41
