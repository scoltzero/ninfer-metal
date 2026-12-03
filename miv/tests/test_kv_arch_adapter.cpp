#include "omlx_m5/kv_accel.h"
#include "omlx_m5/kv_page_pool.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omlx::m5;

namespace {

void expect(bool cond, const std::string &msg) {
  if (!cond) {
    throw std::runtime_error("test_kv_arch_adapter failed: " + msg);
  }
}

QwenModelConfig make_full_attn_config(std::string model_type,
                                      std::int32_t layers = 32,
                                      std::int32_t kv_heads = 8,
                                      std::int32_t head_dim = 128) {
  QwenModelConfig cfg;
  cfg.model_type = std::move(model_type);
  cfg.num_hidden_layers = layers;
  cfg.num_attention_heads = kv_heads * 4;
  cfg.num_key_value_heads = kv_heads;
  cfg.head_dim = head_dim;
  cfg.is_mla = false;
  cfg.layer_types.assign(static_cast<std::size_t>(layers),
                         LayerType::full_attention);
  return cfg;
}

QwenModelConfig make_hybrid_config(std::string model_type,
                                   std::int32_t linear_per_block,
                                   std::int32_t num_blocks) {
  QwenModelConfig cfg;
  cfg.model_type = std::move(model_type);
  cfg.num_attention_heads = 16;
  cfg.num_key_value_heads = 4;
  cfg.head_dim = 256;
  cfg.linear_num_key_heads = 16;
  cfg.linear_num_value_heads = 32;
  cfg.linear_key_head_dim = 128;
  cfg.linear_value_head_dim = 128;
  cfg.linear_conv_kernel_dim = 4;
  cfg.is_mla = false;
  for (std::int32_t b = 0; b < num_blocks; ++b) {
    for (std::int32_t i = 0; i < linear_per_block; ++i) {
      cfg.layer_types.push_back(LayerType::linear_attention);
    }
    cfg.layer_types.push_back(LayerType::full_attention);
  }
  cfg.num_hidden_layers = static_cast<std::int32_t>(cfg.layer_types.size());
  return cfg;
}

QwenModelConfig make_mla_config(std::string model_type,
                                std::int32_t layers = 28,
                                std::int32_t kv_lora_rank = 512,
                                std::int32_t qk_rope_dim = 64) {
  QwenModelConfig cfg;
  cfg.model_type = std::move(model_type);
  cfg.num_hidden_layers = layers;
  cfg.num_attention_heads = 32;
  cfg.num_key_value_heads = 32;
  cfg.is_mla = true;
  cfg.kv_lora_rank = kv_lora_rank;
  cfg.qk_nope_head_dim = 128;
  cfg.qk_rope_head_dim = qk_rope_dim;
  cfg.v_head_dim = 128;
  cfg.head_dim = 192;
  cfg.layer_types.assign(static_cast<std::size_t>(layers),
                         LayerType::mla_attention);
  return cfg;
}

void test_mode_and_config_validation() {
  expect(parse_kv_accel_mode("") == KvAccelMode::off, "empty mode -> off");
  expect(parse_kv_accel_mode("OFF") == KvAccelMode::off, "OFF -> off");
  expect(parse_kv_accel_mode("actkv_lite") == KvAccelMode::actkv_lite,
         "actkv_lite parse");
  expect(parse_kv_accel_mode("kvmem") == KvAccelMode::kvmem, "kvmem parse");
  expect(parse_kv_accel_mode("KVMEM_ACTKV") == KvAccelMode::kvmem_actkv,
         "kvmem_actkv case-insensitive parse");
  expect(!try_parse_kv_accel_mode("bogus").has_value(), "bogus mode rejected");

  KvAccelConfig cfg;
  expect(validate_kv_accel_config(cfg), "default config must be valid");

  cfg.mode = KvAccelMode::actkv_lite;
  cfg.actkv_budget_tokens = 2048;
  cfg.actkv_reserve_tokens = 2048;
  std::string err;
  expect(!validate_kv_accel_config(cfg, &err) && !err.empty(),
         "reserve >= budget must fail validation");

  cfg.actkv_budget_tokens = 4096;
  expect(validate_kv_accel_config(cfg), "reserve < budget must pass");

  cfg.actkv_lrfu_decay = 0.0F;
  expect(!validate_kv_accel_config(cfg), "decay == 0 must fail");
  cfg.actkv_lrfu_decay = 1.05F;
  expect(!validate_kv_accel_config(cfg), "decay > 1 must fail");
  cfg.actkv_lrfu_decay = std::numeric_limits<float>::quiet_NaN();
  expect(!validate_kv_accel_config(cfg), "NaN decay must fail");

  cfg.actkv_lrfu_decay = 0.95F;
  cfg.kvmem_disk_gb = -1.0;
  expect(!validate_kv_accel_config(cfg), "negative disk_gb must fail");
}

void test_pure_full_attention_adapter() {
  // Arbitrary model_type proves zero hardcoded Qwen3.8/model-name branching.
  const auto cfg = make_full_attn_config("synthetic_llama_4", 16, 8, 128);
  expect(detect_kv_arch_adapter_kind(cfg) == KvArchAdapterKind::full_attention,
         "pure full attention detection");
  auto adapter = create_kv_architecture_adapter(cfg);
  expect(adapter->kind() == KvArchAdapterKind::full_attention, "kind match");
  expect(adapter->name() == "full_attention", "name match");
  expect(adapter->total_layers() == 16U, "total layers");
  expect(adapter->evictable_layers().size() == 16U, "all layers evictable");
  expect(adapter->exempt_layers().empty(), "no exempt layers");
  expect(!adapter->has_recurrent_state(), "no recurrent state");
  expect(!adapter->uses_latent_kv_pages(), "not latent");
  expect(adapter->allows_intra_session_cold_kv_recall(), "allows recall");
  expect(adapter->supports_storage_format(KvStorageFormat::BFloat16),
         "supports bf16");
  expect(adapter->supports_storage_format(KvStorageFormat::Affine4Group128),
         "supports affine4_g128");

  const std::uint64_t expected_bf16 =
      2ULL * kv_page_bytes(KvStorageFormat::BFloat16, 64, 8, 128);
  const std::uint64_t expected_a4 =
      2ULL * kv_page_bytes(KvStorageFormat::Affine4Group128, 64, 8, 128);
  expect(adapter->kv_page_bytes_per_layer(KvStorageFormat::BFloat16) ==
             expected_bf16,
         "bf16 page bytes");
  expect(adapter->kv_page_bytes_per_layer(KvStorageFormat::Affine4Group128) ==
             expected_a4,
         "affine4 page bytes");
  expect(adapter->kv_page_bytes_all_evictable_layers(KvStorageFormat::BFloat16) ==
             16ULL * expected_bf16,
         "all-layer bf16 bytes");

  KvAccelSupportQuery q;
  q.max_context = 65536;
  q.kv_dtype = "affine4_g128";
  q.config.mode = KvAccelMode::off;
  auto off_res = adapter->resolve(q);
  expect(!off_res.active && off_res.effective_mode == KvAccelMode::off &&
             off_res.inactive_reason.empty(),
         "off mode resolution");

  q.config.mode = KvAccelMode::kvmem_actkv;
  q.config.actkv_budget_tokens = 16384;
  q.config.actkv_reserve_tokens = 2048;
  auto both_res = adapter->resolve(q);
  expect(both_res.active && both_res.effective_mode == KvAccelMode::kvmem_actkv &&
             both_res.p1_actkv_enabled && both_res.p2_session_offload_enabled &&
             both_res.p2_page_recall_enabled && both_res.inactive_reason.empty(),
         "kvmem_actkv active on full_attention");

  // Degrade kvmem_actkv -> actkv_lite when NVMe init fails.
  q.nvme_tier_ready = false;
  auto deg_res = adapter->resolve(q);
  expect(deg_res.active && deg_res.effective_mode == KvAccelMode::actkv_lite &&
             deg_res.p1_actkv_enabled && !deg_res.p2_session_offload_enabled &&
             deg_res.inactive_reason == kv_accel_reason::kNvmeInitFailed,
         "kvmem_actkv graceful degradation to actkv_lite");

  // Pure kvmem with disk_gb == 0 falls back to off with explicit reason.
  q.config.mode = KvAccelMode::kvmem;
  q.config.kvmem_disk_gb = 0.0;
  q.nvme_tier_ready = true;
  auto no_disk = adapter->resolve(q);
  expect(!no_disk.active && no_disk.effective_mode == KvAccelMode::off &&
             no_disk.inactive_reason == kv_accel_reason::kNvmeDiskDisabled,
         "kvmem disk_gb == 0 fallback");
}

void test_hybrid_gdn_full_attn_adapter() {
  // Use a 5:1 ratio and custom model_type to prove zero hardcoded 3:1 / Qwen3.8.
  const auto cfg = make_hybrid_config("custom_hybrid_5to1", 5, 4);
  expect(detect_kv_arch_adapter_kind(cfg) ==
             KvArchAdapterKind::hybrid_gdn_full_attn,
         "hybrid detection");
  auto adapter = create_kv_architecture_adapter(cfg);
  expect(adapter->kind() == KvArchAdapterKind::hybrid_gdn_full_attn,
         "hybrid kind");
  expect(adapter->name() == "hybrid_gdn_full_attn", "hybrid name");
  expect(adapter->total_layers() == 24U, "24 total layers");
  expect(adapter->evictable_layers().size() == 4U, "4 full_attention layers");
  expect(adapter->exempt_layers().size() == 20U, "20 linear_attention layers");
  expect(adapter->has_recurrent_state(), "has recurrent state");
  expect(adapter->allows_intra_session_cold_kv_recall(),
         "allows full_attn cold recall");
  expect(adapter->never_backtrack_recurrent_on_recall(),
         "never backtrack GDN on recall");

  for (std::uint32_t i = 0; i < adapter->total_layers(); ++i) {
    const auto &pol = adapter->layer_policy(i);
    if (cfg.layer_types[i] == LayerType::linear_attention) {
      expect(pol.exempt_from_eviction, "GDN must be exempt_from_eviction");
      expect(pol.eviction_policy == KvLayerEvictionPolicy::exempt_from_eviction,
             "GDN eviction policy");
      expect(pol.offload_granularity ==
                 KvLayerOffloadGranularity::session_checkpoint_only,
             "GDN session checkpoint only");
      expect(!pol.allows_page_recall, "GDN never page-recalled");
      expect(pol.requires_session_slab_checkpoint, "GDN needs session slab");
    } else {
      expect(!pol.exempt_from_eviction, "full_attn not exempt");
      expect(pol.eviction_policy ==
                 KvLayerEvictionPolicy::participate_paged_eviction,
             "full_attn participates in P1");
      expect(pol.offload_granularity == KvLayerOffloadGranularity::page_level,
             "full_attn page-level offload");
      expect(pol.allows_page_recall, "full_attn allows page recall");
      expect(!pol.requires_session_slab_checkpoint,
             "full_attn does not require GDN slab");
    }
  }

  // All-evictable page bytes must count ONLY the 4 full_attention layers!
  const std::uint64_t one_layer_a4 =
      2ULL * kv_page_bytes(KvStorageFormat::Affine4Group128, 64, 4, 256);
  expect(adapter->kv_page_bytes_all_evictable_layers(
             KvStorageFormat::Affine4Group128) == 4ULL * one_layer_a4,
         "hybrid page bytes count only full_attention layers");

  // Linear-only edge case (0 full_attention layers): actkv_lite -> off,
  // kvmem -> still active for GDN session checkpoint offload!
  QwenModelConfig linear_only = cfg;
  linear_only.layer_types.assign(8, LayerType::linear_attention);
  linear_only.num_hidden_layers = 8;
  auto lin_adapter = create_kv_architecture_adapter(linear_only);
  expect(lin_adapter->evictable_layers().empty(), "linear-only has 0 evictable");

  KvAccelSupportQuery q;
  q.max_context = 32768;
  q.config.mode = KvAccelMode::actkv_lite;
  auto lin_p1 = lin_adapter->resolve(q);
  expect(!lin_p1.active && lin_p1.effective_mode == KvAccelMode::off &&
             lin_p1.inactive_reason == kv_accel_reason::kNoEvictableLayers,
         "linear-only actkv_lite falls back to off");

  q.config.mode = KvAccelMode::kvmem;
  auto lin_p2 = lin_adapter->resolve(q);
  expect(lin_p2.active && lin_p2.effective_mode == KvAccelMode::kvmem &&
             !lin_p2.p1_actkv_enabled && lin_p2.p2_session_offload_enabled &&
             !lin_p2.p2_page_recall_enabled,
         "linear-only kvmem supports GDN session slab offload");
}

void test_mla_latent_adapter() {
  const auto cfg = make_mla_config("deepseek_v3_custom", 28, 512, 64);
  expect(detect_kv_arch_adapter_kind(cfg) == KvArchAdapterKind::mla_latent,
         "mla detection");
  auto adapter = create_kv_architecture_adapter(cfg);
  expect(adapter->kind() == KvArchAdapterKind::mla_latent, "mla kind");
  expect(adapter->name() == "mla_latent", "mla name");
  expect(adapter->uses_latent_kv_pages(), "uses latent pages");
  expect(adapter->evictable_layers().size() == 28U, "28 MLA layers evictable");
  expect(adapter->supports_storage_format(KvStorageFormat::BFloat16),
         "MLA supports bf16");
  expect(!adapter->supports_storage_format(KvStorageFormat::Affine4Group128),
         "MLA does not support GQA affine4_g128");

  // 64 tokens * (512 + 64) * 2 B = 73,728 B/page/layer.
  const std::uint64_t expected_latent = 64ULL * (512ULL + 64ULL) * 2ULL;
  expect(adapter->kv_page_bytes_per_layer(KvStorageFormat::BFloat16) ==
             expected_latent,
         "MLA 64-token latent page size");
  expect(adapter->kv_page_bytes_all_evictable_layers(KvStorageFormat::BFloat16) ==
             28ULL * expected_latent,
         "MLA all-layer latent page size");

  // Unsupported subpath (paged_latent_kernel_ready == false) MUST report
  // explicit inactive_reason and fall back to off (never silent error).
  KvAccelSupportQuery q;
  q.max_context = 65536;
  q.kv_dtype = "bf16";
  q.config.mode = KvAccelMode::actkv_lite;
  q.paged_latent_kernel_ready = false;
  auto unavail = adapter->resolve(q);
  expect(!unavail.active && unavail.effective_mode == KvAccelMode::off &&
             unavail.inactive_reason ==
                 kv_accel_reason::kMlaPagedLatentUnavailable,
         "MLA paged unavailable explicit fallback");

  // Unsupported kv_dtype -> explicit fallback to off.
  q.paged_latent_kernel_ready = true;
  q.kv_dtype = "affine4_g128";
  auto bad_fmt = adapter->resolve(q);
  expect(!bad_fmt.active && bad_fmt.effective_mode == KvAccelMode::off &&
             bad_fmt.inactive_reason ==
                 kv_accel_reason::kUnsupportedStorageFormat,
         "MLA affine4 fallback");

  // Unsupported non-64 page size -> explicit fallback to off.
  q.kv_dtype = "bf16";
  q.page_tokens = 32;
  auto bad_pg = adapter->resolve(q);
  expect(!bad_pg.active && bad_pg.effective_mode == KvAccelMode::off &&
             bad_pg.inactive_reason == kv_accel_reason::kMlaSubpathUnsupported,
         "MLA non-64 page fallback");

  // Fully supported paged MLA subpath -> active!
  q.page_tokens = 64;
  q.config.mode = KvAccelMode::kvmem_actkv;
  auto ok = adapter->resolve(q);
  expect(ok.active && ok.effective_mode == KvAccelMode::kvmem_actkv &&
             ok.p1_actkv_enabled && ok.p2_session_offload_enabled &&
             ok.p2_page_recall_enabled && ok.inactive_reason.empty(),
         "MLA paged latent active");
}

void test_rope_scaling_tiers_and_yarn_math() {
  // Parsing & validation.
  expect(parse_rope_scaling_mode("") == RopeScalingMode::off, "empty -> off");
  expect(parse_rope_scaling_mode("DYNAMIC_YARN") ==
             RopeScalingMode::dynamic_yarn,
         "case-insensitive dynamic_yarn");
  expect(parse_rope_scaling_mode("static_yarn") == RopeScalingMode::static_yarn,
         "static_yarn");
  expect(!try_parse_rope_scaling_mode("invalid_mode").has_value(),
         "invalid rope_scaling_mode rejected");

  RopeScalingConfig rcfg;
  expect(validate_rope_scaling_config(rcfg), "default rope config valid");
  rcfg.mode = RopeScalingMode::static_yarn;
  rcfg.yarn_factor = 1.0F; // Explicit factor <= 1.0 invalid for static_yarn
  expect(!validate_rope_scaling_config(rcfg),
         "static_yarn explicit factor == 1.0 must fail");
  rcfg.yarn_factor = 2.0F;
  expect(validate_rope_scaling_config(rcfg), "static_yarn factor == 2.0 valid");
  rcfg.beta_fast = 1.0F;
  rcfg.beta_slow = 1.0F;
  expect(!validate_rope_scaling_config(rcfg), "beta_fast <= beta_slow fails");
  rcfg.beta_fast = 32.0F;
  rcfg.beta_slow = 1.0F;
  rcfg.mscale = -0.1F;
  expect(!validate_rope_scaling_config(rcfg), "negative mscale fails");
  rcfg.mscale = 0.0F;

  // Dynamic YaRN tiering with Qwen3.8 orig_max = 262,144.
  rcfg.mode = RopeScalingMode::dynamic_yarn;
  rcfg.yarn_factor = 0.0F;
  rcfg.original_max_position_embeddings = 0U;

  // <= 256K MUST force factor = 1.0, mscale = 1.0, scaling_applied = false;
  // active = false when target_max_context <= orig_max (or omitted/0), and
  // active = true when armed for target_max_context > orig_max.
  for (std::uint32_t len : {1U, 4096U, 131072U, 262144U}) {
    const auto s = resolve_effective_rope_scaling(rcfg, len, 262144U);
    expect(!s.active && !s.scaling_applied && s.effective_factor == 1.0 &&
               s.effective_mscale == 1.0 && s.attn_scale_multiplier == 1.0 &&
               s.tier_index == 0U,
           "dynamic_yarn <= orig_max without extended target must be inactive 1.0x");
    const auto s_armed =
        resolve_effective_rope_scaling(rcfg, len, 262144U, 524288U);
    expect(s_armed.active && !s_armed.scaling_applied &&
               s_armed.effective_factor == 1.0 &&
               s_armed.effective_mscale == 1.0 &&
               s_armed.attn_scale_multiplier == 1.0 && s_armed.tier_index == 0U,
           "dynamic_yarn <= orig_max armed for >orig_max must report active=true, scaling_applied=false, 1.0x");
  }
  {
    RopeScalingConfig off_cfg;
    off_cfg.mode = RopeScalingMode::off;
    const auto s_off =
        resolve_effective_rope_scaling(off_cfg, 4096U, 262144U, 524288U);
    expect(!s_off.active && !s_off.scaling_applied &&
               s_off.effective_factor == 1.0 && s_off.tier_index == 0U,
           "rope_scaling_mode=off must always report active=false");
  }
  // (256K, 512K] -> factor = 2.0
  for (std::uint32_t len : {262145U, 400000U, 524288U}) {
    const auto s = resolve_effective_rope_scaling(rcfg, len, 262144U);
    const double exp_m = 0.1 * std::log(2.0) + 1.0;
    expect(s.active && s.scaling_applied && s.effective_factor == 2.0 &&
               s.tier_index == 1U &&
               std::abs(s.effective_mscale - exp_m) < 1e-12 &&
               std::abs(s.attn_scale_multiplier - exp_m * exp_m) < 1e-12,
           "dynamic_yarn (256K, 512K] must resolve to 2.0x");
  }
  // (512K, 1M] -> factor = 4.0
  for (std::uint32_t len : {524289U, 786432U, 1048576U}) {
    const auto s = resolve_effective_rope_scaling(rcfg, len, 262144U);
    const double exp_m = 0.1 * std::log(4.0) + 1.0;
    expect(s.active && s.scaling_applied && s.effective_factor == 4.0 &&
               s.tier_index == 2U &&
               std::abs(s.effective_mscale - exp_m) < 1e-12,
           "dynamic_yarn (512K, 1M] must resolve to 4.0x");
  }
  // > 1M -> ceil(seq_len / orig_max)
  {
    const auto s = resolve_effective_rope_scaling(rcfg, 1048577U, 262144U);
    expect(s.active && s.scaling_applied && s.effective_factor == 5.0 &&
               s.tier_index == 5U,
           "dynamic_yarn > 4*orig_max must use ceil(seq/orig)");
  }

  // Static YaRN (explicit factor & auto target_max_context).
  {
    RopeScalingConfig sc;
    sc.mode = RopeScalingMode::static_yarn;
    sc.yarn_factor = 3.0F;
    const auto s = resolve_effective_rope_scaling(sc, 1024U, 262144U);
    expect(s.active && s.scaling_applied && s.effective_factor == 3.0,
           "static_yarn applies explicit factor even for short seq_len");

    sc.yarn_factor = 0.0F;
    const auto sa =
        resolve_effective_rope_scaling(sc, 1024U, 262144U, 1048576U);
    expect(sa.active && sa.scaling_applied && sa.effective_factor == 4.0,
           "static_yarn auto factor resolves from target_max_context");
  }

  // Verify Qwen3.8 partial RoPE rotary_dim = 64 (NEVER head_dim = 256!).
  QwenModelConfig qwen38 = make_hybrid_config("qwen3_5", 3, 16);
  qwen38.head_dim = 256;
  qwen38.partial_rotary_factor = 0.25;
  qwen38.rope_theta = 10000000.0;
  qwen38.max_position_embeddings = 262144;
  expect(resolve_model_rotary_dim(qwen38) == 64U,
         "Qwen3.8 rotary_dim must be strictly 64, never 256");

  const auto mla_cfg = make_mla_config("deepseek_v3_custom", 28, 512, 64);
  expect(resolve_model_rotary_dim(mla_cfg) == 64U,
         "MLA rotary_dim must equal qk_rope_head_dim (64)");

  // Verify exact HF YaRN correction range & inv_freq on rotary_dim = 64 at 4.0x!
  const auto tbl_4x =
      build_model_yarn_rope_table(qwen38, rcfg, 1048576U, 1048576U);
  expect(tbl_4x.rotary_dim == 64U && tbl_4x.half_rotary_dim == 32U,
         "YaRN table sized strictly to rotary_dim/2 = 32");
  expect(tbl_4x.correction_low == 14.0 && tbl_4x.correction_high == 22.0,
         "HF YaRN correction range for d=64, theta=1e7, L0=262144 is [14, 22]");

  constexpr double kTwoPi = 6.283185307179586476925286766559;
  for (std::uint32_t p = 0U; p < 32U; ++p) {
    const double base_f =
        1.0 / std::pow(10000000.0, static_cast<double>(2U * p) / 64.0);
    if (p <= 14U) {
      expect(std::abs(tbl_4x.inv_freq_f64[p] - base_f) < 1e-15 * base_f,
             "high-freq pairs <=14 must be pure extrapolation");
    } else if (p >= 22U) {
      expect(std::abs(tbl_4x.inv_freq_f64[p] - base_f / 4.0) < 1e-15 * base_f,
             "low-freq pairs >=22 must be pure interpolation (/4)");
    } else {
      expect(tbl_4x.inv_freq_f64[p] < base_f &&
                 tbl_4x.inv_freq_f64[p] > base_f / 4.0,
             "middle pairs 15..21 must smoothly blend between interp and extrap");
    }

    // Verify 1M (pos = 1,048,576) float32 FMA TwoProd 2pi reduction accuracy!
    const std::uint32_t pos = 1048576U;
    const float fpos = static_cast<float>(pos);
    const float hi = tbl_4x.freq_over_2pi_hi[p];
    const float lo = tbl_4x.freq_over_2pi_lo[p];
    const float p_hi = fpos * hi;
    const float p_err = std::fma(fpos, hi, -p_hi);
    const float p_lo = std::fma(fpos, lo, p_err);
    float frac = (p_hi - std::rint(p_hi)) + p_lo;
    frac -= std::rint(frac);
    const float angle_f32 = frac * static_cast<float>(kTwoPi);
    const double exact_turns =
        static_cast<double>(pos) * (tbl_4x.inv_freq_f64[p] / kTwoPi);
    const double exact_angle =
        (exact_turns - std::rint(exact_turns)) * kTwoPi;
    const double cos_err = std::abs(static_cast<double>(std::cos(angle_f32)) -
                                    std::cos(exact_angle));
    const double sin_err = std::abs(static_cast<double>(std::sin(angle_f32)) -
                                    std::sin(exact_angle));
    expect(cos_err < 2e-6 && sin_err < 2e-6,
           "1M position TwoProd 2pi reduction must match float64 within ~1e-6");
  }

  // Cache tag & tier hash distinctness across modes and factors.
  const auto h_off = rope_scaling_tier_hash(RopeScalingMode::off, 1.0);
  const auto h_d1 = rope_scaling_tier_hash(RopeScalingMode::dynamic_yarn, 1.0);
  const auto h_d2 = rope_scaling_tier_hash(RopeScalingMode::dynamic_yarn, 2.0);
  const auto h_d4 = rope_scaling_tier_hash(RopeScalingMode::dynamic_yarn, 4.0);
  const auto h_s2 = rope_scaling_tier_hash(RopeScalingMode::static_yarn, 2.0);
  expect(h_off != h_d1 && h_d1 != h_d2 && h_d2 != h_d4 && h_d2 != h_s2,
         "distinct (mode, factor) tiers must hash distinctly");
  expect(rope_scaling_cache_tag(RopeScalingMode::dynamic_yarn, 2.0) ==
             "dynamic_yarn:2.000000",
         "canonical cache tag format");
}

void test_qwen4_qsa_hybrid_adapter_and_session_yarn() {
  expect(try_parse_kv_arch_adapter_kind("qwen4_qsa_hybrid") ==
             KvArchAdapterKind::qwen4_qsa_hybrid,
         "parse qwen4_qsa_hybrid");
  expect(try_parse_kv_arch_adapter_kind("QWEN4_QSA_HYBRID") ==
             KvArchAdapterKind::qwen4_qsa_hybrid,
         "case-insensitive parse qwen4_qsa_hybrid");

  QwenModelConfig qwen4 = make_hybrid_config("qwen4_exp", 3, 12);
  qwen4.is_qwen4_exp = true;
  qwen4.head_dim = 256;
  qwen4.partial_rotary_factor = 0.25;
  qwen4.rope_theta = 10000000.0;
  qwen4.max_position_embeddings = 262144;
  qwen4.indexer_n_heads = 4;
  qwen4.indexer_head_dim = 128;
  qwen4.indexer_compress_ratio = 4;
  qwen4.indexer_budget = 2048;

  expect(detect_kv_arch_adapter_kind(qwen4) ==
             KvArchAdapterKind::qwen4_qsa_hybrid,
         "detect qwen4_qsa_hybrid");
  auto adapter = create_kv_architecture_adapter(qwen4);
  expect(adapter->kind() == KvArchAdapterKind::qwen4_qsa_hybrid &&
             adapter->name() == "qwen4_qsa_hybrid",
         "qwen4_qsa_hybrid adapter identity");
  expect(adapter->evictable_layers().size() == 12U &&
             adapter->exempt_layers().size() == 36U &&
             adapter->has_recurrent_state() &&
             adapter->allows_intra_session_cold_kv_recall() &&
             adapter->never_backtrack_recurrent_on_recall(),
         "qwen4_qsa_hybrid 12L evictable + 36L GDN exempt invariants");

  for (const auto &pol : adapter->layer_policies()) {
    if (pol.layer_type == LayerType::linear_attention) {
      expect(pol.exempt_from_eviction &&
                 pol.eviction_policy == KvLayerEvictionPolicy::exempt_from_eviction &&
                 pol.requires_session_slab_checkpoint,
             "qwen4 GDN layers strictly exempt from page eviction");
    } else {
      expect(!pol.exempt_from_eviction &&
                 pol.eviction_policy ==
                     KvLayerEvictionPolicy::participate_paged_eviction &&
                 pol.allows_page_recall,
             "qwen4 QSA full_attention layers participate in ActKV + KVMem");
    }
  }

  for (const char *kv_dt : {"affine4_g128", "bf16"}) {
    for (KvAccelMode mode : {KvAccelMode::actkv_lite, KvAccelMode::kvmem,
                             KvAccelMode::kvmem_actkv}) {
      KvAccelSupportQuery q;
      q.max_context = 1048576U;
      q.kv_dtype = kv_dt;
      q.nvme_tier_ready = true;
      q.config.mode = mode;
      q.config.actkv_budget_tokens = 32768U;
      q.config.kvmem_disk_gb = 32.0;
      const auto res = adapter->resolve(q);
      expect(res.active && res.effective_mode == mode &&
                 res.inactive_reason.empty(),
             "qwen4_qsa_hybrid must resolve active for ActKV-Lite and KVMem");
    }
  }

  // Dynamic YaRN session length pre-selection (prevents mid-decode tier jump!).
  RopeScalingConfig dyn_cfg;
  dyn_cfg.mode = RopeScalingMode::dynamic_yarn;
  const auto stay_1x = resolve_session_effective_rope_scaling(
      dyn_cfg, 200000U, 32768, 262144U, 1048576U);
  expect(stay_1x.active && !stay_1x.scaling_applied &&
             stay_1x.effective_factor == 1.0 && stay_1x.tier_index == 0U,
         "200K + 32K <= 256K armed for 1M stays strictly 1.0x lossless with active=true");

  const auto preselect_2x = resolve_session_effective_rope_scaling(
      dyn_cfg, 250000U, 16384, 262144U, 524288U);
  expect(preselect_2x.active && preselect_2x.scaling_applied &&
             preselect_2x.effective_factor == 2.0 &&
             preselect_2x.tier_index == 1U,
         "250K prompt + 16K gen crosses 256K -> starts cleanly in tier=1 (s=2)");

  const auto preselect_4x = resolve_session_effective_rope_scaling(
      dyn_cfg, 515000U, 16384, 262144U, 1048576U);
  expect(preselect_4x.active && preselect_4x.scaling_applied &&
             preselect_4x.effective_factor == 4.0 &&
             preselect_4x.tier_index == 2U,
         "515K prompt + 16K gen crosses 512K -> starts cleanly in tier=2 (s=4)");

  const auto capped_by_max_ctx = resolve_session_effective_rope_scaling(
      dyn_cfg, 250000U, 100000, 262144U, 262144U);
  expect(!capped_by_max_ctx.active && !capped_by_max_ctx.scaling_applied &&
             capped_by_max_ctx.effective_factor == 1.0,
         "generation margin capped by max_context_tokens=256K stays inactive 1.0x");
}

} // namespace

int main() {
  try {
    test_mode_and_config_validation();
    test_pure_full_attention_adapter();
    test_hybrid_gdn_full_attn_adapter();
    test_mla_latent_adapter();
    test_rope_scaling_tiers_and_yarn_math();
    test_qwen4_qsa_hybrid_adapter_and_session_yarn();
    std::cout << "test_kv_arch_adapter passed\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
