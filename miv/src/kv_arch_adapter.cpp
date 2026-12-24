#include "omlx_m5/kv_accel.h"
#include "omlx_m5/kv_page_pool.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace omlx::m5 {
namespace {

using U32 = std::uint32_t;
using U64 = std::uint64_t;

U64 checked_mul(U64 a, U64 b) {
  if (a != 0ULL && b > std::numeric_limits<U64>::max() / a) {
    throw std::overflow_error("KV adapter byte geometry overflow");
  }
  return a * b;
}

std::vector<LayerType> effective_layer_types(const QwenModelConfig &config) {
  if (!config.layer_types.empty()) {
    return config.layer_types;
  }
  if (config.num_hidden_layers <= 0) {
    return {};
  }
  const LayerType fallback_type =
      config.is_mla ? LayerType::mla_attention : LayerType::full_attention;
  return std::vector<LayerType>(static_cast<std::size_t>(config.num_hidden_layers),
                                fallback_type);
}

bool is_bf16_dtype(std::string_view kv_dtype) noexcept {
  return kv_dtype.empty() || kv_accel_detail::ascii_iequals(kv_dtype, "bf16") ||
         kv_accel_detail::ascii_iequals(kv_dtype, "bfloat16");
}

bool is_affine4_dtype(std::string_view kv_dtype) noexcept {
  return kv_accel_detail::ascii_iequals(kv_dtype, "affine4_g128") ||
         kv_accel_detail::ascii_iequals(kv_dtype, "affine4");
}

bool is_fp4_kv_dtype(std::string_view kv_dtype) noexcept {
  return kv_accel_detail::ascii_iequals(kv_dtype, "fp4") ||
         kv_accel_detail::ascii_iequals(kv_dtype, "fp4_e2m1_e4m3") ||
         kv_accel_detail::ascii_iequals(kv_dtype, "official_fp4_kv");
}

U32 round_down_page(U32 tokens, U32 page_tokens) noexcept {
  if (page_tokens == 0U) {
    return tokens;
  }
  return (tokens / page_tokens) * page_tokens;
}

U32 compute_auto_budget_tokens(U32 max_context, U32 page_tokens,
                               U64 page_bytes_all_layers,
                               U64 memory_budget_bytes,
                               bool is_hybrid) noexcept {
  const U32 pt = page_tokens ? page_tokens : kDefaultKvPageTokens;
  const U32 min_budget = std::max<U32>(pt * 8U, 4096U);
  U32 target = 0U;
  if (max_context == 0U) {
    target = is_hybrid ? 65536U : 32768U;
  } else if (max_context <= 8192U) {
    target = max_context;
  } else if (memory_budget_bytes > 0ULL && page_bytes_all_layers > 0ULL) {
    // Scale auto budget with real UMA working-set capacity (up to 25% of
    // recommended working set for active KV pages). On large-UMA hosts (e.g.,
    // 256 GB M5 Ultra), hybrid GDN+Attention models avoid evicting Full-Attn KV
    // against full-history GDN recurrent state whenever UMA comfortably fits it.
    const U64 kv_budget_bytes = memory_budget_bytes / 4ULL;
    const U64 max_pages = kv_budget_bytes / page_bytes_all_layers;
    const U64 max_tok =
        std::min<U64>(max_pages * U64(pt), U64(std::numeric_limits<U32>::max()));
    const U32 arch_cap = is_hybrid ? max_context : std::min<U32>(max_context, 262144U);
    target = std::min<U32>(
        arch_cap, std::max<U32>(pt * 4U, static_cast<U32>(max_tok)));
  } else {
    const U32 cap = is_hybrid ? 65536U : 32768U;
    target = std::min<U32>(
        max_context, std::max<U32>(min_budget, std::min<U32>(max_context / 2U, cap)));
  }

  target = round_down_page(target, pt);
  if (max_context > 0U) {
    target = std::min<U32>(target, max_context);
  }
  if (target < pt) {
    target = max_context > 0U ? std::min<U32>(max_context, pt) : pt;
  }
  return target;
}

KvAccelResolution make_off_resolution(KvArchAdapterKind kind,
                                      KvAccelMode requested,
                                      std::string_view reason = {}) {
  KvAccelResolution res;
  res.adapter_kind = kind;
  res.requested_mode = requested;
  res.effective_mode = KvAccelMode::off;
  res.active = false;
  res.p1_actkv_enabled = false;
  res.p2_session_offload_enabled = false;
  res.p2_page_recall_enabled = false;
  res.inactive_reason = std::string(reason);
  return res;
}

void populate_budget_params(const KvArchitectureAdapter &adapter,
                            const KvAccelSupportQuery &query,
                            KvAccelResolution &res) {
  const U32 pt = query.page_tokens ? query.page_tokens : adapter.page_tokens();
  res.resolved_sink_pages = query.config.actkv_sink_pages;
  if (query.config.actkv_budget_tokens > 0U) {
    res.resolved_budget_tokens = query.config.actkv_budget_tokens;
    res.resolved_reserve_tokens = query.config.actkv_reserve_tokens;
  } else {
    res.resolved_budget_tokens = adapter.recommend_budget_tokens(
        query.max_context, query.memory_budget_bytes);
    if (res.resolved_budget_tokens > pt &&
        query.config.actkv_reserve_tokens >= res.resolved_budget_tokens) {
      res.resolved_reserve_tokens =
          round_down_page(res.resolved_budget_tokens / 2U, pt);
    } else {
      res.resolved_reserve_tokens = query.config.actkv_reserve_tokens;
    }
  }
}

} // namespace

KvArchAdapterKind
detect_kv_arch_adapter_kind(const QwenModelConfig &config) noexcept {
  // [MODEL:DeepSeek-V4.1-Flash] Explicitly isolate DeepSeek-V4.1 4-layer shared
  // CSA2 KV before indexer_n_heads / is_mla checks.
  if (config.is_deepseek_v41) {
    return KvArchAdapterKind::deepseek_v41_csa2;
  }
  if (config.indexer_n_heads > 0)
    return KvArchAdapterKind::qwen4_qsa_hybrid;
  if (config.is_mla || config.mla_attention_layers() > 0) {
    return KvArchAdapterKind::mla_latent;
  }
  if (config.linear_attention_layers() > 0) {
    return KvArchAdapterKind::hybrid_gdn_full_attn;
  }
  if (config.sliding_attention_layers() > 0) {
    return KvArchAdapterKind::hybrid_swa_full_attn;
  }
  return KvArchAdapterKind::full_attention;
}

std::unique_ptr<KvArchitectureAdapter>
create_kv_architecture_adapter(const QwenModelConfig &config, U32 page_tokens) {
  switch (detect_kv_arch_adapter_kind(config)) {
  case KvArchAdapterKind::deepseek_v41_csa2:
    return std::make_unique<DeepSeekV41Csa2Adapter>(config, page_tokens);
  case KvArchAdapterKind::mla_latent:
    return std::make_unique<MlaLatentAdapter>(config, page_tokens);
  case KvArchAdapterKind::qwen4_qsa_hybrid:
  case KvArchAdapterKind::hybrid_gdn_full_attn:
    return std::make_unique<HybridGdnFullAttnAdapter>(config, page_tokens);
  case KvArchAdapterKind::hybrid_swa_full_attn:
    return std::make_unique<HybridSwaFullAttnAdapter>(config, page_tokens);
  case KvArchAdapterKind::full_attention:
    return std::make_unique<PureFullAttentionAdapter>(config, page_tokens);
  }
  return std::make_unique<PureFullAttentionAdapter>(config, page_tokens);
}

// ============================================================================
// HybridSwaFullAttnAdapter
// ============================================================================

HybridSwaFullAttnAdapter::HybridSwaFullAttnAdapter(
    const QwenModelConfig &config, U32 page_tokens)
    : page_tokens_(page_tokens ? page_tokens : kDefaultKvPageTokens),
      kv_heads_(config.num_key_value_heads > 0
                    ? static_cast<U32>(config.num_key_value_heads)
                    : 0U),
      head_dim_(config.head_dim > 0 ? static_cast<U32>(config.head_dim) : 0U) {
  const auto types = effective_layer_types(config);
  policies_.reserve(types.size());
  for (std::size_t i = 0; i < types.size(); ++i) {
    KvLayerPolicy policy;
    policy.layer_index = static_cast<U32>(i);
    policy.layer_type = types[i];
    if (config.sliding_window_for_layer(i) == 0U &&
        types[i] == LayerType::full_attention) {
      policy.eviction_policy = KvLayerEvictionPolicy::participate_paged_eviction;
      policy.offload_granularity = KvLayerOffloadGranularity::page_level;
      policy.exempt_from_eviction = false;
      policy.allows_page_recall = true;
      policy.requires_session_slab_checkpoint = false;
      evictable_.push_back(static_cast<U32>(i));
    } else {
      // SWA layers are window-bounded and exempt from P1 eviction.
      policy.eviction_policy = KvLayerEvictionPolicy::exempt_from_eviction;
      policy.offload_granularity =
          KvLayerOffloadGranularity::session_checkpoint_only;
      policy.exempt_from_eviction = true;
      policy.allows_page_recall = false;
      policy.requires_session_slab_checkpoint = false;
      exempt_.push_back(static_cast<U32>(i));
    }
    policies_.push_back(policy);
  }
}

KvArchAdapterKind HybridSwaFullAttnAdapter::kind() const noexcept {
  return KvArchAdapterKind::hybrid_swa_full_attn;
}

std::string_view HybridSwaFullAttnAdapter::name() const noexcept {
  return kv_arch_adapter_kind_to_string(KvArchAdapterKind::hybrid_swa_full_attn);
}

U32 HybridSwaFullAttnAdapter::total_layers() const noexcept {
  return static_cast<U32>(policies_.size());
}

U32 HybridSwaFullAttnAdapter::page_tokens() const noexcept {
  return page_tokens_;
}

const std::vector<KvLayerPolicy> &
HybridSwaFullAttnAdapter::layer_policies() const noexcept {
  return policies_;
}

const KvLayerPolicy &
HybridSwaFullAttnAdapter::layer_policy(U32 layer_index) const {
  if (layer_index >= policies_.size()) {
    throw std::out_of_range("HybridSwaFullAttnAdapter layer_index out of range");
  }
  return policies_[layer_index];
}

std::span<const U32> HybridSwaFullAttnAdapter::evictable_layers() const noexcept {
  return evictable_;
}

std::span<const U32> HybridSwaFullAttnAdapter::exempt_layers() const noexcept {
  return exempt_;
}

bool HybridSwaFullAttnAdapter::has_recurrent_state() const noexcept {
  return false;
}

bool HybridSwaFullAttnAdapter::uses_latent_kv_pages() const noexcept {
  return false;
}

bool HybridSwaFullAttnAdapter::allows_intra_session_cold_kv_recall() const noexcept {
  return !evictable_.empty();
}

bool HybridSwaFullAttnAdapter::never_backtrack_recurrent_on_recall() const noexcept {
  return true;
}

bool HybridSwaFullAttnAdapter::supports_storage_format(
    KvStorageFormat format) const noexcept {
  return format == KvStorageFormat::BFloat16 ||
         format == KvStorageFormat::Affine4Group128;
}

bool HybridSwaFullAttnAdapter::supports_kv_dtype(
    std::string_view kv_dtype) const noexcept {
  return is_bf16_dtype(kv_dtype) || is_affine4_dtype(kv_dtype);
}

U64 HybridSwaFullAttnAdapter::kv_page_bytes_per_layer(
    KvStorageFormat format) const {
  if (!supports_storage_format(format)) {
    throw std::invalid_argument(
        "HybridSwaFullAttnAdapter: unsupported KV storage format");
  }
  if (kv_heads_ == 0U || head_dim_ == 0U || evictable_.empty()) {
    return 0ULL;
  }
  return checked_mul(2ULL,
                     kv_page_bytes(format, page_tokens_, kv_heads_, head_dim_));
}

U64 HybridSwaFullAttnAdapter::kv_page_bytes_all_evictable_layers(
    KvStorageFormat format) const {
  return checked_mul(static_cast<U64>(evictable_.size()),
                     kv_page_bytes_per_layer(format));
}

U32 HybridSwaFullAttnAdapter::recommend_budget_tokens(
    U32 max_context, U64 memory_budget_bytes) const noexcept {
  U64 page_bytes_all = 0ULL;
  try {
    page_bytes_all =
        kv_page_bytes_all_evictable_layers(KvStorageFormat::BFloat16);
  } catch (...) {
    page_bytes_all = 0ULL;
  }
  return compute_auto_budget_tokens(max_context, page_tokens_, page_bytes_all,
                                    memory_budget_bytes, false);
}

KvAccelResolution HybridSwaFullAttnAdapter::resolve(
    const KvAccelSupportQuery &query) const {
  const KvAccelMode req = query.config.mode;
  if (req == KvAccelMode::off) {
    return make_off_resolution(kind(), req);
  }
  if (!validate_kv_accel_config(query.config)) {
    return make_off_resolution(kind(), req, kv_accel_reason::kInvalidConfig);
  }
  if (!supports_kv_dtype(query.kv_dtype)) {
    return make_off_resolution(kind(), req,
                               kv_accel_reason::kUnsupportedStorageFormat);
  }
  if (evictable_.empty()) {
    return make_off_resolution(kind(), req, kv_accel_reason::kNoEvictableLayers);
  }
  const bool want_p1 = kv_accel_uses_actkv(req);
  const bool want_p2 = kv_accel_uses_kvmem(req);
  const bool nvme_disk_ok = query.config.kvmem_disk_gb > 0.0;
  const bool nvme_ok = nvme_disk_ok && query.nvme_tier_ready;
  if (want_p2 && !nvme_ok) {
    const std::string_view reason =
        !nvme_disk_ok ? kv_accel_reason::kNvmeDiskDisabled
                      : kv_accel_reason::kNvmeInitFailed;
    if (!want_p1) {
      return make_off_resolution(kind(), req, reason);
    }
    KvAccelResolution res;
    res.adapter_kind = kind();
    res.requested_mode = req;
    res.effective_mode = KvAccelMode::actkv_lite;
    res.active = true;
    res.p1_actkv_enabled = true;
    res.p2_session_offload_enabled = false;
    res.p2_page_recall_enabled = false;
    res.inactive_reason = std::string(reason);
    populate_budget_params(*this, query, res);
    return res;
  }
  KvAccelResolution res;
  res.adapter_kind = kind();
  res.requested_mode = req;
  res.effective_mode = req;
  res.active = true;
  res.p1_actkv_enabled = want_p1;
  res.p2_session_offload_enabled = want_p2;
  res.p2_page_recall_enabled = want_p1 && want_p2;
  populate_budget_params(*this, query, res);
  return res;
}

// ============================================================================
// PureFullAttentionAdapter
// ============================================================================

PureFullAttentionAdapter::PureFullAttentionAdapter(
    const QwenModelConfig &config, U32 page_tokens)
    : page_tokens_(page_tokens ? page_tokens : kDefaultKvPageTokens),
      kv_heads_(config.num_key_value_heads > 0
                    ? static_cast<U32>(config.num_key_value_heads)
                    : 0U),
      head_dim_(config.head_dim > 0 ? static_cast<U32>(config.head_dim) : 0U) {
  const auto types = effective_layer_types(config);
  policies_.reserve(types.size());
  for (std::size_t i = 0; i < types.size(); ++i) {
    KvLayerPolicy policy;
    policy.layer_index = static_cast<U32>(i);
    policy.layer_type = types[i];
    if (types[i] == LayerType::full_attention) {
      policy.eviction_policy = KvLayerEvictionPolicy::participate_paged_eviction;
      policy.offload_granularity = KvLayerOffloadGranularity::page_level;
      policy.exempt_from_eviction = false;
      policy.allows_page_recall = true;
      policy.requires_session_slab_checkpoint = false;
      evictable_.push_back(static_cast<U32>(i));
    } else {
      policy.eviction_policy = KvLayerEvictionPolicy::exempt_from_eviction;
      policy.offload_granularity =
          KvLayerOffloadGranularity::session_checkpoint_only;
      policy.exempt_from_eviction = true;
      policy.allows_page_recall = false;
      policy.requires_session_slab_checkpoint = true;
      exempt_.push_back(static_cast<U32>(i));
    }
    policies_.push_back(policy);
  }
}

KvArchAdapterKind PureFullAttentionAdapter::kind() const noexcept {
  return KvArchAdapterKind::full_attention;
}

std::string_view PureFullAttentionAdapter::name() const noexcept {
  return kv_arch_adapter_kind_to_string(KvArchAdapterKind::full_attention);
}

U32 PureFullAttentionAdapter::total_layers() const noexcept {
  return static_cast<U32>(policies_.size());
}

U32 PureFullAttentionAdapter::page_tokens() const noexcept {
  return page_tokens_;
}

const std::vector<KvLayerPolicy> &
PureFullAttentionAdapter::layer_policies() const noexcept {
  return policies_;
}

const KvLayerPolicy &
PureFullAttentionAdapter::layer_policy(U32 layer_index) const {
  if (layer_index >= policies_.size()) {
    throw std::out_of_range("PureFullAttentionAdapter layer_index out of range");
  }
  return policies_[layer_index];
}

std::span<const U32> PureFullAttentionAdapter::evictable_layers() const noexcept {
  return evictable_;
}

std::span<const U32> PureFullAttentionAdapter::exempt_layers() const noexcept {
  return exempt_;
}

bool PureFullAttentionAdapter::has_recurrent_state() const noexcept {
  return false;
}

bool PureFullAttentionAdapter::uses_latent_kv_pages() const noexcept {
  return false;
}

bool PureFullAttentionAdapter::allows_intra_session_cold_kv_recall() const noexcept {
  return !evictable_.empty();
}

bool PureFullAttentionAdapter::never_backtrack_recurrent_on_recall() const noexcept {
  return true;
}

bool PureFullAttentionAdapter::supports_storage_format(
    KvStorageFormat format) const noexcept {
  return format == KvStorageFormat::BFloat16 ||
         format == KvStorageFormat::Affine4Group128;
}

bool PureFullAttentionAdapter::supports_kv_dtype(
    std::string_view kv_dtype) const noexcept {
  return is_bf16_dtype(kv_dtype) || is_affine4_dtype(kv_dtype);
}

U64 PureFullAttentionAdapter::kv_page_bytes_per_layer(
    KvStorageFormat format) const {
  if (!supports_storage_format(format)) {
    throw std::invalid_argument(
        "PureFullAttentionAdapter: unsupported KV storage format");
  }
  if (kv_heads_ == 0U || head_dim_ == 0U) {
    return 0ULL;
  }
  // K slab page + V slab page.
  return checked_mul(2ULL,
                     kv_page_bytes(format, page_tokens_, kv_heads_, head_dim_));
}

U64 PureFullAttentionAdapter::kv_page_bytes_all_evictable_layers(
    KvStorageFormat format) const {
  return checked_mul(static_cast<U64>(evictable_.size()),
                     kv_page_bytes_per_layer(format));
}

U32 PureFullAttentionAdapter::recommend_budget_tokens(
    U32 max_context, U64 memory_budget_bytes) const noexcept {
  U64 page_bytes_all = 0ULL;
  try {
    page_bytes_all = kv_page_bytes_all_evictable_layers(KvStorageFormat::BFloat16);
  } catch (...) {
    page_bytes_all = 0ULL;
  }
  return compute_auto_budget_tokens(max_context, page_tokens_, page_bytes_all,
                                    memory_budget_bytes, false);
}

KvAccelResolution PureFullAttentionAdapter::resolve(
    const KvAccelSupportQuery &query) const {
  const KvAccelMode req = query.config.mode;
  if (req == KvAccelMode::off) {
    return make_off_resolution(kind(), req);
  }
  if (!validate_kv_accel_config(query.config)) {
    return make_off_resolution(kind(), req, kv_accel_reason::kInvalidConfig);
  }
  if (!supports_kv_dtype(query.kv_dtype)) {
    return make_off_resolution(kind(), req,
                               kv_accel_reason::kUnsupportedStorageFormat);
  }
  if (evictable_.empty()) {
    return make_off_resolution(kind(), req, kv_accel_reason::kNoEvictableLayers);
  }

  const bool want_p1 = kv_accel_uses_actkv(req);
  const bool want_p2 = kv_accel_uses_kvmem(req);
  const bool nvme_disk_ok = query.config.kvmem_disk_gb > 0.0;
  const bool nvme_ok = nvme_disk_ok && query.nvme_tier_ready;

  if (want_p2 && !nvme_ok) {
    const std::string_view reason =
        !nvme_disk_ok ? kv_accel_reason::kNvmeDiskDisabled
                      : kv_accel_reason::kNvmeInitFailed;
    if (!want_p1) {
      return make_off_resolution(kind(), req, reason);
    }
    // Degrade kvmem_actkv cleanly to actkv_lite while reporting why P2 is off.
    KvAccelResolution res;
    res.adapter_kind = kind();
    res.requested_mode = req;
    res.effective_mode = KvAccelMode::actkv_lite;
    res.active = true;
    res.p1_actkv_enabled = true;
    res.p2_session_offload_enabled = false;
    res.p2_page_recall_enabled = false;
    res.inactive_reason = std::string(reason);
    populate_budget_params(*this, query, res);
    return res;
  }

  KvAccelResolution res;
  res.adapter_kind = kind();
  res.requested_mode = req;
  res.effective_mode = req;
  res.active = true;
  res.p1_actkv_enabled = want_p1;
  res.p2_session_offload_enabled = want_p2;
  res.p2_page_recall_enabled = want_p1 && want_p2;
  populate_budget_params(*this, query, res);
  return res;
}

// ============================================================================
// HybridGdnFullAttnAdapter
// ============================================================================

HybridGdnFullAttnAdapter::HybridGdnFullAttnAdapter(
    const QwenModelConfig &config, U32 page_tokens)
    : has_qsa_(config.indexer_n_heads > 0),
      page_tokens_(page_tokens ? page_tokens : kDefaultKvPageTokens),
      kv_heads_(config.num_key_value_heads > 0
                    ? static_cast<U32>(config.num_key_value_heads)
                    : 0U),
      head_dim_(config.head_dim > 0 ? static_cast<U32>(config.head_dim) : 0U) {
  const auto types = effective_layer_types(config);
  policies_.reserve(types.size());
  for (std::size_t i = 0; i < types.size(); ++i) {
    KvLayerPolicy policy;
    policy.layer_index = static_cast<U32>(i);
    policy.layer_type = types[i];
    if (types[i] == LayerType::full_attention) {
      policy.eviction_policy = KvLayerEvictionPolicy::participate_paged_eviction;
      policy.offload_granularity = KvLayerOffloadGranularity::page_level;
      policy.exempt_from_eviction = false;
      policy.allows_page_recall = true;
      policy.requires_session_slab_checkpoint = false;
      evictable_.push_back(static_cast<U32>(i));
    } else {
      // linear_attention (GDN): O(1) recurrent state is strictly exempt from
      // P1 eviction and never backtracked on intra-session cold KV recall;
      // P2 archives/restores it only as a full-session UMA slab checkpoint.
      policy.eviction_policy = KvLayerEvictionPolicy::exempt_from_eviction;
      policy.offload_granularity =
          KvLayerOffloadGranularity::session_checkpoint_only;
      policy.exempt_from_eviction = true;
      policy.allows_page_recall = false;
      policy.requires_session_slab_checkpoint = true;
      exempt_.push_back(static_cast<U32>(i));
    }
    policies_.push_back(policy);
  }
}

KvArchAdapterKind HybridGdnFullAttnAdapter::kind() const noexcept {
  return has_qsa_ ? KvArchAdapterKind::qwen4_qsa_hybrid
                  : KvArchAdapterKind::hybrid_gdn_full_attn;
}

std::string_view HybridGdnFullAttnAdapter::name() const noexcept {
  return kv_arch_adapter_kind_to_string(kind());
}

U32 HybridGdnFullAttnAdapter::total_layers() const noexcept {
  return static_cast<U32>(policies_.size());
}

U32 HybridGdnFullAttnAdapter::page_tokens() const noexcept {
  return page_tokens_;
}

const std::vector<KvLayerPolicy> &
HybridGdnFullAttnAdapter::layer_policies() const noexcept {
  return policies_;
}

const KvLayerPolicy &
HybridGdnFullAttnAdapter::layer_policy(U32 layer_index) const {
  if (layer_index >= policies_.size()) {
    throw std::out_of_range("HybridGdnFullAttnAdapter layer_index out of range");
  }
  return policies_[layer_index];
}

std::span<const U32> HybridGdnFullAttnAdapter::evictable_layers() const noexcept {
  return evictable_;
}

std::span<const U32> HybridGdnFullAttnAdapter::exempt_layers() const noexcept {
  return exempt_;
}

bool HybridGdnFullAttnAdapter::has_recurrent_state() const noexcept {
  return !exempt_.empty();
}

bool HybridGdnFullAttnAdapter::uses_latent_kv_pages() const noexcept {
  return false;
}

bool HybridGdnFullAttnAdapter::allows_intra_session_cold_kv_recall() const noexcept {
  // Cold KV recall applies strictly to full_attention layers; GDN recurrent
  // state is never backtracked.
  return !evictable_.empty();
}

bool HybridGdnFullAttnAdapter::never_backtrack_recurrent_on_recall() const noexcept {
  return true;
}

bool HybridGdnFullAttnAdapter::supports_storage_format(
    KvStorageFormat format) const noexcept {
  return format == KvStorageFormat::BFloat16 ||
         format == KvStorageFormat::Affine4Group128;
}

bool HybridGdnFullAttnAdapter::supports_kv_dtype(
    std::string_view kv_dtype) const noexcept {
  return is_bf16_dtype(kv_dtype) || is_affine4_dtype(kv_dtype);
}

U64 HybridGdnFullAttnAdapter::kv_page_bytes_per_layer(
    KvStorageFormat format) const {
  if (!supports_storage_format(format)) {
    throw std::invalid_argument(
        "HybridGdnFullAttnAdapter: unsupported KV storage format");
  }
  if (kv_heads_ == 0U || head_dim_ == 0U || evictable_.empty()) {
    return 0ULL;
  }
  return checked_mul(2ULL,
                     kv_page_bytes(format, page_tokens_, kv_heads_, head_dim_));
}

U64 HybridGdnFullAttnAdapter::kv_page_bytes_all_evictable_layers(
    KvStorageFormat format) const {
  return checked_mul(static_cast<U64>(evictable_.size()),
                     kv_page_bytes_per_layer(format));
}

U32 HybridGdnFullAttnAdapter::recommend_budget_tokens(
    U32 max_context, U64 memory_budget_bytes) const noexcept {
  U64 page_bytes_all = 0ULL;
  try {
    page_bytes_all = kv_page_bytes_all_evictable_layers(KvStorageFormat::BFloat16);
  } catch (...) {
    page_bytes_all = 0ULL;
  }
  return compute_auto_budget_tokens(max_context, page_tokens_, page_bytes_all,
                                    memory_budget_bytes, true);
}

KvAccelResolution HybridGdnFullAttnAdapter::resolve(
    const KvAccelSupportQuery &query) const {
  const KvAccelMode req = query.config.mode;
  if (req == KvAccelMode::off) {
    return make_off_resolution(kind(), req);
  }
  if (!validate_kv_accel_config(query.config)) {
    return make_off_resolution(kind(), req, kv_accel_reason::kInvalidConfig);
  }
  if (!supports_kv_dtype(query.kv_dtype)) {
    return make_off_resolution(kind(), req,
                               kv_accel_reason::kUnsupportedStorageFormat);
  }

  const bool want_p1 = kv_accel_uses_actkv(req);
  const bool want_p2 = kv_accel_uses_kvmem(req);
  const bool nvme_disk_ok = query.config.kvmem_disk_gb > 0.0;
  const bool nvme_ok = nvme_disk_ok && query.nvme_tier_ready;
  const bool has_full_attn = !evictable_.empty();

  // Edge case: linear-only model with 0 full-attention layers.
  // P1 has nothing to evict, but P2 can still offload/restore GDN session slabs.
  if (!has_full_attn) {
    if (!want_p2) {
      return make_off_resolution(kind(), req,
                                 kv_accel_reason::kNoEvictableLayers);
    }
    if (!nvme_ok) {
      return make_off_resolution(kind(), req,
                                 !nvme_disk_ok
                                     ? kv_accel_reason::kNvmeDiskDisabled
                                     : kv_accel_reason::kNvmeInitFailed);
    }
    KvAccelResolution res;
    res.adapter_kind = kind();
    res.requested_mode = req;
    res.effective_mode = KvAccelMode::kvmem;
    res.active = true;
    res.p1_actkv_enabled = false;
    res.p2_session_offload_enabled = true;
    res.p2_page_recall_enabled = false;
    res.inactive_reason =
        want_p1 ? std::string(kv_accel_reason::kNoEvictableLayers) : std::string{};
    populate_budget_params(*this, query, res);
    return res;
  }

  if (want_p2 && !nvme_ok) {
    const std::string_view reason =
        !nvme_disk_ok ? kv_accel_reason::kNvmeDiskDisabled
                      : kv_accel_reason::kNvmeInitFailed;
    if (!want_p1) {
      return make_off_resolution(kind(), req, reason);
    }
    KvAccelResolution res;
    res.adapter_kind = kind();
    res.requested_mode = req;
    res.effective_mode = KvAccelMode::actkv_lite;
    res.active = true;
    res.p1_actkv_enabled = true;
    res.p2_session_offload_enabled = false;
    res.p2_page_recall_enabled = false;
    res.inactive_reason = std::string(reason);
    populate_budget_params(*this, query, res);
    return res;
  }

  KvAccelResolution res;
  res.adapter_kind = kind();
  res.requested_mode = req;
  res.effective_mode = req;
  res.active = true;
  res.p1_actkv_enabled = want_p1;
  res.p2_session_offload_enabled = want_p2;
  res.p2_page_recall_enabled = want_p1 && want_p2;
  populate_budget_params(*this, query, res);
  return res;
}

// ============================================================================
// MlaLatentAdapter
// ============================================================================

MlaLatentAdapter::MlaLatentAdapter(const QwenModelConfig &config,
                                   U32 page_tokens)
    : page_tokens_(page_tokens ? page_tokens : kDefaultKvPageTokens),
      kv_lora_rank_(config.kv_lora_rank > 0
                        ? static_cast<U32>(config.kv_lora_rank)
                        : 0U),
      qk_rope_head_dim_(config.qk_rope_head_dim > 0
                            ? static_cast<U32>(config.qk_rope_head_dim)
                            : 0U) {
  const auto types = effective_layer_types(config);
  policies_.reserve(types.size());
  for (std::size_t i = 0; i < types.size(); ++i) {
    KvLayerPolicy policy;
    policy.layer_index = static_cast<U32>(i);
    policy.layer_type = types[i];
    if (types[i] == LayerType::mla_attention ||
        types[i] == LayerType::full_attention) {
      policy.eviction_policy = KvLayerEvictionPolicy::participate_paged_eviction;
      policy.offload_granularity = KvLayerOffloadGranularity::page_level;
      policy.exempt_from_eviction = false;
      policy.allows_page_recall = true;
      policy.requires_session_slab_checkpoint = false;
      evictable_.push_back(static_cast<U32>(i));
    } else {
      policy.eviction_policy = KvLayerEvictionPolicy::exempt_from_eviction;
      policy.offload_granularity =
          KvLayerOffloadGranularity::session_checkpoint_only;
      policy.exempt_from_eviction = true;
      policy.allows_page_recall = false;
      policy.requires_session_slab_checkpoint = true;
      exempt_.push_back(static_cast<U32>(i));
    }
    policies_.push_back(policy);
  }
}

KvArchAdapterKind MlaLatentAdapter::kind() const noexcept {
  return KvArchAdapterKind::mla_latent;
}

std::string_view MlaLatentAdapter::name() const noexcept {
  return kv_arch_adapter_kind_to_string(KvArchAdapterKind::mla_latent);
}

U32 MlaLatentAdapter::total_layers() const noexcept {
  return static_cast<U32>(policies_.size());
}

U32 MlaLatentAdapter::page_tokens() const noexcept { return page_tokens_; }

const std::vector<KvLayerPolicy> &
MlaLatentAdapter::layer_policies() const noexcept {
  return policies_;
}

const KvLayerPolicy &MlaLatentAdapter::layer_policy(U32 layer_index) const {
  if (layer_index >= policies_.size()) {
    throw std::out_of_range("MlaLatentAdapter layer_index out of range");
  }
  return policies_[layer_index];
}

std::span<const U32> MlaLatentAdapter::evictable_layers() const noexcept {
  return evictable_;
}

std::span<const U32> MlaLatentAdapter::exempt_layers() const noexcept {
  return exempt_;
}

bool MlaLatentAdapter::has_recurrent_state() const noexcept {
  return !exempt_.empty();
}

bool MlaLatentAdapter::uses_latent_kv_pages() const noexcept { return true; }

bool MlaLatentAdapter::allows_intra_session_cold_kv_recall() const noexcept {
  return !evictable_.empty();
}

bool MlaLatentAdapter::never_backtrack_recurrent_on_recall() const noexcept {
  return true;
}

bool MlaLatentAdapter::supports_storage_format(
    KvStorageFormat format) const noexcept {
  // MLA stores compressed BF16 (c_kv + k_pe) latent vectors; Affine4Group128
  // GQA packing does not apply to MLA latent caches.
  return format == KvStorageFormat::BFloat16;
}

bool MlaLatentAdapter::supports_kv_dtype(
    std::string_view kv_dtype) const noexcept {
  return is_bf16_dtype(kv_dtype);
}

U64 MlaLatentAdapter::kv_page_bytes_per_layer(KvStorageFormat format) const {
  if (!supports_storage_format(format)) {
    throw std::invalid_argument(
        "MlaLatentAdapter: only bf16 latent cache format is supported");
  }
  const U64 lat = static_cast<U64>(kv_lora_rank_) + static_cast<U64>(qk_rope_head_dim_);
  if (lat == 0ULL) {
    return 0ULL;
  }
  // 64-token logical latent page: page_tokens * (kv_lora_rank + qk_rope_head_dim) * 2 B.
  return checked_mul(checked_mul(static_cast<U64>(page_tokens_), lat), 2ULL);
}

U64 MlaLatentAdapter::kv_page_bytes_all_evictable_layers(
    KvStorageFormat format) const {
  return checked_mul(static_cast<U64>(evictable_.size()),
                     kv_page_bytes_per_layer(format));
}

U32 MlaLatentAdapter::recommend_budget_tokens(
    U32 max_context, U64 memory_budget_bytes) const noexcept {
  U64 page_bytes_all = 0ULL;
  try {
    page_bytes_all = kv_page_bytes_all_evictable_layers(KvStorageFormat::BFloat16);
  } catch (...) {
    page_bytes_all = 0ULL;
  }
  return compute_auto_budget_tokens(max_context, page_tokens_, page_bytes_all,
                                    memory_budget_bytes, true);
}

KvAccelResolution
MlaLatentAdapter::resolve(const KvAccelSupportQuery &query) const {
  const KvAccelMode req = query.config.mode;
  if (req == KvAccelMode::off) {
    return make_off_resolution(kind(), req);
  }
  if (!validate_kv_accel_config(query.config)) {
    return make_off_resolution(kind(), req, kv_accel_reason::kInvalidConfig);
  }
  if (kv_lora_rank_ == 0U || qk_rope_head_dim_ == 0U ||
      (query.page_tokens != 0U && query.page_tokens != kDefaultKvPageTokens) ||
      page_tokens_ != kDefaultKvPageTokens) {
    return make_off_resolution(kind(), req,
                               kv_accel_reason::kMlaSubpathUnsupported);
  }
  if (!supports_kv_dtype(query.kv_dtype)) {
    return make_off_resolution(kind(), req,
                               kv_accel_reason::kUnsupportedStorageFormat);
  }
  if (evictable_.empty()) {
    return make_off_resolution(kind(), req, kv_accel_reason::kNoEvictableLayers);
  }
  if (!query.paged_latent_kernel_ready) {
    return make_off_resolution(kind(), req,
                               kv_accel_reason::kMlaPagedLatentUnavailable);
  }

  const bool want_p1 = kv_accel_uses_actkv(req);
  const bool want_p2 = kv_accel_uses_kvmem(req);
  const bool nvme_disk_ok = query.config.kvmem_disk_gb > 0.0;
  const bool nvme_ok = nvme_disk_ok && query.nvme_tier_ready;

  if (want_p2 && !nvme_ok) {
    const std::string_view reason =
        !nvme_disk_ok ? kv_accel_reason::kNvmeDiskDisabled
                      : kv_accel_reason::kNvmeInitFailed;
    if (!want_p1) {
      return make_off_resolution(kind(), req, reason);
    }
    KvAccelResolution res;
    res.adapter_kind = kind();
    res.requested_mode = req;
    res.effective_mode = KvAccelMode::actkv_lite;
    res.active = true;
    res.p1_actkv_enabled = true;
    res.p2_session_offload_enabled = false;
    res.p2_page_recall_enabled = false;
    res.inactive_reason = std::string(reason);
    populate_budget_params(*this, query, res);
    return res;
  }

  KvAccelResolution res;
  res.adapter_kind = kind();
  res.requested_mode = req;
  res.effective_mode = req;
  res.active = true;
  res.p1_actkv_enabled = want_p1;
  res.p2_session_offload_enabled = want_p2;
  res.p2_page_recall_enabled = want_p1 && want_p2;
  populate_budget_params(*this, query, res);
  return res;
}

// ============================================================================
// DeepSeekV41Csa2Adapter
// ============================================================================

DeepSeekV41Csa2Adapter::DeepSeekV41Csa2Adapter(const QwenModelConfig &config,
                                               U32 page_tokens)
    : page_tokens_(page_tokens ? page_tokens : kDefaultKvPageTokens),
      head_dim_(config.head_dim > 0 ? static_cast<U32>(config.head_dim) : 512U),
      index_head_dim_(config.index_head_dim > 0
                          ? static_cast<U32>(config.index_head_dim)
                          : 64U),
      sliding_window_(config.sliding_window > 0
                          ? static_cast<U32>(config.sliding_window)
                          : 128U) {
  const U32 total_layers =
      config.num_hidden_layers > 0 ? static_cast<U32>(config.num_hidden_layers)
                                   : 40U;
  std::vector<std::int32_t> kv_owners = config.kv_source_layer_ids;
  if (kv_owners.empty() && total_layers >= 21U) {
    kv_owners = {2, 8, 14, 20};
  }
  std::vector<std::int32_t> idx_owners = config.index_source_layer_ids;
  if (idx_owners.empty() && total_layers >= 21U) {
    idx_owners = {2, 8, 14, 20, 22, 26, 30, 34};
  }
  index_owner_layer_count_ = static_cast<U32>(idx_owners.size());

  policies_.reserve(total_layers);
  for (U32 i = 0U; i < total_layers; ++i) {
    const bool is_owner =
        std::find(kv_owners.begin(), kv_owners.end(),
                  static_cast<std::int32_t>(i)) != kv_owners.end();
    KvLayerPolicy policy;
    policy.layer_index = i;
    policy.layer_type = LayerType::mla_attention;
    if (is_owner) {
      policy.eviction_policy = KvLayerEvictionPolicy::participate_paged_eviction;
      policy.offload_granularity = KvLayerOffloadGranularity::page_level;
      policy.exempt_from_eviction = false;
      policy.allows_page_recall = true;
      policy.requires_session_slab_checkpoint = false;
      evictable_.push_back(i);
      std::uint32_t ratio = 1U;
      if (i < config.compress_ratios.size() && config.compress_ratios[i] > 1) {
        ratio = static_cast<std::uint32_t>(config.compress_ratios[i]);
      } else if (i < 20U && config.compress_ratios.empty()) {
        ratio = 2U;
      }
      owner_compress_ratios_.push_back(ratio);
    } else {
      policy.eviction_policy = KvLayerEvictionPolicy::exempt_from_eviction;
      policy.offload_granularity =
          KvLayerOffloadGranularity::session_checkpoint_only;
      policy.exempt_from_eviction = true;
      policy.allows_page_recall = false;
      policy.requires_session_slab_checkpoint = true;
      exempt_.push_back(i);
    }
    policies_.push_back(policy);
  }
}

KvArchAdapterKind DeepSeekV41Csa2Adapter::kind() const noexcept {
  return KvArchAdapterKind::deepseek_v41_csa2;
}

std::string_view DeepSeekV41Csa2Adapter::name() const noexcept {
  return kv_arch_adapter_kind_to_string(KvArchAdapterKind::deepseek_v41_csa2);
}

U32 DeepSeekV41Csa2Adapter::total_layers() const noexcept {
  return static_cast<U32>(policies_.size());
}

U32 DeepSeekV41Csa2Adapter::page_tokens() const noexcept { return page_tokens_; }

const std::vector<KvLayerPolicy> &
DeepSeekV41Csa2Adapter::layer_policies() const noexcept {
  return policies_;
}

const KvLayerPolicy &
DeepSeekV41Csa2Adapter::layer_policy(U32 layer_index) const {
  if (layer_index >= policies_.size()) {
    throw std::out_of_range("DeepSeekV41Csa2Adapter layer_index out of range");
  }
  return policies_[layer_index];
}

std::span<const U32>
DeepSeekV41Csa2Adapter::evictable_layers() const noexcept {
  return evictable_;
}

std::span<const U32> DeepSeekV41Csa2Adapter::exempt_layers() const noexcept {
  return exempt_;
}

bool DeepSeekV41Csa2Adapter::has_recurrent_state() const noexcept {
  return true;
}

bool DeepSeekV41Csa2Adapter::uses_latent_kv_pages() const noexcept {
  return true;
}

bool DeepSeekV41Csa2Adapter::allows_intra_session_cold_kv_recall() const noexcept {
  return !evictable_.empty();
}

bool DeepSeekV41Csa2Adapter::never_backtrack_recurrent_on_recall() const noexcept {
  return true;
}

bool DeepSeekV41Csa2Adapter::supports_storage_format(
    KvStorageFormat format) const noexcept {
  return format == KvStorageFormat::Fp4E2M1E4M3 ||
         format == KvStorageFormat::BFloat16;
}

bool DeepSeekV41Csa2Adapter::supports_kv_dtype(
    std::string_view kv_dtype) const noexcept {
  return is_fp4_kv_dtype(kv_dtype) || is_bf16_dtype(kv_dtype);
}

U64 DeepSeekV41Csa2Adapter::kv_page_bytes_per_layer(
    KvStorageFormat format) const {
  if (!supports_storage_format(format)) {
    throw std::invalid_argument(
        "DeepSeekV41Csa2Adapter: only fp4 and bf16 KV formats are supported");
  }
  if (head_dim_ == 0U) {
    return 0ULL;
  }
  // 1 KV latent head per owner layer (compressed K/V vector of head_dim).
  return kv_page_bytes(format, page_tokens_, 1U, head_dim_);
}

U64 DeepSeekV41Csa2Adapter::kv_page_bytes_all_evictable_layers(
    KvStorageFormat format) const {
  return checked_mul(static_cast<U64>(evictable_.size()),
                     kv_page_bytes_per_layer(format));
}

double DeepSeekV41Csa2Adapter::effective_bytes_per_token(
    KvStorageFormat format) const noexcept {
  // Exact CSA2 owner storage: each KV owner stores `vec_bytes / compress_ratio`
  // per logical token, plus each Indexer owner stores FP8 keys (`index_head_dim`
  // bytes + per-32 UE8M0 scale). On 1214 (owners [2,8,14] ratio 2 + [20] ratio 1,
  // 8 index owners dim=64):
  //   - FP4 (288 B/vec): 2.5 * 288 = 720 B Main KV + 8 * 66 = 528 B Indexer (+metadata)
  //   - Upper-bound accounting aligned with Stage 6 budget (~1.7 KiB/tok FP4, ~3.7 KiB/tok BF16).
  double vec_bytes = 0.0;
  if (format == KvStorageFormat::Fp4E2M1E4M3) {
    vec_bytes = static_cast<double>(head_dim_ / 2U + head_dim_ / 16U);
  } else {
    vec_bytes = static_cast<double>(head_dim_) * 2.0;
  }
  double main_per_tok = 0.0;
  for (const U32 ratio : owner_compress_ratios_) {
    main_per_tok += vec_bytes / static_cast<double>(std::max(1U, ratio));
  }
  const double idx_vec_bytes =
      static_cast<double>(index_head_dim_) +
      static_cast<double>((index_head_dim_ + 31U) / 32U);
  const double idx_per_tok =
      static_cast<double>(index_owner_layer_count_) * idx_vec_bytes;
  // Include 15% page alignment / slab overhead so capacity estimates match RSS.
  return (main_per_tok + idx_per_tok) * 1.15;
}

U64 DeepSeekV41Csa2Adapter::estimated_session_kv_bytes(
    KvStorageFormat format, U32 tokens) const noexcept {
  const double per_tok = effective_bytes_per_token(format);
  const double main_idx = per_tok * static_cast<double>(tokens);
  // Per-layer sliding window cache ([window * head_dim * bf16]) is bounded O(1).
  const double window_bytes =
      static_cast<double>(total_layers()) *
      static_cast<double>(sliding_window_) *
      static_cast<double>(head_dim_) * 2.0;
  return static_cast<U64>(std::ceil(main_idx + window_bytes));
}

bool DeepSeekV41Csa2Adapter::is_actkv_recommended(
    KvStorageFormat format, U32 max_context, U32 max_concurrency) noexcept {
  // For <=256K or FP4 KV, 4-layer CSA2 KV is already <=435 MiB/session (1.74 GiB at B=4).
  // ActKV is only recommended if user forces BF16 KV on B>=4 x 1M contexts.
  return format == KvStorageFormat::BFloat16 && max_context >= 1048576U &&
         max_concurrency >= 4U;
}

U32 DeepSeekV41Csa2Adapter::recommend_budget_tokens(
    U32 max_context, U64 memory_budget_bytes) const noexcept {
  U64 page_bytes_all = 0ULL;
  try {
    page_bytes_all =
        kv_page_bytes_all_evictable_layers(KvStorageFormat::Fp4E2M1E4M3);
  } catch (...) {
    page_bytes_all = 0ULL;
  }
  return compute_auto_budget_tokens(max_context, page_tokens_, page_bytes_all,
                                    memory_budget_bytes, true);
}

KvAccelResolution
DeepSeekV41Csa2Adapter::resolve(const KvAccelSupportQuery &query) const {
  const KvAccelMode req = query.config.mode;
  if (req == KvAccelMode::off) {
    return make_off_resolution(kind(), req);
  }
  if (!validate_kv_accel_config(query.config)) {
    return make_off_resolution(kind(), req, kv_accel_reason::kInvalidConfig);
  }
  if (!supports_kv_dtype(query.kv_dtype)) {
    return make_off_resolution(kind(), req,
                               kv_accel_reason::kUnsupportedStorageFormat);
  }
  if (evictable_.empty()) {
    return make_off_resolution(kind(), req, kv_accel_reason::kNoEvictableLayers);
  }

  const bool want_p1 = kv_accel_uses_actkv(req);
  const bool want_p2 = kv_accel_uses_kvmem(req);
  const bool nvme_disk_ok = query.config.kvmem_disk_gb > 0.0;
  const bool nvme_ok = nvme_disk_ok && query.nvme_tier_ready;

  if (want_p2 && !nvme_ok) {
    const std::string_view reason =
        !nvme_disk_ok ? kv_accel_reason::kNvmeDiskDisabled
                      : kv_accel_reason::kNvmeInitFailed;
    if (!want_p1) {
      return make_off_resolution(kind(), req, reason);
    }
    KvAccelResolution res;
    res.adapter_kind = kind();
    res.requested_mode = req;
    res.effective_mode = KvAccelMode::actkv_lite;
    res.active = true;
    res.p1_actkv_enabled = true;
    res.p2_session_offload_enabled = false;
    res.p2_page_recall_enabled = false;
    res.inactive_reason = std::string(reason);
    populate_budget_params(*this, query, res);
    return res;
  }

  KvAccelResolution res;
  res.adapter_kind = kind();
  res.requested_mode = req;
  res.effective_mode = req;
  res.active = true;
  res.p1_actkv_enabled = want_p1;
  res.p2_session_offload_enabled = want_p2;
  res.p2_page_recall_enabled = want_p1 && want_p2;
  populate_budget_params(*this, query, res);
  return res;
}

// ============================================================================
// Dynamic / Static YaRN RoPE Scaling & Frequency Table Generation
// ============================================================================

EffectiveRopeScaling
resolve_effective_rope_scaling(const RopeScalingConfig &cfg, U32 seq_len,
                               U32 model_orig_max,
                               U32 target_max_context) noexcept {
  const U32 orig_max =
      cfg.original_max_position_embeddings > 0U
          ? cfg.original_max_position_embeddings
          : (model_orig_max > 0U ? model_orig_max : 32768U);

  EffectiveRopeScaling res;
  res.mode = cfg.mode;
  res.original_max_position_embeddings = orig_max;
  res.effective_factor = 1.0;
  res.effective_mscale = 1.0;
  res.attn_scale_multiplier = 1.0;
  res.active = false;
  res.tier_index = 0U;
  res.scaling_applied = false;

  if (cfg.mode == RopeScalingMode::off) {
    return res;
  }

  if (cfg.mode == RopeScalingMode::dynamic_yarn) {
    if (seq_len <= orig_max) {
      // Strictly lossless native RoPE for all contexts <= orig_max (e.g. <=256K).
      // Report active=true when Dynamic YaRN is armed for target_max_context > orig_max,
      // while keeping scaling_applied=false, effective_factor=1.0, tier_index=0.
      res.active = (target_max_context > orig_max);
      res.scaling_applied = false;
      return res;
    }
    if (U64(seq_len) <= 2ULL * U64(orig_max)) {
      res.effective_factor = 2.0;
      res.tier_index = 1U;
    } else if (U64(seq_len) <= 4ULL * U64(orig_max)) {
      res.effective_factor = 4.0;
      res.tier_index = 2U;
    } else {
      const U64 mult = (U64(seq_len) + U64(orig_max) - 1ULL) / U64(orig_max);
      res.effective_factor = static_cast<double>(mult);
      res.tier_index =
          static_cast<U32>(std::min<U64>(mult, U64(std::numeric_limits<U32>::max())));
    }
    res.scaling_applied = (res.effective_factor > 1.0);
    res.active = (target_max_context > orig_max) || res.scaling_applied;
  } else if (cfg.mode == RopeScalingMode::static_yarn) {
    if (std::isfinite(cfg.yarn_factor) && cfg.yarn_factor > 1.0F) {
      res.effective_factor = static_cast<double>(cfg.yarn_factor);
    } else {
      const U32 ref_len = target_max_context > 0U ? target_max_context : seq_len;
      if (ref_len > orig_max) {
        const U64 mult = (U64(ref_len) + U64(orig_max) - 1ULL) / U64(orig_max);
        res.effective_factor = static_cast<double>(std::max<U64>(1ULL, mult));
      } else {
        res.effective_factor = 1.0;
      }
    }
    res.scaling_applied = (res.effective_factor > 1.0);
    res.active = res.scaling_applied;
    if (res.scaling_applied) {
      const double c = std::ceil(res.effective_factor);
      res.tier_index =
          (c >= static_cast<double>(std::numeric_limits<U32>::max()))
              ? std::numeric_limits<U32>::max()
              : static_cast<U32>(std::max<double>(1.0, c));
    }
  }

  if (res.scaling_applied && res.effective_factor > 1.0) {
    if (std::isfinite(cfg.mscale) && cfg.mscale > 0.0F) {
      res.effective_mscale = static_cast<double>(cfg.mscale);
    } else {
      res.effective_mscale = 0.1 * std::log(res.effective_factor) + 1.0;
    }
    res.attn_scale_multiplier = res.effective_mscale * res.effective_mscale;
  }
  return res;
}

U32 resolve_model_rotary_dim(const QwenModelConfig &config) noexcept {
  if (config.is_deepseek_v41 || config.is_mla || config.mla_attention_layers() > 0) {
    return config.qk_rope_head_dim > 0
               ? (static_cast<U32>(config.qk_rope_head_dim) & ~1U)
               : 0U;
  }
  if (config.head_dim <= 0) {
    return 0U;
  }
  const double pf =
      (std::isfinite(config.partial_rotary_factor) &&
       config.partial_rotary_factor > 0.0 &&
       config.partial_rotary_factor <= 1.0)
          ? config.partial_rotary_factor
          : 1.0;
  const long long rounded =
      std::llround(static_cast<double>(config.head_dim) * pf);
  if (rounded <= 0) {
    return 0U;
  }
  const U32 clamped =
      std::min<U32>(static_cast<U32>(rounded), static_cast<U32>(config.head_dim));
  return clamped & ~1U;
}

YarnRopeTable build_yarn_rope_table(U32 rotary_dim, double rope_theta,
                                    const RopeScalingConfig &cfg,
                                    const EffectiveRopeScaling &scaling) {
  if (rotary_dim == 0U || (rotary_dim % 2U) != 0U) {
    throw std::invalid_argument(
        "build_yarn_rope_table requires positive even rotary_dim");
  }
  if (!std::isfinite(rope_theta) || !(rope_theta > 1.0)) {
    throw std::invalid_argument(
        "build_yarn_rope_table requires finite rope_theta > 1.0");
  }

  constexpr double kTwoPi = 6.283185307179586476925286766559;
  const U32 half = rotary_dim / 2U;

  YarnRopeTable table;
  table.rotary_dim = rotary_dim;
  table.half_rotary_dim = half;
  table.rope_theta = rope_theta;
  table.scaling = scaling;
  table.inv_freq_f64.resize(half);
  table.inv_freq_f32.resize(half);
  table.freq_over_2pi_hi.resize(half);
  table.freq_over_2pi_lo.resize(half);

  const bool yarn_active = scaling.effective_factor > 1.0;
  double corr_low = 0.0;
  double corr_high = static_cast<double>(rotary_dim - 1U);
  if (yarn_active) {
    const double beta_fast =
        (std::isfinite(cfg.beta_fast) && cfg.beta_fast > 0.0F)
            ? static_cast<double>(cfg.beta_fast)
            : 32.0;
    const double beta_slow =
        (std::isfinite(cfg.beta_slow) && cfg.beta_slow > 0.0F &&
         cfg.beta_slow < beta_fast)
            ? static_cast<double>(cfg.beta_slow)
            : 1.0;
    const U32 orig_max = scaling.original_max_position_embeddings > 0U
                             ? scaling.original_max_position_embeddings
                             : 32768U;
    const double two_ln_base = 2.0 * std::log(rope_theta);
    auto find_correction_dim = [&](double num_rotations) -> double {
      return (static_cast<double>(rotary_dim) *
              std::log(static_cast<double>(orig_max) /
                       (num_rotations * kTwoPi))) /
             two_ln_base;
    };
    corr_low = std::max(std::floor(find_correction_dim(beta_fast)), 0.0);
    corr_high = std::min(std::ceil(find_correction_dim(beta_slow)),
                         static_cast<double>(rotary_dim - 1U));
    if (corr_low >= corr_high) {
      corr_high = corr_low + 0.001;
    }
  }
  table.correction_low = corr_low;
  table.correction_high = corr_high;

  for (U32 pair = 0U; pair < half; ++pair) {
    const double exp_arg =
        static_cast<double>(2U * pair) / static_cast<double>(rotary_dim);
    const double freq_extrap = 1.0 / std::pow(rope_theta, exp_arg);
    double freq = freq_extrap;
    if (yarn_active) {
      const double ramp = std::clamp(
          (static_cast<double>(pair) - corr_low) / (corr_high - corr_low), 0.0,
          1.0);
      const double extrap_factor = 1.0 - ramp;
      const double freq_interp = freq_extrap / scaling.effective_factor;
      freq = freq_interp * (1.0 - extrap_factor) + freq_extrap * extrap_factor;
    }
    table.inv_freq_f64[pair] = freq;
    table.inv_freq_f32[pair] = static_cast<float>(freq);

    // Double-float split of (freq / 2pi) for exact float32 FMA TwoProd range
    // reduction on Apple Silicon Metal up to 1M+ token positions.
    const double freq_over_2pi = freq / kTwoPi;
    const float hi = static_cast<float>(freq_over_2pi);
    const float lo = static_cast<float>(freq_over_2pi - static_cast<double>(hi));
    table.freq_over_2pi_hi[pair] = hi;
    table.freq_over_2pi_lo[pair] = lo;
  }

  return table;
}

YarnRopeTable build_model_yarn_rope_table(const QwenModelConfig &config,
                                          const RopeScalingConfig &cfg,
                                          U32 seq_len, U32 target_max_context) {
  const U32 rotary_dim = resolve_model_rotary_dim(config);
  const U32 orig_max = config.max_position_embeddings > 0
                           ? static_cast<U32>(config.max_position_embeddings)
                           : 32768U;
  const EffectiveRopeScaling scaling = resolve_effective_rope_scaling(
      cfg, seq_len, orig_max, target_max_context);
  return build_yarn_rope_table(rotary_dim, config.rope_theta, cfg, scaling);
}

std::string rope_scaling_cache_tag(RopeScalingMode mode,
                                   double effective_yarn_factor) {
  const double clamped =
      (std::isfinite(effective_yarn_factor) && effective_yarn_factor > 0.0)
          ? effective_yarn_factor
          : 1.0;
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << rope_scaling_mode_to_string(mode) << ':' << std::fixed
      << std::setprecision(6) << clamped;
  return oss.str();
}

std::string rope_scaling_cache_tag(const EffectiveRopeScaling &scaling) {
  return rope_scaling_cache_tag(scaling.mode, scaling.effective_factor);
}

} // namespace omlx::m5
