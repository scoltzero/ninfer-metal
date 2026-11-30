#include "omlx_m5/attention.h"
#include "omlx_m5/kv_page_pool.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace omlx::m5 {
namespace {

struct AttentionPostprocessParams {
  std::uint32_t query_heads = 0;
  std::uint32_t key_value_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t rotary_dim = 0;
  std::uint32_t tokens = 0;
  std::uint32_t query_token_stride = 0;
  std::uint32_t query_head_stride = 0;
  std::uint32_t key_token_stride = 0;
  std::uint32_t key_head_stride = 0;
  std::uint32_t start_position = 0;
  float epsilon = 0.0F;
  float theta = 0.0F;
  float weight_offset = 0.0F;
};

struct PagedAttentionParams {
  std::uint32_t query_heads = 0;
  std::uint32_t key_value_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t tokens = 0;
  std::uint32_t cache_start = 0;
  std::uint32_t cache_capacity = 0;
  std::uint32_t page_tokens = 0;
  std::uint32_t page_count = 0;
  std::uint32_t query_token_stride = 0;
  std::uint32_t query_head_stride = 0;
  std::uint32_t key_token_stride = 0;
  std::uint32_t value_token_stride = 0;
  std::uint32_t gate_token_stride = 0;
  std::uint32_t gate_head_stride = 0;
};

static_assert(sizeof(AttentionPostprocessParams) == 52);
static_assert(sizeof(PagedAttentionParams) == 56);

std::uint32_t checked_u32(std::uint64_t value, const char *label) {
  if (value > std::numeric_limits<std::uint32_t>::max()) {
    throw std::overflow_error(std::string(label) + " exceeds uint32");
  }
  return static_cast<std::uint32_t>(value);
}

std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right,
                               const char *label) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::overflow_error(std::string(label) + " overflow");
  }
  return left * right;
}

bool token_domain(std::uint32_t tokens) {
  return tokens >= 1 && (tokens <= 128 || tokens == 512 || tokens == 1024);
}

std::uint64_t strided_span(std::uint32_t tokens,
                           std::uint64_t token_stride_bytes,
                           std::uint64_t heads, std::uint64_t head_stride_bytes,
                           std::uint64_t head_bytes) {
  return checked_multiply(tokens - 1, token_stride_bytes,
                          "attention token span") +
         checked_multiply(heads - 1, head_stride_bytes, "attention head span") +
         head_bytes;
}

} // namespace

class AttentionPostprocessPlan::Impl {
public:
  AttentionPostprocessInfo info;
  AttentionPostprocessParams params;
  MetalCommandPlan command_plan;
  MetalBuffer params_buffer;
};

AttentionPostprocessPlan::AttentionPostprocessPlan() = default;
AttentionPostprocessPlan::AttentionPostprocessPlan(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
AttentionPostprocessPlan::AttentionPostprocessPlan(
    AttentionPostprocessPlan &&) noexcept = default;
AttentionPostprocessPlan &AttentionPostprocessPlan::operator=(
    AttentionPostprocessPlan &&) noexcept = default;
AttentionPostprocessPlan::~AttentionPostprocessPlan() = default;

bool AttentionPostprocessPlan::valid() const { return impl_ != nullptr; }

const AttentionPostprocessInfo &AttentionPostprocessPlan::info() const {
  if (impl_ == nullptr) {
    throw std::logic_error("attention postprocess plan is empty");
  }
  return impl_->info;
}

AttentionPostprocessPlan prepare_attention_postprocess(
    const MetalContext &context, const std::filesystem::path &metallib,
    const QwenModelConfig &config, std::uint32_t tokens) {
  const auto head_dim = checked_u32(config.head_dim, "attention head dim");
  const auto query_heads =
      checked_u32(config.num_attention_heads, "attention query heads");
  const auto key_value_heads =
      checked_u32(config.num_key_value_heads, "attention KV heads");
  const auto rotary_double =
      static_cast<double>(config.head_dim) * config.partial_rotary_factor;
  const auto rotary_dim =
      static_cast<std::uint32_t>(std::llround(rotary_double));
  if (!token_domain(tokens) || head_dim == 0 || query_heads == 0 ||
      key_value_heads == 0 || rotary_dim == 0 || rotary_dim > head_dim ||
      rotary_dim % 2 != 0 || std::abs(rotary_double - rotary_dim) > 1.0e-9 ||
      !std::isfinite(config.rms_norm_eps) || config.rms_norm_eps <= 0.0 ||
      !std::isfinite(config.rope_theta) || config.rope_theta <= 0.0) {
    throw std::invalid_argument("attention postprocess domain is invalid");
  }
  const auto query_head_bytes = checked_multiply(head_dim, 2, "query head");
  const auto query_head_stride =
      checked_multiply(head_dim, 4, "query/gate head stride");
  const auto query_token_stride = checked_multiply(
      query_heads, query_head_stride, "query/gate token stride");
  const auto key_head_stride = checked_multiply(head_dim, 2, "key head stride");
  const auto key_token_stride =
      checked_multiply(key_value_heads, key_head_stride, "key token stride");
  auto impl = std::make_unique<AttentionPostprocessPlan::Impl>();
  impl->info = {
      .executor_key =
          "attention.qk_norm_rope.h" + std::to_string(query_heads) + ".kv" +
          std::to_string(key_value_heads) + ".d" + std::to_string(head_dim) +
          ".r" + std::to_string(rotary_dim) + ".t" + std::to_string(tokens),
      .tokens = tokens,
      .query_heads = query_heads,
      .key_value_heads = key_value_heads,
      .head_dim = head_dim,
      .rotary_dim = rotary_dim,
      .epsilon = static_cast<float>(config.rms_norm_eps),
      .theta = config.rope_theta,
      .query_span_bytes = strided_span(tokens, query_token_stride, query_heads,
                                       query_head_stride, query_head_bytes),
      .key_span_bytes = strided_span(tokens, key_token_stride, key_value_heads,
                                     key_head_stride, key_head_stride),
      .norm_weight_bytes = key_head_stride,
  };
  impl->params = {
      .query_heads = query_heads,
      .key_value_heads = key_value_heads,
      .head_dim = head_dim,
      .rotary_dim = rotary_dim,
      .tokens = tokens,
      .query_token_stride = checked_u32(query_token_stride / 2, "query stride"),
      .query_head_stride =
          checked_u32(query_head_stride / 2, "query head stride"),
      .key_token_stride = checked_u32(key_token_stride / 2, "key stride"),
      .key_head_stride = head_dim,
      .start_position = 0,
      .epsilon = static_cast<float>(config.rms_norm_eps),
      .theta = static_cast<float>(config.rope_theta),
      .weight_offset = 0.0F,
  };
  context.register_library({
      .key = "b3.attention_postprocess.library",
      .path = metallib,
  });
  static_cast<void>(context.warmup_pipeline({
      .key = "b3.attention_postprocess.qk_norm_rope",
      .library_key = "b3.attention_postprocess.library",
      .function_name = "omlx_m5_attention_qk_norm_rope",
      .variant = "half_split_bf16",
  }));
  impl->params_buffer = context.make_buffer(sizeof(AttentionPostprocessParams));
  impl->command_plan = context.prepare_command_plan({
      .key = impl->info.executor_key,
      .dispatches = {{
          .pipeline_key = "b3.attention_postprocess.qk_norm_rope",
          .grid = {.width = 32,
                   .height = tokens * (query_heads + key_value_heads)},
          .threads_per_threadgroup = {.width = 32},
          .resources =
              {
                  {.argument_index = 0,
                   .resource_slot = 0,
                   .minimum_bytes = impl->info.query_span_bytes},
                  {.argument_index = 1,
                   .resource_slot = 1,
                   .minimum_bytes = impl->info.key_span_bytes},
                  {.argument_index = 2,
                   .resource_slot = 2,
                   .minimum_bytes = impl->info.norm_weight_bytes},
                  {.argument_index = 3,
                   .resource_slot = 3,
                   .minimum_bytes = impl->info.norm_weight_bytes},
                  {.argument_index = 4,
                   .resource_slot = 4,
                   .minimum_bytes = sizeof(AttentionPostprocessParams)},
              },
      }},
  });
  return AttentionPostprocessPlan(std::move(impl));
}

MetalSubmission execute_attention_postprocess(
    const MetalContext &context, const AttentionPostprocessPlan &plan,
    const ProjectionSplitOutputView &query,
    const ProjectionSplitOutputView &key, const MetalBuffer &query_norm,
    std::uint64_t query_norm_offset, const MetalBuffer &key_norm,
    std::uint64_t key_norm_offset, std::uint64_t start_position) {
  if (plan.impl_ == nullptr || query.buffer == nullptr ||
      key.buffer == nullptr || query.tokens != plan.impl_->info.tokens ||
      key.tokens != plan.impl_->info.tokens ||
      query.features !=
          plan.impl_->info.query_heads * plan.impl_->info.head_dim ||
      key.features !=
          plan.impl_->info.key_value_heads * plan.impl_->info.head_dim ||
      query.block_count != plan.impl_->info.query_heads ||
      query.block_features != plan.impl_->info.head_dim ||
      query.block_stride_bytes != plan.impl_->info.head_dim * 4ULL ||
      query.token_stride_bytes !=
          plan.impl_->info.query_heads * plan.impl_->info.head_dim * 4ULL ||
      !key.contiguous_per_token() ||
      key.token_stride_bytes !=
          plan.impl_->info.key_value_heads * plan.impl_->info.head_dim * 2ULL ||
      query.span_bytes < plan.impl_->info.query_span_bytes ||
      key.span_bytes < plan.impl_->info.key_span_bytes ||
      query_norm_offset % 2 != 0 || key_norm_offset % 2 != 0 ||
      start_position > std::numeric_limits<std::uint32_t>::max() ||
      start_position + plan.impl_->info.tokens - 1 >
          std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("attention postprocess invocation is invalid");
  }
  auto params = plan.impl_->params;
  params.start_position = static_cast<std::uint32_t>(start_position);
  std::vector<std::byte> params_bytes(sizeof(params));
  std::memcpy(params_bytes.data(), &params, sizeof(params));
  plan.impl_->params_buffer.write(params_bytes);
  const std::vector<MetalBufferBinding> bindings = {
      {0, query.buffer, query.offset},     {1, key.buffer, key.offset},
      {2, &query_norm, query_norm_offset}, {3, &key_norm, key_norm_offset},
      {4, &plan.impl_->params_buffer, 0},
  };
  return context.execute(plan.impl_->command_plan, bindings);
}

class PagedKvCache::Impl {
public:
  PagedKvCacheInfo info;
  std::unique_ptr<KvPagePool> pool;
  MetalBuffer keys;
  MetalBuffer values;
};

PagedKvCache::PagedKvCache(const MetalContext &context,
                           std::uint32_t key_value_heads,
                           std::uint32_t head_dim,
                           std::uint32_t capacity_tokens,
                           std::uint32_t page_tokens)
    : impl_(std::make_unique<Impl>()) {
  if (key_value_heads == 0 || head_dim == 0 || capacity_tokens == 0 ||
      page_tokens == 0) {
    throw std::invalid_argument("paged KV cache geometry is invalid");
  }
  const auto page_count =
      (static_cast<std::uint64_t>(capacity_tokens) + page_tokens - 1) /
      page_tokens;
  const auto bytes_per_token = checked_multiply(
      checked_multiply(key_value_heads, head_dim, "KV token values"), 2,
      "KV token bytes");
  const auto bytes_per_page =
      checked_multiply(bytes_per_token, page_tokens, "KV page bytes");
  const auto physical_pages = page_count + 1;
  const auto total_bytes =
      checked_multiply(physical_pages, bytes_per_page, "KV cache bytes");
  impl_->info = {
      .key_value_heads = key_value_heads,
      .head_dim = head_dim,
      .capacity_tokens = capacity_tokens,
      .page_tokens = page_tokens,
      .page_count = checked_u32(page_count, "KV page count"),
      .physical_page_count = checked_u32(physical_pages, "KV physical pages"),
      .bytes_per_token = bytes_per_token,
      .bytes_per_page = bytes_per_page,
      .key_bytes = total_bytes,
      .value_bytes = total_bytes,
  };
  impl_->keys = context.make_buffer(total_bytes);
  impl_->values = context.make_buffer(total_bytes);
  impl_->pool = std::make_unique<KvPagePool>(
      context, capacity_tokens, page_tokens, impl_->info.physical_page_count);
}

PagedKvCache::PagedKvCache(PagedKvCache &&) noexcept = default;
PagedKvCache &PagedKvCache::operator=(PagedKvCache &&) noexcept = default;
PagedKvCache::~PagedKvCache() = default;

const PagedKvCacheInfo &PagedKvCache::info() const { return impl_->info; }
std::uint32_t PagedKvCache::tokens() const { return impl_->pool->tokens(); }
std::uint32_t PagedKvCache::logical_rope_tokens() const {
  return impl_->pool->logical_rope_tokens();
}
std::uint32_t PagedKvCache::active_kv_tokens() const {
  return impl_->pool->active_kv_tokens();
}

void PagedKvCache::truncate(std::uint32_t tokens) {
  if (tokens > impl_->pool->tokens())
    throw std::out_of_range("paged KV truncate exceeds current tokens");
  impl_->pool->truncate(tokens);
}

void PagedKvCache::reset() { impl_->pool->reset(); }
const MetalBuffer &PagedKvCache::keys() const { return impl_->keys; }
const MetalBuffer &PagedKvCache::values() const { return impl_->values; }
const MetalBuffer &PagedKvCache::page_table() const {
  return impl_->pool->table_buffer();
}

class PagedAttentionPlan::Impl {
public:
  PagedAttentionInfo info;
  PagedAttentionParams params;
  MetalCommandPlan command_plan;
  MetalBuffer params_buffer;
};

PagedAttentionPlan::PagedAttentionPlan() = default;
PagedAttentionPlan::PagedAttentionPlan(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
PagedAttentionPlan::PagedAttentionPlan(PagedAttentionPlan &&) noexcept =
    default;
PagedAttentionPlan &
PagedAttentionPlan::operator=(PagedAttentionPlan &&) noexcept = default;
PagedAttentionPlan::~PagedAttentionPlan() = default;

bool PagedAttentionPlan::valid() const { return impl_ != nullptr; }

const PagedAttentionInfo &PagedAttentionPlan::info() const {
  if (impl_ == nullptr) {
    throw std::logic_error("paged attention plan is empty");
  }
  return impl_->info;
}

PagedAttentionPlan
prepare_paged_attention(const MetalContext &context,
                        const std::filesystem::path &metallib,
                        const QwenModelConfig &config, std::uint32_t tokens,
                        const PagedKvCacheInfo &cache) {
  const auto query_heads =
      checked_u32(config.num_attention_heads, "paged query heads");
  const auto key_value_heads =
      checked_u32(config.num_key_value_heads, "paged KV heads");
  const auto head_dim = checked_u32(config.head_dim, "paged head dim");
  if (!token_domain(tokens) || query_heads == 0 || key_value_heads == 0 ||
      query_heads % key_value_heads != 0 || head_dim == 0 || head_dim > 256 ||
      cache.key_value_heads != key_value_heads || cache.head_dim != head_dim ||
      cache.capacity_tokens == 0 || cache.page_tokens == 0 ||
      cache.page_count == 0 || cache.physical_page_count == 0) {
    throw std::invalid_argument("paged attention domain is invalid");
  }
  const auto query_head_bytes = checked_multiply(head_dim, 2, "paged query");
  const auto query_head_stride =
      checked_multiply(head_dim, 4, "paged query/gate stride");
  const auto query_token_stride = checked_multiply(
      query_heads, query_head_stride, "paged query token stride");
  const auto kv_token_stride = checked_multiply(
      checked_multiply(key_value_heads, head_dim, "paged KV token"), 2,
      "paged KV token bytes");
  auto impl = std::make_unique<PagedAttentionPlan::Impl>();
  impl->info = {
      .executor_key = "attention.paged.h" + std::to_string(query_heads) +
                      ".kv" + std::to_string(key_value_heads) + ".d" +
                      std::to_string(head_dim) + ".t" + std::to_string(tokens) +
                      ".p" + std::to_string(cache.page_tokens),
      .tokens = tokens,
      .query_heads = query_heads,
      .key_value_heads = key_value_heads,
      .head_dim = head_dim,
      .query_span_bytes = strided_span(tokens, query_token_stride, query_heads,
                                       query_head_stride, query_head_bytes),
      .key_span_bytes = checked_multiply(tokens, kv_token_stride, "paged key"),
      .value_span_bytes =
          checked_multiply(tokens, kv_token_stride, "paged value"),
      .gate_span_bytes = strided_span(tokens, query_token_stride, query_heads,
                                      query_head_stride, query_head_bytes),
      .output_bytes = checked_multiply(
          checked_multiply(
              tokens,
              checked_multiply(query_heads, head_dim, "paged output width"),
              "paged output values"),
          2, "paged output bytes"),
  };
  impl->params = {
      .query_heads = query_heads,
      .key_value_heads = key_value_heads,
      .head_dim = head_dim,
      .tokens = tokens,
      .cache_capacity = cache.capacity_tokens,
      .page_tokens = cache.page_tokens,
      .page_count = cache.physical_page_count,
      .query_token_stride = checked_u32(query_token_stride / 2, "query stride"),
      .query_head_stride = checked_u32(query_head_stride / 2, "query head"),
      .key_token_stride = checked_u32(kv_token_stride / 2, "key stride"),
      .value_token_stride = checked_u32(kv_token_stride / 2, "value stride"),
      .gate_token_stride = checked_u32(query_token_stride / 2, "gate stride"),
      .gate_head_stride = checked_u32(query_head_stride / 2, "gate head"),
  };
  context.register_library({
      .key = "b3.attention_postprocess.library",
      .path = metallib,
  });
  static_cast<void>(context.warmup_pipeline({
      .key = "b3.attention.paged_append",
      .library_key = "b3.attention_postprocess.library",
      .function_name = "omlx_m5_paged_kv_append",
      .variant = "bf16_page_major",
  }));
  static_cast<void>(context.warmup_pipeline({
      .key = "b3.attention.paged_causal",
      .library_key = "b3.attention_postprocess.library",
      .function_name = "omlx_m5_paged_causal_attention",
      .variant = "bf16_gqa",
  }));
  impl->params_buffer = context.make_buffer(sizeof(PagedAttentionParams));
  const auto kv_values = checked_multiply(
      tokens, checked_multiply(key_value_heads, head_dim, "append width"),
      "append values");
  impl->command_plan = context.prepare_command_plan({
      .key = impl->info.executor_key,
      .dispatches =
          {
              {
                  .pipeline_key = "b3.attention.paged_append",
                  .grid = {.width = kv_values},
                  .threads_per_threadgroup = {.width = 128},
                  .resources =
                      {
                          {.argument_index = 0,
                           .resource_slot = 1,
                           .minimum_bytes = impl->info.key_span_bytes},
                          {.argument_index = 1,
                           .resource_slot = 2,
                           .minimum_bytes = impl->info.value_span_bytes},
                          {.argument_index = 2,
                           .resource_slot = 4,
                           .minimum_bytes = cache.key_bytes},
                          {.argument_index = 3,
                           .resource_slot = 5,
                           .minimum_bytes = cache.value_bytes},
                          {.argument_index = 4,
                           .resource_slot = 8,
                           .minimum_bytes = cache.page_count * 4ULL},
                          {.argument_index = 5,
                           .resource_slot = 7,
                           .minimum_bytes = sizeof(PagedAttentionParams)},
                      },
              },
              {
                  .pipeline_key = "b3.attention.paged_causal",
                  .grid = {.width = 32, .height = tokens * query_heads},
                  .threads_per_threadgroup = {.width = 32},
                  .resources =
                      {
                          {.argument_index = 0,
                           .resource_slot = 0,
                           .minimum_bytes = impl->info.query_span_bytes},
                          {.argument_index = 1,
                           .resource_slot = 3,
                           .minimum_bytes = impl->info.gate_span_bytes},
                          {.argument_index = 2,
                           .resource_slot = 4,
                           .minimum_bytes = cache.key_bytes},
                          {.argument_index = 3,
                           .resource_slot = 5,
                           .minimum_bytes = cache.value_bytes},
                          {.argument_index = 4,
                           .resource_slot = 6,
                           .minimum_bytes = impl->info.output_bytes},
                          {.argument_index = 5,
                           .resource_slot = 8,
                           .minimum_bytes = cache.page_count * 4ULL},
                          {.argument_index = 6,
                           .resource_slot = 7,
                           .minimum_bytes = sizeof(PagedAttentionParams)},
                      },
              },
          },
  });
  return PagedAttentionPlan(std::move(impl));
}

MetalSubmission execute_paged_attention(const MetalContext &context,
                                        const PagedAttentionPlan &plan,
                                        const ProjectionSplitOutputView &query,
                                        const ProjectionSplitOutputView &key,
                                        const ProjectionSplitOutputView &value,
                                        const ProjectionSplitOutputView &gate,
                                        PagedKvCache &cache,
                                        MetalBuffer &output,
                                        std::uint64_t output_offset) {
  if (plan.impl_ == nullptr || cache.impl_ == nullptr ||
      query.buffer == nullptr || key.buffer == nullptr ||
      value.buffer == nullptr || gate.buffer == nullptr ||
      query.offset % 2 != 0 || key.offset % 2 != 0 ||
      value.offset % 2 != 0 || gate.offset % 2 != 0 ||
      output_offset % 2 != 0 || query.tokens != plan.impl_->info.tokens ||
      key.tokens != plan.impl_->info.tokens ||
      value.tokens != plan.impl_->info.tokens ||
      gate.tokens != plan.impl_->info.tokens ||
      query.features !=
          plan.impl_->info.query_heads * plan.impl_->info.head_dim ||
      gate.features != query.features ||
      key.features !=
          plan.impl_->info.key_value_heads * plan.impl_->info.head_dim ||
      value.features != key.features ||
      query.block_count != plan.impl_->info.query_heads ||
      gate.block_count != plan.impl_->info.query_heads ||
      query.block_features != plan.impl_->info.head_dim ||
      gate.block_features != plan.impl_->info.head_dim ||
      query.block_stride_bytes != plan.impl_->info.head_dim * 4ULL ||
      gate.block_stride_bytes != plan.impl_->info.head_dim * 4ULL ||
      query.token_stride_bytes !=
          static_cast<std::uint64_t>(plan.impl_->params.query_token_stride) *
              2ULL ||
      gate.token_stride_bytes !=
          static_cast<std::uint64_t>(plan.impl_->params.gate_token_stride) *
              2ULL ||
      !key.contiguous_per_token() || !value.contiguous_per_token() ||
      key.token_stride_bytes !=
          static_cast<std::uint64_t>(plan.impl_->params.key_token_stride) *
              2ULL ||
      value.token_stride_bytes !=
          static_cast<std::uint64_t>(plan.impl_->params.value_token_stride) *
              2ULL ||
      query.span_bytes < plan.impl_->info.query_span_bytes ||
      key.span_bytes < plan.impl_->info.key_span_bytes ||
      value.span_bytes < plan.impl_->info.value_span_bytes ||
      gate.span_bytes < plan.impl_->info.gate_span_bytes ||
      cache.impl_->info.key_value_heads != plan.impl_->info.key_value_heads ||
      cache.impl_->info.head_dim != plan.impl_->info.head_dim ||
      cache.impl_->info.capacity_tokens != plan.impl_->params.cache_capacity ||
      cache.impl_->info.page_tokens != plan.impl_->params.page_tokens ||
      cache.impl_->info.physical_page_count != plan.impl_->params.page_count ||
      static_cast<std::uint64_t>(cache.impl_->pool->active_kv_tokens()) +
              plan.impl_->info.tokens >
          cache.impl_->info.capacity_tokens) {
    throw std::invalid_argument("paged attention invocation is invalid");
  }
  auto params = plan.impl_->params;
  params.cache_start = cache.impl_->pool->active_kv_tokens();
  std::vector<std::byte> params_bytes(sizeof(params));
  std::memcpy(params_bytes.data(), &params, sizeof(params));
  plan.impl_->params_buffer.write(params_bytes);
  const std::vector<MetalBufferBinding> bindings = {
      {0, query.buffer, query.offset},
      {1, key.buffer, key.offset},
      {2, value.buffer, value.offset},
      {3, gate.buffer, gate.offset},
      {4, &cache.impl_->keys, 0},
      {5, &cache.impl_->values, 0},
      {6, &output, output_offset},
      {7, &plan.impl_->params_buffer, 0},
      {8, &cache.impl_->pool->table_buffer(), 0},
  };
  const auto copies = cache.impl_->pool->begin_append(plan.impl_->info.tokens);
  if (!copies.empty()) {
    cache.impl_->pool->abort();
    throw std::logic_error(
        "standalone KV cache has no retained-page COW owner");
  }
  try {
    auto submission = context.execute(plan.impl_->command_plan, bindings);
    cache.impl_->pool->commit(plan.impl_->info.tokens);
    return submission;
  } catch (...) {
    cache.impl_->pool->abort();
    throw;
  }
}

namespace {

template <typename T>
void write_pod_buffer(MetalBuffer &buffer, const T &value) {
  std::vector<std::byte> bytes(sizeof(T));
  std::memcpy(bytes.data(), &value, sizeof(T));
  buffer.write(bytes);
}

void register_page_score_library(const MetalContext &context,
                                 const std::filesystem::path &metallib) {
  context.register_library({
      .key = "kv_accel.attention_page_score.library",
      .path = metallib,
  });
}

void validate_page_score_common(const AttentionPageScoreInfo &info,
                                std::uint32_t query_heads,
                                std::uint32_t tokens,
                                std::uint32_t split_count,
                                std::uint32_t split_tokens,
                                std::uint32_t page_tokens,
                                std::uint32_t active_kv_tokens) {
  if (query_heads == 0 || query_heads > info.query_heads || tokens == 0 ||
      tokens > info.max_tokens || split_count == 0 ||
      split_count > info.max_splits || split_tokens == 0 || page_tokens == 0 ||
      page_tokens != info.page_tokens ||
      (active_kv_tokens + page_tokens - 1U) / page_tokens >
          info.max_active_pages) {
    throw std::invalid_argument("attention page score parameters out of bounds");
  }
}

} // namespace

class AttentionPageScorePlan::Impl {
public:
  AttentionPageScoreInfo info;
  MetalBuffer split_lse_params_buffer;
  MetalBuffer scan_params_buffer;
  MetalBuffer global_lse_buffer;
  MetalBuffer split_scores_buffer;
  MetalCommandPlan plan_from_split_lse;
  MetalCommandPlan plan_summary_affine4;
  MetalCommandPlan plan_exact_bf16;
  MetalCommandPlan plan_exact_affine4;
  MetalCommandPlan plan_exact_mla;
};

AttentionPageScorePlan::AttentionPageScorePlan() = default;
AttentionPageScorePlan::AttentionPageScorePlan(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
AttentionPageScorePlan::AttentionPageScorePlan(
    AttentionPageScorePlan &&) noexcept = default;
AttentionPageScorePlan &
AttentionPageScorePlan::operator=(AttentionPageScorePlan &&) noexcept = default;
AttentionPageScorePlan::~AttentionPageScorePlan() = default;

bool AttentionPageScorePlan::valid() const { return impl_ != nullptr; }

const AttentionPageScoreInfo &AttentionPageScorePlan::info() const {
  if (impl_ == nullptr) {
    throw std::logic_error("attention page score plan is empty");
  }
  return impl_->info;
}

const MetalBuffer &AttentionPageScorePlan::global_lse_buffer() const {
  if (impl_ == nullptr) {
    throw std::logic_error("attention page score plan is empty");
  }
  return impl_->global_lse_buffer;
}

const MetalBuffer &AttentionPageScorePlan::split_scores_buffer() const {
  if (impl_ == nullptr) {
    throw std::logic_error("attention page score plan is empty");
  }
  return impl_->split_scores_buffer;
}

AttentionPageScorePlan prepare_attention_page_score(
    const MetalContext &context, const std::filesystem::path &metallib,
    std::uint32_t query_heads, std::uint32_t key_value_heads,
    std::uint32_t head_dim, std::uint32_t max_tokens, std::uint32_t max_splits,
    std::uint32_t max_active_pages, std::uint32_t page_tokens) {
  if (query_heads == 0 || head_dim == 0 || max_tokens == 0 || max_splits == 0 ||
      max_active_pages == 0 || page_tokens == 0) {
    throw std::invalid_argument("attention page score plan geometry is invalid");
  }

  register_page_score_library(context, metallib);
  const auto warmup = [&](const char *key, const char *fn) {
    static_cast<void>(context.warmup_pipeline({
        .key = key,
        .library_key = "kv_accel.attention_page_score.library",
        .function_name = fn,
        .variant = "kv_accel_v1",
    }));
  };
  warmup("kv_accel.page_score.split_lse_finalize",
         "omlx_m5_attention_split_lse_finalize");
  warmup("kv_accel.page_score.from_split_lse",
         "omlx_m5_attention_page_score_from_split_lse");
  warmup("kv_accel.page_score.summary_affine4",
         "omlx_m5_attention_page_score_summary_affine4_g128");
  warmup("kv_accel.page_score.exact_bf16",
         "omlx_m5_attention_page_score_exact_bf16");
  warmup("kv_accel.page_score.exact_affine4",
         "omlx_m5_attention_page_score_exact_affine4_g128");
  warmup("kv_accel.page_score.exact_mla",
         "omlx_m5_attention_page_score_exact_mla_paged");

  const std::uint64_t max_rows =
      checked_multiply(max_tokens, query_heads, "page score rows");
  const std::uint64_t lse_bytes =
      checked_multiply(max_rows, sizeof(float), "page score global_lse");
  const std::uint64_t split_scores_bytes =
      checked_multiply(max_splits, sizeof(float), "page score split_scores");
  const std::uint64_t min_partial_bytes =
      checked_multiply(sizeof(float), 1U, "min partial");
  const std::uint64_t min_page_scores_bytes =
      checked_multiply(sizeof(float), 1U, "min page scores");

  auto impl = std::make_unique<AttentionPageScorePlan::Impl>();
  const std::string base_key =
      "kv_accel.page_score.h" + std::to_string(query_heads) + ".kv" +
      std::to_string(key_value_heads) + ".d" + std::to_string(head_dim) +
      ".t" + std::to_string(max_tokens) + ".s" + std::to_string(max_splits) +
      ".p" + std::to_string(max_active_pages) + ".pt" +
      std::to_string(page_tokens);
  impl->info = {
      .executor_key = base_key,
      .query_heads = query_heads,
      .key_value_heads = key_value_heads,
      .head_dim = head_dim,
      .max_tokens = max_tokens,
      .max_splits = max_splits,
      .max_active_pages = max_active_pages,
      .page_tokens = page_tokens,
      .workspace_bytes = lse_bytes + split_scores_bytes +
                         sizeof(AttentionSplitLsePageScoreParams) +
                         sizeof(AttentionPageScoreScanParams),
  };
  impl->split_lse_params_buffer =
      context.make_buffer(sizeof(AttentionSplitLsePageScoreParams));
  impl->scan_params_buffer =
      context.make_buffer(sizeof(AttentionPageScoreScanParams));
  impl->global_lse_buffer = context.make_buffer(lse_bytes);
  impl->split_scores_buffer = context.make_buffer(split_scores_bytes);

  const auto make_finalize_dispatch = [&](std::uint32_t pmax_slot,
                                          std::uint32_t psum_slot,
                                          std::uint32_t lse_slot,
                                          std::uint32_t params_slot,
                                          std::uint64_t params_bytes) {
    return MetalDispatchDescriptor{
        .pipeline_key = "kv_accel.page_score.split_lse_finalize",
        .grid = {.width = 128, .height = max_rows},
        .threads_per_threadgroup = {.width = 128},
        .resources =
            {
                {.argument_index = 0,
                 .resource_slot = pmax_slot,
                 .minimum_bytes = min_partial_bytes},
                {.argument_index = 1,
                 .resource_slot = psum_slot,
                 .minimum_bytes = min_partial_bytes},
                {.argument_index = 2,
                 .resource_slot = lse_slot,
                 .minimum_bytes = lse_bytes},
                {.argument_index = 3,
                 .resource_slot = params_slot,
                 .minimum_bytes = params_bytes},
            },
    };
  };

  impl->plan_from_split_lse = context.prepare_command_plan({
      .key = base_key + ".from_split_lse",
      .dispatches =
          {
              make_finalize_dispatch(0, 1, 2, 5,
                                     sizeof(AttentionSplitLsePageScoreParams)),
              {
                  .pipeline_key = "kv_accel.page_score.from_split_lse",
                  .grid = {.width = 32, .height = max_splits},
                  .threads_per_threadgroup = {.width = 32},
                  .resources =
                      {
                          {.argument_index = 0,
                           .resource_slot = 0,
                           .minimum_bytes = min_partial_bytes},
                          {.argument_index = 1,
                           .resource_slot = 1,
                           .minimum_bytes = min_partial_bytes},
                          {.argument_index = 2,
                           .resource_slot = 2,
                           .minimum_bytes = lse_bytes},
                          {.argument_index = 3,
                           .resource_slot = 3,
                           .minimum_bytes = split_scores_bytes},
                          {.argument_index = 4,
                           .resource_slot = 4,
                           .minimum_bytes = min_page_scores_bytes},
                          {.argument_index = 5,
                           .resource_slot = 5,
                           .minimum_bytes =
                               sizeof(AttentionSplitLsePageScoreParams)},
                      },
              },
          },
  });

  const auto make_kv_scan_plan = [&](const std::string &suffix,
                                     const char *pipeline_key,
                                     std::uint64_t second_grid_h) {
    return context.prepare_command_plan({
        .key = base_key + suffix,
        .dispatches =
            {
                make_finalize_dispatch(3, 4, 5, 7,
                                       sizeof(AttentionPageScoreScanParams)),
                {
                    .pipeline_key = pipeline_key,
                    .grid = {.width = 32, .height = second_grid_h},
                    .threads_per_threadgroup = {.width = 32},
                    .resources =
                        {
                            {.argument_index = 0,
                             .resource_slot = 0,
                             .minimum_bytes = 2},
                            {.argument_index = 1,
                             .resource_slot = 1,
                             .minimum_bytes = 2},
                            {.argument_index = 2,
                             .resource_slot = 2,
                             .minimum_bytes = 4},
                            {.argument_index = 3,
                             .resource_slot = 3,
                             .minimum_bytes = min_partial_bytes},
                            {.argument_index = 4,
                             .resource_slot = 4,
                             .minimum_bytes = min_partial_bytes},
                            {.argument_index = 5,
                             .resource_slot = 5,
                             .minimum_bytes = lse_bytes},
                            {.argument_index = 6,
                             .resource_slot = 6,
                             .minimum_bytes = min_page_scores_bytes},
                            {.argument_index = 7,
                             .resource_slot = 7,
                             .minimum_bytes =
                                 sizeof(AttentionPageScoreScanParams)},
                        },
                },
            },
    });
  };

  impl->plan_summary_affine4 = make_kv_scan_plan(
      ".summary_affine4", "kv_accel.page_score.summary_affine4", max_splits);
  impl->plan_exact_bf16 = make_kv_scan_plan(
      ".exact_bf16", "kv_accel.page_score.exact_bf16", max_active_pages);
  impl->plan_exact_affine4 = make_kv_scan_plan(
      ".exact_affine4", "kv_accel.page_score.exact_affine4", max_active_pages);

  impl->plan_exact_mla = context.prepare_command_plan({
      .key = base_key + ".exact_mla",
      .dispatches =
          {
              make_finalize_dispatch(4, 5, 6, 8,
                                     sizeof(AttentionPageScoreScanParams)),
              {
                  .pipeline_key = "kv_accel.page_score.exact_mla",
                  .grid = {.width = 32, .height = max_active_pages},
                  .threads_per_threadgroup = {.width = 32},
                  .resources =
                      {
                          {.argument_index = 0,
                           .resource_slot = 0,
                           .minimum_bytes = 2},
                          {.argument_index = 1,
                           .resource_slot = 1,
                           .minimum_bytes = 2},
                          {.argument_index = 2,
                           .resource_slot = 2,
                           .minimum_bytes = 2},
                          {.argument_index = 3,
                           .resource_slot = 3,
                           .minimum_bytes = 4},
                          {.argument_index = 4,
                           .resource_slot = 4,
                           .minimum_bytes = min_partial_bytes},
                          {.argument_index = 5,
                           .resource_slot = 5,
                           .minimum_bytes = min_partial_bytes},
                          {.argument_index = 6,
                           .resource_slot = 6,
                           .minimum_bytes = lse_bytes},
                          {.argument_index = 7,
                           .resource_slot = 7,
                           .minimum_bytes = min_page_scores_bytes},
                          {.argument_index = 8,
                           .resource_slot = 8,
                           .minimum_bytes =
                               sizeof(AttentionPageScoreScanParams)},
                      },
              },
          },
  });

  return AttentionPageScorePlan(std::move(impl));
}

MetalSubmission execute_attention_page_score_from_split_lse(
    const MetalContext &context, const AttentionPageScorePlan &plan,
    const MetalBuffer &partial_max, std::uint64_t partial_max_offset,
    const MetalBuffer &partial_sum, std::uint64_t partial_sum_offset,
    MetalBuffer &page_scores, std::uint64_t page_scores_offset,
    const AttentionSplitLsePageScoreParams &params) {
  if (plan.impl_ == nullptr) {
    throw std::invalid_argument("attention page score plan is empty");
  }
  validate_page_score_common(plan.impl_->info, params.query_heads,
                             params.tokens, params.split_count,
                             params.split_tokens, params.page_tokens,
                             params.active_kv_tokens);
  write_pod_buffer(plan.impl_->split_lse_params_buffer, params);
  const std::vector<MetalBufferBinding> bindings = {
      {0, &partial_max, partial_max_offset},
      {1, &partial_sum, partial_sum_offset},
      {2, &plan.impl_->global_lse_buffer, 0},
      {3, &plan.impl_->split_scores_buffer, 0},
      {4, &page_scores, page_scores_offset},
      {5, &plan.impl_->split_lse_params_buffer, 0},
  };
  return context.execute(plan.impl_->plan_from_split_lse, bindings);
}

namespace {

MetalSubmission execute_kv_page_score_scan_common(
    const MetalContext &context, const MetalCommandPlan &cmd_plan,
    MetalBuffer &params_buffer, const MetalBuffer &global_lse_buffer,
    const AttentionPageScoreInfo &info, const MetalBuffer &query,
    std::uint64_t query_offset, const MetalBuffer &cache_key,
    std::uint64_t cache_key_offset, const MetalBuffer &page_table,
    std::uint64_t page_table_offset, const MetalBuffer &partial_max,
    std::uint64_t partial_max_offset, const MetalBuffer &partial_sum,
    std::uint64_t partial_sum_offset, MetalBuffer &page_scores,
    std::uint64_t page_scores_offset,
    const AttentionPageScoreScanParams &params) {
  validate_page_score_common(info, params.query_heads, params.tokens,
                             params.split_count, params.split_tokens,
                             params.page_tokens, params.active_kv_tokens);
  if (params.key_value_heads == 0 || params.head_dim == 0 ||
      params.query_heads % params.key_value_heads != 0) {
    throw std::invalid_argument("attention page score head geometry invalid");
  }
  write_pod_buffer(params_buffer, params);
  const std::vector<MetalBufferBinding> bindings = {
      {0, &query, query_offset},
      {1, &cache_key, cache_key_offset},
      {2, &page_table, page_table_offset},
      {3, &partial_max, partial_max_offset},
      {4, &partial_sum, partial_sum_offset},
      {5, &global_lse_buffer, 0},
      {6, &page_scores, page_scores_offset},
      {7, &params_buffer, 0},
  };
  return context.execute(cmd_plan, bindings);
}

} // namespace

MetalSubmission execute_attention_page_score_summary_affine4(
    const MetalContext &context, const AttentionPageScorePlan &plan,
    const MetalBuffer &query, std::uint64_t query_offset,
    const MetalBuffer &cache_key, std::uint64_t cache_key_offset,
    const MetalBuffer &page_table, std::uint64_t page_table_offset,
    const MetalBuffer &partial_max, std::uint64_t partial_max_offset,
    const MetalBuffer &partial_sum, std::uint64_t partial_sum_offset,
    MetalBuffer &page_scores, std::uint64_t page_scores_offset,
    const AttentionPageScoreScanParams &params) {
  if (plan.impl_ == nullptr) {
    throw std::invalid_argument("attention page score plan is empty");
  }
  if (params.head_dim != 128U && params.head_dim != 256U) {
    throw std::invalid_argument(
        "affine4 summary page score requires head_dim 128 or 256");
  }
  return execute_kv_page_score_scan_common(
      context, plan.impl_->plan_summary_affine4, plan.impl_->scan_params_buffer,
      plan.impl_->global_lse_buffer, plan.impl_->info, query, query_offset,
      cache_key, cache_key_offset, page_table, page_table_offset, partial_max,
      partial_max_offset, partial_sum, partial_sum_offset, page_scores,
      page_scores_offset, params);
}

MetalSubmission execute_attention_page_score_exact_bf16(
    const MetalContext &context, const AttentionPageScorePlan &plan,
    const MetalBuffer &query, std::uint64_t query_offset,
    const MetalBuffer &cache_key, std::uint64_t cache_key_offset,
    const MetalBuffer &page_table, std::uint64_t page_table_offset,
    const MetalBuffer &partial_max, std::uint64_t partial_max_offset,
    const MetalBuffer &partial_sum, std::uint64_t partial_sum_offset,
    MetalBuffer &page_scores, std::uint64_t page_scores_offset,
    const AttentionPageScoreScanParams &params) {
  if (plan.impl_ == nullptr) {
    throw std::invalid_argument("attention page score plan is empty");
  }
  return execute_kv_page_score_scan_common(
      context, plan.impl_->plan_exact_bf16, plan.impl_->scan_params_buffer,
      plan.impl_->global_lse_buffer, plan.impl_->info, query, query_offset,
      cache_key, cache_key_offset, page_table, page_table_offset, partial_max,
      partial_max_offset, partial_sum, partial_sum_offset, page_scores,
      page_scores_offset, params);
}

MetalSubmission execute_attention_page_score_exact_affine4(
    const MetalContext &context, const AttentionPageScorePlan &plan,
    const MetalBuffer &query, std::uint64_t query_offset,
    const MetalBuffer &cache_key, std::uint64_t cache_key_offset,
    const MetalBuffer &page_table, std::uint64_t page_table_offset,
    const MetalBuffer &partial_max, std::uint64_t partial_max_offset,
    const MetalBuffer &partial_sum, std::uint64_t partial_sum_offset,
    MetalBuffer &page_scores, std::uint64_t page_scores_offset,
    const AttentionPageScoreScanParams &params) {
  if (plan.impl_ == nullptr) {
    throw std::invalid_argument("attention page score plan is empty");
  }
  if (params.head_dim != 128U && params.head_dim != 256U) {
    throw std::invalid_argument(
        "affine4 exact page score requires head_dim 128 or 256");
  }
  return execute_kv_page_score_scan_common(
      context, plan.impl_->plan_exact_affine4, plan.impl_->scan_params_buffer,
      plan.impl_->global_lse_buffer, plan.impl_->info, query, query_offset,
      cache_key, cache_key_offset, page_table, page_table_offset, partial_max,
      partial_max_offset, partial_sum, partial_sum_offset, page_scores,
      page_scores_offset, params);
}

MetalSubmission execute_attention_page_score_exact_mla(
    const MetalContext &context, const AttentionPageScorePlan &plan,
    const MetalBuffer &q_abs, std::uint64_t q_abs_offset,
    const MetalBuffer &query, std::uint64_t query_offset,
    const MetalBuffer &latent_cache, std::uint64_t latent_cache_offset,
    const MetalBuffer &page_table, std::uint64_t page_table_offset,
    const MetalBuffer &partial_max, std::uint64_t partial_max_offset,
    const MetalBuffer &partial_sum, std::uint64_t partial_sum_offset,
    MetalBuffer &page_scores, std::uint64_t page_scores_offset,
    const AttentionPageScoreScanParams &params) {
  if (plan.impl_ == nullptr) {
    throw std::invalid_argument("attention page score plan is empty");
  }
  validate_page_score_common(plan.impl_->info, params.query_heads,
                             params.tokens, params.split_count,
                             params.split_tokens, params.page_tokens,
                             params.active_kv_tokens);
  if (params.head_dim == 0 || params.kv_lora_rank == 0) {
    throw std::invalid_argument("MLA page score geometry invalid");
  }
  write_pod_buffer(plan.impl_->scan_params_buffer, params);
  const std::vector<MetalBufferBinding> bindings = {
      {0, &q_abs, q_abs_offset},
      {1, &query, query_offset},
      {2, &latent_cache, latent_cache_offset},
      {3, &page_table, page_table_offset},
      {4, &partial_max, partial_max_offset},
      {5, &partial_sum, partial_sum_offset},
      {6, &plan.impl_->global_lse_buffer, 0},
      {7, &page_scores, page_scores_offset},
      {8, &plan.impl_->scan_params_buffer, 0},
  };
  return context.execute(plan.impl_->plan_exact_mla, bindings);
}

class KvAffine4SummaryRefreshPlan::Impl {
public:
  KvAffine4SummaryRefreshInfo info;
  MetalBuffer params_buffer;
  MetalCommandPlan command_plan;
};

KvAffine4SummaryRefreshPlan::KvAffine4SummaryRefreshPlan() = default;
KvAffine4SummaryRefreshPlan::KvAffine4SummaryRefreshPlan(
    std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
KvAffine4SummaryRefreshPlan::KvAffine4SummaryRefreshPlan(
    KvAffine4SummaryRefreshPlan &&) noexcept = default;
KvAffine4SummaryRefreshPlan &KvAffine4SummaryRefreshPlan::operator=(
    KvAffine4SummaryRefreshPlan &&) noexcept = default;
KvAffine4SummaryRefreshPlan::~KvAffine4SummaryRefreshPlan() = default;

bool KvAffine4SummaryRefreshPlan::valid() const { return impl_ != nullptr; }

const KvAffine4SummaryRefreshInfo &KvAffine4SummaryRefreshPlan::info() const {
  if (impl_ == nullptr) {
    throw std::logic_error("KV affine4 summary refresh plan is empty");
  }
  return impl_->info;
}

KvAffine4SummaryRefreshPlan prepare_kv_affine4_summary_refresh(
    const MetalContext &context, const std::filesystem::path &metallib,
    std::uint32_t key_value_heads, std::uint32_t head_dim,
    std::uint32_t max_pages, std::uint32_t page_tokens) {
  if (key_value_heads == 0 || (head_dim != 128U && head_dim != 256U) ||
      max_pages == 0 || page_tokens == 0) {
    throw std::invalid_argument(
        "KV affine4 summary refresh geometry is invalid");
  }
  register_page_score_library(context, metallib);
  static_cast<void>(context.warmup_pipeline({
      .key = "kv_accel.summary_refresh.affine4_g128",
      .library_key = "kv_accel.attention_page_score.library",
      .function_name = "omlx_m5_refresh_kv_page_summary_affine4_g128",
      .variant = "kv_accel_v1",
  }));

  auto impl = std::make_unique<KvAffine4SummaryRefreshPlan::Impl>();
  impl->info = {
      .executor_key = "kv_accel.summary_refresh.kv" +
                      std::to_string(key_value_heads) + ".d" +
                      std::to_string(head_dim) + ".p" +
                      std::to_string(max_pages) + ".pt" +
                      std::to_string(page_tokens),
      .key_value_heads = key_value_heads,
      .head_dim = head_dim,
      .max_pages = max_pages,
      .page_tokens = page_tokens,
  };
  impl->params_buffer =
      context.make_buffer(sizeof(KvAffine4SummaryRefreshParams));
  impl->command_plan = context.prepare_command_plan({
      .key = impl->info.executor_key,
      .dispatches = {{
          .pipeline_key = "kv_accel.summary_refresh.affine4_g128",
          .grid = {.width = 32,
                   .height = checked_multiply(max_pages, key_value_heads,
                                              "summary refresh grid")},
          .threads_per_threadgroup = {.width = 32},
          .resources =
              {
                  {.argument_index = 0, .resource_slot = 0, .minimum_bytes = 32},
                  {.argument_index = 1, .resource_slot = 1, .minimum_bytes = 32},
                  {.argument_index = 2, .resource_slot = 2, .minimum_bytes = 4},
                  {.argument_index = 3, .resource_slot = 3, .minimum_bytes = 4},
                  {.argument_index = 4, .resource_slot = 4, .minimum_bytes = 32},
                  {.argument_index = 5,
                   .resource_slot = 5,
                   .minimum_bytes = sizeof(KvAffine4SummaryRefreshParams)},
              },
      }},
  });
  return KvAffine4SummaryRefreshPlan(std::move(impl));
}

MetalSubmission execute_kv_affine4_summary_refresh(
    const MetalContext &context, const KvAffine4SummaryRefreshPlan &plan,
    MetalBuffer &cache_key, std::uint64_t cache_key_offset,
    MetalBuffer &cache_value, std::uint64_t cache_value_offset,
    const MetalBuffer &page_ids, std::uint64_t page_ids_offset,
    const MetalBuffer &dirty_valid_tokens,
    std::uint64_t dirty_valid_tokens_offset,
    MetalBuffer &compact_key_summaries,
    std::uint64_t compact_key_summaries_offset,
    const KvAffine4SummaryRefreshParams &params) {
  if (plan.impl_ == nullptr || params.num_pages == 0 ||
      params.num_pages > plan.impl_->info.max_pages ||
      params.key_value_heads != plan.impl_->info.key_value_heads ||
      params.head_dim != plan.impl_->info.head_dim ||
      params.page_tokens != plan.impl_->info.page_tokens) {
    throw std::invalid_argument(
        "KV affine4 summary refresh invocation is invalid");
  }
  write_pod_buffer(plan.impl_->params_buffer, params);
  const std::vector<MetalBufferBinding> bindings = {
      {0, &cache_key, cache_key_offset},
      {1, &cache_value, cache_value_offset},
      {2, &page_ids, page_ids_offset},
      {3, &dirty_valid_tokens, dirty_valid_tokens_offset},
      {4, &compact_key_summaries, compact_key_summaries_offset},
      {5, &plan.impl_->params_buffer, 0},
  };
  return context.execute(plan.impl_->command_plan, bindings);
}

namespace {

void validate_obs_page_score_common(const AttentionObsPageScoreInfo &info,
                                    const AttentionObsPageScoreParams &params) {
  if (params.query_heads == 0 || params.query_heads > info.query_heads ||
      params.window_len == 0 || params.window_len > info.max_window_len ||
      params.page_tokens == 0 || params.page_tokens != info.page_tokens ||
      params.active_kv_tokens == 0) {
    throw std::invalid_argument(
        "attention obs page score parameters out of bounds");
  }
  const std::uint32_t num_pages =
      (params.active_kv_tokens + params.page_tokens - 1U) / params.page_tokens;
  const std::uint32_t stride_pages =
      (params.active_pages >= num_pages) ? params.active_pages : num_pages;
  if (num_pages == 0 || stride_pages > info.max_active_pages) {
    throw std::invalid_argument(
        "attention obs page score active_pages exceeds plan envelope");
  }
}

} // namespace

class AttentionObsPageScorePlan::Impl {
public:
  AttentionObsPageScoreInfo info;
  MetalBuffer capture_params_buffer;
  MetalBuffer obs_params_buffer;
  MetalBuffer page_lse_buffer;
  MetalBuffer global_lse_buffer;
  MetalCommandPlan plan_capture_ring;
  MetalCommandPlan plan_obs_affine4;
  MetalCommandPlan plan_obs_bf16;
  MetalCommandPlan plan_obs_mla;
};

AttentionObsPageScorePlan::AttentionObsPageScorePlan() = default;
AttentionObsPageScorePlan::AttentionObsPageScorePlan(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
AttentionObsPageScorePlan::AttentionObsPageScorePlan(
    AttentionObsPageScorePlan &&) noexcept = default;
AttentionObsPageScorePlan &AttentionObsPageScorePlan::operator=(
    AttentionObsPageScorePlan &&) noexcept = default;
AttentionObsPageScorePlan::~AttentionObsPageScorePlan() = default;

bool AttentionObsPageScorePlan::valid() const { return impl_ != nullptr; }

const AttentionObsPageScoreInfo &AttentionObsPageScorePlan::info() const {
  if (impl_ == nullptr) {
    throw std::logic_error("attention obs page score plan is empty");
  }
  return impl_->info;
}

const MetalBuffer &AttentionObsPageScorePlan::page_lse_buffer() const {
  if (impl_ == nullptr) {
    throw std::logic_error("attention obs page score plan is empty");
  }
  return impl_->page_lse_buffer;
}

const MetalBuffer &AttentionObsPageScorePlan::global_lse_buffer() const {
  if (impl_ == nullptr) {
    throw std::logic_error("attention obs page score plan is empty");
  }
  return impl_->global_lse_buffer;
}

AttentionObsPageScorePlan prepare_attention_obs_page_score(
    const MetalContext &context, const std::filesystem::path &metallib,
    std::uint32_t query_heads, std::uint32_t key_value_heads,
    std::uint32_t head_dim, std::uint32_t max_window_len,
    std::uint32_t max_active_pages, std::uint32_t page_tokens) {
  if (query_heads == 0 || head_dim == 0 || max_window_len == 0 ||
      max_active_pages == 0 || page_tokens == 0) {
    throw std::invalid_argument(
        "attention obs page score plan geometry is invalid");
  }

  register_page_score_library(context, metallib);
  const auto warmup = [&](const char *key, const char *fn) {
    static_cast<void>(context.warmup_pipeline({
        .key = key,
        .library_key = "kv_accel.attention_page_score.library",
        .function_name = fn,
        .variant = "kv_accel_v1",
    }));
  };
  warmup("kv_accel.obs_page_score.capture_ring_bf16",
         "omlx_m5_capture_tail_queries_ring_bf16");
  warmup("kv_accel.obs_page_score.lse_affine4",
         "omlx_m5_attention_page_score_obs_lse_affine4_g128");
  warmup("kv_accel.obs_page_score.lse_bf16",
         "omlx_m5_attention_page_score_obs_lse_bf16");
  warmup("kv_accel.obs_page_score.lse_mla",
         "omlx_m5_attention_page_score_obs_lse_mla_paged");
  warmup("kv_accel.obs_page_score.lse_finalize",
         "omlx_m5_attention_page_score_obs_lse_finalize");
  warmup("kv_accel.obs_page_score.lse_reduce",
         "omlx_m5_attention_page_score_obs_lse_reduce");

  const std::uint64_t max_rows =
      checked_multiply(max_window_len, query_heads, "obs page score rows");
  const std::uint64_t page_lse_elems = checked_multiply(
      max_rows, max_active_pages, "obs page_lse elements");
  const std::uint64_t page_lse_bytes =
      checked_multiply(page_lse_elems, sizeof(float), "obs page_lse bytes");
  const std::uint64_t global_lse_bytes =
      checked_multiply(max_rows, sizeof(float), "obs global_lse bytes");
  const std::uint32_t grid_kvh =
      (key_value_heads > 0U) ? key_value_heads : 1U;
  const std::uint64_t gqa_grid_h = checked_multiply(
      max_active_pages, grid_kvh, "obs page score gqa grid");

  auto impl = std::make_unique<AttentionObsPageScorePlan::Impl>();
  const std::string base_key =
      "kv_accel.obs_page_score.h" + std::to_string(query_heads) + ".kv" +
      std::to_string(key_value_heads) + ".d" + std::to_string(head_dim) +
      ".w" + std::to_string(max_window_len) + ".p" +
      std::to_string(max_active_pages) + ".pt" + std::to_string(page_tokens);
  impl->info = {
      .executor_key = base_key,
      .query_heads = query_heads,
      .key_value_heads = key_value_heads,
      .head_dim = head_dim,
      .max_window_len = max_window_len,
      .max_active_pages = max_active_pages,
      .page_tokens = page_tokens,
      .workspace_bytes = page_lse_bytes + global_lse_bytes +
                         sizeof(TailQueryRingCaptureParams) +
                         sizeof(AttentionObsPageScoreParams),
  };
  impl->capture_params_buffer =
      context.make_buffer(sizeof(TailQueryRingCaptureParams));
  impl->obs_params_buffer =
      context.make_buffer(sizeof(AttentionObsPageScoreParams));
  impl->page_lse_buffer = context.make_buffer(page_lse_bytes);
  impl->global_lse_buffer = context.make_buffer(global_lse_bytes);

  impl->plan_capture_ring = context.prepare_command_plan({
      .key = base_key + ".capture_ring_bf16",
      .dispatches = {{
          .pipeline_key = "kv_accel.obs_page_score.capture_ring_bf16",
          .grid = {.width = 128, .height = max_rows},
          .threads_per_threadgroup = {.width = 128},
          .resources =
              {
                  {.argument_index = 0, .resource_slot = 0, .minimum_bytes = 2},
                  {.argument_index = 1, .resource_slot = 1, .minimum_bytes = 2},
                  {.argument_index = 2,
                   .resource_slot = 2,
                   .minimum_bytes = sizeof(TailQueryRingCaptureParams)},
              },
      }},
  });

  const auto make_finalize = [&](std::uint32_t plse_slot,
                                 std::uint32_t glse_slot,
                                 std::uint32_t params_slot) {
    return MetalDispatchDescriptor{
        .pipeline_key = "kv_accel.obs_page_score.lse_finalize",
        .grid = {.width = 128, .height = max_rows},
        .threads_per_threadgroup = {.width = 128},
        .resources =
            {
                {.argument_index = 0,
                 .resource_slot = plse_slot,
                 .minimum_bytes = page_lse_bytes},
                {.argument_index = 1,
                 .resource_slot = glse_slot,
                 .minimum_bytes = global_lse_bytes},
                {.argument_index = 2,
                 .resource_slot = params_slot,
                 .minimum_bytes = sizeof(AttentionObsPageScoreParams)},
            },
    };
  };

  const auto make_reduce = [&](std::uint32_t plse_slot, std::uint32_t glse_slot,
                               std::uint32_t scores_slot,
                               std::uint32_t params_slot) {
    return MetalDispatchDescriptor{
        .pipeline_key = "kv_accel.obs_page_score.lse_reduce",
        .grid = {.width = max_active_pages},
        .threads_per_threadgroup = {.width = 32},
        .resources =
            {
                {.argument_index = 0,
                 .resource_slot = plse_slot,
                 .minimum_bytes = page_lse_bytes},
                {.argument_index = 1,
                 .resource_slot = glse_slot,
                 .minimum_bytes = global_lse_bytes},
                {.argument_index = 2,
                 .resource_slot = scores_slot,
                 .minimum_bytes = sizeof(float)},
                {.argument_index = 3,
                 .resource_slot = params_slot,
                 .minimum_bytes = sizeof(AttentionObsPageScoreParams)},
            },
    };
  };

  const auto make_gqa_obs_plan = [&](const std::string &suffix,
                                     const char *pass1_key) {
    return context.prepare_command_plan({
        .key = base_key + suffix,
        .dispatches =
            {
                {
                    .pipeline_key = pass1_key,
                    .grid = {.width = 128, .height = gqa_grid_h},
                    .threads_per_threadgroup = {.width = 128},
                    .resources =
                        {
                            {.argument_index = 0,
                             .resource_slot = 0,
                             .minimum_bytes = 2},
                            {.argument_index = 1,
                             .resource_slot = 1,
                             .minimum_bytes = 2},
                            {.argument_index = 2,
                             .resource_slot = 2,
                             .minimum_bytes = 4},
                            {.argument_index = 3,
                             .resource_slot = 3,
                             .minimum_bytes = page_lse_bytes},
                            {.argument_index = 4,
                             .resource_slot = 6,
                             .minimum_bytes =
                                 sizeof(AttentionObsPageScoreParams)},
                        },
                },
                make_finalize(3, 4, 6),
                make_reduce(3, 4, 5, 6),
            },
    });
  };

  impl->plan_obs_affine4 =
      make_gqa_obs_plan(".obs_affine4", "kv_accel.obs_page_score.lse_affine4");
  impl->plan_obs_bf16 =
      make_gqa_obs_plan(".obs_bf16", "kv_accel.obs_page_score.lse_bf16");

  impl->plan_obs_mla = context.prepare_command_plan({
      .key = base_key + ".obs_mla",
      .dispatches =
          {
              {
                  .pipeline_key = "kv_accel.obs_page_score.lse_mla",
                  .grid = {.width = 128, .height = max_active_pages},
                  .threads_per_threadgroup = {.width = 128},
                  .resources =
                      {
                          {.argument_index = 0,
                           .resource_slot = 0,
                           .minimum_bytes = 2},
                          {.argument_index = 1,
                           .resource_slot = 1,
                           .minimum_bytes = 2},
                          {.argument_index = 2,
                           .resource_slot = 2,
                           .minimum_bytes = 2},
                          {.argument_index = 3,
                           .resource_slot = 3,
                           .minimum_bytes = 4},
                          {.argument_index = 4,
                           .resource_slot = 4,
                           .minimum_bytes = page_lse_bytes},
                          {.argument_index = 5,
                           .resource_slot = 7,
                           .minimum_bytes =
                               sizeof(AttentionObsPageScoreParams)},
                      },
              },
              make_finalize(4, 5, 7),
              make_reduce(4, 5, 6, 7),
          },
  });

  return AttentionObsPageScorePlan(std::move(impl));
}

MetalSubmission execute_capture_tail_queries_ring_bf16(
    const MetalContext &context, const AttentionObsPageScorePlan &plan,
    const MetalBuffer &src_query, std::uint64_t src_query_offset,
    MetalBuffer &dst_ring, std::uint64_t dst_ring_offset,
    const TailQueryRingCaptureParams &params) {
  if (plan.impl_ == nullptr || params.query_heads == 0 ||
      params.query_heads > plan.impl_->info.query_heads ||
      params.copy_dim == 0 || params.tokens == 0 || params.obs_window == 0 ||
      params.obs_window > plan.impl_->info.max_window_len ||
      params.ring_rows == 0) {
    throw std::invalid_argument(
        "tail query ring capture invocation is invalid");
  }
  write_pod_buffer(plan.impl_->capture_params_buffer, params);
  const std::vector<MetalBufferBinding> bindings = {
      {0, &src_query, src_query_offset},
      {1, &dst_ring, dst_ring_offset},
      {2, &plan.impl_->capture_params_buffer, 0},
  };
  return context.execute(plan.impl_->plan_capture_ring, bindings);
}

MetalSubmission execute_attention_page_score_obs_affine4(
    const MetalContext &context, const AttentionObsPageScorePlan &plan,
    const MetalBuffer &query_ring, std::uint64_t query_ring_offset,
    const MetalBuffer &cache_key, std::uint64_t cache_key_offset,
    const MetalBuffer &page_table, std::uint64_t page_table_offset,
    MetalBuffer &page_scores, std::uint64_t page_scores_offset,
    const AttentionObsPageScoreParams &params) {
  if (plan.impl_ == nullptr) {
    throw std::invalid_argument("attention obs page score plan is empty");
  }
  validate_obs_page_score_common(plan.impl_->info, params);
  if (params.key_value_heads == 0 ||
      params.key_value_heads > plan.impl_->info.key_value_heads ||
      params.query_heads % params.key_value_heads != 0 ||
      (params.head_dim != 128U && params.head_dim != 256U) ||
      params.page_tokens > 64U) {
    throw std::invalid_argument(
        "affine4 obs page score geometry is invalid");
  }
  write_pod_buffer(plan.impl_->obs_params_buffer, params);
  const std::vector<MetalBufferBinding> bindings = {
      {0, &query_ring, query_ring_offset},
      {1, &cache_key, cache_key_offset},
      {2, &page_table, page_table_offset},
      {3, &plan.impl_->page_lse_buffer, 0},
      {4, &plan.impl_->global_lse_buffer, 0},
      {5, &page_scores, page_scores_offset},
      {6, &plan.impl_->obs_params_buffer, 0},
  };
  return context.execute(plan.impl_->plan_obs_affine4, bindings);
}

MetalSubmission execute_attention_page_score_obs_bf16(
    const MetalContext &context, const AttentionObsPageScorePlan &plan,
    const MetalBuffer &query_ring, std::uint64_t query_ring_offset,
    const MetalBuffer &cache_key, std::uint64_t cache_key_offset,
    const MetalBuffer &page_table, std::uint64_t page_table_offset,
    MetalBuffer &page_scores, std::uint64_t page_scores_offset,
    const AttentionObsPageScoreParams &params) {
  if (plan.impl_ == nullptr) {
    throw std::invalid_argument("attention obs page score plan is empty");
  }
  validate_obs_page_score_common(plan.impl_->info, params);
  if (params.key_value_heads == 0 ||
      params.key_value_heads > plan.impl_->info.key_value_heads ||
      params.query_heads % params.key_value_heads != 0 ||
      params.head_dim == 0 || params.head_dim > 256U) {
    throw std::invalid_argument("bf16 obs page score geometry is invalid");
  }
  write_pod_buffer(plan.impl_->obs_params_buffer, params);
  const std::vector<MetalBufferBinding> bindings = {
      {0, &query_ring, query_ring_offset},
      {1, &cache_key, cache_key_offset},
      {2, &page_table, page_table_offset},
      {3, &plan.impl_->page_lse_buffer, 0},
      {4, &plan.impl_->global_lse_buffer, 0},
      {5, &page_scores, page_scores_offset},
      {6, &plan.impl_->obs_params_buffer, 0},
  };
  return context.execute(plan.impl_->plan_obs_bf16, bindings);
}

MetalSubmission execute_attention_page_score_obs_mla(
    const MetalContext &context, const AttentionObsPageScorePlan &plan,
    const MetalBuffer &q_abs_ring, std::uint64_t q_abs_ring_offset,
    const MetalBuffer &q_rope_ring, std::uint64_t q_rope_ring_offset,
    const MetalBuffer &latent_cache, std::uint64_t latent_cache_offset,
    const MetalBuffer &page_table, std::uint64_t page_table_offset,
    MetalBuffer &page_scores, std::uint64_t page_scores_offset,
    const AttentionObsPageScoreParams &params) {
  if (plan.impl_ == nullptr) {
    throw std::invalid_argument("attention obs page score plan is empty");
  }
  validate_obs_page_score_common(plan.impl_->info, params);
  if (params.kv_lora_rank == 0 ||
      (params.attn_scale <= 0.0F && params.head_dim == 0)) {
    throw std::invalid_argument("MLA obs page score geometry is invalid");
  }
  write_pod_buffer(plan.impl_->obs_params_buffer, params);
  const std::vector<MetalBufferBinding> bindings = {
      {0, &q_abs_ring, q_abs_ring_offset},
      {1, &q_rope_ring, q_rope_ring_offset},
      {2, &latent_cache, latent_cache_offset},
      {3, &page_table, page_table_offset},
      {4, &plan.impl_->page_lse_buffer, 0},
      {5, &plan.impl_->global_lse_buffer, 0},
      {6, &page_scores, page_scores_offset},
      {7, &plan.impl_->obs_params_buffer, 0},
  };
  return context.execute(plan.impl_->plan_obs_mla, bindings);
}

} // namespace omlx::m5
