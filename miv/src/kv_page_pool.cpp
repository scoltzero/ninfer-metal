#include "omlx_m5/kv_page_pool.h"
#include "forward_plan.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

namespace omlx::m5 {
namespace {
using U32 = std::uint32_t;
using U64 = std::uint64_t;

U32 pages_for(U32 tokens, U32 page_tokens) {
  return U32((U64(tokens) + page_tokens - 1) / page_tokens);
}

U64 checked_mul(U64 a, U64 b) {
  if (a && b > std::numeric_limits<U64>::max() / a)
    throw std::overflow_error("KV page byte geometry overflow");
  return a * b;
}

U64 checked_add(U64 a, U64 b) {
  if (b > std::numeric_limits<U64>::max() - a)
    throw std::overflow_error("KV page byte size overflow");
  return a + b;
}

bool kv_host_tier0_enabled() noexcept {
  const char *value = std::getenv("OMLX_M5_DISABLE_Q4_S10_KV_HOST_TIER0");
  return !(value && std::string_view(value) == "1");
}

bool trace_kv_leases() noexcept {
  static const bool enabled = [] {
    const char *value = std::getenv("OMLX_M5_TRACE_REQUESTS");
    return value && std::string_view(value) == "1";
  }();
  return enabled;
}

double kv_thread_cpu_ms() noexcept {
  timespec t{};
  return clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) == 0
             ? double(t.tv_sec) * 1000.0 + double(t.tv_nsec) / 1000000.0
             : -1.0;
}
} // namespace

KvStorageFormat parse_kv_storage_format(std::string_view name) {
  if (name.empty() || name == "bf16" || name == "bfloat16")
    return KvStorageFormat::BFloat16;
  if (name == "affine4_g128" || name == "affine4")
    return KvStorageFormat::Affine4Group128;
  // [MODEL:DeepSeek-V4.1-Flash] Official CSA2 native FP4 Main KV.
  if (name == "fp4" || name == "fp4_e2m1_e4m3" || name == "official_fp4_kv")
    return KvStorageFormat::Fp4E2M1E4M3;
  throw std::invalid_argument("unsupported KV storage format: " +
                              std::string(name));
}

U64 kv_page_bytes(KvStorageFormat format, U32 page_tokens, U32 kv_heads,
                  U32 head_dim) {
  if (!page_tokens || !kv_heads || !head_dim)
    throw std::invalid_argument("KV page geometry must be positive");
  switch (format) {
  case KvStorageFormat::BFloat16:
    return checked_mul(checked_mul(page_tokens, kv_heads),
                       checked_mul(head_dim, 2));
  case KvStorageFormat::Affine4Group128: {
    if ((head_dim % 2) != 0 || head_dim > 512)
      throw std::invalid_argument(
          "Affine4Group128 KV requires even head_dim <= 512");
    const U64 vec_bytes = U64(head_dim / 2) + sizeof(KvAffine4VecMeta);
    const U64 head_bytes = checked_add(
        checked_mul(page_tokens, vec_bytes), sizeof(KvAffine4PageSummary));
    return checked_mul(kv_heads, head_bytes);
  }
  case KvStorageFormat::Fp4E2M1E4M3: {
    if ((head_dim % 16) != 0)
      throw std::invalid_argument(
          "Fp4E2M1E4M3 KV requires head_dim divisible by 16");
    // Per vector: E2M1 packed nibbles (head_dim / 2) + E4M3 per-16 scale (head_dim / 16).
    const U64 vec_bytes = U64(head_dim / 2) + U64(head_dim / 16);
    return checked_mul(checked_mul(page_tokens, kv_heads), vec_bytes);
  }
  }
  throw std::invalid_argument("unknown KV storage format");
}

U64 kv_slab_bytes(KvStorageFormat format, U32 physical_pages, U32 page_tokens,
                  U32 kv_heads, U32 head_dim) {
  if (!physical_pages)
    throw std::invalid_argument("KV slab physical_pages must be positive");
  return checked_mul(physical_pages,
                     kv_page_bytes(format, page_tokens, kv_heads, head_dim));
}

U32 kv_copy_words16_per_page(KvStorageFormat format, U32 page_tokens,
                             U32 kv_heads, U32 head_dim) {
  const U64 bytes = kv_page_bytes(format, page_tokens, kv_heads, head_dim);
  if ((bytes % 2) != 0 || (bytes / 2) > UINT32_MAX)
    throw std::overflow_error("KV page copy element count overflow");
  return U32(bytes / 2);
}

SharedPhysicalPageAllocator::SharedPhysicalPageAllocator(U32 physical_pages)
    : physical_(physical_pages), refs_(physical_pages, 0),
      free_count_(physical_pages) {
  if (!physical_pages || physical_pages == UINT32_MAX)
    throw std::invalid_argument("KV physical page pool size invalid");
  free_.reserve(physical_pages);
  for (U32 slot = physical_pages; slot > 0; --slot)
    free_.push_back(slot - 1);
}

U32 SharedPhysicalPageAllocator::physical_pages() const noexcept {
  return physical_.load(std::memory_order_acquire);
}

U32 SharedPhysicalPageAllocator::free_pages() const {
  if (kv_host_tier0_enabled()) {
    return free_count_.load(std::memory_order_acquire);
  }
  std::scoped_lock lock(mutex_);
  return U32(free_.size());
}

U32 SharedPhysicalPageAllocator::ref_count(U32 physical_slot) const {
  std::scoped_lock lock(mutex_);
  if (physical_slot >= physical_.load(std::memory_order_acquire))
    throw std::out_of_range("KV ref_count slot outside pool");
  return refs_[physical_slot];
}

void SharedPhysicalPageAllocator::grow_physical_pages(U32 new_physical_pages) {
  if (!new_physical_pages || new_physical_pages == UINT32_MAX)
    throw std::invalid_argument("KV physical page pool growth size invalid");
  std::scoped_lock lock(mutex_);
  const U32 old_pages = physical_.load(std::memory_order_relaxed);
  if (new_physical_pages <= old_pages)
    return;
  refs_.resize(new_physical_pages, 0U);
  free_.reserve(free_.size() + std::size_t(new_physical_pages - old_pages));
  for (U32 slot = new_physical_pages; slot > old_pages; --slot) {
    free_.push_back(slot - 1U);
  }
  physical_.store(new_physical_pages, std::memory_order_release);
  free_count_.store(U32(free_.size()), std::memory_order_release);
}

class KvPagePool::Impl {
public:
  struct Lease {
    U32 active_tokens = 0;
    U32 logical_tokens = 0;
    bool dense_history = true;
    std::vector<U32> pages;
    std::vector<KvPageMeta> metas;
    std::vector<KvParkedPage> parked;
  };
  struct Before {
    U32 active_tokens = 0;
    U32 logical_tokens = 0;
    U32 cow_old_slot = KvPagePool::unmapped;
    U32 cow_logical_page = KvPagePool::unmapped;
    U32 old_active_pages = 0;
    U32 target_pages = 0;
  };
  KvStorageFormat format = KvStorageFormat::BFloat16;
  U32 capacity = 0, page_size = 0;
  U32 active_kv_tokens = 0;
  U32 logical_rope_tokens = 0;
  U32 pending_width = 0;
  std::atomic<U64> committed_residency{0};
  bool dense_history = true;
  std::shared_ptr<SharedPhysicalPageAllocator> alloc;
  std::vector<U32> mapping;
  std::vector<KvPageMeta> page_meta;
  std::vector<KvParkedPage> l1_parked;
  std::vector<U32> uploaded;
  using LeaseMap = std::map<std::uint64_t, Lease>;
  LeaseMap leases;
  // Spare nodes hold metadata storage only. Physical page references have
  // already been returned, and a reused node always receives a new lease ID.
  // The long dual-session replay reached 50 live leases per slot. Prime a
  // bounded supply for that workload when startup priming is requested.
  std::array<LeaseMap::node_type, 64> spare_leases;
  std::size_t spare_lease_limit = 2;
  std::size_t spare_lease_count = 0;
  std::uint64_t next_lease = 1;
  std::optional<Before> before;
  KvPagePool::SummaryRefreshCallback summary_hook;
  MetalBuffer table;
  bool has_logical_table = false;
  std::vector<U32> logical_mapping;
  std::vector<U32> logical_uploaded;
  std::optional<MetalBuffer> logical_table;

  void publish_residency() noexcept {
    committed_residency.store(
        (U64(pages_for(active_kv_tokens, page_size)) << 32) | U64(l1_parked.size()),
        std::memory_order_relaxed);
  }

  void sync_logical_table(U32 active_tok, U32 logical_tok,
                          U32 pending_target_pages) {
    if (!has_logical_table || !logical_table.has_value())
      return;
    std::fill(logical_mapping.begin(), logical_mapping.end(),
              KvPagePool::unmapped);
    const U32 active_cnt = pages_for(active_tok, page_size);
    for (U32 i = 0; i < active_cnt && i < mapping.size(); ++i) {
      const U32 lp = page_meta[i].original_rope_pos / page_size;
      if (lp < logical_mapping.size()) {
        logical_mapping[lp] = mapping[i];
      }
    }
    const U32 base_lp = pages_for(logical_tok, page_size);
    for (U32 i = active_cnt; i < pending_target_pages && i < mapping.size();
         ++i) {
      const U32 lp = base_lp + (i - active_cnt);
      if (lp < logical_mapping.size()) {
        logical_mapping[lp] = mapping[i];
      }
    }
    if (logical_uploaded.size() != logical_mapping.size()) {
      logical_table->write(std::as_bytes(std::span(logical_mapping)));
      logical_uploaded = logical_mapping;
      return;
    }
    const std::size_t n = logical_mapping.size();
    std::size_t first = n;
    std::size_t last = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (logical_mapping[i] != logical_uploaded[i]) {
        if (first == n)
          first = i;
        last = i;
      }
    }
    if (first == n)
      return;
    const auto span_slice =
        std::span<const U32>(logical_mapping).subspan(first, last - first + 1);
    logical_table->write(std::as_bytes(span_slice), U64(first) * sizeof(U32));
    std::copy(span_slice.begin(), span_slice.end(),
              logical_uploaded.begin() + std::ptrdiff_t(first));
  }

  void patch_logical_range(std::size_t begin_lp, std::size_t end_lp) {
    if (!has_logical_table || !logical_table.has_value())
      return;
    if (logical_uploaded.size() != logical_mapping.size()) {
      logical_table->write(std::as_bytes(std::span(logical_mapping)));
      logical_uploaded = logical_mapping;
      return;
    }
    const std::size_t hi = std::min(end_lp, logical_mapping.size());
    if (begin_lp >= hi)
      return;
    std::size_t first = hi;
    std::size_t last = 0;
    for (std::size_t i = begin_lp; i < hi; ++i) {
      if (logical_mapping[i] != logical_uploaded[i]) {
        if (first == hi)
          first = i;
        last = i;
      }
    }
    if (first == hi)
      return;
    const auto span_slice =
        std::span<const U32>(logical_mapping).subspan(first, last - first + 1);
    logical_table->write(std::as_bytes(span_slice), U64(first) * sizeof(U32));
    std::copy(span_slice.begin(), span_slice.end(),
              logical_uploaded.begin() + std::ptrdiff_t(first));
  }

  void upload_range(std::size_t begin_idx, std::size_t end_idx) {
    if (uploaded.size() != mapping.size()) {
      table.write(std::as_bytes(std::span(mapping)));
      uploaded = mapping;
      return;
    }
    const std::size_t hi = std::min(end_idx, mapping.size());
    if (begin_idx >= hi)
      return;
    std::size_t first = hi;
    std::size_t last = 0;
    for (std::size_t i = begin_idx; i < hi; ++i) {
      if (mapping[i] != uploaded[i]) {
        if (first == hi)
          first = i;
        last = i;
      }
    }
    if (first == hi)
      return;
    const auto span_slice =
        std::span<const U32>(mapping).subspan(first, last - first + 1);
    table.write(std::as_bytes(span_slice), U64(first) * sizeof(U32));
    std::copy(span_slice.begin(), span_slice.end(),
              uploaded.begin() + std::ptrdiff_t(first));
  }

  static U32 alloc_locked(SharedPhysicalPageAllocator &a) {
    if (a.free_.empty())
      throw std::overflow_error("KV physical page pool exhausted");
    const U32 slot = a.free_.back();
    a.free_.pop_back();
    a.free_count_.store(U32(a.free_.size()), std::memory_order_relaxed);
    if (a.refs_[slot]++)
      throw std::logic_error("KV free slot has an active reference");
    return slot;
  }

  static bool release_locked(SharedPhysicalPageAllocator &a, U32 slot) {
    if (slot == KvPagePool::unmapped || slot >= a.refs_.size() || !a.refs_[slot])
      throw std::logic_error("KV page reference underflow");
    if (--a.refs_[slot] != 0)
      return false;
    a.free_.push_back(slot);
    a.free_count_.store(U32(a.free_.size()), std::memory_order_relaxed);
    return true;
  }
};

KvPagePool::KvPagePool(const MetalContext &context, U32 capacity_tokens,
                       U32 page_tokens, U32 physical_pages,
                       KvStorageFormat storage_format)
    : KvPagePool(
          context, capacity_tokens, page_tokens,
          [&]() -> std::shared_ptr<SharedPhysicalPageAllocator> {
            if (!capacity_tokens || !page_tokens)
              throw std::invalid_argument("KV page pool geometry is empty");
            const auto logical = pages_for(capacity_tokens, page_tokens);
            if (!logical || logical >= UINT32_MAX)
              throw std::invalid_argument("KV logical page count invalid");
            // physical_pages == 0 keeps exact off-mode sizing (logical + 1).
            // Explicit physical_pages < logical enables decoupled small-UMA
            // backing for 512K/1M ActKV-Lite / KVMem streaming.
            const U32 phys = physical_pages ? physical_pages : logical + 1U;
            if (!phys || phys == UINT32_MAX)
              throw std::invalid_argument("KV physical page pool size invalid");
            return std::make_shared<SharedPhysicalPageAllocator>(phys);
          }(),
          storage_format) {}

KvPagePool::KvPagePool(const MetalContext &context, U32 capacity_tokens,
                       U32 page_tokens,
                       std::shared_ptr<SharedPhysicalPageAllocator> shared_alloc,
                       KvStorageFormat storage_format)
    : impl_(std::make_unique<Impl>()) {
  if (!capacity_tokens || !page_tokens || !shared_alloc)
    throw std::invalid_argument("KV page pool geometry is empty");
  auto &p = *impl_;
  p.format = storage_format;
  p.capacity = capacity_tokens;
  p.page_size = page_tokens;
  const auto logical = pages_for(capacity_tokens, page_tokens);
  if (!logical || logical >= UINT32_MAX ||
      shared_alloc->physical_pages() == 0U ||
      shared_alloc->physical_pages() == UINT32_MAX)
    throw std::invalid_argument("KV physical page pool geometry invalid");
  p.alloc = std::move(shared_alloc);
  p.mapping.assign(logical, unmapped);
  p.page_meta.assign(logical, KvPageMeta{});
  p.table = context.make_buffer(U64(logical) * sizeof(U32));
  p.upload_range(0, logical);
}

KvPagePool::~KvPagePool() {
  if (!impl_ || !impl_->alloc)
    return;
  auto &p = *impl_;
  std::scoped_lock lock(p.alloc->mutex_);
  if (p.before) {
    if (p.before->cow_old_slot != unmapped &&
        p.before->cow_logical_page < p.mapping.size()) {
      const U32 repl = p.mapping[p.before->cow_logical_page];
      if (repl != unmapped && repl < p.alloc->refs_.size() && p.alloc->refs_[repl])
        Impl::release_locked(*p.alloc, repl);
      p.mapping[p.before->cow_logical_page] = p.before->cow_old_slot;
    }
    for (U32 i = p.before->old_active_pages;
         i < p.before->target_pages && i < p.mapping.size(); ++i) {
      if (p.mapping[i] != unmapped && p.mapping[i] < p.alloc->refs_.size() &&
          p.alloc->refs_[p.mapping[i]])
        Impl::release_locked(*p.alloc, p.mapping[i]);
      p.mapping[i] = unmapped;
    }
    p.before.reset();
  }
  const U32 active_cnt = pages_for(p.active_kv_tokens, p.page_size);
  for (U32 i = 0; i < active_cnt && i < p.mapping.size(); ++i) {
    const U32 slot = p.mapping[i];
    if (slot != unmapped && slot < p.alloc->refs_.size() && p.alloc->refs_[slot])
      Impl::release_locked(*p.alloc, slot);
  }
  for (const auto &parked : p.l1_parked) {
    if (parked.physical_slot != unmapped &&
        parked.physical_slot < p.alloc->refs_.size() &&
        p.alloc->refs_[parked.physical_slot])
      Impl::release_locked(*p.alloc, parked.physical_slot);
  }
  p.l1_parked.clear();
  for (auto &[id, lease] : p.leases) {
    (void)id;
    for (U32 slot : lease.pages) {
      if (slot < p.alloc->refs_.size() && p.alloc->refs_[slot])
        Impl::release_locked(*p.alloc, slot);
    }
    for (const auto &parked : lease.parked) {
      if (parked.physical_slot != unmapped &&
          parked.physical_slot < p.alloc->refs_.size() &&
          p.alloc->refs_[parked.physical_slot])
        Impl::release_locked(*p.alloc, parked.physical_slot);
    }
  }
}

KvPagePool::KvPagePool(KvPagePool &&) noexcept = default;
KvPagePool &KvPagePool::operator=(KvPagePool &&) noexcept = default;
std::shared_ptr<SharedPhysicalPageAllocator>
KvPagePool::shared_allocator() const noexcept {
  return impl_->alloc;
}
KvStorageFormat KvPagePool::storage_format() const noexcept {
  return impl_->format;
}
U32 KvPagePool::tokens() const { return impl_->logical_rope_tokens; }
U32 KvPagePool::logical_rope_tokens() const noexcept {
  return impl_->logical_rope_tokens;
}
U32 KvPagePool::active_kv_tokens() const noexcept {
  return impl_->active_kv_tokens;
}
U32 KvPagePool::active_pages() const noexcept {
  return residency().active_pages;
}
U32 KvPagePool::capacity_tokens() const noexcept { return impl_->capacity; }
bool KvPagePool::has_evicted_history() const noexcept {
  return impl_->logical_rope_tokens > impl_->active_kv_tokens;
}
bool KvPagePool::dense_history() const noexcept {
  return impl_->dense_history;
}
U32 KvPagePool::logical_pages() const { return U32(impl_->mapping.size()); }
U32 KvPagePool::logical_max_pages() const noexcept {
  return U32(impl_->mapping.size());
}
U32 KvPagePool::physical_pages() const {
  return impl_->alloc->physical_pages();
}
bool KvPagePool::is_physical_decoupled() const noexcept {
  return impl_->alloc->physical_pages() < U32(impl_->mapping.size());
}
U32 KvPagePool::free_pages() const { return impl_->alloc->free_pages(); }
U32 KvPagePool::page_tokens() const { return impl_->page_size; }
U32 KvPagePool::mapped_pages() const {
  const auto &p = *impl_;
  return p.before ? p.before->target_pages
                  : pages_for(p.active_kv_tokens, p.page_size);
}
U32 KvPagePool::physical_slot(U32 logical) const {
  if (logical >= impl_->mapping.size() || impl_->mapping[logical] == unmapped)
    throw std::out_of_range("KV logical page is unmapped");
  return impl_->mapping[logical];
}
const MetalBuffer &KvPagePool::table_buffer() const { return impl_->table; }

void KvPagePool::enable_logical_table(const MetalContext &context) {
  auto &p = *impl_;
  if (p.has_logical_table)
    return;
  const U32 n = U32(p.mapping.size());
  p.logical_mapping.assign(n, unmapped);
  p.logical_uploaded.clear();
  p.logical_table.emplace(context.make_buffer(U64(n) * sizeof(U32)));
  p.has_logical_table = true;
  p.sync_logical_table(p.active_kv_tokens, p.logical_rope_tokens,
                       p.before ? p.before->target_pages
                                : pages_for(p.active_kv_tokens, p.page_size));
}

bool KvPagePool::has_logical_table() const noexcept {
  return impl_ && impl_->has_logical_table && impl_->logical_table.has_value();
}

const MetalBuffer &KvPagePool::logical_table_buffer() const {
  if (!has_logical_table())
    return impl_->table;
  return *impl_->logical_table;
}

U32 KvPagePool::pages_needed_for_append(U32 count) const {
  const auto &p = *impl_;
  if (count == 0U)
    return 0U;
  if (count > p.capacity - p.active_kv_tokens)
    return UINT32_MAX;
  const U32 cur_pages = pages_for(p.active_kv_tokens, p.page_size);
  const U32 target_pages = pages_for(p.active_kv_tokens + count, p.page_size);
  U32 needed = (target_pages > cur_pages) ? (target_pages - cur_pages) : 0U;
  if ((p.active_kv_tokens % p.page_size) != 0U && cur_pages > 0U) {
    const U32 tail = p.active_kv_tokens / p.page_size;
    const U32 slot = p.mapping[tail];
    if (slot != unmapped && p.alloc->ref_count(slot) > 1U) {
      ++needed;
    }
  }
  return needed;
}

bool KvPagePool::can_append(U32 count) const noexcept {
  const auto &p = *impl_;
  if (p.before || count == 0U || count > p.capacity - p.active_kv_tokens ||
      count > std::numeric_limits<U32>::max() - p.logical_rope_tokens) {
    return false;
  }
  const U32 cur_pages = pages_for(p.active_kv_tokens, p.page_size);
  const U32 target_pages = pages_for(p.active_kv_tokens + count, p.page_size);
  U32 needed = (target_pages > cur_pages) ? (target_pages - cur_pages) : 0U;
  std::scoped_lock lock(p.alloc->mutex_);
  if ((p.active_kv_tokens % p.page_size) != 0U && cur_pages > 0U) {
    const U32 tail = p.active_kv_tokens / p.page_size;
    const U32 slot = p.mapping[tail];
    if (slot == unmapped)
      return false;
    if (p.alloc->refs_[slot] > 1U)
      ++needed;
  }
  return p.alloc->free_.size() >= needed;
}

std::vector<KvPageCopy> KvPagePool::begin_append(U32 count) {
  auto &p = *impl_;
  if (p.before || !count || count > p.capacity - p.active_kv_tokens)
    throw std::invalid_argument("KV append outside available frontier");
  if (count > std::numeric_limits<U32>::max() - p.logical_rope_tokens)
    throw std::overflow_error("KV logical RoPE token position overflow");

  const U32 old_pages = pages_for(p.active_kv_tokens, p.page_size);
  const U32 target_pages = pages_for(p.active_kv_tokens + count, p.page_size);
  std::vector<KvPageCopy> copies;
  U32 cow_old = unmapped;
  U32 cow_logical = unmapped;
  {
    std::scoped_lock lock(p.alloc->mutex_);
    bool need_cow = false;
    if (p.active_kv_tokens % p.page_size) {
      const U32 tail = p.active_kv_tokens / p.page_size;
      const U32 old = p.mapping[tail];
      if (old == unmapped)
        throw std::logic_error("KV committed tail has no page");
      need_cow = (p.alloc->refs_[old] > 1);
    }
    const U32 new_pages_needed =
        (target_pages > old_pages) ? (target_pages - old_pages) : 0U;
    const U32 needed = new_pages_needed + (need_cow ? 1U : 0U);
    if (p.alloc->free_.size() < needed)
      throw std::overflow_error("KV physical page pool exhausted");
    if (need_cow) {
      const U32 tail = p.active_kv_tokens / p.page_size;
      cow_logical = tail;
      cow_old = p.mapping[tail];
      const U32 replacement = Impl::alloc_locked(*p.alloc);
      p.mapping[tail] = replacement;
      copies.push_back({cow_old, replacement});
    }
    for (U32 logical = old_pages; logical < target_pages; ++logical) {
      p.mapping[logical] = Impl::alloc_locked(*p.alloc);
    }
  }
  const U32 dirty_begin =
      (cow_logical != unmapped) ? cow_logical : old_pages;
  p.upload_range(dirty_begin, target_pages);
  if (kv_host_tier0_enabled() && p.has_logical_table &&
      p.logical_table.has_value() &&
      p.logical_uploaded.size() == p.logical_mapping.size()) {
    if (cow_logical != unmapped && cow_logical < p.page_meta.size()) {
      const U32 lp_cow = p.page_meta[cow_logical].original_rope_pos / p.page_size;
      if (lp_cow < p.logical_mapping.size()) {
        p.logical_mapping[lp_cow] = p.mapping[cow_logical];
        p.patch_logical_range(lp_cow, U64(lp_cow) + 1U);
      }
    }
    if (target_pages > old_pages) {
      const U32 base_lp = pages_for(p.logical_rope_tokens, p.page_size);
      const U32 added = target_pages - old_pages;
      for (U32 k = 0; k < added; ++k) {
        const U32 lp = base_lp + k;
        if (lp < p.logical_mapping.size()) {
          p.logical_mapping[lp] = p.mapping[old_pages + k];
        }
      }
      p.patch_logical_range(base_lp, U64(base_lp) + added);
    }
  } else {
    p.sync_logical_table(p.active_kv_tokens, p.logical_rope_tokens,
                         target_pages);
  }
  p.before.emplace(Impl::Before{
      p.active_kv_tokens, p.logical_rope_tokens, cow_old, cow_logical,
      old_pages, target_pages});
  p.pending_width = count;
  return copies;
}

void KvPagePool::commit(U32 count) {
  auto &p = *impl_;
  if (!p.before || count > p.pending_width)
    throw std::invalid_argument("KV commit without reserved append");
  if (!count) {
    abort();
    return;
  }
  const U32 old_active = p.before->active_tokens;
  const U32 old_logical = p.before->logical_tokens;
  const U32 old_pages = p.before->old_active_pages;
  const U32 target_pages = p.before->target_pages;
  const U32 new_active = old_active + count;
  const U32 new_logical = old_logical + count;
  const U32 new_pages = pages_for(new_active, p.page_size);
  {
    std::scoped_lock lock(p.alloc->mutex_);
    if (p.before->cow_old_slot != unmapped) {
      Impl::release_locked(*p.alloc, p.before->cow_old_slot);
    }
    for (U32 logical = new_pages; logical < target_pages; ++logical) {
      if (p.mapping[logical] != unmapped) {
        Impl::release_locked(*p.alloc, p.mapping[logical]);
        p.mapping[logical] = unmapped;
      }
    }
  }
  // Update metadata for modified partial tail page and newly committed pages.
  if (old_active % p.page_size != 0U && old_pages > 0U) {
    const U32 tail = old_pages - 1U;
    const U32 tail_start = tail * p.page_size;
    p.page_meta[tail].token_count =
        std::min<U32>(p.page_size, new_active - tail_start);
    p.page_meta[tail].summary_dirty = true;
    p.page_meta[tail].flags &= ~kv_page_flag::kSummaryValid;
  }
  for (U32 logical = old_pages; logical < new_pages; ++logical) {
    const U32 page_active_start = logical * p.page_size;
    const U32 delta = page_active_start - old_active;
    KvPageMeta meta;
    meta.original_rope_pos = old_logical + delta;
    meta.token_count =
        std::min<U32>(p.page_size, new_active - page_active_start);
    meta.summary_dirty = true;
    p.page_meta[logical] = meta;
  }
  for (U32 logical = new_pages; logical < target_pages; ++logical) {
    p.page_meta[logical] = KvPageMeta{};
  }
  if (new_pages < target_pages) {
    p.upload_range(new_pages, target_pages);
  }
  p.active_kv_tokens = new_active;
  p.logical_rope_tokens = new_logical;
  p.pending_width = 0;
  p.before.reset();
  if (kv_host_tier0_enabled() && p.has_logical_table &&
      p.logical_table.has_value() &&
      p.logical_uploaded.size() == p.logical_mapping.size()) {
    const U32 base_lp = pages_for(old_logical, p.page_size);
    bool sequential_aligned = true;
    for (U32 logical = old_pages; logical < new_pages; ++logical) {
      if (p.page_meta[logical].original_rope_pos / p.page_size !=
          base_lp + (logical - old_pages)) {
        sequential_aligned = false;
        break;
      }
    }
    if (!sequential_aligned) {
      p.sync_logical_table(new_active, new_logical, new_pages);
    } else if (new_pages < target_pages) {
      const U32 clear_begin_lp = base_lp + (new_pages - old_pages);
      const U32 clear_end_lp = base_lp + (target_pages - old_pages);
      for (U32 lp = clear_begin_lp;
           lp < clear_end_lp && lp < p.logical_mapping.size(); ++lp) {
        p.logical_mapping[lp] = KvPagePool::unmapped;
      }
      p.patch_logical_range(clear_begin_lp, clear_end_lp);
    }
  } else {
    p.sync_logical_table(new_active, new_logical, new_pages);
  }
  p.publish_residency();
}

void KvPagePool::abort() {
  auto &p = *impl_;
  if (!p.before)
    throw std::logic_error("KV abort without reserved append");
  const U32 old_pages = p.before->old_active_pages;
  const U32 target_pages = p.before->target_pages;
  const U32 cow_logical = p.before->cow_logical_page;
  {
    std::scoped_lock lock(p.alloc->mutex_);
    if (p.before->cow_old_slot != unmapped && cow_logical < p.mapping.size()) {
      Impl::release_locked(*p.alloc, p.mapping[cow_logical]);
      p.mapping[cow_logical] = p.before->cow_old_slot;
    }
    for (U32 logical = old_pages; logical < target_pages; ++logical) {
      if (p.mapping[logical] != unmapped) {
        Impl::release_locked(*p.alloc, p.mapping[logical]);
        p.mapping[logical] = unmapped;
      }
    }
  }
  const U32 old_logical = p.before->logical_tokens;
  const U32 dirty_begin =
      (cow_logical != unmapped) ? cow_logical : old_pages;
  p.upload_range(dirty_begin, target_pages);
  p.active_kv_tokens = p.before->active_tokens;
  p.logical_rope_tokens = old_logical;
  p.pending_width = 0;
  p.before.reset();
  if (kv_host_tier0_enabled() && p.has_logical_table &&
      p.logical_table.has_value() &&
      p.logical_uploaded.size() == p.logical_mapping.size()) {
    if (cow_logical != unmapped && cow_logical < p.page_meta.size()) {
      const U32 lp_cow = p.page_meta[cow_logical].original_rope_pos / p.page_size;
      if (lp_cow < p.logical_mapping.size()) {
        p.logical_mapping[lp_cow] = p.mapping[cow_logical];
        p.patch_logical_range(lp_cow, U64(lp_cow) + 1U);
      }
    }
    if (target_pages > old_pages) {
      const U32 base_lp = pages_for(old_logical, p.page_size);
      const U32 added = target_pages - old_pages;
      for (U32 k = 0; k < added; ++k) {
        const U32 lp = base_lp + k;
        if (lp < p.logical_mapping.size()) {
          p.logical_mapping[lp] = KvPagePool::unmapped;
        }
      }
      p.patch_logical_range(base_lp, U64(base_lp) + added);
    }
  } else {
    p.sync_logical_table(p.active_kv_tokens, p.logical_rope_tokens, old_pages);
  }
}

void KvPagePool::truncate(U32 count) {
  auto &p = *impl_;
  if (p.before || count > p.logical_rope_tokens)
    throw std::invalid_argument("KV truncate outside committed frontier");
  U32 new_active = 0U;
  if (count > 0U) {
    const U32 delta = p.logical_rope_tokens - count;
    if (delta > p.active_kv_tokens) {
      throw std::invalid_argument("KV truncate reaches into evicted history");
    }
    new_active = p.active_kv_tokens - delta;
  }
  const U32 old_pages = pages_for(p.active_kv_tokens, p.page_size);
  const U32 keep_pages = pages_for(new_active, p.page_size);
  {
    std::scoped_lock lock(p.alloc->mutex_);
    for (U32 logical = keep_pages; logical < old_pages; ++logical) {
      if (p.mapping[logical] != unmapped) {
        Impl::release_locked(*p.alloc, p.mapping[logical]);
        p.mapping[logical] = unmapped;
      }
    }
    for (const auto &entry : p.l1_parked) {
      if (entry.meta.original_rope_pos >= count &&
          entry.physical_slot != unmapped) {
        Impl::release_locked(*p.alloc, entry.physical_slot);
      }
    }
  }
  std::erase_if(p.l1_parked, [&](const KvParkedPage &entry) {
    return entry.meta.original_rope_pos >= count;
  });
  const bool incremental_truncate_ok =
      kv_host_tier0_enabled() && p.has_logical_table &&
      p.logical_table.has_value() &&
      p.logical_uploaded.size() == p.logical_mapping.size() && count > 0U;
  U32 min_trunc_lp = UINT32_MAX;
  U32 max_trunc_lp = 0U;
  if (incremental_truncate_ok) {
    for (U32 logical = keep_pages; logical < old_pages; ++logical) {
      const U32 lp = p.page_meta[logical].original_rope_pos / p.page_size;
      if (lp < p.logical_mapping.size()) {
        p.logical_mapping[lp] = KvPagePool::unmapped;
        min_trunc_lp = std::min(min_trunc_lp, lp);
        max_trunc_lp = std::max(max_trunc_lp, lp);
      }
    }
  }
  for (U32 logical = keep_pages; logical < old_pages; ++logical) {
    p.page_meta[logical] = KvPageMeta{};
  }
  if (new_active > 0U && (new_active % p.page_size) != 0U && keep_pages > 0U) {
    const U32 tail = keep_pages - 1U;
    p.page_meta[tail].token_count = new_active % p.page_size;
    p.page_meta[tail].summary_dirty = true;
    p.page_meta[tail].flags &= ~kv_page_flag::kSummaryValid;
  }
  p.upload_range(keep_pages, old_pages);
  p.active_kv_tokens = new_active;
  p.logical_rope_tokens = count;
  if (count == 0U)
    p.dense_history = true;
  if (incremental_truncate_ok) {
    if (min_trunc_lp <= max_trunc_lp) {
      p.patch_logical_range(min_trunc_lp, U64(max_trunc_lp) + 1U);
    }
  } else {
    p.sync_logical_table(new_active, count, keep_pages);
  }
  p.publish_residency();
}

void KvPagePool::reset() {
  if (impl_->before)
    abort();
  truncate(0);
}

KvCompactionResult KvPagePool::compact_active_pages(
    std::span<const U32> keep_logical_pages, U32 protect_sink_pages,
    U32 protect_reserve_tokens) {
  auto &p = *impl_;
  if (p.before)
    throw std::logic_error("KV cannot compact during pending append");

  const U32 n_active = pages_for(p.active_kv_tokens, p.page_size);
  KvCompactionResult result;
  result.old_active_pages = n_active;
  result.old_active_kv_tokens = p.active_kv_tokens;
  result.logical_rope_tokens = p.logical_rope_tokens;
  result.old_to_new_logical.assign(n_active, unmapped);

  if (n_active == 0U) {
    result.new_active_pages = 0U;
    result.new_active_kv_tokens = 0U;
    return result;
  }

  std::vector<bool> keep(n_active, false);
  for (U32 idx : keep_logical_pages) {
    if (idx >= n_active)
      throw std::out_of_range("KV compaction keep index outside active pages");
    keep[idx] = true;
  }

  // Always protect initial Sink pages.
  const U32 sink_end = std::min<U32>(protect_sink_pages, n_active);
  for (U32 i = 0; i < sink_end; ++i) {
    keep[i] = true;
    p.page_meta[i].flags |= kv_page_flag::kSink;
  }

  // Always protect explicitly Sink-flagged or pinned shared-prefix pages.
  for (U32 i = 0; i < n_active; ++i) {
    if (p.page_meta[i].pinned ||
        (p.page_meta[i].flags & (kv_page_flag::kSink | kv_page_flag::kPinnedPrefix)) != 0U) {
      keep[i] = true;
    }
  }

  // Always protect Reserve R tail window.
  if (protect_reserve_tokens > 0U) {
    const U32 reserve_start_tok =
        (p.active_kv_tokens > protect_reserve_tokens)
            ? (p.active_kv_tokens - protect_reserve_tokens)
            : 0U;
    const U32 first_reserve_page = reserve_start_tok / p.page_size;
    for (U32 i = first_reserve_page; i < n_active; ++i) {
      keep[i] = true;
    }
  }

  // Always protect a partial tail page so tail-page causal masking and
  // subsequent begin_append() write offsets remain invariant.
  if ((p.active_kv_tokens % p.page_size) != 0U) {
    keep[n_active - 1U] = true;
  }

  std::vector<U32> kept_slots;
  std::vector<KvPageMeta> kept_meta;
  kept_slots.reserve(n_active);
  kept_meta.reserve(n_active);
  U32 evicted_tokens = 0U;

  for (U32 old_idx = 0; old_idx < n_active; ++old_idx) {
    const U32 slot = p.mapping[old_idx];
    if (slot == unmapped)
      throw std::logic_error("KV active logical page is unmapped");
    if (keep[old_idx]) {
      const U32 write_idx = static_cast<U32>(kept_slots.size());
      kept_slots.push_back(slot);
      kept_meta.push_back(p.page_meta[old_idx]);
      result.old_to_new_logical[old_idx] = write_idx;
    } else {
      const KvPageMeta &meta = p.page_meta[old_idx];
      const U32 page_tok = meta.token_count ? meta.token_count : p.page_size;
      evicted_tokens += page_tok;
      result.evicted_pages.push_back(KvEvictedPageInfo{
          .old_logical_page = old_idx,
          .physical_slot = slot,
          .original_rope_pos = meta.original_rope_pos,
          .token_count = page_tok,
          .lrfu_score = meta.lrfu_score,
          .action_span = meta.action_span,
          .released_to_pool = false,
      });
    }
  }

  if (result.evicted_pages.empty()) {
    result.new_active_pages = n_active;
    result.new_active_kv_tokens = p.active_kv_tokens;
    result.evicted_page_count = 0U;
    return result;
  }

  // Atomically release evicted physical slots under allocator lock (COW-safe).
  {
    std::scoped_lock lock(p.alloc->mutex_);
    for (auto &ev : result.evicted_pages) {
      Impl::release_locked(*p.alloc, ev.physical_slot);
      ev.released_to_pool = (p.alloc->refs_[ev.physical_slot] == 0U);
    }
  }

  if (evicted_tokens > p.active_kv_tokens)
    throw std::logic_error("KV compaction evicted more tokens than active");
  const U32 new_active_tokens = p.active_kv_tokens - evicted_tokens;
  const U32 write_idx = static_cast<U32>(kept_slots.size());

  // O(active) in-place CPU compaction + incremental GPU page-table upload ONLY;
  // ZERO GPU in-page KV data movement and zero 1M-sized vector reallocations.
  for (U32 i = 0; i < write_idx; ++i) {
    p.mapping[i] = kept_slots[i];
    p.page_meta[i] = kept_meta[i];
  }
  for (U32 i = write_idx; i < n_active; ++i) {
    p.mapping[i] = unmapped;
    p.page_meta[i] = KvPageMeta{};
  }
  p.upload_range(0, n_active);
  p.active_kv_tokens = new_active_tokens;
  p.dense_history = false;
  // p.logical_rope_tokens stays strictly unchanged (monotonic).
  p.sync_logical_table(new_active_tokens, p.logical_rope_tokens, write_idx);
  p.publish_residency();

  result.new_active_pages = write_idx;
  result.new_active_kv_tokens = new_active_tokens;
  result.evicted_page_count = static_cast<U32>(result.evicted_pages.size());
  return result;
}

KvCompactionResult KvPagePool::demote_active_pages_to_l1(
    std::span<const U32> keep_logical_pages, U32 protect_sink_pages,
    U32 protect_reserve_tokens) {
  auto &p = *impl_;
  if (p.before)
    throw std::logic_error("KV cannot demote pages during pending append");

  const U32 n_active = pages_for(p.active_kv_tokens, p.page_size);
  KvCompactionResult result;
  result.old_active_pages = n_active;
  result.old_active_kv_tokens = p.active_kv_tokens;
  result.logical_rope_tokens = p.logical_rope_tokens;
  result.old_to_new_logical.assign(n_active, unmapped);

  if (n_active == 0U) {
    result.new_active_pages = 0U;
    result.new_active_kv_tokens = 0U;
    return result;
  }

  std::vector<bool> keep(n_active, false);
  for (U32 idx : keep_logical_pages) {
    if (idx >= n_active)
      throw std::out_of_range("KV demotion keep index outside active pages");
    keep[idx] = true;
  }

  const U32 sink_end = std::min<U32>(protect_sink_pages, n_active);
  for (U32 i = 0; i < sink_end; ++i) {
    keep[i] = true;
    p.page_meta[i].flags |= kv_page_flag::kSink;
  }

  for (U32 i = 0; i < n_active; ++i) {
    if (p.page_meta[i].pinned ||
        (p.page_meta[i].flags &
         (kv_page_flag::kSink | kv_page_flag::kPinnedPrefix)) != 0U) {
      keep[i] = true;
    }
  }

  if (protect_reserve_tokens > 0U) {
    const U32 reserve_start_tok =
        (p.active_kv_tokens > protect_reserve_tokens)
            ? (p.active_kv_tokens - protect_reserve_tokens)
            : 0U;
    const U32 first_reserve_page = reserve_start_tok / p.page_size;
    for (U32 i = first_reserve_page; i < n_active; ++i) {
      keep[i] = true;
    }
  }

  if ((p.active_kv_tokens % p.page_size) != 0U) {
    keep[n_active - 1U] = true;
  }

  std::vector<U32> kept_slots;
  std::vector<KvPageMeta> kept_meta;
  std::vector<KvParkedPage> newly_parked;
  kept_slots.reserve(n_active);
  kept_meta.reserve(n_active);
  U32 evicted_tokens = 0U;

  for (U32 old_idx = 0; old_idx < n_active; ++old_idx) {
    const U32 slot = p.mapping[old_idx];
    if (slot == unmapped)
      throw std::logic_error("KV active logical page is unmapped");
    if (keep[old_idx]) {
      const U32 write_idx = static_cast<U32>(kept_slots.size());
      kept_slots.push_back(slot);
      kept_meta.push_back(p.page_meta[old_idx]);
      result.old_to_new_logical[old_idx] = write_idx;
    } else {
      KvPageMeta meta = p.page_meta[old_idx];
      const U32 page_tok = meta.token_count ? meta.token_count : p.page_size;
      meta.token_count = page_tok;
      evicted_tokens += page_tok;
      result.evicted_pages.push_back(KvEvictedPageInfo{
          .old_logical_page = old_idx,
          .physical_slot = slot,
          .original_rope_pos = meta.original_rope_pos,
          .token_count = page_tok,
          .lrfu_score = meta.lrfu_score,
          .action_span = meta.action_span,
          .released_to_pool = false,
      });
      newly_parked.push_back(KvParkedPage{
          .physical_slot = slot,
          .meta = meta,
      });
    }
  }

  if (result.evicted_pages.empty()) {
    result.new_active_pages = n_active;
    result.new_active_kv_tokens = p.active_kv_tokens;
    result.evicted_page_count = 0U;
    return result;
  }

  if (evicted_tokens > p.active_kv_tokens)
    throw std::logic_error("KV demotion evicted more tokens than active");

  // Transfer active physical references directly into l1_parked (0 allocator
  // mutations unless replacing an older parked entry with the same rope_pos).
  {
    std::scoped_lock lock(p.alloc->mutex_);
    for (const auto &np : newly_parked) {
      auto it = std::lower_bound(
          p.l1_parked.begin(), p.l1_parked.end(), np.meta.original_rope_pos,
          [](const KvParkedPage &entry, U32 rope_pos) {
            return entry.meta.original_rope_pos < rope_pos;
          });
      if (it != p.l1_parked.end() &&
          it->meta.original_rope_pos == np.meta.original_rope_pos) {
        Impl::release_locked(*p.alloc, it->physical_slot);
        *it = np;
      } else {
        p.l1_parked.insert(it, np);
      }
    }
  }

  const U32 new_active_tokens = p.active_kv_tokens - evicted_tokens;
  const U32 write_idx = static_cast<U32>(kept_slots.size());

  for (U32 i = 0; i < write_idx; ++i) {
    p.mapping[i] = kept_slots[i];
    p.page_meta[i] = kept_meta[i];
  }
  for (U32 i = write_idx; i < n_active; ++i) {
    p.mapping[i] = unmapped;
    p.page_meta[i] = KvPageMeta{};
  }
  p.upload_range(0, n_active);
  p.active_kv_tokens = new_active_tokens;
  p.dense_history = false;
  p.sync_logical_table(new_active_tokens, p.logical_rope_tokens, write_idx);
  p.publish_residency();

  result.new_active_pages = write_idx;
  result.new_active_kv_tokens = new_active_tokens;
  result.evicted_page_count = static_cast<U32>(result.evicted_pages.size());
  return result;
}

KvPagePool::Residency KvPagePool::residency() const noexcept {
  const U64 counts = impl_->committed_residency.load(std::memory_order_relaxed);
  return {.active_pages = U32(counts >> 32), .parked_pages = U32(counts)};
}

U32 KvPagePool::l1_parked_pages() const noexcept {
  return residency().parked_pages;
}

std::span<const KvParkedPage>
KvPagePool::parked_page_entries() const noexcept {
  return impl_->l1_parked;
}

std::optional<KvParkedPage>
KvPagePool::find_l1_parked_page(U32 original_rope_pos) const noexcept {
  const auto &parked = impl_->l1_parked;
  const auto it = std::lower_bound(
      parked.begin(), parked.end(), original_rope_pos,
      [](const KvParkedPage &entry, U32 rope_pos) {
        return entry.meta.original_rope_pos < rope_pos;
      });
  if (it != parked.end() && it->meta.original_rope_pos == original_rope_pos) {
    return *it;
  }
  return std::nullopt;
}

U32 KvPagePool::promote_l1_pages_to_l0(
    std::span<const U32> original_rope_positions, U32 protect_sink_pages) {
  auto &p = *impl_;
  if (p.before)
    throw std::logic_error("KV cannot promote parked pages during append");
  if (original_rope_positions.empty() || p.l1_parked.empty())
    return 0U;

  std::vector<U32> req(original_rope_positions.begin(),
                       original_rope_positions.end());
  std::sort(req.begin(), req.end());
  req.erase(std::unique(req.begin(), req.end()), req.end());

  const U32 n_active = pages_for(p.active_kv_tokens, p.page_size);
  auto is_already_active = [&](U32 rope_pos) noexcept {
    for (U32 i = 0; i < n_active; ++i) {
      if (p.page_meta[i].original_rope_pos == rope_pos) {
        return true;
      }
    }
    return false;
  };

  std::vector<std::size_t> promote_indices;
  promote_indices.reserve(req.size());
  for (U32 rope_pos : req) {
    if (rope_pos >= p.logical_rope_tokens || is_already_active(rope_pos))
      continue;
    const auto it = std::lower_bound(
        p.l1_parked.begin(), p.l1_parked.end(), rope_pos,
        [](const KvParkedPage &entry, U32 target) {
          return entry.meta.original_rope_pos < target;
        });
    if (it != p.l1_parked.end() && it->meta.original_rope_pos == rope_pos) {
      promote_indices.push_back(
          static_cast<std::size_t>(std::distance(p.l1_parked.begin(), it)));
    }
  }

  if (promote_indices.empty())
    return 0U;

  const U64 added_pages = promote_indices.size();
  const U64 added_tokens = added_pages * U64(p.page_size);
  if (U64(n_active) + added_pages > p.mapping.size() ||
      U64(p.active_kv_tokens) + added_tokens > p.capacity) {
    throw std::overflow_error(
        "KV promoted L1 pages exceed logical table capacity");
  }

  const bool has_partial_tail = (p.active_kv_tokens % p.page_size) != 0U;
  const U32 full_count = has_partial_tail ? (n_active - 1U) : n_active;
  const U32 sink_end = std::min<U32>(protect_sink_pages, full_count);

  struct SlotWithMeta {
    U32 slot = unmapped;
    KvPageMeta meta{};
  };

  std::vector<SlotWithMeta> middle;
  middle.reserve((full_count - sink_end) + promote_indices.size());
  for (U32 i = sink_end; i < full_count; ++i) {
    middle.push_back(SlotWithMeta{p.mapping[i], p.page_meta[i]});
  }

  std::vector<bool> remove_mask(p.l1_parked.size(), false);
  for (std::size_t idx : promote_indices) {
    remove_mask[idx] = true;
    const auto &parked = p.l1_parked[idx];
    KvPageMeta meta = parked.meta;
    meta.token_count = p.page_size;
    meta.flags |= kv_page_flag::kRecalledFromL1;
    middle.push_back(SlotWithMeta{parked.physical_slot, meta});
  }

  std::stable_sort(middle.begin(), middle.end(),
                   [](const SlotWithMeta &a, const SlotWithMeta &b) {
                     return a.meta.original_rope_pos < b.meta.original_rope_pos;
                   });

  // Erase promoted entries from l1_parked (remaining stay sorted; refs_[slot]
  // transfers 1:1 from l1_parked into mapping[] with zero allocator calls).
  std::size_t out_parked = 0U;
  for (std::size_t i = 0U; i < p.l1_parked.size(); ++i) {
    if (!remove_mask[i]) {
      if (out_parked != i) {
        p.l1_parked[out_parked] = p.l1_parked[i];
      }
      ++out_parked;
    }
  }
  p.l1_parked.resize(out_parked);

  const U32 tail_slot = has_partial_tail ? p.mapping[n_active - 1U] : unmapped;
  const KvPageMeta tail_meta =
      has_partial_tail ? p.page_meta[n_active - 1U] : KvPageMeta{};

  U32 write_idx = sink_end;
  for (const auto &item : middle) {
    p.mapping[write_idx] = item.slot;
    p.page_meta[write_idx] = item.meta;
    ++write_idx;
  }
  if (has_partial_tail) {
    p.mapping[write_idx] = tail_slot;
    p.page_meta[write_idx] = tail_meta;
    ++write_idx;
  }

  p.upload_range(sink_end, write_idx);
  p.active_kv_tokens += static_cast<U32>(added_tokens);
  if (p.logical_rope_tokens < p.active_kv_tokens) {
    p.logical_rope_tokens = p.active_kv_tokens;
  }
  p.sync_logical_table(p.active_kv_tokens, p.logical_rope_tokens, write_idx);
  p.publish_residency();
  return static_cast<U32>(added_pages);
}

std::vector<KvParkedPage> KvPagePool::take_coldest_l1_pages(U32 max_pages) {
  auto &p = *impl_;
  if (p.before)
    throw std::logic_error("KV cannot take parked pages during append");
  if (max_pages == 0U || p.l1_parked.empty())
    return {};

  const std::size_t total = p.l1_parked.size();
  std::vector<std::size_t> order(total);
  std::iota(order.begin(), order.end(), 0U);
  auto clean_score = [](float s) noexcept {
    return std::isfinite(s) ? s : 0.0F;
  };
  std::sort(order.begin(), order.end(), [&](std::size_t ia, std::size_t ib) {
    const auto &a = p.l1_parked[ia];
    const auto &b = p.l1_parked[ib];
    if (a.meta.action_span != b.meta.action_span) {
      return !a.meta.action_span;
    }
    const float sa = clean_score(a.meta.lrfu_score);
    const float sb = clean_score(b.meta.lrfu_score);
    if (sa != sb) {
      return sa < sb;
    }
    return a.meta.original_rope_pos < b.meta.original_rope_pos;
  });

  const std::size_t take_n = std::min<std::size_t>(max_pages, total);
  std::vector<KvParkedPage> taken;
  taken.reserve(take_n);
  std::vector<bool> chosen(total, false);
  for (std::size_t k = 0U; k < take_n; ++k) {
    const std::size_t idx = order[k];
    chosen[idx] = true;
    taken.push_back(p.l1_parked[idx]);
  }

  std::size_t out_idx = 0U;
  for (std::size_t i = 0U; i < total; ++i) {
    if (!chosen[i]) {
      if (out_idx != i) {
        p.l1_parked[out_idx] = p.l1_parked[i];
      }
      ++out_idx;
    }
  }
  p.l1_parked.resize(out_idx);
  p.publish_residency();
  return taken;
}

bool KvPagePool::release_l1_page(U32 original_rope_pos) {
  auto &p = *impl_;
  if (p.before)
    throw std::logic_error("KV cannot release parked page during append");
  const auto it = std::lower_bound(
      p.l1_parked.begin(), p.l1_parked.end(), original_rope_pos,
      [](const KvParkedPage &entry, U32 rope_pos) {
        return entry.meta.original_rope_pos < rope_pos;
      });
  if (it == p.l1_parked.end() ||
      it->meta.original_rope_pos != original_rope_pos) {
    return false;
  }
  {
    std::scoped_lock lock(p.alloc->mutex_);
    Impl::release_locked(*p.alloc, it->physical_slot);
  }
  p.l1_parked.erase(it);
  p.publish_residency();
  return true;
}

std::optional<U32> KvPagePool::try_allocate_physical_page() {
  auto &p = *impl_;
  if (p.before)
    throw std::logic_error(
        "KV cannot allocate physical page during pending append");
  std::scoped_lock lock(p.alloc->mutex_);
  if (p.alloc->free_.empty())
    return std::nullopt;
  return Impl::alloc_locked(*p.alloc);
}

U32 KvPagePool::splice_recalled_pages(std::span<const KvRecalledPage> pages,
                                      U32 protect_sink_pages) {
  auto &p = *impl_;
  if (p.before)
    throw std::logic_error("KV cannot splice recalled pages during append");
  if (pages.empty())
    return 0U;

  const U32 n_active = pages_for(p.active_kv_tokens, p.page_size);
  const U64 added_pages = pages.size();
  const U64 added_tokens = added_pages * U64(p.page_size);
  if (U64(n_active) + added_pages > p.mapping.size() ||
      U64(p.active_kv_tokens) + added_tokens > p.capacity) {
    throw std::overflow_error("KV recalled pages exceed logical table capacity");
  }

  {
    std::scoped_lock lock(p.alloc->mutex_);
    for (const auto &rp : pages) {
      if (rp.physical_slot == unmapped ||
          rp.physical_slot >= p.alloc->physical_ ||
          p.alloc->refs_[rp.physical_slot] == 0U) {
        throw std::invalid_argument(
            "KV recalled page references unallocated physical slot");
      }
      if (!rp.transfer_ownership &&
          p.alloc->refs_[rp.physical_slot] == UINT32_MAX) {
        throw std::overflow_error("KV page reference count overflow");
      }
    }
    for (const auto &rp : pages) {
      if (!rp.transfer_ownership) {
        ++p.alloc->refs_[rp.physical_slot];
      }
    }
  }

  const bool has_partial_tail = (p.active_kv_tokens % p.page_size) != 0U;
  const U32 full_count = has_partial_tail ? (n_active - 1U) : n_active;
  const U32 sink_end = std::min<U32>(protect_sink_pages, full_count);

  struct SlotWithMeta {
    U32 slot = unmapped;
    KvPageMeta meta{};
  };

  std::vector<SlotWithMeta> middle;
  middle.reserve((full_count - sink_end) + pages.size());
  for (U32 i = sink_end; i < full_count; ++i) {
    middle.push_back(SlotWithMeta{p.mapping[i], p.page_meta[i]});
  }
  for (const auto &rp : pages) {
    KvPageMeta meta = rp.meta;
    meta.token_count = p.page_size;
    meta.flags |= kv_page_flag::kRecalledFromNvme;
    middle.push_back(SlotWithMeta{rp.physical_slot, meta});
  }
  std::stable_sort(middle.begin(), middle.end(),
                   [](const SlotWithMeta &a, const SlotWithMeta &b) {
                     return a.meta.original_rope_pos < b.meta.original_rope_pos;
                   });

  const U32 tail_slot = has_partial_tail ? p.mapping[n_active - 1U] : unmapped;
  const KvPageMeta tail_meta =
      has_partial_tail ? p.page_meta[n_active - 1U] : KvPageMeta{};

  U32 write_idx = sink_end;
  for (const auto &item : middle) {
    p.mapping[write_idx] = item.slot;
    p.page_meta[write_idx] = item.meta;
    ++write_idx;
  }
  if (has_partial_tail) {
    p.mapping[write_idx] = tail_slot;
    p.page_meta[write_idx] = tail_meta;
    ++write_idx;
  }

  p.upload_range(sink_end, write_idx);
  p.active_kv_tokens += static_cast<U32>(added_tokens);
  if (p.logical_rope_tokens < p.active_kv_tokens) {
    p.logical_rope_tokens = p.active_kv_tokens;
  }
  p.sync_logical_table(p.active_kv_tokens, p.logical_rope_tokens, write_idx);
  p.publish_residency();
  return static_cast<U32>(added_pages);
}

const KvPageMeta &KvPagePool::page_meta(U32 logical_page) const {
  const auto &p = *impl_;
  if (logical_page >= p.page_meta.size() || p.mapping[logical_page] == unmapped)
    throw std::out_of_range("KV logical page metadata is unmapped");
  return p.page_meta[logical_page];
}

std::span<const KvPageMeta> KvPagePool::active_page_meta() const noexcept {
  const auto &p = *impl_;
  const U32 count = pages_for(p.active_kv_tokens, p.page_size);
  return std::span<const KvPageMeta>(p.page_meta.data(), count);
}

void KvPagePool::set_page_pinned(U32 logical_page, bool pinned) {
  auto &p = *impl_;
  if (logical_page >= p.page_meta.size() || p.mapping[logical_page] == unmapped)
    throw std::out_of_range("KV logical page is unmapped");
  p.page_meta[logical_page].pinned = pinned;
  if (pinned) {
    p.page_meta[logical_page].flags |= kv_page_flag::kPinnedPrefix;
  } else {
    p.page_meta[logical_page].flags &= ~kv_page_flag::kPinnedPrefix;
  }
}

void KvPagePool::set_page_action_span(U32 logical_page, bool action_span) {
  auto &p = *impl_;
  if (logical_page >= p.page_meta.size() || p.mapping[logical_page] == unmapped)
    throw std::out_of_range("KV logical page is unmapped");
  p.page_meta[logical_page].action_span = action_span;
  if (action_span) {
    p.page_meta[logical_page].flags |= kv_page_flag::kActionSpan;
  } else {
    p.page_meta[logical_page].flags &= ~kv_page_flag::kActionSpan;
  }
}

void KvPagePool::set_page_lrfu_score(U32 logical_page, float score, U64 step) {
  auto &p = *impl_;
  if (logical_page >= p.page_meta.size() || p.mapping[logical_page] == unmapped)
    throw std::out_of_range("KV logical page is unmapped");
  p.page_meta[logical_page].lrfu_score = score;
  if (step > 0ULL) {
    p.page_meta[logical_page].last_access_step = step;
  }
}

void KvPagePool::set_page_nvme_handle(U32 logical_page, NvmePageHandle handle) {
  auto &p = *impl_;
  if (logical_page >= p.page_meta.size() || p.mapping[logical_page] == unmapped)
    throw std::out_of_range("KV logical page is unmapped");
  p.page_meta[logical_page].nvme_handle = handle;
  if (handle.valid()) {
    p.page_meta[logical_page].flags |= kv_page_flag::kArchivedNvme;
  } else {
    p.page_meta[logical_page].flags &= ~kv_page_flag::kArchivedNvme;
  }
}

void KvPagePool::pin_prefix_pages(U32 page_count) {
  auto &p = *impl_;
  const U32 limit =
      std::min<U32>(page_count, pages_for(p.active_kv_tokens, p.page_size));
  for (U32 i = 0; i < limit; ++i) {
    p.page_meta[i].pinned = true;
    p.page_meta[i].flags |= kv_page_flag::kPinnedPrefix;
  }
}

void KvPagePool::mark_summary_dirty(U32 logical_page) {
  auto &p = *impl_;
  if (logical_page >= p.page_meta.size() || p.mapping[logical_page] == unmapped)
    throw std::out_of_range("KV logical page is unmapped");
  p.page_meta[logical_page].summary_dirty = true;
  p.page_meta[logical_page].flags &= ~kv_page_flag::kSummaryValid;
}

void KvPagePool::mark_summary_clean(U32 logical_page) {
  auto &p = *impl_;
  if (logical_page >= p.page_meta.size() || p.mapping[logical_page] == unmapped)
    throw std::out_of_range("KV logical page is unmapped");
  p.page_meta[logical_page].summary_dirty = false;
  p.page_meta[logical_page].flags |= kv_page_flag::kSummaryValid;
}

std::vector<U32>
KvPagePool::pages_needing_summary_refresh(bool full_pages_only) const {
  const auto &p = *impl_;
  const U32 count = pages_for(p.active_kv_tokens, p.page_size);
  std::vector<U32> dirty;
  for (U32 i = 0; i < count; ++i) {
    if (!p.page_meta[i].summary_dirty)
      continue;
    if (full_pages_only && p.page_meta[i].token_count < p.page_size)
      continue;
    dirty.push_back(i);
  }
  return dirty;
}

void KvPagePool::set_summary_refresh_hook(SummaryRefreshCallback hook) {
  impl_->summary_hook = std::move(hook);
}

U32 KvPagePool::flush_dirty_summaries(bool full_pages_only) {
  auto &p = *impl_;
  if (!p.summary_hook)
    return 0U;
  const std::vector<U32> dirty_logical =
      pages_needing_summary_refresh(full_pages_only);
  if (dirty_logical.empty())
    return 0U;
  std::vector<U32> dirty_physical;
  dirty_physical.reserve(dirty_logical.size());
  for (U32 lp : dirty_logical) {
    dirty_physical.push_back(p.mapping[lp]);
  }
  p.summary_hook(dirty_logical, dirty_physical);
  for (U32 lp : dirty_logical) {
    p.page_meta[lp].summary_dirty = false;
    p.page_meta[lp].flags |= kv_page_flag::kSummaryValid;
  }
  return static_cast<U32>(dirty_logical.size());
}

std::uint64_t KvPagePool::retain_prefix() {
  auto &p = *impl_;
  if (p.before)
    throw std::logic_error("KV cannot retain an uncommitted prefix");
  if (p.next_lease == UINT64_MAX)
    throw std::overflow_error("KV page lease ID exhausted");
  using Clock = std::chrono::steady_clock;
  const bool trace = trace_kv_leases();
  const auto start = trace ? Clock::now() : Clock::time_point{};
  const double cpu_start = trace ? kv_thread_cpu_ms() : -1.0;
  const U32 active_cnt = pages_for(p.active_kv_tokens, p.page_size);
  Impl::LeaseMap::node_type spare;
  if (p.spare_lease_count != 0)
    spare = std::move(p.spare_leases[--p.spare_lease_count]);
  Impl::Lease fresh;
  auto &snapshot = spare ? spare.mapped() : fresh;
  const bool reused_node = bool(spare);
  const auto previous_page_capacity = snapshot.pages.capacity();
  const auto previous_meta_capacity = snapshot.metas.capacity();
  snapshot.active_tokens = p.active_kv_tokens;
  snapshot.logical_tokens = p.logical_rope_tokens;
  snapshot.dense_history = p.dense_history;
  snapshot.pages.assign(p.mapping.begin(), p.mapping.begin() + active_cnt);
  snapshot.metas.assign(p.page_meta.begin(), p.page_meta.begin() + active_cnt);
  snapshot.parked.assign(p.l1_parked.begin(), p.l1_parked.end());
  for (auto slot : snapshot.pages)
    if (slot == unmapped)
      throw std::logic_error("KV snapshot has an unmapped committed page");
  for (const auto &pk : snapshot.parked)
    if (pk.physical_slot == unmapped)
      throw std::logic_error("KV snapshot has an unmapped parked page");
  const auto copied = trace ? Clock::now() : Clock::time_point{};
  const double cpu_copied = trace ? kv_thread_cpu_ms() : -1.0;
  const auto id = p.next_lease;
  Impl::LeaseMap::iterator entry;
  if (spare) {
    spare.key() = id;
    auto inserted = p.leases.insert(std::move(spare));
    if (!inserted.inserted)
      throw std::logic_error("KV page lease ID duplicated");
    entry = inserted.position;
  } else {
    auto inserted = p.leases.emplace(id, std::move(fresh));
    if (!inserted.second)
      throw std::logic_error("KV page lease ID duplicated");
    entry = inserted.first;
  }
  const auto inserted = trace ? Clock::now() : Clock::time_point{};
  const double cpu_inserted = trace ? kv_thread_cpu_ms() : -1.0;
  try {
    std::scoped_lock lock(p.alloc->mutex_);
    for (auto slot : entry->second.pages)
      ++p.alloc->refs_[slot];
    for (const auto &pk : entry->second.parked)
      ++p.alloc->refs_[pk.physical_slot];
  } catch (...) {
    p.leases.erase(entry);
    throw;
  }
  ++p.next_lease;
  if (trace) {
    const auto end = Clock::now();
    const auto ms = [](auto duration) {
      return std::chrono::duration<double, std::milli>(duration).count();
    };
    if (ms(end - start) >= 5.0) {
      const double cpu_end = kv_thread_cpu_ms();
      const auto cpu_ms = [](double begin, double finish) {
        return begin >= 0.0 && finish >= 0.0 ? finish - begin : -1.0;
      };
      std::fprintf(stderr, "miv kv_lease_retain pages=%u parked=%zu reused_node=%d "
                           "previous_page_capacity=%zu previous_meta_capacity=%zu "
                           "lease=%llu live=%zu spare=%zu spare_limit=%zu "
                           "copy_ms=%.3f copy_cpu_ms=%.3f insert_ms=%.3f "
                           "insert_cpu_ms=%.3f refs_ms=%.3f refs_cpu_ms=%.3f\n",
                   active_cnt, entry->second.parked.size(), int(reused_node),
                   previous_page_capacity, previous_meta_capacity,
                   static_cast<unsigned long long>(id), p.leases.size(),
                   p.spare_lease_count, p.spare_lease_limit,
                   ms(copied - start), cpu_ms(cpu_start, cpu_copied),
                   ms(inserted - copied), cpu_ms(cpu_copied, cpu_inserted),
                   ms(end - inserted), cpu_ms(cpu_inserted, cpu_end));
    }
  }
  return id;
}

std::optional<std::span<const U32>>
KvPagePool::prefix_lease_pages(std::uint64_t lease) const noexcept {
  const auto &leases = impl_->leases;
  const auto found = leases.find(lease);
  if (found == leases.end())
    return std::nullopt;
  return std::span<const U32>(found->second.pages);
}

bool KvPagePool::has_prefix_leases() const noexcept {
  return !impl_->leases.empty();
}

std::size_t KvPagePool::prefix_lease_count() const noexcept {
  return impl_->leases.size();
}

std::size_t KvPagePool::spare_prefix_lease_count() const noexcept {
  return impl_->spare_lease_count;
}

std::size_t KvPagePool::prime_prefix_lease_storage(std::size_t max_nodes) {
  auto &p = *impl_;
  if (p.active_kv_tokens != 0U || p.before || !p.leases.empty())
    throw std::logic_error("KV lease storage must be primed before requests");
  // Cover dense 256K captures with 64-token pages. Shorter or physically
  // decoupled pools reserve only their actual active-page capacity.
  const auto pages = std::min<std::size_t>(
      {p.mapping.size(), std::size_t(p.alloc->physical_pages()), 4096U});
  p.spare_lease_limit =
      std::clamp<std::size_t>(max_nodes, 1U, p.spare_leases.size());
  std::size_t reserved_bytes = 0;
  for (std::size_t i = 0; i < p.spare_lease_limit; ++i) {
    if (i == p.spare_lease_count) {
      Impl::LeaseMap fresh;
      fresh.try_emplace(0);
      p.spare_leases[p.spare_lease_count++] = fresh.extract(fresh.begin());
    }
    auto &entry = p.spare_leases[i].mapped();
    entry.pages.reserve(pages);
    entry.metas.reserve(pages);
    reserved_bytes += entry.pages.capacity() * sizeof(U32) +
                      entry.metas.capacity() * sizeof(KvPageMeta);
  }
  return reserved_bytes;
}

void KvPagePool::restore_prefix(std::uint64_t lease) {
  auto &p = *impl_;
  if (p.before)
    throw std::logic_error("KV cannot restore during pending append");
  const auto found = p.leases.find(lease);
  if (found == p.leases.end())
    throw std::out_of_range("KV page lease not found");
  const U32 old_pages = pages_for(p.active_kv_tokens, p.page_size);
  const U32 new_pages = static_cast<U32>(found->second.pages.size());
  {
    std::scoped_lock lock(p.alloc->mutex_);
    for (auto slot : found->second.pages) {
      if (!p.alloc->refs_[slot])
        throw std::logic_error("KV retained page lost its lease");
    }
    for (const auto &pk : found->second.parked) {
      if (pk.physical_slot >= p.alloc->physical_ ||
          !p.alloc->refs_[pk.physical_slot])
        throw std::logic_error("KV retained parked page lost its lease");
    }
    for (auto slot : found->second.pages) {
      ++p.alloc->refs_[slot];
    }
    for (const auto &pk : found->second.parked) {
      ++p.alloc->refs_[pk.physical_slot];
    }
    for (U32 i = 0; i < old_pages; ++i) {
      if (p.mapping[i] != unmapped)
        Impl::release_locked(*p.alloc, p.mapping[i]);
    }
    for (const auto &pk : p.l1_parked) {
      if (pk.physical_slot != unmapped)
        Impl::release_locked(*p.alloc, pk.physical_slot);
    }
  }
  std::copy(found->second.pages.begin(), found->second.pages.end(),
            p.mapping.begin());
  std::copy(found->second.metas.begin(), found->second.metas.end(),
            p.page_meta.begin());
  for (U32 i = new_pages; i < old_pages; ++i) {
    p.mapping[i] = unmapped;
    p.page_meta[i] = KvPageMeta{};
  }
  p.l1_parked = found->second.parked;
  p.upload_range(0, std::max(old_pages, new_pages));
  p.active_kv_tokens = found->second.active_tokens;
  p.logical_rope_tokens = found->second.logical_tokens;
  p.dense_history = found->second.dense_history;
  p.sync_logical_table(p.active_kv_tokens, p.logical_rope_tokens, new_pages);
  p.publish_residency();
}

void KvPagePool::release_prefix(std::uint64_t lease) {
  auto &p = *impl_;
  const auto found = p.leases.find(lease);
  if (found == p.leases.end())
    throw std::out_of_range("KV page lease not found");
  const bool trace = trace_kv_leases();
  using Clock = std::chrono::steady_clock;
  const auto start = trace ? Clock::now() : Clock::time_point{};
  auto locked = start;
  const auto pages = found->second.pages.size();
  const auto parked = found->second.parked.size();
  const double cpu_begin = trace ? kv_thread_cpu_ms() : -1.0;
  {
    std::scoped_lock lock(p.alloc->mutex_);
    if (trace)
      locked = Clock::now();
    for (auto slot : found->second.pages)
      Impl::release_locked(*p.alloc, slot);
    for (const auto &pk : found->second.parked)
      Impl::release_locked(*p.alloc, pk.physical_slot);
  }
  const auto refs_done = trace ? Clock::now() : Clock::time_point{};
  const double cpu_refs = trace ? kv_thread_cpu_ms() : -1.0;
  if (p.spare_lease_count < p.spare_lease_limit) {
    auto node = p.leases.extract(found);
    node.mapped().pages.clear();
    node.mapped().metas.clear();
    node.mapped().parked.clear();
    p.spare_leases[p.spare_lease_count++] = std::move(node);
  } else {
    p.leases.erase(found);
  }
  if (trace) {
    const auto end = Clock::now();
    const auto ms = [](auto duration) {
      return std::chrono::duration<double, std::milli>(duration).count();
    };
    if (ms(end - start) >= 5.0) {
      const double cpu_end = kv_thread_cpu_ms();
      std::fprintf(stderr, "miv kv_lease_release pages=%zu parked=%zu "
                           "wait_ms=%.3f refs_wall_ms=%.3f refs_cpu_ms=%.3f "
                           "erase_wall_ms=%.3f erase_cpu_ms=%.3f\n",
                   pages, parked, ms(locked - start), ms(refs_done - locked),
                   cpu_begin >= 0.0 && cpu_refs >= 0.0 ? cpu_refs - cpu_begin
                                                       : -1.0,
                   ms(end - refs_done),
                   cpu_refs >= 0.0 && cpu_end >= 0.0 ? cpu_end - cpu_refs
                                                     : -1.0);
    }
  }
}

void KvPagePool::retain_page(U32 physical_slot) {
  auto &p = *impl_;
  if (p.before)
    throw std::logic_error("KV cannot retain page during pending append");
  std::scoped_lock lock(p.alloc->mutex_);
  if (physical_slot >= p.alloc->physical_)
    throw std::out_of_range("KV retain_page slot outside pool");
  if (p.alloc->refs_[physical_slot] == 0)
    throw std::logic_error("KV cannot retain an unallocated physical page");
  if (p.alloc->refs_[physical_slot] == UINT32_MAX)
    throw std::overflow_error("KV page reference count overflow");
  ++p.alloc->refs_[physical_slot];
}

bool KvPagePool::release_page(U32 physical_slot) {
  auto &p = *impl_;
  if (p.before)
    throw std::logic_error("KV cannot release page during pending append");
  std::scoped_lock lock(p.alloc->mutex_);
  if (physical_slot >= p.alloc->physical_)
    throw std::out_of_range("KV release_page slot outside pool");
  return Impl::release_locked(*p.alloc, physical_slot);
}

U32 KvPagePool::ref_count(U32 physical_slot) const {
  return impl_->alloc->ref_count(physical_slot);
}

std::optional<KvPageCopy> KvPagePool::cow_page_if_shared(U32 logical_page) {
  auto &p = *impl_;
  if (p.before)
    throw std::logic_error("KV cannot COW page during pending append");
  if (logical_page >= p.mapping.size() || p.mapping[logical_page] == unmapped)
    throw std::out_of_range("KV logical page is unmapped for COW");
  const U32 old_slot = p.mapping[logical_page];
  U32 replacement = unmapped;
  {
    std::scoped_lock lock(p.alloc->mutex_);
    if (p.alloc->refs_[old_slot] <= 1)
      return std::nullopt;
    replacement = Impl::alloc_locked(*p.alloc);
    Impl::release_locked(*p.alloc, old_slot);
  }
  p.mapping[logical_page] = replacement;
  p.page_meta[logical_page].summary_dirty = true;
  p.page_meta[logical_page].flags &= ~kv_page_flag::kSummaryValid;
  p.upload_range(logical_page, logical_page + 1U);
  if (kv_host_tier0_enabled() && p.has_logical_table &&
      p.logical_table.has_value() &&
      p.logical_uploaded.size() == p.logical_mapping.size() &&
      logical_page < p.page_meta.size()) {
    const U32 lp = p.page_meta[logical_page].original_rope_pos / p.page_size;
    if (lp < p.logical_mapping.size()) {
      p.logical_mapping[lp] = replacement;
      p.patch_logical_range(lp, U64(lp) + 1U);
    }
  } else {
    p.sync_logical_table(p.active_kv_tokens, p.logical_rope_tokens,
                         pages_for(p.active_kv_tokens, p.page_size));
  }
  return KvPageCopy{old_slot, replacement};
}

std::vector<U32> KvPagePool::mapped_slots() const {
  const auto &p = *impl_;
  const U32 count = pages_for(p.active_kv_tokens, p.page_size);
  return std::vector<U32>(p.mapping.begin(), p.mapping.begin() + count);
}

void KvPagePool::install_shared_prefix(
    U32 token_count, std::span<const U32> physical_slots,
    std::optional<U32> logical_rope_tokens, bool mark_pinned,
    std::span<const U32> page_rope_positions,
    std::span<const KvParkedPage> l1_parked_pages, bool dense_history) {
  auto &p = *impl_;
  if (p.before)
    throw std::logic_error("KV cannot install shared prefix during append");
  if (token_count > p.capacity ||
      physical_slots.size() != pages_for(token_count, p.page_size))
    throw std::invalid_argument("KV shared prefix page count mismatch");
  if (!page_rope_positions.empty() &&
      page_rope_positions.size() != physical_slots.size())
    throw std::invalid_argument("KV shared prefix page_rope_positions mismatch");
  const U32 logical_tok = logical_rope_tokens.value_or(token_count);
  if (logical_tok < token_count)
    throw std::invalid_argument(
        "KV shared prefix logical_rope_tokens cannot be less than active tokens");

  std::vector<KvParkedPage> sorted_parked;
  if (!l1_parked_pages.empty()) {
    sorted_parked.assign(l1_parked_pages.begin(), l1_parked_pages.end());
    std::stable_sort(sorted_parked.begin(), sorted_parked.end(),
                     [](const KvParkedPage &a, const KvParkedPage &b) {
                       return a.meta.original_rope_pos <
                              b.meta.original_rope_pos;
                     });
    // Keep last entry per original_rope_pos if duplicates were passed.
    std::vector<KvParkedPage> dedup_parked;
    dedup_parked.reserve(sorted_parked.size());
    for (const auto &pk : sorted_parked) {
      if (!dedup_parked.empty() &&
          dedup_parked.back().meta.original_rope_pos ==
              pk.meta.original_rope_pos) {
        dedup_parked.back() = pk;
      } else {
        dedup_parked.push_back(pk);
      }
    }
    sorted_parked = std::move(dedup_parked);
  }

  const U32 old_pages = pages_for(p.active_kv_tokens, p.page_size);
  const U32 new_pages = static_cast<U32>(physical_slots.size());
  dense_history = dense_history && token_count == logical_tok &&
                  sorted_parked.empty();
  for (U32 i = 0; dense_history && i < page_rope_positions.size(); ++i)
    dense_history = page_rope_positions[i] == i * p.page_size;
  mark_pinned = mark_pinned && dense_history;
  {
    std::scoped_lock lock(p.alloc->mutex_);
    for (U32 slot : physical_slots) {
      if (slot >= p.alloc->physical_ || p.alloc->refs_[slot] == 0)
        throw std::invalid_argument("KV shared prefix references invalid page");
    }
    for (const auto &pk : sorted_parked) {
      if (pk.physical_slot >= p.alloc->physical_ ||
          p.alloc->refs_[pk.physical_slot] == 0)
        throw std::invalid_argument(
            "KV shared prefix references invalid L1 parked page");
    }
    for (U32 slot : physical_slots) {
      if (p.alloc->refs_[slot] == UINT32_MAX)
        throw std::overflow_error("KV page reference count overflow");
      ++p.alloc->refs_[slot];
    }
    for (const auto &pk : sorted_parked) {
      if (p.alloc->refs_[pk.physical_slot] == UINT32_MAX)
        throw std::overflow_error("KV parked page reference count overflow");
      ++p.alloc->refs_[pk.physical_slot];
    }
    for (U32 i = 0; i < old_pages; ++i) {
      if (p.mapping[i] != unmapped)
        Impl::release_locked(*p.alloc, p.mapping[i]);
    }
    for (const auto &pk : p.l1_parked) {
      if (pk.physical_slot != unmapped)
        Impl::release_locked(*p.alloc, pk.physical_slot);
    }
  }
  std::copy(physical_slots.begin(), physical_slots.end(), p.mapping.begin());
  for (U32 i = 0; i < new_pages; ++i) {
    const U32 start = i * p.page_size;
    KvPageMeta meta;
    meta.original_rope_pos =
        page_rope_positions.empty() ? start : page_rope_positions[i];
    meta.token_count = std::min<U32>(p.page_size, token_count - start);
    meta.pinned = mark_pinned;
    meta.flags = mark_pinned ? kv_page_flag::kPinnedPrefix : kv_page_flag::kNone;
    meta.summary_dirty = true;
    p.page_meta[i] = meta;
  }
  for (U32 i = new_pages; i < old_pages; ++i) {
    p.mapping[i] = unmapped;
    p.page_meta[i] = KvPageMeta{};
  }
  p.l1_parked = std::move(sorted_parked);
  p.upload_range(0, std::max(old_pages, new_pages));
  p.active_kv_tokens = token_count;
  p.logical_rope_tokens = logical_tok;
  p.dense_history = dense_history;
  p.sync_logical_table(token_count, logical_tok, new_pages);
  p.publish_residency();
}

class KvPageCopier::Impl {
public:
  const MetalContext &context;
  U32 physical, values_per_page;
  detail::forward::Profile profile;
  Impl(const MetalContext &ctx, const MetalBuffer &keys,
       const MetalBuffer &values, U32 words16_per_page, U32 physical_pages,
       const std::filesystem::path &libraries, std::string key)
      : context(ctx), physical(physical_pages),
        values_per_page(words16_per_page) {
    if (key.empty() || !words16_per_page || physical_pages < 2 ||
        U64(physical_pages) * values_per_page * 2 > keys.size() ||
        U64(physical_pages) * values_per_page * 2 > values.size())
      throw std::invalid_argument("KV copy resource geometry invalid");
    detail::forward::Encoder e(ctx, libraries, 1, "p05.kv.copy." + key);
    auto &d = e.emit("attention_postprocess", "omlx_m5_kv_page_copy",
                     {.width = values_per_page}, {.width = 128},
                     {{&keys, 0, keys.size()}, {&values, 0, values.size()}});
    e.profile.sampling_offset =
        e.dynamic(d, 2, detail::forward::words({0, 0, values_per_page}));
    profile = e.finish();
  }
};

KvPageCopier::KvPageCopier(const MetalContext &context, const MetalBuffer &keys,
                           const MetalBuffer &values, U32 page_tokens,
                           U32 kv_width, U32 physical_pages,
                           const std::filesystem::path &libraries,
                           std::string key)
    : impl_(std::make_unique<Impl>(
          context, keys, values,
          [&]() -> U32 {
            if (!page_tokens || !kv_width ||
                U64(page_tokens) * kv_width > UINT32_MAX)
              throw std::invalid_argument("KV copy resource geometry invalid");
            return U32(U64(page_tokens) * kv_width);
          }(),
          physical_pages, libraries, std::move(key))) {}

KvPageCopier::KvPageCopier(const MetalContext &context, const MetalBuffer &keys,
                           const MetalBuffer &values, KvStorageFormat format,
                           U32 page_tokens, U32 kv_heads, U32 head_dim,
                           U32 physical_pages,
                           const std::filesystem::path &libraries,
                           std::string key)
    : impl_(std::make_unique<Impl>(
          context, keys, values,
          kv_copy_words16_per_page(format, page_tokens, kv_heads, head_dim),
          physical_pages, libraries, std::move(key))) {}

KvPageCopier::~KvPageCopier() = default;
KvPageCopier::KvPageCopier(KvPageCopier &&) noexcept = default;
KvPageCopier &KvPageCopier::operator=(KvPageCopier &&) noexcept = default;

MetalSubmission KvPageCopier::execute(KvPageCopy move) {
  auto &p = *impl_;
  if (move.source >= p.physical || move.destination >= p.physical ||
      move.source == move.destination)
    throw std::invalid_argument("KV copy page ID outside pool");
  const std::array<U32, 3> params{move.source, move.destination,
                                  p.values_per_page};
  std::memcpy(p.profile.parameter_data.data() + p.profile.sampling_offset,
              params.data(), sizeof(params));
  p.profile.parameters.write("step", p.profile.parameter_data);
  const std::array invocation = {
      MetalCommandInvocation{.plan = &p.profile.plan,
                             .bindings = p.profile.bindings,
                             .parameters = &p.profile.parameters}};
  return p.context.execute_batch(invocation);
}
} // namespace omlx::m5
