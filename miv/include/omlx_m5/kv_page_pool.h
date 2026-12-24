#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "omlx_m5/kv_accel.h"
#include "omlx_m5/metal.h"

namespace omlx::m5 {

enum class KvStorageFormat : std::uint8_t {
  BFloat16 = 0,
  Affine4Group128 = 1,
  // [MODEL:DeepSeek-V4.1-Flash] Official CSA2 native FP4 Main KV (E2M1 + E4M3 per-16 scale).
  Fp4E2M1E4M3 = 2,
};

[[nodiscard]] constexpr std::string_view
kv_storage_format_name(KvStorageFormat format) noexcept {
  switch (format) {
  case KvStorageFormat::BFloat16:
    return "bf16";
  case KvStorageFormat::Affine4Group128:
    return "affine4_g128";
  case KvStorageFormat::Fp4E2M1E4M3:
    return "fp4";
  }
  return "bf16";
}

[[nodiscard]] KvStorageFormat parse_kv_storage_format(std::string_view name);

// Per-page bounding-box summary stored at the tail of each Affine4Group128
// physical page (32 B per KV head: 8 subbands x FP16 min + 8 subbands x FP16
// max) to enable O(1)-metadata QSA / Combined-Sparse top-k page selection.
struct alignas(16) KvAffine4PageSummary {
  std::uint16_t subband_min_f16[8];
  std::uint16_t subband_max_f16[8];
};
static_assert(sizeof(KvAffine4PageSummary) == 32);

// Per-vector scale/zero metadata in Affine4Group128 (16 B per vector: up to 4
// groups of G=128, i.e. up to head_dim=512; for head_dim=256: 128 B packed
// uint4 codes + 16 B half scale/zero = 144 B/vec).
struct alignas(16) KvAffine4VecMeta {
  std::uint16_t scale_f16[4];
  std::uint16_t zero_f16[4];
};
static_assert(sizeof(KvAffine4VecMeta) == 16);

[[nodiscard]] std::uint64_t kv_page_bytes(KvStorageFormat format,
                                          std::uint32_t page_tokens,
                                          std::uint32_t kv_heads,
                                          std::uint32_t head_dim);

[[nodiscard]] std::uint64_t kv_slab_bytes(KvStorageFormat format,
                                          std::uint32_t physical_pages,
                                          std::uint32_t page_tokens,
                                          std::uint32_t kv_heads,
                                          std::uint32_t head_dim);

[[nodiscard]] std::uint32_t kv_copy_words16_per_page(KvStorageFormat format,
                                                     std::uint32_t page_tokens,
                                                     std::uint32_t kv_heads,
                                                     std::uint32_t head_dim);

struct KvPageCopy {
  std::uint32_t source = 0;
  std::uint32_t destination = 0;
};

struct KvRecalledPage {
  std::uint32_t physical_slot = UINT32_MAX;
  KvPageMeta meta{};
  // true: pool adopts the caller's single reference from
  // try_allocate_physical_page(); false: pool increments ref_count.
  bool transfer_ownership = true;
};

// Shared physical KV page allocator across multi-slot QwenForward instances so
// B=2..8 slots share one physical KV slab pool without allocating 8x slabs.
class SharedPhysicalPageAllocator final {
public:
  explicit SharedPhysicalPageAllocator(std::uint32_t physical_pages);
  SharedPhysicalPageAllocator(const SharedPhysicalPageAllocator &) = delete;
  SharedPhysicalPageAllocator &
  operator=(const SharedPhysicalPageAllocator &) = delete;

  [[nodiscard]] std::uint32_t physical_pages() const noexcept;
  [[nodiscard]] std::uint32_t free_pages() const;
  [[nodiscard]] std::uint32_t ref_count(std::uint32_t physical_slot) const;
  void grow_physical_pages(std::uint32_t new_physical_pages);

private:
  friend class KvPagePool;
  mutable std::mutex mutex_;
  std::atomic<std::uint32_t> physical_{0};
  std::vector<std::uint32_t> refs_;
  std::vector<std::uint32_t> free_;
  std::atomic<std::uint32_t> free_count_{0};
};

// C1 page ownership shared by standalone Attention, QwenForward, and cross-slot
// COW SharedPrefixCache. Slots are reserved in a bounded GPU slab; logical
// pages are mapped only as needed.
class KvPagePool final {
public:
  static constexpr std::uint32_t unmapped = UINT32_MAX;
  KvPagePool(const MetalContext &, std::uint32_t capacity_tokens,
             std::uint32_t page_tokens = 64, std::uint32_t physical_pages = 0,
             KvStorageFormat storage_format = KvStorageFormat::BFloat16);
  KvPagePool(const MetalContext &, std::uint32_t capacity_tokens,
             std::uint32_t page_tokens,
             std::shared_ptr<SharedPhysicalPageAllocator> shared_allocator,
             KvStorageFormat storage_format = KvStorageFormat::BFloat16);
  ~KvPagePool();
  KvPagePool(KvPagePool &&) noexcept;
  KvPagePool &operator=(KvPagePool &&) noexcept;
  KvPagePool(const KvPagePool &) = delete;
  KvPagePool &operator=(const KvPagePool &) = delete;

  [[nodiscard]] std::shared_ptr<SharedPhysicalPageAllocator>
  shared_allocator() const noexcept;
  [[nodiscard]] KvStorageFormat storage_format() const noexcept;
  // External monotonic sequence length (equals logical_rope_tokens(); identical
  // to active_kv_tokens() whenever no page compaction has occurred).
  [[nodiscard]] std::uint32_t tokens() const;
  [[nodiscard]] std::uint32_t logical_rope_tokens() const noexcept;
  [[nodiscard]] std::uint32_t active_kv_tokens() const noexcept;
  [[nodiscard]] std::uint32_t active_pages() const noexcept;
  [[nodiscard]] std::uint32_t capacity_tokens() const noexcept;
  [[nodiscard]] bool has_evicted_history() const noexcept;
  // Provenance retained by an in-memory lease, even after all pages are recalled.
  [[nodiscard]] bool dense_history() const noexcept;
  [[nodiscard]] std::uint32_t logical_pages() const;
  [[nodiscard]] std::uint32_t logical_max_pages() const noexcept;
  [[nodiscard]] std::uint32_t physical_pages() const;
  [[nodiscard]] bool is_physical_decoupled() const noexcept;
  [[nodiscard]] std::uint32_t free_pages() const;
  [[nodiscard]] std::uint32_t mapped_pages() const;
  [[nodiscard]] std::uint32_t page_tokens() const;
  [[nodiscard]] std::uint32_t physical_slot(std::uint32_t logical) const;
  [[nodiscard]] const MetalBuffer &table_buffer() const;
  void enable_logical_table(const MetalContext &context);
  [[nodiscard]] bool has_logical_table() const noexcept;
  [[nodiscard]] const MetalBuffer &logical_table_buffer() const;
  // Exact physical pages required for begin_append(count) (including COW tail
  // if shared), and atomic readiness check for streaming prefill chunking.
  [[nodiscard]] std::uint32_t
  pages_needed_for_append(std::uint32_t count) const;
  [[nodiscard]] bool can_append(std::uint32_t count) const noexcept;

  // Reserve the entire append before any GPU write. Failure leaves the old
  // mapping/frontier untouched. Copy moves must finish before append dispatch.
  [[nodiscard]] std::vector<KvPageCopy> begin_append(std::uint32_t count);
  void commit(std::uint32_t count);
  void abort();
  void truncate(std::uint32_t count);
  void reset();

  // CPU-side mapping[] compaction for ActKV-Lite: retains `keep_logical_pages`
  // plus always-protected Sink pages, pinned shared-prefix pages, Reserve `R`
  // tail window, and any partial tail page. Atomically releases evicted
  // physical slots (COW refcount safe), performs incremental GPU page-table
  // upload with ZERO GPU in-page KV data movement, shrinks active_kv_tokens,
  // and leaves logical_rope_tokens strictly monotonic.
  [[nodiscard]] KvCompactionResult compact_active_pages(
      std::span<const std::uint32_t> keep_logical_pages,
      std::uint32_t protect_sink_pages = 0,
      std::uint32_t protect_reserve_tokens = 0);

  // Zero-copy L0 -> L1 UMA demotion: removes evicted pages from active scan
  // `mapping[]` while retaining their physical slot references in `l1_parked`
  // (0 byte copies, 0 serialization, 0 disk I/O).
  [[nodiscard]] KvCompactionResult demote_active_pages_to_l1(
      std::span<const std::uint32_t> keep_logical_pages,
      std::uint32_t protect_sink_pages = 0,
      std::uint32_t protect_reserve_tokens = 0);

  struct Residency {
    std::uint32_t active_pages = 0;
    std::uint32_t parked_pages = 0;
  };
  // Committed counts can be sampled without accessing the owner-only page map.
  [[nodiscard]] Residency residency() const noexcept;
  [[nodiscard]] std::uint32_t l1_parked_pages() const noexcept;
  [[nodiscard]] std::span<const KvParkedPage>
  parked_page_entries() const noexcept;
  [[nodiscard]] std::optional<KvParkedPage>
  find_l1_parked_page(std::uint32_t original_rope_pos) const noexcept;

  // Zero-copy L1 -> L0 UMA promotion: splices parked pages matching
  // `original_rope_positions` back into active `mapping[]`, transferring their
  // existing physical references directly (0 byte copies, 0 disk I/O).
  [[nodiscard]] std::uint32_t promote_l1_pages_to_l0(
      std::span<const std::uint32_t> original_rope_positions,
      std::uint32_t protect_sink_pages = 0);

  // Detaches up to `max_pages` coldest L1 parked pages (lowest LRFU, non-action
  // preferred) while keeping each returned `KvParkedPage::physical_slot`
  // ref-counted (+1) so the caller can gather to L2 NVMe and then call
  // `release_page(slot)`.
  [[nodiscard]] std::vector<KvParkedPage>
  take_coldest_l1_pages(std::uint32_t max_pages);

  // Drops a specific L1 parked page and releases its physical slot reference.
  bool release_l1_page(std::uint32_t original_rope_pos);

  // Allocate a standalone physical slot for P2 NVMe recall (ref_count = 1),
  // then splice full recalled pages into the active table without moving
  // existing GPU page data or altering logical_rope_tokens.
  [[nodiscard]] std::optional<std::uint32_t> try_allocate_physical_page();
  [[nodiscard]] std::uint32_t
  splice_recalled_pages(std::span<const KvRecalledPage> pages,
                        std::uint32_t protect_sink_pages = 0);

  // Lightweight per-logical-page metadata & incremental KvAffine4PageSummary
  // refresh hooks.
  [[nodiscard]] const KvPageMeta &page_meta(std::uint32_t logical_page) const;
  [[nodiscard]] std::span<const KvPageMeta> active_page_meta() const noexcept;
  void set_page_pinned(std::uint32_t logical_page, bool pinned);
  void set_page_action_span(std::uint32_t logical_page, bool action_span);
  void set_page_lrfu_score(std::uint32_t logical_page, float score,
                           std::uint64_t step = 0);
  void set_page_nvme_handle(std::uint32_t logical_page, NvmePageHandle handle);
  void pin_prefix_pages(std::uint32_t page_count);
  void mark_summary_dirty(std::uint32_t logical_page);
  void mark_summary_clean(std::uint32_t logical_page);
  [[nodiscard]] std::vector<std::uint32_t>
  pages_needing_summary_refresh(bool full_pages_only = true) const;

  using SummaryRefreshCallback =
      std::function<void(std::span<const std::uint32_t> logical_pages,
                         std::span<const std::uint32_t> physical_slots)>;
  void set_summary_refresh_hook(SummaryRefreshCallback hook);
  [[nodiscard]] std::uint32_t flush_dirty_summaries(bool full_pages_only = true);

  [[nodiscard]] std::uint64_t retain_prefix();
  // Owner-only view. Valid until this lease is released or the pool is destroyed.
  [[nodiscard]] std::optional<std::span<const std::uint32_t>>
  prefix_lease_pages(std::uint64_t lease) const noexcept;
  [[nodiscard]] bool has_prefix_leases() const noexcept;
  [[nodiscard]] std::size_t prefix_lease_count() const noexcept;
  [[nodiscard]] std::size_t spare_prefix_lease_count() const noexcept;
  // Owner-only, before serving requests. Returns reserved vector bytes.
  std::size_t prime_prefix_lease_storage(std::size_t max_nodes = 48U);
  void restore_prefix(std::uint64_t lease);
  void release_prefix(std::uint64_t lease);

  // Direct physical-page COW reference counting for cross-slot SharedPrefixCache.
  void retain_page(std::uint32_t physical_slot);
  // Returns true only when this release made the physical page reusable.
  bool release_page(std::uint32_t physical_slot);
  [[nodiscard]] std::uint32_t ref_count(std::uint32_t physical_slot) const;
  [[nodiscard]] std::optional<KvPageCopy>
  cow_page_if_shared(std::uint32_t logical_page);
  [[nodiscard]] std::vector<std::uint32_t> mapped_slots() const;
  void install_shared_prefix(
      std::uint32_t token_count, std::span<const std::uint32_t> physical_slots,
      std::optional<std::uint32_t> logical_rope_tokens = std::nullopt,
      bool mark_pinned = false,
      std::span<const std::uint32_t> page_rope_positions = {},
      std::span<const KvParkedPage> l1_parked_pages = {},
      bool dense_history = true);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Installation-time GPU copy of an entire key/value page for tail COW.
class KvPageCopier final {
public:
  KvPageCopier(const MetalContext &, const MetalBuffer &keys,
               const MetalBuffer &values, std::uint32_t page_tokens,
               std::uint32_t kv_width, std::uint32_t physical_pages,
               const std::filesystem::path &libraries, std::string key);
  KvPageCopier(const MetalContext &, const MetalBuffer &keys,
               const MetalBuffer &values, KvStorageFormat format,
               std::uint32_t page_tokens, std::uint32_t kv_heads,
               std::uint32_t head_dim, std::uint32_t physical_pages,
               const std::filesystem::path &libraries, std::string key);
  ~KvPageCopier();
  KvPageCopier(KvPageCopier &&) noexcept;
  KvPageCopier &operator=(KvPageCopier &&) noexcept;
  KvPageCopier(const KvPageCopier &) = delete;
  KvPageCopier &operator=(const KvPageCopier &) = delete;
  [[nodiscard]] MetalSubmission execute(KvPageCopy move);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace omlx::m5
