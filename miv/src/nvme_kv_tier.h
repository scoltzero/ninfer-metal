#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "omlx_m5/kv_accel.h"

namespace omlx::m5 {

struct NvmeVolumeConfig {
  std::string disk_path;
  double disk_gb = 32.0;
  std::uint64_t quota_bytes_override = 0;
  std::uint32_t priority = 0;
  bool enabled = true;
};

struct NvmeKvTierConfig {
  // Empty => defaults to user cache directory (~/Library/Caches/omlx-m5/kvmem
  // or $TMPDIR/omlx-m5-kvmem). Supports leading "~/".
  std::string disk_path;
  // Quota in GiB (>= 0). Ignored when quota_bytes_override > 0.
  double disk_gb = 32.0;
  // Optional exact byte quota override (primarily for deterministic testing).
  std::uint64_t quota_bytes_override = 0;
  // Optional priority-ordered multi-volume configuration. When empty, falls back
  // to the single-volume fields above (disk_path, disk_gb, quota_bytes_override).
  std::vector<NvmeVolumeConfig> volumes;
  // Fixed payload capacity per cold KV page block (bytes). 0 => auto-sized
  // from the first written page block (4 KiB aligned).
  std::uint32_t page_block_bytes = 0;
  // Number of background async I/O worker threads.
  std::uint32_t io_threads = 4;
  // When false (default), shutdown deletes this instance's files cleanly so no
  // orphans remain on disk. When true, session checkpoints persist as
  // content-addressed `psess_<scoped_key>.kvsc` files indexed by atomic
  // `manifest.v2.bin` across server restarts.
  bool persist_on_shutdown = false;
  // Optional TTL applied on startup when importing persisted cold sessions.
  std::uint64_t startup_cold_ttl_seconds = 0;
  bool startup_cold_ttl_include_pinned = false;
  // Optional model digest used to scope persistent caches into a deterministic
  // per-model subdirectory (`<disk_path>/<model_digest_16>` or
  // `~/Library/Caches/miv/kvmem/<model_digest_16>`). Empty preserves legacy
  // flat directory placement for backward compatibility.
  std::string model_digest;
};

struct NvmeSessionCheckpointData {
  std::string execution_identity;
  std::uint64_t prompt_hash = 0;
  std::uint32_t position = 0;
  std::uint32_t logical_rope_tokens = 0;
  std::uint32_t active_kv_tokens = 0;
  std::uint32_t kv_page_count = 0;
  std::uint64_t kv_page_bytes = 0;
  std::uint32_t mtp_tokens = 0;
  std::uint32_t mtp_kv_page_count = 0;
  std::uint64_t mtp_kv_page_bytes = 0;
  std::uint32_t sampled_token = 0;
  bool has_anchor_logits = false;
  // Dynamic / Static YaRN tier identity: sessions written under different
  // (rope_scaling_mode, rope_yarn_factor) tiers NEVER collide or mix Post-RoPE KV.
  RopeScalingMode rope_scaling_mode = RopeScalingMode::off;
  double rope_yarn_factor = 1.0;
  std::vector<std::uint32_t> prompt_tokens;
  std::vector<std::byte> kv_pages_blob;     // Raw KV pages (K+V or MLA latent)
  std::vector<std::byte> gdn_uma_slab_blob; // GDN recurrent + feature UMA slab
  std::vector<std::byte> mtp_kv_blob;       // MTP KV pages
  std::vector<std::byte> mtp_pending_trunk; // MTP pending trunk state
  std::vector<std::byte> anchor_logits;     // Optional BF16 anchor logits
  std::vector<std::byte> user_metadata;     // Optional caller metadata
  std::vector<std::uint32_t> kv_page_rope_positions;
  // Multi-frontier metadata persisted in v2 header + manifest.v2.bin.
  std::uint64_t session_id_hash = 0;
  std::uint8_t checkpoint_kind = 1; // PrefixCheckpointKind::SessionAnchor
  bool pinned = false;
  // Layer-major v3 session KV layout (optional; enables sparse per-layer
  // demand-paged restore). When true, kv_pages_span() holds kv_layer_count
  // contiguous layers each spaced by kv_layer_stride_bytes (4 KiB aligned).
  bool kv_pages_layer_major = false;
  std::uint32_t kv_layer_count = 0;
  std::uint64_t kv_page_layer_bytes = 0;
  std::uint64_t kv_layer_stride_bytes = 0;
  // Optional zero-copy backing storage (e.g. AlignedByteBuffer from
  // read_session) for large KV/GDN payloads without vector allocation/memcpy.
  // Readers should access via kv_pages_span() / gdn_uma_slab_span().
  std::shared_ptr<void> backing_owner;
  const std::byte *kv_pages_ptr = nullptr;
  std::size_t kv_pages_size = 0;
  const std::byte *gdn_uma_slab_ptr = nullptr;
  std::size_t gdn_uma_slab_size = 0;

  [[nodiscard]] std::span<const std::byte> kv_pages_span() const noexcept {
    if (kv_pages_ptr != nullptr) {
      return {kv_pages_ptr, kv_pages_size};
    }
    return kv_pages_blob;
  }

  [[nodiscard]] std::span<const std::byte> gdn_uma_slab_span() const noexcept {
    if (gdn_uma_slab_ptr != nullptr) {
      return {gdn_uma_slab_ptr, gdn_uma_slab_size};
    }
    return gdn_uma_slab_blob;
  }
};

struct NvmePersistedSessionMeta {
  std::uint64_t content_key = 0;
  std::uint64_t scoped_key = 0;
  std::uint64_t session_id_hash = 0;
  std::uint8_t checkpoint_kind = 1;
  bool pinned = false;
  bool has_anchor_logits = false;
  bool has_mtp = false;
  RopeScalingMode rope_scaling_mode = RopeScalingMode::off;
  double rope_yarn_factor = 1.0;
  std::uint64_t disk_bytes = 0;
  std::uint64_t last_access_unix_ms = 0;
  std::uint32_t sampled_token = 0;
  std::uint32_t header_crc32 = 0;
  std::string compat_identity;
  std::vector<std::uint32_t> prompt_tokens;
  std::vector<std::byte> user_metadata;
};

struct NvmeVolumeStats {
  std::string root_dir;
  bool mounted = false;
  std::string failure_reason;
  std::uint64_t quota_bytes = 0;
  std::uint64_t used_bytes = 0;
  std::uint64_t page_used_bytes = 0;
  std::uint64_t session_used_bytes = 0;
  std::uint64_t active_sessions = 0;
  std::uint64_t oldest_session_unix_ms = 0;
};

struct NvmeReapReport {
  std::uint64_t evicted_sessions = 0;
  std::uint64_t freed_bytes = 0;
  std::vector<std::uint64_t> removed_scoped_keys;
};

struct DormantSessionInfo {
  std::filesystem::path file_path;
  std::uint64_t scoped_key = 0;
  std::uint64_t disk_bytes = 0;
  std::uint64_t last_access_unix_ms = 0;
  bool pinned = false;
};

struct DormantDirSummary {
  std::filesystem::path dir_path;
  std::uint64_t used_bytes = 0;
  std::uint64_t session_count = 0;
  std::uint64_t oldest_access_unix_ms = 0;
  std::vector<DormantSessionInfo> sessions;
};

struct NvmeKvTierStats {
  std::uint64_t quota_bytes = 0;
  std::uint64_t used_bytes = 0;
  std::uint64_t page_used_bytes = 0;
  std::uint64_t session_used_bytes = 0;
  std::uint64_t active_page_blocks = 0;
  std::uint64_t active_sessions = 0;
  std::uint64_t total_bytes_written = 0;
  std::uint64_t page_bytes_written = 0;
  std::uint64_t session_bytes_written = 0;
  std::uint64_t total_bytes_read = 0;
  std::uint64_t lru_evictions = 0;
  std::uint64_t cold_ttl_evictions = 0;
  std::uint64_t global_quota_evictions = 0;
  std::uint64_t crc_errors = 0;
  std::uint64_t orphans_cleaned = 0;
  std::uint64_t page_recalls = 0;
  std::uint64_t session_restores = 0;
  bool nocache_enabled = false;
  std::uint64_t stale_sessions_evicted = 0;
  std::uint64_t persisted_sessions_loaded = 0;
  std::uint64_t sparse_kv_bytes_read = 0;
  std::uint64_t sparse_kv_bytes_full = 0;
  std::uint64_t sparse_kv_slices_loaded = 0;
  std::uint64_t sparse_kv_slices_total = 0;
  std::string init_failure_reason;
  std::vector<NvmeVolumeStats> volumes;
};

// Demand-paged reader over a layer-major v3 `.kvsc` session file's KV data.
// Holds an open F_NOCACHE read-only descriptor and per-(layer,page) CRC32s.
class NvmeSparseKvReader final {
public:
  struct Impl;
  explicit NvmeSparseKvReader(std::unique_ptr<Impl> impl);
  ~NvmeSparseKvReader();
  NvmeSparseKvReader(const NvmeSparseKvReader &) = delete;
  NvmeSparseKvReader &operator=(const NvmeSparseKvReader &) = delete;

  // Reads strictly sorted unique page indices for a single QSA layer,
  // coalescing contiguous runs into 4 KiB-aligned F_NOCACHE pread calls and
  // verifying per-slice CRC32 before invoking `consumer(page_idx, slice)`.
  // Safe to invoke `consumer` concurrently across disjoint page indices.
  [[nodiscard]] bool read_layer_pages(
      std::uint32_t layer_idx,
      std::span<const std::uint32_t> sorted_page_indices,
      const std::function<void(std::uint32_t page_idx,
                               std::span<const std::byte> slice)> &consumer);

  [[nodiscard]] std::uint32_t layer_count() const noexcept;
  [[nodiscard]] std::uint32_t page_count() const noexcept;
  [[nodiscard]] std::uint64_t page_layer_bytes() const noexcept;
  [[nodiscard]] std::uint64_t kv_data_bytes() const noexcept;

private:
  std::unique_ptr<Impl> impl_;
};

// Non-KV metadata + UMA slab + open sparse KV reader loaded from a v3 `.kvsc`
// session without reading the bulk KV blob from NVMe.
struct NvmeSparseSessionData {
  std::string execution_identity;
  std::uint64_t prompt_hash = 0;
  std::uint32_t position = 0;
  std::uint32_t logical_rope_tokens = 0;
  std::uint32_t active_kv_tokens = 0;
  std::uint32_t kv_page_count = 0;
  std::uint64_t kv_page_bytes = 0;
  std::uint32_t kv_layer_count = 0;
  std::uint64_t kv_page_layer_bytes = 0;
  std::uint64_t kv_layer_stride_bytes = 0;
  std::uint32_t mtp_tokens = 0;
  std::uint32_t mtp_kv_page_count = 0;
  std::uint64_t mtp_kv_page_bytes = 0;
  std::uint32_t sampled_token = 0;
  bool has_anchor_logits = false;
  RopeScalingMode rope_scaling_mode = RopeScalingMode::off;
  double rope_yarn_factor = 1.0;
  std::vector<std::uint32_t> prompt_tokens;
  std::vector<std::byte> mtp_kv_blob;
  std::vector<std::byte> mtp_pending_trunk;
  std::vector<std::byte> anchor_logits;
  std::vector<std::byte> user_metadata;
  std::vector<std::uint32_t> kv_page_rope_positions;
  std::uint64_t session_id_hash = 0;
  std::uint8_t checkpoint_kind = 1;
  bool pinned = false;
  std::shared_ptr<void> backing_owner;
  const std::byte *gdn_uma_slab_ptr = nullptr;
  std::size_t gdn_uma_slab_size = 0;
  std::shared_ptr<NvmeSparseKvReader> kv_reader;

  [[nodiscard]] std::span<const std::byte> gdn_uma_slab_span() const noexcept {
    if (gdn_uma_slab_ptr != nullptr) {
      return {gdn_uma_slab_ptr, gdn_uma_slab_size};
    }
    return {};
  }
};

// Uninitialized 4 KiB-aligned pre-framed page buffer (`[64 B header][payload][pad]`)
// enabling parallel multi-core UMA gather + hardware CRC32 + zero-copy `pwrite`
// without std::vector zero-initialization or secondary staging allocations.
class NvmePreframedPageBuffer final {
public:
  static constexpr std::size_t kHeaderBytes = 64;
  static constexpr std::size_t kAlignment = 4096;

  NvmePreframedPageBuffer() noexcept = default;
  explicit NvmePreframedPageBuffer(std::uint32_t payload_bytes);
  ~NvmePreframedPageBuffer();

  NvmePreframedPageBuffer(NvmePreframedPageBuffer &&other) noexcept;
  NvmePreframedPageBuffer &operator=(NvmePreframedPageBuffer &&other) noexcept;
  NvmePreframedPageBuffer(const NvmePreframedPageBuffer &) = delete;
  NvmePreframedPageBuffer &operator=(const NvmePreframedPageBuffer &) = delete;

  [[nodiscard]] bool valid() const noexcept { return data_ != nullptr; }
  [[nodiscard]] std::byte *raw_data() noexcept { return data_; }
  [[nodiscard]] const std::byte *raw_data() const noexcept { return data_; }
  [[nodiscard]] std::byte *payload_data() noexcept {
    return data_ ? (data_ + kHeaderBytes) : nullptr;
  }
  [[nodiscard]] const std::byte *payload_data() const noexcept {
    return data_ ? (data_ + kHeaderBytes) : nullptr;
  }
  [[nodiscard]] std::uint32_t payload_bytes() const noexcept {
    return payload_bytes_;
  }
  [[nodiscard]] std::size_t framed_bytes() const noexcept {
    return framed_bytes_;
  }

private:
  std::byte *data_ = nullptr;
  std::uint32_t payload_bytes_ = 0;
  std::size_t framed_bytes_ = 0;
};

// UMA-native 2-tier KV virtualization store (UMA MTLStorageModeShared <-> NVMe
// SSD; STRICTLY NO VRAM <-> HostRAM tier).
// Uses 4 KiB-aligned binary layouts, POSIX pread/pwrite with macOS F_NOCACHE,
// background async I/O worker pool, IEEE CRC32 verification with safe graceful
// degradation, automatic LRU quota eviction, and PID-safe orphan cleanup.
class NvmeKvTier final {
public:
  static constexpr std::uint32_t kBlockAlignment = 4096;

  explicit NvmeKvTier(NvmeKvTierConfig config);
  ~NvmeKvTier();
  NvmeKvTier(const NvmeKvTier &) = delete;
  NvmeKvTier &operator=(const NvmeKvTier &) = delete;
  NvmeKvTier(NvmeKvTier &&) = delete;
  NvmeKvTier &operator=(NvmeKvTier &&) = delete;

  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] const std::string &init_failure_reason() const noexcept;
  [[nodiscard]] bool persists_on_shutdown() const noexcept;
  [[nodiscard]] std::uint64_t quota_bytes() const noexcept;
  [[nodiscard]] const std::filesystem::path &root_dir() const noexcept;
  [[nodiscard]] const std::filesystem::path &page_file_path() const noexcept;
  [[nodiscard]] std::filesystem::path manifest_file_path() const;
  [[nodiscard]] std::filesystem::path
  session_file_path(std::uint64_t session_key,
                    RopeScalingMode rope_mode = RopeScalingMode::off,
                    double rope_yarn_factor = 1.0) const;

  // Deterministic composite session key incorporating (rope_scaling_mode,
  // effective_yarn_factor) so distinct YaRN tiers never collide on NVMe.
  [[nodiscard]] static std::uint64_t
  scoped_session_key(std::uint64_t base_session_key, RopeScalingMode rope_mode,
                     double rope_yarn_factor) noexcept;

  // Deterministic 64-bit content-addressed key over compatibility identity and
  // prompt token sequence for cross-restart persisted checkpoints.
  [[nodiscard]] static std::uint64_t
  compute_content_session_key(std::string_view compat_identity,
                              std::span<const std::uint32_t> tokens) noexcept;

  // Startup metadata-only load of persisted sessions (`manifest.v2.bin` fast
  // path with header-only `psess_*.kvsc` crash rebuild fallback). Unlinks stale
  // files whose `compat_identity` mismatches `expected_compat_identity` when
  // non-empty, enforces disk quota, and returns live metadata without reading
  // KV/GDN/MTP payload blobs.
  [[nodiscard]] std::vector<NvmePersistedSessionMeta>
  load_persisted_index(std::string_view expected_compat_identity);

  // Atomically persists `manifest.v2.bin` (`fsync` + `rename`) for all active
  // persisted sessions. No-op returning true when `persist_on_shutdown` is false.
  bool save_manifest();

  // Optional callback invoked when a cold page block is evicted by LRU or
  // invalidated due to CRC error so ActKvLiteManager can drop stale summaries.
  using PageEvictionCallback = std::function<void(std::uint64_t slot_id)>;
  void set_page_eviction_callback(PageEvictionCallback cb);

  // Page-level cold KV block API (direct UMA span <-> 4 KiB-aligned NVMe slot).
  // Stamps (rope_mode, rope_yarn_factor) into both NvmePageHandle and the
  // CRC-protected on-disk header.
  [[nodiscard]] NvmePageHandle
  write_page_block(std::span<const std::byte> data,
                   RopeScalingMode rope_mode = RopeScalingMode::off,
                   double rope_yarn_factor = 1.0);
  [[nodiscard]] std::future<NvmePageHandle>
  write_page_block_async(std::vector<std::byte> data,
                         RopeScalingMode rope_mode = RopeScalingMode::off,
                         double rope_yarn_factor = 1.0);
  [[nodiscard]] std::future<NvmePageHandle>
  write_preframed_page_block_async(
      NvmePreframedPageBuffer buffer, std::uint32_t payload_crc32,
      RopeScalingMode rope_mode = RopeScalingMode::off,
      double rope_yarn_factor = 1.0);

  // Reads directly into caller-owned UMA span `dst` (must be >= handle.byte_size).
  // When `expected_rope_mode` is set, strictly rejects handles/blocks from any
  // other YaRN tier without invalidating valid disk slots.
  // Returns false safely on stale/evicted handle, YaRN mismatch, I/O error, or
  // CRC32 mismatch.
  [[nodiscard]] bool
  read_page_block(const NvmePageHandle &handle, std::span<std::byte> dst,
                  std::optional<RopeScalingMode> expected_rope_mode = std::nullopt,
                  double expected_yarn_factor = 1.0);
  // Zero-copy L2 page read: reads into an uninitialized 4 KiB-aligned I/O
  // buffer, verifies CRC32, and invokes `consumer(payload_span)` directly
  // without zero-initialized std::vector staging or intermediate memcpy.
  [[nodiscard]] bool read_page_block_zerocopy(
      const NvmePageHandle &handle,
      const std::function<void(std::span<const std::byte>)> &consumer,
      std::optional<RopeScalingMode> expected_rope_mode = std::nullopt,
      double expected_yarn_factor = 1.0);
  // Allocates an uninitialized byte buffer owned by `std::shared_ptr<void>` for
  // zero-init-free NvmeSessionCheckpointData (`kv_pages_ptr` / `gdn_uma_slab_ptr`).
  [[nodiscard]] static std::pair<std::shared_ptr<void>, std::byte *>
  allocate_uninitialized_buffer(std::size_t bytes);
  [[nodiscard]] std::future<bool>
  read_page_block_async(
      const NvmePageHandle &handle, std::span<std::byte> dst,
      std::optional<RopeScalingMode> expected_rope_mode = std::nullopt,
      double expected_yarn_factor = 1.0);

  bool remove_page_block(const NvmePageHandle &handle);
  [[nodiscard]] bool is_page_handle_valid(const NvmePageHandle &handle) const;

  // Session-level checkpoint blob API (KV pages + GDN uma_slab + MTP checkpoint).
  // Automatically scoped by `(data.rope_scaling_mode, data.rope_yarn_factor)`.
  [[nodiscard]] bool write_session(std::uint64_t session_key,
                                   const NvmeSessionCheckpointData &data);
  [[nodiscard]] std::future<bool>
  write_session_async(std::uint64_t session_key,
                      NvmeSessionCheckpointData data);

  // Returns std::nullopt safely on miss, YaRN tier mismatch, I/O error, or
  // CRC32 corruption.
  [[nodiscard]] std::optional<NvmeSessionCheckpointData>
  read_session(std::uint64_t session_key,
               RopeScalingMode expected_rope_mode = RopeScalingMode::off,
               double expected_yarn_factor = 1.0);
  // Metadata-only sparse open for layer-major v3 `.kvsc` files. Returns
  // std::nullopt cleanly (without invalidating the file) for v1/v2 files so
  // callers fall back to full read_session().
  [[nodiscard]] std::optional<NvmeSparseSessionData>
  read_session_sparse_metadata(
      std::uint64_t session_key,
      RopeScalingMode expected_rope_mode = RopeScalingMode::off,
      double expected_yarn_factor = 1.0);
  [[nodiscard]] std::future<std::optional<NvmeSessionCheckpointData>>
  read_session_async(std::uint64_t session_key,
                     RopeScalingMode expected_rope_mode = RopeScalingMode::off,
                     double expected_yarn_factor = 1.0);

  [[nodiscard]] bool
  has_session(std::uint64_t session_key,
              RopeScalingMode rope_mode = RopeScalingMode::off,
              double rope_yarn_factor = 1.0) const;
  [[nodiscard]] bool
  touch_session(std::uint64_t session_key,
                RopeScalingMode rope_mode = RopeScalingMode::off,
                double rope_yarn_factor = 1.0);
  [[nodiscard]] std::vector<std::uint64_t> list_sessions() const;
  bool remove_session(std::uint64_t session_key,
                      RopeScalingMode rope_mode = RopeScalingMode::off,
                      double rope_yarn_factor = 1.0);

  [[nodiscard]] NvmeReapReport
  expire_cold_sessions(std::uint64_t cold_ttl_seconds,
                       bool include_pinned = false,
                       std::uint64_t now_unix_ms_override = 0);
  [[nodiscard]] NvmeReapReport
  evict_oldest_sessions_to_free(std::uint64_t target_free_bytes,
                                std::optional<std::size_t> volume_idx = std::nullopt,
                                bool include_pinned = false);
  [[nodiscard]] NvmeReapReport clear_all_sessions(bool include_pinned = true);
  void set_volume_quotas(std::span<const std::uint64_t> new_quotas);

  [[nodiscard]] static bool
  is_volume_mounted_for_path(const std::filesystem::path &path);
  [[nodiscard]] static DormantDirSummary
  inspect_dormant_model_dir(const std::filesystem::path &dir);
  [[nodiscard]] static NvmeReapReport
  reap_dormant_model_dir(const std::filesystem::path &dir,
                         std::uint64_t cold_ttl_seconds,
                         std::uint64_t target_free_bytes = 0,
                         bool include_pinned = false,
                         std::uint64_t now_unix_ms_override = 0);

  // Safe PID-aware orphan file cleanup in root_dir(). Automatically invoked at
  // startup; safe to call anytime without touching live sibling processes.
  std::uint64_t cleanup_orphans();

  // Drain all queued async I/O operations.
  void flush();
  // Drain, join workers, close fds, and clean up this instance's files.
  void shutdown();

  [[nodiscard]] NvmeKvTierStats stats() const;

  // Deterministic IEEE 802.3 CRC32 helper (pure C++20, zero external deps).
  [[nodiscard]] static std::uint32_t
  crc32(std::span<const std::byte> data, std::uint32_t seed = 0) noexcept;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace omlx::m5
