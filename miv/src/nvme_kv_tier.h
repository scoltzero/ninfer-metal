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

struct NvmeKvTierConfig {
  // Empty => defaults to user cache directory (~/Library/Caches/omlx-m5/kvmem
  // or $TMPDIR/omlx-m5-kvmem). Supports leading "~/".
  std::string disk_path;
  // Quota in GiB (>= 0). Ignored when quota_bytes_override > 0.
  double disk_gb = 32.0;
  // Optional exact byte quota override (primarily for deterministic testing).
  std::uint64_t quota_bytes_override = 0;
  // Fixed payload capacity per cold KV page block (bytes). 0 => auto-sized
  // from the first written page block (4 KiB aligned).
  std::uint32_t page_block_bytes = 0;
  // Number of background async I/O worker threads.
  std::uint32_t io_threads = 2;
  // When false (default), shutdown deletes this instance's files cleanly so no
  // orphans remain on disk.
  bool persist_on_shutdown = false;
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
};

struct NvmeKvTierStats {
  std::uint64_t quota_bytes = 0;
  std::uint64_t used_bytes = 0;
  std::uint64_t page_used_bytes = 0;
  std::uint64_t session_used_bytes = 0;
  std::uint64_t active_page_blocks = 0;
  std::uint64_t active_sessions = 0;
  std::uint64_t total_bytes_written = 0;
  std::uint64_t total_bytes_read = 0;
  std::uint64_t lru_evictions = 0;
  std::uint64_t crc_errors = 0;
  std::uint64_t orphans_cleaned = 0;
  std::uint64_t page_recalls = 0;
  std::uint64_t session_restores = 0;
  bool nocache_enabled = false;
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
  [[nodiscard]] std::uint64_t quota_bytes() const noexcept;
  [[nodiscard]] const std::filesystem::path &root_dir() const noexcept;
  [[nodiscard]] const std::filesystem::path &page_file_path() const noexcept;
  [[nodiscard]] std::filesystem::path
  session_file_path(std::uint64_t session_key,
                    RopeScalingMode rope_mode = RopeScalingMode::off,
                    double rope_yarn_factor = 1.0) const;

  // Deterministic composite session key incorporating (rope_scaling_mode,
  // effective_yarn_factor) so distinct YaRN tiers never collide on NVMe.
  [[nodiscard]] static std::uint64_t
  scoped_session_key(std::uint64_t base_session_key, RopeScalingMode rope_mode,
                     double rope_yarn_factor) noexcept;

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

  // Reads directly into caller-owned UMA span `dst` (must be >= handle.byte_size).
  // When `expected_rope_mode` is set, strictly rejects handles/blocks from any
  // other YaRN tier without invalidating valid disk slots.
  // Returns false safely on stale/evicted handle, YaRN mismatch, I/O error, or
  // CRC32 mismatch.
  [[nodiscard]] bool
  read_page_block(const NvmePageHandle &handle, std::span<std::byte> dst,
                  std::optional<RopeScalingMode> expected_rope_mode = std::nullopt,
                  double expected_yarn_factor = 1.0);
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
  [[nodiscard]] std::future<std::optional<NvmeSessionCheckpointData>>
  read_session_async(std::uint64_t session_key,
                     RopeScalingMode expected_rope_mode = RopeScalingMode::off,
                     double expected_yarn_factor = 1.0);

  [[nodiscard]] bool
  has_session(std::uint64_t session_key,
              RopeScalingMode rope_mode = RopeScalingMode::off,
              double rope_yarn_factor = 1.0) const;
  [[nodiscard]] std::vector<std::uint64_t> list_sessions() const;
  bool remove_session(std::uint64_t session_key,
                      RopeScalingMode rope_mode = RopeScalingMode::off,
                      double rope_yarn_factor = 1.0);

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
