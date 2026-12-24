#pragma once

#include "omlx_m5/artifact.h"
#include "omlx_m5/model_config.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace omlx::m5 {

// Immutable and shareable between slots. Histories and staging belong to the
// caller.
class PleNgramTable {
public:
  enum class PleRowFormat : std::uint32_t {
    Split3Q4 = 0,
    Split3Q8 = 1,
    RowInterleavedQ4 = 2,
    RowInterleavedQ6 = 3,
    RowInterleavedFp8 = 4,
  };

  struct Shard {
    std::uint32_t object_id;
    std::uint64_t first_row, end_row, code_offset, scale_offset, bias_offset;
  };
  struct PackedRows {
    std::vector<std::uint8_t> codes;
    std::vector<std::uint16_t> scales, biases;
  };

  PleNgramTable(const ArtifactModel &artifact, const QwenModelConfig &config,
                const std::string &layer_prefix,
                const ArtifactModel *engram_artifact = nullptr);
  ~PleNgramTable();
  PleNgramTable(const PleNgramTable &) = delete;
  PleNgramTable &operator=(const PleNgramTable &) = delete;

  [[nodiscard]] std::vector<std::uint64_t>
  indices(std::span<const std::uint32_t> tokens,
          std::vector<std::uint32_t> &history) const;
  [[nodiscard]] std::vector<std::uint64_t>
  tree_indices(std::span<const std::uint32_t> tokens,
               std::span<const std::uint16_t> parents,
               std::span<const std::uint32_t> prior_history) const;
  [[nodiscard]] PackedRows read_rows(std::span<const std::uint64_t> rows) const;
  void read_rows_interleaved_into(std::span<const std::uint64_t> rows,
                                  std::span<std::byte> dest,
                                  bool skip_advise = false) const;
  [[nodiscard]] std::vector<std::byte>
  read_rows_interleaved(std::span<const std::uint64_t> rows) const;
  void advise_rows(std::span<const std::uint64_t> rows) const;
  void prefault_rows(std::span<const std::uint64_t> rows) const;
  std::vector<Shard> shards;
  [[nodiscard]] bool is_row_interleaved() const noexcept {
    return row_format >= PleRowFormat::RowInterleavedQ4;
  }
  [[nodiscard]] std::uint32_t interleaved_format_code() const noexcept {
    switch (row_format) {
    case PleRowFormat::RowInterleavedQ4:
      return 0U;
    case PleRowFormat::RowInterleavedQ6:
      return 1U;
    case PleRowFormat::RowInterleavedFp8:
      return 2U;
    default:
      return 0U;
    }
  }
  [[nodiscard]] std::uint64_t row_bytes() const { return row_bytes_value; }
  [[nodiscard]] std::uint64_t rows_read() const {
    return rows_read_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t cache_hits() const noexcept {
    return cache_hits_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t cache_misses() const noexcept {
    return cache_misses_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t disk_bytes_read() const noexcept {
    return disk_bytes_read_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t cache_capacity_rows() const noexcept;
  [[nodiscard]] std::uint64_t cache_bytes() const noexcept;
  [[nodiscard]] bool is_mmap_active() const noexcept {
    return mmap_base_ != nullptr;
  }
  std::uint32_t width = 0, bits = 0;
  PleRowFormat row_format = PleRowFormat::Split3Q4;
  std::uint64_t row_bytes_value = 0;
  float weight_scale = 1;
  bool from_external_engram = false;

private:
  struct RowCache;
  RowCache *ensure_row_cache() const;

  mutable std::atomic<std::uint64_t> rows_read_{0};
  mutable std::atomic<std::uint64_t> cache_hits_{0};
  mutable std::atomic<std::uint64_t> cache_misses_{0};
  mutable std::atomic<std::uint64_t> disk_bytes_read_{0};
  mutable std::once_flag row_cache_once_;
  mutable std::unique_ptr<RowCache> row_cache_;
  mutable std::atomic<const RowCache *> row_cache_ptr_{nullptr};
  int fd_ = -1;
  const std::byte *mmap_base_ = nullptr;
  std::uint64_t mmap_file_offset_ = 0;
  std::size_t mmap_size_ = 0;
  std::uint32_t heads_per_order_, eos_;
  std::vector<std::int64_t> multipliers_, offsets_, sizes_;
};

} // namespace omlx::m5
