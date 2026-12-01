#pragma once

#include "omlx_m5/artifact.h"
#include "omlx_m5/model_config.h"
#include <atomic>

namespace omlx::m5 {

// Immutable and shareable between slots. Histories and staging belong to the
// caller.
class PleNgramTable {
public:
  struct Shard {
    std::uint32_t object_id;
    std::uint64_t first_row, end_row, code_offset, scale_offset, bias_offset;
  };
  struct PackedRows {
    std::vector<std::uint8_t> codes;
    std::vector<std::uint16_t> scales, biases;
  };

  PleNgramTable(const ArtifactModel &artifact, const QwenModelConfig &config,
                const std::string &layer_prefix);
  ~PleNgramTable();
  PleNgramTable(const PleNgramTable &) = delete;
  PleNgramTable &operator=(const PleNgramTable &) = delete;

  [[nodiscard]] std::vector<std::uint64_t>
  indices(std::span<const std::uint32_t> tokens,
          std::vector<std::uint32_t> &history) const;
  [[nodiscard]] PackedRows read_rows(std::span<const std::uint64_t> rows) const;
  void advise_rows(std::span<const std::uint64_t> rows) const;
  std::vector<Shard> shards;
  [[nodiscard]] std::uint64_t row_bytes() const {
    return uint64_t(width) * bits / 8 + uint64_t(width / 32) * 4;
  }
  [[nodiscard]] std::uint64_t rows_read() const {
    return rows_read_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] bool is_mmap_active() const noexcept {
    return mmap_base_ != nullptr;
  }
  std::uint32_t width = 0, bits = 0;
  float weight_scale = 1;

private:
  mutable std::atomic<std::uint64_t> rows_read_{0};
  int fd_ = -1;
  const std::byte *mmap_base_ = nullptr;
  std::uint64_t mmap_file_offset_ = 0;
  std::size_t mmap_size_ = 0;
  std::uint32_t heads_per_order_, eos_;
  std::vector<std::int64_t> multipliers_, offsets_, sizes_;
};

} // namespace omlx::m5
