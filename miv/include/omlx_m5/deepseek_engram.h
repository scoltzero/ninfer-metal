#pragma once

// [MODEL:DeepSeek-V4.1-Flash] Row-Interleaved Native FP8 / Q6 Engram SSD
// Offload Engine (264 B/row FP8+UE8M0 & 208 B/row Q6, 0 B Metal resident,
// 1-IOPS mmap/pread, deduplicated multi-threaded Prefill, and 2-level async
// L1+L14 Decode prefetching). Never merged into Qwen4 PLE.

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "omlx_m5/artifact.h"

namespace omlx::m5::dsv41 {

enum class EngramResidency : std::uint8_t {
  mmap_offload = 0,
  resident = 1,
  auto_select = 2,
};

enum class EngramRowFormat : std::uint8_t {
  fp8_e4m3_ue8m0_row_v1 = 0,
  affine_q6_g64_row_v1 = 1,
};

[[nodiscard]] EngramResidency parse_engram_residency(std::string_view text);
[[nodiscard]] EngramResidency
engram_residency_from_env(EngramResidency fallback = EngramResidency::mmap_offload);

[[nodiscard]] std::uint64_t engram_row_bytes(std::uint32_t head_dim,
                                             EngramRowFormat format);

// Immutable and thread-safe table shared across sessions. Holds 0 B of Metal
// GPU memory; rows live on SSD (mmap/pread) or optional host RAM (resident).
class DeepSeekEngramTable final {
public:
  [[nodiscard]] static std::shared_ptr<DeepSeekEngramTable> from_artifact(
      const ArtifactModel &artifact, std::string_view object_name,
      EngramResidency residency = EngramResidency::mmap_offload,
      std::uint64_t auto_resident_threshold_bytes = 512ULL << 20);

  [[nodiscard]] static std::shared_ptr<DeepSeekEngramTable> from_raw_file(
      const std::filesystem::path &path, std::uint64_t file_offset,
      std::uint64_t num_rows, std::uint32_t head_dim, EngramRowFormat format,
      EngramResidency residency = EngramResidency::mmap_offload,
      std::uint64_t auto_resident_threshold_bytes = 512ULL << 20);

  ~DeepSeekEngramTable();
  DeepSeekEngramTable(const DeepSeekEngramTable &) = delete;
  DeepSeekEngramTable &operator=(const DeepSeekEngramTable &) = delete;
  DeepSeekEngramTable(DeepSeekEngramTable &&other) noexcept;
  DeepSeekEngramTable &operator=(DeepSeekEngramTable &&other) noexcept;

  // OS page-cache advisory for asynchronous page-in (MADV_WILLNEED / F_RDADVISE).
  void advise_rows(std::span<const std::int64_t> row_ids) const;

  // Decode / direct lookup: gathers requested rows in order into packed staging.
  [[nodiscard]] std::vector<std::uint8_t>
  read_rows_packed(std::span<const std::int64_t> row_ids) const;

  // Reads a single row directly into `dst` (size >= row_bytes()).
  // When `prefer_pread` is true and table is SSD-offloaded with valid fd_, uses
  // ::pread directly to bypass macOS vm_map_lock contention across parallel I/O threads.
  void read_single_row_packed(std::int64_t row_id, std::span<std::uint8_t> dst,
                              bool prefer_pread = true) const;

  // Reads a contiguous batch of rows (ideally sorted ascending) into `dst`
  // (size >= row_ids.size() * row_bytes()), coalescing nearby sorted rows
  // within a 16 KiB window into a single ::pread and flushing atomic counters
  // once at exit.
  void read_sorted_rows_packed_range(std::span<const std::int64_t> row_ids,
                                     std::uint8_t *dst,
                                     bool coalesce_pages = true) const;

  // Prefill bulk lookup: sorts & deduplicates row_ids, coalesces page advises,
  // executes parallel pread on SSD-offload paths, and scatters back in order.
  [[nodiscard]] std::vector<std::uint8_t>
  read_rows_packed_prefill(std::span<const std::int64_t> row_ids,
                           std::size_t num_threads = 8) const;

  // CPU 0-ULP reference dequantizers matching ParallelEngramEmbedding & Metal.
  void dequant_packed_rows_f32(std::span<const std::uint8_t> packed,
                               std::uint32_t num_rows,
                               std::span<float> out) const;
  void dequant_packed_rows_bf16(std::span<const std::uint8_t> packed,
                                std::uint32_t num_rows,
                                std::span<std::uint16_t> out_bf16) const;

  [[nodiscard]] std::uint64_t metal_resident_bytes() const noexcept {
    return 0ULL;
  }
  [[nodiscard]] std::uint64_t host_resident_bytes() const noexcept {
    return resident_bytes_.size();
  }
  [[nodiscard]] std::uint64_t table_bytes() const noexcept {
    return num_rows_ * row_bytes_;
  }
  [[nodiscard]] std::uint64_t row_bytes() const noexcept { return row_bytes_; }
  [[nodiscard]] std::uint64_t num_rows() const noexcept { return num_rows_; }
  [[nodiscard]] std::uint32_t head_dim() const noexcept { return head_dim_; }
  [[nodiscard]] EngramRowFormat format() const noexcept { return format_; }
  [[nodiscard]] EngramResidency effective_residency() const noexcept {
    return effective_residency_;
  }
  [[nodiscard]] bool is_mmap_active() const noexcept {
    return mmap_base_ != nullptr;
  }
  [[nodiscard]] std::uint64_t rows_read() const noexcept {
    return rows_read_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t unique_rows_read() const noexcept {
    return unique_rows_read_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t pread_calls() const noexcept {
    return pread_calls_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t madvise_calls() const noexcept {
    return madvise_calls_.load(std::memory_order_relaxed);
  }

private:
  DeepSeekEngramTable() = default;
  void init_storage(int fd, std::uint64_t file_offset, std::uint64_t num_rows,
                    std::uint32_t head_dim, EngramRowFormat format,
                    EngramResidency residency,
                    std::uint64_t auto_resident_threshold_bytes);
  void release_resources() noexcept;
  void read_at(std::uint64_t abs_offset, std::span<std::byte> dest) const;

  int fd_ = -1;
  const std::byte *mmap_base_ = nullptr;
  std::uint64_t mmap_file_offset_ = 0;
  std::size_t mmap_size_ = 0;
  std::uint64_t file_offset_ = 0;
  std::uint64_t num_rows_ = 0;
  std::uint32_t head_dim_ = 0;
  std::uint64_t row_bytes_ = 0;
  EngramRowFormat format_ = EngramRowFormat::fp8_e4m3_ue8m0_row_v1;
  EngramResidency effective_residency_ = EngramResidency::mmap_offload;
  std::vector<std::uint8_t> resident_bytes_;

  mutable std::atomic<std::uint64_t> rows_read_{0};
  mutable std::atomic<std::uint64_t> unique_rows_read_{0};
  mutable std::atomic<std::uint64_t> pread_calls_{0};
  mutable std::atomic<std::uint64_t> madvise_calls_{0};
};

// Two-level asynchronous Decode prefetcher: immediately dispatches L1 rows via a
// persistent multi-threaded pread pool (L1-first strict priority), signals L1
// before starting L14, and overlaps L14 behind intermediate GPU layers.
class DeepSeekEngramPrefetcher final {
public:
  explicit DeepSeekEngramPrefetcher(
      std::vector<std::shared_ptr<const DeepSeekEngramTable>> layer_tables,
      std::size_t io_threads = 24);
  ~DeepSeekEngramPrefetcher();
  DeepSeekEngramPrefetcher(const DeepSeekEngramPrefetcher &) = delete;
  DeepSeekEngramPrefetcher &operator=(const DeepSeekEngramPrefetcher &) = delete;

  [[nodiscard]] std::uint64_t
  schedule_decode_step(std::vector<std::vector<std::int64_t>> layer_row_ids);

  [[nodiscard]] std::vector<std::uint8_t>
  take_layer_rows(std::uint64_t step_id, std::size_t engram_layer_idx);

  [[nodiscard]] std::uint64_t
  schedule_decode_step_bf16(std::vector<std::vector<std::int64_t>> layer_row_ids);

  [[nodiscard]] std::vector<std::uint16_t>
  take_layer_rows_bf16(std::uint64_t step_id, std::size_t engram_layer_idx);

private:
  struct LayerJob;

  struct StepSlot {
    bool dequant_bf16 = false;
    std::vector<std::vector<std::int64_t>> layer_row_ids;
    std::vector<std::vector<std::uint8_t>> buffers;
    std::vector<std::vector<std::uint16_t>> bf16_buffers;
    std::vector<std::uint8_t> ready;
    std::vector<std::uint8_t> taken;
    std::vector<std::exception_ptr> errors;
  };

  [[nodiscard]] std::uint64_t
  enqueue_decode_step(std::vector<std::vector<std::int64_t>> layer_row_ids,
                      bool dequant_bf16);
  [[nodiscard]] std::shared_ptr<StepSlot>
  wait_layer_slot(std::uint64_t step_id, std::size_t engram_layer_idx);

  void worker_loop();
  void io_worker_loop();
  static void execute_layer_job_rows(const std::shared_ptr<LayerJob> &job,
                                     std::mutex &pool_mu,
                                     std::condition_variable &job_done_cv);

  std::vector<std::shared_ptr<const DeepSeekEngramTable>> layer_tables_;
  std::size_t io_threads_ = 24;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::uint64_t> queue_;
  std::unordered_map<std::uint64_t, std::shared_ptr<StepSlot>> steps_;
  std::uint64_t next_step_id_ = 1;
  bool stop_ = false;
  std::thread worker_;

  std::mutex pool_mu_;
  std::condition_variable pool_cv_;
  std::condition_variable job_done_cv_;
  std::shared_ptr<LayerJob> active_job_;
  std::uint64_t job_gen_ = 0;
  bool pool_stop_ = false;
  std::vector<std::thread> io_workers_;
};

} // namespace omlx::m5::dsv41
