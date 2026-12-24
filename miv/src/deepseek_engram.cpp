#include "omlx_m5/deepseek_engram.h"

// [MODEL:DeepSeek-V4.1-Flash] Row-Interleaved Native FP8 / Q6 Engram SSD
// Offload Engine implementation.

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace omlx::m5::dsv41 {
namespace {

[[nodiscard]] bool engram_mmap_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_ENGRAM_DISABLE_MMAP");
  return env != nullptr && std::string_view(env) == "1";
}

[[nodiscard]] float decode_f8_e4m3fn(std::uint8_t code) noexcept {
  const float sign_v = (code & 0x80U) != 0U ? -1.0F : 1.0F;
  const std::uint32_t exp = (code >> 3U) & 0x0FU;
  const std::uint32_t mant = code & 0x07U;
  if (exp == 15U && mant == 7U) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  const float mag =
      (exp == 0U)
          ? std::ldexp(static_cast<float>(mant) / 8.0F, -6)
          : std::ldexp(1.0F + static_cast<float>(mant) / 8.0F,
                       static_cast<int>(exp) - 7);
  return std::copysign(mag, sign_v);
}

[[nodiscard]] float decode_e8m0(std::uint8_t code) {
  if (code == 0xFFU) {
    throw std::runtime_error("Engram E8M0 NaN scale encountered");
  }
  const std::uint32_t f32_bits =
      (code == 0U) ? 0x00400000U : (static_cast<std::uint32_t>(code) << 23U);
  return std::bit_cast<float>(f32_bits);
}

[[nodiscard]] float decode_bf16_bits(std::uint16_t bits) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

[[nodiscard]] std::uint16_t f32_to_bf16_bits(float v) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
    return static_cast<std::uint16_t>((bits >> 16U) | 0x0040U);
  }
  const std::uint32_t lsb = (bits >> 16U) & 1U;
  const std::uint32_t rounded = bits + 0x7FFFU + lsb;
  return static_cast<std::uint16_t>(rounded >> 16U);
}

void write_row_dequant(std::span<const std::uint8_t> row_src,
                       std::uint32_t head_dim, EngramRowFormat fmt,
                       std::span<float> dst_f32,
                       std::span<std::uint16_t> dst_bf16, bool write_bf16) {
  if (fmt == EngramRowFormat::fp8_e4m3_ue8m0_row_v1) {
    static const std::array<float, 256> kF8E4M3FnLut = []() {
      std::array<float, 256> lut{};
      for (std::uint32_t c = 0; c < 256U; ++c) {
        lut[c] = decode_f8_e4m3fn(static_cast<std::uint8_t>(c));
      }
      return lut;
    }();
    for (std::uint32_t base = 0, blk = 0; base < head_dim; base += 32U, ++blk) {
      const float sc = decode_e8m0(row_src[head_dim + blk]);
      const std::uint32_t end = std::min(base + 32U, head_dim);
      if (write_bf16) {
        for (std::uint32_t c = base; c < end; ++c) {
          const float val = kF8E4M3FnLut[row_src[c]] * sc;
          if (!std::isfinite(val)) {
            throw std::runtime_error("Engram FP8 dequant produced non-finite value");
          }
          dst_bf16[c] = f32_to_bf16_bits(val);
        }
      } else {
        for (std::uint32_t c = base; c < end; ++c) {
          const float val = kF8E4M3FnLut[row_src[c]] * sc;
          if (!std::isfinite(val)) {
            throw std::runtime_error("Engram FP8 dequant produced non-finite value");
          }
          dst_f32[c] = val;
        }
      }
    }
    return;
  }
  const std::size_t hi_off = head_dim / 2U;
  const std::size_t sb_off = hi_off + head_dim / 4U;
  for (std::uint32_t c = 0; c < head_dim; ++c) {
    const std::uint8_t b = row_src[c >> 1U];
    const std::uint8_t hi = row_src[hi_off + (c >> 2U)];
    const std::uint32_t code =
        ((b >> ((c & 1U) * 4U)) & 0x0FU) |
        (((hi >> ((c & 3U) * 2U)) & 0x03U) << 4U);
    std::uint32_t packed_sb = 0U;
    std::memcpy(&packed_sb, row_src.data() + sb_off + (c >> 6U) * 4U,
                sizeof(packed_sb));
    const float sc =
        decode_bf16_bits(static_cast<std::uint16_t>(packed_sb & 0xFFFFU));
    const float bi =
        decode_bf16_bits(static_cast<std::uint16_t>(packed_sb >> 16U));
    const float val = std::fma(sc, static_cast<float>(code), bi);
    if (!std::isfinite(val)) {
      throw std::runtime_error("Engram Q6 dequant produced non-finite value");
    }
    if (write_bf16) {
      dst_bf16[c] = f32_to_bf16_bits(val);
    } else {
      dst_f32[c] = val;
    }
  }
}

} // namespace

EngramResidency parse_engram_residency(std::string_view text) {
  std::string lower;
  lower.reserve(text.size());
  for (char ch : text) {
    lower.push_back(
        static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }
  if (lower == "mmap" || lower == "mmap_offload") {
    return EngramResidency::mmap_offload;
  }
  if (lower == "resident" || lower == "ram") {
    return EngramResidency::resident;
  }
  if (lower == "auto" || lower == "auto_select") {
    return EngramResidency::auto_select;
  }
  throw std::invalid_argument("unknown EngramResidency: " + std::string(text));
}

EngramResidency engram_residency_from_env(EngramResidency fallback) {
  const char *env = std::getenv("OMLX_M5_ENGRAM_RESIDENCY");
  if (env == nullptr || env[0] == '\0') {
    return fallback;
  }
  return parse_engram_residency(env);
}

std::uint64_t engram_row_bytes(std::uint32_t head_dim,
                               EngramRowFormat format) {
  if (head_dim == 0U) {
    throw std::invalid_argument("Engram head_dim must be positive");
  }
  if (format == EngramRowFormat::fp8_e4m3_ue8m0_row_v1) {
    if ((head_dim % 32U) != 0U) {
      throw std::invalid_argument(
          "engram_fp8_e4m3_ue8m0_row_v1 requires head_dim % 32 == 0");
    }
    return static_cast<std::uint64_t>(head_dim) + head_dim / 32ULL;
  }
  if ((head_dim % 64U) != 0U) {
    throw std::invalid_argument(
        "engram_affine_q6_g64_row_v1 requires head_dim % 64 == 0");
  }
  return static_cast<std::uint64_t>(head_dim) / 2ULL + head_dim / 4ULL +
         (static_cast<std::uint64_t>(head_dim) / 64ULL) * 4ULL;
}

std::shared_ptr<DeepSeekEngramTable> DeepSeekEngramTable::from_artifact(
    const ArtifactModel &artifact, std::string_view object_name,
    EngramResidency residency, std::uint64_t auto_resident_threshold_bytes) {
  const auto &obj = artifact.object(object_name);
  if (!is_engram_row_format(obj.format) ||
      obj.layout != "engram_row_interleaved_v1" || obj.shape.size() != 2 ||
      obj.shape[0] == 0 || obj.shape[1] == 0 || obj.padded_k != obj.shape[1]) {
    throw std::invalid_argument("invalid row-interleaved Engram object: " +
                                std::string(object_name));
  }
  if (obj.shape[1] > std::numeric_limits<std::uint32_t>::max()) {
    throw std::overflow_error("Engram head_dim overflows uint32");
  }
  const EngramRowFormat fmt =
      (obj.format == "engram_fp8_e4m3_ue8m0_row_v1")
          ? EngramRowFormat::fp8_e4m3_ue8m0_row_v1
          : EngramRowFormat::affine_q6_g64_row_v1;
  const std::uint32_t head_dim = static_cast<std::uint32_t>(obj.shape[1]);
  const std::uint64_t rb = engram_row_bytes(head_dim, fmt);
  const auto &data_plane = artifact.plane(obj, "data");
  if (data_plane.bytes != obj.shape[0] * rb) {
    throw std::invalid_argument("Engram data plane byte size mismatch: " +
                                std::string(object_name));
  }
  const std::uint64_t abs_off =
      artifact.summary().payload_offset + data_plane.offset;
  const int fd = artifact.duplicate_file_descriptor();
  if (fd < 0) {
    throw std::runtime_error("failed to duplicate artifact fd for Engram");
  }
  auto table = std::shared_ptr<DeepSeekEngramTable>(new DeepSeekEngramTable());
  table->init_storage(fd, abs_off, obj.shape[0], head_dim, fmt, residency,
                      auto_resident_threshold_bytes);
  return table;
}

std::shared_ptr<DeepSeekEngramTable> DeepSeekEngramTable::from_raw_file(
    const std::filesystem::path &path, std::uint64_t file_offset,
    std::uint64_t num_rows, std::uint32_t head_dim, EngramRowFormat format,
    EngramResidency residency, std::uint64_t auto_resident_threshold_bytes) {
  if (num_rows == 0ULL) {
    throw std::invalid_argument("Engram num_rows must be positive");
  }
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::system_error(errno, std::generic_category(),
                            "open Engram file: " + path.string());
  }
  auto table = std::shared_ptr<DeepSeekEngramTable>(new DeepSeekEngramTable());
  table->init_storage(fd, file_offset, num_rows, head_dim, format, residency,
                      auto_resident_threshold_bytes);
  return table;
}

void DeepSeekEngramTable::init_storage(
    int fd, std::uint64_t file_offset, std::uint64_t num_rows,
    std::uint32_t head_dim, EngramRowFormat format, EngramResidency residency,
    std::uint64_t auto_resident_threshold_bytes) {
  fd_ = fd;
  file_offset_ = file_offset;
  num_rows_ = num_rows;
  head_dim_ = head_dim;
  format_ = format;
  row_bytes_ = engram_row_bytes(head_dim, format);
  if (num_rows_ > std::numeric_limits<std::uint64_t>::max() / row_bytes_) {
    release_resources();
    throw std::overflow_error("Engram table byte size overflow");
  }
  const std::uint64_t total_bytes = num_rows_ * row_bytes_;

  struct stat st {};
  if (::fstat(fd_, &st) != 0 || st.st_size < 0 ||
      file_offset_ > static_cast<std::uint64_t>(st.st_size) ||
      total_bytes > static_cast<std::uint64_t>(st.st_size) - file_offset_) {
    release_resources();
    throw std::runtime_error("Engram backing file smaller than expected table");
  }

  if (residency == EngramResidency::auto_select) {
    effective_residency_ = (total_bytes <= auto_resident_threshold_bytes)
                               ? EngramResidency::resident
                               : EngramResidency::mmap_offload;
  } else {
    effective_residency_ = residency;
  }

  if (effective_residency_ == EngramResidency::resident) {
    resident_bytes_.resize(static_cast<std::size_t>(total_bytes));
    read_at(file_offset_, std::as_writable_bytes(std::span(resident_bytes_)));
    return;
  }

  // Disable APFS sequential readahead on random 264 B Engram pread calls so
  // cold lookups do not amplify I/O or inflate File-backed page cache.
  if (fd_ >= 0) {
    (void)::fcntl(fd_, F_RDAHEAD, 0);
  }

  if (!engram_mmap_disabled()) {
    const std::uint64_t page = static_cast<std::uint64_t>(::getpagesize());
    const std::uint64_t aligned_off = (file_offset_ / page) * page;
    const std::uint64_t end_off = file_offset_ + total_bytes;
    const std::uint64_t map_len = end_off - aligned_off;
    if (map_len > 0ULL &&
        map_len <= static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
      void *ptr = ::mmap(nullptr, static_cast<std::size_t>(map_len), PROT_READ,
                         MAP_PRIVATE, fd_, static_cast<off_t>(aligned_off));
      if (ptr != MAP_FAILED) {
        mmap_base_ = static_cast<const std::byte *>(ptr);
        mmap_file_offset_ = aligned_off;
        mmap_size_ = static_cast<std::size_t>(map_len);
        // Disable sequential OS readahead on random n-gram probes so every
        // cold row pays a single 16 KiB page fault rather than 128 KiB+ amplification.
        (void)::madvise(ptr, mmap_size_, MADV_RANDOM);
      }
    }
  }
}

void DeepSeekEngramTable::release_resources() noexcept {
  if (mmap_base_ != nullptr) {
    (void)::munmap(const_cast<std::byte *>(mmap_base_), mmap_size_);
    mmap_base_ = nullptr;
    mmap_size_ = 0;
    mmap_file_offset_ = 0;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

DeepSeekEngramTable::~DeepSeekEngramTable() { release_resources(); }

DeepSeekEngramTable::DeepSeekEngramTable(DeepSeekEngramTable &&other) noexcept
    : fd_(other.fd_), mmap_base_(other.mmap_base_),
      mmap_file_offset_(other.mmap_file_offset_), mmap_size_(other.mmap_size_),
      file_offset_(other.file_offset_), num_rows_(other.num_rows_),
      head_dim_(other.head_dim_), row_bytes_(other.row_bytes_),
      format_(other.format_), effective_residency_(other.effective_residency_),
      resident_bytes_(std::move(other.resident_bytes_)),
      rows_read_(other.rows_read_.load(std::memory_order_relaxed)),
      unique_rows_read_(other.unique_rows_read_.load(std::memory_order_relaxed)),
      pread_calls_(other.pread_calls_.load(std::memory_order_relaxed)),
      madvise_calls_(other.madvise_calls_.load(std::memory_order_relaxed)) {
  other.fd_ = -1;
  other.mmap_base_ = nullptr;
  other.mmap_file_offset_ = 0;
  other.mmap_size_ = 0;
}

DeepSeekEngramTable &
DeepSeekEngramTable::operator=(DeepSeekEngramTable &&other) noexcept {
  if (this == &other) {
    return *this;
  }
  release_resources();
  fd_ = other.fd_;
  mmap_base_ = other.mmap_base_;
  mmap_file_offset_ = other.mmap_file_offset_;
  mmap_size_ = other.mmap_size_;
  file_offset_ = other.file_offset_;
  num_rows_ = other.num_rows_;
  head_dim_ = other.head_dim_;
  row_bytes_ = other.row_bytes_;
  format_ = other.format_;
  effective_residency_ = other.effective_residency_;
  resident_bytes_ = std::move(other.resident_bytes_);
  rows_read_.store(other.rows_read_.load(std::memory_order_relaxed),
                   std::memory_order_relaxed);
  unique_rows_read_.store(
      other.unique_rows_read_.load(std::memory_order_relaxed),
      std::memory_order_relaxed);
  pread_calls_.store(other.pread_calls_.load(std::memory_order_relaxed),
                     std::memory_order_relaxed);
  madvise_calls_.store(other.madvise_calls_.load(std::memory_order_relaxed),
                       std::memory_order_relaxed);
  other.fd_ = -1;
  other.mmap_base_ = nullptr;
  other.mmap_file_offset_ = 0;
  other.mmap_size_ = 0;
  return *this;
}

void DeepSeekEngramTable::read_at(std::uint64_t abs_offset,
                                  std::span<std::byte> dest) const {
  while (!dest.empty()) {
    const ssize_t n =
        ::pread(fd_, dest.data(), dest.size(), static_cast<off_t>(abs_offset));
    pread_calls_.fetch_add(1, std::memory_order_relaxed);
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n < 0) {
      throw std::system_error(errno, std::generic_category(),
                              "pread Engram row");
    }
    if (n == 0) {
      throw std::runtime_error("truncated Engram row read");
    }
    dest = dest.subspan(static_cast<std::size_t>(n));
    abs_offset += static_cast<std::uint64_t>(n);
  }
}

void DeepSeekEngramTable::advise_rows(
    std::span<const std::int64_t> row_ids) const {
  if (!resident_bytes_.empty() || row_ids.empty()) {
    return;
  }
  const std::uint64_t page = static_cast<std::uint64_t>(::getpagesize());
  std::vector<std::uint64_t> pages;
  pages.reserve(row_ids.size() * 2U);
  for (const std::int64_t raw_id : row_ids) {
    if (raw_id < 0) {
      continue;
    }
    const std::uint64_t id = static_cast<std::uint64_t>(raw_id);
    if (id >= num_rows_) {
      throw std::out_of_range("Engram advise row_id out of range");
    }
    const std::uint64_t pos = file_offset_ + id * row_bytes_;
    const std::uint64_t first_pg = pos / page;
    const std::uint64_t last_pg = (pos + row_bytes_ - 1ULL) / page;
    for (std::uint64_t p = first_pg; p <= last_pg; ++p) {
      pages.push_back(p);
    }
  }
  if (pages.empty()) {
    return;
  }
  std::ranges::sort(pages);
  pages.erase(std::unique(pages.begin(), pages.end()), pages.end());

  for (std::size_t i = 0; i < pages.size();) {
    std::size_t j = i + 1;
    while (j < pages.size() && pages[j] == pages[j - 1] + 1 &&
           (j - i) * page < (1ULL << 20)) {
      ++j;
    }
    const std::uint64_t run_start = pages[i] * page;
    const std::uint64_t run_len = static_cast<std::uint64_t>(j - i) * page;
    if (mmap_base_ != nullptr && run_start >= mmap_file_offset_ &&
        run_start < mmap_file_offset_ + mmap_size_) {
      const std::uint64_t rel = run_start - mmap_file_offset_;
      const std::size_t clamped =
          static_cast<std::size_t>(std::min<std::uint64_t>(run_len, mmap_size_ - rel));
      (void)::madvise(const_cast<std::byte *>(mmap_base_ + rel), clamped,
                      MADV_WILLNEED);
    } else if (fd_ >= 0) {
      radvisory hint{static_cast<off_t>(run_start), static_cast<int>(run_len)};
      (void)::fcntl(fd_, F_RDADVISE, &hint);
    }
    madvise_calls_.fetch_add(1, std::memory_order_relaxed);
    i = j;
  }
}

std::vector<std::uint8_t> DeepSeekEngramTable::read_rows_packed(
    std::span<const std::int64_t> row_ids) const {
  std::vector<std::uint8_t> out(
      row_ids.size() * static_cast<std::size_t>(row_bytes_), 0U);
  for (std::size_t i = 0; i < row_ids.size(); ++i) {
    const std::int64_t raw_id = row_ids[i];
    if (raw_id < 0 || static_cast<std::uint64_t>(raw_id) >= num_rows_) {
      throw std::out_of_range("Engram row_id out of range");
    }
    const std::uint64_t id = static_cast<std::uint64_t>(raw_id);
    const std::size_t dst_off = i * static_cast<std::size_t>(row_bytes_);
    if (!resident_bytes_.empty()) {
      const std::size_t src_off = static_cast<std::size_t>(id * row_bytes_);
      std::memcpy(out.data() + dst_off, resident_bytes_.data() + src_off,
                  static_cast<std::size_t>(row_bytes_));
    } else {
      const std::uint64_t abs_off = file_offset_ + id * row_bytes_;
      if (mmap_base_ != nullptr && abs_off >= mmap_file_offset_ &&
          abs_off - mmap_file_offset_ + row_bytes_ <= mmap_size_) {
        std::memcpy(out.data() + dst_off,
                    mmap_base_ + (abs_off - mmap_file_offset_),
                    static_cast<std::size_t>(row_bytes_));
      } else {
        read_at(abs_off,
                std::as_writable_bytes(std::span<std::uint8_t>(
                    out.data() + dst_off, static_cast<std::size_t>(row_bytes_))));
      }
    }
  }
  rows_read_.fetch_add(row_ids.size(), std::memory_order_relaxed);
  return out;
}

void DeepSeekEngramTable::read_single_row_packed(std::int64_t row_id,
                                                 std::span<std::uint8_t> dst,
                                                 bool prefer_pread) const {
  if (row_id < 0 || static_cast<std::uint64_t>(row_id) >= num_rows_) {
    throw std::out_of_range("Engram single row_id out of range");
  }
  const std::size_t rb = static_cast<std::size_t>(row_bytes_);
  if (dst.size() < rb) {
    throw std::invalid_argument("Engram single row destination buffer too small");
  }
  const std::uint64_t id = static_cast<std::uint64_t>(row_id);
  if (!resident_bytes_.empty()) {
    std::memcpy(dst.data(),
                resident_bytes_.data() + static_cast<std::size_t>(id * row_bytes_),
                rb);
  } else {
    const std::uint64_t abs_off = file_offset_ + id * row_bytes_;
    if (prefer_pread && fd_ >= 0) {
      read_at(abs_off, std::as_writable_bytes(dst.first(rb)));
    } else if (mmap_base_ != nullptr && abs_off >= mmap_file_offset_ &&
               abs_off - mmap_file_offset_ + row_bytes_ <= mmap_size_) {
      std::memcpy(dst.data(), mmap_base_ + (abs_off - mmap_file_offset_), rb);
    } else {
      read_at(abs_off, std::as_writable_bytes(dst.first(rb)));
    }
  }
  rows_read_.fetch_add(1, std::memory_order_relaxed);
}

void DeepSeekEngramTable::read_sorted_rows_packed_range(
    std::span<const std::int64_t> row_ids, std::uint8_t *dst,
    bool coalesce_pages) const {
  const std::size_t n = row_ids.size();
  if (n == 0U) {
    return;
  }
  const std::size_t rb = static_cast<std::size_t>(row_bytes_);
  if (!resident_bytes_.empty()) {
    for (std::size_t i = 0; i < n; ++i) {
      const std::int64_t raw_id = row_ids[i];
      if (raw_id < 0 || static_cast<std::uint64_t>(raw_id) >= num_rows_) {
        throw std::out_of_range("Engram sorted range row_id out of range");
      }
      const std::uint64_t id = static_cast<std::uint64_t>(raw_id);
      std::memcpy(dst + i * rb,
                  resident_bytes_.data() + static_cast<std::size_t>(id * row_bytes_),
                  rb);
    }
    rows_read_.fetch_add(n, std::memory_order_relaxed);
    return;
  }

  constexpr std::uint64_t kCoalesceWindow = 16384ULL;
  alignas(64) std::byte page_buf[kCoalesceWindow];
  std::uint64_t local_preads = 0ULL;

  auto pread_exact = [&](std::uint64_t abs_off, std::byte *out,
                         std::size_t len) {
    std::size_t done = 0U;
    while (done < len) {
      const ssize_t r =
          ::pread(fd_, out + done, len - done, static_cast<off_t>(abs_off + done));
      ++local_preads;
      if (r < 0 && errno == EINTR) {
        continue;
      }
      if (r < 0) {
        throw std::system_error(errno, std::generic_category(),
                                "pread Engram sorted range");
      }
      if (r == 0) {
        throw std::runtime_error("truncated Engram sorted range read");
      }
      done += static_cast<std::size_t>(r);
    }
  };

  for (std::size_t i = 0; i < n;) {
    const std::int64_t raw_i = row_ids[i];
    if (raw_i < 0 || static_cast<std::uint64_t>(raw_i) >= num_rows_) {
      throw std::out_of_range("Engram sorted range row_id out of range");
    }
    const std::uint64_t off_i =
        file_offset_ + static_cast<std::uint64_t>(raw_i) * row_bytes_;

    if (coalesce_pages && fd_ >= 0 && rb <= kCoalesceWindow) {
      std::size_t j = i + 1U;
      std::uint64_t last_off = off_i;
      while (j < n) {
        const std::int64_t raw_j = row_ids[j];
        if (raw_j < 0 || static_cast<std::uint64_t>(raw_j) >= num_rows_) {
          throw std::out_of_range("Engram sorted range row_id out of range");
        }
        const std::uint64_t off_j =
            file_offset_ + static_cast<std::uint64_t>(raw_j) * row_bytes_;
        if (off_j < last_off || (off_j + rb - off_i) > kCoalesceWindow) {
          break;
        }
        last_off = off_j;
        ++j;
      }
      if (j > i + 1U) {
        const std::size_t span_bytes = static_cast<std::size_t>(last_off + rb - off_i);
        pread_exact(off_i, page_buf, span_bytes);
        for (std::size_t k = i; k < j; ++k) {
          const std::uint64_t off_k =
              file_offset_ + static_cast<std::uint64_t>(row_ids[k]) * row_bytes_;
          std::memcpy(dst + k * rb, page_buf + (off_k - off_i), rb);
        }
        i = j;
        continue;
      }
    }

    if (fd_ >= 0) {
      pread_exact(off_i, reinterpret_cast<std::byte *>(dst + i * rb), rb);
    } else if (mmap_base_ != nullptr && off_i >= mmap_file_offset_ &&
               off_i - mmap_file_offset_ + row_bytes_ <= mmap_size_) {
      std::memcpy(dst + i * rb, mmap_base_ + (off_i - mmap_file_offset_), rb);
    } else {
      throw std::runtime_error("Engram backing storage unavailable");
    }
    ++i;
  }

  if (local_preads > 0ULL) {
    pread_calls_.fetch_add(local_preads, std::memory_order_relaxed);
  }
  rows_read_.fetch_add(n, std::memory_order_relaxed);
}

std::vector<std::uint8_t> DeepSeekEngramTable::read_rows_packed_prefill(
    std::span<const std::int64_t> row_ids, std::size_t num_threads) const {
  if (row_ids.empty()) {
    return {};
  }
  std::vector<std::int64_t> unique_rows(row_ids.begin(), row_ids.end());
  for (const std::int64_t id : unique_rows) {
    if (id < 0 || static_cast<std::uint64_t>(id) >= num_rows_) {
      throw std::out_of_range("Engram prefill row_id out of range");
    }
  }
  std::ranges::sort(unique_rows);
  unique_rows.erase(std::unique(unique_rows.begin(), unique_rows.end()),
                    unique_rows.end());
  unique_rows_read_.fetch_add(unique_rows.size(), std::memory_order_relaxed);

  // If no duplicates or resident/tiny query, check if parallel SSD pread needed.
  advise_rows(unique_rows);

  const std::size_t u_count = unique_rows.size();
  const std::size_t rb = static_cast<std::size_t>(row_bytes_);
  std::vector<std::uint8_t> unique_buf(u_count * rb, 0U);

  if (!resident_bytes_.empty()) {
    for (std::size_t i = 0; i < u_count; ++i) {
      const std::size_t src_off =
          static_cast<std::size_t>(static_cast<std::uint64_t>(unique_rows[i]) * row_bytes_);
      std::memcpy(unique_buf.data() + i * rb, resident_bytes_.data() + src_off, rb);
    }
  } else if (num_threads > 1U && u_count >= 32U && fd_ >= 0) {
    // Issue concurrent ::pread across worker threads so NVMe queue depth scales
    // instead of serializing random mmap faults behind one VM fault lock.
    const std::size_t workers = std::min<std::size_t>(num_threads, u_count);
    std::vector<std::thread> pool;
    pool.reserve(workers);
    std::mutex err_mu;
    std::exception_ptr first_err = nullptr;
    for (std::size_t w = 0; w < workers; ++w) {
      const std::size_t begin = (u_count * w) / workers;
      const std::size_t end = (u_count * (w + 1U)) / workers;
      pool.emplace_back([&, begin, end]() {
        try {
          for (std::size_t i = begin; i < end; ++i) {
            const std::uint64_t abs_off =
                file_offset_ + static_cast<std::uint64_t>(unique_rows[i]) * row_bytes_;
            read_at(abs_off,
                    std::as_writable_bytes(
                        std::span<std::uint8_t>(unique_buf.data() + i * rb, rb)));
          }
        } catch (...) {
          std::lock_guard<std::mutex> lk(err_mu);
          if (!first_err) {
            first_err = std::current_exception();
          }
        }
      });
    }
    for (auto &t : pool) {
      t.join();
    }
    if (first_err) {
      std::rethrow_exception(first_err);
    }
  } else {
    for (std::size_t i = 0; i < u_count; ++i) {
      const std::uint64_t abs_off =
          file_offset_ + static_cast<std::uint64_t>(unique_rows[i]) * row_bytes_;
      if (mmap_base_ != nullptr && abs_off >= mmap_file_offset_ &&
          abs_off - mmap_file_offset_ + row_bytes_ <= mmap_size_) {
        std::memcpy(unique_buf.data() + i * rb,
                    mmap_base_ + (abs_off - mmap_file_offset_), rb);
      } else {
        read_at(abs_off,
                std::as_writable_bytes(
                    std::span<std::uint8_t>(unique_buf.data() + i * rb, rb)));
      }
    }
  }
  rows_read_.fetch_add(row_ids.size(), std::memory_order_relaxed);

  std::vector<std::uint8_t> out(row_ids.size() * rb);
  for (std::size_t i = 0; i < row_ids.size(); ++i) {
    const auto it = std::ranges::lower_bound(unique_rows, row_ids[i]);
    const std::size_t uid =
        static_cast<std::size_t>(it - unique_rows.begin());
    std::memcpy(out.data() + i * rb, unique_buf.data() + uid * rb, rb);
  }
  return out;
}

void DeepSeekEngramTable::dequant_packed_rows_f32(
    std::span<const std::uint8_t> packed, std::uint32_t num_rows,
    std::span<float> out) const {
  const std::size_t need_in =
      static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(row_bytes_);
  const std::size_t need_out =
      static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(head_dim_);
  if (packed.size() < need_in || out.size() < need_out) {
    throw std::invalid_argument("Engram dequant_f32 buffer too small");
  }
  const std::size_t rb = static_cast<std::size_t>(row_bytes_);
  for (std::uint32_t r = 0; r < num_rows; ++r) {
    write_row_dequant(packed.subspan(static_cast<std::size_t>(r) * rb, rb),
                      head_dim_, format_,
                      out.subspan(static_cast<std::size_t>(r) * head_dim_,
                                  head_dim_),
                      {}, false);
  }
}

void DeepSeekEngramTable::dequant_packed_rows_bf16(
    std::span<const std::uint8_t> packed, std::uint32_t num_rows,
    std::span<std::uint16_t> out_bf16) const {
  const std::size_t need_in =
      static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(row_bytes_);
  const std::size_t need_out =
      static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(head_dim_);
  if (packed.size() < need_in || out_bf16.size() < need_out) {
    throw std::invalid_argument("Engram dequant_bf16 buffer too small");
  }
  const std::size_t rb = static_cast<std::size_t>(row_bytes_);
  for (std::uint32_t r = 0; r < num_rows; ++r) {
    write_row_dequant(packed.subspan(static_cast<std::size_t>(r) * rb, rb),
                      head_dim_, format_, {},
                      out_bf16.subspan(static_cast<std::size_t>(r) * head_dim_,
                                       head_dim_),
                      true);
  }
}

struct DeepSeekEngramPrefetcher::LayerJob {
  const DeepSeekEngramTable *table = nullptr;
  const std::vector<std::int64_t> *row_ids = nullptr;
  std::uint8_t *packed_out = nullptr;
  std::uint16_t *bf16_out = nullptr;
  bool dequant_bf16 = false;
  std::size_t num_rows = 0;
  std::size_t row_bytes = 0;
  std::uint32_t head_dim = 0;
  std::atomic<std::size_t> next_row{0};
  std::atomic<std::size_t> done_rows{0};
  std::mutex err_mu;
  std::exception_ptr err = nullptr;
};

void DeepSeekEngramPrefetcher::execute_layer_job_rows(
    const std::shared_ptr<DeepSeekEngramPrefetcher::LayerJob> &job,
    std::mutex &pool_mu, std::condition_variable &job_done_cv) {
  std::array<std::uint8_t, 512> stack_row{};
  std::vector<std::uint8_t> heap_row;
  if (job->dequant_bf16 && job->row_bytes > stack_row.size()) {
    heap_row.resize(job->row_bytes);
  }
  const std::span<std::uint8_t> scratch_row =
      (job->row_bytes <= stack_row.size())
          ? std::span<std::uint8_t>(stack_row.data(), job->row_bytes)
          : std::span<std::uint8_t>(heap_row);

  for (;;) {
    const std::size_t idx =
        job->next_row.fetch_add(1, std::memory_order_relaxed);
    if (idx >= job->num_rows) {
      return;
    }
    try {
      if (!job->dequant_bf16) {
        job->table->read_single_row_packed(
            (*job->row_ids)[idx],
            std::span<std::uint8_t>(job->packed_out + idx * job->row_bytes,
                                    job->row_bytes),
            /*prefer_pread=*/true);
      } else {
        job->table->read_single_row_packed((*job->row_ids)[idx], scratch_row,
                                           /*prefer_pread=*/true);
        job->table->dequant_packed_rows_bf16(
            scratch_row, 1U,
            std::span<std::uint16_t>(job->bf16_out + idx * job->head_dim,
                                     job->head_dim));
      }
    } catch (...) {
      std::lock_guard<std::mutex> lk(job->err_mu);
      if (!job->err) {
        job->err = std::current_exception();
      }
    }
    if (job->done_rows.fetch_add(1, std::memory_order_acq_rel) + 1U ==
        job->num_rows) {
      std::lock_guard<std::mutex> lk(pool_mu);
      job_done_cv.notify_one();
    }
  }
}

DeepSeekEngramPrefetcher::DeepSeekEngramPrefetcher(
    std::vector<std::shared_ptr<const DeepSeekEngramTable>> layer_tables,
    std::size_t io_threads)
    : layer_tables_(std::move(layer_tables)),
      io_threads_(std::clamp<std::size_t>(io_threads, 1U, 32U)) {
  io_workers_.reserve(io_threads_);
  for (std::size_t i = 0; i < io_threads_; ++i) {
    io_workers_.emplace_back([this]() { io_worker_loop(); });
  }
  worker_ = std::thread([this]() { worker_loop(); });
}

DeepSeekEngramPrefetcher::~DeepSeekEngramPrefetcher() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
  {
    std::lock_guard<std::mutex> lk(pool_mu_);
    pool_stop_ = true;
  }
  pool_cv_.notify_all();
  for (auto &w : io_workers_) {
    if (w.joinable()) {
      w.join();
    }
  }
}

std::uint64_t DeepSeekEngramPrefetcher::enqueue_decode_step(
    std::vector<std::vector<std::int64_t>> layer_row_ids, bool dequant_bf16) {
  if (layer_row_ids.size() != layer_tables_.size()) {
    throw std::invalid_argument(
        "schedule_decode_step layer count must match layer_tables");
  }
  auto slot = std::make_shared<StepSlot>();
  slot->dequant_bf16 = dequant_bf16;
  slot->layer_row_ids = std::move(layer_row_ids);
  if (dequant_bf16) {
    slot->bf16_buffers.resize(layer_tables_.size());
  } else {
    slot->buffers.resize(layer_tables_.size());
  }
  slot->ready.assign(layer_tables_.size(), 0U);
  slot->taken.assign(layer_tables_.size(), 0U);
  slot->errors.resize(layer_tables_.size());

  std::uint64_t id = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    id = next_step_id_++;
    steps_.emplace(id, std::move(slot));
    queue_.push_back(id);
  }
  cv_.notify_all();
  return id;
}

std::uint64_t DeepSeekEngramPrefetcher::schedule_decode_step(
    std::vector<std::vector<std::int64_t>> layer_row_ids) {
  return enqueue_decode_step(std::move(layer_row_ids), false);
}

std::uint64_t DeepSeekEngramPrefetcher::schedule_decode_step_bf16(
    std::vector<std::vector<std::int64_t>> layer_row_ids) {
  return enqueue_decode_step(std::move(layer_row_ids), true);
}

void DeepSeekEngramPrefetcher::io_worker_loop() {
  std::uint64_t my_gen = 0;
  for (;;) {
    std::shared_ptr<LayerJob> job;
    {
      std::unique_lock<std::mutex> lk(pool_mu_);
      pool_cv_.wait(lk, [&]() {
        return pool_stop_ || (active_job_ != nullptr && job_gen_ != my_gen);
      });
      if (pool_stop_) {
        return;
      }
      my_gen = job_gen_;
      job = active_job_;
    }
    execute_layer_job_rows(job, pool_mu_, job_done_cv_);
  }
}

void DeepSeekEngramPrefetcher::worker_loop() {
  for (;;) {
    std::shared_ptr<StepSlot> slot;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
      if (stop_ && queue_.empty()) {
        return;
      }
      const std::uint64_t sid = queue_.front();
      queue_.pop_front();
      const auto it = steps_.find(sid);
      if (it == steps_.end()) {
        continue;
      }
      slot = it->second;
    }

    // Strict L1-first execution without madvise: dispatch L1 rows immediately
    // across parallel pread workers, signal L1 readiness right away, then run L14
    // in parallel while the GPU executes intermediate layers.
    for (std::size_t li = 0; li < layer_tables_.size(); ++li) {
      std::vector<std::uint8_t> packed_bytes;
      std::vector<std::uint16_t> bf16_vals;
      std::exception_ptr err = nullptr;
      try {
        const auto &tbl = layer_tables_[li];
        if (tbl == nullptr) {
          throw std::runtime_error("null Engram table in prefetcher");
        }
        const auto &rids = slot->layer_row_ids[li];
        const std::size_t n_rows = rids.size();
        const std::size_t rb = static_cast<std::size_t>(tbl->row_bytes());
        const std::uint32_t hd = tbl->head_dim();
        if (slot->dequant_bf16) {
          bf16_vals.resize(n_rows * hd);
        } else {
          packed_bytes.resize(n_rows * rb);
        }

        if (n_rows == 0U) {
          // Empty request; nothing to read.
        } else if (n_rows == 1U ||
                   tbl->effective_residency() == EngramResidency::resident) {
          if (!slot->dequant_bf16) {
            for (std::size_t i = 0; i < n_rows; ++i) {
              tbl->read_single_row_packed(
                  rids[i], std::span<std::uint8_t>(packed_bytes.data() + i * rb, rb),
                  /*prefer_pread=*/true);
            }
          } else {
            std::vector<std::uint8_t> tmp(rb);
            for (std::size_t i = 0; i < n_rows; ++i) {
              tbl->read_single_row_packed(rids[i], tmp, /*prefer_pread=*/true);
              tbl->dequant_packed_rows_bf16(
                  tmp, 1U,
                  std::span<std::uint16_t>(bf16_vals.data() + i * hd, hd));
            }
          }
        } else {
          auto job = std::make_shared<LayerJob>();
          job->table = tbl.get();
          job->row_ids = &rids;
          job->packed_out = slot->dequant_bf16 ? nullptr : packed_bytes.data();
          job->bf16_out = slot->dequant_bf16 ? bf16_vals.data() : nullptr;
          job->dequant_bf16 = slot->dequant_bf16;
          job->num_rows = n_rows;
          job->row_bytes = rb;
          job->head_dim = hd;
          {
            std::lock_guard<std::mutex> plk(pool_mu_);
            active_job_ = job;
            ++job_gen_;
          }
          pool_cv_.notify_all();
          execute_layer_job_rows(job, pool_mu_, job_done_cv_);
          {
            std::unique_lock<std::mutex> plk(pool_mu_);
            job_done_cv_.wait(plk, [&]() {
              return job->done_rows.load(std::memory_order_acquire) == n_rows;
            });
            active_job_.reset();
          }
          if (job->err) {
            err = job->err;
          }
        }
      } catch (...) {
        err = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot->dequant_bf16) {
          slot->bf16_buffers[li] = std::move(bf16_vals);
        } else {
          slot->buffers[li] = std::move(packed_bytes);
        }
        slot->errors[li] = err;
        slot->ready[li] = 1U;
      }
      cv_.notify_all();
    }
  }
}

std::shared_ptr<DeepSeekEngramPrefetcher::StepSlot>
DeepSeekEngramPrefetcher::wait_layer_slot(std::uint64_t step_id,
                                          std::size_t engram_layer_idx) {
  if (engram_layer_idx >= layer_tables_.size()) {
    throw std::out_of_range("take_layer_rows layer index out of range");
  }
  std::unique_lock<std::mutex> lk(mu_);
  const auto it = steps_.find(step_id);
  if (it == steps_.end()) {
    throw std::out_of_range("take_layer_rows unknown or expired step_id");
  }
  const auto slot = it->second;
  cv_.wait(lk, [&]() { return slot->ready[engram_layer_idx] != 0U; });
  if (slot->errors[engram_layer_idx]) {
    const auto err = slot->errors[engram_layer_idx];
    slot->taken[engram_layer_idx] = 1U;
    if (std::ranges::all_of(slot->taken, [](std::uint8_t t) { return t != 0U; })) {
      steps_.erase(step_id);
    }
    std::rethrow_exception(err);
  }
  if (slot->taken[engram_layer_idx] != 0U) {
    throw std::logic_error("take_layer_rows already consumed for layer");
  }
  return slot;
}

std::vector<std::uint8_t>
DeepSeekEngramPrefetcher::take_layer_rows(std::uint64_t step_id,
                                          std::size_t engram_layer_idx) {
  const auto slot = wait_layer_slot(step_id, engram_layer_idx);
  std::lock_guard<std::mutex> lk(mu_);
  if (slot->dequant_bf16) {
    throw std::logic_error(
        "take_layer_rows called on BF16-scheduled decode step");
  }
  std::vector<std::uint8_t> out = std::move(slot->buffers[engram_layer_idx]);
  slot->taken[engram_layer_idx] = 1U;
  if (std::ranges::all_of(slot->taken, [](std::uint8_t t) { return t != 0U; })) {
    steps_.erase(step_id);
  }
  return out;
}

std::vector<std::uint16_t>
DeepSeekEngramPrefetcher::take_layer_rows_bf16(std::uint64_t step_id,
                                               std::size_t engram_layer_idx) {
  const auto slot = wait_layer_slot(step_id, engram_layer_idx);
  std::lock_guard<std::mutex> lk(mu_);
  if (!slot->dequant_bf16) {
    throw std::logic_error(
        "take_layer_rows_bf16 called on packed-scheduled decode step");
  }
  std::vector<std::uint16_t> out =
      std::move(slot->bf16_buffers[engram_layer_idx]);
  slot->taken[engram_layer_idx] = 1U;
  if (std::ranges::all_of(slot->taken, [](std::uint8_t t) { return t != 0U; })) {
    steps_.erase(step_id);
  }
  return out;
}

} // namespace omlx::m5::dsv41
