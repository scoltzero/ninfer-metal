#include "omlx_m5/qwen4_ple.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace omlx::m5 {
namespace {

std::vector<std::int64_t> i64_vector(const ArtifactModel &artifact,
                                     const std::string &name, size_t length) {
  const auto &obj = artifact.object(name);
  if (obj.format != "direct_i64_v1" ||
      obj.shape != std::vector<uint64_t>{length})
    throw std::invalid_argument("invalid PLE integer metadata: " + name);
  std::vector<int64_t> result(length);
  auto bytes = artifact.plane_bytes(obj, artifact.plane(obj, "data"));
  std::memcpy(result.data(), bytes.data(), bytes.size());
  return result;
}

void read_at(int fd, std::uint64_t offset, std::span<std::byte> dest) {
  while (!dest.empty()) {
    const ssize_t n =
        ::pread(fd, dest.data(), dest.size(), static_cast<off_t>(offset));
    if (n < 0 && errno == EINTR)
      continue;
    if (n < 0)
      throw std::system_error(errno, std::generic_category(), "read PLE row");
    if (!n)
      throw std::runtime_error("truncated PLE row");
    dest = dest.subspan(n);
    offset += n;
  }
}

bool ple_mmap_disabled() noexcept {
  const char *env = std::getenv("OMLX_M5_PLE_DISABLE_MMAP");
  return env != nullptr && std::string_view(env) == "1";
}

} // namespace

PleNgramTable::PleNgramTable(const ArtifactModel &artifact,
                             const QwenModelConfig &c,
                             const std::string &layer_prefix)
    : heads_per_order_(c.heads_per_ngram), eos_(c.eos_token_id) {
  const std::string prefix = layer_prefix + ".ple.ple_embedding.";
  const uint64_t heads = uint64_t(c.ngram_size - 1) * heads_per_order_;
  if (!heads || !heads_per_order_ || c.eos_token_id < 0 ||
      c.ple_embed_dim <= 0 || c.ple_embed_dim % heads ||
      c.split_ngram_parts < 1)
    throw std::invalid_argument("invalid PLE dimensions or EOS token");
  width = c.ple_embed_dim / heads;
  multipliers_ =
      i64_vector(artifact, prefix + "layer_multipliers", c.ngram_size);
  offsets_ = i64_vector(artifact, prefix + "ngram_heads_offsets", heads);
  sizes_ = i64_vector(artifact, prefix + "ngram_heads_vocab_sizes", heads);
  const std::string table = prefix + "ngram_embedding.";
  const auto &scalar = artifact.object(table + "weight_scale");
  if (scalar.format != "direct_bf16_v1" ||
      scalar.shape != std::vector<uint64_t>{1})
    throw std::invalid_argument("invalid PLE weight_scale");
  uint16_t scale;
  std::memcpy(
      &scale,
      artifact.plane_bytes(scalar, artifact.plane(scalar, "data")).data(),
      sizeof(scale));
  weight_scale = std::bit_cast<float>(uint32_t(scale) << 16);
  uint64_t end = 0;
  for (int i = 0; i < c.split_ngram_parts; ++i) {
    const auto &obj = artifact.object(table + "shards." + std::to_string(i));
    const unsigned shard_bits = obj.format == "oq_affine_q4_g32_bf16_v1"   ? 4
                                : obj.format == "oq_affine_q8_g32_bf16_v1" ? 8
                                                                           : 0;
    if (!shard_bits || (bits && bits != shard_bits) ||
        obj.layout != "oq_rowsplit_k32_v1" || obj.shape.size() != 2 ||
        obj.shape[1] != width || obj.padded_k != width ||
        obj.shape[0] > INT64_MAX - end)
      throw std::invalid_argument("invalid PLE shard: " + obj.name);
    bits = shard_bits;
    const auto offset = [&](const char *plane) {
      return artifact.summary().payload_offset +
             artifact.plane(obj, plane).offset;
    };
    shards.push_back({obj.id, end, end + obj.shape[0],
                      offset(bits == 4 ? "base_code" : "code"), offset("scale"),
                      offset("bias")});
    end += obj.shape[0];
  }
  for (size_t h = 0; h < heads; ++h)
    if (offsets_[h] < 0 || sizes_[h] <= 0 || uint64_t(offsets_[h]) > end ||
        uint64_t(sizes_[h]) > end - uint64_t(offsets_[h]))
      throw std::invalid_argument(
          "PLE head addresses rows outside the embedding table");
  fd_ = artifact.duplicate_file_descriptor();

  // Map the minimal page-aligned file window covering all PLE shards with
  // read-only MAP_PRIVATE so SSD-offload mmap mode avoids synchronous ::pread()
  // syscall storms (falling back transparently to ::pread() if mmap fails).
  if (fd_ >= 0 && !shards.empty() && !ple_mmap_disabled()) {
    const uint64_t code_stride = uint64_t(width) * bits / 8;
    const uint64_t sb_stride = uint64_t(width / 32) * 2;
    uint64_t map_min = std::numeric_limits<uint64_t>::max();
    uint64_t map_max = 0;
    for (const auto &s : shards) {
      const uint64_t nrows = s.end_row - s.first_row;
      map_min = std::min({map_min, s.code_offset, s.scale_offset, s.bias_offset});
      map_max = std::max({map_max, s.code_offset + nrows * code_stride,
                          s.scale_offset + nrows * sb_stride,
                          s.bias_offset + nrows * sb_stride});
    }
    struct stat st {};
    if (::fstat(fd_, &st) == 0 && st.st_size >= 0 &&
        map_max <= static_cast<uint64_t>(st.st_size) && map_min < map_max) {
      const uint64_t page = static_cast<uint64_t>(::getpagesize());
      const uint64_t aligned_off = (map_min / page) * page;
      const uint64_t map_len = map_max - aligned_off;
      if (map_len > 0 &&
          map_len <= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        void *ptr = ::mmap(nullptr, static_cast<size_t>(map_len), PROT_READ,
                           MAP_PRIVATE, fd_, static_cast<off_t>(aligned_off));
        if (ptr != MAP_FAILED) {
          mmap_base_ = static_cast<const std::byte *>(ptr);
          mmap_file_offset_ = aligned_off;
          mmap_size_ = static_cast<size_t>(map_len);
          // Prevent kernel sequential read-ahead amplification on random 3-gram
          // probes; advise_rows() issues targeted MADV_WILLNEED per chunk.
          (void)::madvise(ptr, mmap_size_, MADV_RANDOM);
        }
      }
    }
  }
}

void PleNgramTable::advise_rows(std::span<const uint64_t> rows) const {
  // Schedule asynchronous page-in via madvise(MADV_WILLNEED) when mmap is
  // active, or F_RDADVISE on the fallback fd path.
  const auto page = static_cast<uint64_t>(::getpagesize());
  std::vector<uint64_t> pages;
  pages.reserve(rows.size() * 3);
  for (auto id : rows) {
    const auto s = std::ranges::upper_bound(shards, id, {}, &Shard::end_row);
    if (s == shards.end())
      throw std::out_of_range("PLE prefetch row outside shards");
    const auto local = id - s->first_row;
    const auto add = [&](uint64_t base, uint64_t stride) {
      const uint64_t pos = base + local * stride;
      pages.push_back(pos / page);
      if ((pos + stride - 1) / page != pos / page)
        pages.push_back((pos + stride - 1) / page);
    };
    add(s->code_offset, uint64_t(width) * bits / 8);
    add(s->scale_offset, width / 32 * 2);
    add(s->bias_offset, width / 32 * 2);
  }
  std::ranges::sort(pages);
  pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
  for (size_t i = 0; i < pages.size();) {
    size_t j = i + 1;
    while (j < pages.size() && pages[j] == pages[j - 1] + 1 &&
           (j - i) * page < (1U << 20))
      ++j;
    const uint64_t run_start = pages[i] * page;
    const uint64_t run_len = (j - i) * page;
    if (mmap_base_ != nullptr && run_start >= mmap_file_offset_ &&
        run_start < mmap_file_offset_ + mmap_size_) {
      const uint64_t rel = run_start - mmap_file_offset_;
      const size_t clamped =
          static_cast<size_t>(std::min<uint64_t>(run_len, mmap_size_ - rel));
      (void)::madvise(const_cast<std::byte *>(mmap_base_ + rel), clamped,
                      MADV_WILLNEED);
    } else {
      radvisory hint{static_cast<off_t>(run_start), static_cast<int>(run_len)};
      (void)::fcntl(fd_, F_RDADVISE, &hint);
    }
    i = j;
  }
}

PleNgramTable::~PleNgramTable() {
  if (mmap_base_ != nullptr)
    (void)::munmap(const_cast<std::byte *>(mmap_base_), mmap_size_);
  if (fd_ >= 0)
    ::close(fd_);
}

std::vector<uint64_t>
PleNgramTable::indices(std::span<const uint32_t> tokens,
                       std::vector<uint32_t> &history) const {
  const size_t context = multipliers_.size() - 1;
  if (history.empty())
    history.assign(context, eos_);
  if (history.size() != context)
    throw std::invalid_argument("invalid PLE history size");
  std::vector<uint64_t> out;
  out.reserve(tokens.size() * offsets_.size());
  for (uint32_t token : tokens) {
    // MLX int64 multiply/XOR wraps. The remainder for a negative hash is
    // Euclidean.
    uint64_t hash = uint64_t(token) * uint64_t(multipliers_.front());
    for (size_t n = 1; n <= context; ++n) {
      hash ^= uint64_t(history[context - n]) * uint64_t(multipliers_[n]);
      for (size_t head = (n - 1) * heads_per_order_;
           head < n * heads_per_order_; ++head) {
        const int64_t r = std::bit_cast<int64_t>(hash) % sizes_[head];
        out.push_back(offsets_[head] + (r < 0 ? r + sizes_[head] : r));
      }
    }
    if (token == eos_)
      std::ranges::fill(history, eos_);
    else {
      std::move(history.begin() + 1, history.end(), history.begin());
      history.back() = token;
    }
  }
  return out;
}

PleNgramTable::PackedRows
PleNgramTable::read_rows(std::span<const uint64_t> rows) const {
  const size_t code_bytes = width * bits / 8, groups = width / 32;
  const size_t sb_bytes = groups * 2;
  PackedRows out;
  out.codes.resize(rows.size() * code_bytes);
  out.scales.resize(rows.size() * groups);
  out.biases.resize(rows.size() * groups);
  const auto copy_or_pread = [&](uint64_t offset, std::span<std::byte> dest) {
    if (mmap_base_ != nullptr && offset >= mmap_file_offset_ &&
        offset - mmap_file_offset_ + dest.size() <= mmap_size_) {
      std::memcpy(dest.data(), mmap_base_ + (offset - mmap_file_offset_),
                  dest.size());
      return;
    }
    read_at(fd_, offset, dest);
  };
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto shard =
        std::ranges::upper_bound(shards, rows[i], {}, &Shard::end_row);
    if (shard == shards.end())
      throw std::out_of_range("PLE row outside shards");
    const uint64_t row = rows[i] - shard->first_row;
    copy_or_pread(shard->code_offset + row * code_bytes,
                  std::as_writable_bytes(
                      std::span(out.codes).subspan(i * code_bytes, code_bytes)));
    copy_or_pread(shard->scale_offset + row * sb_bytes,
                  std::as_writable_bytes(
                      std::span(out.scales).subspan(i * groups, groups)));
    copy_or_pread(shard->bias_offset + row * sb_bytes,
                  std::as_writable_bytes(
                      std::span(out.biases).subspan(i * groups, groups)));
  }
  rows_read_.fetch_add(rows.size(), std::memory_order_relaxed);
  return out;
}
} // namespace omlx::m5
