#include "omlx_m5/qwen4_ple.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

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

bool ple_interleaved_use_mmap() noexcept {
  const char *env = std::getenv("OMLX_M5_PLE_INTERLEAVED_USE_MMAP");
  if (env == nullptr || env[0] == '\0')
    return false;
  const std::string_view v(env);
  return (v == "1" || v == "true" || v == "TRUE" || v == "on" || v == "ON");
}

std::uint64_t ple_row_cache_budget_mb() noexcept {
  const char *env = std::getenv("OMLX_M5_PLE_ROW_CACHE_MB");
  if (env == nullptr || env[0] == '\0')
    return 256ULL;
  char *end = nullptr;
  const unsigned long long val = std::strtoull(env, &end, 10);
  if (end == env || *end != '\0')
    return 256ULL;
  return static_cast<std::uint64_t>(std::min<unsigned long long>(val, 16384ULL));
}

std::uint64_t next_pow2_u64(std::uint64_t v) noexcept {
  if (v <= 1ULL)
    return 1ULL;
  return std::bit_ceil(v);
}

std::uint64_t floor_pow2_u64(std::uint64_t v) noexcept {
  if (v <= 1ULL)
    return v;
  return std::bit_floor(v);
}

const char *ple_format_tag(PleNgramTable::PleRowFormat fmt) noexcept {
  switch (fmt) {
  case PleNgramTable::PleRowFormat::RowInterleavedQ4:
    return "q4";
  case PleNgramTable::PleRowFormat::RowInterleavedQ6:
    return "q6";
  case PleNgramTable::PleRowFormat::RowInterleavedFp8:
    return "fp8";
  case PleNgramTable::PleRowFormat::Split3Q8:
    return "q8_split3";
  case PleNgramTable::PleRowFormat::Split3Q4:
    return "q4_split3";
  }
  return "unknown";
}

bool artifact_has_object(const ArtifactModel &art,
                         std::string_view name) noexcept {
  return std::any_of(art.objects().begin(), art.objects().end(),
                     [&](const ArtifactObject &o) { return o.name == name; });
}

} // namespace

PleNgramTable::PleNgramTable(const ArtifactModel &artifact,
                             const QwenModelConfig &c,
                             const std::string &layer_prefix,
                             const ArtifactModel *engram_artifact)
    : from_external_engram(engram_artifact != nullptr),
      heads_per_order_(c.heads_per_ngram), eos_(c.eos_token_id) {
  const std::string prefix = layer_prefix + ".ple.ple_embedding.";
  const uint64_t heads = uint64_t(c.ngram_size - 1) * heads_per_order_;
  if (!heads || !heads_per_order_ || c.eos_token_id < 0 ||
      c.ple_embed_dim <= 0 || c.ple_embed_dim % heads ||
      c.split_ngram_parts < 1)
    throw std::invalid_argument("invalid PLE dimensions or EOS token");
  width = c.ple_embed_dim / heads;
  if (width == 0 || (width % 32U) != 0)
    throw std::invalid_argument("PLE shard width must be positive and divisible by 32");
  const auto meta_src = [&](std::string_view name) -> const ArtifactModel & {
    return (engram_artifact != nullptr &&
            artifact_has_object(*engram_artifact, name))
               ? *engram_artifact
               : artifact;
  };
  const ArtifactModel &ple_src =
      (engram_artifact != nullptr) ? *engram_artifact : artifact;
  multipliers_ = i64_vector(meta_src(prefix + "layer_multipliers"),
                            prefix + "layer_multipliers", c.ngram_size);
  offsets_ = i64_vector(meta_src(prefix + "ngram_heads_offsets"),
                        prefix + "ngram_heads_offsets", heads);
  sizes_ = i64_vector(meta_src(prefix + "ngram_heads_vocab_sizes"),
                      prefix + "ngram_heads_vocab_sizes", heads);
  const std::string table = prefix + "ngram_embedding.";
  const std::string scale_name = table + "weight_scale";
  const auto &scale_art = meta_src(scale_name);
  const auto &scalar = scale_art.object(scale_name);
  if (scalar.format != "direct_bf16_v1" ||
      scalar.shape != std::vector<uint64_t>{1})
    throw std::invalid_argument("invalid PLE weight_scale");
  uint16_t scale;
  std::memcpy(
      &scale,
      scale_art.plane_bytes(scalar, scale_art.plane(scalar, "data")).data(),
      sizeof(scale));
  weight_scale = std::bit_cast<float>(uint32_t(scale) << 16);
  uint64_t end = 0;
  for (int i = 0; i < c.split_ngram_parts; ++i) {
    const auto &obj = ple_src.object(table + "shards." + std::to_string(i));
    if (obj.shape.size() != 2 || obj.shape[1] != width ||
        obj.padded_k != width || obj.shape[0] > INT64_MAX - end)
      throw std::invalid_argument("invalid PLE shard geometry: " + obj.name);
    PleRowFormat shard_fmt = PleRowFormat::Split3Q4;
    unsigned shard_bits = 0;
    uint64_t shard_rb = 0;
    if (obj.layout == "engram_row_interleaved_v1") {
      if (obj.format == "oq_affine_q4_g32_bf16_row_v1") {
        shard_fmt = PleRowFormat::RowInterleavedQ4;
        shard_bits = 4;
        shard_rb = uint64_t(width) / 2ULL + uint64_t(width / 32U) * 4ULL;
      } else if (obj.format == "oq_affine_q6_g32_bf16_row_v1") {
        shard_fmt = PleRowFormat::RowInterleavedQ6;
        shard_bits = 6;
        shard_rb = (uint64_t(width) * 3ULL) / 4ULL + uint64_t(width / 32U) * 4ULL;
      } else if (obj.format == "fp8_e4m3_ue8m0_g32_row_v1") {
        shard_fmt = PleRowFormat::RowInterleavedFp8;
        shard_bits = 8;
        shard_rb = uint64_t(width) + uint64_t(width / 32U);
      } else {
        throw std::invalid_argument("invalid row-interleaved PLE shard: " +
                                    obj.name);
      }
    } else if (obj.layout == "oq_rowsplit_k32_v1") {
      if (obj.format == "oq_affine_q4_g32_bf16_v1") {
        shard_fmt = PleRowFormat::Split3Q4;
        shard_bits = 4;
      } else if (obj.format == "oq_affine_q8_g32_bf16_v1") {
        shard_fmt = PleRowFormat::Split3Q8;
        shard_bits = 8;
      } else {
        throw std::invalid_argument("invalid split3 PLE shard: " + obj.name);
      }
      shard_rb = uint64_t(width) * shard_bits / 8ULL + uint64_t(width / 32U) * 4ULL;
    } else {
      throw std::invalid_argument("invalid PLE shard layout: " + obj.name);
    }
    if (!shards.empty() && row_format != shard_fmt)
      throw std::invalid_argument("mixed PLE shard formats in table: " +
                                  obj.name);
    row_format = shard_fmt;
    bits = shard_bits;
    row_bytes_value = shard_rb;
    const auto offset = [&](const char *plane) {
      return ple_src.summary().payload_offset +
             ple_src.plane(obj, plane).offset;
    };
    if (is_row_interleaved()) {
      shards.push_back({obj.id, end, end + obj.shape[0], offset("data"), 0ULL,
                        0ULL});
    } else {
      shards.push_back({obj.id, end, end + obj.shape[0],
                        offset(bits == 4 ? "base_code" : "code"),
                        offset("scale"), offset("bias")});
    }
    end += obj.shape[0];
  }
  for (size_t h = 0; h < heads; ++h)
    if (offsets_[h] < 0 || sizes_[h] <= 0 || uint64_t(offsets_[h]) > end ||
        uint64_t(sizes_[h]) > end - uint64_t(offsets_[h]))
      throw std::invalid_argument(
          "PLE head addresses rows outside the embedding table");
  fd_ = ple_src.duplicate_file_descriptor();

  // Map the minimal page-aligned file window covering all PLE shards with
  // read-only MAP_PRIVATE so SSD-offload mmap mode avoids synchronous ::pread()
  // syscall storms (falling back transparently to ::pread() if mmap fails).
  if (fd_ >= 0 && !shards.empty() && !ple_mmap_disabled()) {
    uint64_t map_min = std::numeric_limits<uint64_t>::max();
    uint64_t map_max = 0;
    if (is_row_interleaved()) {
      for (const auto &s : shards) {
        const uint64_t nrows = s.end_row - s.first_row;
        map_min = std::min(map_min, s.code_offset);
        map_max = std::max(map_max, s.code_offset + nrows * row_bytes_value);
      }
    } else {
      const uint64_t code_stride = uint64_t(width) * bits / 8;
      const uint64_t sb_stride = uint64_t(width / 32) * 2;
      for (const auto &s : shards) {
        const uint64_t nrows = s.end_row - s.first_row;
        map_min = std::min({map_min, s.code_offset, s.scale_offset, s.bias_offset});
        map_max = std::max({map_max, s.code_offset + nrows * code_stride,
                            s.scale_offset + nrows * sb_stride,
                            s.bias_offset + nrows * sb_stride});
      }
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
  const bool interleaved = is_row_interleaved();
  pages.reserve(rows.size() * (interleaved ? 1U : 3U));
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
    if (interleaved) {
      add(s->code_offset, row_bytes_value);
    } else {
      add(s->code_offset, uint64_t(width) * bits / 8);
      add(s->scale_offset, width / 32 * 2);
      add(s->bias_offset, width / 32 * 2);
    }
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

struct PleNgramTable::RowCache {
  static constexpr std::size_t kWays = 4U;
  static constexpr std::size_t kStripes = 1024U;
  static constexpr std::uint64_t kEmptyTag =
      std::numeric_limits<std::uint64_t>::max();
  static constexpr std::uint64_t kMaxCacheRows = 2097152ULL; // 1 << 21

  struct alignas(64) StripeLock {
    std::mutex mu;
  };

  std::size_t row_bytes = 0;
  std::size_t num_sets = 0;
  std::size_t set_mask = 0;
  std::uint64_t capacity_rows = 0;
  std::uint64_t total_bytes = 0;
  std::array<StripeLock, kStripes> locks;
  std::vector<std::uint64_t> tags;
  std::vector<std::uint8_t> victims;
  std::vector<std::byte> payload;

  RowCache(std::size_t rb, std::size_t sets)
      : row_bytes(rb),
        num_sets(sets),
        set_mask(sets - 1U),
        capacity_rows(static_cast<std::uint64_t>(sets) * kWays),
        tags(sets * kWays, kEmptyTag),
        victims(sets, 0U),
        payload(sets * kWays * rb) {
    total_bytes = static_cast<std::uint64_t>(tags.size()) * sizeof(std::uint64_t) +
                  static_cast<std::uint64_t>(victims.size()) +
                  static_cast<std::uint64_t>(payload.size());
  }

  [[nodiscard]] std::size_t set_index(std::uint64_t row_id) const noexcept {
    std::uint64_t h = row_id * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 33U;
    return static_cast<std::size_t>(h) & set_mask;
  }

  [[nodiscard]] bool lookup_copy(std::uint64_t row_id, std::byte *dst) {
    const std::size_t s = set_index(row_id);
    std::lock_guard<std::mutex> guard(locks[s & (kStripes - 1U)].mu);
    const std::size_t base = s * kWays;
    for (std::size_t w = 0; w < kWays; ++w) {
      if (tags[base + w] == row_id) {
        std::memcpy(dst, payload.data() + (base + w) * row_bytes, row_bytes);
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] bool contains(std::uint64_t row_id) {
    const std::size_t s = set_index(row_id);
    std::lock_guard<std::mutex> guard(locks[s & (kStripes - 1U)].mu);
    const std::size_t base = s * kWays;
    for (std::size_t w = 0; w < kWays; ++w) {
      if (tags[base + w] == row_id)
        return true;
    }
    return false;
  }

  void insert(std::uint64_t row_id, const std::byte *src) {
    const std::size_t s = set_index(row_id);
    std::lock_guard<std::mutex> guard(locks[s & (kStripes - 1U)].mu);
    const std::size_t base = s * kWays;
    std::size_t victim = kWays;
    for (std::size_t w = 0; w < kWays; ++w) {
      if (tags[base + w] == row_id) {
        victim = w;
        break;
      }
      if (tags[base + w] == kEmptyTag && victim == kWays) {
        victim = w;
      }
    }
    if (victim == kWays) {
      victim = victims[s] & (kWays - 1U);
      victims[s] = static_cast<std::uint8_t>((victim + 1U) & (kWays - 1U));
    }
    tags[base + victim] = row_id;
    std::memcpy(payload.data() + (base + victim) * row_bytes, src, row_bytes);
  }
};

PleNgramTable::RowCache *PleNgramTable::ensure_row_cache() const {
  if (!is_row_interleaved() || ple_interleaved_use_mmap() || shards.empty() ||
      row_bytes_value == 0U || fd_ < 0) {
    return nullptr;
  }
  std::call_once(row_cache_once_, [this]() {
    const std::uint64_t budget_mb = ple_row_cache_budget_mb();
    if (budget_mb == 0ULL)
      return;
    const std::uint64_t total_table_rows = shards.back().end_row;
    if (total_table_rows == 0ULL)
      return;
    const std::uint64_t entry_bytes =
        row_bytes_value + static_cast<std::uint64_t>(sizeof(std::uint64_t));
    std::uint64_t max_rows = (budget_mb << 20U) / entry_bytes;
    max_rows = std::min(max_rows, RowCache::kMaxCacheRows);
    const std::uint64_t table_cap =
        next_pow2_u64(std::max<std::uint64_t>(4ULL, total_table_rows));
    max_rows = std::min(max_rows, table_cap);
    if (max_rows < RowCache::kWays)
      return;
    const std::uint64_t num_sets = floor_pow2_u64(max_rows / RowCache::kWays);
    if (num_sets == 0ULL)
      return;
    row_cache_ = std::make_unique<RowCache>(
        static_cast<std::size_t>(row_bytes_value),
        static_cast<std::size_t>(num_sets));
    row_cache_ptr_.store(row_cache_.get(), std::memory_order_release);
    if (total_table_rows >= 65536ULL) {
      std::fprintf(
          stderr,
          "miv ple_row_cache: fmt=%s row_bytes=%llu capacity_rows=%llu "
          "cache_mib=%.1f readers=32\n",
          ple_format_tag(row_format),
          static_cast<unsigned long long>(row_bytes_value),
          static_cast<unsigned long long>(row_cache_->capacity_rows),
          static_cast<double>(row_cache_->total_bytes) / (1024.0 * 1024.0));
    }
  });
  return row_cache_.get();
}

std::uint64_t PleNgramTable::cache_capacity_rows() const noexcept {
  const RowCache *c = row_cache_ptr_.load(std::memory_order_acquire);
  return c ? c->capacity_rows : 0ULL;
}

std::uint64_t PleNgramTable::cache_bytes() const noexcept {
  const RowCache *c = row_cache_ptr_.load(std::memory_order_acquire);
  return c ? c->total_bytes : 0ULL;
}

void PleNgramTable::prefault_rows(std::span<const std::uint64_t> rows) const {
  if (rows.empty())
    return;
  if (is_row_interleaved() && !ple_interleaved_use_mmap() && fd_ >= 0) {
    RowCache *cache = ensure_row_cache();
    if (cache == nullptr)
      return;
    const size_t rb = static_cast<size_t>(row_bytes_value);
    std::vector<uint64_t> uniq(rows.begin(), rows.end());
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    struct MissItem {
      uint64_t offset;
      uint64_t row_id;
    };
    std::vector<MissItem> misses;
    misses.reserve(uniq.size());
    for (uint64_t rid : uniq) {
      const auto s = std::ranges::upper_bound(shards, rid, {}, &Shard::end_row);
      if (s == shards.end())
        continue;
      if (!cache->contains(rid)) {
        const uint64_t local = rid - s->first_row;
        misses.push_back({s->code_offset + local * rb, rid});
      }
    }
    if (misses.empty())
      return;
    std::sort(misses.begin(), misses.end(),
              [](const MissItem &a, const MissItem &b) {
                return a.offset < b.offset;
              });
#if defined(__APPLE__)
    if (misses.size() >= 4U) {
      constexpr size_t kMinChunk = 2U;
      constexpr size_t kMaxWorkers = 32U;
      const size_t workers = std::min<size_t>(
          kMaxWorkers, (misses.size() + kMinChunk - 1U) / kMinChunk);
      const size_t chunk = (misses.size() + workers - 1U) / workers;
      struct PrefCtx {
        int fd;
        size_t rb;
        RowCache *cache;
        const MissItem *misses;
        size_t n;
        size_t chunk;
      } ctx{fd_, rb, cache, misses.data(), misses.size(), chunk};
      dispatch_apply_f(
          workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx,
          [](void *raw, size_t w) {
            auto *c = static_cast<PrefCtx *>(raw);
            const size_t begin = w * c->chunk;
            if (begin >= c->n)
              return;
            const size_t end = std::min(c->n, begin + c->chunk);
            std::vector<std::byte> tmp(c->rb);
            for (size_t idx = begin; idx < end; ++idx) {
              try {
                read_at(c->fd, c->misses[idx].offset, tmp);
                c->cache->insert(c->misses[idx].row_id, tmp.data());
              } catch (...) {
              }
            }
          });
      cache_misses_.fetch_add(misses.size(), std::memory_order_relaxed);
      disk_bytes_read_.fetch_add(misses.size() * rb, std::memory_order_relaxed);
      return;
    }
#endif
    std::vector<std::byte> tmp(rb);
    for (const auto &m : misses) {
      read_at(fd_, m.offset, tmp);
      cache->insert(m.row_id, tmp.data());
    }
    cache_misses_.fetch_add(misses.size(), std::memory_order_relaxed);
    disk_bytes_read_.fetch_add(misses.size() * rb, std::memory_order_relaxed);
    return;
  }
  if (mmap_base_ == nullptr || mmap_size_ == 0U) {
    advise_rows(rows);
    return;
  }
  const auto page = static_cast<uint64_t>(::getpagesize());
  std::vector<uint64_t> pages;
  const bool interleaved = is_row_interleaved();
  pages.reserve(rows.size() * (interleaved ? 1U : 3U));
  for (auto id : rows) {
    const auto s = std::ranges::upper_bound(shards, id, {}, &Shard::end_row);
    if (s == shards.end())
      continue;
    const auto local = id - s->first_row;
    const auto add = [&](uint64_t base, uint64_t stride) {
      if (stride == 0U)
        return;
      const uint64_t pos = base + local * stride;
      pages.push_back(pos / page);
      if ((pos + stride - 1U) / page != pos / page)
        pages.push_back((pos + stride - 1U) / page);
    };
    if (interleaved) {
      add(s->code_offset, row_bytes_value);
    } else {
      add(s->code_offset, uint64_t(width) * bits / 8U);
      add(s->scale_offset, width / 32U * 2U);
      add(s->bias_offset, width / 32U * 2U);
    }
  }
  std::ranges::sort(pages);
  pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
  if (pages.empty())
    return;
#if defined(__APPLE__)
  // [MODEL:Qwen4-35B-A3B] Stage 7B (WI-S4): parallel GCD page-faulting avoids
  // serial single-thread madvise syscall storms for large mmap PLE chunks.
  if (pages.size() >= 64U) {
    constexpr size_t kMinPagesPerWorker = 16U;
    constexpr size_t kMaxWorkers = 16U;
    const size_t workers = std::min<size_t>(
        kMaxWorkers, (pages.size() + kMinPagesPerWorker - 1U) / kMinPagesPerWorker);
    const size_t chunk = (pages.size() + workers - 1U) / workers;
    struct PrefaultCtx {
      const std::byte *base;
      uint64_t map_off;
      size_t map_sz;
      uint64_t page;
      const uint64_t *pages;
      size_t n_pages;
      size_t chunk;
    } ctx{mmap_base_, mmap_file_offset_, mmap_size_, page,
          pages.data(), pages.size(), chunk};
    dispatch_apply_f(
        workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx,
        [](void *raw, size_t w) {
          auto *c = static_cast<PrefaultCtx *>(raw);
          const size_t begin = w * c->chunk;
          if (begin >= c->n_pages)
            return;
          const size_t end = std::min(c->n_pages, begin + c->chunk);
          volatile std::uint8_t sink = 0U;
          for (size_t idx = begin; idx < end; ++idx) {
            const uint64_t file_off = c->pages[idx] * c->page;
            if (file_off >= c->map_off && file_off < c->map_off + c->map_sz) {
              sink ^= std::to_integer<std::uint8_t>(
                  c->base[file_off - c->map_off]);
            }
          }
          static_cast<void>(sink);
        });
    return;
  }
#endif
  advise_rows(rows);
  volatile std::uint8_t sink = 0U;
  for (uint64_t p_idx : pages) {
    const uint64_t file_off = p_idx * page;
    if (file_off >= mmap_file_offset_ &&
        file_off < mmap_file_offset_ + mmap_size_) {
      sink ^= std::to_integer<std::uint8_t>(
          mmap_base_[file_off - mmap_file_offset_]);
    }
  }
  static_cast<void>(sink);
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

std::vector<uint64_t> PleNgramTable::tree_indices(
    std::span<const uint32_t> tokens, std::span<const uint16_t> parents,
    std::span<const uint32_t> prior_history) const {
  if (tokens.size() != parents.size()) {
    throw std::invalid_argument("PLE tree_indices tokens/parents size mismatch");
  }
  const size_t context = multipliers_.size() - 1;
  const size_t prior_n = prior_history.size();
  std::vector<uint64_t> out;
  out.reserve(tokens.size() * offsets_.size());
  for (size_t tok = 0; tok < tokens.size(); ++tok) {
    uint64_t hash = uint64_t(tokens[tok]) * uint64_t(multipliers_.front());
    bool at_eos = false;
    size_t cur = tok;
    size_t hist_lag = 0;
    for (size_t lag = 1; lag <= context; ++lag) {
      uint32_t tk;
      if (cur > 0) {
        const size_t par = size_t(parents[cur]);
        cur = (par < tokens.size()) ? par : 0;
        tk = !at_eos ? tokens[cur] : eos_;
      } else {
        ++hist_lag;
        tk = (hist_lag <= prior_n && !at_eos)
                 ? prior_history[prior_n - hist_lag]
                 : eos_;
      }
      if (tk == eos_) {
        at_eos = true;
      }
      hash ^= uint64_t(tk) * uint64_t(multipliers_[lag]);
      for (size_t head = (lag - 1) * heads_per_order_;
           head < lag * heads_per_order_; ++head) {
        const int64_t r = std::bit_cast<int64_t>(hash) % sizes_[head];
        out.push_back(offsets_[head] + (r < 0 ? r + sizes_[head] : r));
      }
    }
  }
  return out;
}

PleNgramTable::PackedRows
PleNgramTable::read_rows(std::span<const uint64_t> rows) const {
  if (is_row_interleaved()) {
    throw std::logic_error(
        "read_rows() not supported on row-interleaved PLE; use "
        "read_rows_interleaved_into()");
  }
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

void PleNgramTable::read_rows_interleaved_into(
    std::span<const std::uint64_t> rows, std::span<std::byte> dest,
    bool skip_advise) const {
  if (!is_row_interleaved()) {
    throw std::logic_error(
        "read_rows_interleaved_into() requires engram_row_interleaved_v1");
  }
  const size_t rb = static_cast<size_t>(row_bytes_value);
  if (rows.empty())
    return;
  if (dest.size() < rows.size() * rb) {
    throw std::invalid_argument(
        "row-interleaved PLE destination span too small");
  }
  const bool use_mmap = (mmap_base_ != nullptr) && ple_interleaved_use_mmap();
  RowCache *cache = use_mmap ? nullptr : ensure_row_cache();

  struct RowReq {
    uint64_t offset;
    uint64_t row_id;
    size_t out_idx;
  };
  if (cache != nullptr && fd_ >= 0) {
    std::vector<RowReq> reqs;
    reqs.reserve(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
      const auto shard =
          std::ranges::upper_bound(shards, rows[i], {}, &Shard::end_row);
      if (shard == shards.end())
        throw std::out_of_range("PLE row outside shards");
      const uint64_t local = rows[i] - shard->first_row;
      reqs.push_back({shard->code_offset + local * rb, rows[i], i});
    }

    std::vector<RowReq> misses;
    std::uint64_t hits = 0;
#if defined(__APPLE__)
    if (reqs.size() >= 64U) {
      constexpr size_t kMinChunk = 32U;
      constexpr size_t kMaxLookupWorkers = 16U;
      const size_t workers = std::min<size_t>(
          kMaxLookupWorkers, (reqs.size() + kMinChunk - 1U) / kMinChunk);
      const size_t chunk = (reqs.size() + workers - 1U) / workers;
      std::vector<std::vector<RowReq>> worker_misses(workers);
      std::vector<std::uint64_t> worker_hits(workers, 0ULL);
      struct LookupCtx {
        RowCache *cache;
        size_t rb;
        std::byte *dst_base;
        const RowReq *reqs;
        size_t n;
        size_t chunk;
        std::vector<RowReq> *worker_misses;
        std::uint64_t *worker_hits;
      } lctx{cache, rb, dest.data(), reqs.data(), reqs.size(), chunk,
             worker_misses.data(), worker_hits.data()};
      dispatch_apply_f(
          workers, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
          &lctx, [](void *raw, size_t w) {
            auto *c = static_cast<LookupCtx *>(raw);
            const size_t begin = w * c->chunk;
            if (begin >= c->n)
              return;
            const size_t end = std::min(c->n, begin + c->chunk);
            auto &ml = c->worker_misses[w];
            std::uint64_t lh = 0;
            for (size_t idx = begin; idx < end; ++idx) {
              const auto &r = c->reqs[idx];
              if (c->cache->lookup_copy(r.row_id,
                                        c->dst_base + r.out_idx * c->rb)) {
                ++lh;
              } else {
                ml.push_back(r);
              }
            }
            c->worker_hits[w] = lh;
          });
      size_t total_miss = 0;
      for (size_t w = 0; w < workers; ++w) {
        hits += worker_hits[w];
        total_miss += worker_misses[w].size();
      }
      misses.reserve(total_miss);
      for (size_t w = 0; w < workers; ++w) {
        misses.insert(misses.end(), worker_misses[w].begin(),
                      worker_misses[w].end());
      }
    } else
#endif
    {
      misses.reserve(reqs.size());
      for (const auto &r : reqs) {
        if (cache->lookup_copy(r.row_id, dest.data() + r.out_idx * rb)) {
          ++hits;
        } else {
          misses.push_back(r);
        }
      }
    }

    if (misses.empty()) {
      rows_read_.fetch_add(rows.size(), std::memory_order_relaxed);
      cache_hits_.fetch_add(hits, std::memory_order_relaxed);
      return;
    }

    std::sort(misses.begin(), misses.end(),
              [](const RowReq &a, const RowReq &b) {
                return (a.offset < b.offset) ||
                       (a.offset == b.offset && a.out_idx < b.out_idx);
              });
    struct UniqueMiss {
      uint64_t offset;
      uint64_t row_id;
      size_t first_out;
      size_t dup_begin;
      size_t dup_count;
    };
    std::vector<UniqueMiss> groups;
    std::vector<size_t> dup_outs;
    groups.reserve(misses.size());
    for (size_t i = 0; i < misses.size();) {
      size_t j = i + 1;
      while (j < misses.size() && misses[j].offset == misses[i].offset)
        ++j;
      const size_t dup_begin = dup_outs.size();
      for (size_t k = i + 1; k < j; ++k)
        dup_outs.push_back(misses[k].out_idx);
      groups.push_back({misses[i].offset, misses[i].row_id, misses[i].out_idx,
                        dup_begin, dup_outs.size() - dup_begin});
      i = j;
    }

    const auto fetch_miss = [&](const UniqueMiss &g) {
      std::byte *dst = dest.data() + g.first_out * rb;
      read_at(fd_, g.offset, std::span<std::byte>(dst, rb));
      cache->insert(g.row_id, dst);
      for (size_t k = 0; k < g.dup_count; ++k) {
        std::memcpy(dest.data() + dup_outs[g.dup_begin + k] * rb, dst, rb);
      }
    };

#if defined(__APPLE__)
    if (groups.size() >= 4U) {
      constexpr size_t kMinChunk = 2U;
      constexpr size_t kMaxWorkers = 32U;
      const size_t workers = std::min<size_t>(
          kMaxWorkers, (groups.size() + kMinChunk - 1U) / kMinChunk);
      const size_t chunk = (groups.size() + workers - 1U) / workers;
      std::vector<std::exception_ptr> errors(workers);
      struct ApplyCtx {
        const decltype(fetch_miss) *fn;
        const UniqueMiss *groups;
        size_t n_groups;
        size_t chunk;
        std::exception_ptr *errors;
      } ctx{&fetch_miss, groups.data(), groups.size(), chunk, errors.data()};
      dispatch_apply_f(
          workers, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
          &ctx, [](void *raw, size_t w) {
            auto *c = static_cast<ApplyCtx *>(raw);
            const size_t begin = w * c->chunk;
            if (begin >= c->n_groups)
              return;
            const size_t end = std::min(c->n_groups, begin + c->chunk);
            try {
              for (size_t idx = begin; idx < end; ++idx) {
                (*c->fn)(c->groups[idx]);
              }
            } catch (...) {
              c->errors[w] = std::current_exception();
            }
          });
      for (const auto &err : errors) {
        if (err)
          std::rethrow_exception(err);
      }
    } else
#endif
    {
      for (const auto &g : groups)
        fetch_miss(g);
    }

    rows_read_.fetch_add(rows.size(), std::memory_order_relaxed);
    cache_hits_.fetch_add(hits, std::memory_order_relaxed);
    cache_misses_.fetch_add(groups.size(), std::memory_order_relaxed);
    disk_bytes_read_.fetch_add(groups.size() * rb, std::memory_order_relaxed);
    return;
  }

  // Fallback path: explicit USE_MMAP=1 or OMLX_M5_PLE_ROW_CACHE_MB=0.
  if (rows.size() >= 16U && !(skip_advise && use_mmap)) {
    advise_rows(rows);
  }
  std::vector<RowReq> reqs;
  reqs.reserve(rows.size());
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto shard =
        std::ranges::upper_bound(shards, rows[i], {}, &Shard::end_row);
    if (shard == shards.end())
      throw std::out_of_range("PLE row outside shards");
    const uint64_t local = rows[i] - shard->first_row;
    reqs.push_back({shard->code_offset + local * rb, rows[i], i});
  }
  std::sort(reqs.begin(), reqs.end(), [](const RowReq &a, const RowReq &b) {
    return (a.offset < b.offset) ||
           (a.offset == b.offset && a.out_idx < b.out_idx);
  });
  struct UniqueGroup {
    uint64_t offset;
    size_t first_out;
    size_t dup_begin;
    size_t dup_count;
  };
  std::vector<UniqueGroup> groups;
  std::vector<size_t> dup_outs;
  groups.reserve(reqs.size());
  for (size_t i = 0; i < reqs.size();) {
    size_t j = i + 1;
    while (j < reqs.size() && reqs[j].offset == reqs[i].offset)
      ++j;
    const size_t dup_begin = dup_outs.size();
    for (size_t k = i + 1; k < j; ++k)
      dup_outs.push_back(reqs[k].out_idx);
    groups.push_back(
        {reqs[i].offset, reqs[i].out_idx, dup_begin, dup_outs.size() - dup_begin});
    i = j;
  }

  std::atomic<std::uint64_t> pread_groups{0};
  const auto fetch_group = [&](const UniqueGroup &g) {
    std::byte *dst = dest.data() + g.first_out * rb;
    if (use_mmap && g.offset >= mmap_file_offset_ &&
        g.offset - mmap_file_offset_ + rb <= mmap_size_) {
      std::memcpy(dst, mmap_base_ + (g.offset - mmap_file_offset_), rb);
    } else if (fd_ >= 0) {
      read_at(fd_, g.offset, std::span<std::byte>(dst, rb));
      pread_groups.fetch_add(1ULL, std::memory_order_relaxed);
    } else if (mmap_base_ != nullptr && g.offset >= mmap_file_offset_ &&
               g.offset - mmap_file_offset_ + rb <= mmap_size_) {
      std::memcpy(dst, mmap_base_ + (g.offset - mmap_file_offset_), rb);
    } else {
      throw std::runtime_error("PLE file descriptor and mmap both unavailable");
    }
    for (size_t k = 0; k < g.dup_count; ++k) {
      std::memcpy(dest.data() + dup_outs[g.dup_begin + k] * rb, dst, rb);
    }
  };

#if defined(__APPLE__)
  if (groups.size() >= 16U) {
    constexpr size_t kMinChunk = 2U;
    constexpr size_t kMaxWorkers = 32U;
    const size_t workers = std::min<size_t>(
        kMaxWorkers, (groups.size() + kMinChunk - 1U) / kMinChunk);
    const size_t chunk = (groups.size() + workers - 1U) / workers;
    std::vector<std::exception_ptr> errors(workers);
    struct ApplyCtx {
      const decltype(fetch_group) *fn;
      const UniqueGroup *groups;
      size_t n_groups;
      size_t chunk;
      std::exception_ptr *errors;
    } ctx{&fetch_group, groups.data(), groups.size(), chunk, errors.data()};
    dispatch_apply_f(
        workers, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx,
        [](void *raw, size_t w) {
          auto *c = static_cast<ApplyCtx *>(raw);
          const size_t begin = w * c->chunk;
          if (begin >= c->n_groups)
            return;
          const size_t end = std::min(c->n_groups, begin + c->chunk);
          try {
            for (size_t idx = begin; idx < end; ++idx) {
              (*c->fn)(c->groups[idx]);
            }
          } catch (...) {
            c->errors[w] = std::current_exception();
          }
        });
    for (const auto &err : errors) {
      if (err)
        std::rethrow_exception(err);
    }
    rows_read_.fetch_add(rows.size(), std::memory_order_relaxed);
    disk_bytes_read_.fetch_add(
        pread_groups.load(std::memory_order_relaxed) * rb,
        std::memory_order_relaxed);
    return;
  }
#endif
  for (const auto &g : groups)
    fetch_group(g);
  rows_read_.fetch_add(rows.size(), std::memory_order_relaxed);
  disk_bytes_read_.fetch_add(
      pread_groups.load(std::memory_order_relaxed) * rb,
      std::memory_order_relaxed);
}

std::vector<std::byte>
PleNgramTable::read_rows_interleaved(std::span<const std::uint64_t> rows) const {
  std::vector<std::byte> out(rows.size() * size_t(row_bytes_value));
  read_rows_interleaved_into(rows, out);
  return out;
}
} // namespace omlx::m5
