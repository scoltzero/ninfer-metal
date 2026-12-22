#include "nvme_kv_tier.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <deque>
#include <fcntl.h>
#include <iomanip>
#include <limits>
#include <mutex>
#include <new>
#include <signal.h>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

namespace omlx::m5 {
namespace {

using U32 = std::uint32_t;
using U64 = std::uint64_t;

constexpr U32 kPageMagic = 0x4B565047U;     // "KVPG"
constexpr U32 kSessionMagic = 0x4B565343U;  // "KVSC"
constexpr U32 kManifestMagic = 0x4B564D46U; // "KVMF"
constexpr U32 kPageFormatVersion = 1U;
constexpr U32 kSessionFormatVersionV1 = 1U;
constexpr U32 kSessionFormatVersion = 2U;
constexpr U32 kSessionFormatVersionV3 = 3U;
constexpr U32 kSessionV3ExtMagic = 0x56334B56U; // "KV3V"
constexpr std::size_t kSessionV3ExtOffset = 256U;
constexpr U32 kManifestFormatVersion = 2U;
constexpr std::size_t kAlign = NvmeKvTier::kBlockAlignment;
constexpr U64 kMaxManifestMetadataBytes = 64ULL * 1024ULL * 1024ULL;
constexpr std::chrono::seconds kManifestDebounceInterval{30};

constexpr U64 align_up(U64 value, U64 alignment) noexcept {
  return (value + alignment - 1ULL) & ~(alignment - 1ULL);
}

U64 unix_now_ms() noexcept {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
  return ms > 0 ? static_cast<U64>(ms) : 0ULL;
}

constexpr std::size_t kParallelIoThreshold = 16ULL << 20;
constexpr std::size_t kParallelSlices = 4U;

// Exact GF(2) IEEE 802.3 (0xEDB88320) CRC32 combine for combining independent
// slices in O(log(len2)) with zero external library linkage dependencies.
U32 gf2_matrix_times(const U32 mat[32], U32 vec) noexcept {
  U32 sum = 0U;
  for (int i = 0; vec != 0U; ++i, vec >>= 1U) {
    if ((vec & 1U) != 0U) {
      sum ^= mat[i];
    }
  }
  return sum;
}

void gf2_matrix_square(U32 square[32], const U32 mat[32]) noexcept {
  for (int n = 0; n < 32; ++n) {
    square[n] = gf2_matrix_times(mat, mat[n]);
  }
}

U32 crc32_combine_u64(U32 crc1, U32 crc2, U64 len2) noexcept {
  if (len2 == 0ULL) {
    return crc1;
  }
  U32 odd[32];
  U32 even[32];
  odd[0] = 0xEDB88320U;
  U32 row = 1U;
  for (int n = 1; n < 32; ++n) {
    odd[n] = row;
    row <<= 1U;
  }
  gf2_matrix_square(even, odd);
  gf2_matrix_square(odd, even);
  do {
    gf2_matrix_square(even, odd);
    if ((len2 & 1ULL) != 0ULL) {
      crc1 = gf2_matrix_times(even, crc1);
    }
    len2 >>= 1ULL;
    if (len2 == 0ULL) {
      break;
    }
    gf2_matrix_square(odd, even);
    if ((len2 & 1ULL) != 0ULL) {
      crc1 = gf2_matrix_times(odd, crc1);
    }
    len2 >>= 1ULL;
  } while (len2 != 0ULL);
  return crc1 ^ crc2;
}

#if defined(__ARM_FEATURE_CRC32)
U32 crc32_hw_serial(const std::uint8_t *p, std::size_t n, U32 seed) noexcept {
  U32 c = seed ^ 0xFFFFFFFFU;
  std::size_t i = 0U;
  while (i < n && ((reinterpret_cast<std::uintptr_t>(p + i) & 7U) != 0U)) {
    c = __crc32b(c, p[i++]);
  }
  while (i + 32U <= n) {
    U64 v0, v1, v2, v3;
    std::memcpy(&v0, p + i, 8U);
    std::memcpy(&v1, p + i + 8U, 8U);
    std::memcpy(&v2, p + i + 16U, 8U);
    std::memcpy(&v3, p + i + 24U, 8U);
    c = __crc32d(c, v0);
    c = __crc32d(c, v1);
    c = __crc32d(c, v2);
    c = __crc32d(c, v3);
    i += 32U;
  }
  while (i + 8U <= n) {
    U64 v;
    std::memcpy(&v, p + i, 8U);
    c = __crc32d(c, v);
    i += 8U;
  }
  if (i + 4U <= n) {
    U32 v;
    std::memcpy(&v, p + i, 4U);
    c = __crc32w(c, v);
    i += 4U;
  }
  if (i + 2U <= n) {
    std::uint16_t v;
    std::memcpy(&v, p + i, 2U);
    c = __crc32h(c, v);
    i += 2U;
  }
  if (i < n) {
    c = __crc32b(c, p[i]);
  }
  return c ^ 0xFFFFFFFFU;
}

// 3-way ILP ARMv8 hardware CRC32 saturating Apple Silicon CRC pipelines.
U32 crc32_chunk_fast(const std::uint8_t *p, std::size_t n, U32 seed) noexcept {
  if (n < 3072U) {
    return crc32_hw_serial(p, n, seed);
  }
  const std::size_t s0 = (n / 3U) & ~std::size_t(7U);
  const std::size_t s1 = s0;
  const std::size_t s2 = n - s0 - s1;
  U32 c0 = seed ^ 0xFFFFFFFFU;
  U32 c1 = 0xFFFFFFFFU;
  U32 c2 = 0xFFFFFFFFU;
  const std::uint8_t *p0 = p;
  const std::uint8_t *p1 = p + s0;
  const std::uint8_t *p2 = p + s0 + s1;
  for (std::size_t i = 0U; i < s0; i += 8U) {
    U64 v0, v1, v2;
    std::memcpy(&v0, p0 + i, 8U);
    std::memcpy(&v1, p1 + i, 8U);
    std::memcpy(&v2, p2 + i, 8U);
    c0 = __crc32d(c0, v0);
    c1 = __crc32d(c1, v1);
    c2 = __crc32d(c2, v2);
  }
  const U32 r0 = c0 ^ 0xFFFFFFFFU;
  const U32 r1 = c1 ^ 0xFFFFFFFFU;
  const U32 r2 = crc32_hw_serial(p2 + s0, s2 - s0, c2 ^ 0xFFFFFFFFU);
  return crc32_combine_u64(crc32_combine_u64(r0, r1, s1), r2, s2);
}
#else
// Portable IEEE 802.3 CRC32 table fallback for non-ARMv8-CRC platforms.
constexpr std::array<U32, 256> make_crc32_table() noexcept {
  std::array<U32, 256> table{};
  for (U32 i = 0; i < 256U; ++i) {
    U32 c = i;
    for (int bit = 0; bit < 8; ++bit) {
      c = (c & 1U) ? (0xEDB88320U ^ (c >> 1U)) : (c >> 1U);
    }
    table[i] = c;
  }
  return table;
}

inline constexpr auto kCrc32Table = make_crc32_table();

U32 crc32_chunk_fast(const std::uint8_t *p, std::size_t n, U32 seed) noexcept {
  U32 c = seed ^ 0xFFFFFFFFU;
  for (std::size_t i = 0U; i < n; ++i) {
    const U32 idx = (c ^ static_cast<U32>(p[i])) & 0xFFU;
    c = kCrc32Table[idx] ^ (c >> 8U);
  }
  return c ^ 0xFFFFFFFFU;
}
#endif

// 4 KiB-aligned byte buffer for direct F_NOCACHE pread/pwrite transfers
// without polluting macOS unified page cache.
class AlignedByteBuffer final {
public:
  enum class InitMode : std::uint8_t { ZeroFill, Uninitialized };

  explicit AlignedByteBuffer(std::size_t bytes,
                             InitMode mode = InitMode::ZeroFill)
      : size_(bytes) {
    if (bytes > 0U) {
      const std::size_t alloc_bytes =
          static_cast<std::size_t>(align_up(bytes, kAlign));
      void *ptr = nullptr;
      if (::posix_memalign(&ptr, kAlign, alloc_bytes) != 0 || ptr == nullptr) {
        throw std::bad_alloc();
      }
      data_ = static_cast<std::byte *>(ptr);
      alloc_size_ = alloc_bytes;
      if (mode == InitMode::ZeroFill) {
        std::memset(data_, 0, alloc_size_);
      } else if (alloc_size_ > size_) {
        // Zero ONLY the trailing < 4 KiB alignment padding tail.
        std::memset(data_ + size_, 0, alloc_size_ - size_);
      }
    }
  }
  ~AlignedByteBuffer() {
    if (data_ != nullptr) {
      std::free(data_);
    }
  }
  AlignedByteBuffer(const AlignedByteBuffer &) = delete;
  AlignedByteBuffer &operator=(const AlignedByteBuffer &) = delete;

  [[nodiscard]] std::byte *data() noexcept { return data_; }
  [[nodiscard]] const std::byte *data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] std::size_t alloc_size() const noexcept { return alloc_size_; }

private:
  std::byte *data_ = nullptr;
  std::size_t size_ = 0;
  std::size_t alloc_size_ = 0;
};

struct alignas(64) PageBlockDiskHeader {
  U32 magic = kPageMagic;
  U32 version = kPageFormatVersion;
  U64 slot_id = 0;
  U64 generation = 0;
  U32 payload_bytes = 0;
  U32 payload_crc32 = 0;
  U32 rope_scaling_mode = 0;
  U32 reserved0 = 0;
  U64 rope_tier_hash = 0;
  U32 header_crc32 = 0;
  U32 reserved[3] = {};
};
static_assert(sizeof(PageBlockDiskHeader) == 64);
static_assert(std::is_standard_layout_v<PageBlockDiskHeader>);

struct alignas(64) SessionDiskHeader {
  U32 magic = kSessionMagic;
  U32 version = kSessionFormatVersion;
  U64 session_key = 0;
  U64 prompt_hash = 0;
  U32 position = 0;
  U32 logical_rope_tokens = 0;
  U32 active_kv_tokens = 0;
  U32 kv_page_count = 0;
  U64 kv_page_bytes = 0;
  U32 mtp_tokens = 0;
  U32 mtp_kv_page_count = 0;
  U64 mtp_kv_page_bytes = 0;
  U32 sampled_token = 0;
  // bit 0: has_anchor_logits, bit 1: pinned, bit 2: has_mtp, bits 8..15: checkpoint_kind
  U32 flags = 0;
  U32 identity_bytes = 0;
  U32 prompt_token_count = 0;
  U64 kv_pages_blob_bytes = 0;
  U64 gdn_uma_slab_bytes = 0;
  U64 mtp_kv_blob_bytes = 0;
  U64 mtp_pending_trunk_bytes = 0;
  U64 anchor_logits_bytes = 0;
  U64 user_metadata_bytes = 0;
  U64 total_payload_bytes = 0;
  U32 rope_scaling_mode = 0;
  U32 reserved0 = 0;
  U64 rope_tier_hash = 0;
  double rope_yarn_factor = 1.0;
  U32 payload_crc32 = 0;
  U32 header_crc32 = 0;
  U32 kv_page_rope_pos_count = 0;
  U32 reserved1 = 0;
  U64 session_id_hash = 0;
  U64 last_access_unix_ms = 0;
};
static_assert(sizeof(SessionDiskHeader) <= kSessionV3ExtOffset);
static_assert(std::is_standard_layout_v<SessionDiskHeader>);

struct SessionDiskHeaderV3Ext {
  U32 ext_magic = kSessionV3ExtMagic;
  U32 kv_layer_count = 0;
  U64 kv_page_layer_bytes = 0;
  U64 kv_layer_stride_bytes = 0;
  U64 non_kv_offset = 0;
  U64 non_kv_bytes = 0;
  U64 kv_data_offset = 0;
  U64 kv_data_bytes = 0;
  U32 meta_crc32 = 0;
  U32 non_kv_crc32 = 0;
  U32 ext_crc32 = 0;
  U32 reserved0 = 0;
};
static_assert(sizeof(SessionDiskHeaderV3Ext) == 72);
static_assert(offsetof(SessionDiskHeaderV3Ext, ext_crc32) == 64);
static_assert(kSessionV3ExtOffset + sizeof(SessionDiskHeaderV3Ext) <= kAlign);
static_assert(std::is_standard_layout_v<SessionDiskHeaderV3Ext>);

struct ManifestDiskHeader {
  U32 magic = kManifestMagic;
  U32 version = kManifestFormatVersion;
  U32 record_count = 0;
  U32 reserved = 0;
  U64 body_bytes = 0;
  U32 body_crc32 = 0;
  U32 header_crc32 = 0;
};
static_assert(sizeof(ManifestDiskHeader) == 32);
static_assert(std::is_standard_layout_v<ManifestDiskHeader>);

struct ManifestRecordFixed {
  U64 content_key = 0;
  U64 scoped_key = 0;
  U64 session_id_hash = 0;
  U64 disk_bytes = 0;
  U64 last_access_unix_ms = 0;
  double rope_yarn_factor = 1.0;
  U32 rope_scaling_mode = 0;
  U32 sampled_token = 0;
  U32 header_crc32 = 0;
  // bit 0: pinned, bit 1: has_anchor_logits, bit 2: has_mtp, bits 8..15: checkpoint_kind
  U32 flags = 0;
  U32 identity_bytes = 0;
  U32 prompt_token_count = 0;
  U32 user_metadata_bytes = 0;
  U32 reserved = 0;
};
static_assert(std::is_standard_layout_v<ManifestRecordFixed>);

U32 compute_page_header_crc(const PageBlockDiskHeader &hdr) noexcept {
  return NvmeKvTier::crc32(std::span<const std::byte>(
      reinterpret_cast<const std::byte *>(&hdr),
      offsetof(PageBlockDiskHeader, header_crc32)));
}

U32 compute_session_header_crc_v1(const SessionDiskHeader &hdr) noexcept {
  return NvmeKvTier::crc32(std::span<const std::byte>(
      reinterpret_cast<const std::byte *>(&hdr),
      offsetof(SessionDiskHeader, header_crc32)));
}

U32 compute_session_header_crc_v2(SessionDiskHeader hdr) noexcept {
  hdr.header_crc32 = 0U;
  return NvmeKvTier::crc32(std::span<const std::byte>(
      reinterpret_cast<const std::byte *>(&hdr), sizeof(SessionDiskHeader)));
}

U32 compute_session_v3_ext_crc(const SessionDiskHeaderV3Ext &ext) noexcept {
  return NvmeKvTier::crc32(std::span<const std::byte>(
      reinterpret_cast<const std::byte *>(&ext),
      offsetof(SessionDiskHeaderV3Ext, ext_crc32)));
}

U32 compute_manifest_header_crc(const ManifestDiskHeader &hdr) noexcept {
  return NvmeKvTier::crc32(std::span<const std::byte>(
      reinterpret_cast<const std::byte *>(&hdr),
      offsetof(ManifestDiskHeader, header_crc32)));
}

bool set_nocache(int fd) noexcept {
#ifdef F_NOCACHE
  return ::fcntl(fd, F_NOCACHE, 1) == 0;
#else
  (void)fd;
  return false;
#endif
}

bool pwrite_all(int fd, const std::byte *buf, std::size_t len,
                off_t offset) noexcept {
  std::size_t written = 0;
  while (written < len) {
    const ssize_t rc =
        ::pwrite(fd, buf + written, len - written, offset + static_cast<off_t>(written));
    if (rc < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (rc == 0) {
      return false;
    }
    written += static_cast<std::size_t>(rc);
  }
  return true;
}

bool pread_all(int fd, std::byte *buf, std::size_t len, off_t offset) noexcept {
  std::size_t total = 0;
  while (total < len) {
    const ssize_t rc =
        ::pread(fd, buf + total, len - total, offset + static_cast<off_t>(total));
    if (rc < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (rc == 0) {
      return false;
    }
    total += static_cast<std::size_t>(rc);
  }
  return true;
}

bool pread_all_parallel(int fd, std::byte *buf, std::size_t len,
                        off_t offset) noexcept {
  if (len < kParallelIoThreshold) {
    return pread_all(fd, buf, len, offset);
  }
  const std::size_t slice_bytes =
      (len / kParallelSlices) & ~std::size_t(kAlign - 1U);
  if (slice_bytes < kAlign) {
    return pread_all(fd, buf, len, offset);
  }
  std::array<std::size_t, kParallelSlices> offs{};
  std::array<std::size_t, kParallelSlices> lens{};
  for (std::size_t s = 0U; s < kParallelSlices; ++s) {
    offs[s] = s * slice_bytes;
    lens[s] = (s + 1U == kParallelSlices) ? (len - offs[s]) : slice_bytes;
  }
  std::array<bool, kParallelSlices> ok{};
  std::array<std::thread, kParallelSlices - 1U> workers;
  std::size_t spawned = 0U;
  try {
    for (std::size_t s = 1U; s < kParallelSlices; ++s) {
      workers[s - 1U] = std::thread([fd, buf, offset, s, &offs, &lens, &ok]() {
        ok[s] = pread_all(fd, buf + offs[s], lens[s],
                          offset + static_cast<off_t>(offs[s]));
      });
      ++spawned;
    }
    ok[0] = pread_all(fd, buf + offs[0], lens[0],
                      offset + static_cast<off_t>(offs[0]));
  } catch (...) {
    for (std::size_t i = 0U; i < spawned; ++i) {
      if (workers[i].joinable()) {
        workers[i].join();
      }
    }
    return pread_all(fd, buf, len, offset);
  }
  for (std::size_t i = 0U; i < spawned; ++i) {
    if (workers[i].joinable()) {
      workers[i].join();
    }
  }
  for (bool s_ok : ok) {
    if (!s_ok) {
      return false;
    }
  }
  return true;
}

std::string sanitize_model_subdir(std::string_view model_digest) {
  std::string out;
  out.reserve(16U);
  for (char ch : model_digest) {
    if ((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'z') ||
        (ch >= 'A' && ch <= 'Z') || ch == '_' || ch == '-') {
      out.push_back(ch);
      if (out.size() == 16U) {
        break;
      }
    }
  }
  return out;
}

std::filesystem::path expand_disk_path(std::string_view raw,
                                       std::string_view model_digest) {
  const std::string subdir = sanitize_model_subdir(model_digest);
  std::filesystem::path base;
  if (raw.empty()) {
    if (const char *home = std::getenv("HOME"); home != nullptr && *home != '\0') {
      base = subdir.empty()
                 ? (std::filesystem::path(home) / "Library" / "Caches" /
                    "omlx-m5" / "kvmem")
                 : (std::filesystem::path(home) / "Library" / "Caches" /
                    "miv" / "kvmem");
    } else {
      base = subdir.empty()
                 ? (std::filesystem::temp_directory_path() / "omlx-m5-kvmem")
                 : (std::filesystem::temp_directory_path() / "miv-kvmem");
    }
  } else if (raw == "~" || raw.starts_with("~/")) {
    if (const char *home = std::getenv("HOME"); home != nullptr && *home != '\0') {
      base = std::filesystem::path(home);
      if (raw.size() > 2U) {
        base /= std::string(raw.substr(2U));
      }
    } else {
      base = std::filesystem::path(std::string(raw));
    }
  } else {
    base = std::filesystem::path(std::string(raw));
  }
  if (!subdir.empty()) {
    base /= subdir;
  }
  return base;
}

bool is_pid_alive(pid_t pid) noexcept {
  if (pid <= 0) {
    return false;
  }
  if (pid == ::getpid()) {
    return true;
  }
  if (::kill(pid, 0) == 0) {
    return true;
  }
  // EPERM means the process exists under another user; ESRCH means dead.
  return errno != ESRCH;
}

// Track live instance prefixes in this process so startup orphan cleanup never
// touches a sibling live NvmeKvTier sharing the same directory in the same PID.
std::mutex &active_instances_mutex() {
  static std::mutex m;
  return m;
}
std::unordered_set<std::string> &active_instance_prefixes() {
  static std::unordered_set<std::string> s;
  return s;
}

std::atomic<U64> g_instance_seq{1ULL};

std::string hex_u64(U64 value) {
  std::ostringstream oss;
  oss << std::hex << std::setw(16) << std::setfill('0') << value;
  return oss.str();
}

bool parse_kvmem_filename_owner(std::string_view name, pid_t &out_pid,
                                std::string &out_prefix) {
  // Format: kvmem_p<pid>_<seq>_...
  if (!name.starts_with("kvmem_p")) {
    return false;
  }
  const std::size_t pos_pid = 7U;
  const std::size_t u1 = name.find('_', pos_pid);
  if (u1 == std::string_view::npos || u1 == pos_pid) {
    return false;
  }
  const std::size_t u2 = name.find('_', u1 + 1U);
  if (u2 == std::string_view::npos || u2 == u1 + 1U) {
    return false;
  }
  long long parsed_pid = 0;
  const auto res =
      std::from_chars(name.data() + pos_pid, name.data() + u1, parsed_pid);
  if (res.ec != std::errc{} || res.ptr != name.data() + u1 || parsed_pid <= 0) {
    return false;
  }
  out_pid = static_cast<pid_t>(parsed_pid);
  out_prefix = std::string(name.substr(0U, u2 + 1U));
  return true;
}

bool parse_kvmem_tmp_owner(std::string_view name, pid_t &out_pid) {
  // Format: <anything>.kvmem.<pid>.<seq>.tmp
  if (!name.ends_with(".tmp")) {
    return false;
  }
  const std::size_t marker = name.rfind(".kvmem.");
  if (marker == std::string_view::npos) {
    return false;
  }
  const std::size_t pid_start = marker + 7U;
  const std::size_t dot1 = name.find('.', pid_start);
  if (dot1 == std::string_view::npos || dot1 == pid_start) {
    return false;
  }
  long long parsed_pid = 0;
  const auto res =
      std::from_chars(name.data() + pid_start, name.data() + dot1, parsed_pid);
  if (res.ec != std::errc{} || res.ptr != name.data() + dot1 || parsed_pid <= 0) {
    return false;
  }
  out_pid = static_cast<pid_t>(parsed_pid);
  return true;
}

bool parse_psess_scoped_key(std::string_view name, U64 &out_scoped_key) {
  // Format: psess_<16 lowercase hex digits>.kvsc
  if (name.size() != 6U + 16U + 5U || !name.starts_with("psess_") ||
      !name.ends_with(".kvsc")) {
    return false;
  }
  const std::string_view hex = name.substr(6U, 16U);
  U64 val = 0ULL;
  const auto res = std::from_chars(hex.data(), hex.data() + hex.size(), val, 16);
  if (res.ec != std::errc{} || res.ptr != hex.data() + hex.size()) {
    return false;
  }
  out_scoped_key = val;
  return true;
}

U32 pack_session_flags(bool has_anchor_logits, bool pinned, bool has_mtp,
                       std::uint8_t checkpoint_kind) noexcept {
  return (has_anchor_logits ? 1U : 0U) | (pinned ? 2U : 0U) |
         (has_mtp ? 4U : 0U) | (static_cast<U32>(checkpoint_kind) << 8U);
}

U64 compute_quota_bytes_for(double disk_gb, U64 quota_bytes_override) noexcept {
  if (quota_bytes_override > 0ULL) {
    return quota_bytes_override;
  }
  if (std::isfinite(disk_gb) && disk_gb > 0.0) {
    const double raw = disk_gb * 1024.0 * 1024.0 * 1024.0;
    return (raw >= static_cast<double>(std::numeric_limits<U64>::max()))
               ? std::numeric_limits<U64>::max()
               : static_cast<U64>(raw);
  }
  return 0ULL;
}

std::filesystem::path
manifest_path_for_dir(const std::filesystem::path &dir) {
  return dir / "manifest.v2.bin";
}

std::filesystem::path
persisted_session_path_for_dir(const std::filesystem::path &dir,
                               U64 scoped_key) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "psess_%016llx.kvsc",
                static_cast<unsigned long long>(scoped_key));
  return dir / buf;
}

std::optional<NvmePersistedSessionMeta>
read_persisted_header_only_from_disk(const std::filesystem::path &path,
                                     U64 expected_scoped_key,
                                     U64 &out_file_size) {
  out_file_size = 0ULL;
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return std::nullopt;
  }
  set_nocache(fd);
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kAlign)) {
    ::close(fd);
    return std::nullopt;
  }
  const U64 file_size = static_cast<U64>(st.st_size);
  out_file_size = file_size;

  AlignedByteBuffer hdr_buf(kAlign);
  if (!pread_all(fd, hdr_buf.data(), kAlign, 0)) {
    ::close(fd);
    return std::nullopt;
  }
  SessionDiskHeader hdr{};
  std::memcpy(&hdr, hdr_buf.data(), sizeof(hdr));
  const bool hdr_ver_ok = (hdr.version == kSessionFormatVersion ||
                           hdr.version == kSessionFormatVersionV3);
  if (hdr.magic != kSessionMagic || !hdr_ver_ok ||
      hdr.header_crc32 != compute_session_header_crc_v2(hdr) ||
      hdr.total_payload_bytes > file_size - kAlign ||
      file_size != kAlign + align_up(hdr.total_payload_bytes, kAlign)) {
    ::close(fd);
    return std::nullopt;
  }
  const U64 computed_scoped = NvmeKvTier::scoped_session_key(
      hdr.session_key, static_cast<RopeScalingMode>(hdr.rope_scaling_mode),
      hdr.rope_yarn_factor);
  if (computed_scoped != expected_scoped_key ||
      hdr.rope_tier_hash !=
          rope_scaling_tier_hash(
              static_cast<RopeScalingMode>(hdr.rope_scaling_mode),
              hdr.rope_yarn_factor)) {
    ::close(fd);
    return std::nullopt;
  }
  const U64 prompt_bytes = U64(hdr.prompt_token_count) * sizeof(U32);
  const U64 meta_bytes =
      U64(hdr.identity_bytes) + prompt_bytes + hdr.user_metadata_bytes;
  if (meta_bytes > hdr.total_payload_bytes ||
      meta_bytes > kMaxManifestMetadataBytes) {
    ::close(fd);
    return std::nullopt;
  }

  NvmePersistedSessionMeta meta{};
  meta.content_key = hdr.session_key;
  meta.scoped_key = expected_scoped_key;
  meta.session_id_hash = hdr.session_id_hash;
  meta.checkpoint_kind = static_cast<std::uint8_t>((hdr.flags >> 8U) & 0xFFU);
  meta.has_anchor_logits = (hdr.flags & 1U) != 0U;
  meta.pinned = (hdr.flags & 2U) != 0U;
  meta.has_mtp = (hdr.flags & 4U) != 0U || hdr.mtp_kv_blob_bytes > 0ULL;
  meta.rope_scaling_mode = static_cast<RopeScalingMode>(hdr.rope_scaling_mode);
  meta.rope_yarn_factor = hdr.rope_yarn_factor;
  meta.disk_bytes = file_size;
  meta.last_access_unix_ms = hdr.last_access_unix_ms;
  meta.sampled_token = hdr.sampled_token;
  meta.header_crc32 = hdr.header_crc32;

  if (meta_bytes > 0ULL) {
    const U64 read_len =
        std::min<U64>(file_size - kAlign, align_up(meta_bytes, kAlign));
    AlignedByteBuffer meta_buf(static_cast<std::size_t>(read_len));
    if (!pread_all(fd, meta_buf.data(), static_cast<std::size_t>(read_len),
                   static_cast<off_t>(kAlign))) {
      ::close(fd);
      return std::nullopt;
    }
    const std::byte *cur = meta_buf.data();
    meta.compat_identity.resize(hdr.identity_bytes);
    if (hdr.identity_bytes > 0U) {
      std::memcpy(meta.compat_identity.data(), cur, hdr.identity_bytes);
      cur += hdr.identity_bytes;
    }
    meta.prompt_tokens.resize(hdr.prompt_token_count);
    if (prompt_bytes > 0ULL) {
      std::memcpy(meta.prompt_tokens.data(), cur,
                  static_cast<std::size_t>(prompt_bytes));
      cur += prompt_bytes;
    }
    meta.user_metadata.resize(static_cast<std::size_t>(hdr.user_metadata_bytes));
    if (hdr.user_metadata_bytes > 0ULL) {
      std::memcpy(meta.user_metadata.data(), cur,
                  static_cast<std::size_t>(hdr.user_metadata_bytes));
    }
  }
  ::close(fd);
  return meta;
}

bool load_manifest_records_from_disk(
    const std::filesystem::path &mpath,
    std::unordered_map<U64, NvmePersistedSessionMeta> &out_by_scoped) {
  out_by_scoped.clear();
  const int fd = ::open(mpath.c_str(), O_RDONLY);
  if (fd < 0) {
    return false;
  }
  bool manifest_loaded = false;
  struct stat st {};
  if (::fstat(fd, &st) == 0 &&
      st.st_size >= static_cast<off_t>(sizeof(ManifestDiskHeader)) &&
      static_cast<U64>(st.st_size) <= kMaxManifestMetadataBytes) {
    std::vector<std::byte> buf(static_cast<std::size_t>(st.st_size));
    if (pread_all(fd, buf.data(), buf.size(), 0)) {
      ManifestDiskHeader hdr{};
      std::memcpy(&hdr, buf.data(), sizeof(hdr));
      const bool hdr_ok =
          hdr.magic == kManifestMagic &&
          hdr.version == kManifestFormatVersion &&
          hdr.header_crc32 == compute_manifest_header_crc(hdr) &&
          sizeof(ManifestDiskHeader) + hdr.body_bytes == buf.size();
      if (hdr_ok) {
        const U32 actual_crc = NvmeKvTier::crc32(std::span<const std::byte>(
            buf.data() + sizeof(ManifestDiskHeader),
            static_cast<std::size_t>(hdr.body_bytes)));
        if (actual_crc == hdr.body_crc32) {
          const std::byte *cur = buf.data() + sizeof(ManifestDiskHeader);
          const std::byte *end = cur + hdr.body_bytes;
          bool parse_ok = true;
          for (U32 i = 0; i < hdr.record_count; ++i) {
            if (static_cast<std::size_t>(end - cur) <
                sizeof(ManifestRecordFixed)) {
              parse_ok = false;
              break;
            }
            ManifestRecordFixed f{};
            std::memcpy(&f, cur, sizeof(f));
            cur += sizeof(f);
            const U64 tok_bytes = U64(f.prompt_token_count) * sizeof(U32);
            const U64 var_bytes = U64(f.identity_bytes) + tok_bytes +
                                  U64(f.user_metadata_bytes);
            if (var_bytes > static_cast<U64>(end - cur)) {
              parse_ok = false;
              break;
            }
            NvmePersistedSessionMeta meta{};
            meta.content_key = f.content_key;
            meta.scoped_key = f.scoped_key;
            meta.session_id_hash = f.session_id_hash;
            meta.disk_bytes = f.disk_bytes;
            meta.last_access_unix_ms = f.last_access_unix_ms;
            meta.rope_yarn_factor = f.rope_yarn_factor;
            meta.rope_scaling_mode =
                static_cast<RopeScalingMode>(f.rope_scaling_mode);
            meta.sampled_token = f.sampled_token;
            meta.header_crc32 = f.header_crc32;
            meta.pinned = (f.flags & 1U) != 0U;
            meta.has_anchor_logits = (f.flags & 2U) != 0U;
            meta.has_mtp = (f.flags & 4U) != 0U;
            meta.checkpoint_kind =
                static_cast<std::uint8_t>((f.flags >> 8U) & 0xFFU);
            meta.compat_identity.resize(f.identity_bytes);
            if (f.identity_bytes > 0U) {
              std::memcpy(meta.compat_identity.data(), cur, f.identity_bytes);
              cur += f.identity_bytes;
            }
            meta.prompt_tokens.resize(f.prompt_token_count);
            if (tok_bytes > 0ULL) {
              std::memcpy(meta.prompt_tokens.data(), cur,
                          static_cast<std::size_t>(tok_bytes));
              cur += tok_bytes;
            }
            meta.user_metadata.resize(f.user_metadata_bytes);
            if (f.user_metadata_bytes > 0U) {
              std::memcpy(meta.user_metadata.data(), cur,
                          f.user_metadata_bytes);
              cur += f.user_metadata_bytes;
            }
            out_by_scoped[meta.scoped_key] = std::move(meta);
          }
          manifest_loaded = parse_ok && (cur == end);
        }
      }
    }
  }
  ::close(fd);
  if (!manifest_loaded) {
    out_by_scoped.clear();
  }
  return manifest_loaded;
}

bool write_manifest_records_to_disk(
    const std::filesystem::path &final_path,
    const std::vector<NvmePersistedSessionMeta> &records, U64 tmp_id) {
  U64 body_bytes = 0ULL;
  for (const auto &rec : records) {
    body_bytes += sizeof(ManifestRecordFixed) + rec.compat_identity.size() +
                  rec.prompt_tokens.size() * sizeof(U32) +
                  rec.user_metadata.size();
  }
  std::vector<std::byte> buf(sizeof(ManifestDiskHeader) +
                             static_cast<std::size_t>(body_bytes));
  std::byte *cursor = buf.data() + sizeof(ManifestDiskHeader);
  for (const auto &rec : records) {
    ManifestRecordFixed fixed{};
    fixed.content_key = rec.content_key;
    fixed.scoped_key = rec.scoped_key;
    fixed.session_id_hash = rec.session_id_hash;
    fixed.disk_bytes = rec.disk_bytes;
    fixed.last_access_unix_ms = rec.last_access_unix_ms;
    fixed.rope_yarn_factor = rec.rope_yarn_factor;
    fixed.rope_scaling_mode = static_cast<U32>(rec.rope_scaling_mode);
    fixed.sampled_token = rec.sampled_token;
    fixed.header_crc32 = rec.header_crc32;
    fixed.flags = (rec.pinned ? 1U : 0U) | (rec.has_anchor_logits ? 2U : 0U) |
                  (rec.has_mtp ? 4U : 0U) |
                  (static_cast<U32>(rec.checkpoint_kind) << 8U);
    fixed.identity_bytes = static_cast<U32>(rec.compat_identity.size());
    fixed.prompt_token_count = static_cast<U32>(rec.prompt_tokens.size());
    fixed.user_metadata_bytes = static_cast<U32>(rec.user_metadata.size());
    std::memcpy(cursor, &fixed, sizeof(fixed));
    cursor += sizeof(fixed);
    if (!rec.compat_identity.empty()) {
      std::memcpy(cursor, rec.compat_identity.data(),
                  rec.compat_identity.size());
      cursor += rec.compat_identity.size();
    }
    const std::size_t tok_bytes = rec.prompt_tokens.size() * sizeof(U32);
    if (tok_bytes > 0U) {
      std::memcpy(cursor, rec.prompt_tokens.data(), tok_bytes);
      cursor += tok_bytes;
    }
    if (!rec.user_metadata.empty()) {
      std::memcpy(cursor, rec.user_metadata.data(), rec.user_metadata.size());
      cursor += rec.user_metadata.size();
    }
  }

  ManifestDiskHeader hdr{};
  hdr.magic = kManifestMagic;
  hdr.version = kManifestFormatVersion;
  hdr.record_count = static_cast<U32>(records.size());
  hdr.body_bytes = body_bytes;
  hdr.body_crc32 = NvmeKvTier::crc32(std::span<const std::byte>(
      buf.data() + sizeof(ManifestDiskHeader),
      static_cast<std::size_t>(body_bytes)));
  hdr.header_crc32 = compute_manifest_header_crc(hdr);
  std::memcpy(buf.data(), &hdr, sizeof(hdr));

  auto tmp_path = final_path;
  tmp_path += ".kvmem." + std::to_string(::getpid()) + "." +
              std::to_string(tmp_id) + ".tmp";

  const int fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) {
    return false;
  }
  const bool ok =
      pwrite_all(fd, buf.data(), buf.size(), 0) && (::fsync(fd) == 0);
  ::close(fd);
  if (!ok) {
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    return false;
  }
  std::error_code ec;
  std::filesystem::rename(tmp_path, final_path, ec);
  if (ec) {
    std::error_code rm_ec;
    std::filesystem::remove(tmp_path, rm_ec);
    return false;
  }
  return true;
}

void reconcile_persisted_dir(
    const std::filesystem::path &dir, std::string_view expected_compat_identity,
    U64 cold_ttl_seconds, bool include_pinned, U64 now_ms,
    bool &out_needs_manifest_rewrite,
    std::vector<NvmePersistedSessionMeta> &out_live_metas,
    std::vector<std::filesystem::path> &out_stale_paths,
    U64 &out_stale_evicted, U64 &out_ttl_evicted, U64 &out_crc_errors) {
  out_live_metas.clear();
  out_stale_paths.clear();
  out_needs_manifest_rewrite = false;
  out_stale_evicted = 0ULL;
  out_ttl_evicted = 0ULL;
  out_crc_errors = 0ULL;

  std::unordered_map<U64, NvmePersistedSessionMeta> by_scoped;
  if (!load_manifest_records_from_disk(manifest_path_for_dir(dir), by_scoped)) {
    out_needs_manifest_rewrite = true;
  }

  std::unordered_map<U64, std::pair<std::filesystem::path, U64>> disk_files;
  std::error_code ec;
  for (const auto &de : std::filesystem::directory_iterator(dir, ec)) {
    if (ec) {
      break;
    }
    if (!de.is_regular_file(ec)) {
      continue;
    }
    U64 scoped_key = 0ULL;
    const std::string fname = de.path().filename().string();
    if (!parse_psess_scoped_key(fname, scoped_key)) {
      continue;
    }
    const U64 fsize = static_cast<U64>(de.file_size(ec));
    if (ec) {
      continue;
    }
    disk_files.emplace(scoped_key, std::pair{de.path(), fsize});
  }

  for (const auto &[skey, _] : by_scoped) {
    if (!disk_files.contains(skey)) {
      out_needs_manifest_rewrite = true;
    }
  }

  out_live_metas.reserve(disk_files.size());
  for (const auto &[skey, path_and_size] : disk_files) {
    const auto &[fpath, fsize] = path_and_size;
    std::optional<NvmePersistedSessionMeta> meta_opt;
    if (const auto it = by_scoped.find(skey);
        it != by_scoped.end() && it->second.disk_bytes == fsize) {
      meta_opt = std::move(it->second);
    } else {
      U64 read_fsize = 0ULL;
      meta_opt = read_persisted_header_only_from_disk(fpath, skey, read_fsize);
      out_needs_manifest_rewrite = true;
      if (!meta_opt.has_value()) {
        out_stale_paths.push_back(fpath);
        ++out_crc_errors;
        continue;
      }
    }
    if (!expected_compat_identity.empty() &&
        meta_opt->compat_identity != expected_compat_identity) {
      out_stale_paths.push_back(fpath);
      ++out_stale_evicted;
      out_needs_manifest_rewrite = true;
      continue;
    }
    if (cold_ttl_seconds > 0ULL && (include_pinned || !meta_opt->pinned) &&
        meta_opt->last_access_unix_ms > 0ULL &&
        now_ms > meta_opt->last_access_unix_ms &&
        (now_ms - meta_opt->last_access_unix_ms) >=
            cold_ttl_seconds * 1000ULL) {
      out_stale_paths.push_back(fpath);
      ++out_ttl_evicted;
      out_needs_manifest_rewrite = true;
      continue;
    }
    out_live_metas.push_back(std::move(*meta_opt));
  }
}

} // namespace

U32 NvmeKvTier::crc32(std::span<const std::byte> data, U32 seed) noexcept {
  if (data.empty()) {
    return seed;
  }
  const auto *ptr = reinterpret_cast<const std::uint8_t *>(data.data());
  const std::size_t n = data.size();
  if (n < kParallelIoThreshold) {
    return crc32_chunk_fast(ptr, n, seed);
  }
  const std::size_t base = (n / kParallelSlices) & ~std::size_t(63U);
  std::array<std::size_t, kParallelSlices> offs{};
  std::array<std::size_t, kParallelSlices> lens{};
  for (std::size_t s = 0U; s < kParallelSlices; ++s) {
    offs[s] = s * base;
    lens[s] = (s + 1U == kParallelSlices) ? (n - offs[s]) : base;
  }
  std::array<U32, kParallelSlices> partial{};
  std::array<std::thread, kParallelSlices - 1U> workers;
  std::size_t spawned = 0U;
  try {
    for (std::size_t s = 1U; s < kParallelSlices; ++s) {
      workers[s - 1U] = std::thread([ptr, s, &offs, &lens, &partial]() {
        partial[s] = crc32_chunk_fast(ptr + offs[s], lens[s], 0U);
      });
      ++spawned;
    }
    partial[0] = crc32_chunk_fast(ptr + offs[0], lens[0], seed);
  } catch (...) {
    for (std::size_t i = 0U; i < spawned; ++i) {
      if (workers[i].joinable()) {
        workers[i].join();
      }
    }
    return crc32_chunk_fast(ptr, n, seed);
  }
  for (std::size_t i = 0U; i < spawned; ++i) {
    if (workers[i].joinable()) {
      workers[i].join();
    }
  }
  U32 acc = partial[0];
  for (std::size_t s = 1U; s < kParallelSlices; ++s) {
    acc = crc32_combine_u64(acc, partial[s], lens[s]);
  }
  return acc;
}

U64 NvmeKvTier::compute_content_session_key(
    std::string_view compat_identity,
    std::span<const std::uint32_t> tokens) noexcept {
  U64 h = 14695981039346656037ULL;
  for (unsigned char ch : compat_identity) {
    h ^= static_cast<U64>(ch);
    h *= 1099511628211ULL;
  }
  h ^= 0x9E3779B97F4A7C15ULL;
  h *= 1099511628211ULL;
  for (std::uint32_t tok : tokens) {
    h ^= static_cast<U64>(tok);
    h *= 1099511628211ULL;
  }
  h ^= static_cast<U64>(tokens.size());
  h = (h ^ (h >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  h = (h ^ (h >> 27U)) * 0x94D049BB133111EBULL;
  return h ^ (h >> 31U);
}

class NvmeKvTier::Impl {
public:
  struct PageSlotEntry {
    U64 slot_id = 0;
    U64 generation = 0;
    U64 byte_offset = 0;
    U32 payload_bytes = 0;
    U32 crc32 = 0;
    U32 rope_scaling_mode = 0;
    U64 rope_tier_hash = 0;
    U64 disk_bytes = 0;
    U64 last_access_tick = 0;
    bool occupied = false;
  };

  struct SessionEntry {
    U64 scoped_key = 0;
    U64 base_session_key = 0;
    U32 rope_scaling_mode = 0;
    U64 rope_tier_hash = 0;
    std::filesystem::path file_path;
    U64 disk_bytes = 0;
    U64 last_access_tick = 0;
    U64 last_access_unix_ms = 0;
    std::size_t volume_idx = 0;
    bool pinned = false;
    // Cached lightweight manifest record when persist_on_shutdown is enabled.
    std::optional<NvmePersistedSessionMeta> persisted_meta;
  };

  struct VolumeStore {
    std::filesystem::path root_dir;
    U32 priority = 0;
    bool enabled = true;
    bool mounted = false;
    bool ready = false;
    bool manifest_dirty = false;
    std::string failure_reason;
    U64 quota_bytes = 0;
    U64 page_used_bytes = 0;
    U64 session_used_bytes = 0;
    std::chrono::steady_clock::time_point last_manifest_save =
        std::chrono::steady_clock::now();
  };

  NvmeKvTierConfig config;
  std::filesystem::path root_dir;
  std::string instance_prefix;
  std::filesystem::path page_file_path;
  std::vector<VolumeStore> volumes;
  std::size_t page_volume_idx = 0;
  U64 quota_bytes = 0;
  U64 slot_stride_bytes = 0;
  int page_fd = -1;
  bool nocache_enabled = false;
  bool ready = false;
  bool stopped = false;
  std::string init_failure_reason;

  mutable std::mutex state_mutex;
  std::vector<PageSlotEntry> page_slots;
  std::vector<U64> free_page_slots;
  std::unordered_map<U64, SessionEntry> sessions;
  U64 page_used_bytes = 0;
  U64 session_used_bytes = 0;
  U64 active_page_blocks = 0;
  U64 page_bytes_written = 0;
  U64 session_bytes_written = 0;
  U64 total_bytes_read = 0;
  U64 lru_evictions = 0;
  U64 cold_ttl_evictions = 0;
  U64 global_quota_evictions = 0;
  U64 crc_errors = 0;
  U64 orphans_cleaned = 0;
  U64 page_recalls = 0;
  U64 session_restores = 0;
  U64 stale_sessions_evicted = 0;
  U64 persisted_sessions_loaded = 0;
  U64 sparse_kv_bytes_read = 0;
  U64 sparse_kv_bytes_full = 0;
  U64 sparse_kv_slices_loaded = 0;
  U64 sparse_kv_slices_total = 0;
  U64 clock_tick = 0;
  std::atomic<U64> tmp_file_seq{0ULL};
  PageEvictionCallback page_eviction_cb;

  struct SparseTierBridge {
    std::mutex mu;
    Impl *owner = nullptr;
  };
  std::shared_ptr<SparseTierBridge> sparse_bridge =
      std::make_shared<SparseTierBridge>();

  // Background async I/O thread pool.
  std::mutex queue_mutex;
  std::condition_variable queue_cv;
  std::condition_variable idle_cv;
  std::deque<std::function<void()>> task_queue;
  std::size_t in_flight_tasks = 0;
  bool workers_stopping = false;
  std::vector<std::thread> workers;

  explicit Impl(NvmeKvTierConfig cfg) : config(std::move(cfg)) {
    std::vector<NvmeVolumeConfig> specs = config.volumes;
    if (specs.empty()) {
      specs.push_back(NvmeVolumeConfig{
          .disk_path = config.disk_path,
          .disk_gb = config.disk_gb,
          .quota_bytes_override = config.quota_bytes_override,
          .priority = 0,
          .enabled = true,
      });
    } else {
      std::stable_sort(specs.begin(), specs.end(),
                       [](const NvmeVolumeConfig &a, const NvmeVolumeConfig &b) {
                         return a.priority < b.priority;
                       });
    }

    const pid_t pid = ::getpid();
    const U64 seq = g_instance_seq.fetch_add(1ULL, std::memory_order_relaxed);
    instance_prefix =
        "kvmem_p" + std::to_string(pid) + "_" + std::to_string(seq) + "_";

    {
      std::scoped_lock lock(active_instances_mutex());
      active_instance_prefixes().insert(instance_prefix);
    }

    if (config.page_block_bytes > 0U) {
      slot_stride_bytes =
          align_up(sizeof(PageBlockDiskHeader) + U64(config.page_block_bytes),
                   kAlign);
    }

    std::optional<std::size_t> first_ready_idx;
    volumes.reserve(specs.size());
    for (const auto &spec : specs) {
      VolumeStore vs;
      vs.root_dir = expand_disk_path(spec.disk_path, config.model_digest);
      vs.priority = spec.priority;
      vs.enabled = spec.enabled;
      vs.quota_bytes = compute_quota_bytes_for(spec.disk_gb, spec.quota_bytes_override);

      if (!spec.enabled) {
        vs.failure_reason = "disabled";
        volumes.push_back(std::move(vs));
        continue;
      }
      if (vs.quota_bytes == 0ULL) {
        vs.mounted = NvmeKvTier::is_volume_mounted_for_path(vs.root_dir);
        vs.failure_reason = "quota_zero";
        volumes.push_back(std::move(vs));
        continue;
      }
      if (!NvmeKvTier::is_volume_mounted_for_path(vs.root_dir)) {
        vs.mounted = false;
        vs.failure_reason = "external_volume_unmounted";
        volumes.push_back(std::move(vs));
        continue;
      }
      vs.mounted = true;
      std::error_code ec;
      std::filesystem::create_directories(vs.root_dir, ec);
      if (ec) {
        vs.failure_reason = "mkdir_failed";
        volumes.push_back(std::move(vs));
        continue;
      }
      orphans_cleaned += cleanup_orphans_in_dir(vs.root_dir);
      vs.ready = true;
      quota_bytes += vs.quota_bytes;
      if (!first_ready_idx.has_value()) {
        first_ready_idx = volumes.size();
      }
      volumes.push_back(std::move(vs));
    }

    if (!first_ready_idx.has_value()) {
      root_dir = volumes.empty() ? expand_disk_path(config.disk_path, config.model_digest)
                                 : volumes.front().root_dir;
      page_file_path = root_dir / (instance_prefix + "pages.bin");
      for (const auto &v : volumes) {
        if (!v.failure_reason.empty()) {
          init_failure_reason = v.failure_reason;
          break;
        }
      }
      if (init_failure_reason.empty()) {
        init_failure_reason = "quota_zero";
      }
      ready = false;
      return;
    }

    page_volume_idx = *first_ready_idx;
    root_dir = volumes[page_volume_idx].root_dir;
    page_file_path = root_dir / (instance_prefix + "pages.bin");

    page_fd = ::open(page_file_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (page_fd < 0) {
      volumes[page_volume_idx].failure_reason = "page_file_open_failed";
      init_failure_reason = "page_file_open_failed";
      ready = false;
      return;
    }
    nocache_enabled = set_nocache(page_fd);
    ready = true;
    {
      std::scoped_lock bridge_lock(sparse_bridge->mu);
      sparse_bridge->owner = this;
    }

    const U32 n_threads = std::clamp<U32>(config.io_threads, 1U, 8U);
    workers.reserve(n_threads);
    for (U32 i = 0; i < n_threads; ++i) {
      workers.emplace_back([this]() { worker_loop(); });
    }
  }

  ~Impl() { shutdown_impl(); }

  void worker_loop() {
    while (true) {
      std::function<void()> task;
      {
        std::unique_lock lock(queue_mutex);
        queue_cv.wait(lock, [this]() {
          return workers_stopping || !task_queue.empty();
        });
        if (workers_stopping && task_queue.empty()) {
          return;
        }
        task = std::move(task_queue.front());
        task_queue.pop_front();
        ++in_flight_tasks;
      }
      try {
        task();
      } catch (...) {
      }
      {
        std::scoped_lock lock(queue_mutex);
        --in_flight_tasks;
        if (task_queue.empty() && in_flight_tasks == 0U) {
          idle_cv.notify_all();
        }
      }
    }
  }

  bool enqueue(std::function<void()> task) {
    {
      std::scoped_lock lock(queue_mutex);
      if (workers_stopping) {
        return false;
      }
      task_queue.push_back(std::move(task));
    }
    queue_cv.notify_one();
    return true;
  }

  void flush_impl() {
    std::unique_lock lock(queue_mutex);
    idle_cv.wait(lock, [this]() {
      return task_queue.empty() && in_flight_tasks == 0U;
    });
  }

  std::filesystem::path manifest_path(std::size_t vi = 0) const {
    if (vi < volumes.size()) {
      return manifest_path_for_dir(volumes[vi].root_dir);
    }
    return manifest_path_for_dir(root_dir);
  }

  std::filesystem::path session_path_for_scoped(U64 scoped_key,
                                                std::size_t vi) const {
    const std::filesystem::path &dir =
        (vi < volumes.size()) ? volumes[vi].root_dir : root_dir;
    if (config.persist_on_shutdown) {
      return persisted_session_path_for_dir(dir, scoped_key);
    }
    return dir / (instance_prefix + "sess_" + hex_u64(scoped_key) + ".bin");
  }

  std::filesystem::path session_path_for_scoped(U64 scoped_key) const {
    return session_path_for_scoped(scoped_key, page_volume_idx);
  }

  bool save_manifest_impl() {
    if (!config.persist_on_shutdown) {
      return true;
    }
    struct VolumeManifestJob {
      std::size_t vi = 0;
      std::filesystem::path path;
      std::vector<NvmePersistedSessionMeta> records;
    };
    std::vector<VolumeManifestJob> jobs;
    {
      std::scoped_lock lock(state_mutex);
      if (!ready) {
        return false;
      }
      jobs.reserve(volumes.size());
      for (std::size_t vi = 0; vi < volumes.size(); ++vi) {
        if (!volumes[vi].ready) {
          continue;
        }
        VolumeManifestJob job;
        job.vi = vi;
        job.path = manifest_path_for_dir(volumes[vi].root_dir);
        for (const auto &[key, entry] : sessions) {
          (void)key;
          if (entry.volume_idx == vi && entry.persisted_meta.has_value()) {
            job.records.push_back(*entry.persisted_meta);
          }
        }
        jobs.push_back(std::move(job));
      }
    }

    bool all_ok = true;
    const auto now = std::chrono::steady_clock::now();
    for (const auto &job : jobs) {
      const U64 tmp_id =
          tmp_file_seq.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
      if (write_manifest_records_to_disk(job.path, job.records, tmp_id)) {
        std::scoped_lock lock(state_mutex);
        if (job.vi < volumes.size()) {
          volumes[job.vi].manifest_dirty = false;
          volumes[job.vi].last_manifest_save = now;
        }
      } else {
        all_ok = false;
      }
    }
    return all_ok;
  }

  std::vector<NvmePersistedSessionMeta>
  load_persisted_index_impl(std::string_view expected_compat_identity) {
    if (!config.persist_on_shutdown) {
      return {};
    }
    std::vector<std::pair<std::size_t, std::filesystem::path>> ready_dirs;
    std::vector<U64> vol_quotas;
    {
      std::scoped_lock lock(state_mutex);
      if (!ready) {
        return {};
      }
      vol_quotas.resize(volumes.size(), 0ULL);
      for (std::size_t vi = 0; vi < volumes.size(); ++vi) {
        vol_quotas[vi] = volumes[vi].quota_bytes;
        if (volumes[vi].ready) {
          ready_dirs.emplace_back(vi, volumes[vi].root_dir);
        }
      }
    }

    struct ScopedWithVol {
      NvmePersistedSessionMeta meta;
      std::size_t vi = 0;
    };

    const U64 now_ms = unix_now_ms();
    bool any_manifest_rewrite = false;
    std::unordered_map<U64, ScopedWithVol> dedup_by_scoped;
    std::vector<std::filesystem::path> stale_to_remove;
    U64 stale_evicted_local = 0ULL;
    U64 ttl_evicted_local = 0ULL;
    U64 crc_err_local = 0ULL;

    for (const auto &[vi, dir] : ready_dirs) {
      bool vol_rewrite = false;
      std::vector<NvmePersistedSessionMeta> vol_metas;
      std::vector<std::filesystem::path> vol_stale;
      U64 v_stale = 0ULL, v_ttl = 0ULL, v_crc = 0ULL;
      reconcile_persisted_dir(
          dir, expected_compat_identity, config.startup_cold_ttl_seconds,
          config.startup_cold_ttl_include_pinned, now_ms, vol_rewrite,
          vol_metas, vol_stale, v_stale, v_ttl, v_crc);
      any_manifest_rewrite = any_manifest_rewrite || vol_rewrite;
      stale_evicted_local += v_stale;
      ttl_evicted_local += v_ttl;
      crc_err_local += v_crc;
      stale_to_remove.insert(stale_to_remove.end(), vol_stale.begin(),
                             vol_stale.end());
      for (auto &m : vol_metas) {
        auto it = dedup_by_scoped.find(m.scoped_key);
        if (it == dedup_by_scoped.end()) {
          dedup_by_scoped.emplace(m.scoped_key,
                                  ScopedWithVol{.meta = std::move(m), .vi = vi});
        } else {
          any_manifest_rewrite = true;
          if (m.last_access_unix_ms > it->second.meta.last_access_unix_ms) {
            stale_to_remove.push_back(persisted_session_path_for_dir(
                volumes[it->second.vi].root_dir, it->second.meta.scoped_key));
            it->second = ScopedWithVol{.meta = std::move(m), .vi = vi};
          } else {
            stale_to_remove.push_back(
                persisted_session_path_for_dir(dir, m.scoped_key));
          }
        }
      }
    }

    // Group survivors by volume and enforce each volume's quota.
    std::vector<std::vector<NvmePersistedSessionMeta>> by_vol(volumes.size());
    for (auto &[skey, item] : dedup_by_scoped) {
      (void)skey;
      if (item.vi < by_vol.size()) {
        by_vol[item.vi].push_back(std::move(item.meta));
      }
    }

    std::vector<ScopedWithVol> accepted_items;
    std::vector<NvmePersistedSessionMeta> accepted;
    U64 quota_evicted_local = 0ULL;
    for (std::size_t vi = 0; vi < by_vol.size(); ++vi) {
      auto &vec = by_vol[vi];
      std::sort(vec.begin(), vec.end(),
                [](const NvmePersistedSessionMeta &a,
                   const NvmePersistedSessionMeta &b) {
                  if (a.pinned != b.pinned) {
                    return a.pinned > b.pinned;
                  }
                  if (a.last_access_unix_ms != b.last_access_unix_ms) {
                    return a.last_access_unix_ms > b.last_access_unix_ms;
                  }
                  return a.scoped_key < b.scoped_key;
                });
      U64 acc_bytes = 0ULL;
      const U64 q = (vi < vol_quotas.size()) ? vol_quotas[vi] : 0ULL;
      for (auto &meta : vec) {
        if (acc_bytes + meta.disk_bytes <= q) {
          acc_bytes += meta.disk_bytes;
          accepted_items.push_back(ScopedWithVol{.meta = meta, .vi = vi});
          accepted.push_back(std::move(meta));
        } else {
          stale_to_remove.push_back(
              session_path_for_scoped(meta.scoped_key, vi));
          ++quota_evicted_local;
          any_manifest_rewrite = true;
        }
      }
    }

    std::error_code ec;
    for (const auto &p : stale_to_remove) {
      std::filesystem::remove(p, ec);
    }

    {
      std::scoped_lock lock(state_mutex);
      stale_sessions_evicted += stale_evicted_local;
      cold_ttl_evictions += ttl_evicted_local;
      crc_errors += crc_err_local;
      lru_evictions += quota_evicted_local;
      std::vector<std::size_t> tick_order(accepted_items.size());
      for (std::size_t i = 0; i < accepted_items.size(); ++i) {
        tick_order[i] = i;
      }
      std::sort(tick_order.begin(), tick_order.end(),
                [&](std::size_t a, std::size_t b) {
                  return accepted_items[a].meta.last_access_unix_ms <
                         accepted_items[b].meta.last_access_unix_ms;
                });
      for (std::size_t idx : tick_order) {
        const auto &meta = accepted_items[idx].meta;
        const std::size_t vi = accepted_items[idx].vi;
        const auto fpath = session_path_for_scoped(meta.scoped_key, vi);
        const U32 mode_u32 = static_cast<U32>(meta.rope_scaling_mode);
        const U64 tier_hash =
            rope_scaling_tier_hash(meta.rope_scaling_mode, meta.rope_yarn_factor);
        if (const auto prev = sessions.find(meta.scoped_key);
            prev != sessions.end()) {
          const std::size_t pvi = prev->second.volume_idx;
          session_used_bytes -=
              std::min(session_used_bytes, prev->second.disk_bytes);
          if (pvi < volumes.size()) {
            volumes[pvi].session_used_bytes -=
                std::min(volumes[pvi].session_used_bytes, prev->second.disk_bytes);
          }
        }
        sessions[meta.scoped_key] = SessionEntry{
            .scoped_key = meta.scoped_key,
            .base_session_key = meta.content_key,
            .rope_scaling_mode = mode_u32,
            .rope_tier_hash = tier_hash,
            .file_path = fpath,
            .disk_bytes = meta.disk_bytes,
            .last_access_tick = ++clock_tick,
            .last_access_unix_ms = meta.last_access_unix_ms,
            .volume_idx = vi,
            .pinned = meta.pinned,
            .persisted_meta = meta,
        };
        session_used_bytes += meta.disk_bytes;
        if (vi < volumes.size()) {
          volumes[vi].session_used_bytes += meta.disk_bytes;
        }
      }
      persisted_sessions_loaded = accepted.size();
    }

    if (any_manifest_rewrite) {
      (void)save_manifest_impl();
    }
    return accepted;
  }

  void shutdown_impl() {
    {
      std::scoped_lock lock(queue_mutex);
      if (stopped) {
        return;
      }
      stopped = true;
      workers_stopping = true;
    }
    queue_cv.notify_all();
    for (auto &t : workers) {
      if (t.joinable()) {
        t.join();
      }
    }
    workers.clear();

    if (config.persist_on_shutdown) {
      (void)save_manifest_impl();
    }
    if (sparse_bridge) {
      std::scoped_lock bridge_lock(sparse_bridge->mu);
      sparse_bridge->owner = nullptr;
    }

    std::vector<std::filesystem::path> files_to_remove;
    {
      std::scoped_lock lock(state_mutex);
      if (page_fd >= 0) {
        ::close(page_fd);
        page_fd = -1;
      }
      // Transient per-PID page swap file is ALWAYS removed on shutdown.
      files_to_remove.push_back(page_file_path);
      if (!config.persist_on_shutdown) {
        for (const auto &[key, entry] : sessions) {
          (void)key;
          files_to_remove.push_back(entry.file_path);
        }
      }
      sessions.clear();
      page_slots.clear();
      free_page_slots.clear();
      page_used_bytes = 0ULL;
      session_used_bytes = 0ULL;
      active_page_blocks = 0ULL;
      for (auto &v : volumes) {
        v.page_used_bytes = 0ULL;
        v.session_used_bytes = 0ULL;
        v.ready = false;
      }
      ready = false;
    }

    std::error_code ec;
    for (const auto &p : files_to_remove) {
      std::filesystem::remove(p, ec);
    }

    {
      std::scoped_lock lock(active_instances_mutex());
      active_instance_prefixes().erase(instance_prefix);
    }
  }

  U64 cleanup_orphans_in_dir(const std::filesystem::path &dir) {
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec)) {
      return 0ULL;
    }
    U64 removed = 0ULL;
    for (const auto &dir_entry :
         std::filesystem::directory_iterator(dir, ec)) {
      if (ec) {
        break;
      }
      if (!dir_entry.is_regular_file(ec)) {
        continue;
      }
      const std::string fname = dir_entry.path().filename().string();
      pid_t owner_pid = 0;
      std::string owner_prefix;
      if (parse_kvmem_filename_owner(fname, owner_pid, owner_prefix)) {
        if (owner_prefix == instance_prefix) {
          continue;
        }
        bool is_live = false;
        if (owner_pid == ::getpid()) {
          std::scoped_lock lock(active_instances_mutex());
          is_live = active_instance_prefixes().contains(owner_prefix);
        } else {
          is_live = is_pid_alive(owner_pid);
        }
        if (!is_live) {
          if (std::filesystem::remove(dir_entry.path(), ec)) {
            ++removed;
          }
        }
        continue;
      }
      // Clean abandoned `.kvmem.<pid>.<seq>.tmp` staging files from crashed
      // processes without ever touching finished `psess_*.kvsc` or
      // `manifest.v2.bin` files.
      if (parse_kvmem_tmp_owner(fname, owner_pid)) {
        if (owner_pid != ::getpid() && !is_pid_alive(owner_pid)) {
          if (std::filesystem::remove(dir_entry.path(), ec)) {
            ++removed;
          }
        }
      }
    }
    return removed;
  }

  U64 cleanup_orphans_impl() {
    U64 removed = 0ULL;
    for (const auto &v : volumes) {
      if (v.mounted) {
        removed += cleanup_orphans_in_dir(v.root_dir);
      }
    }
    return removed;
  }

  // Must be called with state_mutex held.
  bool evict_lru_on_volume_locked(
      std::size_t vi, U64 needed_bytes,
      std::vector<U64> &evicted_page_slot_ids,
      std::vector<std::filesystem::path> &unlink_paths,
      std::optional<U64> skip_session_key = std::nullopt) {
    if (vi >= volumes.size() || !volumes[vi].ready ||
        needed_bytes > volumes[vi].quota_bytes) {
      return false;
    }
    auto &vol = volumes[vi];
    while (vol.page_used_bytes + vol.session_used_bytes + needed_bytes >
           vol.quota_bytes) {
      bool found_page = false;
      U64 oldest_page_slot = 0;
      U64 oldest_page_tick = std::numeric_limits<U64>::max();
      if (vi == page_volume_idx) {
        for (const auto &s : page_slots) {
          if (s.occupied && s.last_access_tick < oldest_page_tick) {
            oldest_page_tick = s.last_access_tick;
            oldest_page_slot = s.slot_id;
            found_page = true;
          }
        }
      }

      bool found_session = false;
      bool found_unpinned_session = false;
      U64 oldest_sess_key = 0;
      U64 oldest_sess_tick = std::numeric_limits<U64>::max();
      for (const auto &[key, entry] : sessions) {
        if (entry.volume_idx != vi) {
          continue;
        }
        if (skip_session_key && key == *skip_session_key) {
          continue;
        }
        const bool is_pinned = entry.pinned;
        if (found_unpinned_session && is_pinned) {
          continue;
        }
        if ((!found_unpinned_session && !is_pinned) ||
            entry.last_access_tick < oldest_sess_tick) {
          if (!is_pinned) {
            found_unpinned_session = true;
          }
          oldest_sess_tick = entry.last_access_tick;
          oldest_sess_key = key;
          found_session = true;
        }
      }

      if (!found_page && !found_session) {
        return false;
      }

      const bool evict_page =
          found_page && (!found_session || oldest_page_tick <= oldest_sess_tick);
      if (evict_page) {
        auto &slot = page_slots[static_cast<std::size_t>(oldest_page_slot)];
        slot.occupied = false;
        ++slot.generation;
        page_used_bytes -= std::min(page_used_bytes, slot.disk_bytes);
        vol.page_used_bytes -= std::min(vol.page_used_bytes, slot.disk_bytes);
        slot.disk_bytes = 0ULL;
        slot.payload_bytes = 0U;
        slot.crc32 = 0U;
        if (active_page_blocks > 0ULL) {
          --active_page_blocks;
        }
        free_page_slots.push_back(oldest_page_slot);
        evicted_page_slot_ids.push_back(oldest_page_slot);
        ++lru_evictions;
      } else {
        auto it = sessions.find(oldest_sess_key);
        if (it != sessions.end()) {
          session_used_bytes -=
              std::min(session_used_bytes, it->second.disk_bytes);
          vol.session_used_bytes -=
              std::min(vol.session_used_bytes, it->second.disk_bytes);
          unlink_paths.push_back(it->second.file_path);
          sessions.erase(it);
          vol.manifest_dirty = true;
          ++lru_evictions;
        }
      }
    }
    return true;
  }

  // Must be called with state_mutex held.
  bool evict_lru_for_bytes_locked(
      U64 needed_bytes, std::vector<U64> &evicted_page_slot_ids,
      std::vector<std::filesystem::path> &unlink_paths,
      std::optional<U64> skip_session_key = std::nullopt) {
    return evict_lru_on_volume_locked(page_volume_idx, needed_bytes,
                                      evicted_page_slot_ids, unlink_paths,
                                      skip_session_key);
  }

  void post_eviction_cleanup(
      const std::vector<U64> &evicted_page_slot_ids,
      const std::vector<std::filesystem::path> &unlink_paths) {
    std::error_code ec;
    for (const auto &p : unlink_paths) {
      std::filesystem::remove(p, ec);
    }
    PageEvictionCallback cb;
    {
      std::scoped_lock lock(state_mutex);
      cb = page_eviction_cb;
    }
    if (cb) {
      for (U64 slot_id : evicted_page_slot_ids) {
        cb(slot_id);
      }
    }
  }

  NvmePageHandle write_page_block_impl(std::span<const std::byte> data,
                                       RopeScalingMode rope_mode,
                                       double rope_yarn_factor) {
    if (data.empty() || data.size() > std::numeric_limits<U32>::max()) {
      return NvmePageHandle{};
    }

    U64 slot_id = NvmePageHandle::kInvalidSlot;
    U64 generation = 0;
    U64 offset = 0;
    U64 stride = 0;
    int fd = -1;
    std::vector<U64> evicted_slots;
    std::vector<std::filesystem::path> unlink_paths;

    const U32 payload_size = static_cast<U32>(data.size());
    const U32 payload_crc = NvmeKvTier::crc32(data);
    const U32 mode_u32 = static_cast<U32>(rope_mode);
    const U64 tier_hash = rope_scaling_tier_hash(rope_mode, rope_yarn_factor);

    {
      std::scoped_lock lock(state_mutex);
      if (!ready || page_fd < 0) {
        return NvmePageHandle{};
      }
      const U64 required_stride =
          align_up(sizeof(PageBlockDiskHeader) + U64(payload_size), kAlign);
      if (slot_stride_bytes == 0ULL) {
        slot_stride_bytes = required_stride;
      } else if (required_stride > slot_stride_bytes) {
        return NvmePageHandle{};
      }
      stride = slot_stride_bytes;
      if (!evict_lru_for_bytes_locked(stride, evicted_slots, unlink_paths)) {
        return NvmePageHandle{};
      }
      if (!free_page_slots.empty()) {
        slot_id = free_page_slots.back();
        free_page_slots.pop_back();
        auto &entry = page_slots[static_cast<std::size_t>(slot_id)];
        ++entry.generation;
        generation = entry.generation;
        offset = slot_id * stride;
        entry.byte_offset = offset;
      } else {
        slot_id = static_cast<U64>(page_slots.size());
        generation = 1ULL;
        offset = slot_id * stride;
        PageSlotEntry entry;
        entry.slot_id = slot_id;
        entry.generation = generation;
        entry.byte_offset = offset;
        page_slots.push_back(entry);
      }
      auto &entry = page_slots[static_cast<std::size_t>(slot_id)];
      entry.occupied = true;
      entry.payload_bytes = payload_size;
      entry.crc32 = payload_crc;
      entry.rope_scaling_mode = mode_u32;
      entry.rope_tier_hash = tier_hash;
      entry.disk_bytes = stride;
      entry.last_access_tick = ++clock_tick;
      page_used_bytes += stride;
      if (page_volume_idx < volumes.size()) {
        volumes[page_volume_idx].page_used_bytes += stride;
      }
      ++active_page_blocks;
      fd = page_fd;
    }

    post_eviction_cleanup(evicted_slots, unlink_paths);

    // Format 4 KiB-aligned disk block (header + payload + zero tail).
    AlignedByteBuffer io_buf(static_cast<std::size_t>(stride),
                             AlignedByteBuffer::InitMode::Uninitialized);
    PageBlockDiskHeader hdr;
    hdr.magic = kPageMagic;
    hdr.version = kPageFormatVersion;
    hdr.slot_id = slot_id;
    hdr.generation = generation;
    hdr.payload_bytes = payload_size;
    hdr.payload_crc32 = payload_crc;
    hdr.rope_scaling_mode = mode_u32;
    hdr.rope_tier_hash = tier_hash;
    hdr.header_crc32 = compute_page_header_crc(hdr);

    std::memcpy(io_buf.data(), &hdr, sizeof(hdr));
    std::memcpy(io_buf.data() + sizeof(hdr), data.data(), payload_size);
    const std::size_t used_block_bytes = sizeof(hdr) + payload_size;
    if (io_buf.size() > used_block_bytes) {
      std::memset(io_buf.data() + used_block_bytes, 0,
                  io_buf.size() - used_block_bytes);
    }

    const bool ok = pwrite_all(fd, io_buf.data(), static_cast<std::size_t>(stride),
                               static_cast<off_t>(offset));
    if (!ok) {
      std::scoped_lock lock(state_mutex);
      if (slot_id < page_slots.size()) {
        auto &entry = page_slots[static_cast<std::size_t>(slot_id)];
        if (entry.occupied && entry.generation == generation) {
          entry.occupied = false;
          ++entry.generation;
          page_used_bytes -= std::min(page_used_bytes, entry.disk_bytes);
          if (page_volume_idx < volumes.size()) {
            volumes[page_volume_idx].page_used_bytes -= std::min(
                volumes[page_volume_idx].page_used_bytes, entry.disk_bytes);
          }
          entry.disk_bytes = 0ULL;
          if (active_page_blocks > 0ULL) {
            --active_page_blocks;
          }
          free_page_slots.push_back(slot_id);
        }
      }
      return NvmePageHandle{};
    }

    {
      std::scoped_lock lock(state_mutex);
      page_bytes_written += stride;
    }

    NvmePageHandle handle;
    handle.slot_id = slot_id;
    handle.generation = generation;
    handle.byte_offset = offset;
    handle.byte_size = payload_size;
    handle.crc32 = payload_crc;
    handle.rope_tier_hash = tier_hash;
    return handle;
  }

  NvmePageHandle write_preframed_page_block_impl(
      NvmePreframedPageBuffer &buf, U32 payload_crc, RopeScalingMode rope_mode,
      double rope_yarn_factor) {
    static_assert(sizeof(PageBlockDiskHeader) ==
                  NvmePreframedPageBuffer::kHeaderBytes);
    if (!buf.valid() || buf.payload_bytes() == 0U) {
      return NvmePageHandle{};
    }

    const U32 payload_size = buf.payload_bytes();
    const U64 expected_stride =
        align_up(sizeof(PageBlockDiskHeader) + U64(payload_size), kAlign);
    if (buf.framed_bytes() != expected_stride) {
      return write_page_block_impl({buf.payload_data(), payload_size},
                                   rope_mode, rope_yarn_factor);
    }

    U64 slot_id = NvmePageHandle::kInvalidSlot;
    U64 generation = 0;
    U64 offset = 0;
    U64 stride = 0;
    int fd = -1;
    std::vector<U64> evicted_slots;
    std::vector<std::filesystem::path> unlink_paths;

    const U32 mode_u32 = static_cast<U32>(rope_mode);
    const U64 tier_hash = rope_scaling_tier_hash(rope_mode, rope_yarn_factor);

    {
      std::scoped_lock lock(state_mutex);
      if (!ready || page_fd < 0) {
        return NvmePageHandle{};
      }
      if (slot_stride_bytes == 0ULL) {
        slot_stride_bytes = expected_stride;
      } else if (expected_stride != slot_stride_bytes) {
        // Fallback if custom fixed page_block_bytes differs from expected_stride.
      }
      stride = slot_stride_bytes;
      if (stride != expected_stride) {
        // Unlock and reuse padded staging path.
        fd = -2;
      } else {
        if (!evict_lru_for_bytes_locked(stride, evicted_slots, unlink_paths)) {
          return NvmePageHandle{};
        }
        if (!free_page_slots.empty()) {
          slot_id = free_page_slots.back();
          free_page_slots.pop_back();
          auto &entry = page_slots[static_cast<std::size_t>(slot_id)];
          ++entry.generation;
          generation = entry.generation;
          offset = slot_id * stride;
          entry.byte_offset = offset;
        } else {
          slot_id = static_cast<U64>(page_slots.size());
          generation = 1ULL;
          offset = slot_id * stride;
          PageSlotEntry entry;
          entry.slot_id = slot_id;
          entry.generation = generation;
          entry.byte_offset = offset;
          page_slots.push_back(entry);
        }
        auto &entry = page_slots[static_cast<std::size_t>(slot_id)];
        entry.occupied = true;
        entry.payload_bytes = payload_size;
        entry.crc32 = payload_crc;
        entry.rope_scaling_mode = mode_u32;
        entry.rope_tier_hash = tier_hash;
        entry.disk_bytes = stride;
        entry.last_access_tick = ++clock_tick;
        page_used_bytes += stride;
        if (page_volume_idx < volumes.size()) {
          volumes[page_volume_idx].page_used_bytes += stride;
        }
        ++active_page_blocks;
        fd = page_fd;
      }
    }

    if (fd == -2) {
      return write_page_block_impl({buf.payload_data(), payload_size},
                                   rope_mode, rope_yarn_factor);
    }

    post_eviction_cleanup(evicted_slots, unlink_paths);

    PageBlockDiskHeader hdr;
    hdr.magic = kPageMagic;
    hdr.version = kPageFormatVersion;
    hdr.slot_id = slot_id;
    hdr.generation = generation;
    hdr.payload_bytes = payload_size;
    hdr.payload_crc32 = payload_crc;
    hdr.rope_scaling_mode = mode_u32;
    hdr.rope_tier_hash = tier_hash;
    hdr.header_crc32 = compute_page_header_crc(hdr);
    std::memcpy(buf.raw_data(), &hdr, sizeof(hdr));

    const bool ok = pwrite_all(fd, buf.raw_data(), static_cast<std::size_t>(stride),
                               static_cast<off_t>(offset));
    if (!ok) {
      std::scoped_lock lock(state_mutex);
      if (slot_id < page_slots.size()) {
        auto &entry = page_slots[static_cast<std::size_t>(slot_id)];
        if (entry.occupied && entry.generation == generation) {
          entry.occupied = false;
          ++entry.generation;
          page_used_bytes -= std::min(page_used_bytes, entry.disk_bytes);
          if (page_volume_idx < volumes.size()) {
            volumes[page_volume_idx].page_used_bytes -= std::min(
                volumes[page_volume_idx].page_used_bytes, entry.disk_bytes);
          }
          entry.disk_bytes = 0ULL;
          if (active_page_blocks > 0ULL) {
            --active_page_blocks;
          }
          free_page_slots.push_back(slot_id);
        }
      }
      return NvmePageHandle{};
    }

    {
      std::scoped_lock lock(state_mutex);
      page_bytes_written += stride;
    }

    NvmePageHandle handle;
    handle.slot_id = slot_id;
    handle.generation = generation;
    handle.byte_offset = offset;
    handle.byte_size = payload_size;
    handle.crc32 = payload_crc;
    handle.rope_tier_hash = tier_hash;
    return handle;
  }

  bool read_page_block_zerocopy_impl(
      const NvmePageHandle &handle,
      const std::function<void(std::span<const std::byte>)> &consumer,
      std::optional<RopeScalingMode> expected_rope_mode,
      double expected_yarn_factor) {
    if (!handle.valid() || !consumer) {
      return false;
    }

    const std::optional<U64> expected_hash =
        expected_rope_mode.has_value()
            ? std::optional<U64>(rope_scaling_tier_hash(*expected_rope_mode,
                                                        expected_yarn_factor))
            : std::nullopt;
    if (expected_hash.has_value() && handle.rope_tier_hash != *expected_hash) {
      // Distinct YaRN tier: reject cleanly without invalidating disk slot.
      return false;
    }

    U64 stride = 0;
    U64 offset = 0;
    U64 entry_tier_hash = 0;
    U32 entry_rope_mode = 0;
    int fd = -1;
    {
      std::scoped_lock lock(state_mutex);
      if (!ready || page_fd < 0 || handle.slot_id >= page_slots.size()) {
        return false;
      }
      auto &entry = page_slots[static_cast<std::size_t>(handle.slot_id)];
      if (!entry.occupied || entry.generation != handle.generation ||
          entry.payload_bytes != handle.byte_size ||
          entry.byte_offset != handle.byte_offset) {
        return false;
      }
      if (expected_hash.has_value() &&
          (entry.rope_tier_hash != *expected_hash ||
           entry.rope_scaling_mode != static_cast<U32>(*expected_rope_mode))) {
        return false;
      }
      if (handle.rope_tier_hash != 0ULL &&
          entry.rope_tier_hash != handle.rope_tier_hash) {
        return false;
      }
      stride = entry.disk_bytes;
      offset = entry.byte_offset;
      entry_tier_hash = entry.rope_tier_hash;
      entry_rope_mode = entry.rope_scaling_mode;
      entry.last_access_tick = ++clock_tick;
      fd = page_fd;
    }

    if (stride < sizeof(PageBlockDiskHeader) + U64(handle.byte_size)) {
      return false;
    }

    AlignedByteBuffer io_buf(static_cast<std::size_t>(stride),
                             AlignedByteBuffer::InitMode::Uninitialized);
    if (!pread_all(fd, io_buf.data(), static_cast<std::size_t>(stride),
                   static_cast<off_t>(offset))) {
      return false;
    }

    PageBlockDiskHeader hdr;
    std::memcpy(&hdr, io_buf.data(), sizeof(hdr));
    const bool header_ok =
        hdr.magic == kPageMagic && hdr.version == kPageFormatVersion &&
        hdr.slot_id == handle.slot_id && hdr.generation == handle.generation &&
        hdr.payload_bytes == handle.byte_size &&
        hdr.rope_tier_hash == entry_tier_hash &&
        hdr.rope_scaling_mode == entry_rope_mode &&
        hdr.header_crc32 == compute_page_header_crc(hdr);

    const auto payload_span =
        std::span<const std::byte>(io_buf.data() + sizeof(hdr), handle.byte_size);
    bool payload_ok = false;
    if (header_ok) {
      const U32 actual_crc = NvmeKvTier::crc32(payload_span);
      payload_ok = (actual_crc == hdr.payload_crc32 && actual_crc == handle.crc32);
    }

    if (!header_ok || !payload_ok) {
      // Safe graceful degradation on CRC corruption: invalidate slot and report
      // failure without throwing or exposing corrupted KV bytes.
      PageEvictionCallback cb;
      {
        std::scoped_lock lock(state_mutex);
        ++crc_errors;
        if (handle.slot_id < page_slots.size()) {
          auto &entry = page_slots[static_cast<std::size_t>(handle.slot_id)];
          if (entry.occupied && entry.generation == handle.generation) {
            entry.occupied = false;
            ++entry.generation;
            page_used_bytes -= std::min(page_used_bytes, entry.disk_bytes);
            if (page_volume_idx < volumes.size()) {
              volumes[page_volume_idx].page_used_bytes -= std::min(
                  volumes[page_volume_idx].page_used_bytes, entry.disk_bytes);
            }
            entry.disk_bytes = 0ULL;
            if (active_page_blocks > 0ULL) {
              --active_page_blocks;
            }
            free_page_slots.push_back(handle.slot_id);
          }
        }
        cb = page_eviction_cb;
      }
      if (cb) {
        cb(handle.slot_id);
      }
      return false;
    }

    consumer(payload_span);
    {
      std::scoped_lock lock(state_mutex);
      total_bytes_read += stride;
      ++page_recalls;
    }
    return true;
  }

  bool read_page_block_impl(const NvmePageHandle &handle,
                            std::span<std::byte> dst,
                            std::optional<RopeScalingMode> expected_rope_mode,
                            double expected_yarn_factor) {
    if (!handle.valid() || dst.size() < handle.byte_size) {
      return false;
    }
    return read_page_block_zerocopy_impl(
        handle,
        [dst](std::span<const std::byte> payload) {
          std::memcpy(dst.data(), payload.data(), payload.size());
        },
        expected_rope_mode, expected_yarn_factor);
  }

  // Must be called with state_mutex held.
  std::optional<std::size_t>
  choose_session_volume_locked(U64 total_file_bytes, U64 scoped_key) const {
    const auto existing_it = sessions.find(scoped_key);
    const auto existing_on_vol = [&](std::size_t vi) -> U64 {
      if (existing_it != sessions.end() && existing_it->second.volume_idx == vi) {
        return existing_it->second.disk_bytes;
      }
      return 0ULL;
    };

    // Pass 1: priority order — pick the highest-priority ready volume that fits
    // without evicting anything.
    for (std::size_t vi = 0; vi < volumes.size(); ++vi) {
      const auto &vol = volumes[vi];
      if (!vol.ready || total_file_bytes > vol.quota_bytes) {
        continue;
      }
      const U64 existing = existing_on_vol(vi);
      const U64 net =
          (total_file_bytes > existing) ? (total_file_bytes - existing) : 0ULL;
      if (vol.page_used_bytes + vol.session_used_bytes + net <= vol.quota_bytes) {
        return vi;
      }
    }

    // Pass 2: all ready volumes need eviction — choose the eligible volume with
    // the oldest evictable item (preferring volumes that have unpinned victims).
    std::optional<std::size_t> best_vi;
    bool best_has_unpinned = false;
    U64 best_tick = std::numeric_limits<U64>::max();
    for (std::size_t vi = 0; vi < volumes.size(); ++vi) {
      const auto &vol = volumes[vi];
      if (!vol.ready || total_file_bytes > vol.quota_bytes) {
        continue;
      }
      bool vol_has_unpinned = false;
      U64 vol_oldest_unpinned_tick = std::numeric_limits<U64>::max();
      U64 vol_oldest_any_tick = std::numeric_limits<U64>::max();
      if (vi == page_volume_idx) {
        for (const auto &s : page_slots) {
          if (s.occupied) {
            vol_has_unpinned = true;
            vol_oldest_unpinned_tick =
                std::min(vol_oldest_unpinned_tick, s.last_access_tick);
            vol_oldest_any_tick =
                std::min(vol_oldest_any_tick, s.last_access_tick);
          }
        }
      }
      for (const auto &[key, entry] : sessions) {
        if (entry.volume_idx != vi || key == scoped_key) {
          continue;
        }
        vol_oldest_any_tick =
            std::min(vol_oldest_any_tick, entry.last_access_tick);
        if (!entry.pinned) {
          vol_has_unpinned = true;
          vol_oldest_unpinned_tick =
              std::min(vol_oldest_unpinned_tick, entry.last_access_tick);
        }
      }
      const U64 cmp_tick =
          vol_has_unpinned ? vol_oldest_unpinned_tick : vol_oldest_any_tick;
      if (!best_vi.has_value() ||
          (!best_has_unpinned && vol_has_unpinned) ||
          (best_has_unpinned == vol_has_unpinned && cmp_tick < best_tick)) {
        best_vi = vi;
        best_has_unpinned = vol_has_unpinned;
        best_tick = cmp_tick;
      }
    }
    return best_vi;
  }

  bool write_session_impl(U64 session_key,
                          const NvmeSessionCheckpointData &data) {
    const U64 scoped_key = NvmeKvTier::scoped_session_key(
        session_key, data.rope_scaling_mode, data.rope_yarn_factor);
    const U32 mode_u32 = static_cast<U32>(data.rope_scaling_mode);
    const U64 tier_hash =
        rope_scaling_tier_hash(data.rope_scaling_mode, data.rope_yarn_factor);
    const double clamped_factor =
        (std::isfinite(data.rope_yarn_factor) && data.rope_yarn_factor > 0.0)
            ? data.rope_yarn_factor
            : 1.0;

    const auto kv_pages = data.kv_pages_span();
    const auto gdn_slab = data.gdn_uma_slab_span();
    const U64 prompt_bytes =
        static_cast<U64>(data.prompt_tokens.size()) * sizeof(U32);
    const U64 rope_pos_bytes =
        static_cast<U64>(data.kv_page_rope_positions.size()) * sizeof(U32);
    const bool use_v3 =
        data.kv_pages_layer_major && data.kv_layer_count > 0U &&
        data.kv_page_layer_bytes > 0U && data.kv_page_count > 0U &&
        data.kv_layer_stride_bytes >=
            U64(data.kv_page_count) * data.kv_page_layer_bytes &&
        kv_pages.size() ==
            U64(data.kv_layer_count) * data.kv_layer_stride_bytes;
    const U64 meta_bytes = static_cast<U64>(data.execution_identity.size()) +
                           prompt_bytes +
                           static_cast<U64>(data.user_metadata.size());
    const U64 slice_crc_count =
        use_v3 ? (U64(data.kv_layer_count) * U64(data.kv_page_count)) : 0ULL;
    const U64 slice_crc_bytes = slice_crc_count * sizeof(U32);
    const U64 v3_non_kv_offset = use_v3 ? align_up(kAlign + meta_bytes, kAlign) : 0ULL;
    const U64 v3_non_kv_bytes =
        use_v3 ? (static_cast<U64>(gdn_slab.size()) +
                  static_cast<U64>(data.mtp_kv_blob.size()) +
                  static_cast<U64>(data.mtp_pending_trunk.size()) +
                  static_cast<U64>(data.anchor_logits.size()) +
                  rope_pos_bytes + slice_crc_bytes)
               : 0ULL;
    const U64 v3_kv_data_offset =
        use_v3 ? align_up(v3_non_kv_offset + v3_non_kv_bytes, kAlign) : 0ULL;
    const U64 v3_kv_data_bytes = use_v3 ? static_cast<U64>(kv_pages.size()) : 0ULL;
    const U64 payload_bytes =
        use_v3 ? (v3_kv_data_offset + v3_kv_data_bytes - kAlign)
               : (meta_bytes + static_cast<U64>(kv_pages.size()) +
                  static_cast<U64>(gdn_slab.size()) +
                  static_cast<U64>(data.mtp_kv_blob.size()) +
                  static_cast<U64>(data.mtp_pending_trunk.size()) +
                  static_cast<U64>(data.anchor_logits.size()) +
                  rope_pos_bytes);
    const U64 total_file_bytes = kAlign + align_up(payload_bytes, kAlign);

    std::size_t target_vi = 0;
    std::filesystem::path final_path;
    std::filesystem::path tmp_path;
    std::vector<U64> evicted_slots;
    std::vector<std::filesystem::path> unlink_paths;

    {
      std::scoped_lock lock(state_mutex);
      if (!ready) {
        return false;
      }
      if (sparse_bridge) {
        std::scoped_lock bridge_lock(sparse_bridge->mu);
        sparse_bridge->owner = this;
      }
      const auto chosen_vi = choose_session_volume_locked(total_file_bytes, scoped_key);
      if (!chosen_vi.has_value()) {
        return false;
      }
      target_vi = *chosen_vi;
      U64 existing_on_vi = 0ULL;
      if (const auto it = sessions.find(scoped_key);
          it != sessions.end() && it->second.volume_idx == target_vi) {
        existing_on_vi = it->second.disk_bytes;
      }
      const U64 net_needed =
          (total_file_bytes > existing_on_vi)
              ? (total_file_bytes - existing_on_vi)
              : 0ULL;
      if (net_needed > 0ULL &&
          !evict_lru_on_volume_locked(target_vi, net_needed, evicted_slots,
                                      unlink_paths, scoped_key)) {
        return false;
      }
      final_path = session_path_for_scoped(scoped_key, target_vi);
      const U64 tmp_id =
          tmp_file_seq.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
      tmp_path = final_path;
      tmp_path += ".kvmem." + std::to_string(::getpid()) + "." +
                  std::to_string(tmp_id) + ".tmp";
    }

    post_eviction_cleanup(evicted_slots, unlink_paths);

    // Serialize into one 4 KiB-aligned buffer for single direct F_NOCACHE write.
    // v2 payload layout places (execution_identity, prompt_tokens, user_metadata)
    // immediately after the 4 KiB header so startup crash rebuild reads ONLY
    // the leading metadata pages without touching multi-GB KV/GDN/MTP blobs.
    // v3 layer-major layout separates non-KV slab + per-(layer,page) CRC32
    // table from the 4 KiB-aligned layer-major KV section for sparse restore.
    AlignedByteBuffer io_buf(static_cast<std::size_t>(total_file_bytes),
                             AlignedByteBuffer::InitMode::Uninitialized);
    std::memset(io_buf.data(), 0, kAlign);
    std::byte *cursor = io_buf.data() + kAlign;
    const auto append_bytes = [&](const void *src, std::size_t n) {
      if (n > 0U) {
        std::memcpy(cursor, src, n);
        cursor += n;
      }
    };
    append_bytes(data.execution_identity.data(), data.execution_identity.size());
    append_bytes(data.prompt_tokens.data(), static_cast<std::size_t>(prompt_bytes));
    append_bytes(data.user_metadata.data(), data.user_metadata.size());
    U32 payload_crc = 0U;
    SessionDiskHeaderV3Ext v3_ext{};
    if (use_v3) {
      const std::size_t meta_end = kAlign + static_cast<std::size_t>(meta_bytes);
      if (v3_non_kv_offset > meta_end) {
        std::memset(io_buf.data() + meta_end, 0,
                    static_cast<std::size_t>(v3_non_kv_offset) - meta_end);
      }
      cursor = io_buf.data() + v3_non_kv_offset;
      append_bytes(gdn_slab.data(), gdn_slab.size());
      append_bytes(data.mtp_kv_blob.data(), data.mtp_kv_blob.size());
      append_bytes(data.mtp_pending_trunk.data(), data.mtp_pending_trunk.size());
      append_bytes(data.anchor_logits.data(), data.anchor_logits.size());
      append_bytes(data.kv_page_rope_positions.data(),
                   static_cast<std::size_t>(rope_pos_bytes));
      std::byte *crc_table_dst = cursor;
      std::vector<U32> slice_crcs(static_cast<std::size_t>(slice_crc_count), 0U);
      const U32 n_layers = data.kv_layer_count;
      const U32 n_pages = data.kv_page_count;
      const U64 slice_b = data.kv_page_layer_bytes;
      const U64 stride_b = data.kv_layer_stride_bytes;
      const std::byte *kv_src = kv_pages.data();
      U32 *crcs_ptr = slice_crcs.data();
#if defined(__APPLE__)
      dispatch_apply(n_layers,
                     dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     ^(std::size_t li) {
                       const std::byte *lbase = kv_src + U64(li) * stride_b;
                       U32 *lout = crcs_ptr + U64(li) * n_pages;
                       for (U32 pi = 0U; pi < n_pages; ++pi) {
                         lout[pi] = NvmeKvTier::crc32(std::span<const std::byte>(
                             lbase + U64(pi) * slice_b,
                             static_cast<std::size_t>(slice_b)));
                       }
                     });
#else
      for (U32 li = 0U; li < n_layers; ++li) {
        const std::byte *lbase = kv_src + U64(li) * stride_b;
        U32 *lout = crcs_ptr + U64(li) * n_pages;
        for (U32 pi = 0U; pi < n_pages; ++pi) {
          lout[pi] = NvmeKvTier::crc32(std::span<const std::byte>(
              lbase + U64(pi) * slice_b, static_cast<std::size_t>(slice_b)));
        }
      }
#endif
      std::memcpy(crc_table_dst, slice_crcs.data(),
                  static_cast<std::size_t>(slice_crc_bytes));
      cursor += slice_crc_bytes;
      const std::size_t non_kv_end =
          static_cast<std::size_t>(v3_non_kv_offset + v3_non_kv_bytes);
      if (v3_kv_data_offset > non_kv_end) {
        std::memset(io_buf.data() + non_kv_end, 0,
                    static_cast<std::size_t>(v3_kv_data_offset) - non_kv_end);
      }
      cursor = io_buf.data() + v3_kv_data_offset;
      append_bytes(kv_pages.data(), kv_pages.size());
      const std::size_t payload_end =
          kAlign + static_cast<std::size_t>(payload_bytes);
      if (io_buf.size() > payload_end) {
        std::memset(io_buf.data() + payload_end, 0, io_buf.size() - payload_end);
      }
      const U32 meta_crc = NvmeKvTier::crc32(std::span<const std::byte>(
          io_buf.data() + kAlign, static_cast<std::size_t>(meta_bytes)));
      const U32 non_kv_crc = NvmeKvTier::crc32(std::span<const std::byte>(
          io_buf.data() + v3_non_kv_offset,
          static_cast<std::size_t>(v3_non_kv_bytes)));
      v3_ext.ext_magic = kSessionV3ExtMagic;
      v3_ext.kv_layer_count = data.kv_layer_count;
      v3_ext.kv_page_layer_bytes = data.kv_page_layer_bytes;
      v3_ext.kv_layer_stride_bytes = data.kv_layer_stride_bytes;
      v3_ext.non_kv_offset = v3_non_kv_offset;
      v3_ext.non_kv_bytes = v3_non_kv_bytes;
      v3_ext.kv_data_offset = v3_kv_data_offset;
      v3_ext.kv_data_bytes = v3_kv_data_bytes;
      v3_ext.meta_crc32 = meta_crc;
      v3_ext.non_kv_crc32 = non_kv_crc;
      v3_ext.ext_crc32 = compute_session_v3_ext_crc(v3_ext);
      payload_crc = meta_crc ^ non_kv_crc;
    } else {
      append_bytes(kv_pages.data(), kv_pages.size());
      append_bytes(gdn_slab.data(), gdn_slab.size());
      append_bytes(data.mtp_kv_blob.data(), data.mtp_kv_blob.size());
      append_bytes(data.mtp_pending_trunk.data(), data.mtp_pending_trunk.size());
      append_bytes(data.anchor_logits.data(), data.anchor_logits.size());
      append_bytes(data.kv_page_rope_positions.data(),
                   static_cast<std::size_t>(rope_pos_bytes));
      const std::size_t payload_end =
          kAlign + static_cast<std::size_t>(payload_bytes);
      if (io_buf.size() > payload_end) {
        std::memset(io_buf.data() + payload_end, 0, io_buf.size() - payload_end);
      }
      payload_crc = NvmeKvTier::crc32(std::span<const std::byte>(
          io_buf.data() + kAlign, static_cast<std::size_t>(payload_bytes)));
    }
    const U64 now_ms = unix_now_ms();
    const bool has_mtp_payload = !data.mtp_kv_blob.empty();

    SessionDiskHeader hdr;
    hdr.magic = kSessionMagic;
    hdr.version = use_v3 ? kSessionFormatVersionV3 : kSessionFormatVersion;
    hdr.session_key = session_key;
    hdr.prompt_hash = data.prompt_hash;
    hdr.position = data.position;
    hdr.logical_rope_tokens = data.logical_rope_tokens;
    hdr.active_kv_tokens = data.active_kv_tokens;
    hdr.kv_page_count = data.kv_page_count;
    hdr.kv_page_bytes = data.kv_page_bytes;
    hdr.mtp_tokens = data.mtp_tokens;
    hdr.mtp_kv_page_count = data.mtp_kv_page_count;
    hdr.mtp_kv_page_bytes = data.mtp_kv_page_bytes;
    hdr.sampled_token = data.sampled_token;
    hdr.flags = pack_session_flags(data.has_anchor_logits, data.pinned,
                                   has_mtp_payload, data.checkpoint_kind);
    hdr.identity_bytes = static_cast<U32>(data.execution_identity.size());
    hdr.prompt_token_count = static_cast<U32>(data.prompt_tokens.size());
    hdr.kv_pages_blob_bytes = static_cast<U64>(kv_pages.size());
    hdr.gdn_uma_slab_bytes = static_cast<U64>(gdn_slab.size());
    hdr.mtp_kv_blob_bytes = static_cast<U64>(data.mtp_kv_blob.size());
    hdr.mtp_pending_trunk_bytes = static_cast<U64>(data.mtp_pending_trunk.size());
    hdr.anchor_logits_bytes = static_cast<U64>(data.anchor_logits.size());
    hdr.user_metadata_bytes = static_cast<U64>(data.user_metadata.size());
    hdr.total_payload_bytes = payload_bytes;
    hdr.rope_scaling_mode = mode_u32;
    hdr.rope_tier_hash = tier_hash;
    hdr.rope_yarn_factor = clamped_factor;
    hdr.payload_crc32 = payload_crc;
    hdr.kv_page_rope_pos_count =
        static_cast<U32>(data.kv_page_rope_positions.size());
    hdr.session_id_hash = data.session_id_hash;
    hdr.last_access_unix_ms = now_ms;
    hdr.header_crc32 = compute_session_header_crc_v2(hdr);
    std::memcpy(io_buf.data(), &hdr, sizeof(hdr));
    if (use_v3) {
      std::memcpy(io_buf.data() + kSessionV3ExtOffset, &v3_ext, sizeof(v3_ext));
    }

    const int fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
      return false;
    }
    set_nocache(fd);
    bool write_ok = pwrite_all(
        fd, io_buf.data(), static_cast<std::size_t>(total_file_bytes), 0);
    if (write_ok && config.persist_on_shutdown) {
      write_ok = (::fsync(fd) == 0);
    }
    ::close(fd);
    if (!write_ok) {
      std::error_code ec;
      std::filesystem::remove(tmp_path, ec);
      return false;
    }

    std::optional<NvmePersistedSessionMeta> meta_opt;
    if (config.persist_on_shutdown) {
      NvmePersistedSessionMeta meta{};
      meta.content_key = session_key;
      meta.scoped_key = scoped_key;
      meta.session_id_hash = data.session_id_hash;
      meta.checkpoint_kind = data.checkpoint_kind;
      meta.pinned = data.pinned;
      meta.has_anchor_logits = data.has_anchor_logits;
      meta.has_mtp = has_mtp_payload;
      meta.rope_scaling_mode = data.rope_scaling_mode;
      meta.rope_yarn_factor = clamped_factor;
      meta.disk_bytes = total_file_bytes;
      meta.last_access_unix_ms = now_ms;
      meta.sampled_token = data.sampled_token;
      meta.header_crc32 = hdr.header_crc32;
      meta.compat_identity = data.execution_identity;
      meta.prompt_tokens = data.prompt_tokens;
      meta.user_metadata = data.user_metadata;
      meta_opt = std::move(meta);
    }

    bool should_flush_manifest = false;
    std::vector<U64> post_evicted_slots;
    std::vector<std::filesystem::path> post_unlink_paths;
    {
      std::scoped_lock lock(state_mutex);
      if (!ready || target_vi >= volumes.size() || !volumes[target_vi].ready) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        return false;
      }
      U64 cur_existing = 0ULL;
      if (const auto it = sessions.find(scoped_key);
          it != sessions.end() && it->second.volume_idx == target_vi) {
        cur_existing = it->second.disk_bytes;
      }
      const U64 cur_net = (total_file_bytes > cur_existing)
                              ? (total_file_bytes - cur_existing)
                              : 0ULL;
      if (cur_net > 0ULL &&
          !evict_lru_on_volume_locked(target_vi, cur_net, post_evicted_slots,
                                      post_unlink_paths, scoped_key)) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        return false;
      }
      std::error_code ec;
      std::filesystem::rename(tmp_path, final_path, ec);
      if (ec) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        return false;
      }
      if (const auto it = sessions.find(scoped_key); it != sessions.end()) {
        const std::size_t old_vi = it->second.volume_idx;
        session_used_bytes -= std::min(session_used_bytes, it->second.disk_bytes);
        if (old_vi < volumes.size()) {
          volumes[old_vi].session_used_bytes -=
              std::min(volumes[old_vi].session_used_bytes, it->second.disk_bytes);
          if (old_vi != target_vi) {
            volumes[old_vi].manifest_dirty = true;
          }
        }
        if (it->second.file_path != final_path) {
          post_unlink_paths.push_back(it->second.file_path);
        }
      }
      sessions[scoped_key] = SessionEntry{
          .scoped_key = scoped_key,
          .base_session_key = session_key,
          .rope_scaling_mode = mode_u32,
          .rope_tier_hash = tier_hash,
          .file_path = final_path,
          .disk_bytes = total_file_bytes,
          .last_access_tick = ++clock_tick,
          .last_access_unix_ms = now_ms,
          .volume_idx = target_vi,
          .pinned = data.pinned,
          .persisted_meta = std::move(meta_opt),
      };
      session_used_bytes += total_file_bytes;
      volumes[target_vi].session_used_bytes += total_file_bytes;
      session_bytes_written += total_file_bytes;
      if (config.persist_on_shutdown) {
        volumes[target_vi].manifest_dirty = true;
        if (std::chrono::steady_clock::now() - volumes[target_vi].last_manifest_save >=
            kManifestDebounceInterval) {
          should_flush_manifest = true;
        }
      }
    }
    post_eviction_cleanup(post_evicted_slots, post_unlink_paths);
    if (should_flush_manifest) {
      (void)save_manifest_impl();
    }
    return true;
  }

  std::optional<NvmeSessionCheckpointData>
  read_session_impl(U64 session_key, RopeScalingMode expected_rope_mode,
                    double expected_yarn_factor) {
    const U64 scoped_key = NvmeKvTier::scoped_session_key(
        session_key, expected_rope_mode, expected_yarn_factor);
    const U32 expected_mode_u32 = static_cast<U32>(expected_rope_mode);
    const U64 expected_tier_hash =
        rope_scaling_tier_hash(expected_rope_mode, expected_yarn_factor);

    std::filesystem::path path;
    U64 expected_disk_bytes = 0ULL;
    {
      std::scoped_lock lock(state_mutex);
      if (!ready) {
        return std::nullopt;
      }
      const auto it = sessions.find(scoped_key);
      if (it == sessions.end()) {
        return std::nullopt;
      }
      if (it->second.base_session_key != session_key ||
          it->second.rope_scaling_mode != expected_mode_u32 ||
          it->second.rope_tier_hash != expected_tier_hash) {
        return std::nullopt;
      }
      const U64 now_ms = unix_now_ms();
      it->second.last_access_tick = ++clock_tick;
      it->second.last_access_unix_ms = now_ms;
      if (it->second.persisted_meta.has_value()) {
        it->second.persisted_meta->last_access_unix_ms = now_ms;
        if (it->second.volume_idx < volumes.size()) {
          volumes[it->second.volume_idx].manifest_dirty = true;
        }
      }
      path = it->second.file_path;
      expected_disk_bytes = it->second.disk_bytes;
    }

    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
      return std::nullopt;
    }
    set_nocache(fd);

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kAlign)) {
      ::close(fd);
      invalidate_corrupted_session(scoped_key, path);
      return std::nullopt;
    }
    const U64 file_size = static_cast<U64>(st.st_size);
    if (expected_disk_bytes > 0ULL && file_size != expected_disk_bytes) {
      ::close(fd);
      invalidate_corrupted_session(scoped_key, path);
      return std::nullopt;
    }

    auto io_buf = std::make_shared<AlignedByteBuffer>(
        static_cast<std::size_t>(file_size),
        AlignedByteBuffer::InitMode::Uninitialized);
    const bool read_ok = pread_all_parallel(
        fd, io_buf->data(), static_cast<std::size_t>(file_size), 0);
    ::close(fd);
    if (!read_ok) {
      invalidate_corrupted_session(scoped_key, path);
      return std::nullopt;
    }

    SessionDiskHeader hdr;
    std::memcpy(&hdr, io_buf->data(), sizeof(hdr));
    const bool version_ok = (hdr.version == kSessionFormatVersion ||
                             hdr.version == kSessionFormatVersionV1 ||
                             hdr.version == kSessionFormatVersionV3);
    const U32 expected_hdr_crc =
        (hdr.version == kSessionFormatVersionV1)
            ? compute_session_header_crc_v1(hdr)
            : compute_session_header_crc_v2(hdr);
    const bool header_ok =
        hdr.magic == kSessionMagic && version_ok &&
        hdr.session_key == session_key &&
        hdr.rope_scaling_mode == expected_mode_u32 &&
        hdr.rope_tier_hash == expected_tier_hash &&
        hdr.header_crc32 == expected_hdr_crc &&
        hdr.total_payload_bytes <= file_size - kAlign;
    if (!header_ok) {
      invalidate_corrupted_session(scoped_key, path);
      return std::nullopt;
    }

    if (hdr.version == kSessionFormatVersionV3) {
      SessionDiskHeaderV3Ext ext{};
      std::memcpy(&ext, io_buf->data() + kSessionV3ExtOffset, sizeof(ext));
      const U64 prompt_bytes = U64(hdr.prompt_token_count) * sizeof(U32);
      const U64 meta_bytes =
          U64(hdr.identity_bytes) + prompt_bytes + hdr.user_metadata_bytes;
      const U64 rope_pos_bytes_in =
          U64(hdr.kv_page_rope_pos_count) * sizeof(U32);
      const U64 slice_crc_count =
          U64(ext.kv_layer_count) * U64(hdr.kv_page_count);
      const U64 slice_crc_bytes = slice_crc_count * sizeof(U32);
      const U64 expected_non_kv =
          hdr.gdn_uma_slab_bytes + hdr.mtp_kv_blob_bytes +
          hdr.mtp_pending_trunk_bytes + hdr.anchor_logits_bytes +
          rope_pos_bytes_in + slice_crc_bytes;
      const bool ext_ok =
          ext.ext_magic == kSessionV3ExtMagic &&
          ext.ext_crc32 == compute_session_v3_ext_crc(ext) &&
          ext.kv_layer_count > 0U && hdr.kv_page_count > 0U &&
          ext.kv_page_layer_bytes > 0ULL &&
          ext.kv_layer_stride_bytes >=
              U64(hdr.kv_page_count) * ext.kv_page_layer_bytes &&
          ext.kv_data_bytes ==
              U64(ext.kv_layer_count) * ext.kv_layer_stride_bytes &&
          ext.kv_data_bytes == hdr.kv_pages_blob_bytes &&
          (ext.non_kv_offset % kAlign) == 0ULL &&
          (ext.kv_data_offset % kAlign) == 0ULL &&
          ext.non_kv_offset >= kAlign + meta_bytes &&
          ext.non_kv_bytes == expected_non_kv &&
          ext.kv_data_offset >= ext.non_kv_offset + ext.non_kv_bytes &&
          ext.kv_data_offset + ext.kv_data_bytes <= file_size &&
          (ext.kv_data_offset + ext.kv_data_bytes - kAlign) ==
              hdr.total_payload_bytes;
      if (!ext_ok) {
        invalidate_corrupted_session(scoped_key, path);
        return std::nullopt;
      }
      const U32 actual_meta_crc = NvmeKvTier::crc32(std::span<const std::byte>(
          io_buf->data() + kAlign, static_cast<std::size_t>(meta_bytes)));
      const U32 actual_non_kv_crc = NvmeKvTier::crc32(std::span<const std::byte>(
          io_buf->data() + ext.non_kv_offset,
          static_cast<std::size_t>(ext.non_kv_bytes)));
      if (actual_meta_crc != ext.meta_crc32 ||
          actual_non_kv_crc != ext.non_kv_crc32) {
        invalidate_corrupted_session(scoped_key, path);
        return std::nullopt;
      }
      const std::byte *crc_table_ptr =
          io_buf->data() + ext.non_kv_offset +
          (ext.non_kv_bytes - slice_crc_bytes);
      std::vector<U32> expected_crcs(static_cast<std::size_t>(slice_crc_count));
      if (slice_crc_bytes > 0ULL) {
        std::memcpy(expected_crcs.data(), crc_table_ptr,
                    static_cast<std::size_t>(slice_crc_bytes));
      }
      std::atomic<bool> kv_crc_ok{true};
      std::atomic<bool> *kv_crc_ok_ptr = &kv_crc_ok;
      const std::byte *kv_base = io_buf->data() + ext.kv_data_offset;
      const U32 n_layers = ext.kv_layer_count;
      const U32 n_pages = hdr.kv_page_count;
      const U64 slice_b = ext.kv_page_layer_bytes;
      const U64 stride_b = ext.kv_layer_stride_bytes;
      const U32 *exp_ptr = expected_crcs.data();
#if defined(__APPLE__)
      dispatch_apply(n_layers,
                     dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     ^(std::size_t li) {
                       if (!kv_crc_ok_ptr->load(std::memory_order_relaxed)) {
                         return;
                       }
                       const std::byte *lbase = kv_base + U64(li) * stride_b;
                       const U32 *lexp = exp_ptr + U64(li) * n_pages;
                       for (U32 pi = 0U; pi < n_pages; ++pi) {
                         const U32 got =
                             NvmeKvTier::crc32(std::span<const std::byte>(
                                 lbase + U64(pi) * slice_b,
                                 static_cast<std::size_t>(slice_b)));
                         if (got != lexp[pi]) {
                           kv_crc_ok_ptr->store(false, std::memory_order_relaxed);
                           return;
                         }
                       }
                     });
#else
      for (U32 li = 0U; li < n_layers && kv_crc_ok.load(); ++li) {
        const std::byte *lbase = kv_base + U64(li) * stride_b;
        const U32 *lexp = exp_ptr + U64(li) * n_pages;
        for (U32 pi = 0U; pi < n_pages; ++pi) {
          const U32 got = NvmeKvTier::crc32(std::span<const std::byte>(
              lbase + U64(pi) * slice_b, static_cast<std::size_t>(slice_b)));
          if (got != lexp[pi]) {
            kv_crc_ok.store(false);
            break;
          }
        }
      }
#endif
      if (!kv_crc_ok.load()) {
        invalidate_corrupted_session(scoped_key, path);
        return std::nullopt;
      }

      NvmeSessionCheckpointData out;
      out.prompt_hash = hdr.prompt_hash;
      out.position = hdr.position;
      out.logical_rope_tokens = hdr.logical_rope_tokens;
      out.active_kv_tokens = hdr.active_kv_tokens;
      out.kv_page_count = hdr.kv_page_count;
      out.kv_page_bytes = hdr.kv_page_bytes;
      out.mtp_tokens = hdr.mtp_tokens;
      out.mtp_kv_page_count = hdr.mtp_kv_page_count;
      out.mtp_kv_page_bytes = hdr.mtp_kv_page_bytes;
      out.sampled_token = hdr.sampled_token;
      out.has_anchor_logits = (hdr.flags & 1U) != 0U;
      out.pinned = (hdr.flags & 2U) != 0U;
      out.checkpoint_kind = static_cast<std::uint8_t>((hdr.flags >> 8U) & 0xFFU);
      out.session_id_hash = hdr.session_id_hash;
      out.rope_scaling_mode = static_cast<RopeScalingMode>(hdr.rope_scaling_mode);
      out.rope_yarn_factor = hdr.rope_yarn_factor;
      out.kv_pages_layer_major = true;
      out.kv_layer_count = ext.kv_layer_count;
      out.kv_page_layer_bytes = ext.kv_page_layer_bytes;
      out.kv_layer_stride_bytes = ext.kv_layer_stride_bytes;

      const std::byte *cursor = io_buf->data() + kAlign;
      out.execution_identity.resize(hdr.identity_bytes);
      if (hdr.identity_bytes > 0U) {
        std::memcpy(out.execution_identity.data(), cursor, hdr.identity_bytes);
        cursor += hdr.identity_bytes;
      }
      out.prompt_tokens.resize(hdr.prompt_token_count);
      if (prompt_bytes > 0ULL) {
        std::memcpy(out.prompt_tokens.data(), cursor,
                    static_cast<std::size_t>(prompt_bytes));
        cursor += prompt_bytes;
      }
      out.user_metadata.resize(static_cast<std::size_t>(hdr.user_metadata_bytes));
      if (hdr.user_metadata_bytes > 0ULL) {
        std::memcpy(out.user_metadata.data(), cursor,
                    static_cast<std::size_t>(hdr.user_metadata_bytes));
      }

      cursor = io_buf->data() + ext.non_kv_offset;
      if (hdr.gdn_uma_slab_bytes > 0ULL) {
        out.gdn_uma_slab_ptr = cursor;
        out.gdn_uma_slab_size = static_cast<std::size_t>(hdr.gdn_uma_slab_bytes);
        cursor += hdr.gdn_uma_slab_bytes;
      }
      const auto read_v3_vec = [&](std::vector<std::byte> &dst, U64 n) {
        dst.resize(static_cast<std::size_t>(n));
        if (n > 0ULL) {
          std::memcpy(dst.data(), cursor, static_cast<std::size_t>(n));
          cursor += n;
        }
      };
      read_v3_vec(out.mtp_kv_blob, hdr.mtp_kv_blob_bytes);
      read_v3_vec(out.mtp_pending_trunk, hdr.mtp_pending_trunk_bytes);
      read_v3_vec(out.anchor_logits, hdr.anchor_logits_bytes);
      out.kv_page_rope_positions.resize(hdr.kv_page_rope_pos_count);
      if (rope_pos_bytes_in > 0ULL) {
        std::memcpy(out.kv_page_rope_positions.data(), cursor,
                    static_cast<std::size_t>(rope_pos_bytes_in));
      }
      if (ext.kv_data_bytes > 0ULL) {
        out.kv_pages_ptr = kv_base;
        out.kv_pages_size = static_cast<std::size_t>(ext.kv_data_bytes);
      }
      out.backing_owner = std::move(io_buf);
      {
        std::scoped_lock lock(state_mutex);
        total_bytes_read += file_size;
        ++session_restores;
      }
      return out;
    }

    const U64 expected_payload =
        U64(hdr.identity_bytes) + U64(hdr.prompt_token_count) * sizeof(U32) +
        hdr.kv_pages_blob_bytes + hdr.gdn_uma_slab_bytes +
        hdr.mtp_kv_blob_bytes + hdr.mtp_pending_trunk_bytes +
        hdr.anchor_logits_bytes + hdr.user_metadata_bytes +
        U64(hdr.kv_page_rope_pos_count) * sizeof(U32);
    if (expected_payload != hdr.total_payload_bytes) {
      invalidate_corrupted_session(scoped_key, path);
      return std::nullopt;
    }

    const U32 actual_crc = NvmeKvTier::crc32(std::span<const std::byte>(
        io_buf->data() + kAlign, static_cast<std::size_t>(hdr.total_payload_bytes)));
    if (actual_crc != hdr.payload_crc32) {
      invalidate_corrupted_session(scoped_key, path);
      return std::nullopt;
    }

    NvmeSessionCheckpointData out;
    out.prompt_hash = hdr.prompt_hash;
    out.position = hdr.position;
    out.logical_rope_tokens = hdr.logical_rope_tokens;
    out.active_kv_tokens = hdr.active_kv_tokens;
    out.kv_page_count = hdr.kv_page_count;
    out.kv_page_bytes = hdr.kv_page_bytes;
    out.mtp_tokens = hdr.mtp_tokens;
    out.mtp_kv_page_count = hdr.mtp_kv_page_count;
    out.mtp_kv_page_bytes = hdr.mtp_kv_page_bytes;
    out.sampled_token = hdr.sampled_token;
    out.has_anchor_logits = (hdr.flags & 1U) != 0U;
    out.pinned = (hdr.flags & 2U) != 0U;
    out.checkpoint_kind =
        (hdr.version == kSessionFormatVersion)
            ? static_cast<std::uint8_t>((hdr.flags >> 8U) & 0xFFU)
            : 1U;
    out.session_id_hash =
        (hdr.version == kSessionFormatVersion) ? hdr.session_id_hash : 0ULL;
    out.rope_scaling_mode = static_cast<RopeScalingMode>(hdr.rope_scaling_mode);
    out.rope_yarn_factor = hdr.rope_yarn_factor;

    const std::byte *cursor = io_buf->data() + kAlign;
    const auto read_vec = [&](std::vector<std::byte> &dst, U64 n) {
      dst.resize(static_cast<std::size_t>(n));
      if (n > 0ULL) {
        std::memcpy(dst.data(), cursor, static_cast<std::size_t>(n));
        cursor += n;
      }
    };
    const auto bind_zero_copy = [&](const std::byte *&ptr, std::size_t &sz,
                                    U64 n) {
      if (n > 0ULL) {
        ptr = cursor;
        sz = static_cast<std::size_t>(n);
        cursor += n;
      }
    };
    out.execution_identity.resize(hdr.identity_bytes);
    if (hdr.identity_bytes > 0U) {
      std::memcpy(out.execution_identity.data(), cursor, hdr.identity_bytes);
      cursor += hdr.identity_bytes;
    }
    out.prompt_tokens.resize(hdr.prompt_token_count);
    const std::size_t prompt_bytes =
        static_cast<std::size_t>(hdr.prompt_token_count) * sizeof(U32);
    if (prompt_bytes > 0U) {
      std::memcpy(out.prompt_tokens.data(), cursor, prompt_bytes);
      cursor += prompt_bytes;
    }
    if (hdr.version == kSessionFormatVersion) {
      read_vec(out.user_metadata, hdr.user_metadata_bytes);
      bind_zero_copy(out.kv_pages_ptr, out.kv_pages_size,
                     hdr.kv_pages_blob_bytes);
      bind_zero_copy(out.gdn_uma_slab_ptr, out.gdn_uma_slab_size,
                     hdr.gdn_uma_slab_bytes);
      read_vec(out.mtp_kv_blob, hdr.mtp_kv_blob_bytes);
      read_vec(out.mtp_pending_trunk, hdr.mtp_pending_trunk_bytes);
      read_vec(out.anchor_logits, hdr.anchor_logits_bytes);
    } else {
      bind_zero_copy(out.kv_pages_ptr, out.kv_pages_size,
                     hdr.kv_pages_blob_bytes);
      bind_zero_copy(out.gdn_uma_slab_ptr, out.gdn_uma_slab_size,
                     hdr.gdn_uma_slab_bytes);
      read_vec(out.mtp_kv_blob, hdr.mtp_kv_blob_bytes);
      read_vec(out.mtp_pending_trunk, hdr.mtp_pending_trunk_bytes);
      read_vec(out.anchor_logits, hdr.anchor_logits_bytes);
      read_vec(out.user_metadata, hdr.user_metadata_bytes);
    }
    out.kv_page_rope_positions.resize(hdr.kv_page_rope_pos_count);
    const std::size_t rope_pos_bytes_in =
        static_cast<std::size_t>(hdr.kv_page_rope_pos_count) * sizeof(U32);
    if (rope_pos_bytes_in > 0U) {
      std::memcpy(out.kv_page_rope_positions.data(), cursor, rope_pos_bytes_in);
      cursor += rope_pos_bytes_in;
    }
    if (out.kv_pages_ptr != nullptr || out.gdn_uma_slab_ptr != nullptr) {
      out.backing_owner = std::move(io_buf);
    }

    {
      std::scoped_lock lock(state_mutex);
      total_bytes_read += file_size;
      ++session_restores;
    }
    return out;
  }

  std::optional<NvmeSparseSessionData>
  read_session_sparse_metadata_impl(U64 session_key,
                                    RopeScalingMode expected_rope_mode,
                                    double expected_yarn_factor);

  void invalidate_corrupted_session(U64 session_key,
                                    const std::filesystem::path &path) {
    {
      std::scoped_lock lock(state_mutex);
      ++crc_errors;
      if (const auto it = sessions.find(session_key); it != sessions.end()) {
        session_used_bytes -= std::min(session_used_bytes, it->second.disk_bytes);
        if (it->second.volume_idx < volumes.size()) {
          volumes[it->second.volume_idx].session_used_bytes -= std::min(
              volumes[it->second.volume_idx].session_used_bytes,
              it->second.disk_bytes);
          volumes[it->second.volume_idx].manifest_dirty = true;
        }
        sessions.erase(it);
      }
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }

  bool touch_session_impl(U64 session_key, RopeScalingMode rope_mode,
                          double rope_yarn_factor) {
    const U64 scoped_key =
        NvmeKvTier::scoped_session_key(session_key, rope_mode, rope_yarn_factor);
    std::scoped_lock lock(state_mutex);
    if (!ready) {
      return false;
    }
    const auto it = sessions.find(scoped_key);
    if (it == sessions.end()) {
      return false;
    }
    const U64 now_ms = unix_now_ms();
    it->second.last_access_tick = ++clock_tick;
    it->second.last_access_unix_ms = now_ms;
    if (it->second.persisted_meta.has_value()) {
      it->second.persisted_meta->last_access_unix_ms = now_ms;
      if (it->second.volume_idx < volumes.size()) {
        volumes[it->second.volume_idx].manifest_dirty = true;
      }
    }
    return true;
  }

  NvmeReapReport expire_cold_sessions_impl(U64 cold_ttl_seconds,
                                           bool include_pinned,
                                           U64 now_unix_ms_override) {
    NvmeReapReport report;
    if (cold_ttl_seconds == 0ULL) {
      return report;
    }
    const U64 now_ms =
        (now_unix_ms_override > 0ULL) ? now_unix_ms_override : unix_now_ms();
    const U64 ttl_ms = cold_ttl_seconds * 1000ULL;
    std::vector<std::filesystem::path> unlink_paths;
    bool need_manifest_save = false;

    {
      std::scoped_lock lock(state_mutex);
      if (!ready) {
        return report;
      }
      for (auto it = sessions.begin(); it != sessions.end();) {
        const auto &entry = it->second;
        const bool expired =
            (include_pinned || !entry.pinned) &&
            entry.last_access_unix_ms > 0ULL &&
            now_ms > entry.last_access_unix_ms &&
            (now_ms - entry.last_access_unix_ms) >= ttl_ms;
        if (!expired) {
          ++it;
          continue;
        }
        report.evicted_sessions += 1ULL;
        report.freed_bytes += entry.disk_bytes;
        report.removed_scoped_keys.push_back(entry.scoped_key);
        session_used_bytes -= std::min(session_used_bytes, entry.disk_bytes);
        if (entry.volume_idx < volumes.size()) {
          volumes[entry.volume_idx].session_used_bytes -= std::min(
              volumes[entry.volume_idx].session_used_bytes, entry.disk_bytes);
          volumes[entry.volume_idx].manifest_dirty = true;
          need_manifest_save = true;
        }
        unlink_paths.push_back(entry.file_path);
        ++cold_ttl_evictions;
        it = sessions.erase(it);
      }
    }

    std::error_code ec;
    for (const auto &p : unlink_paths) {
      std::filesystem::remove(p, ec);
    }
    if (need_manifest_save && config.persist_on_shutdown) {
      (void)save_manifest_impl();
    }
    return report;
  }

  NvmeReapReport
  evict_oldest_sessions_to_free_impl(U64 target_free_bytes,
                                     std::optional<std::size_t> volume_idx,
                                     bool include_pinned) {
    NvmeReapReport report;
    if (target_free_bytes == 0ULL) {
      return report;
    }
    std::vector<std::filesystem::path> unlink_paths;
    bool need_manifest_save = false;

    {
      std::scoped_lock lock(state_mutex);
      if (!ready) {
        return report;
      }
      struct Candidate {
        U64 scoped_key = 0;
        bool pinned = false;
        U64 last_access_unix_ms = 0;
        U64 last_access_tick = 0;
      };
      std::vector<Candidate> cands;
      cands.reserve(sessions.size());
      for (const auto &[skey, entry] : sessions) {
        if (volume_idx.has_value() && entry.volume_idx != *volume_idx) {
          continue;
        }
        if (!include_pinned && entry.pinned) {
          continue;
        }
        cands.push_back(Candidate{
            .scoped_key = skey,
            .pinned = entry.pinned,
            .last_access_unix_ms = entry.last_access_unix_ms,
            .last_access_tick = entry.last_access_tick,
        });
      }
      std::sort(cands.begin(), cands.end(), [](const Candidate &a, const Candidate &b) {
        if (a.pinned != b.pinned) {
          return !a.pinned; // unpinned before pinned
        }
        if (a.last_access_unix_ms != b.last_access_unix_ms) {
          return a.last_access_unix_ms < b.last_access_unix_ms;
        }
        return a.last_access_tick < b.last_access_tick;
      });

      for (const auto &c : cands) {
        if (report.freed_bytes >= target_free_bytes) {
          break;
        }
        auto it = sessions.find(c.scoped_key);
        if (it == sessions.end()) {
          continue;
        }
        report.evicted_sessions += 1ULL;
        report.freed_bytes += it->second.disk_bytes;
        report.removed_scoped_keys.push_back(c.scoped_key);
        session_used_bytes -=
            std::min(session_used_bytes, it->second.disk_bytes);
        if (it->second.volume_idx < volumes.size()) {
          volumes[it->second.volume_idx].session_used_bytes -= std::min(
              volumes[it->second.volume_idx].session_used_bytes,
              it->second.disk_bytes);
          volumes[it->second.volume_idx].manifest_dirty = true;
          need_manifest_save = true;
        }
        unlink_paths.push_back(it->second.file_path);
        ++global_quota_evictions;
        sessions.erase(it);
      }
    }

    std::error_code ec;
    for (const auto &p : unlink_paths) {
      std::filesystem::remove(p, ec);
    }
    if (need_manifest_save && config.persist_on_shutdown) {
      (void)save_manifest_impl();
    }
    return report;
  }

  NvmeReapReport clear_all_sessions_impl(bool include_pinned) {
    NvmeReapReport report;
    std::vector<std::filesystem::path> unlink_paths;
    bool need_manifest_save = false;

    {
      std::scoped_lock lock(state_mutex);
      if (!ready) {
        return report;
      }
      for (auto it = sessions.begin(); it != sessions.end();) {
        if (!include_pinned && it->second.pinned) {
          ++it;
          continue;
        }
        report.evicted_sessions += 1ULL;
        report.freed_bytes += it->second.disk_bytes;
        report.removed_scoped_keys.push_back(it->second.scoped_key);
        session_used_bytes -=
            std::min(session_used_bytes, it->second.disk_bytes);
        if (it->second.volume_idx < volumes.size()) {
          volumes[it->second.volume_idx].session_used_bytes -= std::min(
              volumes[it->second.volume_idx].session_used_bytes,
              it->second.disk_bytes);
          volumes[it->second.volume_idx].manifest_dirty = true;
          need_manifest_save = true;
        }
        unlink_paths.push_back(it->second.file_path);
        it = sessions.erase(it);
      }
    }

    std::error_code ec;
    for (const auto &p : unlink_paths) {
      std::filesystem::remove(p, ec);
    }
    if (need_manifest_save && config.persist_on_shutdown) {
      (void)save_manifest_impl();
    }
    return report;
  }

  void set_volume_quotas_impl(std::span<const U64> new_quotas) {
    std::scoped_lock lock(state_mutex);
    const std::size_t n = std::min(new_quotas.size(), volumes.size());
    for (std::size_t vi = 0; vi < n; ++vi) {
      volumes[vi].quota_bytes = new_quotas[vi];
    }
    U64 total_q = 0ULL;
    for (const auto &v : volumes) {
      if (v.ready) {
        total_q += v.quota_bytes;
      }
    }
    quota_bytes = total_q;
  }
};

struct NvmeSparseKvReader::Impl {
  int fd = -1;
  U64 kv_data_offset = 0ULL;
  U64 kv_data_bytes = 0ULL;
  U32 kv_layer_count = 0U;
  U32 kv_page_count = 0U;
  U64 kv_page_layer_bytes = 0ULL;
  U64 kv_layer_stride_bytes = 0ULL;
  std::vector<U32> layer_page_crc32;
  std::function<void(U64 bytes_read_4k, U64 slices_loaded)> on_read;
  std::function<void()> on_corrupt;

  ~Impl() {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }
};

NvmeSparseKvReader::NvmeSparseKvReader(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

NvmeSparseKvReader::~NvmeSparseKvReader() = default;

U32 NvmeSparseKvReader::layer_count() const noexcept {
  return impl_ ? impl_->kv_layer_count : 0U;
}

U32 NvmeSparseKvReader::page_count() const noexcept {
  return impl_ ? impl_->kv_page_count : 0U;
}

U64 NvmeSparseKvReader::page_layer_bytes() const noexcept {
  return impl_ ? impl_->kv_page_layer_bytes : 0ULL;
}

U64 NvmeSparseKvReader::kv_data_bytes() const noexcept {
  return impl_ ? impl_->kv_data_bytes : 0ULL;
}

bool NvmeSparseKvReader::read_layer_pages(
    U32 layer_idx, std::span<const U32> sorted_page_indices,
    const std::function<void(U32 page_idx, std::span<const std::byte> slice)>
        &consumer) {
  if (!impl_ || impl_->fd < 0 || layer_idx >= impl_->kv_layer_count) {
    return false;
  }
  if (sorted_page_indices.empty()) {
    return true;
  }
  for (std::size_t i = 0; i < sorted_page_indices.size(); ++i) {
    if (sorted_page_indices[i] >= impl_->kv_page_count) {
      return false;
    }
    if (i > 0 && sorted_page_indices[i] <= sorted_page_indices[i - 1]) {
      return false;
    }
  }

  struct Run {
    U32 first_page = 0U;
    U32 count = 0U;
  };
  std::vector<Run> runs;
  runs.reserve(sorted_page_indices.size());
  for (U32 p : sorted_page_indices) {
    if (!runs.empty() && p == runs.back().first_page + runs.back().count) {
      ++runs.back().count;
    } else {
      runs.push_back(Run{p, 1U});
    }
  }

  const U64 layer_base =
      impl_->kv_data_offset + U64(layer_idx) * impl_->kv_layer_stride_bytes;
  const U64 slice_b = impl_->kv_page_layer_bytes;
  const U32 *crcs_layer =
      impl_->layer_page_crc32.data() + U64(layer_idx) * impl_->kv_page_count;
  const int fd = impl_->fd;

  std::atomic<bool> all_ok{true};
  std::atomic<bool> crc_corrupt{false};
  std::atomic<U64> bytes_read_total{0ULL};

  auto exec_run = [&](std::size_t r_idx) {
    if (!all_ok.load(std::memory_order_relaxed)) {
      return;
    }
    const Run r = runs[r_idx];
    const U64 raw_off = layer_base + U64(r.first_page) * slice_b;
    const U64 raw_end = raw_off + U64(r.count) * slice_b;
    const U64 off_4k = raw_off & ~U64(kAlign - 1U);
    const U64 end_4k = align_up(raw_end, kAlign);
    const std::size_t len_4k = static_cast<std::size_t>(end_4k - off_4k);
    AlignedByteBuffer buf(len_4k, AlignedByteBuffer::InitMode::Uninitialized);
    if (!pread_all(fd, buf.data(), len_4k, static_cast<off_t>(off_4k))) {
      all_ok.store(false, std::memory_order_relaxed);
      return;
    }
    bytes_read_total.fetch_add(end_4k - off_4k, std::memory_order_relaxed);
    const std::size_t base_delta = static_cast<std::size_t>(raw_off - off_4k);
    for (U32 k = 0U; k < r.count; ++k) {
      const U32 pg = r.first_page + k;
      const std::span<const std::byte> slice(
          buf.data() + base_delta + U64(k) * slice_b,
          static_cast<std::size_t>(slice_b));
      if (NvmeKvTier::crc32(slice) != crcs_layer[pg]) {
        crc_corrupt.store(true, std::memory_order_relaxed);
        all_ok.store(false, std::memory_order_relaxed);
        return;
      }
      consumer(pg, slice);
    }
  };

#if defined(__APPLE__)
  if (runs.size() >= 2U) {
    dispatch_apply(runs.size(),
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(std::size_t r_idx) { exec_run(r_idx); });
  } else {
    exec_run(0U);
  }
#else
  for (std::size_t r_idx = 0; r_idx < runs.size(); ++r_idx) {
    exec_run(r_idx);
  }
#endif

  if (impl_->on_read) {
    impl_->on_read(bytes_read_total.load(std::memory_order_relaxed),
                   all_ok.load() ? sorted_page_indices.size() : 0ULL);
  }
  if (!all_ok.load()) {
    if (crc_corrupt.load() && impl_->on_corrupt) {
      impl_->on_corrupt();
    }
    return false;
  }
  return true;
}

std::optional<NvmeSparseSessionData>
NvmeKvTier::Impl::read_session_sparse_metadata_impl(
    U64 session_key, RopeScalingMode expected_rope_mode,
    double expected_yarn_factor) {
  const U64 scoped_key = NvmeKvTier::scoped_session_key(
      session_key, expected_rope_mode, expected_yarn_factor);
  const U32 expected_mode_u32 = static_cast<U32>(expected_rope_mode);
  const U64 expected_tier_hash =
      rope_scaling_tier_hash(expected_rope_mode, expected_yarn_factor);

  std::filesystem::path path;
  U64 expected_disk_bytes = 0ULL;
  {
    std::scoped_lock lock(state_mutex);
    if (!ready) {
      return std::nullopt;
    }
    const auto it = sessions.find(scoped_key);
    if (it == sessions.end()) {
      return std::nullopt;
    }
    if (it->second.base_session_key != session_key ||
        it->second.rope_scaling_mode != expected_mode_u32 ||
        it->second.rope_tier_hash != expected_tier_hash) {
      return std::nullopt;
    }
    path = it->second.file_path;
    expected_disk_bytes = it->second.disk_bytes;
  }

  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return std::nullopt;
  }
  set_nocache(fd);
  struct FdGuard {
    int fd = -1;
    ~FdGuard() {
      if (fd >= 0) {
        ::close(fd);
      }
    }
  } fd_guard{fd};

  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kAlign)) {
    invalidate_corrupted_session(scoped_key, path);
    return std::nullopt;
  }
  const U64 file_size = static_cast<U64>(st.st_size);
  if (expected_disk_bytes > 0ULL && file_size != expected_disk_bytes) {
    invalidate_corrupted_session(scoped_key, path);
    return std::nullopt;
  }

  AlignedByteBuffer hdr_buf(kAlign, AlignedByteBuffer::InitMode::Uninitialized);
  if (!pread_all(fd, hdr_buf.data(), kAlign, 0)) {
    return std::nullopt;
  }
  SessionDiskHeader hdr{};
  std::memcpy(&hdr, hdr_buf.data(), sizeof(hdr));
  if (hdr.magic != kSessionMagic) {
    invalidate_corrupted_session(scoped_key, path);
    return std::nullopt;
  }
  // Cleanly decline v1/v2 files so caller falls back to full read_session().
  if (hdr.version != kSessionFormatVersionV3) {
    return std::nullopt;
  }
  if (hdr.session_key != session_key ||
      hdr.rope_scaling_mode != expected_mode_u32 ||
      hdr.rope_tier_hash != expected_tier_hash ||
      hdr.header_crc32 != compute_session_header_crc_v2(hdr) ||
      hdr.total_payload_bytes > file_size - kAlign) {
    invalidate_corrupted_session(scoped_key, path);
    return std::nullopt;
  }

  SessionDiskHeaderV3Ext ext{};
  std::memcpy(&ext, hdr_buf.data() + kSessionV3ExtOffset, sizeof(ext));
  const U64 prompt_bytes = U64(hdr.prompt_token_count) * sizeof(U32);
  const U64 meta_bytes =
      U64(hdr.identity_bytes) + prompt_bytes + hdr.user_metadata_bytes;
  const U64 rope_pos_bytes_in = U64(hdr.kv_page_rope_pos_count) * sizeof(U32);
  const U64 slice_crc_count =
      U64(ext.kv_layer_count) * U64(hdr.kv_page_count);
  const U64 slice_crc_bytes = slice_crc_count * sizeof(U32);
  const U64 expected_non_kv =
      hdr.gdn_uma_slab_bytes + hdr.mtp_kv_blob_bytes +
      hdr.mtp_pending_trunk_bytes + hdr.anchor_logits_bytes +
      rope_pos_bytes_in + slice_crc_bytes;
  const bool ext_ok =
      ext.ext_magic == kSessionV3ExtMagic &&
      ext.ext_crc32 == compute_session_v3_ext_crc(ext) &&
      ext.kv_layer_count > 0U && hdr.kv_page_count > 0U &&
      ext.kv_page_layer_bytes > 0ULL &&
      ext.kv_layer_stride_bytes >=
          U64(hdr.kv_page_count) * ext.kv_page_layer_bytes &&
      ext.kv_data_bytes ==
          U64(ext.kv_layer_count) * ext.kv_layer_stride_bytes &&
      ext.kv_data_bytes == hdr.kv_pages_blob_bytes &&
      (ext.non_kv_offset % kAlign) == 0ULL &&
      (ext.kv_data_offset % kAlign) == 0ULL &&
      ext.non_kv_offset >= kAlign + meta_bytes &&
      ext.non_kv_bytes == expected_non_kv &&
      ext.kv_data_offset >= ext.non_kv_offset + ext.non_kv_bytes &&
      ext.kv_data_offset + ext.kv_data_bytes <= file_size &&
      (ext.kv_data_offset + ext.kv_data_bytes - kAlign) ==
          hdr.total_payload_bytes;
  if (!ext_ok) {
    invalidate_corrupted_session(scoped_key, path);
    return std::nullopt;
  }

  const U64 prefix_end_4k = align_up(ext.non_kv_offset + ext.non_kv_bytes, kAlign);
  const std::size_t prefix_read_len = static_cast<std::size_t>(prefix_end_4k - kAlign);
  auto meta_buf = std::make_shared<AlignedByteBuffer>(
      prefix_read_len, AlignedByteBuffer::InitMode::Uninitialized);
  if (prefix_read_len > 0U &&
      !pread_all_parallel(fd, meta_buf->data(), prefix_read_len,
                          static_cast<off_t>(kAlign))) {
    invalidate_corrupted_session(scoped_key, path);
    return std::nullopt;
  }

  const U32 actual_meta_crc = NvmeKvTier::crc32(std::span<const std::byte>(
      meta_buf->data(), static_cast<std::size_t>(meta_bytes)));
  const std::size_t non_kv_rel = static_cast<std::size_t>(ext.non_kv_offset - kAlign);
  const U32 actual_non_kv_crc = NvmeKvTier::crc32(std::span<const std::byte>(
      meta_buf->data() + non_kv_rel, static_cast<std::size_t>(ext.non_kv_bytes)));
  if (actual_meta_crc != ext.meta_crc32 ||
      actual_non_kv_crc != ext.non_kv_crc32) {
    invalidate_corrupted_session(scoped_key, path);
    return std::nullopt;
  }

  NvmeSparseSessionData out;
  out.prompt_hash = hdr.prompt_hash;
  out.position = hdr.position;
  out.logical_rope_tokens = hdr.logical_rope_tokens;
  out.active_kv_tokens = hdr.active_kv_tokens;
  out.kv_page_count = hdr.kv_page_count;
  out.kv_page_bytes = hdr.kv_page_bytes;
  out.kv_layer_count = ext.kv_layer_count;
  out.kv_page_layer_bytes = ext.kv_page_layer_bytes;
  out.kv_layer_stride_bytes = ext.kv_layer_stride_bytes;
  out.mtp_tokens = hdr.mtp_tokens;
  out.mtp_kv_page_count = hdr.mtp_kv_page_count;
  out.mtp_kv_page_bytes = hdr.mtp_kv_page_bytes;
  out.sampled_token = hdr.sampled_token;
  out.has_anchor_logits = (hdr.flags & 1U) != 0U;
  out.pinned = (hdr.flags & 2U) != 0U;
  out.checkpoint_kind = static_cast<std::uint8_t>((hdr.flags >> 8U) & 0xFFU);
  out.session_id_hash = hdr.session_id_hash;
  out.rope_scaling_mode = static_cast<RopeScalingMode>(hdr.rope_scaling_mode);
  out.rope_yarn_factor = hdr.rope_yarn_factor;

  const std::byte *cursor = meta_buf->data();
  out.execution_identity.resize(hdr.identity_bytes);
  if (hdr.identity_bytes > 0U) {
    std::memcpy(out.execution_identity.data(), cursor, hdr.identity_bytes);
    cursor += hdr.identity_bytes;
  }
  out.prompt_tokens.resize(hdr.prompt_token_count);
  if (prompt_bytes > 0ULL) {
    std::memcpy(out.prompt_tokens.data(), cursor,
                static_cast<std::size_t>(prompt_bytes));
    cursor += prompt_bytes;
  }
  out.user_metadata.resize(static_cast<std::size_t>(hdr.user_metadata_bytes));
  if (hdr.user_metadata_bytes > 0ULL) {
    std::memcpy(out.user_metadata.data(), cursor,
                static_cast<std::size_t>(hdr.user_metadata_bytes));
  }

  cursor = meta_buf->data() + non_kv_rel;
  if (hdr.gdn_uma_slab_bytes > 0ULL) {
    out.gdn_uma_slab_ptr = cursor;
    out.gdn_uma_slab_size = static_cast<std::size_t>(hdr.gdn_uma_slab_bytes);
    cursor += hdr.gdn_uma_slab_bytes;
  }
  const auto read_vec = [&](std::vector<std::byte> &dst, U64 n) {
    dst.resize(static_cast<std::size_t>(n));
    if (n > 0ULL) {
      std::memcpy(dst.data(), cursor, static_cast<std::size_t>(n));
      cursor += n;
    }
  };
  read_vec(out.mtp_kv_blob, hdr.mtp_kv_blob_bytes);
  read_vec(out.mtp_pending_trunk, hdr.mtp_pending_trunk_bytes);
  read_vec(out.anchor_logits, hdr.anchor_logits_bytes);
  out.kv_page_rope_positions.resize(hdr.kv_page_rope_pos_count);
  if (rope_pos_bytes_in > 0ULL) {
    std::memcpy(out.kv_page_rope_positions.data(), cursor,
                static_cast<std::size_t>(rope_pos_bytes_in));
    cursor += rope_pos_bytes_in;
  }
  auto reader_impl = std::make_unique<NvmeSparseKvReader::Impl>();
  reader_impl->layer_page_crc32.resize(static_cast<std::size_t>(slice_crc_count));
  if (slice_crc_bytes > 0ULL) {
    std::memcpy(reader_impl->layer_page_crc32.data(), cursor,
                static_cast<std::size_t>(slice_crc_bytes));
  }
  reader_impl->fd = fd_guard.fd;
  fd_guard.fd = -1;
  reader_impl->kv_data_offset = ext.kv_data_offset;
  reader_impl->kv_data_bytes = ext.kv_data_bytes;
  reader_impl->kv_layer_count = ext.kv_layer_count;
  reader_impl->kv_page_count = hdr.kv_page_count;
  reader_impl->kv_page_layer_bytes = ext.kv_page_layer_bytes;
  reader_impl->kv_layer_stride_bytes = ext.kv_layer_stride_bytes;
  auto bridge = sparse_bridge;
  reader_impl->on_read = [bridge](U64 bytes_read_4k, U64 slices_loaded) {
    std::scoped_lock bridge_lock(bridge->mu);
    if (bridge->owner != nullptr) {
      std::scoped_lock lock(bridge->owner->state_mutex);
      bridge->owner->total_bytes_read += bytes_read_4k;
      bridge->owner->sparse_kv_bytes_read += bytes_read_4k;
      bridge->owner->sparse_kv_slices_loaded += slices_loaded;
    }
  };
  reader_impl->on_corrupt = [bridge, scoped_key, path]() {
    std::scoped_lock bridge_lock(bridge->mu);
    if (bridge->owner != nullptr) {
      bridge->owner->invalidate_corrupted_session(scoped_key, path);
    }
  };
  out.kv_reader = std::make_shared<NvmeSparseKvReader>(std::move(reader_impl));
  out.backing_owner = std::move(meta_buf);

  {
    std::scoped_lock lock(state_mutex);
    const U64 now_ms = unix_now_ms();
    if (const auto it = sessions.find(scoped_key); it != sessions.end()) {
      it->second.last_access_tick = ++clock_tick;
      it->second.last_access_unix_ms = now_ms;
      if (it->second.persisted_meta.has_value()) {
        it->second.persisted_meta->last_access_unix_ms = now_ms;
        if (it->second.volume_idx < volumes.size()) {
          volumes[it->second.volume_idx].manifest_dirty = true;
        }
      }
    }
    total_bytes_read += prefix_end_4k;
    sparse_kv_bytes_full += ext.kv_data_bytes;
    sparse_kv_slices_total += slice_crc_count;
    ++session_restores;
  }
  return out;
}

NvmeKvTier::NvmeKvTier(NvmeKvTierConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}

NvmeKvTier::~NvmeKvTier() = default;

bool NvmeKvTier::ready() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->ready;
}

const std::string &NvmeKvTier::init_failure_reason() const noexcept {
  return impl_->init_failure_reason;
}

bool NvmeKvTier::persists_on_shutdown() const noexcept {
  return impl_->config.persist_on_shutdown;
}

U64 NvmeKvTier::quota_bytes() const noexcept { return impl_->quota_bytes; }

const std::filesystem::path &NvmeKvTier::root_dir() const noexcept {
  return impl_->root_dir;
}

const std::filesystem::path &NvmeKvTier::page_file_path() const noexcept {
  return impl_->page_file_path;
}

std::filesystem::path NvmeKvTier::manifest_file_path() const {
  return impl_->manifest_path();
}

std::vector<NvmePersistedSessionMeta>
NvmeKvTier::load_persisted_index(std::string_view expected_compat_identity) {
  return impl_->load_persisted_index_impl(expected_compat_identity);
}

bool NvmeKvTier::save_manifest() { return impl_->save_manifest_impl(); }

U64 NvmeKvTier::scoped_session_key(U64 base_session_key,
                                   RopeScalingMode rope_mode,
                                   double rope_yarn_factor) noexcept {
  const U64 tier_hash = rope_scaling_tier_hash(rope_mode, rope_yarn_factor);
  U64 z = base_session_key ^ (tier_hash + 0x9E3779B97F4A7C15ULL +
                              (base_session_key << 6U) +
                              (base_session_key >> 2U));
  z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31U);
}

std::filesystem::path
NvmeKvTier::session_file_path(U64 session_key, RopeScalingMode rope_mode,
                              double rope_yarn_factor) const {
  const U64 skey = scoped_session_key(session_key, rope_mode, rope_yarn_factor);
  std::scoped_lock lock(impl_->state_mutex);
  if (const auto it = impl_->sessions.find(skey); it != impl_->sessions.end()) {
    return impl_->session_path_for_scoped(skey, it->second.volume_idx);
  }
  return impl_->session_path_for_scoped(skey);
}

void NvmeKvTier::set_page_eviction_callback(PageEvictionCallback cb) {
  std::scoped_lock lock(impl_->state_mutex);
  impl_->page_eviction_cb = std::move(cb);
}

NvmePageHandle NvmeKvTier::write_page_block(std::span<const std::byte> data,
                                            RopeScalingMode rope_mode,
                                            double rope_yarn_factor) {
  return impl_->write_page_block_impl(data, rope_mode, rope_yarn_factor);
}

NvmePreframedPageBuffer::NvmePreframedPageBuffer(std::uint32_t payload_bytes)
    : payload_bytes_(payload_bytes) {
  if (payload_bytes > 0U) {
    const std::size_t used = kHeaderBytes + static_cast<std::size_t>(payload_bytes);
    const std::size_t alloc_bytes =
        static_cast<std::size_t>(align_up(used, kAlignment));
    void *ptr = nullptr;
    if (::posix_memalign(&ptr, kAlignment, alloc_bytes) != 0 || ptr == nullptr) {
      throw std::bad_alloc();
    }
    data_ = static_cast<std::byte *>(ptr);
    framed_bytes_ = alloc_bytes;
    if (alloc_bytes > used) {
      std::memset(data_ + used, 0, alloc_bytes - used);
    }
  }
}

NvmePreframedPageBuffer::~NvmePreframedPageBuffer() {
  if (data_ != nullptr) {
    std::free(data_);
  }
}

NvmePreframedPageBuffer::NvmePreframedPageBuffer(
    NvmePreframedPageBuffer &&other) noexcept
    : data_(other.data_), payload_bytes_(other.payload_bytes_),
      framed_bytes_(other.framed_bytes_) {
  other.data_ = nullptr;
  other.payload_bytes_ = 0;
  other.framed_bytes_ = 0;
}

NvmePreframedPageBuffer &
NvmePreframedPageBuffer::operator=(NvmePreframedPageBuffer &&other) noexcept {
  if (this != &other) {
    if (data_ != nullptr) {
      std::free(data_);
    }
    data_ = other.data_;
    payload_bytes_ = other.payload_bytes_;
    framed_bytes_ = other.framed_bytes_;
    other.data_ = nullptr;
    other.payload_bytes_ = 0;
    other.framed_bytes_ = 0;
  }
  return *this;
}

std::future<NvmePageHandle>
NvmeKvTier::write_page_block_async(std::vector<std::byte> data,
                                   RopeScalingMode rope_mode,
                                   double rope_yarn_factor) {
  auto promise = std::make_shared<std::promise<NvmePageHandle>>();
  auto future = promise->get_future();
  if (!ready()) {
    promise->set_value(NvmePageHandle{});
    return future;
  }
  if (!impl_->enqueue([this, buf = std::move(data), rope_mode,
                       rope_yarn_factor, p = promise]() mutable {
        p->set_value(
            impl_->write_page_block_impl(buf, rope_mode, rope_yarn_factor));
      })) {
    promise->set_value(NvmePageHandle{});
  }
  return future;
}

std::future<NvmePageHandle> NvmeKvTier::write_preframed_page_block_async(
    NvmePreframedPageBuffer buffer, std::uint32_t payload_crc32,
    RopeScalingMode rope_mode, double rope_yarn_factor) {
  auto promise = std::make_shared<std::promise<NvmePageHandle>>();
  auto future = promise->get_future();
  if (!ready() || !buffer.valid()) {
    promise->set_value(NvmePageHandle{});
    return future;
  }
  auto holder =
      std::make_shared<NvmePreframedPageBuffer>(std::move(buffer));
  if (!impl_->enqueue([this, holder, payload_crc32, rope_mode,
                       rope_yarn_factor, p = promise]() mutable {
        p->set_value(impl_->write_preframed_page_block_impl(
            *holder, payload_crc32, rope_mode, rope_yarn_factor));
      })) {
    promise->set_value(NvmePageHandle{});
  }
  return future;
}

bool NvmeKvTier::read_page_block(
    const NvmePageHandle &handle, std::span<std::byte> dst,
    std::optional<RopeScalingMode> expected_rope_mode,
    double expected_yarn_factor) {
  return impl_->read_page_block_impl(handle, dst, expected_rope_mode,
                                     expected_yarn_factor);
}

bool NvmeKvTier::read_page_block_zerocopy(
    const NvmePageHandle &handle,
    const std::function<void(std::span<const std::byte>)> &consumer,
    std::optional<RopeScalingMode> expected_rope_mode,
    double expected_yarn_factor) {
  return impl_->read_page_block_zerocopy_impl(
      handle, consumer, expected_rope_mode, expected_yarn_factor);
}

std::pair<std::shared_ptr<void>, std::byte *>
NvmeKvTier::allocate_uninitialized_buffer(std::size_t bytes) {
  if (bytes == 0U) {
    return {nullptr, nullptr};
  }
  auto owner = std::make_shared<AlignedByteBuffer>(
      bytes, AlignedByteBuffer::InitMode::Uninitialized);
  std::byte *ptr = owner->data();
  return {std::move(owner), ptr};
}

std::future<bool> NvmeKvTier::read_page_block_async(
    const NvmePageHandle &handle, std::span<std::byte> dst,
    std::optional<RopeScalingMode> expected_rope_mode,
    double expected_yarn_factor) {
  auto promise = std::make_shared<std::promise<bool>>();
  auto future = promise->get_future();
  if (!ready()) {
    promise->set_value(false);
    return future;
  }
  if (!impl_->enqueue([this, handle, dst, expected_rope_mode,
                       expected_yarn_factor, p = promise]() mutable {
        p->set_value(impl_->read_page_block_impl(
            handle, dst, expected_rope_mode, expected_yarn_factor));
      })) {
    promise->set_value(false);
  }
  return future;
}

bool NvmeKvTier::remove_page_block(const NvmePageHandle &handle) {
  if (!handle.valid()) {
    return false;
  }
  std::scoped_lock lock(impl_->state_mutex);
  if (handle.slot_id >= impl_->page_slots.size()) {
    return false;
  }
  auto &entry = impl_->page_slots[static_cast<std::size_t>(handle.slot_id)];
  if (!entry.occupied || entry.generation != handle.generation) {
    return false;
  }
  entry.occupied = false;
  ++entry.generation;
  impl_->page_used_bytes -= std::min(impl_->page_used_bytes, entry.disk_bytes);
  if (impl_->page_volume_idx < impl_->volumes.size()) {
    impl_->volumes[impl_->page_volume_idx].page_used_bytes -= std::min(
        impl_->volumes[impl_->page_volume_idx].page_used_bytes,
        entry.disk_bytes);
  }
  entry.disk_bytes = 0ULL;
  if (impl_->active_page_blocks > 0ULL) {
    --impl_->active_page_blocks;
  }
  impl_->free_page_slots.push_back(handle.slot_id);
  return true;
}

bool NvmeKvTier::is_page_handle_valid(const NvmePageHandle &handle) const {
  if (!handle.valid()) {
    return false;
  }
  std::scoped_lock lock(impl_->state_mutex);
  if (handle.slot_id >= impl_->page_slots.size()) {
    return false;
  }
  const auto &entry =
      impl_->page_slots[static_cast<std::size_t>(handle.slot_id)];
  return entry.occupied && entry.generation == handle.generation &&
         entry.payload_bytes == handle.byte_size &&
         (handle.rope_tier_hash == 0ULL ||
          entry.rope_tier_hash == handle.rope_tier_hash);
}

bool NvmeKvTier::write_session(U64 session_key,
                               const NvmeSessionCheckpointData &data) {
  return impl_->write_session_impl(session_key, data);
}

std::future<bool>
NvmeKvTier::write_session_async(U64 session_key,
                                NvmeSessionCheckpointData data) {
  auto promise = std::make_shared<std::promise<bool>>();
  auto future = promise->get_future();
  if (!ready()) {
    promise->set_value(false);
    return future;
  }
  if (!impl_->enqueue(
          [this, session_key, payload = std::move(data), p = promise]() mutable {
            p->set_value(impl_->write_session_impl(session_key, payload));
          })) {
    promise->set_value(false);
  }
  return future;
}

std::optional<NvmeSessionCheckpointData>
NvmeKvTier::read_session(U64 session_key, RopeScalingMode expected_rope_mode,
                         double expected_yarn_factor) {
  return impl_->read_session_impl(session_key, expected_rope_mode,
                                  expected_yarn_factor);
}

std::optional<NvmeSparseSessionData>
NvmeKvTier::read_session_sparse_metadata(U64 session_key,
                                         RopeScalingMode expected_rope_mode,
                                         double expected_yarn_factor) {
  return impl_->read_session_sparse_metadata_impl(
      session_key, expected_rope_mode, expected_yarn_factor);
}

std::future<std::optional<NvmeSessionCheckpointData>>
NvmeKvTier::read_session_async(U64 session_key,
                               RopeScalingMode expected_rope_mode,
                               double expected_yarn_factor) {
  auto promise =
      std::make_shared<std::promise<std::optional<NvmeSessionCheckpointData>>>();
  auto future = promise->get_future();
  if (!ready()) {
    promise->set_value(std::nullopt);
    return future;
  }
  if (!impl_->enqueue([this, session_key, expected_rope_mode,
                       expected_yarn_factor, p = promise]() mutable {
        p->set_value(impl_->read_session_impl(session_key, expected_rope_mode,
                                              expected_yarn_factor));
      })) {
    promise->set_value(std::nullopt);
  }
  return future;
}

bool NvmeKvTier::has_session(U64 session_key, RopeScalingMode rope_mode,
                             double rope_yarn_factor) const {
  const U64 scoped_key =
      scoped_session_key(session_key, rope_mode, rope_yarn_factor);
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->sessions.contains(scoped_key);
}

bool NvmeKvTier::touch_session(U64 session_key, RopeScalingMode rope_mode,
                               double rope_yarn_factor) {
  return impl_->touch_session_impl(session_key, rope_mode, rope_yarn_factor);
}

std::vector<U64> NvmeKvTier::list_sessions() const {
  std::scoped_lock lock(impl_->state_mutex);
  std::vector<U64> keys;
  keys.reserve(impl_->sessions.size());
  for (const auto &kv : impl_->sessions) {
    keys.push_back(kv.second.base_session_key);
  }
  return keys;
}

bool NvmeKvTier::remove_session(U64 session_key, RopeScalingMode rope_mode,
                                double rope_yarn_factor) {
  const U64 scoped_key =
      scoped_session_key(session_key, rope_mode, rope_yarn_factor);
  std::filesystem::path to_remove;
  {
    std::scoped_lock lock(impl_->state_mutex);
    const auto it = impl_->sessions.find(scoped_key);
    if (it == impl_->sessions.end()) {
      return false;
    }
    impl_->session_used_bytes -=
        std::min(impl_->session_used_bytes, it->second.disk_bytes);
    if (it->second.volume_idx < impl_->volumes.size()) {
      impl_->volumes[it->second.volume_idx].session_used_bytes -= std::min(
          impl_->volumes[it->second.volume_idx].session_used_bytes,
          it->second.disk_bytes);
      impl_->volumes[it->second.volume_idx].manifest_dirty = true;
    }
    to_remove = it->second.file_path;
    impl_->sessions.erase(it);
  }
  std::error_code ec;
  std::filesystem::remove(to_remove, ec);
  return true;
}

NvmeReapReport NvmeKvTier::expire_cold_sessions(U64 cold_ttl_seconds,
                                                bool include_pinned,
                                                U64 now_unix_ms_override) {
  return impl_->expire_cold_sessions_impl(cold_ttl_seconds, include_pinned,
                                          now_unix_ms_override);
}

NvmeReapReport
NvmeKvTier::evict_oldest_sessions_to_free(U64 target_free_bytes,
                                          std::optional<std::size_t> volume_idx,
                                          bool include_pinned) {
  return impl_->evict_oldest_sessions_to_free_impl(target_free_bytes, volume_idx,
                                                   include_pinned);
}

NvmeReapReport NvmeKvTier::clear_all_sessions(bool include_pinned) {
  return impl_->clear_all_sessions_impl(include_pinned);
}

void NvmeKvTier::set_volume_quotas(std::span<const U64> new_quotas) {
  impl_->set_volume_quotas_impl(new_quotas);
}

bool NvmeKvTier::is_volume_mounted_for_path(const std::filesystem::path &path) {
  const std::string pstr = path.lexically_normal().string();
  if (!pstr.starts_with("/Volumes/")) {
    return true;
  }
  const std::string_view rest(pstr.data() + 9U, pstr.size() - 9U);
  const std::size_t slash = rest.find('/');
  const std::string_view vol_name =
      (slash == std::string_view::npos) ? rest : rest.substr(0, slash);
  if (vol_name.empty()) {
    return false;
  }
  const std::filesystem::path mount_root =
      std::filesystem::path("/Volumes") / vol_name;
  struct stat lst {};
  if (::lstat(mount_root.c_str(), &lst) != 0) {
    return false;
  }
  if (S_ISLNK(lst.st_mode)) {
    struct stat target_st {};
    return ::stat(mount_root.c_str(), &target_st) == 0;
  }
  struct stat parent_st {};
  struct stat vol_st {};
  if (::stat("/Volumes", &parent_st) != 0 ||
      ::stat(mount_root.c_str(), &vol_st) != 0) {
    return false;
  }
  return vol_st.st_dev != parent_st.st_dev;
}

DormantDirSummary
NvmeKvTier::inspect_dormant_model_dir(const std::filesystem::path &dir) {
  DormantDirSummary summary;
  summary.dir_path = dir;
  std::error_code ec;
  if (!is_volume_mounted_for_path(dir) || !std::filesystem::exists(dir, ec) ||
      !std::filesystem::is_directory(dir, ec)) {
    return summary;
  }
  bool needs_rewrite = false;
  std::vector<NvmePersistedSessionMeta> live_metas;
  std::vector<std::filesystem::path> stale_paths;
  U64 stale_cnt = 0ULL, ttl_cnt = 0ULL, crc_cnt = 0ULL;
  reconcile_persisted_dir(dir, {}, 0ULL, false, 0ULL, needs_rewrite, live_metas,
                          stale_paths, stale_cnt, ttl_cnt, crc_cnt);
  (void)needs_rewrite;
  (void)stale_paths;
  (void)stale_cnt;
  (void)ttl_cnt;
  (void)crc_cnt;
  summary.sessions.reserve(live_metas.size());
  for (const auto &meta : live_metas) {
    summary.used_bytes += meta.disk_bytes;
    summary.session_count += 1ULL;
    if (meta.last_access_unix_ms > 0ULL &&
        (summary.oldest_access_unix_ms == 0ULL ||
         meta.last_access_unix_ms < summary.oldest_access_unix_ms)) {
      summary.oldest_access_unix_ms = meta.last_access_unix_ms;
    }
    summary.sessions.push_back(DormantSessionInfo{
        .file_path = persisted_session_path_for_dir(dir, meta.scoped_key),
        .scoped_key = meta.scoped_key,
        .disk_bytes = meta.disk_bytes,
        .last_access_unix_ms = meta.last_access_unix_ms,
        .pinned = meta.pinned,
    });
  }
  return summary;
}

NvmeReapReport
NvmeKvTier::reap_dormant_model_dir(const std::filesystem::path &dir,
                                   U64 cold_ttl_seconds, U64 target_free_bytes,
                                   bool include_pinned,
                                   U64 now_unix_ms_override) {
  NvmeReapReport report;
  std::error_code ec;
  if (!is_volume_mounted_for_path(dir) || !std::filesystem::exists(dir, ec) ||
      !std::filesystem::is_directory(dir, ec)) {
    return report;
  }
  const U64 now_ms =
      (now_unix_ms_override > 0ULL) ? now_unix_ms_override : unix_now_ms();
  bool needs_rewrite = false;
  std::vector<NvmePersistedSessionMeta> live_metas;
  std::vector<std::filesystem::path> stale_paths;
  U64 stale_cnt = 0ULL, ttl_cnt = 0ULL, crc_cnt = 0ULL;
  reconcile_persisted_dir(dir, {}, cold_ttl_seconds, include_pinned, now_ms,
                          needs_rewrite, live_metas, stale_paths, stale_cnt,
                          ttl_cnt, crc_cnt);
  (void)stale_cnt;
  (void)crc_cnt;

  for (const auto &p : stale_paths) {
    U64 removed_bytes = 0ULL;
    if (std::filesystem::exists(p, ec)) {
      const U64 fsz = static_cast<U64>(std::filesystem::file_size(p, ec));
      if (!ec) {
        removed_bytes = fsz;
      }
      if (std::filesystem::remove(p, ec)) {
        report.evicted_sessions += 1ULL;
        report.freed_bytes += removed_bytes;
        U64 skey = 0ULL;
        if (parse_psess_scoped_key(p.filename().string(), skey)) {
          report.removed_scoped_keys.push_back(skey);
        }
      }
    }
  }
  (void)ttl_cnt;

  if (target_free_bytes > 0ULL && report.freed_bytes < target_free_bytes) {
    std::vector<std::size_t> order(live_metas.size());
    for (std::size_t i = 0; i < live_metas.size(); ++i) {
      order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      if (live_metas[a].pinned != live_metas[b].pinned) {
        return !live_metas[a].pinned;
      }
      if (live_metas[a].last_access_unix_ms !=
          live_metas[b].last_access_unix_ms) {
        return live_metas[a].last_access_unix_ms <
               live_metas[b].last_access_unix_ms;
      }
      return live_metas[a].scoped_key < live_metas[b].scoped_key;
    });
    std::vector<bool> keep(live_metas.size(), true);
    for (std::size_t idx : order) {
      if (report.freed_bytes >= target_free_bytes) {
        break;
      }
      if (!include_pinned && live_metas[idx].pinned) {
        continue;
      }
      const auto fpath =
          persisted_session_path_for_dir(dir, live_metas[idx].scoped_key);
      if (std::filesystem::remove(fpath, ec)) {
        report.evicted_sessions += 1ULL;
        report.freed_bytes += live_metas[idx].disk_bytes;
        report.removed_scoped_keys.push_back(live_metas[idx].scoped_key);
        keep[idx] = false;
        needs_rewrite = true;
      }
    }
    std::vector<NvmePersistedSessionMeta> remaining;
    remaining.reserve(live_metas.size());
    for (std::size_t i = 0; i < live_metas.size(); ++i) {
      if (keep[i]) {
        remaining.push_back(std::move(live_metas[i]));
      }
    }
    live_metas.swap(remaining);
  }

  if (live_metas.empty()) {
    std::filesystem::remove(manifest_path_for_dir(dir), ec);
    if (std::filesystem::is_empty(dir, ec)) {
      std::filesystem::remove(dir, ec);
    }
  } else if (needs_rewrite) {
    static std::atomic<U64> dormant_tmp_seq{1ULL};
    const U64 tmp_id = dormant_tmp_seq.fetch_add(1ULL, std::memory_order_relaxed);
    (void)write_manifest_records_to_disk(manifest_path_for_dir(dir), live_metas,
                                         tmp_id);
  }
  return report;
}

U64 NvmeKvTier::cleanup_orphans() {
  const U64 removed = impl_->cleanup_orphans_impl();
  std::scoped_lock lock(impl_->state_mutex);
  impl_->orphans_cleaned += removed;
  return removed;
}

void NvmeKvTier::flush() { impl_->flush_impl(); }

void NvmeKvTier::shutdown() { impl_->shutdown_impl(); }

NvmeKvTierStats NvmeKvTier::stats() const {
  NvmeKvTierStats st;
  {
    std::scoped_lock lock(impl_->state_mutex);
    st.quota_bytes = impl_->quota_bytes;
    st.page_used_bytes = impl_->page_used_bytes;
    st.session_used_bytes = impl_->session_used_bytes;
    st.used_bytes = impl_->page_used_bytes + impl_->session_used_bytes;
    st.active_page_blocks = impl_->active_page_blocks;
    st.active_sessions = impl_->sessions.size();
    st.page_bytes_written = impl_->page_bytes_written;
    st.session_bytes_written = impl_->session_bytes_written;
    st.total_bytes_written = st.page_bytes_written + st.session_bytes_written;
    st.total_bytes_read = impl_->total_bytes_read;
    st.lru_evictions = impl_->lru_evictions;
    st.cold_ttl_evictions = impl_->cold_ttl_evictions;
    st.global_quota_evictions = impl_->global_quota_evictions;
    st.crc_errors = impl_->crc_errors;
    st.orphans_cleaned = impl_->orphans_cleaned;
    st.page_recalls = impl_->page_recalls;
    st.session_restores = impl_->session_restores;
    st.nocache_enabled = impl_->nocache_enabled;
    st.stale_sessions_evicted = impl_->stale_sessions_evicted;
    st.persisted_sessions_loaded = impl_->persisted_sessions_loaded;
    st.sparse_kv_bytes_read = impl_->sparse_kv_bytes_read;
    st.sparse_kv_bytes_full = impl_->sparse_kv_bytes_full;
    st.sparse_kv_slices_loaded = impl_->sparse_kv_slices_loaded;
    st.sparse_kv_slices_total = impl_->sparse_kv_slices_total;
    st.init_failure_reason = impl_->init_failure_reason;
    st.volumes.reserve(impl_->volumes.size());
    for (const auto &v : impl_->volumes) {
      st.volumes.push_back(NvmeVolumeStats{
          .root_dir = v.root_dir.string(),
          .mounted = v.mounted,
          .failure_reason = v.failure_reason,
          .quota_bytes = v.quota_bytes,
          .used_bytes = v.page_used_bytes + v.session_used_bytes,
          .page_used_bytes = v.page_used_bytes,
          .session_used_bytes = v.session_used_bytes,
          .active_sessions = 0ULL,
          .oldest_session_unix_ms = 0ULL,
      });
    }
    for (const auto &[skey, entry] : impl_->sessions) {
      (void)skey;
      if (entry.volume_idx < st.volumes.size()) {
        auto &vs = st.volumes[entry.volume_idx];
        vs.active_sessions += 1ULL;
        if (entry.last_access_unix_ms > 0ULL &&
            (vs.oldest_session_unix_ms == 0ULL ||
             entry.last_access_unix_ms < vs.oldest_session_unix_ms)) {
          vs.oldest_session_unix_ms = entry.last_access_unix_ms;
        }
      }
    }
  }
  static const bool trace_writes = [] {
    const char *value = std::getenv("OMLX_M5_TRACE_NVME_WRITES");
    return value != nullptr && std::strcmp(value, "1") == 0;
  }();
  if (trace_writes) {
    std::fprintf(stderr, "miv nvme_written page_bytes=%llu session_bytes=%llu total_bytes=%llu\n",
                 static_cast<unsigned long long>(st.page_bytes_written),
                 static_cast<unsigned long long>(st.session_bytes_written),
                 static_cast<unsigned long long>(st.total_bytes_written));
  }
  return st;
}

} // namespace omlx::m5
