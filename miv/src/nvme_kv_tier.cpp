#include "nvme_kv_tier.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstddef>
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

namespace omlx::m5 {
namespace {

using U32 = std::uint32_t;
using U64 = std::uint64_t;

constexpr U32 kPageMagic = 0x4B565047U;    // "KVPG"
constexpr U32 kSessionMagic = 0x4B565343U; // "KVSC"
constexpr U32 kFormatVersion = 1U;
constexpr std::size_t kAlign = NvmeKvTier::kBlockAlignment;

constexpr U64 align_up(U64 value, U64 alignment) noexcept {
  return (value + alignment - 1ULL) & ~(alignment - 1ULL);
}

// IEEE 802.3 CRC32 table computed at compile time.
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

// 4 KiB-aligned byte buffer for direct F_NOCACHE pread/pwrite transfers
// without polluting macOS unified page cache.
class AlignedByteBuffer final {
public:
  explicit AlignedByteBuffer(std::size_t bytes) : size_(bytes) {
    if (bytes > 0U) {
      const std::size_t alloc_bytes =
          static_cast<std::size_t>(align_up(bytes, kAlign));
      data_ = static_cast<std::byte *>(
          ::operator new(alloc_bytes, std::align_val_t(kAlign)));
      alloc_size_ = alloc_bytes;
      std::memset(data_, 0, alloc_size_);
    }
  }
  ~AlignedByteBuffer() {
    if (data_ != nullptr) {
      ::operator delete(data_, std::align_val_t(kAlign));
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
  U32 version = kFormatVersion;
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
  U32 version = kFormatVersion;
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
  U32 flags = 0; // bit 0: has_anchor_logits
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
  U32 reserved[3] = {};
};
static_assert(sizeof(SessionDiskHeader) <= kAlign);
static_assert(std::is_standard_layout_v<SessionDiskHeader>);

U32 compute_page_header_crc(const PageBlockDiskHeader &hdr) noexcept {
  return NvmeKvTier::crc32(std::span<const std::byte>(
      reinterpret_cast<const std::byte *>(&hdr),
      offsetof(PageBlockDiskHeader, header_crc32)));
}

U32 compute_session_header_crc(const SessionDiskHeader &hdr) noexcept {
  return NvmeKvTier::crc32(std::span<const std::byte>(
      reinterpret_cast<const std::byte *>(&hdr),
      offsetof(SessionDiskHeader, header_crc32)));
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

std::filesystem::path expand_disk_path(std::string_view raw) {
  if (raw.empty()) {
    if (const char *home = std::getenv("HOME"); home != nullptr && *home != '\0') {
      return std::filesystem::path(home) / "Library" / "Caches" / "omlx-m5" /
             "kvmem";
    }
    return std::filesystem::temp_directory_path() / "omlx-m5-kvmem";
  }
  if (raw == "~" || raw.starts_with("~/")) {
    if (const char *home = std::getenv("HOME"); home != nullptr && *home != '\0') {
      std::filesystem::path p(home);
      if (raw.size() > 2U) {
        p /= std::string(raw.substr(2U));
      }
      return p;
    }
  }
  return std::filesystem::path(std::string(raw));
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

} // namespace

U32 NvmeKvTier::crc32(std::span<const std::byte> data, U32 seed) noexcept {
  U32 c = seed ^ 0xFFFFFFFFU;
  for (std::byte b : data) {
    const U32 idx = (c ^ static_cast<U32>(b)) & 0xFFU;
    c = kCrc32Table[idx] ^ (c >> 8U);
  }
  return c ^ 0xFFFFFFFFU;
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
  };

  NvmeKvTierConfig config;
  std::filesystem::path root_dir;
  std::string instance_prefix;
  std::filesystem::path page_file_path;
  U64 quota_bytes = 0;
  U64 slot_stride_bytes = 0;
  int page_fd = -1;
  bool nocache_enabled = false;
  bool ready = false;
  bool stopped = false;

  mutable std::mutex state_mutex;
  std::vector<PageSlotEntry> page_slots;
  std::vector<U64> free_page_slots;
  std::unordered_map<U64, SessionEntry> sessions;
  U64 page_used_bytes = 0;
  U64 session_used_bytes = 0;
  U64 active_page_blocks = 0;
  U64 total_bytes_written = 0;
  U64 total_bytes_read = 0;
  U64 lru_evictions = 0;
  U64 crc_errors = 0;
  U64 orphans_cleaned = 0;
  U64 page_recalls = 0;
  U64 session_restores = 0;
  U64 clock_tick = 0;
  std::atomic<U64> tmp_file_seq{0ULL};
  PageEvictionCallback page_eviction_cb;

  // Background async I/O thread pool.
  std::mutex queue_mutex;
  std::condition_variable queue_cv;
  std::condition_variable idle_cv;
  std::deque<std::function<void()>> task_queue;
  std::size_t in_flight_tasks = 0;
  bool workers_stopping = false;
  std::vector<std::thread> workers;

  explicit Impl(NvmeKvTierConfig cfg) : config(std::move(cfg)) {
    if (config.quota_bytes_override > 0ULL) {
      quota_bytes = config.quota_bytes_override;
    } else if (std::isfinite(config.disk_gb) && config.disk_gb > 0.0) {
      const double raw = config.disk_gb * 1024.0 * 1024.0 * 1024.0;
      quota_bytes = (raw >= static_cast<double>(std::numeric_limits<U64>::max()))
                        ? std::numeric_limits<U64>::max()
                        : static_cast<U64>(raw);
    } else {
      quota_bytes = 0ULL;
    }

    root_dir = expand_disk_path(config.disk_path);
    const pid_t pid = ::getpid();
    const U64 seq = g_instance_seq.fetch_add(1ULL, std::memory_order_relaxed);
    instance_prefix =
        "kvmem_p" + std::to_string(pid) + "_" + std::to_string(seq) + "_";
    page_file_path = root_dir / (instance_prefix + "pages.bin");

    {
      std::scoped_lock lock(active_instances_mutex());
      active_instance_prefixes().insert(instance_prefix);
    }

    if (config.page_block_bytes > 0U) {
      slot_stride_bytes =
          align_up(sizeof(PageBlockDiskHeader) + U64(config.page_block_bytes),
                   kAlign);
    }

    if (quota_bytes == 0ULL) {
      ready = false;
      return;
    }

    std::error_code ec;
    std::filesystem::create_directories(root_dir, ec);
    if (ec) {
      ready = false;
      return;
    }

    orphans_cleaned = cleanup_orphans_impl();

    page_fd = ::open(page_file_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (page_fd < 0) {
      ready = false;
      return;
    }
    nocache_enabled = set_nocache(page_fd);
    ready = true;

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

    std::vector<std::filesystem::path> files_to_remove;
    {
      std::scoped_lock lock(state_mutex);
      if (page_fd >= 0) {
        ::close(page_fd);
        page_fd = -1;
      }
      if (!config.persist_on_shutdown) {
        files_to_remove.push_back(page_file_path);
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

  std::filesystem::path session_path_for_scoped(U64 scoped_key) const {
    return root_dir / (instance_prefix + "sess_" + hex_u64(scoped_key) + ".bin");
  }

  U64 cleanup_orphans_impl() {
    std::error_code ec;
    if (!std::filesystem::exists(root_dir, ec)) {
      return 0ULL;
    }
    U64 removed = 0ULL;
    for (const auto &dir_entry :
         std::filesystem::directory_iterator(root_dir, ec)) {
      if (ec) {
        break;
      }
      if (!dir_entry.is_regular_file(ec)) {
        continue;
      }
      const std::string fname = dir_entry.path().filename().string();
      pid_t owner_pid = 0;
      std::string owner_prefix;
      if (!parse_kvmem_filename_owner(fname, owner_pid, owner_prefix)) {
        continue;
      }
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
    }
    return removed;
  }

  // Must be called with state_mutex held.
  bool evict_lru_for_bytes_locked(
      U64 needed_bytes, std::vector<U64> &evicted_page_slot_ids,
      std::vector<std::filesystem::path> &unlink_paths,
      std::optional<U64> skip_session_key = std::nullopt) {
    if (needed_bytes > quota_bytes) {
      return false;
    }
    while (page_used_bytes + session_used_bytes + needed_bytes > quota_bytes) {
      bool found_page = false;
      U64 oldest_page_slot = 0;
      U64 oldest_page_tick = std::numeric_limits<U64>::max();
      for (const auto &s : page_slots) {
        if (s.occupied && s.last_access_tick < oldest_page_tick) {
          oldest_page_tick = s.last_access_tick;
          oldest_page_slot = s.slot_id;
          found_page = true;
        }
      }

      bool found_session = false;
      U64 oldest_sess_key = 0;
      U64 oldest_sess_tick = std::numeric_limits<U64>::max();
      for (const auto &[key, entry] : sessions) {
        if (skip_session_key && key == *skip_session_key) {
          continue;
        }
        if (entry.last_access_tick < oldest_sess_tick) {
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
          unlink_paths.push_back(it->second.file_path);
          sessions.erase(it);
          ++lru_evictions;
        }
      }
    }
    return true;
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
      ++active_page_blocks;
      fd = page_fd;
    }

    post_eviction_cleanup(evicted_slots, unlink_paths);

    // Format 4 KiB-aligned disk block (header + payload + zero tail).
    AlignedByteBuffer io_buf(static_cast<std::size_t>(stride));
    PageBlockDiskHeader hdr;
    hdr.magic = kPageMagic;
    hdr.version = kFormatVersion;
    hdr.slot_id = slot_id;
    hdr.generation = generation;
    hdr.payload_bytes = payload_size;
    hdr.payload_crc32 = payload_crc;
    hdr.rope_scaling_mode = mode_u32;
    hdr.rope_tier_hash = tier_hash;
    hdr.header_crc32 = compute_page_header_crc(hdr);

    std::memcpy(io_buf.data(), &hdr, sizeof(hdr));
    std::memcpy(io_buf.data() + sizeof(hdr), data.data(), payload_size);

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
      total_bytes_written += stride;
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

  bool read_page_block_impl(const NvmePageHandle &handle,
                            std::span<std::byte> dst,
                            std::optional<RopeScalingMode> expected_rope_mode,
                            double expected_yarn_factor) {
    if (!handle.valid() || dst.size() < handle.byte_size) {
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

    AlignedByteBuffer io_buf(static_cast<std::size_t>(stride));
    if (!pread_all(fd, io_buf.data(), static_cast<std::size_t>(stride),
                   static_cast<off_t>(offset))) {
      return false;
    }

    PageBlockDiskHeader hdr;
    std::memcpy(&hdr, io_buf.data(), sizeof(hdr));
    const bool header_ok =
        hdr.magic == kPageMagic && hdr.version == kFormatVersion &&
        hdr.slot_id == handle.slot_id && hdr.generation == handle.generation &&
        hdr.payload_bytes == handle.byte_size &&
        hdr.rope_tier_hash == entry_tier_hash &&
        hdr.rope_scaling_mode == entry_rope_mode &&
        hdr.header_crc32 == compute_page_header_crc(hdr);

    bool payload_ok = false;
    if (header_ok) {
      const auto payload_span = std::span<const std::byte>(
          io_buf.data() + sizeof(hdr), handle.byte_size);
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

    std::memcpy(dst.data(), io_buf.data() + sizeof(hdr), handle.byte_size);
    {
      std::scoped_lock lock(state_mutex);
      total_bytes_read += stride;
      ++page_recalls;
    }
    return true;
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

    const U64 prompt_bytes =
        static_cast<U64>(data.prompt_tokens.size()) * sizeof(U32);
    const U64 rope_pos_bytes =
        static_cast<U64>(data.kv_page_rope_positions.size()) * sizeof(U32);
    const U64 payload_bytes =
        static_cast<U64>(data.execution_identity.size()) + prompt_bytes +
        static_cast<U64>(data.kv_pages_blob.size()) +
        static_cast<U64>(data.gdn_uma_slab_blob.size()) +
        static_cast<U64>(data.mtp_kv_blob.size()) +
        static_cast<U64>(data.mtp_pending_trunk.size()) +
        static_cast<U64>(data.anchor_logits.size()) +
        static_cast<U64>(data.user_metadata.size()) + rope_pos_bytes;
    const U64 total_file_bytes = kAlign + align_up(payload_bytes, kAlign);

    std::filesystem::path final_path;
    std::filesystem::path tmp_path;
    std::vector<U64> evicted_slots;
    std::vector<std::filesystem::path> unlink_paths;

    {
      std::scoped_lock lock(state_mutex);
      if (!ready) {
        return false;
      }
      // If replacing an existing scoped session key, account for its freed bytes first.
      U64 existing_bytes = 0ULL;
      if (const auto it = sessions.find(scoped_key); it != sessions.end()) {
        existing_bytes = it->second.disk_bytes;
      }
      const U64 net_needed =
          (total_file_bytes > existing_bytes) ? (total_file_bytes - existing_bytes)
                                              : 0ULL;
      if (total_file_bytes > quota_bytes) {
        return false;
      }
      if (net_needed > 0ULL &&
          !evict_lru_for_bytes_locked(net_needed, evicted_slots, unlink_paths,
                                      scoped_key)) {
        return false;
      }
      final_path = session_path_for_scoped(scoped_key);
      const U64 tmp_id =
          tmp_file_seq.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
      tmp_path = final_path;
      tmp_path += ".kvmem." + std::to_string(tmp_id) + ".tmp";
    }

    post_eviction_cleanup(evicted_slots, unlink_paths);

    // Serialize into one 4 KiB-aligned buffer for single direct F_NOCACHE write.
    AlignedByteBuffer io_buf(static_cast<std::size_t>(total_file_bytes));
    std::byte *cursor = io_buf.data() + kAlign;
    const auto append_bytes = [&](const void *src, std::size_t n) {
      if (n > 0U) {
        std::memcpy(cursor, src, n);
        cursor += n;
      }
    };
    append_bytes(data.execution_identity.data(), data.execution_identity.size());
    append_bytes(data.prompt_tokens.data(), static_cast<std::size_t>(prompt_bytes));
    append_bytes(data.kv_pages_blob.data(), data.kv_pages_blob.size());
    append_bytes(data.gdn_uma_slab_blob.data(), data.gdn_uma_slab_blob.size());
    append_bytes(data.mtp_kv_blob.data(), data.mtp_kv_blob.size());
    append_bytes(data.mtp_pending_trunk.data(), data.mtp_pending_trunk.size());
    append_bytes(data.anchor_logits.data(), data.anchor_logits.size());
    append_bytes(data.user_metadata.data(), data.user_metadata.size());
    append_bytes(data.kv_page_rope_positions.data(),
                 static_cast<std::size_t>(rope_pos_bytes));

    const U32 payload_crc = NvmeKvTier::crc32(std::span<const std::byte>(
        io_buf.data() + kAlign, static_cast<std::size_t>(payload_bytes)));

    SessionDiskHeader hdr;
    hdr.magic = kSessionMagic;
    hdr.version = kFormatVersion;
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
    hdr.flags = data.has_anchor_logits ? 1U : 0U;
    hdr.identity_bytes = static_cast<U32>(data.execution_identity.size());
    hdr.prompt_token_count = static_cast<U32>(data.prompt_tokens.size());
    hdr.kv_pages_blob_bytes = static_cast<U64>(data.kv_pages_blob.size());
    hdr.gdn_uma_slab_bytes = static_cast<U64>(data.gdn_uma_slab_blob.size());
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
    hdr.header_crc32 = compute_session_header_crc(hdr);
    std::memcpy(io_buf.data(), &hdr, sizeof(hdr));

    const int fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
      return false;
    }
    set_nocache(fd);
    const bool write_ok = pwrite_all(
        fd, io_buf.data(), static_cast<std::size_t>(total_file_bytes), 0);
    ::close(fd);
    if (!write_ok) {
      std::error_code ec;
      std::filesystem::remove(tmp_path, ec);
      return false;
    }

    std::vector<U64> post_evicted_slots;
    std::vector<std::filesystem::path> post_unlink_paths;
    {
      std::scoped_lock lock(state_mutex);
      if (!ready) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        return false;
      }
      U64 cur_existing = 0ULL;
      if (const auto it = sessions.find(scoped_key); it != sessions.end()) {
        cur_existing = it->second.disk_bytes;
      }
      const U64 cur_net = (total_file_bytes > cur_existing)
                              ? (total_file_bytes - cur_existing)
                              : 0ULL;
      if (cur_net > 0ULL &&
          !evict_lru_for_bytes_locked(cur_net, post_evicted_slots,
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
        session_used_bytes -= std::min(session_used_bytes, it->second.disk_bytes);
      }
      sessions[scoped_key] = SessionEntry{
          .scoped_key = scoped_key,
          .base_session_key = session_key,
          .rope_scaling_mode = mode_u32,
          .rope_tier_hash = tier_hash,
          .file_path = final_path,
          .disk_bytes = total_file_bytes,
          .last_access_tick = ++clock_tick,
      };
      session_used_bytes += total_file_bytes;
      total_bytes_written += total_file_bytes;
    }
    post_eviction_cleanup(post_evicted_slots, post_unlink_paths);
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
      it->second.last_access_tick = ++clock_tick;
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

    AlignedByteBuffer io_buf(static_cast<std::size_t>(file_size));
    const bool read_ok =
        pread_all(fd, io_buf.data(), static_cast<std::size_t>(file_size), 0);
    ::close(fd);
    if (!read_ok) {
      invalidate_corrupted_session(scoped_key, path);
      return std::nullopt;
    }

    SessionDiskHeader hdr;
    std::memcpy(&hdr, io_buf.data(), sizeof(hdr));
    const bool header_ok =
        hdr.magic == kSessionMagic && hdr.version == kFormatVersion &&
        hdr.session_key == session_key &&
        hdr.rope_scaling_mode == expected_mode_u32 &&
        hdr.rope_tier_hash == expected_tier_hash &&
        hdr.header_crc32 == compute_session_header_crc(hdr) &&
        hdr.total_payload_bytes <= file_size - kAlign;
    if (!header_ok) {
      invalidate_corrupted_session(scoped_key, path);
      return std::nullopt;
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
        io_buf.data() + kAlign, static_cast<std::size_t>(hdr.total_payload_bytes)));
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
    out.rope_scaling_mode = static_cast<RopeScalingMode>(hdr.rope_scaling_mode);
    out.rope_yarn_factor = hdr.rope_yarn_factor;

    const std::byte *cursor = io_buf.data() + kAlign;
    const auto read_vec = [&](std::vector<std::byte> &dst, U64 n) {
      dst.resize(static_cast<std::size_t>(n));
      if (n > 0ULL) {
        std::memcpy(dst.data(), cursor, static_cast<std::size_t>(n));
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
    read_vec(out.kv_pages_blob, hdr.kv_pages_blob_bytes);
    read_vec(out.gdn_uma_slab_blob, hdr.gdn_uma_slab_bytes);
    read_vec(out.mtp_kv_blob, hdr.mtp_kv_blob_bytes);
    read_vec(out.mtp_pending_trunk, hdr.mtp_pending_trunk_bytes);
    read_vec(out.anchor_logits, hdr.anchor_logits_bytes);
    read_vec(out.user_metadata, hdr.user_metadata_bytes);
    out.kv_page_rope_positions.resize(hdr.kv_page_rope_pos_count);
    const std::size_t rope_pos_bytes_in =
        static_cast<std::size_t>(hdr.kv_page_rope_pos_count) * sizeof(U32);
    if (rope_pos_bytes_in > 0U) {
      std::memcpy(out.kv_page_rope_positions.data(), cursor, rope_pos_bytes_in);
      cursor += rope_pos_bytes_in;
    }

    {
      std::scoped_lock lock(state_mutex);
      total_bytes_read += file_size;
      ++session_restores;
    }
    return out;
  }

  void invalidate_corrupted_session(U64 session_key,
                                    const std::filesystem::path &path) {
    {
      std::scoped_lock lock(state_mutex);
      ++crc_errors;
      if (const auto it = sessions.find(session_key); it != sessions.end()) {
        session_used_bytes -= std::min(session_used_bytes, it->second.disk_bytes);
        sessions.erase(it);
      }
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
};

NvmeKvTier::NvmeKvTier(NvmeKvTierConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}

NvmeKvTier::~NvmeKvTier() = default;

bool NvmeKvTier::ready() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->ready;
}

U64 NvmeKvTier::quota_bytes() const noexcept { return impl_->quota_bytes; }

const std::filesystem::path &NvmeKvTier::root_dir() const noexcept {
  return impl_->root_dir;
}

const std::filesystem::path &NvmeKvTier::page_file_path() const noexcept {
  return impl_->page_file_path;
}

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
  return impl_->session_path_for_scoped(
      scoped_session_key(session_key, rope_mode, rope_yarn_factor));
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

bool NvmeKvTier::read_page_block(
    const NvmePageHandle &handle, std::span<std::byte> dst,
    std::optional<RopeScalingMode> expected_rope_mode,
    double expected_yarn_factor) {
  return impl_->read_page_block_impl(handle, dst, expected_rope_mode,
                                     expected_yarn_factor);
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
    to_remove = it->second.file_path;
    impl_->sessions.erase(it);
  }
  std::error_code ec;
  std::filesystem::remove(to_remove, ec);
  return true;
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
  std::scoped_lock lock(impl_->state_mutex);
  NvmeKvTierStats st;
  st.quota_bytes = impl_->quota_bytes;
  st.page_used_bytes = impl_->page_used_bytes;
  st.session_used_bytes = impl_->session_used_bytes;
  st.used_bytes = impl_->page_used_bytes + impl_->session_used_bytes;
  st.active_page_blocks = impl_->active_page_blocks;
  st.active_sessions = impl_->sessions.size();
  st.total_bytes_written = impl_->total_bytes_written;
  st.total_bytes_read = impl_->total_bytes_read;
  st.lru_evictions = impl_->lru_evictions;
  st.crc_errors = impl_->crc_errors;
  st.orphans_cleaned = impl_->orphans_cleaned;
  st.page_recalls = impl_->page_recalls;
  st.session_restores = impl_->session_restores;
  st.nocache_enabled = impl_->nocache_enabled;
  return st;
}

} // namespace omlx::m5
