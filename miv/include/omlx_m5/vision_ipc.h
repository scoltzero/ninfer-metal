#pragma once

#include "omlx_m5/vision.h"

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace omlx::m5::vision_ipc {

inline constexpr std::uint32_t kVisionIpcMagic = 0x4D495656u; // "MIVV"
inline constexpr std::uint32_t kVisionIpcVersion = 1u;

struct ScopedTempVisionFile {
  std::string path;
  ~ScopedTempVisionFile() {
    if (!path.empty()) {
      ::unlink(path.c_str());
    }
  }
  void release() noexcept { path.clear(); }
};

namespace detail {

struct ScopedFd {
  int fd = -1;
  ~ScopedFd() {
    if (fd >= 0) {
      ::close(fd);
    }
  }
};

inline void write_exact(int fd, const void *buf, std::size_t bytes) {
  const auto *ptr = static_cast<const std::uint8_t *>(buf);
  std::size_t off = 0;
  while (off < bytes) {
    const ssize_t n = ::write(fd, ptr + off, bytes - off);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      throw std::runtime_error("failed writing vision IPC payload");
    }
    off += static_cast<std::size_t>(n);
  }
}

inline void read_exact(int fd, void *buf, std::size_t bytes) {
  auto *ptr = static_cast<std::uint8_t *>(buf);
  std::size_t off = 0;
  while (off < bytes) {
    const ssize_t n = ::read(fd, ptr + off, bytes - off);
    if (n == 0) {
      throw std::runtime_error("truncated vision IPC payload");
    }
    if (n < 0) {
      if (errno == EINTR)
        continue;
      throw std::runtime_error("failed reading vision IPC payload");
    }
    off += static_cast<std::size_t>(n);
  }
}

} // namespace detail

// Serializes VisionRequestInput to a new mode-0600 temporary file under /tmp.
// Caller receives a ScopedTempVisionFile that unlinks the file on destruction
// unless released (e.g. only if another safeguard owns cleanup, though keeping
// it or releasing after RPC acknowledgment is recommended).
[[nodiscard]] inline ScopedTempVisionFile
write_vision_payload_temp_file(const VisionRequestInput &input) {
  std::string tmpl = "/tmp/miv_vis_XXXXXX";
  std::vector<char> path_buf(tmpl.begin(), tmpl.end());
  path_buf.push_back('\0');
  detail::ScopedFd fd{::mkstemp(path_buf.data())};
  if (fd.fd < 0) {
    throw std::runtime_error("mkstemp failed for vision IPC payload");
  }
  ::fchmod(fd.fd, S_IRUSR | S_IWUSR);
  ScopedTempVisionFile guard;
  guard.path.assign(path_buf.data());

  const std::uint32_t hdr[4] = {
      kVisionIpcMagic,
      kVisionIpcVersion,
      static_cast<std::uint32_t>(input.images.size()),
      static_cast<std::uint32_t>(input.spans.size()),
  };
  detail::write_exact(fd.fd, hdr, sizeof(hdr));
  for (const auto &im : input.images) {
    detail::write_exact(fd.fd, im.sha256.data(), 32U);
    const std::int32_t dims[3] = {im.grid_t, im.grid_h, im.grid_w};
    detail::write_exact(fd.fd, dims, sizeof(dims));
    const std::uint64_t patch_u16 = im.patches_bf16.size();
    detail::write_exact(fd.fd, &patch_u16, sizeof(patch_u16));
    if (patch_u16 > 0U) {
      detail::write_exact(fd.fd, im.patches_bf16.data(),
                          patch_u16 * sizeof(std::uint16_t));
    }
  }
  for (const auto &sp : input.spans) {
    const std::uint64_t fields[3] = {
        static_cast<std::uint64_t>(sp.image_index),
        static_cast<std::uint64_t>(sp.token_offset),
        static_cast<std::uint64_t>(sp.token_count),
    };
    detail::write_exact(fd.fd, fields, sizeof(fields));
  }
  return guard;
}

// Opens `path`, immediately unlinks it from the filesystem, reads & validates
// the VisionRequestInput payload, and closes the descriptor via RAII.
[[nodiscard]] inline std::shared_ptr<VisionRequestInput>
read_and_unlink_vision_payload_file(const std::string &path) {
  detail::ScopedFd fd{::open(path.c_str(), O_RDONLY)};
  ::unlink(path.c_str());
  if (fd.fd < 0) {
    throw std::runtime_error("failed to open vision IPC payload file");
  }
  std::uint32_t hdr[4] = {};
  detail::read_exact(fd.fd, hdr, sizeof(hdr));
  if (hdr[0] != kVisionIpcMagic || hdr[1] != kVisionIpcVersion ||
      hdr[2] > 64U || hdr[3] > 256U) {
    throw std::invalid_argument("invalid vision IPC payload header");
  }
  auto out = std::make_shared<VisionRequestInput>();
  out->images.resize(hdr[2]);
  for (std::uint32_t i = 0; i < hdr[2]; ++i) {
    auto &im = out->images[i];
    detail::read_exact(fd.fd, im.sha256.data(), 32U);
    std::int32_t dims[3] = {};
    detail::read_exact(fd.fd, dims, sizeof(dims));
    im.grid_t = dims[0];
    im.grid_h = dims[1];
    im.grid_w = dims[2];
    std::uint64_t patch_u16 = 0;
    detail::read_exact(fd.fd, &patch_u16, sizeof(patch_u16));
    if (patch_u16 > 512ULL * 1024ULL * 1024ULL) {
      throw std::invalid_argument("vision IPC patch buffer exceeds safety limit");
    }
    im.patches_bf16.resize(static_cast<std::size_t>(patch_u16));
    if (patch_u16 > 0U) {
      detail::read_exact(fd.fd, im.patches_bf16.data(),
                         patch_u16 * sizeof(std::uint16_t));
    }
  }
  out->spans.resize(hdr[3]);
  for (std::uint32_t i = 0; i < hdr[3]; ++i) {
    std::uint64_t fields[3] = {};
    detail::read_exact(fd.fd, fields, sizeof(fields));
    out->spans[i].image_index = static_cast<std::size_t>(fields[0]);
    out->spans[i].token_offset = static_cast<std::size_t>(fields[1]);
    out->spans[i].token_count = static_cast<std::size_t>(fields[2]);
  }
  return out;
}

} // namespace omlx::m5::vision_ipc
