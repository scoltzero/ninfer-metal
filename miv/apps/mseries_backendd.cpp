#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/task_info.h>
#endif

#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "omlx_m5/engine.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/request_stats_json.h"
#include "omlx_m5/vision_ipc.h"

#ifndef NINFER_METAL_DISPLAY_VERSION
#define NINFER_METAL_DISPLAY_VERSION "miv-v0.02"
#endif
#ifndef NINFER_METAL_CODENAME
#define NINFER_METAL_CODENAME "miv"
#endif
#ifndef NINFER_METAL_SEMVER
#define NINFER_METAL_SEMVER "0.0.2"
#endif
#ifndef NINFER_METAL_CORE_ABI
#define NINFER_METAL_CORE_ABI 1
#endif

namespace {

using Json = nlohmann::json;
constexpr std::uint32_t kProtocolVersion = 2;
constexpr std::size_t kMaximumMessageBytes = 16U * 1024U * 1024U;
constexpr int kListenBacklog = 16;

std::atomic<int> g_wakeup_write_fd{-1};

extern "C" void handle_termination_signal(int /*signum*/) {
  const int fd = g_wakeup_write_fd.load(std::memory_order_relaxed);
  if (fd >= 0) {
    const char byte = 1;
    const auto written = ::write(fd, &byte, 1);
    (void)written;
  }
}

class FileDescriptor final {
public:
  explicit FileDescriptor(int value = -1) : value_(value) {}
  ~FileDescriptor() {
    if (value_ >= 0) {
      ::close(value_);
    }
  }
  FileDescriptor(const FileDescriptor &) = delete;
  FileDescriptor &operator=(const FileDescriptor &) = delete;
  FileDescriptor(FileDescriptor &&other) noexcept
      : value_(std::exchange(other.value_, -1)) {}
  FileDescriptor &operator=(FileDescriptor &&other) noexcept {
    if (this != &other) {
      if (value_ >= 0) {
        ::close(value_);
      }
      value_ = std::exchange(other.value_, -1);
    }
    return *this;
  }
  [[nodiscard]] int get() const { return value_; }

private:
  int value_;
};

class SocketPathGuard final {
public:
  explicit SocketPathGuard(std::filesystem::path path)
      : path_(std::move(path)) {}
  ~SocketPathGuard() {
    std::error_code error;
    std::filesystem::remove(path_, error);
  }

private:
  std::filesystem::path path_;
};

class SignalGuard final {
public:
  explicit SignalGuard(int wakeup_write_fd) {
    g_wakeup_write_fd.store(wakeup_write_fd, std::memory_order_release);
    std::signal(SIGPIPE, SIG_IGN);

    struct sigaction action {};
    action.sa_handler = handle_termination_signal;
    sigemptyset(&action.sa_mask);
    action.sa_flags = 0;
    (void)::sigaction(SIGTERM, &action, &old_sigterm_);
    (void)::sigaction(SIGINT, &action, &old_sigint_);
  }

  ~SignalGuard() {
    g_wakeup_write_fd.store(-1, std::memory_order_release);
    (void)::sigaction(SIGTERM, &old_sigterm_, nullptr);
    (void)::sigaction(SIGINT, &old_sigint_, nullptr);
  }

  SignalGuard(const SignalGuard &) = delete;
  SignalGuard &operator=(const SignalGuard &) = delete;

private:
  struct sigaction old_sigterm_ {};
  struct sigaction old_sigint_ {};
};

class MessageTooLargeError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

[[noreturn]] void system_error(std::string_view operation) {
  throw std::runtime_error(std::string(operation) + ": " +
                           std::strerror(errno));
}

void set_cloexec(int fd) {
  const int flags = ::fcntl(fd, F_GETFD, 0);
  if (flags >= 0) {
    (void)::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
  }
}

void set_nonblocking(int fd, bool enabled) {
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0) {
    system_error("fcntl(F_GETFL)");
  }
  const int updated = enabled ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK);
  if (::fcntl(fd, F_SETFL, updated) != 0) {
    system_error("fcntl(F_SETFL)");
  }
}

void configure_socket_nosigpipe(int fd) {
#ifdef SO_NOSIGPIPE
  const int one = 1;
  (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#else
  (void)fd;
#endif
}

void trigger_wakeup_pipe(int wakeup_write_fd) noexcept {
  if (wakeup_write_fd >= 0) {
    const char byte = 1;
    const auto written = ::write(wakeup_write_fd, &byte, 1);
    (void)written;
  }
}

bool is_stop_signaled(int wakeup_read_fd) noexcept {
  if (wakeup_read_fd < 0) {
    return false;
  }
  pollfd pfd{.fd = wakeup_read_fd, .events = POLLIN, .revents = 0};
  const int ready = ::poll(&pfd, 1, 0);
  return ready > 0 && (pfd.revents & (POLLIN | POLLHUP | POLLERR)) != 0;
}

std::uint64_t current_phys_footprint_bytes() noexcept {
#ifdef __APPLE__
  task_vm_info_data_t vm_info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  const kern_return_t kr =
      task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&vm_info), &count);
  if (kr == KERN_SUCCESS) {
    return static_cast<std::uint64_t>(vm_info.phys_footprint);
  }
#endif
  return 0;
}

class LineReader final {
public:
  explicit LineReader(int socket, int stop_fd)
      : socket_(socket), stop_fd_(stop_fd) {
    buffer_.reserve(4096);
  }

  std::optional<std::string> read_line() {
    for (;;) {
      const auto newline = buffer_.find('\n', scan_offset_);
      if (newline != std::string::npos) {
        if (newline > kMaximumMessageBytes) {
          throw MessageTooLargeError("sidecar message exceeds the size limit");
        }
        std::string line = buffer_.substr(0, newline);
        if (!line.empty() && line.back() == '\r') {
          line.pop_back();
        }
        buffer_.erase(0, newline + 1);
        scan_offset_ = 0;
        return line;
      }
      scan_offset_ = buffer_.size();
      if (buffer_.size() > kMaximumMessageBytes) {
        throw MessageTooLargeError("sidecar message exceeds the size limit");
      }

      std::array<pollfd, 2> pfds{{
          {.fd = socket_, .events = POLLIN, .revents = 0},
          {.fd = stop_fd_, .events = POLLIN, .revents = 0},
      }};
      const pollfd *pfd_ptr = pfds.data();
      const nfds_t nfds = stop_fd_ >= 0 ? 2 : 1;
      const int ready = ::poll(const_cast<pollfd *>(pfd_ptr), nfds, -1);
      if (ready < 0) {
        if (errno == EINTR) {
          continue;
        }
        system_error("poll");
      }
      if (stop_fd_ >= 0 &&
          (pfds[1].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
        return std::nullopt;
      }

      std::array<char, 8192> chunk{};
      const auto received = ::recv(socket_, chunk.data(), chunk.size(), 0);
      if (received == 0) {
        if (buffer_.empty()) {
          return std::nullopt;
        }
        if (buffer_.size() > kMaximumMessageBytes) {
          throw MessageTooLargeError("sidecar message exceeds the size limit");
        }
        std::string tail = std::move(buffer_);
        buffer_.clear();
        scan_offset_ = 0;
        if (!tail.empty() && tail.back() == '\r') {
          tail.pop_back();
        }
        return tail;
      }
      if (received < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
          continue;
        }
        if (errno == ECONNRESET || errno == EPIPE || errno == ENOTCONN ||
            errno == EBADF) {
          return std::nullopt;
        }
        system_error("recv");
      }
      buffer_.append(chunk.data(), static_cast<std::size_t>(received));
    }
  }

  [[nodiscard]] bool has_buffered_data() const noexcept {
    return !buffer_.empty();
  }

private:
  int socket_;
  int stop_fd_;
  std::string buffer_;
  std::size_t scan_offset_ = 0;
};

[[nodiscard]] bool write_all(int socket, std::string value) {
  value.push_back('\n');
  std::size_t offset = 0;
  while (offset < value.size()) {
    const auto written =
        ::send(socket, value.data() + offset, value.size() - offset, 0);
    if (written < 0) {
      if (errno == EINTR) {
        continue;
      }
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        pollfd pfd{.fd = socket, .events = POLLOUT, .revents = 0};
        (void)::poll(&pfd, 1, 100);
        continue;
      }
      if (errno == EPIPE || errno == ECONNRESET || errno == ENOTCONN ||
          errno == EBADF) {
        return false;
      }
      system_error("send");
    }
    offset += static_cast<std::size_t>(written);
  }
  return true;
}

std::string_view to_string(omlx::m5::EventKind value) {
  switch (value) {
  case omlx::m5::EventKind::tokens:
    return "tokens";
  case omlx::m5::EventKind::finished:
    return "finished";
  case omlx::m5::EventKind::aborted:
    return "aborted";
  case omlx::m5::EventKind::failed:
    return "failed";
  }
  throw std::invalid_argument("unknown event kind");
}

Json event_json(const omlx::m5::TokenEvent &event) {
  Json result = {
      {"request_id", event.request_id},
      {"tokens", event.tokens},
      {"kind", to_string(event.kind)},
      {"finish_reason", event.finish_reason},
      {"error", event.error},
  };
  if (event.request_stats) {
    result["request_stats"] = *event.request_stats;
  }
  return result;
}

omlx::m5::SpeculativeBackend speculative_backend(std::string_view value) {
  if (value == "none") {
    return omlx::m5::SpeculativeBackend::none;
  }
  if (value == "mtp") {
    return omlx::m5::SpeculativeBackend::mtp;
  }
  if (value == "dflash") {
    return omlx::m5::SpeculativeBackend::dflash;
  }
  if (value == "dflash2") {
    return omlx::m5::SpeculativeBackend::dflash2;
  }
  throw std::invalid_argument("unsupported speculative backend");
}

std::string override_value_to_string(const Json &value,
                                     std::string_view key,
                                     bool bool_as_on_off = true) {
  if (value.is_string()) {
    return value.get<std::string>();
  }
  if (value.is_boolean() && bool_as_on_off) {
    return value.get<bool>() ? "on" : "off";
  }
  if (value.is_number_unsigned()) {
    return std::to_string(value.get<std::uint64_t>());
  }
  if (value.is_number_integer()) {
    return std::to_string(value.get<std::int64_t>());
  }
  if (value.is_number_float()) {
    return std::to_string(value.get<double>());
  }
  throw std::invalid_argument(std::string(key) +
                              " has an unsupported override value type");
}

std::string expand_user_path(const std::string &path) {
  if (path.empty() || path.front() != '~') {
    return path;
  }
  if (path.size() == 1 || path[1] == '/') {
    if (const char *home = std::getenv("HOME"); home && *home) {
      std::string base(home);
      if (path.size() > 1 && base.size() > 1 && base.back() == '/') {
        base.pop_back();
      }
      return base + path.substr(1);
    }
  }
  return path;
}

std::string parse_lora_mode_strict(std::string_view value,
                                   std::string_view source) {
  if (value == "merge" || value == "bypass") {
    return std::string(value);
  }
  throw std::invalid_argument("unsupported " + std::string(source) +
                              " (expected 'merge' or 'bypass'): " +
                              std::string(value));
}

bool parse_json_bool_or_toggle(const Json &node, std::string_view key) {
  if (node.is_boolean()) {
    return node.get<bool>();
  }
  if (node.is_string()) {
    const std::string val = node.get<std::string>();
    if (val == "on" || val == "ON" || val == "1" || val == "true" ||
        val == "TRUE") {
      return true;
    }
    if (val == "off" || val == "OFF" || val == "0" || val == "false" ||
        val == "FALSE") {
      return false;
    }
  }
  throw std::invalid_argument(std::string(key) +
                              " must be a boolean or on/off string");
}

struct CliOptions {
  bool show_version = false;
  bool describe = false;
  bool show_help = false;
  bool exit_on_disconnect = false;
  std::filesystem::path socket_path;
  std::optional<std::string> default_lora_adapter;
  std::optional<std::string> default_lora_mode;
};

omlx::m5::LoadOptions load_options(const Json &value,
                                   const CliOptions &cli_defaults = {}) {
  omlx::m5::LoadOptions result;
  const bool is_fake = value.value("fake", false);
  result.model_dir = expand_user_path(value.value("model_dir", ""));
  result.draft_dir = expand_user_path(value.value("draft_dir", ""));
  result.draft_policy = value.value("draft_policy", std::string("auto"));
  result.draft_dir_v1 = expand_user_path(value.value("draft_dir_v1", ""));
  result.draft_dir_v2 = expand_user_path(value.value("draft_dir_v2", ""));
  result.max_concurrency = value.value("max_concurrency", is_fake ? 1 : 4);
  result.max_context = value.value("max_context", 32768);
  result.ple_residency = value.value("ple_residency", std::string("auto"));
  result.cached_states = value.value("cached_states", std::string("exact"));
  result.kv_dtype = value.value("kv_dtype", is_fake ? "bf16" : "affine4_g128");
  result.prefill_engine = value.value("prefill_engine", "auto");
  result.prefix_cache_nvme_spill = value.value("prefix_cache_nvme_spill", result.prefix_cache_nvme_spill);
  result.prefix_cache_persist_on_shutdown = value.value("prefix_cache_persist_on_shutdown", result.prefix_cache_persist_on_shutdown);
  result.spec_search = value.value("spec_search", "auto");
  result.sampling_contract = value.value(
      "sampling_contract", is_fake ? "legacy_rejection_v1"
                                   : omlx::m5::kDefaultServingSamplingContract);
  if (value.contains("memory_budget_bytes") &&
      !value.at("memory_budget_bytes").is_null()) {
    const auto &mb = value.at("memory_budget_bytes");
    if (mb.is_number_unsigned()) {
      result.memory_budget_bytes = mb.get<std::uint64_t>();
    } else if (mb.is_number_integer() && mb.get<std::int64_t>() >= 0) {
      result.memory_budget_bytes =
          static_cast<std::uint64_t>(mb.get<std::int64_t>());
    } else {
      throw std::invalid_argument(
          "memory_budget_bytes must be a non-negative integer");
    }
  }

  if (value.contains("speculative")) {
    const auto &speculative = value.at("speculative");
    if (!speculative.is_object()) {
      throw std::invalid_argument("speculative must be an object");
    }
    result.speculative.backend =
        speculative_backend(speculative.value("backend", "none"));
    result.speculative.draft_tokens = speculative.value("draft_tokens", 0U);
  } else {
    if (value.contains("speculative_backend")) {
      result.speculative.backend = speculative_backend(
          value.at("speculative_backend").get<std::string>());
    }
    if (value.contains("draft_tokens")) {
      result.speculative.draft_tokens =
          value.at("draft_tokens").get<std::uint32_t>();
    }
  }

  const auto overrides = value.value("path_overrides", Json::object());
  if (!overrides.is_object()) {
    throw std::invalid_argument("path_overrides must be an object");
  }
  for (const auto &[key, selected] : overrides.items()) {
    result.path_overrides.emplace(key, override_value_to_string(selected, key));
  }

  // Expose all runtime/backend load tunables cleanly at top-level as well as
  // through path_overrides so sidecar clients can pass structured JSON fields.
  constexpr std::array<std::pair<std::string_view, std::string_view>, 25>
      kTopLevelOverrideAliases{{
          {"prefix_cache_bytes", "prefix_cache_bytes"},
          {"pin_prefix_min_tokens", "pin_prefix_min_tokens"},
          {"rolling_prefix_cache", "rolling_prefix_cache"},
          {"flash_nax_prefill", "flash_nax_prefill"},
          {"batch_mode", "batch_mode"},
          {"batch_projection_prototype", "batch_projection_prototype"},
          {"attention_split_kv", "attention_split_kv"},
          {"target_verify_selector", "target_verify_selector"},
          {"artifact", "artifact"},
          {"artifact_path", "artifact"},
          {"draft_artifact", "draft_artifact"},
          {"draft_artifact_path", "draft_artifact"},
          {"kernel_directory", "kernel_directory"},
          {"qwen_ar_metallib", "qwen_ar_metallib"},
          {"dflash2_metallib", "dflash2_metallib"},
          {"linear_route_ab", "linear_route_ab"},
          {"moe_route_ab", "moe_route_ab"},
          {"enable_mtp", "enable_mtp"},
          {"mtp_draft_tokens", "mtp_draft_tokens"},
          {"mtp_fixed_depth", "mtp_fixed_depth"},
          {"mtp_artifact", "mtp_artifact"},
          {"mtp_artifact_path", "mtp_artifact_path"},
          {"engram_artifact", "engram_artifact"},
          {"engram_artifact_path", "engram_artifact_path"},
      }};
  for (const auto &[json_key, override_key] : kTopLevelOverrideAliases) {
    const std::string key_str(json_key);
    const std::string target_key(override_key);
    if (value.contains(key_str) && !value.at(key_str).is_null() &&
        !result.path_overrides.contains(target_key)) {
      const auto serialized =
          override_value_to_string(value.at(key_str), json_key);
      if (!serialized.empty()) {
        result.path_overrides.emplace(target_key, serialized);
      }
    }
  }
  if (!result.path_overrides.contains("prefix_cache_bytes") &&
      value.contains("prefix_cache_gb") &&
      !value.at("prefix_cache_gb").is_null()) {
    const double gb = value.at("prefix_cache_gb").get<double>();
    if (!(gb >= 0.0) || gb > 128.0) {
      throw std::invalid_argument("prefix_cache_gb must be in [0, 128]");
    }
    const auto bytes =
        static_cast<std::uint64_t>(gb * static_cast<double>(1ULL << 30));
    result.path_overrides.emplace("prefix_cache_bytes", std::to_string(bytes));
  }

  auto read_lora_adapter_key = [&](const char *key) -> std::optional<std::string> {
    if (!value.contains(key)) {
      return std::nullopt;
    }
    const auto &node = value.at(key);
    if (node.is_null()) {
      return std::string{};
    }
    if (node.is_string()) {
      return expand_user_path(node.get<std::string>());
    }
    throw std::invalid_argument(std::string(key) + " must be a string or null");
  };

  if (const auto explicit_lora = read_lora_adapter_key("lora_adapter");
      explicit_lora.has_value()) {
    result.lora_adapter = *explicit_lora;
  } else if (const auto alias_lora = read_lora_adapter_key("lora");
             alias_lora.has_value()) {
    result.lora_adapter = *alias_lora;
  } else if (const auto it = result.path_overrides.find("lora_adapter");
             it != result.path_overrides.end()) {
    result.lora_adapter = expand_user_path(it->second);
  } else if (cli_defaults.default_lora_adapter.has_value()) {
    result.lora_adapter = *cli_defaults.default_lora_adapter;
  }

  const std::string fallback_mode =
      cli_defaults.default_lora_mode.value_or("merge");
  if (value.contains("lora_mode") && !value.at("lora_mode").is_null()) {
    if (!value.at("lora_mode").is_string()) {
      throw std::invalid_argument("lora_mode must be a string");
    }
    const std::string raw_mode = value.at("lora_mode").get<std::string>();
    result.lora_mode = raw_mode.empty()
                           ? fallback_mode
                           : parse_lora_mode_strict(raw_mode, "lora_mode");
  } else if (const auto it = result.path_overrides.find("lora_mode");
             it != result.path_overrides.end() && !it->second.empty()) {
    result.lora_mode = parse_lora_mode_strict(it->second, "lora_mode");
  } else {
    result.lora_mode = fallback_mode;
  }

  const bool explicit_backend =
      value.contains("speculative_backend") ||
      (value.contains("speculative") && value.at("speculative").contains("backend"));
  if (explicit_backend && result.speculative.backend == omlx::m5::SpeculativeBackend::none)
    result.path_overrides["enable_mtp"] = "off";

  // Strictly orthogonal prefill switches: all 96 enum/bool combinations are
  // accepted without mutual exclusion.
  if (value.contains("prefill_linear_mode") &&
      !value.at("prefill_linear_mode").is_null()) {
    if (!value.at("prefill_linear_mode").is_string()) {
      throw std::invalid_argument("prefill_linear_mode must be a string");
    }
    result.prefill_linear_mode = omlx::m5::parse_prefill_linear_mode(
        value.at("prefill_linear_mode").get<std::string>());
  } else if (const auto it = result.path_overrides.find("prefill_linear_mode");
             it != result.path_overrides.end() && !it->second.empty()) {
    result.prefill_linear_mode =
        omlx::m5::parse_prefill_linear_mode(it->second);
  }

  if (value.contains("prefill_attention_mode") &&
      !value.at("prefill_attention_mode").is_null()) {
    if (!value.at("prefill_attention_mode").is_string()) {
      throw std::invalid_argument("prefill_attention_mode must be a string");
    }
    result.prefill_attention_mode = omlx::m5::parse_prefill_attention_mode(
        value.at("prefill_attention_mode").get<std::string>());
  } else if (const auto it =
                 result.path_overrides.find("prefill_attention_mode");
             it != result.path_overrides.end() && !it->second.empty()) {
    result.prefill_attention_mode =
        omlx::m5::parse_prefill_attention_mode(it->second);
  }

  if (value.contains("prefill_sparse_minference") &&
      !value.at("prefill_sparse_minference").is_null()) {
    result.prefill_sparse_minference = parse_json_bool_or_toggle(
        value.at("prefill_sparse_minference"), "prefill_sparse_minference");
  } else if (const auto it =
                 result.path_overrides.find("prefill_sparse_minference");
             it != result.path_overrides.end() && !it->second.empty()) {
    result.prefill_sparse_minference = parse_json_bool_or_toggle(
        Json(it->second), "prefill_sparse_minference");
  }

  if (value.contains("prefill_cache_blend") &&
      !value.at("prefill_cache_blend").is_null()) {
    result.prefill_cache_blend = parse_json_bool_or_toggle(
        value.at("prefill_cache_blend"), "prefill_cache_blend");
  } else if (const auto it = result.path_overrides.find("prefill_cache_blend");
             it != result.path_overrides.end() && !it->second.empty()) {
    result.prefill_cache_blend =
        parse_json_bool_or_toggle(Json(it->second), "prefill_cache_blend");
  }

  bool ane_explicit = false;
  if (value.contains("prefill_ane_mode") &&
      !value.at("prefill_ane_mode").is_null()) {
    if (!value.at("prefill_ane_mode").is_string()) {
      throw std::invalid_argument("prefill_ane_mode must be a string");
    }
    result.prefill_ane_mode = omlx::m5::parse_prefill_ane_mode(
        value.at("prefill_ane_mode").get<std::string>());
    result.prefill_ane_offload =
        (result.prefill_ane_mode != omlx::m5::PrefillAneMode::Off);
    ane_explicit = true;
  } else if (const auto it = result.path_overrides.find("prefill_ane_mode");
             it != result.path_overrides.end() && !it->second.empty()) {
    result.prefill_ane_mode = omlx::m5::parse_prefill_ane_mode(it->second);
    result.prefill_ane_offload =
        (result.prefill_ane_mode != omlx::m5::PrefillAneMode::Off);
    ane_explicit = true;
  } else if (value.contains("prefill_ane_offload") &&
             !value.at("prefill_ane_offload").is_null()) {
    result.prefill_ane_offload = parse_json_bool_or_toggle(
        value.at("prefill_ane_offload"), "prefill_ane_offload");
    result.prefill_ane_mode = result.prefill_ane_offload
                                  ? omlx::m5::PrefillAneMode::Auto
                                  : omlx::m5::PrefillAneMode::Off;
    ane_explicit = true;
  } else if (const auto it = result.path_overrides.find("prefill_ane_offload");
             it != result.path_overrides.end() && !it->second.empty()) {
    result.prefill_ane_offload =
        parse_json_bool_or_toggle(Json(it->second), "prefill_ane_offload");
    result.prefill_ane_mode = result.prefill_ane_offload
                                  ? omlx::m5::PrefillAneMode::Auto
                                  : omlx::m5::PrefillAneMode::Off;
    ane_explicit = true;
  }
  // Legacy compatibility shim: prefill_engine = "nax_ane" maps to
  // prefill_ane_mode = "auto" (prefill_ane_offload = true) when unset, without
  // altering any other switch.
  if (!ane_explicit && result.prefill_engine == "nax_ane") {
    result.prefill_ane_mode = omlx::m5::PrefillAneMode::Auto;
    result.prefill_ane_offload = true;
  }

  // KV acceleration switches (ActKV-Lite P1 + KVMem P2 NVMe tiering).
  auto parse_u32_field = [&](const char *key, std::uint32_t &dst) {
    if (value.contains(key) && !value.at(key).is_null()) {
      const auto &node = value.at(key);
      if (node.is_number_unsigned()) {
        const auto v = node.get<std::uint64_t>();
        if (v > std::numeric_limits<std::uint32_t>::max()) {
          throw std::invalid_argument(std::string(key) + " exceeds uint32");
        }
        dst = static_cast<std::uint32_t>(v);
        return;
      }
      if (node.is_number_integer()) {
        const auto v = node.get<std::int64_t>();
        if (v < 0 || v > std::numeric_limits<std::uint32_t>::max()) {
          throw std::invalid_argument(std::string(key) +
                                      " must be a non-negative uint32");
        }
        dst = static_cast<std::uint32_t>(v);
        return;
      }
      throw std::invalid_argument(std::string(key) +
                                  " must be a non-negative integer");
    }
    if (const auto it = result.path_overrides.find(key);
        it != result.path_overrides.end() && !it->second.empty()) {
      std::uint64_t parsed = 0;
      const auto &s = it->second;
      const auto [ptr, ec] =
          std::from_chars(s.data(), s.data() + s.size(), parsed);
      if (ec != std::errc{} || ptr != s.data() + s.size() ||
          parsed > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(std::string(key) +
                                    " override must be a non-negative uint32");
      }
      dst = static_cast<std::uint32_t>(parsed);
    }
  };
  auto parse_double_field = [&](const char *key, double &dst) {
    if (value.contains(key) && !value.at(key).is_null()) {
      const auto &node = value.at(key);
      if (!node.is_number()) {
        throw std::invalid_argument(std::string(key) + " must be a number");
      }
      dst = node.get<double>();
      return;
    }
    if (const auto it = result.path_overrides.find(key);
        it != result.path_overrides.end() && !it->second.empty()) {
      char *end = nullptr;
      const double parsed = std::strtod(it->second.c_str(), &end);
      if (end != it->second.c_str() + it->second.size() ||
          !std::isfinite(parsed)) {
        throw std::invalid_argument(std::string(key) +
                                    " override must be a finite number");
      }
      dst = parsed;
    }
  };

  if (value.contains("kv_accel_mode") && !value.at("kv_accel_mode").is_null()) {
    if (!value.at("kv_accel_mode").is_string()) {
      throw std::invalid_argument("kv_accel_mode must be a string");
    }
    result.kv_accel_mode = omlx::m5::parse_kv_accel_mode(
        value.at("kv_accel_mode").get<std::string>());
  } else if (const auto it = result.path_overrides.find("kv_accel_mode");
             it != result.path_overrides.end() && !it->second.empty()) {
    result.kv_accel_mode = omlx::m5::parse_kv_accel_mode(it->second);
  }
  parse_u32_field("actkv_budget_tokens", result.actkv_budget_tokens);
  parse_u32_field("actkv_reserve_tokens", result.actkv_reserve_tokens);
  parse_u32_field("actkv_sink_pages", result.actkv_sink_pages);
  if (value.contains("actkv_adaptive_budget") &&
      !value.at("actkv_adaptive_budget").is_null()) {
    result.actkv_adaptive_budget = parse_json_bool_or_toggle(
        value.at("actkv_adaptive_budget"), "actkv_adaptive_budget");
  } else if (const auto it = result.path_overrides.find("actkv_adaptive_budget");
             it != result.path_overrides.end() && !it->second.empty()) {
    result.actkv_adaptive_budget = parse_json_bool_or_toggle(
        Json(it->second), "actkv_adaptive_budget");
  }
  double lrfu_decay = static_cast<double>(result.actkv_lrfu_decay);
  parse_double_field("actkv_lrfu_decay", lrfu_decay);
  result.actkv_lrfu_decay = static_cast<float>(lrfu_decay);
  if (value.contains("kvmem_disk_path") &&
      !value.at("kvmem_disk_path").is_null()) {
    if (!value.at("kvmem_disk_path").is_string()) {
      throw std::invalid_argument("kvmem_disk_path must be a string");
    }
    result.kvmem_disk_path =
        expand_user_path(value.at("kvmem_disk_path").get<std::string>());
  } else if (const auto it = result.path_overrides.find("kvmem_disk_path");
             it != result.path_overrides.end()) {
    result.kvmem_disk_path = expand_user_path(it->second);
  }
  parse_double_field("kvmem_disk_gb", result.kvmem_disk_gb);
  parse_u32_field("kvmem_recall_top_pages", result.kvmem_recall_top_pages);
  if (value.contains("kv_cold_ttl_seconds") &&
      !value.at("kv_cold_ttl_seconds").is_null()) {
    const auto &node = value.at("kv_cold_ttl_seconds");
    if (node.is_number_unsigned()) {
      result.kv_cold_ttl_seconds = node.get<std::uint64_t>();
    } else if (node.is_number_integer() && node.get<std::int64_t>() >= 0) {
      result.kv_cold_ttl_seconds =
          static_cast<std::uint64_t>(node.get<std::int64_t>());
    } else {
      throw std::invalid_argument("kv_cold_ttl_seconds must be non-negative");
    }
  }
  if (value.contains("kv_cold_ttl_include_pinned") &&
      !value.at("kv_cold_ttl_include_pinned").is_null()) {
    result.kv_cold_ttl_include_pinned = parse_json_bool_or_toggle(
        value.at("kv_cold_ttl_include_pinned"), "kv_cold_ttl_include_pinned");
  }
  if (value.contains("kvmem_volumes") && !value.at("kvmem_volumes").is_null()) {
    if (!value.at("kvmem_volumes").is_array()) {
      throw std::invalid_argument("kvmem_volumes must be an array");
    }
    for (const auto &v : value.at("kvmem_volumes")) {
      if (!v.is_object()) {
        throw std::invalid_argument("kvmem_volumes items must be objects");
      }
      omlx::m5::LoadOptions::NvmeVolumeSpec spec;
      spec.disk_path =
          expand_user_path(v.value("disk_path", std::string{}));
      spec.disk_gb = v.value("disk_gb", 0.0);
      spec.priority = v.value("priority", 0U);
      spec.enabled = v.value("enabled", true);
      result.kvmem_volumes.push_back(std::move(spec));
    }
  }
  omlx::m5::check_kv_accel_config(
      omlx::m5::load_options_kv_accel_config(result));

  if (value.contains("rope_scaling_mode") &&
      !value.at("rope_scaling_mode").is_null()) {
    if (!value.at("rope_scaling_mode").is_string()) {
      throw std::invalid_argument("rope_scaling_mode must be a string");
    }
    result.rope_scaling_mode = omlx::m5::parse_rope_scaling_mode(
        value.at("rope_scaling_mode").get<std::string>());
  } else if (const auto it = result.path_overrides.find("rope_scaling_mode");
             it != result.path_overrides.end() && !it->second.empty()) {
    result.rope_scaling_mode = omlx::m5::parse_rope_scaling_mode(it->second);
  }
  parse_double_field("rope_yarn_factor", result.rope_yarn_factor);
  parse_u32_field("rope_yarn_original_max_position_embeddings",
                  result.rope_yarn_original_max_position_embeddings);
  parse_double_field("rope_yarn_beta_fast", result.rope_yarn_beta_fast);
  parse_double_field("rope_yarn_beta_slow", result.rope_yarn_beta_slow);
  parse_double_field("rope_yarn_mscale", result.rope_yarn_mscale);
  omlx::m5::check_rope_scaling_config(
      omlx::m5::load_options_rope_scaling_config(result));
  if (value.contains("vision_max_pixels") &&
      !value.at("vision_max_pixels").is_null()) {
    const auto &node = value.at("vision_max_pixels");
    if (!node.is_number_integer()) {
      throw std::invalid_argument("vision_max_pixels must be an integer");
    }
    result.vision_max_pixels = node.get<std::int64_t>();
    if (result.vision_max_pixels != 0 &&
        (result.vision_max_pixels < 65536 ||
         result.vision_max_pixels > 16777216)) {
      throw std::invalid_argument(
          "vision_max_pixels must be 0 or in [65536, 16777216]");
    }
  }
  return result;
}

omlx::m5::FakeBackendOptions fake_options(const Json &value) {
  if (!value.is_object()) {
    throw std::invalid_argument("fake_options must be an object");
  }
  return {
      .event_batch_size = value.value("event_batch_size", 1),
      .step_delay_us = value.value("step_delay_us", 0),
      .fail_after_tokens = value.value("fail_after_tokens", -1),
      .fail_before_first = value.value("fail_before_first", false),
      .vocab_size = value.value("vocab_size", 248320),
  };
}

omlx::m5::SubmitRequest submit_request(const Json &value) {
  omlx::m5::SubmitRequest result;
  result.prompt_tokens =
      value.at("prompt_tokens").get<std::vector<std::int32_t>>();
  result.max_new_tokens = value.value("max_new_tokens", 1);
  if (const auto it = value.find("stream_role"); it != value.end()) {
    if (!it->is_number_integer() || *it < 0 ||
        *it > static_cast<int>(omlx::m5::SessionStreamRole::BoundedAuxiliary))
      throw std::invalid_argument("invalid stream_role");
    result.stream_role = static_cast<omlx::m5::SessionStreamRole>(it->get<int>());
  }
  const auto sampling = value.value("sampling", Json::object());
  if (!sampling.is_object()) {
    throw std::invalid_argument("sampling must be an object");
  }
  result.sampling.temperature = sampling.value("temperature", 0.0F);
  result.sampling.top_p = sampling.value("top_p", 1.0F);
  result.sampling.min_p = sampling.value("min_p", 0.0F);
  result.sampling.top_k = sampling.value("top_k", 0);
  result.sampling.seed = sampling.value("seed", 0ULL);
  result.sampling.explicit_seed = sampling.value("explicit_seed", false);
  result.sampling.auto_generated_seed = sampling.value("auto_generated_seed", false);
  result.sampling.repetition_penalty = sampling.value("repetition_penalty", 1.0F);
  result.sampling.presence_penalty = sampling.value("presence_penalty", 0.0F);
  result.sampling.frequency_penalty = sampling.value("frequency_penalty", 0.0F);
  result.sampling.repetition_context_size =
      sampling.value("repetition_context_size", 20);
  result.sampling.phase_temp_enabled =
      sampling.value("phase_temp_enabled", false);
  result.sampling.temp_phase_thinking =
      sampling.value("temp_phase_thinking", 0.65F);
  result.sampling.temp_phase_answer =
      sampling.value("temp_phase_answer", 0.4F);
  result.sampling.temp_phase_tool_call =
      sampling.value("temp_phase_tool_call", 0.2F);
  result.sampling.start_in_thinking =
      sampling.value("start_in_thinking", false);
  if (result.sampling.phase_temp_enabled &&
      (!std::isfinite(result.sampling.temp_phase_thinking) ||
       result.sampling.temp_phase_thinking < 0.0F ||
       !std::isfinite(result.sampling.temp_phase_answer) ||
       result.sampling.temp_phase_answer < 0.0F ||
       !std::isfinite(result.sampling.temp_phase_tool_call) ||
       result.sampling.temp_phase_tool_call < 0.0F)) {
    throw std::invalid_argument("phase temperatures must be finite and >= 0");
  }
  if (value.contains("thinking_budget") && !value.at("thinking_budget").is_null()) {
    const auto &thinking = value.at("thinking_budget");
    if (!thinking.is_object() || !thinking.contains("budget") ||
        !thinking.at("budget").is_number_integer()) {
      throw std::invalid_argument("thinking_budget requires an integer budget");
    }
    const auto budget = thinking.at("budget").get<std::int64_t>();
    if (budget < 0 || budget > std::numeric_limits<std::int32_t>::max()) {
      throw std::invalid_argument("thinking_budget is outside the supported range");
    }
    result.thinking_budget = omlx::m5::ThinkingBudget{
        .budget = static_cast<std::int32_t>(budget),
        .start_in_thinking = thinking.value("start_in_thinking", false),
        .start_token_ids = thinking.value("start_token_ids", std::vector<std::int32_t>{}),
        .end_token_ids = thinking.at("end_token_ids").get<std::vector<std::int32_t>>(),
        .force_token_ids = thinking.value("force_token_ids", std::vector<std::int32_t>{}),
    };
  }
  result.stop_token_seqs =
      value.value("stop_token_seqs", std::vector<std::vector<std::int32_t>>{});
  result.pin_prefix = value.value("pin_prefix", false);
  if (const auto it = value.find("vision_payload_path");
      it != value.end() && it->is_string() &&
      !it->get_ref<const std::string &>().empty()) {
    result.vision_input =
        omlx::m5::vision_ipc::read_and_unlink_vision_payload_file(
            it->get_ref<const std::string &>());
  }
  return result;
}

Json capacity_json(const omlx::m5::CapacityReport &value) {
  return {
      {"max_concurrency", value.max_concurrency},
      {"active_requests", value.active_requests},
      {"queued_requests", value.queued_requests},
      {"accepting", value.accepting},
      {"pid", static_cast<std::int64_t>(::getpid())},
      {"phys_footprint_bytes", current_phys_footprint_bytes()},
  };
}

Json stats_json(const omlx::m5::StatsReport &value) {
  return {
      {"pid", static_cast<std::int64_t>(::getpid())},
      {"phys_footprint_bytes", current_phys_footprint_bytes()},
      {"submitted", value.submitted},
      {"completed", value.completed},
      {"aborted", value.aborted},
      {"failed", value.failed},
      {"emitted_tokens", value.emitted_tokens},
      {"backend_kind", value.backend_kind},
      {"max_context", value.max_context},
      {"max_concurrency", value.max_concurrency},
      {"kv_dtype", value.kv_dtype},
      {"ple_residency_effective", value.ple_residency_effective},
      {"cached_states_effective", value.cached_states_effective},
      {"ple_format", value.ple_format},
      {"ple_artifact_file", value.ple_artifact_file},
      {"ple_table_bytes", value.ple_table_bytes},
      {"ple_resident_bytes", value.ple_resident_bytes},
      {"ple_rows_read", value.ple_rows_read},
      {"ple_read_bytes", value.ple_read_bytes},
      {"ple_disk_read_bytes", value.ple_disk_read_bytes},
      {"ple_cache_hits", value.ple_cache_hits},
      {"ple_cache_misses", value.ple_cache_misses},
      {"ple_cache_bytes", value.ple_cache_bytes},
      {"speculative_backend", value.speculative_backend},
      {"max_draft_tokens", value.max_draft_tokens},
      {"model_execution_kind", value.model_execution_kind},
      {"sampling_contract_id", value.sampling_contract_id},
      {"numeric_contract_id", value.numeric_contract_id},
      {"chunk_policy_id", value.chunk_policy_id},
      {"execution_identity_id", value.execution_identity_id},
      {"compiled_execution_source_id", value.compiled_execution_source_id},
      {"kernel_bundle_id", value.kernel_bundle_id},
      {"batch_execution_kind", value.batch_execution_kind},
      {"batch_sampling_host_read_bytes", value.batch_sampling_host_read_bytes},
      {"batch_compact_fallback_rows", value.batch_compact_fallback_rows},
      {"shared_head_projection_calls", value.shared_head_projection_calls},
      {"shared_head_multirow_calls", value.shared_head_multirow_calls},
      {"shared_head_projection_rows", value.shared_head_projection_rows},
      {"shared_head_projection_gpu_ms", value.shared_head_projection_gpu_ms},

      {"spec_gpu_timed_rounds", value.spec_gpu_timed_rounds},
      {"spec_rounds", value.spec_rounds},
      {"spec_draft_v1_rounds", value.spec_draft_v1_rounds},
      {"spec_draft_v2_rounds", value.spec_draft_v2_rounds},
      {"spec_cost_completed_rounds", value.spec_cost_completed_rounds},
      {"spec_cost_aborted_rounds", value.spec_cost_aborted_rounds},
      {"spec_cost_committed_tokens", value.spec_cost_committed_tokens},
      {"spec_cost_round_wall_ms", value.spec_cost_round_wall_ms},
      {"spec_cost_phase_wall_ms", value.spec_cost_phase_wall_ms},
      {"spec_cost_depth_rounds", value.spec_cost_depth_rounds},
      {"spec_cost_depth_committed_tokens",
       value.spec_cost_depth_committed_tokens},
      {"spec_cost_depth_wall_ms", value.spec_cost_depth_wall_ms},

      {"spec_target_verify_calls", value.spec_target_verify_calls},
      {"spec_replay_calls", value.spec_replay_calls},
      {"spec_proposal_tokens", value.spec_proposal_tokens},
      {"spec_accepted_tokens", value.spec_accepted_tokens},
      {"spec_host_read_bytes", value.spec_host_read_bytes},
      {"spec_context_rows_projected", value.spec_context_rows_projected},
      {"spec_context_rows_reused", value.spec_context_rows_reused},
      {"spec_context_rows_launched", value.spec_context_rows_launched},
      {"short_matrix_calls", value.short_matrix_calls},
      {"short_lane_calls", value.short_lane_calls},
      {"spec_draft_gpu_ms", value.spec_draft_gpu_ms},
      {"spec_verify_gpu_ms", value.spec_verify_gpu_ms},
      {"spec_verify_selector_gpu_ms", value.spec_verify_selector_gpu_ms},
      {"spec_commit_gpu_ms", value.spec_commit_gpu_ms},
      {"batch_submissions", value.batch_submissions},
      {"batch_rows", value.batch_rows},
      {"batch_fallback_steps", value.batch_fallback_steps},
      {"batch_size_counts", value.batch_size_counts},
      {"batch_width_counts", value.batch_width_counts},
      {"batched_ar_steps", value.batched_ar_steps},
      {"batched_verify_rounds", value.batched_verify_rounds},
      {"batch_gpu_ms", value.batch_gpu_ms},
      {"batch_sampler_icb_replays", value.batch_sampler_icb_replays},
      {"actual_b", value.actual_b},
      {"actual_w", value.actual_w},
      {"prefix_hits", value.prefix_hits},
      {"prefix_partial_hits", value.prefix_partial_hits},
      {"prefix_misses", value.prefix_misses},
      {"prefix_evictions", value.prefix_evictions},
      {"prefix_restored_tokens", value.prefix_restored_tokens},
      {"ar_steps", value.ar_steps},
      {"ar_gpu_timed_steps", value.ar_gpu_timed_steps},
      {"ar_layer_calls", value.ar_layer_calls},
      {"ar_host_read_bytes", value.ar_host_read_bytes},
      {"ar_prefill_gpu_ms", value.ar_prefill_gpu_ms},
      {"ar_decode_gpu_ms", value.ar_decode_gpu_ms},
      {"artifact_id", value.artifact_id},
      {"route_table_id", value.route_table_id},
      {"actual_t", value.actual_t},
      {"actual_m", value.actual_m},
      {"actual_k", value.actual_k},
      {"kernel_family", value.kernel_family},
      {"fallback_reason", value.fallback_reason},
      {"spec_search_gated_rounds", value.spec_search_gated_rounds},
      {"spec_search_probe_rounds", value.spec_search_probe_rounds},
      {"prefix_shared_hits", value.prefix_shared_hits},
      {"prefix_pinned_entries", value.prefix_pinned_entries},
      {"prefix_cache_used_bytes", value.prefix_cache_used_bytes},
      {"prefix_cache_pinned_bytes", value.prefix_cache_pinned_bytes},
      {"prefix_cache_warm_bytes", value.prefix_cache_warm_bytes},
      {"prefix_cache_budget_bytes", value.prefix_cache_budget_bytes},
      {"prefix_cache_elastic_ceiling_bytes",
       value.prefix_cache_elastic_ceiling_bytes},
      {"prefix_cache_entries", value.prefix_cache_entries},
      {"prefix_cache_elastic_enabled", value.prefix_cache_elastic_enabled},
      {"contended_prefill_chunks", value.contended_prefill_chunks},
      {"packed_mtp_classifier_calls", value.packed_mtp_classifier_calls},
      {"packed_batch_calls", value.packed_batch_calls},
      {"packed_batch_tokens", value.packed_batch_tokens},
      {"packed_mixed_batch_calls", value.packed_mixed_batch_calls},
      {"packed_mixed_batch_tokens", value.packed_mixed_batch_tokens},
      {"lora_adapter", value.lora_adapter},
      {"lora_mode", value.lora_mode},
      {"lora_buffer_bytes", value.lora_buffer_bytes},
      {"lora_adapted_layers", value.lora_adapted_layers},
      {"prefill_linear_mode", value.prefill_linear_mode},
      {"prefill_linear_mode_effective", value.prefill_linear_mode_effective},
      {"prefill_linear_fallback", value.prefill_linear_fallback},
      {"prefill_linear_fallback_reason", value.prefill_linear_fallback_reason},
      {"model_quant_format", value.model_quant_format},
      {"prefill_attention_mode", value.prefill_attention_mode},
      {"prefill_sparse_minference", value.prefill_sparse_minference},
      {"prefill_sparse_minference_effective",
       value.prefill_sparse_minference_effective},
      {"prefill_sparse_minference_inactive_reason",
       value.prefill_sparse_minference_inactive_reason},
      {"prefill_cache_blend", value.prefill_cache_blend},
      {"prefill_ane_mode", value.prefill_ane_mode},
      {"prefill_ane_mode_effective", value.prefill_ane_mode_effective},
      {"prefill_ane_inactive_reason", value.prefill_ane_inactive_reason},
      {"prefill_ane_offload", value.prefill_ane_offload},
      {"prefill_ane_active", value.prefill_ane_active},
      {"prefill_ane_split_alpha", value.prefill_ane_split_alpha},
      {"prefill_w4a8_tokens", value.prefill_w4a8_tokens},
      {"prefill_w4a4_tokens", value.prefill_w4a4_tokens},
      {"prefill_sage2_tokens", value.prefill_sage2_tokens},
      {"prefill_minference_blocks_skipped",
       value.prefill_minference_blocks_skipped},
      {"prefill_minference_blocks_total",
       value.prefill_minference_blocks_total},
      {"prefill_cache_blend_hit_tokens", value.prefill_cache_blend_hit_tokens},
      {"prefill_cache_blend_recomputed_tokens",
       value.prefill_cache_blend_recomputed_tokens},
      {"prefill_ane_offload_tokens", value.prefill_ane_offload_tokens},
      {"prefill_ane_fallback_tokens", value.prefill_ane_fallback_tokens},
      {"kv_arch_adapter", value.kv_arch_adapter},
      {"kv_accel_mode", value.kv_accel_mode},
      {"kv_accel_mode_effective", value.kv_accel_mode_effective},
      {"kv_accel_active", value.kv_accel_active},
      {"kv_accel_inactive_reason", value.kv_accel_inactive_reason},
      {"kv_active_pages", value.kv_active_pages},
      {"kv_l1_parked_pages", value.kv_l1_parked_pages},
      {"kv_l1_recalled_pages_total", value.kv_l1_recalled_pages_total},
      {"kv_evicted_pages_total", value.kv_evicted_pages_total},
      {"kvmem_offloaded_bytes", value.kvmem_offloaded_bytes},
      {"kvmem_written_bytes_total", value.kvmem_written_bytes_total},
      {"kvmem_recalled_pages_total", value.kvmem_recalled_pages_total},
      {"kvmem_session_restores_total", value.kvmem_session_restores_total},
      {"kvmem_bytes_read_total", value.kvmem_bytes_read_total},
      {"kvmem_sparse_kv_bytes_read_total",
       value.kvmem_sparse_kv_bytes_read_total},
      {"kvmem_sparse_kv_bytes_full_total",
       value.kvmem_sparse_kv_bytes_full_total},
      {"rope_scaling_mode", value.rope_scaling_mode},
      {"rope_yarn_factor_effective", value.rope_yarn_factor_effective},
      {"rope_yarn_active", value.rope_yarn_active},
      {"kv_physical_pool_pages", value.kv_physical_pool_pages},
      {"kv_logical_max_pages", value.kv_logical_max_pages},
      {"has_vision", value.has_vision},
      {"vision_max_pixels", value.vision_max_pixels},
      {"vision_weight_bytes", value.vision_weight_bytes},
      {"vision_feature_cache_used_bytes",
       value.vision_feature_cache_used_bytes},
      {"vision_feature_cache_budget_bytes",
       value.vision_feature_cache_budget_bytes},
      {"vision_feature_cache_entries", value.vision_feature_cache_entries},
      {"configured_max_concurrency", value.configured_max_concurrency},
      {"ready_slots", value.ready_slots},
      {"building_slots", value.building_slots},
      {"slot_memory_capped", value.slot_memory_capped},
      {"slot_shortfall_bytes", value.slot_shortfall_bytes},
      {"per_extra_slot_bytes", value.per_extra_slot_bytes},
      {"slot_capacity_warning", value.slot_capacity_warning},
      {"slot_recommend_mmap_ple", value.slot_recommend_mmap_ple},
      {"top_external_processes", [&value]() {
         Json arr = Json::array();
         for (const auto &p : value.top_external_processes) {
           arr.push_back({{"pid", p.pid},
                          {"name", p.name},
                          {"phys_footprint_bytes", p.phys_footprint_bytes}});
         }
         return arr;
       }()},
  };
}

Json provider_contract() {
  return {
      {"provider_id", "io.ninfer.metal"},
      {"provider_version", NINFER_METAL_DISPLAY_VERSION},
      {"codename", NINFER_METAL_CODENAME},
      {"semver", NINFER_METAL_SEMVER},
      {"core_abi", NINFER_METAL_CORE_ABI},
      {"protocol_version", kProtocolVersion},
      {"engine_contract_version", 1},
      {"capabilities",
       {"ar",
        "mtp",
        "dflash2",
        "lora",
        "reload_lora",
        "kv_affine4_g128",
        "rolling_prefix_cache",
        "trim_cache",
        "memory_budget_bytes",
        "set_scheduler_hint",
        "cancel",
        "stats",
        "capacity",
        "thinking_budget",
        "sampling_penalties",
        "subscribe_events",
        "kv_accel",
        "actkv_lite",
        "kvmem",
        "kv_fp4",
        "mivt_syav",
        "rope_dynamic_yarn",
        "kv_pool_decoupled",
        "reap_kv_cache",
        "clear_cold_cache",
        "clear_hot_cache",
        "clear_vision_cache",
        "slot_control"}},
      {"architecture_capabilities",
       {{"topologies",
         Json::array({"gdn_hybrid_gqa", "pure_gqa_swiglu", "dflash2_draft",
                      "deepseek_v41_ced_moe384_engram_v1"})},
        {"model_type_whitelist_enforced", false},
        {"attn_output_gate", Json::array({true, false})},
        {"qk_norm", Json::array({true, false})},
        {"head_dims", Json::array({64, 128, 256, 512})},
        {"moe",
         {{"min_experts", 2},
          {"max_experts", 512},
          {"min_top_k", 1},
          {"max_top_k", 8},
          {"shared_expert", "optional"}}},
        {"quantization",
         {{"affine_bits", Json::array({3, 4, 5, 6, 8})},
          {"affine_group_sizes", Json::array({64, 128})},
          {"mxfp4_group_sizes", Json::array({32})},
          {"mivt_formats",
           Json::array({"mivt_syav_t2_v1", "mivt_syav_t2p5_v1",
                        "mivt_syav_t3_v1"})},
          {"engram_formats", Json::array({"engram_fp8_e4m3_ue8m0_row_v1"})},
          {"direct_dtypes", Json::array({"bf16", "f16"})},
          {"per_tensor_mixed_precision", true},
          {"strip_non_text_vlm", true}}}}},
      {"kv_formats", {"bf16", "affine4_g128", "fp4"}},
      {"speculative_limits",
       {{"mtp", omlx::m5::kMaxMtpDraftTokens},
        {"dflash2", omlx::m5::kMaxDFlash2DraftTokens}}},
      {"load_defaults",
       {{"max_concurrency", 4},
        {"max_context", 262144},
        {"kv_dtype", "affine4_g128"},
        {"ple_residency", "auto"},
        {"cached_states", "exact"},
        {"sampling_contract", omlx::m5::kDefaultServingSamplingContract},
        {"draft_tokens", 0},
        {"prefill_linear_mode", "auto"},
        {"prefill_attention_mode", "exact_nax"},
        {"prefill_sparse_minference", false},
        {"prefill_cache_blend", false},
        {"prefill_ane_mode", "off"},
        {"prefill_ane_offload", false},
        {"kv_accel_mode", "off"},
        {"actkv_budget_tokens", 0},
        {"actkv_reserve_tokens", 2048},
        {"actkv_sink_pages", 2},
        {"actkv_adaptive_budget", true},
        {"actkv_lrfu_decay", 0.95},
        {"kvmem_disk_path", ""},
        {"kvmem_disk_gb", -1.0},
        {"kvmem_recall_top_pages", 16},
        {"rope_scaling_mode", "off"},
        {"rope_yarn_factor", 0.0},
        {"rope_yarn_original_max_position_embeddings", 0},
        {"rope_yarn_beta_fast", 32.0},
        {"rope_yarn_beta_slow", 1.0},
        {"rope_yarn_mscale", 0.0}}},
      {"supported_standard_settings",
       {"max_context_window", "lora_adapter", "mtp_enabled",
        "mtp_adaptive_max_depth", "mtp_fixed_depth", "dflash_enabled",
        "dflash_draft_model", "dflash_block_size", "turboquant_kv_enabled",
        "turboquant_kv_scheme"}},
      {"options_schema",
       Json::array({
           {{"key", "max_concurrency"},
            {"label", "Concurrency (B/C)"},
            {"type", "int"},
            {"min", 1},
            {"max", 8},
            {"default", 4},
            {"reload_required", true}},
           {{"key", "max_context"},
            {"label", "Max Context Window"},
            {"type", "int"},
            {"min", 1024},
            {"max", 1048576},
            {"default", 262144},
            {"description",
             "Maximum sequence context length in tokens (supports 256K = "
             "262144 and above when model permits)."},
            {"reload_required", true}},
           {{"key", "rolling_prefix_cache"},
            {"label", "Rolling Prefix Cache"},
            {"type", "bool"},
            {"default", true},
            {"reload_required", true}},
           {{"key", "prefix_cache_gb"},
            {"label", "Prefix Cache Budget (GiB)"},
            {"type", "bytes_gb"},
            {"min", 0},
            {"max", 128},
            {"default", 4},
            {"reload_required", true}},
           {{"key", "prefill_linear_mode"},
            {"label", "W4A8 Linear"},
            {"type", "enum"},
            {"options", Json::array({"auto", "bf16", "w4a8"})},
            {"option_labels",
             {{"auto", "Auto (W4A8 on MIVFP4)"},
              {"bf16", "BF16 (Exact)"},
              {"w4a8", "W4A8 (INT8 Prefill)"}}},
            {"description",
             "INT8 prefill linear matmul (auto enables W4A8 on MIVFP4/e; "
             "BF16 on oQ4e/MXFP4). Decode remains exact W4A16."},
            {"default", "auto"},
            {"reload_required", true}},
           {{"key", "prefill_attention_mode"},
            {"label", "Sage2 Attention"},
            {"type", "enum"},
            {"options", Json::array({"exact_nax", "sage2"})},
            {"option_labels",
             {{"exact_nax", "Exact NAX"},
              {"sage2", "Sage2 (INT8 QK + FP16 PV)"}}},
            {"description",
             "Low-bit INT8 QK prefill attention (dense full-receptive-field "
             "Sage2 by default; optionally enable MInference sparse below)."},
            {"default", "exact_nax"},
            {"reload_required", true}},
           {{"key", "prefill_sparse_minference"},
            {"label", "MInference Sparse"},
            {"type", "bool"},
            {"description",
             "Optional dynamic block-sparse KV skipping under Sage2 (off = "
             "dense full-receptive-field Sage2; on = dynamic block-sparse "
             "Sage2 + MInference)."},
            {"default", false},
            {"reload_required", true}},
           {{"key", "prefill_cache_blend"},
            {"label", "CacheBlend Reuse"},
            {"type", "bool"},
            {"description",
             "Non-contiguous RAG chunk KV+GDN reuse (4.3x-4.5x warmer TTFT). "
             "Increase Prefix Cache Budget (e.g. 16-32 GiB) for long docs."},
            {"default", false},
            {"reload_required", true}},
           {{"key", "prefill_ane_mode"},
            {"label", "ANE Collaboration Mode"},
            {"type", "enum"},
            {"options",
             Json::array({"off", "auto", "compact_int8", "ultra_fp16_swiglu"})},
            {"option_labels",
             {{"off", "Off (GPU Only)"},
              {"auto", "Auto"},
              {"compact_int8", "Compact INT8"},
              {"ultra_fp16_swiglu", "Ultra FP16 SwiGLU"}}},
            {"description",
             "Orthogonal Dual-ANE co-execution mode (off, auto hardware "
             "crossover, balanced compact INT8, or Ultra direct FP16 SwiGLU). "
             "Dense-only and skips GDN recurrence."},
            {"default", "off"},
            {"reload_required", true}},
           {{"key", "kv_accel_mode"},
            {"label", "KV Acceleration Mode"},
            {"type", "enum"},
            {"options",
             Json::array({"off", "actkv_lite", "kvmem", "kvmem_actkv"})},
            {"option_labels",
             {{"off", "Off (Strict Lossless)"},
              {"actkv_lite", "ActKV-Lite (UMA Page Eviction)"},
              {"kvmem", "KVMem (NVMe Session Offload)"},
              {"kvmem_actkv", "KVMem + ActKV-Lite (Full Tiering)"}}},
            {"description",
             "Model-architecture-aware KV cache acceleration: ActKV-Lite "
             "page eviction/compaction and KVMem UMA<->NVMe cold tiering."},
            {"default", "off"},
            {"reload_required", true}},
           {{"key", "actkv_budget_tokens"},
            {"label", "ActKV Budget Tokens"},
            {"type", "int"},
            {"min", 0},
            {"max", 1048576},
            {"default", 0},
            {"reload_required", true}},
           {{"key", "actkv_reserve_tokens"},
            {"label", "ActKV Reserve Tail Tokens"},
            {"type", "int"},
            {"min", 0},
            {"max", 262144},
            {"default", 2048},
            {"reload_required", true}},
           {{"key", "actkv_sink_pages"},
            {"label", "ActKV Protected Sink Pages"},
            {"type", "int"},
            {"min", 0},
            {"max", 64},
            {"default", 2},
            {"reload_required", true}},
           {{"key", "actkv_adaptive_budget"},
            {"label", "ActKV Confidence-Adaptive Budget"},
            {"type", "bool"},
            {"default", true},
            {"reload_required", true}},
           {{"key", "actkv_lrfu_decay"},
            {"label", "ActKV LRFU Decay Factor"},
            {"type", "float"},
            {"min", 0.01},
            {"max", 1.0},
            {"default", 0.95},
            {"reload_required", true}},
           {{"key", "kvmem_disk_path"},
            {"label", "KVMem NVMe Directory"},
            {"type", "string"},
            {"default", ""},
            {"reload_required", true}},
           {{"key", "kvmem_disk_gb"},
            {"label", "KVMem NVMe Disk Quota (GiB)"},
            {"type", "bytes_gb"},
            {"min", -1},
            {"max", 4096},
            {"default", -1.0},
            {"reload_required", true}},
           {{"key", "kvmem_recall_top_pages"},
            {"label", "KVMem Cold Page Recall Cap"},
            {"type", "int"},
            {"min", 0},
            {"max", 256},
            {"default", 16},
            {"reload_required", true}},
           {{"key", "rope_scaling_mode"},
            {"label", "RoPE Context Scaling Mode"},
            {"type", "enum"},
            {"options", Json::array({"off", "dynamic_yarn", "static_yarn"})},
            {"option_labels",
             {{"off", "Off (Native Lossless)"},
              {"dynamic_yarn", "Dynamic YaRN (Tiered 1x/2x/4x)"},
              {"static_yarn", "Static YaRN (Fixed Factor)"}}},
            {"description",
             "YaRN RoPE scaling for 512K/1M ultra-long context. Dynamic YaRN "
             "keeps <= original max context at 1.0x native lossless."},
            {"default", "off"},
            {"reload_required", true}},
           {{"key", "rope_yarn_factor"},
            {"label", "RoPE YaRN Scale Factor"},
            {"type", "float"},
            {"min", 0.0},
            {"max", 32.0},
            {"default", 0.0},
            {"reload_required", true}},
           {{"key", "rope_yarn_original_max_position_embeddings"},
            {"label", "RoPE YaRN Original Max Context"},
            {"type", "int"},
            {"min", 0},
            {"max", 2097152},
            {"default", 0},
            {"reload_required", true}},
           {{"key", "rope_yarn_beta_fast"},
            {"label", "RoPE YaRN Beta Fast"},
            {"type", "float"},
            {"min", 0.01},
            {"max", 512.0},
            {"default", 32.0},
            {"reload_required", true}},
           {{"key", "rope_yarn_beta_slow"},
            {"label", "RoPE YaRN Beta Slow"},
            {"type", "float"},
            {"min", 0.01},
            {"max", 512.0},
            {"default", 1.0},
            {"reload_required", true}},
           {{"key", "rope_yarn_mscale"},
            {"label", "RoPE YaRN Attention Temperature (mscale)"},
            {"type", "float"},
            {"min", 0.0},
            {"max", 16.0},
            {"default", 0.0},
            {"reload_required", true}},
           {{"key", "speculative_backend"},
            {"label", "Speculative Backend"},
            {"type", "enum"},
            {"options", Json::array({"auto", "none", "mtp", "dflash2"})},
            {"default", "auto"},
            {"reload_required", true}},
           {{"key", "sampling_contract"},
            {"label", "Sampling Contract"},
            {"type", "enum"},
            {"options",
             Json::array({"position_coupled_v1", "legacy_rejection_v1"})},
            {"option_labels",
             {{"position_coupled_v1", "Position Coupled v1 (GPU Fast Path)"},
              {"legacy_rejection_v1", "Legacy Rejection v1 (Debug / Slow)"}}},
            {"description",
             "Position Coupled v1 keeps speculative verification on GPU with "
             "zero host logit readback. Legacy Rejection v1 is for debug "
             "parity "
             "only and substantially slower."},
            {"default", omlx::m5::kDefaultServingSamplingContract},
            {"reload_required", true}},
           {{"key", "lora_mode"},
            {"label", "LoRA Mode"},
            {"type", "enum"},
            {"options", Json::array({"merge", "bypass"})},
            {"option_labels",
             {{"merge", "Merge (Load-Time UMA Fusion)"},
              {"bypass", "Bypass (Runtime BF16 Low-Rank)"}}},
            {"description",
             "Merge fuses LoRA into 8-bit NAX tiles at load time with zero "
             "runtime overhead; Bypass injects low-rank BF16 projections at "
             "runtime with fast hot-swap."},
            {"default", "merge"},
            {"reload_required", true}},
           {{"key", "artifact_path"},
            {"label", "Artifact Path"},
            {"type", "string"},
            {"default", ""},
            {"reload_required", true}},
           {{"key", "draft_artifact_path"},
            {"label", "Draft Artifact Path"},
            {"type", "string"},
            {"default", ""},
            {"reload_required", true}},
       })},
  };
}

bool base_load_options_equal(const omlx::m5::LoadOptions &a,
                             const omlx::m5::LoadOptions &b, bool fake_a,
                             bool fake_b,
                             const omlx::m5::FakeBackendOptions &fa,
                             const omlx::m5::FakeBackendOptions &fb) {
  if (fake_a != fake_b) {
    return false;
  }
  if (fake_a) {
    if (fa.event_batch_size != fb.event_batch_size ||
        fa.step_delay_us != fb.step_delay_us ||
        fa.fail_after_tokens != fb.fail_after_tokens ||
        fa.fail_before_first != fb.fail_before_first ||
        fa.vocab_size != fb.vocab_size) {
      return false;
    }
  }
  if (a.kvmem_volumes.size() != b.kvmem_volumes.size() ||
      a.kv_cold_ttl_seconds != b.kv_cold_ttl_seconds ||
      a.kv_cold_ttl_include_pinned != b.kv_cold_ttl_include_pinned) {
    return false;
  }
  for (std::size_t i = 0; i < a.kvmem_volumes.size(); ++i) {
    if (a.kvmem_volumes[i].disk_path != b.kvmem_volumes[i].disk_path ||
        a.kvmem_volumes[i].disk_gb != b.kvmem_volumes[i].disk_gb ||
        a.kvmem_volumes[i].priority != b.kvmem_volumes[i].priority ||
        a.kvmem_volumes[i].enabled != b.kvmem_volumes[i].enabled) {
      return false;
    }
  }
  return a.model_dir == b.model_dir && a.draft_dir == b.draft_dir &&
         a.max_concurrency == b.max_concurrency &&
         a.max_context == b.max_context &&
         a.speculative.backend == b.speculative.backend &&
         a.speculative.draft_tokens == b.speculative.draft_tokens &&
         a.ple_residency == b.ple_residency &&
         a.cached_states == b.cached_states && a.kv_dtype == b.kv_dtype &&
         a.prefix_cache_nvme_spill == b.prefix_cache_nvme_spill &&
         a.prefix_cache_persist_on_shutdown == b.prefix_cache_persist_on_shutdown &&
         a.prefill_engine == b.prefill_engine &&
         a.prefill_linear_mode == b.prefill_linear_mode &&
         a.prefill_attention_mode == b.prefill_attention_mode &&
         a.prefill_sparse_minference == b.prefill_sparse_minference &&
         a.prefill_cache_blend == b.prefill_cache_blend &&
         a.prefill_ane_mode == b.prefill_ane_mode &&
         a.prefill_ane_offload == b.prefill_ane_offload &&
         a.path_overrides == b.path_overrides &&
         a.sampling_contract == b.sampling_contract &&
         a.spec_search == b.spec_search &&
         a.memory_budget_bytes == b.memory_budget_bytes &&
         a.kv_accel_mode == b.kv_accel_mode &&
         a.actkv_budget_tokens == b.actkv_budget_tokens &&
         a.actkv_reserve_tokens == b.actkv_reserve_tokens &&
         a.actkv_sink_pages == b.actkv_sink_pages &&
         a.actkv_adaptive_budget == b.actkv_adaptive_budget &&
         a.actkv_lrfu_decay == b.actkv_lrfu_decay &&
         a.kvmem_disk_path == b.kvmem_disk_path &&
         a.kvmem_disk_gb == b.kvmem_disk_gb &&
         a.kvmem_recall_top_pages == b.kvmem_recall_top_pages &&
         a.rope_scaling_mode == b.rope_scaling_mode &&
         a.rope_yarn_factor == b.rope_yarn_factor &&
         a.rope_yarn_original_max_position_embeddings ==
             b.rope_yarn_original_max_position_embeddings &&
         a.rope_yarn_beta_fast == b.rope_yarn_beta_fast &&
         a.rope_yarn_beta_slow == b.rope_yarn_beta_slow &&
         a.rope_yarn_mscale == b.rope_yarn_mscale &&
         a.vision_max_pixels == b.vision_max_pixels;
}

class Session final {
public:
  explicit Session(CliOptions cli_options = {})
      : cli_options_(std::move(cli_options)) {}

  Json execute(std::string_view method, const Json &params) {
    if (method == "hello") {
      auto result = provider_contract();
      result["pid"] = static_cast<std::int64_t>(::getpid());
      result["phys_footprint_bytes"] = current_phys_footprint_bytes();
      return result;
    }
    if (method == "load") {
      // Validate parameters before acquiring or replacing any loaded engine.
      const auto options = load_options(params, cli_options_);
      const bool is_fake = params.value("fake", false);
      const auto fopts =
          fake_options(params.value("fake_options", Json::object()));

      std::shared_ptr<omlx::m5::Engine> existing_engine;
      omlx::m5::LoadOptions prev_options;
      bool prev_fake = false;
      omlx::m5::FakeBackendOptions prev_fopts;
      {
        std::lock_guard lock(mutex_);
        if (stopping_ || shutdown_) {
          throw std::runtime_error("sidecar is shutting down");
        }
        if (loading_) {
          throw std::logic_error("an engine load is already in progress");
        }
        loading_ = true;
        existing_engine = engine_;
        prev_options = loaded_options_;
        prev_fake = loaded_fake_;
        prev_fopts = loaded_fake_options_;
      }

      if (existing_engine != nullptr) {
        const bool same_base = base_load_options_equal(
            prev_options, options, prev_fake, is_fake, prev_fopts, fopts);
        if (same_base && prev_options.lora_adapter == options.lora_adapter &&
            prev_options.lora_mode == options.lora_mode) {
          {
            std::lock_guard lock(mutex_);
            loading_ = false;
          }
          cv_.notify_all();
          Json res = stats_json(existing_engine->stats());
          res["hot_reloaded"] = false;
          return res;
        }
        if (same_base &&
            (options.lora_adapter.empty() || options.lora_mode == "bypass") &&
            (prev_options.lora_adapter.empty() ||
             prev_options.lora_mode == "bypass")) {
          std::string reload_err;
          if (existing_engine->reload_lora(options.lora_adapter,
                                           options.lora_mode, &reload_err)) {
            {
              std::lock_guard lock(mutex_);
              loaded_options_ = options;
              loading_ = false;
            }
            cv_.notify_all();
            Json res = stats_json(existing_engine->stats());
            res["hot_reloaded"] = true;
            return res;
          }
        }
        // Full reload fallback (e.g. merge mode or changed base options):
        // tear down old engine before allocating new UMA Metal buffers.
        {
          std::lock_guard lock(mutex_);
          engine_.reset();
        }
        cv_.notify_all();
        existing_engine->shutdown();
        existing_engine.reset();
      }

      std::shared_ptr<omlx::m5::Engine> created;
      try {
        if (is_fake) {
          created = std::shared_ptr<omlx::m5::Engine>(
              omlx::m5::Engine::create_fake(options, fopts));
        } else {
          created = std::shared_ptr<omlx::m5::Engine>(
              omlx::m5::Engine::create(options));
        }
      } catch (...) {
        {
          std::lock_guard lock(mutex_);
          loading_ = false;
        }
        cv_.notify_all();
        throw;
      }
      bool stop_immediately = false;
      {
        std::lock_guard lock(mutex_);
        loading_ = false;
        if (stopping_ || shutdown_) {
          stop_immediately = true;
        } else {
          engine_ = created;
          loaded_options_ = options;
          loaded_fake_ = is_fake;
          loaded_fake_options_ = fopts;
        }
      }
      cv_.notify_all();
      if (stop_immediately) {
        created->shutdown();
        throw std::runtime_error("sidecar is shutting down");
      }
      Json res = stats_json(created->stats());
      res["hot_reloaded"] = false;
      return res;
    }
    if (method == "reload_lora") {
      std::string new_adapter;
      if (params.contains("lora_adapter") && !params.at("lora_adapter").is_null()) {
        if (!params.at("lora_adapter").is_string()) {
          throw std::invalid_argument("lora_adapter must be a string or null");
        }
        new_adapter = expand_user_path(params.at("lora_adapter").get<std::string>());
      } else if (params.contains("lora") && !params.at("lora").is_null()) {
        if (!params.at("lora").is_string()) {
          throw std::invalid_argument("lora must be a string or null");
        }
        new_adapter = expand_user_path(params.at("lora").get<std::string>());
      }

      std::optional<std::string> explicit_mode;
      if (params.contains("lora_mode") && !params.at("lora_mode").is_null()) {
        if (!params.at("lora_mode").is_string()) {
          throw std::invalid_argument("lora_mode must be a string");
        }
        const std::string raw = params.at("lora_mode").get<std::string>();
        if (!raw.empty()) {
          explicit_mode = parse_lora_mode_strict(raw, "lora_mode");
        }
      }

      std::shared_ptr<omlx::m5::Engine> existing_engine;
      omlx::m5::LoadOptions prev_options;
      bool prev_fake = false;
      omlx::m5::FakeBackendOptions prev_fopts;
      {
        std::lock_guard lock(mutex_);
        if (stopping_ || shutdown_) {
          throw std::runtime_error("sidecar is shutting down");
        }
        if (loading_) {
          throw std::logic_error("an engine load is already in progress");
        }
        if (engine_ == nullptr) {
          throw std::logic_error("no engine is loaded");
        }
        loading_ = true;
        existing_engine = engine_;
        prev_options = loaded_options_;
        prev_fake = loaded_fake_;
        prev_fopts = loaded_fake_options_;
      }

      const std::string target_mode = explicit_mode.value_or(
          (!prev_options.lora_mode.empty() && prev_options.lora_mode == "bypass")
              ? std::string("bypass")
              : std::string("merge"));

      const bool can_try_hot =
          (new_adapter.empty() || target_mode == "bypass") &&
          (prev_options.lora_adapter.empty() ||
           prev_options.lora_mode == "bypass");
      std::string reload_err;
      if (can_try_hot &&
          existing_engine->reload_lora(new_adapter, target_mode, &reload_err)) {
        {
          std::lock_guard lock(mutex_);
          loaded_options_.lora_adapter = new_adapter;
          loaded_options_.lora_mode = target_mode;
          loading_ = false;
        }
        cv_.notify_all();
        Json res = stats_json(existing_engine->stats());
        res["hot_reloaded"] = true;
        return res;
      }

      // If hot-swap failed for a bypass adapter validation reason (rather than
      // merge mode requiring full reload), preserve existing_engine and surface
      // the error cleanly.
      if (can_try_hot && target_mode == "bypass" && !new_adapter.empty() &&
          reload_err.find("full") == std::string::npos &&
          reload_err.find("reload") == std::string::npos) {
        {
          std::lock_guard lock(mutex_);
          loading_ = false;
        }
        cv_.notify_all();
        throw std::runtime_error(reload_err.empty() ? "reload_lora failed"
                                                    : reload_err);
      }

      omlx::m5::LoadOptions updated_options = prev_options;
      updated_options.lora_adapter = new_adapter;
      updated_options.lora_mode = target_mode;
      {
        std::lock_guard lock(mutex_);
        engine_.reset();
      }
      cv_.notify_all();
      existing_engine->shutdown();
      existing_engine.reset();

      std::shared_ptr<omlx::m5::Engine> created;
      try {
        if (prev_fake) {
          created = std::shared_ptr<omlx::m5::Engine>(
              omlx::m5::Engine::create_fake(updated_options, prev_fopts));
        } else {
          created = std::shared_ptr<omlx::m5::Engine>(
              omlx::m5::Engine::create(updated_options));
        }
      } catch (...) {
        {
          std::lock_guard lock(mutex_);
          loading_ = false;
        }
        cv_.notify_all();
        throw;
      }
      bool stop_immediately = false;
      {
        std::lock_guard lock(mutex_);
        loading_ = false;
        if (stopping_ || shutdown_) {
          stop_immediately = true;
        } else {
          engine_ = created;
          loaded_options_ = updated_options;
        }
      }
      cv_.notify_all();
      if (stop_immediately) {
        created->shutdown();
        throw std::runtime_error("sidecar is shutting down");
      }
      Json res = stats_json(created->stats());
      res["hot_reloaded"] = false;
      return res;
    }
    if (method == "shutdown") {
      shutdown();
      return {{"shutdown", true}};
    }

    const auto engine = require_engine();
    if (method == "submit") {
      return {{"request_id", engine->submit(submit_request(params))}};
    }
    if (method == "cancel") {
      return {{"cancelled",
               engine->cancel(params.at("request_id").get<std::uint64_t>())}};
    }
    if (method == "poll") {
      const auto max_wait_us = params.value("max_wait_us", 20'000LL);
      if (max_wait_us < 0 ||
          max_wait_us > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("max_wait_us is invalid");
      }
      Json events = Json::array();
      for (const auto &event :
           engine->poll_events(std::chrono::microseconds(max_wait_us))) {
        events.push_back(event_json(event));
      }
      return {{"events", std::move(events)}};
    }
    if (method == "capacity") {
      return capacity_json(engine->capacity());
    }
    if (method == "stats") {
      return stats_json(engine->stats());
    }
    if (method == "trim_cache") {
      std::uint64_t target_free_bytes = 0;
      if (params.contains("target_free_bytes") &&
          !params.at("target_free_bytes").is_null()) {
        const auto &val = params.at("target_free_bytes");
        if (val.is_number_unsigned()) {
          target_free_bytes = val.get<std::uint64_t>();
        } else if (val.is_number_integer() && val.get<std::int64_t>() >= 0) {
          target_free_bytes =
              static_cast<std::uint64_t>(val.get<std::int64_t>());
        } else {
          throw std::invalid_argument(
              "target_free_bytes must be a non-negative integer");
        }
      }
      const auto report = engine->trim_cache(target_free_bytes);
      const auto phys = current_phys_footprint_bytes();
      return {
          {"freed_bytes", report.freed_bytes},
          {"evicted_entries", report.evicted_entries},
          {"resident_bytes", report.resident_bytes > 0 ? report.resident_bytes : phys},
          {"metal_resident_bytes", report.resident_bytes},
          {"phys_footprint_bytes", phys},
      };
    }
    auto reap_report_json = [](const omlx::m5::KvCacheReapReport &r) -> Json {
      Json vols = Json::array();
      for (const auto &v : r.volumes) {
        vols.push_back({
            {"root_dir", v.root_dir},
            {"mounted", v.mounted},
            {"failure_reason", v.failure_reason},
            {"quota_bytes", v.quota_bytes},
            {"used_bytes", v.used_bytes},
            {"page_used_bytes", v.page_used_bytes},
            {"session_used_bytes", v.session_used_bytes},
            {"active_sessions", v.active_sessions},
            {"oldest_session_unix_ms", v.oldest_session_unix_ms},
        });
      }
      return {
          {"hot_demoted_entries", r.hot_demoted_entries},
          {"hot_demoted_uma_bytes", r.hot_demoted_uma_bytes},
          {"hot_dedup_dropped_entries", r.hot_dedup_dropped_entries},
          {"cold_ttl_deleted_sessions", r.cold_ttl_deleted_sessions},
          {"cold_ttl_freed_bytes", r.cold_ttl_freed_bytes},
          {"cold_quota_evicted_sessions", r.cold_quota_evicted_sessions},
          {"cold_quota_freed_bytes", r.cold_quota_freed_bytes},
          {"cold_used_bytes_after", r.cold_used_bytes_after},
          {"oldest_cold_session_unix_ms", r.oldest_cold_session_unix_ms},
          {"volumes", std::move(vols)},
      };
    };
    if (method == "reap_kv_cache") {
      omlx::m5::KvCacheReapRequest req;
      req.hot_idle_demote_seconds =
          params.value("hot_idle_demote_seconds", 0ULL);
      req.cold_ttl_seconds = params.value("cold_ttl_seconds", 0ULL);
      req.target_cold_free_bytes =
          params.value("target_cold_free_bytes", 0ULL);
      req.include_pinned = params.value("include_pinned", false);
      req.max_demote_entries = params.value("max_demote_entries", 4U);
      req.max_demote_bytes =
          params.value("max_demote_bytes", 512ULL << 20);
      req.now_unix_ms_override = params.value("now_unix_ms_override", 0ULL);
      if (params.contains("target_volume_index") &&
          !params.at("target_volume_index").is_null()) {
        req.target_volume_index =
            params.at("target_volume_index").get<std::size_t>();
      }
      if (params.contains("updated_volume_quotas_bytes") &&
          params.at("updated_volume_quotas_bytes").is_array()) {
        for (const auto &q : params.at("updated_volume_quotas_bytes")) {
          if (q.is_number_unsigned()) {
            req.updated_volume_quotas_bytes.push_back(q.get<std::uint64_t>());
          }
        }
      }
      return reap_report_json(engine->reap_kv_cache(req));
    }
    if (method == "clear_cold_cache") {
      const bool include_pinned = params.value("include_pinned", true);
      return reap_report_json(engine->clear_cold_cache(include_pinned));
    }
    if (method == "clear_hot_cache") {
      const bool include_pinned = params.value("include_pinned", true);
      const auto report = engine->clear_hot_cache(include_pinned);
      const auto phys = current_phys_footprint_bytes();
      return {
          {"freed_bytes", report.freed_bytes},
          {"evicted_entries", report.evicted_entries},
          {"resident_bytes",
           report.resident_bytes > 0 ? report.resident_bytes : phys},
          {"metal_resident_bytes", report.resident_bytes},
          {"phys_footprint_bytes", phys},
      };
    }
    if (method == "clear_vision_cache") {
      const auto report = engine->clear_vision_cache();
      const auto phys = current_phys_footprint_bytes();
      return {
          {"freed_bytes", report.freed_bytes},
          {"evicted_entries", report.evicted_entries},
          {"resident_bytes",
           report.resident_bytes > 0 ? report.resident_bytes : phys},
          {"metal_resident_bytes", report.resident_bytes},
          {"phys_footprint_bytes", phys},
      };
    }
    auto slot_control_report_json =
        [](const omlx::m5::SlotControlReport &r) -> Json {
      Json procs = Json::array();
      for (const auto &p : r.top_external_processes) {
        procs.push_back({{"pid", p.pid},
                         {"name", p.name},
                         {"phys_footprint_bytes", p.phys_footprint_bytes}});
      }
      return {
          {"action", r.action},
          {"configured_max_concurrency", r.configured_max_concurrency},
          {"ready_slots", r.ready_slots},
          {"building_slots", r.building_slots},
          {"slots_changed", r.slots_changed},
          {"freed_bytes", r.freed_bytes},
          {"resident_bytes", r.resident_bytes},
          {"memory_capped", r.memory_capped},
          {"shortfall_bytes", r.shortfall_bytes},
          {"warning", r.warning},
          {"recommend_mmap_ple", r.recommend_mmap_ple},
          {"top_external_processes", std::move(procs)},
      };
    };
    if (method == "shrink_idle_slots") {
      const std::uint64_t target_free_bytes =
          params.value("target_free_bytes", 0ULL);
      return slot_control_report_json(
          engine->shrink_idle_secondary_slots(target_free_bytes));
    }
    if (method == "expand_slots") {
      const std::size_t target_slots = params.value("target_slots", 0U);
      return slot_control_report_json(
          engine->expand_slots_to_budget(target_slots));
    }
    if (method == "set_scheduler_hint") {
      bool gpu_contended = false;
      if (params.contains("gpu_contended") &&
          !params.at("gpu_contended").is_null()) {
        if (!params.at("gpu_contended").is_boolean()) {
          throw std::invalid_argument("gpu_contended must be a boolean");
        }
        gpu_contended = params.at("gpu_contended").get<bool>();
      }
      engine->set_scheduler_hint({.gpu_contended = gpu_contended});
      return {{"gpu_contended", gpu_contended}};
    }
    throw std::invalid_argument("unknown sidecar method");
  }

  void shutdown() {
    std::lock_guard call_lock(shutdown_call_mutex_);
    std::shared_ptr<omlx::m5::Engine> engine_to_stop;
    {
      std::lock_guard lock(mutex_);
      if (shutdown_) {
        return;
      }
      stopping_ = true;
      engine_to_stop = std::move(engine_);
    }
    cv_.notify_all();
    if (engine_to_stop != nullptr) {
      engine_to_stop->shutdown();
    }
    {
      std::lock_guard lock(mutex_);
      shutdown_ = true;
    }
    cv_.notify_all();
  }

  [[nodiscard]] std::shared_ptr<omlx::m5::Engine>
  wait_for_engine(std::chrono::microseconds max_wait) {
    std::unique_lock lock(mutex_);
    if (engine_ != nullptr) {
      return engine_;
    }
    if (stopping_ || shutdown_) {
      return nullptr;
    }
    cv_.wait_for(lock, max_wait,
                 [this] { return engine_ != nullptr || stopping_ || shutdown_; });
    return engine_;
  }

  [[nodiscard]] bool shutdown_requested() const {
    std::lock_guard lock(mutex_);
    return stopping_ || shutdown_;
  }

private:
  [[nodiscard]] std::shared_ptr<omlx::m5::Engine> require_engine() const {
    std::lock_guard lock(mutex_);
    if (stopping_ || shutdown_) {
      throw std::runtime_error("sidecar is shutting down");
    }
    if (engine_ == nullptr) {
      throw std::logic_error("no engine is loaded");
    }
    return engine_;
  }

  CliOptions cli_options_;
  mutable std::mutex mutex_;
  std::mutex shutdown_call_mutex_;
  std::condition_variable cv_;
  std::shared_ptr<omlx::m5::Engine> engine_;
  omlx::m5::LoadOptions loaded_options_;
  bool loaded_fake_ = false;
  omlx::m5::FakeBackendOptions loaded_fake_options_;
  bool loading_ = false;
  bool stopping_ = false;
  bool shutdown_ = false;
};

void stream_subscribed_events(int client_fd, int stop_read_fd, Session &session,
                              std::chrono::microseconds poll_interval) {
  std::shared_ptr<omlx::m5::Engine> last_engine;
  for (;;) {
    if (is_stop_signaled(stop_read_fd)) {
      session.shutdown();
    }
    auto engine = session.wait_for_engine(poll_interval);
    if (engine != nullptr) {
      last_engine = engine;
      const auto events = engine->poll_events(poll_interval);
      for (const auto &event : events) {
        const Json frame = {{"event", event_json(event)}};
        if (!write_all(client_fd, frame.dump())) {
          return;
        }
      }
    }

    if (session.shutdown_requested() || is_stop_signaled(stop_read_fd)) {
      session.shutdown();
      if (last_engine != nullptr) {
        for (const auto &event :
             last_engine->poll_events(std::chrono::microseconds(0))) {
          const Json frame = {{"event", event_json(event)}};
          if (!write_all(client_fd, frame.dump())) {
            return;
          }
        }
      }
      const Json eof_frame = {{"event", {{"kind", "eof"}}}};
      (void)write_all(client_fd, eof_frame.dump());
      return;
    }

    char peek_byte = 0;
    const auto peeked =
        ::recv(client_fd, &peek_byte, 1, MSG_PEEK | MSG_DONTWAIT);
    if (peeked == 0 || (peeked < 0 && errno != EAGAIN &&
                        errno != EWOULDBLOCK && errno != EINTR)) {
      return;
    }
  }
}

void handle_client(FileDescriptor client, int stop_read_fd, int stop_write_fd,
                   bool exit_on_disconnect, Session &session,
                   bool &served_any_request) {
  LineReader reader(client.get(), stop_read_fd);
  try {
    while (const auto line = reader.read_line()) {
      served_any_request = true;
      Json response;
      Json id;
      bool enter_subscription = false;
      std::chrono::microseconds poll_interval{50'000};
      try {
        const auto request = Json::parse(*line);
        id = request.at("id");
        if (!id.is_number_unsigned() && !id.is_number_integer() &&
            !id.is_string()) {
          throw std::invalid_argument("request id has an unsupported type");
        }
        const auto method = request.at("method").get<std::string>();
        const auto params = request.value("params", Json::object());
        if (!params.is_object()) {
          throw std::invalid_argument("request params must be an object");
        }
        if (method == "subscribe_events") {
          const auto interval_us = params.value("poll_interval_us", 50'000LL);
          if (interval_us <= 0 ||
              interval_us > std::numeric_limits<std::int32_t>::max()) {
            throw std::invalid_argument("poll_interval_us is invalid");
          }
          poll_interval = std::chrono::microseconds(interval_us);
          enter_subscription = true;
          response = {{"id", id}, {"ok", true}, {"result", {{"subscribed", true}}}};
        } else {
          response = {{"id", id},
                      {"ok", true},
                      {"result", session.execute(method, params)}};
        }
      } catch (const std::exception &error) {
        enter_subscription = false;
        response = {
            {"id", id},
            {"ok", false},
            {"error", {{"code", "request_failed"}, {"message", error.what()}}}};
      }

      const bool sent = write_all(client.get(), response.dump());
      if (session.shutdown_requested() && !enter_subscription) {
        trigger_wakeup_pipe(stop_write_fd);
        break;
      }
      if (!sent) {
        break;
      }
      if (enter_subscription) {
        stream_subscribed_events(client.get(), stop_read_fd, session,
                                 poll_interval);
        break;
      }
    }
  } catch (const MessageTooLargeError &error) {
    const Json err_response = {
        {"id", nullptr},
        {"ok", false},
        {"error", {{"code", "message_too_large"}, {"message", error.what()}}}};
    (void)write_all(client.get(), err_response.dump());
  } catch (...) {
    // Isolate per-connection transport failures from the daemon process.
  }
  (void)exit_on_disconnect;
}

FileDescriptor listen_socket(const std::filesystem::path &path) {
  if (path.native().size() >= sizeof(sockaddr_un::sun_path)) {
    throw std::invalid_argument("Unix socket path is too long");
  }
  std::error_code status_ec;
  const auto existing_status = std::filesystem::symlink_status(path, status_ec);
  if (existing_status.type() != std::filesystem::file_type::not_found) {
    if (status_ec || !std::filesystem::is_socket(existing_status)) {
      throw std::invalid_argument("Unix socket path already exists");
    }
    FileDescriptor probe(::socket(AF_UNIX, SOCK_STREAM, 0));
    if (probe.get() < 0) {
      system_error("socket");
    }
    set_cloexec(probe.get());
    configure_socket_nosigpipe(probe.get());
    sockaddr_un probe_addr{};
    probe_addr.sun_family = AF_UNIX;
    std::memcpy(probe_addr.sun_path, path.c_str(), path.native().size() + 1);
    if (::connect(probe.get(), reinterpret_cast<sockaddr *>(&probe_addr),
                  sizeof(probe_addr)) == 0) {
      throw std::invalid_argument("Unix socket path already exists");
    }
    if (errno != ECONNREFUSED && errno != ENOENT) {
      throw std::invalid_argument("Unix socket path already exists");
    }
    std::error_code remove_ec;
    std::filesystem::remove(path, remove_ec);
    if (remove_ec) {
      throw std::runtime_error("failed to remove stale Unix socket: " +
                               remove_ec.message());
    }
  }

  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path());
  }
  FileDescriptor socket(::socket(AF_UNIX, SOCK_STREAM, 0));
  if (socket.get() < 0) {
    system_error("socket");
  }
  set_cloexec(socket.get());
  configure_socket_nosigpipe(socket.get());
  set_nonblocking(socket.get(), true);

  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  std::memcpy(address.sun_path, path.c_str(), path.native().size() + 1);
  if (::bind(socket.get(), reinterpret_cast<sockaddr *>(&address),
             sizeof(address)) != 0) {
    system_error("bind");
  }
  if (::chmod(path.c_str(), S_IRUSR | S_IWUSR) != 0) {
    system_error("chmod");
  }
  if (::listen(socket.get(), kListenBacklog) != 0) {
    system_error("listen");
  }
  return socket;
}

std::string format_daemon_help() {
  return "Usage: mseries-backendd [--exit-on-disconnect] "
         "[--lora|--lora-adapter PATH] [--lora-mode merge|bypass] "
         "--socket PATH\n"
         "       mseries-backendd --version | --describe | --help\n\n"
         "Options:\n"
         "  --socket PATH                AF_UNIX socket path (or positional PATH)\n"
         "  --exit-on-disconnect         Exit when all active clients disconnect\n"
         "  --lora, --lora-adapter PATH  Default LoRA adapter directory for load RPC\n"
         "  --lora-mode merge|bypass     Default LoRA execution mode (default: merge)\n"
         "  --version                    Print daemon & protocol version and exit\n"
         "  --describe                   Print the provider contract as JSON and exit\n"
         "  --help, -h                   Show this help message and exit\n";
}

CliOptions parse_cli(int argc, char **argv) {
  CliOptions options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--describe") {
      options.describe = true;
      return options;
    }
    if (arg == "--version") {
      options.show_version = true;
      return options;
    }
    if (arg == "--help" || arg == "-h") {
      options.show_help = true;
      return options;
    }
  }

  bool have_socket = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view raw(argv[i]);
    std::string_view flag = raw;
    std::optional<std::string_view> inline_val;
    if (raw.starts_with("--")) {
      const auto eq = raw.find('=');
      if (eq != std::string_view::npos) {
        flag = raw.substr(0, eq);
        inline_val = raw.substr(eq + 1);
      }
    }
    const auto next_val = [&]() -> std::string {
      if (inline_val.has_value()) {
        return std::string(*inline_val);
      }
      if (i + 1 >= argc) {
        throw std::invalid_argument(std::string(flag) + " requires a value");
      }
      return std::string(argv[++i]);
    };

    if (flag == "--exit-on-disconnect") {
      options.exit_on_disconnect = true;
      continue;
    }
    if (flag == "--socket") {
      if (have_socket) {
        throw std::invalid_argument(
            "usage: mseries-backendd [--exit-on-disconnect] "
            "[--lora|--lora-adapter PATH] [--lora-mode merge|bypass] "
            "--socket PATH | --version");
      }
      options.socket_path = expand_user_path(next_val());
      have_socket = true;
      continue;
    }
    if (flag == "--lora" || flag == "--lora-adapter") {
      options.default_lora_adapter = expand_user_path(next_val());
      continue;
    }
    if (flag == "--lora-mode") {
      options.default_lora_mode = parse_lora_mode_strict(next_val(), flag);
      continue;
    }
    if (!raw.empty() && raw.front() != '-' && !have_socket) {
      options.socket_path = expand_user_path(std::string(raw));
      have_socket = true;
      continue;
    }
    throw std::invalid_argument(
        "usage: mseries-backendd [--exit-on-disconnect] "
        "[--lora|--lora-adapter PATH] [--lora-mode merge|bypass] "
        "--socket PATH | --version");
  }
  if (!have_socket || options.socket_path.empty()) {
    throw std::invalid_argument(
        "usage: mseries-backendd [--exit-on-disconnect] "
        "[--lora|--lora-adapter PATH] [--lora-mode merge|bypass] "
        "--socket PATH | --version");
  }
  return options;
}

int run(const CliOptions &options) {
  omlx::m5::MetalContext::validate_supported_device();

  int pipe_fds[2] = {-1, -1};
  if (::pipe(pipe_fds) != 0) {
    system_error("pipe");
  }
  FileDescriptor stop_read(pipe_fds[0]);
  FileDescriptor stop_write(pipe_fds[1]);
  set_cloexec(stop_read.get());
  set_cloexec(stop_write.get());
  set_nonblocking(stop_read.get(), true);
  set_nonblocking(stop_write.get(), true);

  SignalGuard signal_guard(stop_write.get());
  auto listener = listen_socket(options.socket_path);
  SocketPathGuard socket_guard(options.socket_path);

  Session session(options);
  std::mutex workers_mutex;
  std::condition_variable workers_cv;
  std::unordered_map<std::uint64_t, std::thread> active_workers;
  std::vector<std::thread> finished_workers;
  std::uint64_t next_conn_id = 1;

  const auto reap_finished_workers = [&]() {
    std::vector<std::thread> to_join;
    {
      std::lock_guard lock(workers_mutex);
      to_join.swap(finished_workers);
    }
    for (auto &worker : to_join) {
      if (worker.joinable()) {
        worker.join();
      }
    }
  };

  for (;;) {
    reap_finished_workers();
    std::array<pollfd, 2> pfds{{
        {.fd = listener.get(), .events = POLLIN, .revents = 0},
        {.fd = stop_read.get(), .events = POLLIN, .revents = 0},
    }};
    const int ready = ::poll(pfds.data(), pfds.size(), -1);
    if (ready < 0) {
      if (errno == EINTR) {
        if (is_stop_signaled(stop_read.get())) {
          break;
        }
        continue;
      }
      system_error("poll");
    }
    if ((pfds[1].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
      break;
    }
    if ((pfds[0].revents & POLLIN) == 0) {
      continue;
    }

    for (;;) {
      const int accepted = ::accept(listener.get(), nullptr, nullptr);
      if (accepted < 0) {
        if (errno == EINTR) {
          continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
          break;
        }
        system_error("accept");
      }

      FileDescriptor client_fd(accepted);
      set_cloexec(client_fd.get());
      configure_socket_nosigpipe(client_fd.get());
      // Clear O_NONBLOCK inherited from the listening socket on BSD/macOS.
      set_nonblocking(client_fd.get(), false);

      std::lock_guard lock(workers_mutex);
      const std::uint64_t conn_id = next_conn_id++;
      active_workers.emplace(
          conn_id,
          std::thread([&, conn_id, fd = std::move(client_fd)]() mutable {
            bool served_any_request = false;
            handle_client(std::move(fd), stop_read.get(), stop_write.get(),
                          options.exit_on_disconnect, session,
                          served_any_request);
            {
              std::lock_guard done_lock(workers_mutex);
              const auto it = active_workers.find(conn_id);
              if (it != active_workers.end()) {
                finished_workers.push_back(std::move(it->second));
                active_workers.erase(it);
              }
              if (options.exit_on_disconnect && served_any_request &&
                  active_workers.empty()) {
                trigger_wakeup_pipe(stop_write.get());
              }
              workers_cv.notify_all();
            }
          }));
    }
  }

  // Ensure stop_read is readable so all idle LineReaders wake immediately,
  // and shut down the Engine so all poll_events / subscribe_events loops wake.
  trigger_wakeup_pipe(stop_write.get());
  session.shutdown();

  {
    std::unique_lock lock(workers_mutex);
    workers_cv.wait(lock, [&] { return active_workers.empty(); });
  }
  reap_finished_workers();
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  try {
    const auto options = parse_cli(argc, argv);
    if (options.describe) {
      std::cout << provider_contract().dump() << '\n';
      return 0;
    }
    if (options.show_version) {
      std::cout << "mseries-backendd " << NINFER_METAL_DISPLAY_VERSION
                << " (codename=" << NINFER_METAL_CODENAME
                << " semver=" << NINFER_METAL_SEMVER
                << " core_abi=" << NINFER_METAL_CORE_ABI
                << ") protocol=" << kProtocolVersion << '\n';
      return 0;
    }
    if (options.show_help) {
      std::cout << format_daemon_help();
      return 0;
    }
    return run(options);
  } catch (const std::exception &error) {
    std::cerr << "mseries-backendd: " << error.what() << '\n';
    return 1;
  }
}
