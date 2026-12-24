#include "serve/config.h"

#include "nvme_kv_tier.h"
#include "omlx_m5/artifact.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/mtp_forward.h"
#include "omlx_m5/uma_memory_arbiter.h"

#include <nlohmann/json.hpp>
#include <tomlplusplus/toml.hpp>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <sys/mount.h>
#include <sys/stat.h>
#endif
#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#ifndef NINFER_METAL_DISPLAY_VERSION
#define NINFER_METAL_DISPLAY_VERSION "miv-v0.03"
#endif
#ifndef NINFER_METAL_CODENAME
#define NINFER_METAL_CODENAME "miv"
#endif
#ifndef NINFER_METAL_SEMVER
#define NINFER_METAL_SEMVER "0.0.3"
#endif
#ifndef NINFER_METAL_CORE_ABI
#define NINFER_METAL_CORE_ABI 1
#endif

namespace omlx::m5::serve {
namespace {

bool parse_on_off(std::string_view value, std::string_view flag_name) {
  if (value == "on" || value == "ON" || value == "1" || value == "true" ||
      value == "TRUE") {
    return true;
  }
  if (value == "off" || value == "OFF" || value == "0" || value == "false" ||
      value == "FALSE") {
    return false;
  }
  throw std::invalid_argument(std::string(flag_name) +
                              " expects on/off (or true/false/1/0)");
}

void parse_spec_backend_setting(std::string_view value,
                                SpeculativeBackend &backend, bool &is_auto) {
  if (value == "auto") {
    backend = SpeculativeBackend::none;
    is_auto = true;
    return;
  }
  is_auto = false;
  if (value == "none" || value.empty()) {
    backend = SpeculativeBackend::none;
    return;
  }
  if (value == "mtp") {
    backend = SpeculativeBackend::mtp;
    return;
  }
  if (value == "dflash" || value == "dflash2") {
    backend = SpeculativeBackend::dflash2;
    return;
  }
  throw std::invalid_argument(
      "unsupported --spec-backend (expected auto, none, mtp, or dflash2): " +
      std::string(value));
}

std::string parse_lora_mode(std::string_view value, std::string_view source) {
  if (value == "merge" || value == "bypass") {
    return std::string(value);
  }
  throw std::invalid_argument("unsupported " + std::string(source) +
                              " (expected 'merge' or 'bypass'): " +
                              std::string(value));
}

KvAccelMode parse_serve_kv_accel_mode(std::string_view value,
                                      std::string_view source) {
  if (!value.empty()) {
    if (const auto parsed = try_parse_kv_accel_mode(value)) {
      return *parsed;
    }
  }
  throw std::invalid_argument(
      "unsupported " + std::string(source) +
      " (expected 'off', 'actkv_lite', 'kvmem', or 'kvmem_actkv'): " +
      std::string(value));
}

RopeScalingMode parse_serve_rope_scaling_mode(std::string_view value,
                                              std::string_view source) {
  if (!value.empty()) {
    if (const auto parsed = try_parse_rope_scaling_mode(value)) {
      return *parsed;
    }
  }
  throw std::invalid_argument(
      "unsupported " + std::string(source) +
      " (expected 'off', 'dynamic_yarn', or 'static_yarn'): " +
      std::string(value));
}

int parse_int_arg(std::string_view value, std::string_view flag_name) {
  int parsed = 0;
  const auto [end, ec] =
      std::from_chars(value.data(), value.data() + value.size(), parsed);
  if (ec != std::errc{} || end != value.data() + value.size()) {
    throw std::invalid_argument(std::string(flag_name) +
                                " expects an integer, got: " +
                                std::string(value));
  }
  return parsed;
}

std::uint32_t parse_u32_arg(std::string_view value,
                            std::string_view flag_name) {
  std::uint32_t parsed = 0;
  const auto [end, ec] =
      std::from_chars(value.data(), value.data() + value.size(), parsed);
  if (ec != std::errc{} || end != value.data() + value.size()) {
    throw std::invalid_argument(std::string(flag_name) +
                                " expects an unsigned integer, got: " +
                                std::string(value));
  }
  return parsed;
}

std::uint64_t parse_u64_arg(std::string_view value,
                            std::string_view flag_name) {
  std::uint64_t parsed = 0;
  const auto [end, ec] =
      std::from_chars(value.data(), value.data() + value.size(), parsed);
  if (ec != std::errc{} || end != value.data() + value.size()) {
    throw std::invalid_argument(std::string(flag_name) +
                                " expects an unsigned 64-bit integer, got: " +
                                std::string(value));
  }
  return parsed;
}

double parse_double_arg(std::string_view value, std::string_view flag_name) {
  std::string copy(value);
  std::size_t consumed = 0;
  double parsed = 0.0;
  try {
    parsed = std::stod(copy, &consumed);
  } catch (const std::exception &) {
    throw std::invalid_argument(std::string(flag_name) +
                                " expects a number, got: " + copy);
  }
  if (consumed != copy.size() || !std::isfinite(parsed)) {
    throw std::invalid_argument(std::string(flag_name) +
                                " expects a finite number, got: " + copy);
  }
  return parsed;
}

[[nodiscard]] bool is_auto_kvmem_gb(double v) noexcept {
  return std::fabs(v + 1.0) <= 1e-9;
}

double parse_kvmem_disk_gb_arg(std::string_view value,
                               std::string_view flag_name) {
  std::string lower;
  lower.reserve(value.size());
  for (unsigned char ch : value) {
    if (!std::isspace(ch)) {
      lower.push_back(static_cast<char>(std::tolower(ch)));
    }
  }
  if (lower == "auto") {
    return -1.0;
  }
  const double v = parse_double_arg(value, flag_name);
  if (!is_auto_kvmem_gb(v) && v < 0.0) {
    throw std::invalid_argument(std::string(flag_name) +
                                " must be -1 (auto) or finite >= 0");
  }
  return is_auto_kvmem_gb(v) ? -1.0 : v;
}

void read_toml_optional_kvmem_disk_gb(const toml::table &tbl,
                                      std::string_view key,
                                      std::optional<double> &target) {
  if (const auto *node = tbl.get(key)) {
    if (const auto s = node->value<std::string>()) {
      target = parse_kvmem_disk_gb_arg(*s, key);
    } else if (const auto d = node->value<double>()) {
      if (!std::isfinite(*d) || (!is_auto_kvmem_gb(*d) && *d < 0.0)) {
        throw std::invalid_argument("TOML key '" + std::string(key) +
                                    "' must be -1 (auto) or finite >= 0");
      }
      target = is_auto_kvmem_gb(*d) ? -1.0 : *d;
    } else if (const auto i = node->value<std::int64_t>()) {
      const double dv = static_cast<double>(*i);
      if (!is_auto_kvmem_gb(dv) && dv < 0.0) {
        throw std::invalid_argument("TOML key '" + std::string(key) +
                                    "' must be -1 (auto) or finite >= 0");
      }
      target = is_auto_kvmem_gb(dv) ? -1.0 : dv;
    } else {
      throw std::invalid_argument("TOML key '" + std::string(key) +
                                  "' must be -1, \"auto\", or a number >= 0");
    }
  }
}

void read_toml_kvmem_disk_gb(const toml::table &tbl, std::string_view key,
                             double &target, bool *was_set = nullptr) {
  std::optional<double> parsed;
  read_toml_optional_kvmem_disk_gb(tbl, key, parsed);
  if (parsed.has_value()) {
    target = *parsed;
    if (was_set != nullptr) {
      *was_set = true;
    }
  }
}

double parse_prefix_cache_elastic_max_gb_arg(std::string_view value,
                                             std::string_view flag_name) {
  const double v = parse_kvmem_disk_gb_arg(value, flag_name);
  if (!is_auto_kvmem_gb(v) && v > 256.0) {
    throw std::invalid_argument(std::string(flag_name) +
                                " must be -1 (auto) or in [0, 256]");
  }
  return v;
}

void read_toml_optional_prefix_cache_elastic_max_gb(
    const toml::table &tbl, std::string_view key,
    std::optional<double> &target) {
  read_toml_optional_kvmem_disk_gb(tbl, key, target);
  if (target.has_value() && !is_auto_kvmem_gb(*target) && *target > 256.0) {
    throw std::invalid_argument("TOML key '" + std::string(key) +
                                "' must be -1 (auto) or in [0, 256]");
  }
}

void read_toml_u64(const toml::table &tbl, std::string_view key,
                   std::uint64_t &target, std::string_view section) {
  if (const auto *node = tbl.get(key)) {
    const auto v = node->value<std::int64_t>();
    if (!v.has_value() || *v < 0) {
      throw std::invalid_argument(std::string(section) + "." +
                                  std::string(key) +
                                  " must be a non-negative integer");
    }
    target = static_cast<std::uint64_t>(*v);
  }
}

std::string parse_ssd_cache_mode_str(std::string_view value,
                                     std::string_view source) {
  std::string out;
  out.reserve(value.size());
  for (unsigned char ch : value) {
    if (!std::isspace(ch)) {
      out.push_back(static_cast<char>(std::tolower(ch)));
    }
  }
  if (out != "auto" && out != "manual" && out != "off") {
    throw std::invalid_argument(std::string(source) +
                                " must be auto, manual, or off, got: " +
                                std::string(value));
  }
  return out;
}

std::vector<SsdCacheVolumeConfig>
parse_ssd_cache_volumes_json_str(std::string_view json_str,
                                 std::string_view source) {
  const nlohmann::json arr = nlohmann::json::parse(json_str);
  if (!arr.is_array()) {
    throw std::invalid_argument(std::string(source) + " must be a JSON array");
  }
  std::vector<SsdCacheVolumeConfig> out;
  out.reserve(arr.size());
  for (std::size_t i = 0; i < arr.size(); ++i) {
    const auto &item = arr[i];
    if (!item.is_object() || !item.contains("path") ||
        !item.at("path").is_string()) {
      throw std::invalid_argument(std::string(source) +
                                  " elements must be objects with string 'path'");
    }
    SsdCacheVolumeConfig vol;
    vol.path = item.at("path").get<std::string>();
    if (vol.path.empty()) {
      throw std::invalid_argument(std::string(source) +
                                  " volume 'path' cannot be empty");
    }
    vol.priority = item.contains("priority") && item.at("priority").is_number_integer()
                       ? static_cast<std::uint32_t>(
                             std::max<std::int64_t>(0, item.at("priority").get<std::int64_t>()))
                       : static_cast<std::uint32_t>(i);
    vol.enabled = item.value("enabled", true);
    if (item.contains("max_gb") && !item.at("max_gb").is_null()) {
      if (item.at("max_gb").is_string()) {
        std::string s = item.at("max_gb").get<std::string>();
        std::string lower;
        for (unsigned char ch : s) {
          if (!std::isspace(ch)) {
            lower.push_back(static_cast<char>(std::tolower(ch)));
          }
        }
        if (lower != "auto") {
          const double d = parse_double_arg(s, source);
          if (d < 0.0) {
            throw std::invalid_argument(std::string(source) +
                                        " volume max_gb must be >= 0");
          }
          vol.max_gb = d;
        }
      } else if (item.at("max_gb").is_number()) {
        const double d = item.at("max_gb").get<double>();
        if (!std::isfinite(d) || (!is_auto_kvmem_gb(d) && d < 0.0)) {
          throw std::invalid_argument(std::string(source) +
                                      " volume max_gb must be finite >= 0");
        }
        if (d >= 0.0) {
          vol.max_gb = d;
        }
      } else {
        throw std::invalid_argument(std::string(source) +
                                    " volume max_gb must be a number or null");
      }
    }
    out.push_back(std::move(vol));
  }
  return out;
}

SsdCacheVolumeConfig parse_ssd_cache_volume_toml(const toml::table &entry,
                                                 std::uint32_t default_priority,
                                                 std::string_view section) {
  SsdCacheVolumeConfig vol;
  if (const auto v = entry["path"].value<std::string>()) {
    vol.path = *v;
  } else {
    throw std::invalid_argument(std::string(section) +
                                " entry requires string 'path'");
  }
  if (vol.path.empty()) {
    throw std::invalid_argument(std::string(section) +
                                ".path cannot be empty");
  }
  vol.priority = default_priority;
  if (const auto p = entry["priority"].value<std::int64_t>()) {
    if (*p < 0 ||
        *p > static_cast<std::int64_t>(
                 std::numeric_limits<std::uint32_t>::max())) {
      throw std::invalid_argument(std::string(section) +
                                  ".priority must be a non-negative u32");
    }
    vol.priority = static_cast<std::uint32_t>(*p);
  }
  vol.enabled = true;
  if (const auto e = entry["enabled"].value<bool>()) {
    vol.enabled = *e;
  }
  if (const auto *mg = entry.get("max_gb")) {
    if (const auto s = mg->value<std::string>()) {
      std::string lower;
      for (unsigned char ch : *s) {
        if (!std::isspace(ch)) {
          lower.push_back(static_cast<char>(std::tolower(ch)));
        }
      }
      if (lower != "auto") {
        const double d = parse_double_arg(*s, section);
        if (d < 0.0) {
          throw std::invalid_argument(std::string(section) +
                                      ".max_gb must be >= 0");
        }
        vol.max_gb = d;
      }
    } else if (const auto d = mg->value<double>()) {
      if (!std::isfinite(*d) || (!is_auto_kvmem_gb(*d) && *d < 0.0)) {
        throw std::invalid_argument(std::string(section) +
                                    ".max_gb must be finite >= 0");
      }
      if (*d >= 0.0) {
        vol.max_gb = *d;
      }
    } else if (const auto i = mg->value<std::int64_t>()) {
      const double dv = static_cast<double>(*i);
      if (!is_auto_kvmem_gb(dv) && dv < 0.0) {
        throw std::invalid_argument(std::string(section) +
                                    ".max_gb must be >= 0");
      }
      if (dv >= 0.0) {
        vol.max_gb = dv;
      }
    } else {
      throw std::invalid_argument(std::string(section) +
                                  ".max_gb must be a number");
    }
  }
  return vol;
}

std::filesystem::path
nearest_existing_ancestor_path(std::filesystem::path p) noexcept {
  std::error_code ec;
  while (!p.empty()) {
    if (std::filesystem::exists(p, ec)) {
      return p;
    }
    const auto parent = p.parent_path();
    if (parent == p) {
      break;
    }
    p = parent;
  }
  return std::filesystem::path("/");
}

struct NormalizedVolumeTarget {
  std::string cache_root;
  std::string mount_point;
  bool is_internal = true;
};

NormalizedVolumeTarget
normalize_volume_target_path(const std::string &raw_path) {
  std::string expanded = expand_user_path(raw_path);
  while (expanded.size() > 1U && expanded.back() == '/') {
    expanded.pop_back();
  }
  if (expanded.empty() || expanded == "/") {
    return NormalizedVolumeTarget{
        .cache_root = expand_user_path("~/Library/Caches/miv/kvmem"),
        .mount_point = "/",
        .is_internal = true,
    };
  }
  if (expanded == "/Volumes") {
    return NormalizedVolumeTarget{
        .cache_root = "/Volumes",
        .mount_point = "/Volumes",
        .is_internal = false,
    };
  }
  if (expanded.starts_with("/Volumes/")) {
    const std::size_t rest_pos = std::string_view("/Volumes/").size();
    const std::size_t slash = expanded.find('/', rest_pos);
    const std::string mount_point =
        (slash == std::string::npos) ? expanded : expanded.substr(0, slash);
    const std::string cache_root =
        (slash == std::string::npos) ? (mount_point + "/miv-kvcache")
                                     : expanded;
    return NormalizedVolumeTarget{
        .cache_root = cache_root,
        .mount_point = mount_point,
        .is_internal = false,
    };
  }
  return NormalizedVolumeTarget{
      .cache_root = expanded,
      .mount_point = "/",
      .is_internal = true,
  };
}

bool dir_has_metallib(const std::filesystem::path &dir) {
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) {
    return false;
  }
  if (std::filesystem::is_regular_file(dir / "omlx_m5_qwen_forward.metallib",
                                       ec)) {
    return true;
  }
  for (const auto &entry : std::filesystem::directory_iterator(dir, ec)) {
    if (entry.is_regular_file(ec) && entry.path().extension() == ".metallib") {
      return true;
    }
  }
  return false;
}

std::optional<std::filesystem::path> current_executable_dir() {
#ifdef __APPLE__
  std::uint32_t size = 0;
  (void)_NSGetExecutablePath(nullptr, &size);
  if (size == 0) {
    return std::nullopt;
  }
  std::string buf(size, '\0');
  if (_NSGetExecutablePath(buf.data(), &size) != 0) {
    return std::nullopt;
  }
  const std::filesystem::path raw(buf.c_str());
  std::error_code ec;
  const auto canonical = std::filesystem::weakly_canonical(raw, ec);
  const auto &resolved = ec ? raw : canonical;
  if (resolved.has_parent_path()) {
    return resolved.parent_path();
  }
#endif
  return std::nullopt;
}

void read_toml_bool_or_on_off(const toml::table &tbl, std::string_view key,
                              bool &target) {
  if (const auto *node = tbl.get(key)) {
    if (const auto val = node->value<bool>()) {
      target = *val;
    } else if (const auto str = node->value<std::string>()) {
      target = parse_on_off(*str, key);
    } else {
      throw std::invalid_argument("TOML key '" + std::string(key) +
                                  "' must be boolean or on/off string");
    }
  }
}

bool parse_rolling_prefix_cache_toggle(std::string_view value,
                                       std::string_view flag_name) {
  if (value == "auto" || value == "AUTO") {
    return true;
  }
  return parse_on_off(value, flag_name);
}

double default_auto_prefix_cache_gb(
    std::uint64_t physical_memory_bytes = detect_physical_memory_bytes()) noexcept {
  constexpr std::uint64_t kGiB = 1ULL << 30;
  if (physical_memory_bytes >= 128ULL * kGiB) {
    return 8.0;
  }
  return 4.0;
}

void read_toml_optional_rolling_prefix_cache(const toml::table &tbl,
                                             std::string_view key,
                                             std::optional<bool> &target) {
  if (const auto *node = tbl.get(key)) {
    if (const auto val = node->value<bool>()) {
      target = *val;
    } else if (const auto str = node->value<std::string>()) {
      target = parse_rolling_prefix_cache_toggle(*str, key);
    } else {
      throw std::invalid_argument("TOML key '" + std::string(key) +
                                  "' must be boolean or on/off/auto string");
    }
  }
}

void read_toml_optional_bool_or_on_off(const toml::table &tbl,
                                       std::string_view key,
                                       std::optional<bool> &target) {
  if (const auto *node = tbl.get(key)) {
    if (const auto val = node->value<bool>()) {
      target = *val;
    } else if (const auto str = node->value<std::string>()) {
      target = parse_on_off(*str, key);
    } else {
      throw std::invalid_argument("TOML key '" + std::string(key) +
                                  "' must be boolean or on/off string");
    }
  }
}

void read_toml_optional_double(const toml::table &tbl, std::string_view key,
                               std::optional<double> &target) {
  if (const auto *node = tbl.get(key)) {
    if (const auto d = node->value<double>()) {
      if (!std::isfinite(*d)) {
        throw std::invalid_argument("TOML key '" + std::string(key) +
                                    "' must be finite");
      }
      target = *d;
    } else if (const auto i = node->value<std::int64_t>()) {
      target = static_cast<double>(*i);
    } else {
      throw std::invalid_argument("TOML key '" + std::string(key) +
                                  "' must be a number");
    }
  }
}

void read_toml_double(const toml::table &tbl, std::string_view key,
                      double &target, bool *was_set = nullptr) {
  std::optional<double> parsed;
  read_toml_optional_double(tbl, key, parsed);
  if (parsed.has_value()) {
    target = *parsed;
    if (was_set != nullptr) {
      *was_set = true;
    }
  }
}

void read_toml_optional_u32(const toml::table &tbl, std::string_view key,
                            std::optional<std::uint32_t> &target,
                            std::string_view section) {
  if (const auto *node = tbl.get(key)) {
    const auto v = node->value<std::int64_t>();
    if (!v.has_value()) {
      throw std::invalid_argument(std::string(section) + "." +
                                  std::string(key) +
                                  " must be a non-negative integer");
    }
    if (*v < 0 ||
        *v > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())) {
      throw std::invalid_argument(std::string(section) + "." +
                                  std::string(key) +
                                  " must be in [0, 4294967295]");
    }
    target = static_cast<std::uint32_t>(*v);
  }
}

void read_toml_u32(const toml::table &tbl, std::string_view key,
                   std::uint32_t &target, std::string_view section,
                   bool *was_set = nullptr) {
  std::optional<std::uint32_t> parsed;
  read_toml_optional_u32(tbl, key, parsed, section);
  if (parsed.has_value()) {
    target = *parsed;
    if (was_set != nullptr) {
      *was_set = true;
    }
  }
}

void read_toml_string_or_array(const toml::table &tbl, std::string_view key,
                               std::vector<std::string> &target) {
  if (const auto *node = tbl.get(key)) {
    if (const auto s = node->value<std::string>()) {
      if (!s->empty()) {
        target.push_back(*s);
      }
    } else if (const auto *arr = node->as_array()) {
      for (const auto &elem : *arr) {
        if (const auto s = elem.value<std::string>()) {
          if (!s->empty()) {
            target.push_back(*s);
          }
        } else {
          throw std::invalid_argument("TOML key '" + std::string(key) +
                                      "' array elements must be strings");
        }
      }
    } else {
      throw std::invalid_argument("TOML key '" + std::string(key) +
                                  "' must be a string or array of strings");
    }
  }
}

std::optional<std::string> read_toml_optional_string(const toml::table &tbl,
                                                     std::string_view key) {
  if (const auto *node = tbl.get(key)) {
    if (const auto s = node->value<std::string>()) {
      return *s;
    }
    throw std::invalid_argument("TOML key '" + std::string(key) +
                                "' must be a string");
  }
  return std::nullopt;
}

std::uint64_t gb_to_bytes(double gb) {
  if (!(gb > 0.0) || !std::isfinite(gb)) {
    return 0;
  }
  return static_cast<std::uint64_t>(gb * static_cast<double>(1ULL << 30));
}

std::string derive_model_id_from_dir(const std::string &model_dir) {
  if (!model_dir.empty()) {
    std::filesystem::path p(model_dir);
    const auto normalized = p.lexically_normal();
    std::string name = normalized.filename().string();
    if (name.empty() || name == ".") {
      name = normalized.parent_path().filename().string();
    }
    if (!name.empty()) {
      return name;
    }
  }
  return "ninfer-metal-model";
}

void validate_kv_accel_fields(KvAccelMode mode,
                              std::uint32_t actkv_budget_tokens,
                              std::uint32_t actkv_reserve_tokens,
                              std::uint32_t actkv_sink_pages,
                              bool actkv_adaptive_budget,
                              double actkv_lrfu_decay,
                              const std::string &kvmem_disk_path,
                              double kvmem_disk_gb,
                              std::uint32_t kvmem_recall_top_pages) {
  if (!std::isfinite(actkv_lrfu_decay) || !(actkv_lrfu_decay > 0.0) ||
      actkv_lrfu_decay > 1.0) {
    throw std::invalid_argument("actkv_lrfu_decay must be finite and in (0, 1]");
  }
  if (!std::isfinite(kvmem_disk_gb) ||
      (!is_auto_kvmem_gb(kvmem_disk_gb) && kvmem_disk_gb < 0.0)) {
    throw std::invalid_argument(
        "kvmem_disk_gb must be -1 (auto) or finite >= 0");
  }
  const KvAccelConfig kv_cfg{
      .mode = mode,
      .actkv_budget_tokens = actkv_budget_tokens,
      .actkv_reserve_tokens = actkv_reserve_tokens,
      .actkv_sink_pages = actkv_sink_pages,
      .actkv_adaptive_budget = actkv_adaptive_budget,
      .actkv_lrfu_decay = static_cast<float>(actkv_lrfu_decay),
      .kvmem_disk_path = kvmem_disk_path,
      .kvmem_disk_gb = is_auto_kvmem_gb(kvmem_disk_gb) ? 0.0 : kvmem_disk_gb,
      .kvmem_recall_top_pages = kvmem_recall_top_pages,
  };
  check_kv_accel_config(kv_cfg);
}

void validate_rope_scaling_fields(
    RopeScalingMode mode, double rope_yarn_factor,
    std::uint32_t rope_yarn_original_max_position_embeddings,
    double rope_yarn_beta_fast, double rope_yarn_beta_slow,
    double rope_yarn_mscale) {
  if (!std::isfinite(rope_yarn_factor) || rope_yarn_factor < 0.0) {
    throw std::invalid_argument("rope_yarn_factor must be finite and >= 0");
  }
  if (mode == RopeScalingMode::static_yarn && rope_yarn_factor > 0.0 &&
      (!(rope_yarn_factor > 1.0) ||
       !(static_cast<float>(rope_yarn_factor) > 1.0F))) {
    throw std::invalid_argument(
        "rope_yarn_factor must be > 1.0 when explicitly set for static_yarn "
        "(or 0 for auto)");
  }
  if (!std::isfinite(rope_yarn_beta_fast) || !(rope_yarn_beta_fast > 0.0) ||
      !(static_cast<float>(rope_yarn_beta_fast) > 0.0F)) {
    throw std::invalid_argument("rope_yarn_beta_fast must be finite and > 0");
  }
  if (!std::isfinite(rope_yarn_beta_slow) || !(rope_yarn_beta_slow > 0.0) ||
      !(static_cast<float>(rope_yarn_beta_slow) > 0.0F)) {
    throw std::invalid_argument("rope_yarn_beta_slow must be finite and > 0");
  }
  if (!(rope_yarn_beta_fast > rope_yarn_beta_slow) ||
      !(static_cast<float>(rope_yarn_beta_fast) >
        static_cast<float>(rope_yarn_beta_slow))) {
    throw std::invalid_argument(
        "rope_yarn_beta_fast must be strictly greater than "
        "rope_yarn_beta_slow");
  }
  if (!std::isfinite(rope_yarn_mscale) || rope_yarn_mscale < 0.0) {
    throw std::invalid_argument("rope_yarn_mscale must be finite and >= 0");
  }
  const RopeScalingConfig rope_cfg{
      .mode = mode,
      .yarn_factor = static_cast<float>(rope_yarn_factor),
      .original_max_position_embeddings =
          rope_yarn_original_max_position_embeddings,
      .beta_fast = static_cast<float>(rope_yarn_beta_fast),
      .beta_slow = static_cast<float>(rope_yarn_beta_slow),
      .mscale = static_cast<float>(rope_yarn_mscale),
  };
  check_rope_scaling_config(rope_cfg);
}

bool is_valid_prefill_workspace_mode(std::string_view value) noexcept {
  return value == "performance" || value == "balanced" || value == "memory";
}

void validate_sidecar_override(const SidecarModelOverride &ov,
                               std::string_view section) {
  if (ov.lora_mode.has_value() && *ov.lora_mode != "merge" &&
      *ov.lora_mode != "bypass") {
    throw std::invalid_argument(std::string(section) +
                                " lora_mode must be 'merge' or 'bypass', got: " +
                                *ov.lora_mode);
  }
  if (ov.max_concurrency.has_value() &&
      (*ov.max_concurrency < 1 || *ov.max_concurrency > 8)) {
    throw std::invalid_argument("--max-concurrency must be in [1, 8]");
  }
  if (ov.max_context.has_value() && *ov.max_context <= 0) {
    throw std::invalid_argument("--max-context must be positive");
  }
  if (ov.ple_residency && *ov.ple_residency != "auto" &&
      *ov.ple_residency != "resident" && *ov.ple_residency != "mmap")
    throw std::invalid_argument("ple_residency must be auto, resident or mmap");
  if (ov.cached_states && *ov.cached_states != "exact" &&
      *ov.cached_states != "int8")
    throw std::invalid_argument("cached_states must be exact or int8");
  if (ov.kv_dtype.has_value() && *ov.kv_dtype != "bf16" &&
      *ov.kv_dtype != "affine4_g128" && *ov.kv_dtype != "fp4") {
    throw std::invalid_argument(
        "--kv-dtype must be bf16, affine4_g128, or fp4");
  }
  if (ov.draft_policy.has_value() && !ov.draft_policy->empty() &&
      *ov.draft_policy != "auto" && *ov.draft_policy != "v1" &&
      *ov.draft_policy != "v2") {
    throw std::invalid_argument("--draft-policy must be auto, v1, or v2");
  }
  if (ov.prefill_workspace_mode.has_value() &&
      !is_valid_prefill_workspace_mode(*ov.prefill_workspace_mode)) {
    throw std::invalid_argument(
        "--prefill-workspace-mode must be performance, balanced, or memory");
  }
  if (ov.actkv_lrfu_decay.has_value() &&
      (!std::isfinite(*ov.actkv_lrfu_decay) || !(*ov.actkv_lrfu_decay > 0.0) ||
       *ov.actkv_lrfu_decay > 1.0 ||
       !(static_cast<float>(*ov.actkv_lrfu_decay) > 0.0F))) {
    throw std::invalid_argument("actkv_lrfu_decay must be finite and in (0, 1]");
  }
  if (ov.kvmem_disk_gb.has_value() &&
      (!std::isfinite(*ov.kvmem_disk_gb) ||
       (!is_auto_kvmem_gb(*ov.kvmem_disk_gb) && *ov.kvmem_disk_gb < 0.0))) {
    throw std::invalid_argument(
        "kvmem_disk_gb must be -1 (auto) or finite >= 0");
  }
  if (ov.kv_accel_mode.has_value() && kv_accel_uses_actkv(*ov.kv_accel_mode) &&
      ov.actkv_budget_tokens.has_value() && *ov.actkv_budget_tokens > 0U &&
      ov.actkv_reserve_tokens.has_value() &&
      *ov.actkv_reserve_tokens >= *ov.actkv_budget_tokens) {
    throw std::invalid_argument(
        "actkv_reserve_tokens must be strictly less than actkv_budget_tokens");
  }
  if (ov.rope_yarn_factor.has_value() &&
      (!std::isfinite(*ov.rope_yarn_factor) || *ov.rope_yarn_factor < 0.0)) {
    throw std::invalid_argument("rope_yarn_factor must be finite and >= 0");
  }
  if (ov.rope_scaling_mode.has_value() &&
      *ov.rope_scaling_mode == RopeScalingMode::static_yarn &&
      ov.rope_yarn_factor.has_value() && *ov.rope_yarn_factor > 0.0 &&
      !(*ov.rope_yarn_factor > 1.0)) {
    throw std::invalid_argument(
        "rope_yarn_factor must be > 1.0 when explicitly set for static_yarn "
        "(or 0 for auto)");
  }
  if (ov.rope_yarn_beta_fast.has_value() &&
      (!std::isfinite(*ov.rope_yarn_beta_fast) ||
       !(*ov.rope_yarn_beta_fast > 0.0))) {
    throw std::invalid_argument("rope_yarn_beta_fast must be finite and > 0");
  }
  if (ov.rope_yarn_beta_slow.has_value() &&
      (!std::isfinite(*ov.rope_yarn_beta_slow) ||
       !(*ov.rope_yarn_beta_slow > 0.0))) {
    throw std::invalid_argument("rope_yarn_beta_slow must be finite and > 0");
  }
  if (ov.rope_yarn_beta_fast.has_value() &&
      ov.rope_yarn_beta_slow.has_value() &&
      !(*ov.rope_yarn_beta_fast > *ov.rope_yarn_beta_slow)) {
    throw std::invalid_argument(
        "rope_yarn_beta_fast must be strictly greater than "
        "rope_yarn_beta_slow");
  }
  if (ov.rope_yarn_mscale.has_value() &&
      (!std::isfinite(*ov.rope_yarn_mscale) || *ov.rope_yarn_mscale < 0.0)) {
    throw std::invalid_argument("rope_yarn_mscale must be finite and >= 0");
  }
  if (ov.vision_max_pixels.has_value() &&
      (*ov.vision_max_pixels < 65536 || *ov.vision_max_pixels > 16777216)) {
    throw std::invalid_argument(
        "vision_max_pixels must be in [65536, 16777216]");
  }
}

void validate_model_config(const ModelServeConfig &model_cfg) {
  if (model_cfg.max_concurrency < 1 || model_cfg.max_concurrency > 8) {
    throw std::invalid_argument("--max-concurrency must be in [1, 8]");
  }
  if (model_cfg.max_context <= 0) {
    throw std::invalid_argument("--max-context must be positive");
  }
  if (model_cfg.ple_residency != "auto" &&
      model_cfg.ple_residency != "resident" &&
      model_cfg.ple_residency != "mmap")
    throw std::invalid_argument("ple_residency must be auto, resident or mmap");
  if (model_cfg.cached_states != "exact" && model_cfg.cached_states != "int8")
    throw std::invalid_argument("cached_states must be exact or int8");
  if (model_cfg.kv_dtype != "bf16" && model_cfg.kv_dtype != "affine4_g128" &&
      model_cfg.kv_dtype != "fp4") {
    throw std::invalid_argument(
        "--kv-dtype must be bf16, affine4_g128, or fp4");
  }
  if (!model_cfg.draft_policy.empty() && model_cfg.draft_policy != "auto" &&
      model_cfg.draft_policy != "v1" && model_cfg.draft_policy != "v2") {
    throw std::invalid_argument("--draft-policy must be auto, v1, or v2");
  }
  if (!is_valid_prefill_workspace_mode(model_cfg.prefill_workspace_mode)) {
    throw std::invalid_argument(
        "--prefill-workspace-mode must be performance, balanced, or memory");
  }
  if (model_cfg.lora_mode != "merge" && model_cfg.lora_mode != "bypass") {
    throw std::invalid_argument(
        "--lora-mode must be 'merge' or 'bypass', got: " +
        model_cfg.lora_mode);
  }
  if (model_cfg.prefix_cache_gb.has_value() &&
      (*model_cfg.prefix_cache_gb < 0.0 || *model_cfg.prefix_cache_gb > 128.0)) {
    throw std::invalid_argument("--prefix-cache-gb must be in [0, 128]");
  }
  if (model_cfg.prefix_cache_elastic_max_gb.has_value() &&
      !is_auto_kvmem_gb(*model_cfg.prefix_cache_elastic_max_gb) &&
      (*model_cfg.prefix_cache_elastic_max_gb < 0.0 ||
       *model_cfg.prefix_cache_elastic_max_gb > 256.0 ||
       !std::isfinite(*model_cfg.prefix_cache_elastic_max_gb))) {
    throw std::invalid_argument(
        "--prefix-cache-elastic-max-gb must be -1 (auto) or in [0, 256]");
  }
  if (model_cfg.vision_max_pixels.has_value() &&
      (*model_cfg.vision_max_pixels < 65536 ||
       *model_cfg.vision_max_pixels > 16777216)) {
    throw std::invalid_argument(
        "--vision-max-pixels must be in [65536, 16777216]");
  }
  if (model_cfg.memory_budget_gb.has_value() &&
      (*model_cfg.memory_budget_gb < 0.0 ||
       !std::isfinite(*model_cfg.memory_budget_gb))) {
    throw std::invalid_argument("memory_budget_gb must be non-negative");
  }
  if (model_cfg.max_output_tokens < 0) {
    throw std::invalid_argument("max_output_tokens must be non-negative");
  }
  static_cast<void>(parse_prompt_lookup_mode(model_cfg.prompt_lookup));
  for (const auto &[tier, budget] : model_cfg.thinking_effort_budgets) {
    if (budget < 0) {
      throw std::invalid_argument("thinking_effort_budgets." + tier +
                                  " must be non-negative");
    }
  }
  validate_kv_accel_fields(
      model_cfg.kv_accel_mode, model_cfg.actkv_budget_tokens,
      model_cfg.actkv_reserve_tokens, model_cfg.actkv_sink_pages,
      model_cfg.actkv_adaptive_budget, model_cfg.actkv_lrfu_decay,
      model_cfg.kvmem_disk_path, model_cfg.kvmem_disk_gb,
      model_cfg.kvmem_recall_top_pages);
  validate_rope_scaling_fields(
      model_cfg.rope_scaling_mode, model_cfg.rope_yarn_factor,
      model_cfg.rope_yarn_original_max_position_embeddings,
      model_cfg.rope_yarn_beta_fast, model_cfg.rope_yarn_beta_slow,
      model_cfg.rope_yarn_mscale);
}

ModelServeConfig default_model_from_serve_config(const ServeConfig &config,
                                                 bool apply_sidecar_override);

void validate_serve_config(const ServeConfig &config) {
  if (config.port < 0 || config.port > 65535) {
    throw std::invalid_argument("--port must be in [0, 65535]");
  }
  if (config.max_concurrency < 1 || config.max_concurrency > 8) {
    throw std::invalid_argument("--max-concurrency must be in [1, 8]");
  }
  if (config.max_context <= 0) {
    throw std::invalid_argument("--max-context must be positive");
  }
  if (config.ple_residency != "auto" && config.ple_residency != "resident" &&
      config.ple_residency != "mmap")
    throw std::invalid_argument("ple_residency must be auto, resident or mmap");
  if (config.cached_states != "exact" && config.cached_states != "int8")
    throw std::invalid_argument("cached_states must be exact or int8");
  if (config.kv_dtype != "bf16" && config.kv_dtype != "affine4_g128" &&
      config.kv_dtype != "fp4") {
    throw std::invalid_argument(
        "--kv-dtype must be bf16, affine4_g128, or fp4");
  }
  if (!config.draft_policy.empty() && config.draft_policy != "auto" &&
      config.draft_policy != "v1" && config.draft_policy != "v2") {
    throw std::invalid_argument("--draft-policy must be auto, v1, or v2");
  }
  if (config.lora_mode != "merge" && config.lora_mode != "bypass") {
    throw std::invalid_argument(
        "--lora-mode must be 'merge' or 'bypass', got: " + config.lora_mode);
  }
  if (config.prefix_cache_gb.has_value() &&
      (*config.prefix_cache_gb < 0.0 || *config.prefix_cache_gb > 128.0)) {
    throw std::invalid_argument("--prefix-cache-gb must be in [0, 128]");
  }
  if (config.prefix_cache_elastic_max_gb.has_value() &&
      !is_auto_kvmem_gb(*config.prefix_cache_elastic_max_gb) &&
      (*config.prefix_cache_elastic_max_gb < 0.0 ||
       *config.prefix_cache_elastic_max_gb > 256.0 ||
       !std::isfinite(*config.prefix_cache_elastic_max_gb))) {
    throw std::invalid_argument(
        "--prefix-cache-elastic-max-gb must be -1 (auto) or in [0, 256]");
  }
  if (config.vision_max_pixels.has_value() &&
      (*config.vision_max_pixels < 65536 ||
       *config.vision_max_pixels > 16777216)) {
    throw std::invalid_argument(
        "--vision-max-pixels must be in [65536, 16777216]");
  }
  if (config.memory_budget_gb.has_value() &&
      (*config.memory_budget_gb < 0.0 ||
       !std::isfinite(*config.memory_budget_gb))) {
    throw std::invalid_argument("--memory-budget-gb must be non-negative");
  }
  if (config.sse_keepalive_mode != "chunk" &&
      config.sse_keepalive_mode != "comment" &&
      config.sse_keepalive_mode != "off") {
    throw std::invalid_argument(
        "--sse-keepalive-mode must be chunk, comment, or off");
  }
  if (config.concurrent_priority != "prefill" &&
      config.concurrent_priority != "balanced" &&
      config.concurrent_priority != "decode") {
    throw std::invalid_argument(
        "--concurrent-priority must be prefill, balanced, or decode");
  }
  if (config.long_prompt_handling != "context" &&
      config.long_prompt_handling != "speed") {
    throw std::invalid_argument(
        "--long-prompt-handling must be context or speed");
  }
  if (!is_valid_prefill_workspace_mode(config.prefill_workspace_mode)) {
    throw std::invalid_argument(
        "--prefill-workspace-mode must be performance, balanced, or memory");
  }
  if (config.prefill_chunk_size.has_value() &&
      (*config.prefill_chunk_size < 64 || *config.prefill_chunk_size > 8192)) {
    throw std::invalid_argument("--prefill-chunk-size must be in [64, 8192]");
  }
  if (config.max_audio_upload_mb == 0) {
    throw std::invalid_argument("--max-audio-upload-mb must be positive");
  }
  if (config.engine_memory_budget_gb.has_value() &&
      (*config.engine_memory_budget_gb < 0.0 ||
       !std::isfinite(*config.engine_memory_budget_gb))) {
    throw std::invalid_argument("engine.memory_budget_gb must be non-negative");
  }
  if (config.max_output_tokens < 0) {
    throw std::invalid_argument("max_output_tokens must be non-negative");
  }
  if (!omlx::m5::parse_uma_guard_tier(config.memory_guard_tier).has_value()) {
    throw std::invalid_argument(
        "--memory-guard-tier must be safe, balanced, aggressive, or custom");
  }
  if (config.memory_guard_custom_ceiling_gb.has_value() &&
      (*config.memory_guard_custom_ceiling_gb <= 0.0 ||
       !std::isfinite(*config.memory_guard_custom_ceiling_gb))) {
    throw std::invalid_argument(
        "--memory-guard-custom-ceiling-gb must be positive");
  }
  static_cast<void>(parse_prompt_lookup_mode(config.prompt_lookup));
  for (const auto &[tier, budget] : config.thinking_effort_budgets) {
    if (budget < 0) {
      throw std::invalid_argument("thinking_effort_budgets." + tier +
                                  " must be non-negative");
    }
  }
  validate_kv_accel_fields(
      config.kv_accel_mode, config.actkv_budget_tokens,
      config.actkv_reserve_tokens, config.actkv_sink_pages,
      config.actkv_adaptive_budget, config.actkv_lrfu_decay,
      config.kvmem_disk_path, config.kvmem_disk_gb,
      config.kvmem_recall_top_pages);
  validate_rope_scaling_fields(
      config.rope_scaling_mode, config.rope_yarn_factor,
      config.rope_yarn_original_max_position_embeddings,
      config.rope_yarn_beta_fast, config.rope_yarn_beta_slow,
      config.rope_yarn_mscale);
  for (const auto &[id, ov] : config.sidecar_models) {
    (void)id;
    validate_sidecar_override(ov, "sidecar.models");
  }
  for (const auto &[id, ov] : config.model_overrides) {
    (void)id;
    validate_sidecar_override(ov, "models");
  }
  const std::string normalized_ssd_mode =
      parse_ssd_cache_mode_str(config.ssd_cache_mode, "ssd_cache_mode");
  for (const auto &v : config.ssd_cache_volumes) {
    if (v.path.empty()) {
      throw std::invalid_argument("ssd_cache_volumes[].path cannot be empty");
    }
    if (v.max_gb.has_value() &&
        (!std::isfinite(*v.max_gb) || *v.max_gb < 0.0)) {
      throw std::invalid_argument(
          "ssd_cache_volumes[].max_gb must be finite and >= 0");
    }
    if (normalized_ssd_mode == "manual" && v.enabled && !v.max_gb.has_value()) {
      throw std::invalid_argument(
          "ssd_cache_volumes[].max_gb is required for enabled volumes when "
          "ssd_cache_mode='manual'");
    }
  }
  const SsdCachePoolPlan pool_plan = resolve_ssd_cache_pool_plan(config);
  for (const auto &m : config.models) {
    validate_model_config(m);
    validate_model_kvmem_against_pool(m, pool_plan);
  }
  if (config.models.empty() && !config.model_dir.empty()) {
    const auto def_model = default_model_from_serve_config(config, true);
    validate_model_config(def_model);
    validate_model_kvmem_against_pool(def_model, pool_plan);
  }
}

const SidecarModelOverride *
find_override_in_map(const std::map<std::string, SidecarModelOverride> &table,
                     const ModelServeConfig &m) {
  if (table.empty()) {
    return nullptr;
  }
  if (!m.id.empty()) {
    if (const auto it = table.find(m.id); it != table.end()) {
      return &it->second;
    }
  }
  if (!m.model_dir.empty()) {
    const std::string derived =
        derive_model_id_from_dir(expand_user_path(m.model_dir));
    if (const auto it = table.find(derived); it != table.end()) {
      return &it->second;
    }
  }
  return nullptr;
}

void apply_model_override(ModelServeConfig &m, const ServeConfig &config,
                          const SidecarModelOverride *ov, bool respect_cli_overrides) {
  if (ov->artifact.has_value() &&
      !(respect_cli_overrides && config.cli_artifact_override)) {
    m.artifact = *ov->artifact;
  }
  if (ov->draft_dir.has_value() &&
      !(respect_cli_overrides && config.cli_draft_dir_override)) {
    m.draft_dir = *ov->draft_dir;
  }
  if (ov->draft_policy.has_value() &&
      !(respect_cli_overrides && config.cli_draft_policy_override)) {
    m.draft_policy = ov->draft_policy->empty() ? "auto" : *ov->draft_policy;
  }
  if (ov->draft_dir_v1.has_value() &&
      !(respect_cli_overrides && config.cli_draft_dir_v1_override)) {
    m.draft_dir_v1 = *ov->draft_dir_v1;
  }
  if (ov->draft_dir_v2.has_value() &&
      !(respect_cli_overrides && config.cli_draft_dir_v2_override)) {
    m.draft_dir_v2 = *ov->draft_dir_v2;
  }
  if (ov->draft_artifact.has_value() &&
      !(respect_cli_overrides && config.cli_draft_artifact_override)) {
    m.draft_artifact = *ov->draft_artifact;
  }
  if (ov->mtp_artifact.has_value() &&
      !(respect_cli_overrides && config.cli_mtp_artifact_override)) {
    m.mtp_artifact = *ov->mtp_artifact;
  }
  if (ov->engram_artifact.has_value() &&
      !(respect_cli_overrides && config.cli_engram_artifact_override)) {
    m.engram_artifact = *ov->engram_artifact;
  }
  if (ov->kernel_dir.has_value() &&
      !(respect_cli_overrides && config.cli_kernel_dir_override)) {
    m.kernel_dir = *ov->kernel_dir;
  }
  if (ov->lora_adapter.has_value() &&
      !(respect_cli_overrides && config.cli_lora_adapter_override)) {
    m.lora_adapter = *ov->lora_adapter;
  }
  if (ov->lora_mode.has_value() &&
      !(respect_cli_overrides && config.cli_lora_mode_override)) {
    m.lora_mode = *ov->lora_mode;
  }
  if (ov->max_concurrency.has_value() &&
      !(respect_cli_overrides && config.cli_max_concurrency_override)) {
    m.max_concurrency = *ov->max_concurrency;
  }
  if (ov->max_context.has_value() &&
      !(respect_cli_overrides && config.cli_max_context_override)) {
    m.max_context = *ov->max_context;
  }
  if (ov->ple_residency &&
      !(respect_cli_overrides && config.cli_ple_residency_override))
    m.ple_residency = *ov->ple_residency;
  if (ov->cached_states &&
      !(respect_cli_overrides && config.cli_cached_states_override))
    m.cached_states = *ov->cached_states;
  if (ov->kv_dtype.has_value() &&
      !(respect_cli_overrides && config.cli_kv_dtype_override)) {
    m.kv_dtype = *ov->kv_dtype;
  }
  if (ov->prefill_engine.has_value()) {
    m.prefill_engine = *ov->prefill_engine;
  }
  if (ov->prefill_linear_mode.has_value() &&
      !(respect_cli_overrides && config.cli_prefill_linear_mode_override)) {
    m.prefill_linear_mode = *ov->prefill_linear_mode;
  }
  if (ov->prefill_attention_mode.has_value() &&
      !(respect_cli_overrides && config.cli_prefill_attention_mode_override)) {
    m.prefill_attention_mode = *ov->prefill_attention_mode;
  }
  if (ov->prefill_sparse_minference.has_value() &&
      !(respect_cli_overrides &&
        config.cli_prefill_sparse_minference_override)) {
    m.prefill_sparse_minference = *ov->prefill_sparse_minference;
  }
  if (ov->prefill_cache_blend.has_value() &&
      !(respect_cli_overrides && config.cli_prefill_cache_blend_override)) {
    m.prefill_cache_blend = *ov->prefill_cache_blend;
  }
  const bool cli_ane_locked =
      respect_cli_overrides && (config.cli_prefill_ane_mode_override ||
                                config.cli_prefill_ane_offload_override);
  if (!cli_ane_locked) {
    if (ov->prefill_ane_mode.has_value()) {
      m.prefill_ane_mode = *ov->prefill_ane_mode;
      m.prefill_ane_mode_explicit = true;
      m.prefill_ane_offload = (m.prefill_ane_mode != PrefillAneMode::Off);
      m.prefill_ane_offload_explicit = true;
    } else if (ov->prefill_ane_offload.has_value()) {
      m.prefill_ane_offload = *ov->prefill_ane_offload;
      m.prefill_ane_offload_explicit = true;
      m.prefill_ane_mode =
          m.prefill_ane_offload ? PrefillAneMode::Auto : PrefillAneMode::Off;
      m.prefill_ane_mode_explicit = false;
    } else if (ov->prefill_engine.has_value() &&
               *ov->prefill_engine == "nax_ane") {
      m.prefill_ane_mode = PrefillAneMode::Auto;
      m.prefill_ane_offload = true;
    }
  }
  if (ov->prefill_workspace_mode.has_value() &&
      !(respect_cli_overrides && config.cli_prefill_workspace_mode_override)) {
    m.prefill_workspace_mode = *ov->prefill_workspace_mode;
  }
  if (ov->spec_search.has_value()) {
    m.spec_search = *ov->spec_search;
  }
  if (ov->sampling_contract.has_value() &&
      !(respect_cli_overrides && config.cli_sampling_contract_override)) {
    m.sampling_contract = *ov->sampling_contract;
  }
  if (ov->rolling_prefix_cache.has_value() &&
      !(respect_cli_overrides && config.cli_rolling_prefix_cache_override)) {
    m.rolling_prefix_cache = *ov->rolling_prefix_cache;
  }
  if (ov->prefix_cache_gb.has_value()) {
    m.prefix_cache_gb = *ov->prefix_cache_gb;
    m.prefix_cache_gb_explicit = true;
  }
  if (ov->prefix_cache_elastic_max_gb.has_value()) {
    m.prefix_cache_elastic_max_gb = *ov->prefix_cache_elastic_max_gb;
    m.prefix_cache_elastic_max_gb_explicit = true;
  }
  if (ov->vision_max_pixels.has_value() &&
      !(respect_cli_overrides && config.cli_vision_max_pixels_override)) {
    m.vision_max_pixels = *ov->vision_max_pixels;
    m.vision_max_pixels_explicit = true;
  }
  if (ov->batch_mode.has_value()) {
    m.batch_mode = *ov->batch_mode;
  }
  if (ov->memory_budget_gb.has_value()) {
    m.memory_budget_gb = *ov->memory_budget_gb;
    m.memory_budget_bytes = 0;
  }
  if (ov->memory_budget_bytes.has_value()) {
    m.memory_budget_bytes = *ov->memory_budget_bytes;
  }
  if (ov->spec_backend.has_value() &&
      !(respect_cli_overrides && config.cli_spec_backend_override)) {
    m.spec_backend = *ov->spec_backend;
    m.spec_backend_auto = ov->spec_backend_auto.value_or(false);
    if (!m.spec_backend_auto) {
      if (m.spec_backend == SpeculativeBackend::none) {
        if (!ov->draft_tokens.has_value()) {
          m.draft_tokens = 0;
        }
        if (!ov->draft_dir.has_value()) {
          m.draft_dir.clear();
        }
        if (!ov->draft_dir_v1.has_value()) {
          m.draft_dir_v1.clear();
        }
        if (!ov->draft_dir_v2.has_value()) {
          m.draft_dir_v2.clear();
        }
        if (!ov->draft_artifact.has_value()) {
          m.draft_artifact.clear();
        }
        if (!ov->mtp_artifact.has_value()) {
          m.mtp_artifact.clear();
        }
      } else if (m.spec_backend == SpeculativeBackend::mtp) {
        if (!ov->draft_dir.has_value()) {
          m.draft_dir.clear();
        }
        if (!ov->draft_dir_v1.has_value()) {
          m.draft_dir_v1.clear();
        }
        if (!ov->draft_dir_v2.has_value()) {
          m.draft_dir_v2.clear();
        }
        if (!ov->draft_artifact.has_value()) {
          m.draft_artifact.clear();
        }
        if (!ov->draft_tokens.has_value() &&
            m.draft_tokens > static_cast<int>(kMaxMtpDraftTokens)) {
          m.draft_tokens = 0;
        }
      }
    }
  }
  if (ov->draft_tokens.has_value() &&
      !(respect_cli_overrides && config.cli_draft_tokens_override)) {
    m.draft_tokens = *ov->draft_tokens;
  }
  if (ov->kv_accel_mode.has_value() &&
      !(respect_cli_overrides && config.cli_kv_accel_mode_override)) {
    m.kv_accel_mode = *ov->kv_accel_mode;
    m.kv_accel_mode_explicit = true;
  }
  if (ov->actkv_budget_tokens.has_value() &&
      !(respect_cli_overrides && config.cli_actkv_budget_tokens_override)) {
    m.actkv_budget_tokens = *ov->actkv_budget_tokens;
    m.actkv_budget_tokens_explicit = true;
  }
  if (ov->actkv_reserve_tokens.has_value() &&
      !(respect_cli_overrides && config.cli_actkv_reserve_tokens_override)) {
    m.actkv_reserve_tokens = *ov->actkv_reserve_tokens;
    m.actkv_reserve_tokens_explicit = true;
  }
  if (ov->actkv_sink_pages.has_value() &&
      !(respect_cli_overrides && config.cli_actkv_sink_pages_override)) {
    m.actkv_sink_pages = *ov->actkv_sink_pages;
    m.actkv_sink_pages_explicit = true;
  }
  if (ov->actkv_adaptive_budget.has_value() &&
      !(respect_cli_overrides && config.cli_actkv_adaptive_budget_override)) {
    m.actkv_adaptive_budget = *ov->actkv_adaptive_budget;
    m.actkv_adaptive_budget_explicit = true;
  }
  if (ov->actkv_lrfu_decay.has_value() &&
      !(respect_cli_overrides && config.cli_actkv_lrfu_decay_override)) {
    m.actkv_lrfu_decay = *ov->actkv_lrfu_decay;
    m.actkv_lrfu_decay_explicit = true;
  }
  if (ov->kvmem_disk_path.has_value() &&
      !(respect_cli_overrides && config.cli_kvmem_disk_path_override)) {
    m.kvmem_disk_path = *ov->kvmem_disk_path;
    m.kvmem_disk_path_explicit = true;
  }
  if (ov->kvmem_disk_gb.has_value() &&
      !(respect_cli_overrides && config.cli_kvmem_disk_gb_override)) {
    m.kvmem_disk_gb = *ov->kvmem_disk_gb;
    m.kvmem_disk_gb_explicit = true;
  }
  if (ov->kvmem_recall_top_pages.has_value() &&
      !(respect_cli_overrides && config.cli_kvmem_recall_top_pages_override)) {
    m.kvmem_recall_top_pages = *ov->kvmem_recall_top_pages;
    m.kvmem_recall_top_pages_explicit = true;
  }
  if (ov->rope_scaling_mode.has_value() &&
      !(respect_cli_overrides && config.cli_rope_scaling_mode_override)) {
    m.rope_scaling_mode = *ov->rope_scaling_mode;
    m.rope_scaling_mode_explicit = true;
  }
  if (ov->rope_yarn_factor.has_value() &&
      !(respect_cli_overrides && config.cli_rope_yarn_factor_override)) {
    m.rope_yarn_factor = *ov->rope_yarn_factor;
    m.rope_yarn_factor_explicit = true;
  }
  if (ov->rope_yarn_original_max_position_embeddings.has_value() &&
      !(respect_cli_overrides &&
        config.cli_rope_yarn_original_max_position_embeddings_override)) {
    m.rope_yarn_original_max_position_embeddings =
        *ov->rope_yarn_original_max_position_embeddings;
    m.rope_yarn_original_max_position_embeddings_explicit = true;
  }
  if (ov->rope_yarn_beta_fast.has_value() &&
      !(respect_cli_overrides && config.cli_rope_yarn_beta_fast_override)) {
    m.rope_yarn_beta_fast = *ov->rope_yarn_beta_fast;
    m.rope_yarn_beta_fast_explicit = true;
  }
  if (ov->rope_yarn_beta_slow.has_value() &&
      !(respect_cli_overrides && config.cli_rope_yarn_beta_slow_override)) {
    m.rope_yarn_beta_slow = *ov->rope_yarn_beta_slow;
    m.rope_yarn_beta_slow_explicit = true;
  }
  if (ov->rope_yarn_mscale.has_value() &&
      !(respect_cli_overrides && config.cli_rope_yarn_mscale_override)) {
    m.rope_yarn_mscale = *ov->rope_yarn_mscale;
    m.rope_yarn_mscale_explicit = true;
  }
  if (ov->prefix_cache_nvme_spill.has_value()) {
    m.prefix_cache_nvme_spill = *ov->prefix_cache_nvme_spill;
    m.prefix_cache_nvme_spill_explicit = true;
  }
  if (ov->prefix_cache_persist_on_shutdown.has_value()) {
    m.prefix_cache_persist_on_shutdown = *ov->prefix_cache_persist_on_shutdown;
    m.prefix_cache_persist_on_shutdown_explicit = true;
  }
  if (ov->prompt_lookup.has_value()) {
    m.prompt_lookup = *ov->prompt_lookup;
  }
  if (ov->max_output_tokens.has_value()) {
    m.max_output_tokens = *ov->max_output_tokens;
  }
  if (ov->pinned.has_value()) {
    m.pinned = *ov->pinned;
  }
}

void apply_sidecar_model_override(ModelServeConfig &m,
                                  const ServeConfig &config,
                                  bool respect_cli_overrides) {
  if (const SidecarModelOverride *ov =
          find_override_in_map(config.sidecar_models, m);
      ov != nullptr) {
    apply_model_override(m, config, ov, respect_cli_overrides);
  }
  if (const SidecarModelOverride *ov =
          find_override_in_map(config.model_overrides, m);
      ov != nullptr) {
    apply_model_override(m, config, ov, respect_cli_overrides);
  }
}

ModelServeConfig default_model_from_serve_config(const ServeConfig &config,
                                                 bool apply_sidecar_override = true) {
  ModelServeConfig m;
  m.id = config.model_id;
  m.model_dir = config.model_dir;
  m.provider = config.provider;
  m.artifact = config.artifact;
  m.draft_dir = config.draft_dir;
  m.draft_policy = config.draft_policy.empty() ? "auto" : config.draft_policy;
  m.draft_dir_v1 = config.draft_dir_v1;
  m.draft_dir_v2 = config.draft_dir_v2;
  m.draft_artifact = config.draft_artifact;
  m.mtp_artifact = config.mtp_artifact;
  m.engram_artifact = config.engram_artifact;
  m.kernel_dir = config.kernel_dir;
  m.chat_template = config.chat_template;
  m.lora_adapter = config.lora_adapter;
  m.lora_mode = config.lora_mode;
  m.max_concurrency = config.max_concurrency;
  m.max_context = config.max_context;
  m.kv_dtype = config.kv_dtype;
  m.ple_residency = config.ple_residency;
  m.cached_states = config.cached_states;
  m.prefill_engine = config.prefill_engine;
  m.prefill_linear_mode = config.prefill_linear_mode;
  m.prefill_attention_mode = config.prefill_attention_mode;
  m.prefill_sparse_minference = config.prefill_sparse_minference;
  m.prefill_cache_blend = config.prefill_cache_blend;
  m.prefill_ane_mode = config.prefill_ane_mode;
  m.prefill_ane_mode_explicit = config.prefill_ane_mode_explicit;
  m.prefill_ane_offload = config.prefill_ane_offload;
  m.prefill_ane_offload_explicit = config.prefill_ane_offload_explicit;
  m.spec_search = config.spec_search;
  m.sampling_contract = config.sampling_contract;
  m.rolling_prefix_cache = config.rolling_prefix_cache;
  m.prefix_cache_gb = config.prefix_cache_gb;
  m.prefix_cache_elastic_max_gb = config.prefix_cache_elastic_max_gb;
  m.vision_max_pixels = config.vision_max_pixels;
  m.vision_max_pixels_explicit = config.vision_max_pixels_explicit;
  m.batch_mode = config.batch_mode;
  m.memory_budget_gb = config.engine_memory_budget_gb;
  m.memory_budget_bytes = config.memory_budget_bytes;
  m.chunked_prefill = config.chunked_prefill;
  m.prefill_chunk_size = config.prefill_chunk_size;
  m.concurrent_priority = config.concurrent_priority;
  m.long_prompt_handling = config.long_prompt_handling;
  m.prefill_workspace_mode = config.prefill_workspace_mode;
  m.initial_cache_blocks = config.initial_cache_blocks;
  m.spec_backend = config.spec_backend;
  m.spec_backend_auto = config.spec_backend_auto;
  m.draft_tokens = config.draft_tokens;
  m.kv_accel_mode = config.kv_accel_mode;
  m.actkv_budget_tokens = config.actkv_budget_tokens;
  m.actkv_reserve_tokens = config.actkv_reserve_tokens;
  m.actkv_sink_pages = config.actkv_sink_pages;
  m.actkv_adaptive_budget = config.actkv_adaptive_budget;
  m.actkv_lrfu_decay = config.actkv_lrfu_decay;
  m.kvmem_disk_path = config.kvmem_disk_path;
  m.kvmem_disk_gb = config.kvmem_disk_gb;
  m.kvmem_recall_top_pages = config.kvmem_recall_top_pages;
  m.rope_scaling_mode = config.rope_scaling_mode;
  m.rope_yarn_factor = config.rope_yarn_factor;
  m.rope_yarn_original_max_position_embeddings =
      config.rope_yarn_original_max_position_embeddings;
  m.rope_yarn_beta_fast = config.rope_yarn_beta_fast;
  m.rope_yarn_beta_slow = config.rope_yarn_beta_slow;
  m.rope_yarn_mscale = config.rope_yarn_mscale;
  m.prefix_cache_nvme_spill = config.prefix_cache_nvme_spill;
  m.prefix_cache_persist_on_shutdown = config.prefix_cache_persist_on_shutdown;
  m.prompt_lookup = config.prompt_lookup;
  m.max_output_tokens = config.max_output_tokens;
  m.thinking_effort_budgets = config.thinking_effort_budgets;
  if (apply_sidecar_override) {
    apply_sidecar_model_override(m, config, /*respect_cli_overrides=*/true);
  }
  return m;
}

void expand_model_paths(ModelServeConfig &m) {
  m.model_dir = expand_user_path(m.model_dir);
  m.artifact = expand_user_path(m.artifact);
  m.draft_dir = expand_user_path(m.draft_dir);
  m.draft_dir_v1 = expand_user_path(m.draft_dir_v1);
  m.draft_dir_v2 = expand_user_path(m.draft_dir_v2);
  m.draft_artifact = expand_user_path(m.draft_artifact);
  m.mtp_artifact = expand_user_path(m.mtp_artifact);
  m.engram_artifact = expand_user_path(m.engram_artifact);
  m.kernel_dir = expand_user_path(m.kernel_dir);
  m.chat_template = expand_user_path(m.chat_template);
  m.lora_adapter = expand_user_path(m.lora_adapter);
  m.kvmem_disk_path = expand_user_path(m.kvmem_disk_path);
}

void expand_sidecar_override_paths(SidecarModelOverride &ov) {
  if (ov.artifact.has_value()) {
    ov.artifact = expand_user_path(*ov.artifact);
  }
  if (ov.draft_dir.has_value()) {
    ov.draft_dir = expand_user_path(*ov.draft_dir);
  }
  if (ov.draft_dir_v1.has_value()) {
    ov.draft_dir_v1 = expand_user_path(*ov.draft_dir_v1);
  }
  if (ov.draft_dir_v2.has_value()) {
    ov.draft_dir_v2 = expand_user_path(*ov.draft_dir_v2);
  }
  if (ov.draft_artifact.has_value()) {
    ov.draft_artifact = expand_user_path(*ov.draft_artifact);
  }
  if (ov.mtp_artifact.has_value()) {
    ov.mtp_artifact = expand_user_path(*ov.mtp_artifact);
  }
  if (ov.engram_artifact.has_value()) {
    ov.engram_artifact = expand_user_path(*ov.engram_artifact);
  }
  if (ov.kernel_dir.has_value()) {
    ov.kernel_dir = expand_user_path(*ov.kernel_dir);
  }
  if (ov.lora_adapter.has_value()) {
    ov.lora_adapter = expand_user_path(*ov.lora_adapter);
  }
  if (ov.kvmem_disk_path.has_value()) {
    ov.kvmem_disk_path = expand_user_path(*ov.kvmem_disk_path);
  }
}

void expand_serve_config_paths(ServeConfig &config) {
  config.config_path = expand_user_path(config.config_path);
  for (auto &dir : config.providers_dirs) {
    dir = expand_user_path(dir);
  }
  config.model_dir = expand_user_path(config.model_dir);
  config.artifact = expand_user_path(config.artifact);
  config.draft_dir = expand_user_path(config.draft_dir);
  config.draft_dir_v1 = expand_user_path(config.draft_dir_v1);
  config.draft_dir_v2 = expand_user_path(config.draft_dir_v2);
  config.draft_artifact = expand_user_path(config.draft_artifact);
  config.mtp_artifact = expand_user_path(config.mtp_artifact);
  config.engram_artifact = expand_user_path(config.engram_artifact);
  config.kernel_dir = expand_user_path(config.kernel_dir);
  config.chat_template = expand_user_path(config.chat_template);
  config.lora_adapter = expand_user_path(config.lora_adapter);
  config.kvmem_disk_path = expand_user_path(config.kvmem_disk_path);
  for (auto &[_, ov] : config.sidecar_models) {
    expand_sidecar_override_paths(ov);
  }
  for (auto &[_, ov] : config.model_overrides) {
    expand_sidecar_override_paths(ov);
  }
  for (auto &m : config.models) {
    expand_model_paths(m);
  }
  for (auto &v : config.ssd_cache_volumes) {
    v.path = expand_user_path(v.path);
  }
}

bool is_companion_sidecar_filename(std::string_view fname) {
  std::string lower;
  lower.reserve(fname.size());
  for (unsigned char ch : fname) {
    lower.push_back(static_cast<char>(std::tolower(ch)));
  }
  return lower == "mtp.miv" || lower == "mtp.omlxm5" ||
         lower == "engram.miv" || lower == "engram.omlxm5" ||
         lower.starts_with("mtp_") || lower.starts_with("mtp-") ||
         lower.starts_with("engram_") || lower.starts_with("engram-");
}

std::optional<std::filesystem::path>
find_preferred_companion_engram(const std::filesystem::path &model_dir) {
  std::error_code ec;
  if (!std::filesystem::is_directory(model_dir, ec)) {
    return std::nullopt;
  }
  static constexpr std::array<const char *, 14> kPreferredNames = {
      "engram.miv",     "engram.omlxm5",
      "engram_q6.miv",  "engram-q6.miv",  "engram_q6.omlxm5",  "engram-q6.omlxm5",
      "engram_fp8.miv", "engram-fp8.miv", "engram_fp8.omlxm5", "engram-fp8.omlxm5",
      "engram_q4.miv",  "engram-q4.miv",  "engram_q4.omlxm5",  "engram-q4.omlxm5",
  };
  for (const char *name : kPreferredNames) {
    const auto cand = model_dir / name;
    if (std::filesystem::is_regular_file(cand, ec)) {
      return cand;
    }
  }
  std::vector<std::filesystem::path> extra;
  for (const auto &entry : std::filesystem::directory_iterator(model_dir, ec)) {
    if (!entry.is_regular_file(ec)) {
      continue;
    }
    const auto ext = entry.path().extension().string();
    if (ext != ".miv" && ext != ".omlxm5") {
      continue;
    }
    const auto fname = entry.path().filename().string();
    if (fname.starts_with("engram_") || fname.starts_with("engram-")) {
      extra.push_back(entry.path());
    }
  }
  if (!extra.empty()) {
    std::sort(extra.begin(), extra.end());
    return extra.front();
  }
  return std::nullopt;
}

std::optional<std::filesystem::path>
find_omlxm5_in_dir(const std::filesystem::path &dir) {
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) {
    return std::nullopt;
  }
  for (const char *preferred :
       {"model.miv", "draft.miv", "model.omlxm5", "draft.omlxm5"}) {
    const auto cand = dir / preferred;
    if (std::filesystem::is_regular_file(cand, ec)) {
      return cand;
    }
  }
  for (const char *ext : {".miv", ".omlxm5"}) {
    std::vector<std::filesystem::path> matches;
    for (const auto &entry : std::filesystem::directory_iterator(dir, ec)) {
      if (!entry.is_regular_file(ec) || entry.path().extension() != ext) {
        continue;
      }
      const auto fname = entry.path().filename().string();
      if (!fname.empty() && fname.front() == '.') {
        continue;
      }
      if (is_companion_sidecar_filename(fname)) {
        continue;
      }
      matches.push_back(entry.path());
    }
    if (!matches.empty()) {
      std::sort(matches.begin(), matches.end());
      return matches.front();
    }
  }
  return std::nullopt;
}

std::filesystem::path
resolve_draft_config_dir(const std::filesystem::path &base_dir) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(base_dir / "config.json", ec)) {
    return base_dir;
  }
  const auto source_dir = base_dir / "source";
  if (std::filesystem::is_regular_file(source_dir / "config.json", ec)) {
    return source_dir;
  }
  return base_dir;
}

bool draft_config_json_has_is_causal(const std::filesystem::path &config_path,
                                     bool expected) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(config_path, ec)) {
    return false;
  }
  std::ifstream in(config_path, std::ios::in | std::ios::binary);
  if (!in.is_open()) {
    return false;
  }
  const auto doc = nlohmann::json::parse(in, nullptr, false);
  return doc.is_object() && doc.contains("is_causal") &&
         doc.at("is_causal").is_boolean() &&
         doc.at("is_causal").get<bool>() == expected;
}

// [MODEL:Qwen4-35B-A3B] Workload-selective dual discovery: v1 (code/no-think/T=0/B>=2), v2 (thinking).
// Strictly gated on `config.is_qwen4_exp && hidden_size == 2048 && num_experts == 256`.
std::pair<std::optional<std::filesystem::path>,
          std::optional<std::filesystem::path>>
find_qwen4_35b_a3b_dual_dflash2_dirs(
    const std::filesystem::path &raw_model_dir) {
  if (raw_model_dir.empty()) {
    return {std::nullopt, std::nullopt};
  }
  std::error_code ec;
  std::filesystem::path norm_dir = raw_model_dir.lexically_normal();
  if (norm_dir.filename().empty() && norm_dir.has_parent_path()) {
    norm_dir = norm_dir.parent_path();
  }
  const auto cfg_path = norm_dir / "config.json";
  if (!std::filesystem::is_regular_file(cfg_path, ec)) {
    return {std::nullopt, std::nullopt};
  }
  try {
    const auto config = load_qwen_model_config(cfg_path);
    const bool is_35b = config.is_qwen4_exp && config.hidden_size == 2048 &&
                        config.num_experts == 256;
    if (!is_35b) {
      return {std::nullopt, std::nullopt};
    }
  } catch (...) {
    return {std::nullopt, std::nullopt};
  }
  const auto parent = norm_dir.parent_path();
  if (parent.empty()) {
    return {std::nullopt, std::nullopt};
  }
  const std::string base_name = norm_dir.filename().string();
  const auto same_canonical_path = [&](const std::filesystem::path &a,
                                       const std::filesystem::path &b) {
    if (a.empty() || b.empty()) return false;
    std::error_code ce;
    const auto ca = std::filesystem::weakly_canonical(a, ce);
    const auto cb = std::filesystem::weakly_canonical(b, ce);
    return !ca.empty() && ca == cb;
  };
  std::optional<std::filesystem::path> found_v2;
  std::optional<std::filesystem::path> found_v1;
  const std::array<std::filesystem::path, 5> q8_v2_candidates = {
      parent / (base_name + "-DFlash2-Q8-v2"),
      parent / "Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2",
      parent / "Qwen4-35B-A3B-DFlash2-Q8-v2",
      parent / "Qwen4-35B-A3B-MIVFP4e-DFlash2-ThinkDistill-Q8",
      parent / "Qwen4-35B-A3B-DFlash2-ThinkDistill-Q8",
  };
  for (const auto &cand : q8_v2_candidates) {
    if (!std::filesystem::is_directory(cand, ec) ||
        !find_omlxm5_in_dir(cand).has_value()) {
      continue;
    }
    const auto cfg_dir = resolve_draft_config_dir(cand);
    if (draft_config_json_has_is_causal(cfg_dir / "config.json", true)) {
      found_v2 = cand;
      break;
    }
  }
  if (!found_v2.has_value()) {
    const std::array<std::filesystem::path, 5> bf16_v2_candidates = {
        parent / (base_name + "-DFlash2-v2"),
        parent / "Qwen4-35B-A3B-MIVFP4e-DFlash2-v2",
        parent / "Qwen4-35B-A3B-DFlash2-v2",
        parent / "Qwen4-35B-A3B-MIVFP4e-DFlash2-ThinkDistill",
        parent / "Qwen4-35B-A3B-DFlash2-ThinkDistill",
    };
    for (const auto &cand : bf16_v2_candidates) {
      if (!std::filesystem::is_directory(cand, ec) ||
          !find_omlxm5_in_dir(cand).has_value()) {
        continue;
      }
      const auto cfg_dir = resolve_draft_config_dir(cand);
      if (std::filesystem::is_regular_file(cfg_dir / "config.json", ec)) {
        found_v2 = cand;
        break;
      }
    }
  }
  const std::array<std::filesystem::path, 6> q8_v1_candidates = {
      parent / (base_name + "-DFlash2-Q8-v1"),
      parent / "Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1",
      parent / "Qwen4-35B-A3B-DFlash2-Q8-v1",
      parent / (base_name + "-DFlash2-Q8"),
      parent / "Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8",
      parent / "Qwen4-35B-A3B-DFlash2-Q8",
  };
  for (const auto &cand : q8_v1_candidates) {
    if (!std::filesystem::is_directory(cand, ec) ||
        !find_omlxm5_in_dir(cand).has_value()) {
      continue;
    }
    if (found_v2.has_value() && same_canonical_path(cand, *found_v2)) {
      continue;
    }
    const auto cfg_dir = resolve_draft_config_dir(cand);
    if (draft_config_json_has_is_causal(cfg_dir / "config.json", true)) {
      found_v1 = cand;
      break;
    }
  }
  if (!found_v1.has_value()) {
    const std::array<std::filesystem::path, 6> bf16_v1_candidates = {
        parent / (base_name + "-DFlash2-v1"),
        parent / "Qwen4-35B-A3B-MIVFP4e-DFlash2-v1",
        parent / "Qwen4-35B-A3B-DFlash2-v1",
        parent / (base_name + "-DFlash2"),
        parent / "Qwen4-35B-A3B-MIVFP4e-DFlash2",
        parent / "Qwen4-35B-A3B-DFlash2",
    };
    for (const auto &cand : bf16_v1_candidates) {
      if (!std::filesystem::is_directory(cand, ec) ||
          !find_omlxm5_in_dir(cand).has_value()) {
        continue;
      }
      if (found_v2.has_value() && same_canonical_path(cand, *found_v2)) {
        continue;
      }
      const auto cfg_dir = resolve_draft_config_dir(cand);
      if (std::filesystem::is_regular_file(cfg_dir / "config.json", ec)) {
        found_v1 = cand;
        break;
      }
    }
  }
  return {found_v1, found_v2};
}

// Prefer sibling fused DFlash2 companion with smooth fallback to BF16
// when `--draft-dir` is not explicitly set:
// - [MODEL:Qwen4-35B-A3B] (h==2048, E==256) requires `"is_causal": true` (Q8 -> BF16).
// - [MODEL:Qwen3.8-Flash-Next] (h==2560, E==512, incoai upstream) requires `"is_causal": false` (Q8 -> BF16).
// - [MODEL:Qwen3.8-27B] (!is_qwen4_exp, E==0, H==5120, L==64, F==17408, z-lab upstream) requires `"is_causal": false` (MIVFP4 -> Q8 -> BF16).
// - [MODEL:Muse-Glimmer-1.5-30B] (is_muse_glimmer, H==6656, L==52, F==19968, hd==128) requires `"is_causal": false` (MIVFP4 -> Q8 -> BF16).
std::optional<std::filesystem::path>
find_default_qwen4_35b_a3b_dflash2_dir(
    const std::filesystem::path &raw_model_dir) {
  if (raw_model_dir.empty()) {
    return std::nullopt;
  }
  std::error_code ec;
  std::filesystem::path norm_dir = raw_model_dir.lexically_normal();
  if (norm_dir.filename().empty() && norm_dir.has_parent_path()) {
    norm_dir = norm_dir.parent_path();
  }
  const auto cfg_path = norm_dir / "config.json";
  if (!std::filesystem::is_regular_file(cfg_path, ec)) {
    return std::nullopt;
  }
  bool is_35b = false;
  bool is_flash_next = false;
  bool is_27b_dense = false;
  bool is_muse_15_30b = false;
  try {
    const auto config = load_qwen_model_config(cfg_path);
    const auto h = config.hidden_size;
    is_35b = config.is_qwen4_exp && h == 2048 && config.num_experts == 256;
    is_flash_next = config.is_qwen4_exp && h == 2560 && config.num_experts == 512;
    const char *dis_27b = std::getenv("OMLX_M5_DISABLE_Q27B_AUTO_DFLASH");
    const bool q27b_auto_disabled =
        dis_27b != nullptr && dis_27b[0] != '\0' && std::string_view(dis_27b) != "0";
    is_27b_dense = !q27b_auto_disabled && !config.is_qwen4_exp &&
                   config.num_experts == 0 && h == 5120 &&
                   config.num_hidden_layers == 64 &&
                   config.intermediate_size == 17408;
    is_muse_15_30b = config.is_muse_glimmer_15_30b();
    if (!is_35b && !is_flash_next && !is_27b_dense && !is_muse_15_30b) {
      return std::nullopt;
    }
  } catch (...) {
    return std::nullopt;
  }
  const auto parent = norm_dir.parent_path();
  if (parent.empty()) {
    return std::nullopt;
  }
  const std::string base_name = norm_dir.filename().string();
  if (is_35b) {
    const auto [found_v1, found_v2] =
        find_qwen4_35b_a3b_dual_dflash2_dirs(raw_model_dir);
    return found_v1.has_value() ? found_v1 : found_v2;
  }

  if (is_muse_15_30b) {
    // [MODEL:Muse-Glimmer-1.5-30B] Companion DFlash2DraftModel (b=16) uses `"is_causal": false`.
    // Prefer MIVFP4 -> Q8 -> BF16.
    const std::array<std::filesystem::path, 3> muse_mivfp4_candidates = {
        parent / (base_name + "-DFlash2-MIVFP4"),
        parent / "Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-MIVFP4",
        parent / "Muse-Glimmer-1.5-30B-DFlash2-MIVFP4",
    };
    for (const auto &cand : muse_mivfp4_candidates) {
      if (!std::filesystem::is_directory(cand, ec) ||
          !find_omlxm5_in_dir(cand).has_value()) {
        continue;
      }
      const auto cfg_dir = resolve_draft_config_dir(cand);
      if (draft_config_json_has_is_causal(cfg_dir / "config.json", false)) {
        return cand;
      }
    }
    const std::array<std::filesystem::path, 3> muse_q8_candidates = {
        parent / (base_name + "-DFlash2-Q8"),
        parent / "Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-Q8",
        parent / "Muse-Glimmer-1.5-30B-DFlash2-Q8",
    };
    for (const auto &cand : muse_q8_candidates) {
      if (!std::filesystem::is_directory(cand, ec) ||
          !find_omlxm5_in_dir(cand).has_value()) {
        continue;
      }
      const auto cfg_dir = resolve_draft_config_dir(cand);
      if (draft_config_json_has_is_causal(cfg_dir / "config.json", false)) {
        return cand;
      }
    }
    const std::array<std::filesystem::path, 4> muse_bf16_candidates = {
        parent / (base_name + "-DFlash2-BF16"),
        parent / (base_name + "-DFlash2"),
        parent / "Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-BF16",
        parent / "Muse-Glimmer-1.5-30B-DFlash2-BF16",
    };
    for (const auto &cand : muse_bf16_candidates) {
      if (!std::filesystem::is_directory(cand, ec) ||
          !find_omlxm5_in_dir(cand).has_value()) {
        continue;
      }
      const auto cfg_dir = resolve_draft_config_dir(cand);
      if (std::filesystem::is_regular_file(cfg_dir / "config.json", ec) &&
          !draft_config_json_has_is_causal(cfg_dir / "config.json", true)) {
        return cand;
      }
    }
    return std::nullopt;
  }

  if (is_27b_dense) {
    // [MODEL:Qwen3.8-27B] Upstream z-lab/Qwen3.8-27B-DFlash2 uses `"is_causal": false`.
    // Prefer Dense 4-bit MIVFP4 -> Q8 -> BF16 based on Stage 0 Pareto measurements.
    const std::array<std::filesystem::path, 3> q27b_mivfp4_candidates = {
        parent / (base_name + "-DFlash2-MIVFP4"),
        parent / "Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4",
        parent / "Qwen3.8-27B-DFlash2-MIVFP4",
    };
    for (const auto &cand : q27b_mivfp4_candidates) {
      if (!std::filesystem::is_directory(cand, ec) ||
          !find_omlxm5_in_dir(cand).has_value()) {
        continue;
      }
      const auto cfg_dir = resolve_draft_config_dir(cand);
      if (draft_config_json_has_is_causal(cfg_dir / "config.json", false)) {
        return cand;
      }
    }
    const std::array<std::filesystem::path, 3> q27b_q8_candidates = {
        parent / (base_name + "-DFlash2-Q8"),
        parent / "Qwen3.8-27B-MIVFP4e-DFlash2-Q8",
        parent / "Qwen3.8-27B-DFlash2-Q8",
    };
    for (const auto &cand : q27b_q8_candidates) {
      if (!std::filesystem::is_directory(cand, ec) ||
          !find_omlxm5_in_dir(cand).has_value()) {
        continue;
      }
      const auto cfg_dir = resolve_draft_config_dir(cand);
      if (draft_config_json_has_is_causal(cfg_dir / "config.json", false)) {
        return cand;
      }
    }
    const std::array<std::filesystem::path, 3> q27b_bf16_candidates = {
        parent / (base_name + "-DFlash2"),
        parent / "Qwen3.8-27B-MIVFP4e-DFlash2",
        parent / "Qwen3.8-27B-DFlash2",
    };
    for (const auto &cand : q27b_bf16_candidates) {
      if (!std::filesystem::is_directory(cand, ec) ||
          !find_omlxm5_in_dir(cand).has_value()) {
        continue;
      }
      const auto cfg_dir = resolve_draft_config_dir(cand);
      if (std::filesystem::is_regular_file(cfg_dir / "config.json", ec) &&
          !draft_config_json_has_is_causal(cfg_dir / "config.json", true)) {
        return cand;
      }
    }
    return std::nullopt;
  }

  // [MODEL:Qwen3.8-Flash-Next] Upsteam incoai/Qwen3.8-Flash-Next-DFlash2 uses `"is_causal": false`.
  const std::array<std::filesystem::path, 4> fn_q8_candidates = {
      parent / (base_name + "-DFlash2-Q8"),
      parent / "Qwen3.8-Flash-Next-MIVFP4e-P3-DFlash2-Q8",
      parent / "Qwen3.8-Flash-Next-MIVFP4e-DFlash2-Q8",
      parent / "Qwen3.8-Flash-Next-DFlash2-Q8",
  };
  for (const auto &cand : fn_q8_candidates) {
    if (!std::filesystem::is_directory(cand, ec) ||
        !find_omlxm5_in_dir(cand).has_value()) {
      continue;
    }
    const auto cfg_dir = resolve_draft_config_dir(cand);
    if (draft_config_json_has_is_causal(cfg_dir / "config.json", false)) {
      return cand;
    }
  }
  const std::array<std::filesystem::path, 4> fn_bf16_candidates = {
      parent / (base_name + "-DFlash2"),
      parent / "Qwen3.8-Flash-Next-MIVFP4e-P3-DFlash2",
      parent / "Qwen3.8-Flash-Next-MIVFP4e-DFlash2",
      parent / "Qwen3.8-Flash-Next-DFlash2",
  };
  for (const auto &cand : fn_bf16_candidates) {
    if (!std::filesystem::is_directory(cand, ec) ||
        !find_omlxm5_in_dir(cand).has_value()) {
      continue;
    }
    const auto cfg_dir = resolve_draft_config_dir(cand);
    if (std::filesystem::is_regular_file(cfg_dir / "config.json", ec) &&
        !draft_config_json_has_is_causal(cfg_dir / "config.json", true)) {
      return cand;
    }
  }
  return std::nullopt;
}

bool config_json_has_mtp(const std::filesystem::path &config_path) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(config_path, ec)) {
    return false;
  }
  std::ifstream in(config_path, std::ios::in | std::ios::binary);
  if (!in.is_open()) {
    return false;
  }
  try {
    const auto doc = nlohmann::json::parse(in);
    if (!doc.is_object()) {
      return false;
    }
    auto check_obj = [](const nlohmann::json &obj) -> bool {
      if (obj.contains("mtp_num_hidden_layers") &&
          obj.at("mtp_num_hidden_layers").is_number_integer()) {
        return obj.at("mtp_num_hidden_layers").get<std::int64_t>() > 0;
      }
      if (obj.contains("num_nextn_predict_layers") &&
          obj.at("num_nextn_predict_layers").is_number_integer()) {
        return obj.at("num_nextn_predict_layers").get<std::int64_t>() > 0;
      }
      return false;
    };
    if (check_obj(doc)) {
      return true;
    }
    if (doc.contains("text_config") && doc.at("text_config").is_object()) {
      return check_obj(doc.at("text_config"));
    }
  } catch (...) {
    return false;
  }
  return false;
}

std::optional<std::string>
find_existing_config_file(const std::filesystem::path &candidate) {
  if (candidate.empty()) {
    return std::nullopt;
  }
  std::error_code ec;
  if (!std::filesystem::is_regular_file(candidate, ec)) {
    return std::nullopt;
  }
  const auto canonical = std::filesystem::weakly_canonical(candidate, ec);
  return (ec ? candidate : canonical).string();
}

SidecarModelOverride parse_sidecar_model_override(const toml::table &entry,
                                                  std::string_view section) {
  SidecarModelOverride ov;
  if (const auto v = read_toml_optional_string(entry, "artifact")) {
    ov.artifact = *v;
  } else if (const auto v2 = read_toml_optional_string(entry, "artifact_path")) {
    ov.artifact = *v2;
  }
  if (const auto v = read_toml_optional_string(entry, "draft_dir")) {
    ov.draft_dir = *v;
  }
  if (const auto v = read_toml_optional_string(entry, "draft_policy")) {
    ov.draft_policy = *v;
  }
  if (const auto v = read_toml_optional_string(entry, "draft_dir_v1")) {
    ov.draft_dir_v1 = *v;
  }
  if (const auto v = read_toml_optional_string(entry, "draft_dir_v2")) {
    ov.draft_dir_v2 = *v;
  }
  if (const auto v = read_toml_optional_string(entry, "draft_artifact")) {
    ov.draft_artifact = *v;
  } else if (const auto v2 =
                 read_toml_optional_string(entry, "draft_artifact_path")) {
    ov.draft_artifact = *v2;
  }
  if (const auto v = read_toml_optional_string(entry, "mtp_artifact")) {
    ov.mtp_artifact = *v;
  } else if (const auto v2 =
                 read_toml_optional_string(entry, "mtp_artifact_path")) {
    ov.mtp_artifact = *v2;
  }
  if (const auto v = read_toml_optional_string(entry, "engram_artifact")) {
    ov.engram_artifact = *v;
  } else if (const auto v2 =
                 read_toml_optional_string(entry, "engram_artifact_path")) {
    ov.engram_artifact = *v2;
  }
  if (const auto v = read_toml_optional_string(entry, "metallib_dir")) {
    ov.kernel_dir = *v;
  } else if (const auto v2 = read_toml_optional_string(entry, "kernel_dir")) {
    ov.kernel_dir = *v2;
  }
  if (const auto v = read_toml_optional_string(entry, "lora_adapter")) {
    ov.lora_adapter = *v;
  } else if (const auto v2 = read_toml_optional_string(entry, "lora")) {
    ov.lora_adapter = *v2;
  }
  if (const auto v = read_toml_optional_string(entry, "lora_mode")) {
    ov.lora_mode = parse_lora_mode(*v, std::string(section) + ".lora_mode");
  }
  if (const auto v = entry["max_concurrency"].value<std::int64_t>()) {
    ov.max_concurrency = static_cast<std::int32_t>(*v);
  }
  if (const auto v = entry["max_context"].value<std::int64_t>()) {
    ov.max_context = static_cast<std::int32_t>(*v);
  }
  ov.ple_residency = read_toml_optional_string(entry, "ple_residency");
  if (const auto v = read_toml_optional_string(entry, "cached_states")) {
    ov.cached_states = *v;
  }
  if (!ov.ple_residency.has_value()) {
    std::optional<bool> ssd_offload;
    read_toml_optional_bool_or_on_off(entry, "ple_ssd_offload", ssd_offload);
    if (!ssd_offload.has_value()) {
      read_toml_optional_bool_or_on_off(entry, "ssd_offload", ssd_offload);
    }
    if (ssd_offload.has_value()) {
      ov.ple_residency = *ssd_offload ? "mmap" : "resident";
    }
  }
  if (const auto v = read_toml_optional_string(entry, "kv_dtype")) {
    ov.kv_dtype = *v;
  }
  if (const auto v = read_toml_optional_string(entry, "prefill_engine")) {
    ov.prefill_engine = *v;
  }
  if (const auto v = read_toml_optional_string(entry, "prefill_linear_mode")) {
    ov.prefill_linear_mode = parse_prefill_linear_mode(*v);
  }
  if (const auto v =
          read_toml_optional_string(entry, "prefill_attention_mode")) {
    ov.prefill_attention_mode = parse_prefill_attention_mode(*v);
  }
  read_toml_optional_bool_or_on_off(entry, "prefill_sparse_minference",
                                    ov.prefill_sparse_minference);
  read_toml_optional_bool_or_on_off(entry, "prefill_cache_blend",
                                    ov.prefill_cache_blend);
  if (const auto v = read_toml_optional_string(entry, "prefill_ane_mode")) {
    ov.prefill_ane_mode = parse_prefill_ane_mode(*v);
  }
  read_toml_optional_bool_or_on_off(entry, "prefill_ane_offload",
                                    ov.prefill_ane_offload);
  if (const auto v =
          read_toml_optional_string(entry, "prefill_workspace_mode")) {
    ov.prefill_workspace_mode = *v;
  }
  if (const auto v = read_toml_optional_string(entry, "spec_search")) {
    ov.spec_search = *v;
  }
  if (const auto v = read_toml_optional_string(entry, "sampling_contract")) {
    ov.sampling_contract = *v;
  }
  read_toml_optional_rolling_prefix_cache(entry, "rolling_prefix_cache",
                                          ov.rolling_prefix_cache);
  read_toml_optional_double(entry, "prefix_cache_gb", ov.prefix_cache_gb);
  read_toml_optional_prefix_cache_elastic_max_gb(
      entry, "prefix_cache_elastic_max_gb", ov.prefix_cache_elastic_max_gb);
  if (const auto v = entry["vision_max_pixels"].value<std::int64_t>()) {
    ov.vision_max_pixels = *v;
  } else if (const auto vs = read_toml_optional_string(entry, "vision_max_pixels")) {
    ov.vision_max_pixels = std::stoll(*vs);
  }
  if (const auto v = read_toml_optional_string(entry, "batch_mode")) {
    ov.batch_mode = *v;
  }
  read_toml_optional_double(entry, "memory_budget_gb", ov.memory_budget_gb);
  if (const auto v = entry["memory_budget_bytes"].value<std::int64_t>()) {
    if (*v < 0) {
      throw std::invalid_argument(std::string(section) +
                                  ".memory_budget_bytes must be non-negative");
    }
    ov.memory_budget_bytes = static_cast<std::uint64_t>(*v);
  }
  if (const auto v = read_toml_optional_string(entry, "spec_backend")) {
    SpeculativeBackend sb = SpeculativeBackend::none;
    bool sb_auto = false;
    parse_spec_backend_setting(*v, sb, sb_auto);
    ov.spec_backend = sb;
    ov.spec_backend_auto = sb_auto;
  } else if (const auto v2 =
                 read_toml_optional_string(entry, "speculative_backend")) {
    SpeculativeBackend sb = SpeculativeBackend::none;
    bool sb_auto = false;
    parse_spec_backend_setting(*v2, sb, sb_auto);
    ov.spec_backend = sb;
    ov.spec_backend_auto = sb_auto;
  }
  if (const auto v = entry["draft_tokens"].value<std::int64_t>()) {
    if (*v < 0) {
      throw std::invalid_argument(std::string(section) +
                                  ".draft_tokens must be non-negative");
    }
    ov.draft_tokens = static_cast<std::uint32_t>(*v);
  }
  if (const auto v = read_toml_optional_string(entry, "kv_accel_mode")) {
    ov.kv_accel_mode =
        parse_serve_kv_accel_mode(*v, std::string(section) + ".kv_accel_mode");
  }
  read_toml_optional_u32(entry, "actkv_budget_tokens", ov.actkv_budget_tokens,
                         section);
  read_toml_optional_u32(entry, "actkv_reserve_tokens", ov.actkv_reserve_tokens,
                         section);
  read_toml_optional_u32(entry, "actkv_sink_pages", ov.actkv_sink_pages,
                         section);
  read_toml_optional_bool_or_on_off(entry, "actkv_adaptive_budget",
                                    ov.actkv_adaptive_budget);
  read_toml_optional_double(entry, "actkv_lrfu_decay", ov.actkv_lrfu_decay);
  if (const auto v = read_toml_optional_string(entry, "kvmem_disk_path")) {
    ov.kvmem_disk_path = *v;
  }
  read_toml_optional_kvmem_disk_gb(entry, "kvmem_disk_gb", ov.kvmem_disk_gb);
  read_toml_optional_u32(entry, "kvmem_recall_top_pages",
                         ov.kvmem_recall_top_pages, section);
  if (const auto v = read_toml_optional_string(entry, "rope_scaling_mode")) {
    ov.rope_scaling_mode = parse_serve_rope_scaling_mode(
        *v, std::string(section) + ".rope_scaling_mode");
  }
  read_toml_optional_double(entry, "rope_yarn_factor", ov.rope_yarn_factor);
  read_toml_optional_u32(entry, "rope_yarn_original_max_position_embeddings",
                         ov.rope_yarn_original_max_position_embeddings, section);
  read_toml_optional_double(entry, "rope_yarn_beta_fast",
                            ov.rope_yarn_beta_fast);
  read_toml_optional_double(entry, "rope_yarn_beta_slow",
                            ov.rope_yarn_beta_slow);
  read_toml_optional_double(entry, "rope_yarn_mscale", ov.rope_yarn_mscale);
  read_toml_optional_bool_or_on_off(entry, "prefix_cache_nvme_spill",
                                    ov.prefix_cache_nvme_spill);
  read_toml_optional_bool_or_on_off(entry, "prefix_cache_persist_on_shutdown",
                                    ov.prefix_cache_persist_on_shutdown);
  if (const auto v = read_toml_optional_string(entry, "prompt_lookup")) {
    static_cast<void>(parse_prompt_lookup_mode(*v));
    ov.prompt_lookup = *v;
  }
  if (const auto v = entry["max_output_tokens"].value<std::int64_t>()) {
    if (*v < 0) {
      throw std::invalid_argument(std::string(section) +
                                  ".max_output_tokens must be non-negative");
    }
    ov.max_output_tokens = static_cast<std::int32_t>(*v);
  }
  read_toml_optional_bool_or_on_off(entry, "pinned", ov.pinned);
  return ov;
}

void assign_unique_names(std::vector<ModelServeConfig> &models) {
  std::unordered_set<std::string> seen;
  for (auto &model : models) {
    const auto base = resolve_model_id(model);
    auto id = base;
    for (int suffix = 2; !seen.insert(id).second; ++suffix)
      id = base + "-" + std::to_string(suffix);
    model.id = std::move(id);
  }
}

nlohmann::json generation_defaults(const nlohmann::json &object, const std::string &key) {
  using Json = nlohmann::json;
  auto values = object.value(key, Json::object());
  if (!values.is_object()) throw std::invalid_argument(key + " must be an object");
  static const std::unordered_set<std::string> supported{
      "max_tokens", "temperature", "top_p", "min_p", "top_k", "seed",
      "repetition_penalty", "presence_penalty", "frequency_penalty",
      "repetition_context_size", "enable_thinking", "thinking_budget",
      "reasoning_effort", "chat_template_kwargs", "stop",
      "temp_phase_thinking", "temp_phase_answer", "temp_phase_tool_call",
      "temp_route_thinking_tools", "temp_route_thinking_chat",
      "temp_route_direct_tools", "temp_route_direct_chat"};
  for (const auto &[name, value] : values.items()) {
    if (!supported.contains(name))
      throw std::invalid_argument("Unsupported generation default: " + name);
    if ((name.starts_with("temp_phase_") || name.starts_with("temp_route_")) &&
        !value.is_null()) {
      if (!value.is_number() || !std::isfinite(value.get<double>()) ||
          value.get<double>() < 0.0) {
        throw std::invalid_argument(name + " must be a finite number >= 0");
      }
    }
    if (name == "min_p" && !value.is_null()) {
      if (!value.is_number() || !std::isfinite(value.get<double>()) ||
          value.get<double>() < 0.0 || value.get<double>() > 1.0) {
        throw std::invalid_argument("min_p must be a finite number in [0, 1]");
      }
    }
  }
  if (values.contains("chat_template_kwargs") && !values.at("chat_template_kwargs").is_object())
    throw std::invalid_argument("chat_template_kwargs must be an object");
  for (const std::string field : {"enable_thinking", "reasoning_effort"}) {
    if (values.contains(field)) {
      values["chat_template_kwargs"][field] = values.at(field);
      values.erase(field);
    }
  }
  return values;
}

void apply_library_entry_overrides(ModelServeConfig &m,
                                   const ServeConfig &config,
                                   const nlohmann::json &entry) {
  using Json = nlohmann::json;
  if (entry.contains("alias")) {
    m.api_alias = entry.at("alias").get<std::string>();
  }
  const auto options = entry.value("engine", Json::object());
  toml::table values;
  for (const auto &[name, value] : options.items()) {
    if (value.is_boolean()) values.insert(name, value.get<bool>());
    else if (value.is_number_integer()) values.insert(name, value.get<std::int64_t>());
    else if (value.is_number_float()) values.insert(name, value.get<double>());
    else if (value.is_string()) values.insert(name, value.get<std::string>());
    else throw std::invalid_argument("Invalid model setting: " + name);
  }
  const auto overrides = parse_sidecar_model_override(values, "App model");
  apply_model_override(m, config, &overrides, false);
  if (entry.contains("pinned") && entry.at("pinned").is_boolean()) {
    m.pinned = entry.at("pinned").get<bool>();
  }
  if (const auto path = values["chat_template"].value<std::string>()) {
    m.chat_template = *path;
  }
  expand_model_paths(m);
  const auto local = generation_defaults(entry, "generation");
  for (const auto &[name, value] : local.items()) {
    if (name == "chat_template_kwargs" && m.generation_defaults.contains(name) &&
        m.generation_defaults.at(name).is_object() && value.is_object()) {
      m.generation_defaults[name].update(value);
    } else {
      m.generation_defaults[name] = value;
    }
  }
  validate_model_config(m);
}

// App preferences are a separate layer. Read the shared TOML normally, then
// apply only explicit edits for the matching directory; never rewrite the TOML.
void apply_library_config(ServeConfig &config, const std::string &file) {
  using Json = nlohmann::json;
  std::ifstream stream(file);
  if (!stream) throw std::invalid_argument("Cannot open model overrides: " + file);
  const Json library = Json::parse(stream);
  const auto defaults = generation_defaults(library, "defaults");
  config.global_generation_defaults = defaults;
  auto models = config.models;
  if (models.empty() && !config.model_dir.empty())
    models.push_back(default_model_from_serve_config(config));
  assign_unique_names(models);
  config.configured_models_template = models;
  for (auto &model : models) model.generation_defaults = defaults;

  const auto canonical = [](const std::string &path) {
    return std::filesystem::weakly_canonical(expand_user_path(path));
  };
  for (const auto &entry : library.at("models")) {
    const auto directory = entry.at("directory").get<std::string>();
    if (directory.empty()) throw std::invalid_argument("Empty model directory");
    const auto key = canonical(directory);
    auto match = std::find_if(models.begin(), models.end(), [&](const auto &m) {
      return canonical(m.model_dir) == key &&
             (!entry.contains("source_id") || resolve_model_id(m) == entry.at("source_id").get<std::string>());
    });
    const bool enabled = entry.value("enabled", match != models.end());
    if (!enabled) {
      if (match != models.end()) models.erase(match);
      continue;
    }
    if (match == models.end()) {
      ModelServeConfig model = default_model_from_serve_config(config, false);
      model.model_dir = directory;
      model.id = entry.value("source_id", std::string{});
      // The artifact, draft, template and adapter of a different [model]
      // must never bind to an additional library model.
      if (config.model_dir.empty() || canonical(config.model_dir) != key) {
        model.artifact.clear();
        model.draft_dir.clear();
        model.draft_dir_v1.clear();
        model.draft_dir_v2.clear();
        model.draft_artifact.clear();
        model.mtp_artifact.clear();
        model.engram_artifact.clear();
        model.chat_template.clear();
        model.lora_adapter.clear();
      }
      apply_sidecar_model_override(model, config, true);
      model.generation_defaults = defaults;
      models.push_back(std::move(model));
      match = std::prev(models.end());
    }
    apply_library_entry_overrides(*match, config, entry);
  }
  config.models = std::move(models);
  config.model_dir.clear(); // all models may have been explicitly unloaded
}

} // namespace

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

std::optional<std::string> discover_default_serve_config_path() {
  // 1) $NINFER_METAL_CONFIG
  if (const char *env = std::getenv("NINFER_METAL_CONFIG"); env && *env) {
    if (auto found = find_existing_config_file(
            std::filesystem::path(expand_user_path(env)));
        found.has_value()) {
      return found;
    }
  }

  // 2) ./ninfer-metal.toml
  if (auto found =
          find_existing_config_file(std::filesystem::path("ninfer-metal.toml"));
      found.has_value()) {
    return found;
  }

  // 3) ~/.config/ninfer-metal/ninfer-metal.toml
  if (auto found = find_existing_config_file(std::filesystem::path(
          expand_user_path("~/.config/ninfer-metal/ninfer-metal.toml")));
      found.has_value()) {
    return found;
  }

  // 4) ~/Library/Application Support/oMLX/Providers/io.ninfer.metal/current/config/ninfer-metal.toml
  if (auto found = find_existing_config_file(
          std::filesystem::path(expand_user_path(
              "~/Library/Application Support/oMLX/Providers/io.ninfer.metal/"
              "current/config/ninfer-metal.toml")));
      found.has_value()) {
    return found;
  }

  // 5) <exe_dir>/../config/ninfer-metal.toml (relocatable release tarball)
  const auto exe_dir = current_executable_dir();
  if (exe_dir.has_value()) {
    if (auto found = find_existing_config_file(exe_dir->parent_path() /
                                               "config" / "ninfer-metal.toml");
        found.has_value()) {
      return found;
    }

    // 6) <repo_root>/serve/config/ninfer-metal.toml (fallback omlx-extend/config/)
    std::filesystem::path cursor = *exe_dir;
    for (int depth = 0; depth < 6 && !cursor.empty(); ++depth) {
      if (auto found = find_existing_config_file(cursor / "serve" /
                                                 "config" / "ninfer-metal.toml");
          found.has_value()) {
        return found;
      }
      if (auto found = find_existing_config_file(cursor / "omlx-extend" /
                                                 "config" / "ninfer-metal.toml");
          found.has_value()) {
        return found;
      }
      const auto parent = cursor.parent_path();
      if (parent == cursor) {
        break;
      }
      cursor = parent;
    }
  }
#ifdef OMLX_M5_DEFAULT_METALLIB_DIR
  else {
    std::filesystem::path cursor(OMLX_M5_DEFAULT_METALLIB_DIR);
    for (int depth = 0; depth < 6 && !cursor.empty(); ++depth) {
      if (auto found = find_existing_config_file(cursor / "serve" /
                                                 "config" / "ninfer-metal.toml");
          found.has_value()) {
        return found;
      }
      if (auto found = find_existing_config_file(cursor / "omlx-extend" /
                                                 "config" / "ninfer-metal.toml");
          found.has_value()) {
        return found;
      }
      const auto parent = cursor.parent_path();
      if (parent == cursor) {
        break;
      }
      cursor = parent;
    }
  }
#endif

  return std::nullopt;
}

void resolve_auto_speculative(ModelServeConfig &model_cfg) {
  if (!model_cfg.spec_backend_auto) {
    return;
  }
  expand_model_paths(model_cfg);
  std::error_code ec;

  // 1) DFlash2 companion artifact takes priority when present.
  if (!model_cfg.draft_artifact.empty() &&
      std::filesystem::is_regular_file(model_cfg.draft_artifact, ec)) {
    model_cfg.spec_backend = SpeculativeBackend::dflash2;
    if (model_cfg.draft_dir.empty()) {
      model_cfg.draft_dir =
          resolve_draft_config_dir(
              std::filesystem::path(model_cfg.draft_artifact).parent_path())
              .string();
    }
    model_cfg.spec_backend_auto = false;
    return;
  }
  if (!model_cfg.draft_dir.empty()) {
    if (const auto art = find_omlxm5_in_dir(model_cfg.draft_dir);
        art.has_value()) {
      model_cfg.spec_backend = SpeculativeBackend::dflash2;
      model_cfg.draft_artifact = art->string();
      model_cfg.spec_backend_auto = false;
      return;
    }
  }
  if (!model_cfg.draft_dir_v1.empty() || !model_cfg.draft_dir_v2.empty()) {
    const std::string chosen =
        (model_cfg.draft_policy == "v2")
            ? (!model_cfg.draft_dir_v2.empty() ? model_cfg.draft_dir_v2
                                               : model_cfg.draft_dir_v1)
            : (!model_cfg.draft_dir_v1.empty() ? model_cfg.draft_dir_v1
                                               : model_cfg.draft_dir_v2);
    if (!chosen.empty()) {
      if (const auto art = find_omlxm5_in_dir(chosen); art.has_value()) {
        model_cfg.spec_backend = SpeculativeBackend::dflash2;
        model_cfg.draft_artifact = art->string();
        model_cfg.draft_dir = resolve_draft_config_dir(chosen).string();
        model_cfg.spec_backend_auto = false;
        return;
      }
    }
  }
  if (!model_cfg.model_dir.empty()) {
    const std::filesystem::path model_dir(model_cfg.model_dir);
    const auto dflash_dir = model_dir / "dflash2";
    if (std::filesystem::is_directory(dflash_dir, ec)) {
      if (const auto art = find_omlxm5_in_dir(dflash_dir); art.has_value()) {
        model_cfg.spec_backend = SpeculativeBackend::dflash2;
        model_cfg.draft_artifact = art->string();
        if (model_cfg.draft_dir.empty()) {
          model_cfg.draft_dir = resolve_draft_config_dir(dflash_dir).string();
        }
        model_cfg.spec_backend_auto = false;
        return;
      }
    }
    // [MODEL:Qwen4-35B-A3B] Populate dual v1/v2 draft dirs when auto-discovered and pick primary per draft_policy.
    if (const auto [q4_v1, q4_v2] =
            find_qwen4_35b_a3b_dual_dflash2_dirs(model_dir);
        q4_v1.has_value() || q4_v2.has_value()) {
      if (q4_v1.has_value() && model_cfg.draft_dir_v1.empty()) {
        model_cfg.draft_dir_v1 = resolve_draft_config_dir(*q4_v1).string();
      }
      if (q4_v2.has_value() && model_cfg.draft_dir_v2.empty()) {
        model_cfg.draft_dir_v2 = resolve_draft_config_dir(*q4_v2).string();
      }
      const std::string chosen =
          (model_cfg.draft_policy == "v2")
              ? (!model_cfg.draft_dir_v2.empty() ? model_cfg.draft_dir_v2
                                                 : model_cfg.draft_dir_v1)
              : (!model_cfg.draft_dir_v1.empty() ? model_cfg.draft_dir_v1
                                                 : model_cfg.draft_dir_v2);
      if (!chosen.empty()) {
        if (const auto art = find_omlxm5_in_dir(chosen); art.has_value()) {
          model_cfg.spec_backend = SpeculativeBackend::dflash2;
          model_cfg.draft_artifact = art->string();
          model_cfg.draft_dir = resolve_draft_config_dir(chosen).string();
          model_cfg.spec_backend_auto = false;
          return;
        }
      }
    } else if (const auto comp_dir =
                   find_default_qwen4_35b_a3b_dflash2_dir(model_dir);
               comp_dir.has_value()) {
      if (const auto art = find_omlxm5_in_dir(*comp_dir); art.has_value()) {
        model_cfg.spec_backend = SpeculativeBackend::dflash2;
        model_cfg.draft_artifact = art->string();
        model_cfg.draft_dir = resolve_draft_config_dir(*comp_dir).string();
        model_cfg.spec_backend_auto = false;
        return;
      }
    }
  }

  // 2) MTP external artifact (`mtp.miv` / `mtp.omlxm5`) or embedded MTP weights.
  const auto finalize_auto_mtp = [&]() {
    model_cfg.spec_backend = SpeculativeBackend::mtp;
    model_cfg.spec_backend_auto = false;
    model_cfg.draft_dir.clear();
    model_cfg.draft_artifact.clear();
    if (model_cfg.draft_tokens > static_cast<int>(kMaxMtpDraftTokens)) {
      model_cfg.draft_tokens = 0;
    }
  };
  if (!model_cfg.mtp_artifact.empty() &&
      std::filesystem::is_regular_file(model_cfg.mtp_artifact, ec)) {
    finalize_auto_mtp();
    return;
  }
  if (!model_cfg.model_dir.empty()) {
    const std::filesystem::path model_dir(model_cfg.model_dir);
    for (const char *mtp_name : {"mtp.miv", "mtp.omlxm5"}) {
      const auto mtp_file = model_dir / mtp_name;
      if (std::filesystem::is_regular_file(mtp_file, ec)) {
        model_cfg.mtp_artifact = mtp_file.string();
        finalize_auto_mtp();
        return;
      }
    }

    const std::filesystem::path default_art =
        std::filesystem::is_regular_file(model_dir / "model.miv", ec) ||
                !std::filesystem::is_regular_file(model_dir / "model.omlxm5", ec)
            ? (model_dir / "model.miv")
            : (model_dir / "model.omlxm5");
    const std::filesystem::path target_art =
        !model_cfg.artifact.empty() ? std::filesystem::path(model_cfg.artifact)
                                    : default_art;
    bool inspected_real_artifact = false;
    if (std::filesystem::is_regular_file(target_art, ec)) {
      try {
        const auto art = ArtifactModel::open(target_art, false);
        inspected_real_artifact = true;
        if (has_mtp_weights(art)) {
          finalize_auto_mtp();
          return;
        }
      } catch (...) {
        // Synthetic placeholder artifact; fall back to safetensors / config.json.
      }
    }
    if (!inspected_real_artifact) {
      std::optional<bool> st_has_mtp;
      const auto is_mtp_key = [](std::string_view k) {
        return k.starts_with("mtp.") || k.find(".mtp.") != std::string_view::npos;
      };
      const auto idx_path = model_dir / "model.safetensors.index.json";
      if (std::filesystem::is_regular_file(idx_path, ec)) {
        std::ifstream idx_in(idx_path);
        const auto idx_json = nlohmann::json::parse(idx_in, nullptr, false);
        if (idx_json.is_object()) {
          const auto wm_it = idx_json.find("weight_map");
          if (wm_it != idx_json.end() && wm_it->is_object() && !wm_it->empty()) {
            bool any_mtp = false;
            for (auto it = wm_it->begin(); it != wm_it->end(); ++it) {
              if (is_mtp_key(it.key())) {
                any_mtp = true;
                break;
              }
            }
            st_has_mtp = any_mtp;
          }
        }
      } else {
        const auto single_st = model_dir / "model.safetensors";
        const auto fsize = std::filesystem::file_size(single_st, ec);
        if (!ec && fsize >= 8ULL) {
          std::ifstream st_in(single_st, std::ios::binary);
          std::uint64_t hdr_len = 0;
          std::array<unsigned char, 8> len_buf{};
          if (st_in.read(reinterpret_cast<char *>(len_buf.data()), 8)) {
            for (int b = 0; b < 8; ++b) {
              hdr_len |= static_cast<std::uint64_t>(len_buf[b]) << (8 * b);
            }
            if (hdr_len > 0ULL && hdr_len <= (64ULL << 20) &&
                8ULL + hdr_len <= fsize) {
              std::string hdr_raw(static_cast<std::size_t>(hdr_len), '\0');
              if (st_in.read(hdr_raw.data(),
                             static_cast<std::streamsize>(hdr_len))) {
                const auto hdr_json =
                    nlohmann::json::parse(hdr_raw, nullptr, false);
                if (hdr_json.is_object()) {
                  bool saw_tensor = false;
                  bool any_mtp = false;
                  for (auto it = hdr_json.begin(); it != hdr_json.end(); ++it) {
                    if (it.key() == "__metadata__")
                      continue;
                    saw_tensor = true;
                    if (is_mtp_key(it.key())) {
                      any_mtp = true;
                      break;
                    }
                  }
                  if (saw_tensor) {
                    st_has_mtp = any_mtp;
                  }
                }
              }
            }
          }
        }
      }
      if (st_has_mtp.has_value()) {
        if (*st_has_mtp) {
          finalize_auto_mtp();
          return;
        }
      } else if (config_json_has_mtp(model_dir / "config.json")) {
        finalize_auto_mtp();
        return;
      }
    }
  }

  // 3) No speculative companion found -> standard AR (`none`).
  model_cfg.spec_backend = SpeculativeBackend::none;
  model_cfg.spec_backend_auto = false;
  model_cfg.draft_tokens = 0;
}

const char *spec_backend_name(SpeculativeBackend backend,
                              bool is_auto) noexcept {
  if (is_auto) {
    return "auto";
  }
  switch (backend) {
  case SpeculativeBackend::none:
    return "none";
  case SpeculativeBackend::mtp:
    return "mtp";
  case SpeculativeBackend::dflash:
    return "dflash";
  case SpeculativeBackend::dflash2:
    return "dflash2";
  }
  return "none";
}

UnsupportedMediaPolicy parse_unsupported_media_policy(std::string_view value) {
  if (value == "strip_historical" || value == "STRIP_HISTORICAL") {
    return UnsupportedMediaPolicy::StripHistorical;
  }
  if (value == "placeholder_all" || value == "PLACEHOLDER_ALL") {
    return UnsupportedMediaPolicy::PlaceholderAll;
  }
  if (value == "error" || value == "ERROR") {
    return UnsupportedMediaPolicy::Error;
  }
  throw std::invalid_argument(
      "unsupported_media_policy must be 'strip_historical', "
      "'placeholder_all', or 'error', got: " +
      std::string(value));
}

const char *
unsupported_media_policy_to_string(UnsupportedMediaPolicy policy) noexcept {
  switch (policy) {
  case UnsupportedMediaPolicy::StripHistorical:
    return "strip_historical";
  case UnsupportedMediaPolicy::PlaceholderAll:
    return "placeholder_all";
  case UnsupportedMediaPolicy::Error:
    return "error";
  }
  return "strip_historical";
}

StrictJsonSchemaPolicy parse_strict_json_schema_policy(std::string_view value) {
  if (value == "reject" || value == "REJECT" || value == "reject_strict") {
    return StrictJsonSchemaPolicy::Reject;
  }
  if (value == "best_effort" || value == "BEST_EFFORT") {
    return StrictJsonSchemaPolicy::BestEffort;
  }
  throw std::invalid_argument(
      "strict_json_schema_policy must be 'reject' or 'best_effort', got: " +
      std::string(value));
}

const char *
strict_json_schema_policy_to_string(StrictJsonSchemaPolicy policy) noexcept {
  switch (policy) {
  case StrictJsonSchemaPolicy::Reject:
    return "reject";
  case StrictJsonSchemaPolicy::BestEffort:
    return "best_effort";
  }
  return "reject";
}

namespace {

std::string resolve_relative_to_base(const std::string &path,
                                     const std::filesystem::path &base_dir) {
  if (path.empty() || base_dir.empty() || path.front() == '~') {
    return path;
  }
  const std::filesystem::path p(path);
  if (p.is_absolute()) {
    return path;
  }
  return (base_dir / p).lexically_normal().string();
}

std::string escape_toml_string(std::string_view value) {
  std::string out;
  out.reserve(value.size() + 2);
  out.push_back('"');
  for (const char ch : value) {
    switch (ch) {
    case '\\':
      out += "\\\\";
      break;
    case '"':
      out += "\\\"";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      out.push_back(ch);
      break;
    }
  }
  out.push_back('"');
  return out;
}

} // namespace

void apply_serve_toml_table(const toml::table &tbl, ServeConfig &config,
                            const std::filesystem::path &base_dir = {}) {
  const auto read_thinking_effort_budgets =
      [](const toml::table &parent, std::map<std::string, std::int32_t> &out,
         std::string_view section) {
        const auto *tbl_budgets = parent["thinking_effort_budgets"].as_table();
        if (tbl_budgets == nullptr) {
          return;
        }
        for (const auto &[k, node] : *tbl_budgets) {
          const auto val = node.value<std::int64_t>();
          if (!val.has_value() || *val < 0 ||
              *val > std::numeric_limits<std::int32_t>::max()) {
            throw std::invalid_argument(std::string(section) +
                                        ".thinking_effort_budgets." +
                                        std::string(k.str()) +
                                        " must be a non-negative integer");
          }
          std::string key(k.str());
          for (char &ch : key) {
            if (ch >= 'A' && ch <= 'Z') {
              ch = static_cast<char>(ch - 'A' + 'a');
            }
          }
          out[std::move(key)] = static_cast<std::int32_t>(*val);
        }
      };

  if (const auto *server = tbl["server"].as_table()) {
    if (const auto v = (*server)["host"].value<std::string>()) {
      config.host = *v;
    }
    if (const auto v = (*server)["port"].value<std::int64_t>()) {
      config.port = static_cast<int>(*v);
    }
    if (const auto v = (*server)["api_key"].value<std::string>()) {
      config.api_key = *v;
    }
    read_toml_bool_or_on_off(*server, "cors", config.cors);
    read_toml_bool_or_on_off(*server, "allow_empty", config.allow_empty);
    read_toml_bool_or_on_off(*server, "allow_unauthenticated_lan",
                             config.allow_unauthenticated_lan);
    read_toml_bool_or_on_off(*server, "explicit_providers_only",
                             config.explicit_providers_only);
    read_toml_bool_or_on_off(*server, "clamp_max_tokens",
                             config.clamp_max_tokens);
    read_toml_bool_or_on_off(*server, "clamp_sampling_params",
                             config.clamp_sampling_params);
    if (const auto v =
            read_toml_optional_string(*server, "unsupported_media_policy")) {
      config.unsupported_media_policy = parse_unsupported_media_policy(*v);
    } else {
      std::optional<bool> strip_hist;
      read_toml_optional_bool_or_on_off(
          *server, "strip_unsupported_media_in_history", strip_hist);
      if (strip_hist.has_value()) {
        config.unsupported_media_policy =
            *strip_hist ? UnsupportedMediaPolicy::StripHistorical
                        : UnsupportedMediaPolicy::Error;
      }
    }
    if (const auto v =
            read_toml_optional_string(*server, "strict_json_schema_policy")) {
      config.strict_json_schema_policy = parse_strict_json_schema_policy(*v);
    }
    if (const auto v = (*server)["fast_model"].value<std::string>()) {
      config.fast_model = *v;
    }
    if (const auto v = (*server)["sse_keepalive_mode"].value<std::string>()) {
      config.sse_keepalive_mode = *v;
    }
    if (const auto v = (*server)["max_audio_upload_mb"].value<std::int64_t>()) {
      if (*v <= 0) {
        throw std::invalid_argument("TOML server.max_audio_upload_mb must be positive");
      }
      config.max_audio_upload_mb = static_cast<std::uint64_t>(*v);
    }
    read_toml_string_or_array(*server, "server_aliases", config.server_aliases);
    if (const auto v = (*server)["aux_service_url"].value<std::string>()) {
      config.aux_service_url = *v;
    }
    if (const auto v = (*server)["aux_service_token"].value<std::string>()) {
      config.aux_service_token = *v;
    }
    read_toml_string_or_array(*server, "providers_dir", config.providers_dirs);
    read_toml_string_or_array(*server, "providers_dirs", config.providers_dirs);
    read_toml_optional_double(*server, "memory_budget_gb",
                              config.memory_budget_gb);
    if (const auto v = (*server)["memory_budget_bytes"].value<std::int64_t>()) {
      if (*v < 0) {
        throw std::invalid_argument(
            "TOML server.memory_budget_bytes must be non-negative");
      }
      config.server_memory_budget_bytes = static_cast<std::uint64_t>(*v);
    }
  }

  if (const auto *routing = tbl["routing"].as_table()) {
    if (const auto v = (*routing)["fast_model"].value<std::string>()) {
      config.fast_model = *v;
    }
  }

  if (const auto *model = tbl["model"].as_table()) {
    if (const auto v = (*model)["model_dir"].value<std::string>()) {
      config.model_dir = *v;
    } else if (const auto v2 = (*model)["dir"].value<std::string>()) {
      config.model_dir = *v2;
    }
    if (const auto v = (*model)["provider"].value<std::string>()) {
      config.provider = *v;
    }
    if (const auto v = (*model)["artifact"].value<std::string>()) {
      config.artifact = *v;
    } else if (const auto v2 = (*model)["artifact_path"].value<std::string>()) {
      config.artifact = *v2;
    }
    if (const auto v = (*model)["draft_dir"].value<std::string>()) {
      config.draft_dir = *v;
    }
    if (const auto v = (*model)["draft_policy"].value<std::string>()) {
      config.draft_policy = v->empty() ? "auto" : *v;
    }
    if (const auto v = (*model)["draft_dir_v1"].value<std::string>()) {
      config.draft_dir_v1 = *v;
    }
    if (const auto v = (*model)["draft_dir_v2"].value<std::string>()) {
      config.draft_dir_v2 = *v;
    }
    if (const auto v = (*model)["draft_artifact"].value<std::string>()) {
      config.draft_artifact = *v;
    } else if (const auto v2 =
                   (*model)["draft_artifact_path"].value<std::string>()) {
      config.draft_artifact = *v2;
    }
    if (const auto v = (*model)["mtp_artifact"].value<std::string>()) {
      config.mtp_artifact = *v;
    } else if (const auto v2 =
                   (*model)["mtp_artifact_path"].value<std::string>()) {
      config.mtp_artifact = *v2;
    }
    if (const auto v = (*model)["engram_artifact"].value<std::string>()) {
      config.engram_artifact = *v;
    } else if (const auto v2 =
                   (*model)["engram_artifact_path"].value<std::string>()) {
      config.engram_artifact = *v2;
    }
    if (const auto v = (*model)["metallib_dir"].value<std::string>()) {
      config.kernel_dir = *v;
    } else if (const auto v2 = (*model)["kernel_dir"].value<std::string>()) {
      config.kernel_dir = *v2;
    }
    if (const auto v = (*model)["chat_template"].value<std::string>()) {
      config.chat_template = *v;
    }
    if (const auto v = (*model)["model_id"].value<std::string>()) {
      config.model_id = *v;
    } else if (const auto v2 = (*model)["id"].value<std::string>()) {
      config.model_id = *v2;
    }
    if (const auto v = read_toml_optional_string(*model, "lora_adapter")) {
      config.lora_adapter = *v;
    } else if (const auto v2 = read_toml_optional_string(*model, "lora")) {
      config.lora_adapter = *v2;
    }
    if (const auto v = read_toml_optional_string(*model, "lora_mode")) {
      config.lora_mode = parse_lora_mode(*v, "TOML model.lora_mode");
    }
  }

  if (const auto *engine = tbl["engine"].as_table()) {
    if (const auto v = (*engine)["max_concurrency"].value<std::int64_t>()) {
      config.max_concurrency = static_cast<std::int32_t>(*v);
    }
    if (const auto v = (*engine)["max_context"].value<std::int64_t>()) {
      config.max_context = static_cast<std::int32_t>(*v);
    }
    if (const auto v = (*engine)["ple_residency"].value<std::string>())
      config.ple_residency = *v;
    if (const auto v = (*engine)["cached_states"].value<std::string>())
      config.cached_states = *v;
    if (const auto v = (*engine)["kv_dtype"].value<std::string>()) {
      config.kv_dtype = *v;
    }
    if (const auto v = (*engine)["prefill_engine"].value<std::string>()) {
      config.prefill_engine = *v;
    }
    if (const auto v =
            read_toml_optional_string(*engine, "prefill_linear_mode")) {
      config.prefill_linear_mode = parse_prefill_linear_mode(*v);
    }
    if (const auto v =
            read_toml_optional_string(*engine, "prefill_attention_mode")) {
      config.prefill_attention_mode = parse_prefill_attention_mode(*v);
    }
    read_toml_bool_or_on_off(*engine, "prefill_sparse_minference",
                             config.prefill_sparse_minference);
    read_toml_bool_or_on_off(*engine, "prefill_cache_blend",
                             config.prefill_cache_blend);
    {
      if (const auto ane_mode_str =
              read_toml_optional_string(*engine, "prefill_ane_mode")) {
        config.prefill_ane_mode = parse_prefill_ane_mode(*ane_mode_str);
        config.prefill_ane_mode_explicit = true;
        config.prefill_ane_offload =
            (config.prefill_ane_mode != PrefillAneMode::Off);
        config.prefill_ane_offload_explicit = true;
      } else {
        std::optional<bool> ane_opt;
        read_toml_optional_bool_or_on_off(*engine, "prefill_ane_offload",
                                          ane_opt);
        if (ane_opt.has_value()) {
          config.prefill_ane_offload = *ane_opt;
          config.prefill_ane_offload_explicit = true;
          config.prefill_ane_mode =
              *ane_opt ? PrefillAneMode::Auto : PrefillAneMode::Off;
          config.prefill_ane_mode_explicit = false;
        } else if (config.prefill_engine == "nax_ane") {
          config.prefill_ane_mode = PrefillAneMode::Auto;
          config.prefill_ane_offload = true;
        }
      }
    }
    if (const auto v = (*engine)["spec_search"].value<std::string>()) {
      config.spec_search = *v;
    }
    if (const auto v = (*engine)["sampling_contract"].value<std::string>()) {
      config.sampling_contract = *v;
    }
    read_toml_optional_rolling_prefix_cache(*engine, "rolling_prefix_cache",
                                            config.rolling_prefix_cache);
    if (engine->get("prefix_cache_gb") != nullptr) {
      read_toml_optional_double(*engine, "prefix_cache_gb",
                                config.prefix_cache_gb);
      config.prefix_cache_gb_explicit = config.prefix_cache_gb.has_value();
    }
    if (engine->get("prefix_cache_elastic_max_gb") != nullptr) {
      read_toml_optional_prefix_cache_elastic_max_gb(
          *engine, "prefix_cache_elastic_max_gb",
          config.prefix_cache_elastic_max_gb);
      config.prefix_cache_elastic_max_gb_explicit =
          config.prefix_cache_elastic_max_gb.has_value();
    }
    if (const auto v = (*engine)["vision_max_pixels"].value<std::int64_t>()) {
      config.vision_max_pixels = *v;
      config.vision_max_pixels_explicit = true;
    }
    read_toml_bool_or_on_off(*engine, "prefix_cache_nvme_spill",
                             config.prefix_cache_nvme_spill);
    read_toml_bool_or_on_off(*engine, "prefix_cache_persist_on_shutdown",
                             config.prefix_cache_persist_on_shutdown);
    if (const auto v = (*engine)["max_output_tokens"].value<std::int64_t>()) {
      if (*v < 0) {
        throw std::invalid_argument(
            "TOML engine.max_output_tokens must be non-negative");
      }
      config.max_output_tokens = static_cast<std::int32_t>(*v);
    }
    read_thinking_effort_budgets(*engine, config.thinking_effort_budgets,
                                 "TOML engine");
    read_toml_optional_double(*engine, "memory_budget_gb",
                              config.engine_memory_budget_gb);
    read_toml_optional_bool_or_on_off(*engine, "chunked_prefill",
                                      config.chunked_prefill);
    if (const auto v = (*engine)["prefill_chunk_size"].value<std::int64_t>()) {
      config.prefill_chunk_size = static_cast<std::int32_t>(*v);
    }
    if (const auto v = (*engine)["concurrent_priority"].value<std::string>()) {
      config.concurrent_priority = *v;
    }
    if (const auto v = (*engine)["long_prompt_handling"].value<std::string>()) {
      config.long_prompt_handling = *v;
    }
    if (const auto v =
            read_toml_optional_string(*engine, "prefill_workspace_mode")) {
      config.prefill_workspace_mode = *v;
    }
    if (const auto v = (*engine)["idle_timeout_seconds"].value<std::int64_t>()) {
      if (*v >= 0) {
        config.idle_timeout_seconds = static_cast<std::uint64_t>(*v);
      }
    }
    read_toml_bool_or_on_off(*engine, "memory_guard_enabled",
                              config.memory_guard_enabled);
    if (const auto v = read_toml_optional_string(*engine, "memory_guard_tier")) {
      config.memory_guard_tier = *v;
    }
    read_toml_optional_double(*engine, "memory_guard_custom_ceiling_gb",
                              config.memory_guard_custom_ceiling_gb);
    if (const auto v =
            (*engine)["auto_restore_cooldown_seconds"].value<std::int64_t>()) {
      if (*v >= 0) {
        config.auto_restore_cooldown_seconds = static_cast<std::uint64_t>(*v);
      }
    }
    if (const auto v = (*engine)["initial_cache_blocks"].value<std::int64_t>()) {
      if (*v >= 0) {
        config.initial_cache_blocks = static_cast<std::uint32_t>(*v);
      }
    }
    if (const auto v = (*engine)["embedding_batch_size"].value<std::int64_t>()) {
      if (*v > 0) {
        config.embedding_batch_size = static_cast<std::uint32_t>(*v);
      }
    }
    std::optional<bool> batch_mode;
    read_toml_optional_bool_or_on_off(*engine, "batch_mode", batch_mode);
    if (batch_mode.has_value()) {
      config.batch_mode = *batch_mode ? "on" : "off";
    }
    if (const auto v = (*engine)["memory_budget_bytes"].value<std::int64_t>()) {
      if (*v < 0) {
        throw std::invalid_argument(
            "TOML engine.memory_budget_bytes must be non-negative");
      }
      config.memory_budget_bytes = static_cast<std::uint64_t>(*v);
    }
    if (const auto v = (*engine)["spec_backend"].value<std::string>()) {
      parse_spec_backend_setting(*v, config.spec_backend,
                                 config.spec_backend_auto);
    }
    if (const auto v = (*engine)["metallib_dir"].value<std::string>()) {
      config.kernel_dir = *v;
    } else if (const auto v2 = (*engine)["kernel_dir"].value<std::string>()) {
      config.kernel_dir = *v2;
    }
    if (const auto v = read_toml_optional_string(*engine, "lora_adapter")) {
      if (!v->empty() || config.lora_adapter.empty()) {
        config.lora_adapter = *v;
      }
    } else if (const auto v2 = read_toml_optional_string(*engine, "lora")) {
      if (!v2->empty() || config.lora_adapter.empty()) {
        config.lora_adapter = *v2;
      }
    }
    if (const auto v = read_toml_optional_string(*engine, "lora_mode")) {
      config.lora_mode = parse_lora_mode(*v, "TOML engine.lora_mode");
    }
    if (const auto v = read_toml_optional_string(*engine, "kv_accel_mode")) {
      config.kv_accel_mode =
          parse_serve_kv_accel_mode(*v, "TOML engine.kv_accel_mode");
    }
    read_toml_u32(*engine, "actkv_budget_tokens", config.actkv_budget_tokens,
                  "TOML engine");
    read_toml_u32(*engine, "actkv_reserve_tokens", config.actkv_reserve_tokens,
                  "TOML engine");
    read_toml_u32(*engine, "actkv_sink_pages", config.actkv_sink_pages,
                  "TOML engine");
    read_toml_bool_or_on_off(*engine, "actkv_adaptive_budget",
                             config.actkv_adaptive_budget);
    read_toml_double(*engine, "actkv_lrfu_decay", config.actkv_lrfu_decay);
    if (const auto v = read_toml_optional_string(*engine, "kvmem_disk_path")) {
      config.kvmem_disk_path = *v;
    }
    read_toml_kvmem_disk_gb(*engine, "kvmem_disk_gb", config.kvmem_disk_gb);
    read_toml_u32(*engine, "kvmem_recall_top_pages",
                  config.kvmem_recall_top_pages, "TOML engine");
    if (const auto v = read_toml_optional_string(*engine, "ssd_cache_mode")) {
      config.ssd_cache_mode =
          parse_ssd_cache_mode_str(*v, "TOML engine.ssd_cache_mode");
    }
    read_toml_u64(*engine, "kv_hot_idle_demote_seconds",
                  config.kv_hot_idle_demote_seconds, "TOML engine");
    read_toml_u64(*engine, "kv_cold_ttl_seconds",
                  config.kv_cold_ttl_seconds, "TOML engine");
    read_toml_bool_or_on_off(*engine, "kv_cold_ttl_include_pinned",
                             config.kv_cold_ttl_include_pinned);
    if (const auto v = read_toml_optional_string(*engine, "rope_scaling_mode")) {
      config.rope_scaling_mode =
          parse_serve_rope_scaling_mode(*v, "TOML engine.rope_scaling_mode");
    }
    read_toml_double(*engine, "rope_yarn_factor", config.rope_yarn_factor);
    read_toml_u32(*engine, "rope_yarn_original_max_position_embeddings",
                  config.rope_yarn_original_max_position_embeddings,
                  "TOML engine");
    read_toml_double(*engine, "rope_yarn_beta_fast",
                     config.rope_yarn_beta_fast);
    read_toml_double(*engine, "rope_yarn_beta_slow",
                     config.rope_yarn_beta_slow);
    read_toml_double(*engine, "rope_yarn_mscale", config.rope_yarn_mscale);
  }

  if (const auto *ssd_cache = tbl["ssd_cache"].as_table()) {
    if (const auto v = read_toml_optional_string(*ssd_cache, "mode")) {
      config.ssd_cache_mode =
          parse_ssd_cache_mode_str(*v, "TOML ssd_cache.mode");
    } else if (const auto v2 =
                   read_toml_optional_string(*ssd_cache, "ssd_cache_mode")) {
      config.ssd_cache_mode =
          parse_ssd_cache_mode_str(*v2, "TOML ssd_cache.ssd_cache_mode");
    }
    read_toml_u64(*ssd_cache, "kv_hot_idle_demote_seconds",
                  config.kv_hot_idle_demote_seconds, "TOML ssd_cache");
    read_toml_u64(*ssd_cache, "kv_cold_ttl_seconds",
                  config.kv_cold_ttl_seconds, "TOML ssd_cache");
    read_toml_bool_or_on_off(*ssd_cache, "kv_cold_ttl_include_pinned",
                             config.kv_cold_ttl_include_pinned);
  }

  if (const auto *vols_node = tbl.get("ssd_cache_volumes")) {
    const auto *vols_arr = vols_node->as_array();
    if (vols_arr == nullptr) {
      throw std::invalid_argument(
          "TOML 'ssd_cache_volumes' must be an array of tables ([[ssd_cache_volumes]])");
    }
    config.ssd_cache_volumes.clear();
    std::uint32_t default_prio = 0U;
    for (const auto &item : *vols_arr) {
      const auto *entry = item.as_table();
      if (entry == nullptr) {
        throw std::invalid_argument(
            "TOML [[ssd_cache_volumes]] elements must be tables");
      }
      config.ssd_cache_volumes.push_back(parse_ssd_cache_volume_toml(
          *entry, default_prio++, "TOML [[ssd_cache_volumes]]"));
    }
  }

  if (const auto *spec = tbl["speculative"].as_table()) {
    if (const auto v = (*spec)["backend"].value<std::string>()) {
      parse_spec_backend_setting(*v, config.spec_backend,
                                 config.spec_backend_auto);
    }
    if (const auto v = (*spec)["draft_tokens"].value<std::int64_t>()) {
      if (*v < 0) {
        throw std::invalid_argument(
            "TOML speculative.draft_tokens must be non-negative");
      }
      config.draft_tokens = static_cast<std::uint32_t>(*v);
    }
    if (const auto v = (*spec)["draft_dir"].value<std::string>()) {
      config.draft_dir = *v;
    }
    if (const auto v = (*spec)["draft_policy"].value<std::string>()) {
      config.draft_policy = v->empty() ? "auto" : *v;
    }
    if (const auto v = (*spec)["draft_dir_v1"].value<std::string>()) {
      config.draft_dir_v1 = *v;
    }
    if (const auto v = (*spec)["draft_dir_v2"].value<std::string>()) {
      config.draft_dir_v2 = *v;
    }
    if (const auto v = (*spec)["draft_artifact"].value<std::string>()) {
      config.draft_artifact = *v;
    } else if (const auto v2 =
                   (*spec)["draft_artifact_path"].value<std::string>()) {
      config.draft_artifact = *v2;
    }
    if (const auto v = read_toml_optional_string(*spec, "prompt_lookup")) {
      static_cast<void>(parse_prompt_lookup_mode(*v));
      config.prompt_lookup = *v;
    }
  }

  if (const auto *sidecar = tbl["sidecar"].as_table()) {
    if (const auto v = read_toml_optional_string(*sidecar, "lora_adapter")) {
      if (!v->empty() || config.lora_adapter.empty()) {
        config.lora_adapter = *v;
      }
    } else if (const auto v2 = read_toml_optional_string(*sidecar, "lora")) {
      if (!v2->empty() || config.lora_adapter.empty()) {
        config.lora_adapter = *v2;
      }
    }
    if (const auto v = read_toml_optional_string(*sidecar, "lora_mode")) {
      config.lora_mode = parse_lora_mode(*v, "TOML sidecar.lora_mode");
    }
    if (const auto v = (*sidecar)["max_concurrency"].value<std::int64_t>()) {
      config.max_concurrency = static_cast<std::int32_t>(*v);
    }
    if (const auto v = (*sidecar)["max_context"].value<std::int64_t>()) {
      config.max_context = static_cast<std::int32_t>(*v);
    }
    if (const auto v = (*sidecar)["ple_residency"].value<std::string>())
      config.ple_residency = *v;
    if (const auto v = (*sidecar)["cached_states"].value<std::string>())
      config.cached_states = *v;
    if (const auto v = (*sidecar)["kv_dtype"].value<std::string>()) {
      config.kv_dtype = *v;
    }
    if (const auto v = (*sidecar)["prefill_engine"].value<std::string>()) {
      config.prefill_engine = *v;
    }
    if (const auto v =
            read_toml_optional_string(*sidecar, "prefill_linear_mode")) {
      config.prefill_linear_mode = parse_prefill_linear_mode(*v);
    }
    if (const auto v =
            read_toml_optional_string(*sidecar, "prefill_attention_mode")) {
      config.prefill_attention_mode = parse_prefill_attention_mode(*v);
    }
    read_toml_bool_or_on_off(*sidecar, "prefill_sparse_minference",
                             config.prefill_sparse_minference);
    read_toml_bool_or_on_off(*sidecar, "prefill_cache_blend",
                             config.prefill_cache_blend);
    {
      if (const auto ane_mode_str =
              read_toml_optional_string(*sidecar, "prefill_ane_mode")) {
        config.prefill_ane_mode = parse_prefill_ane_mode(*ane_mode_str);
        config.prefill_ane_mode_explicit = true;
        config.prefill_ane_offload =
            (config.prefill_ane_mode != PrefillAneMode::Off);
        config.prefill_ane_offload_explicit = true;
      } else {
        std::optional<bool> ane_opt;
        read_toml_optional_bool_or_on_off(*sidecar, "prefill_ane_offload",
                                          ane_opt);
        if (ane_opt.has_value()) {
          config.prefill_ane_offload = *ane_opt;
          config.prefill_ane_offload_explicit = true;
          config.prefill_ane_mode =
              *ane_opt ? PrefillAneMode::Auto : PrefillAneMode::Off;
          config.prefill_ane_mode_explicit = false;
        } else if ((*sidecar)["prefill_engine"].value<std::string>() ==
                   std::optional<std::string>("nax_ane")) {
          config.prefill_ane_mode = PrefillAneMode::Auto;
          config.prefill_ane_offload = true;
        }
      }
    }
    if (const auto v =
            read_toml_optional_string(*sidecar, "prefill_workspace_mode")) {
      config.prefill_workspace_mode = *v;
    }
    if (const auto v = (*sidecar)["spec_search"].value<std::string>()) {
      config.spec_search = *v;
    }
    if (const auto v = (*sidecar)["sampling_contract"].value<std::string>()) {
      config.sampling_contract = *v;
    }
    read_toml_optional_rolling_prefix_cache(*sidecar, "rolling_prefix_cache",
                                            config.rolling_prefix_cache);
    if (sidecar->get("prefix_cache_gb") != nullptr) {
      read_toml_optional_double(*sidecar, "prefix_cache_gb",
                                config.prefix_cache_gb);
      config.prefix_cache_gb_explicit = config.prefix_cache_gb.has_value();
    }
    if (sidecar->get("prefix_cache_elastic_max_gb") != nullptr) {
      read_toml_optional_prefix_cache_elastic_max_gb(
          *sidecar, "prefix_cache_elastic_max_gb",
          config.prefix_cache_elastic_max_gb);
      config.prefix_cache_elastic_max_gb_explicit =
          config.prefix_cache_elastic_max_gb.has_value();
    }
    if (const auto v = (*sidecar)["vision_max_pixels"].value<std::int64_t>()) {
      config.vision_max_pixels = *v;
      config.vision_max_pixels_explicit = true;
    }
    if (const auto v = (*sidecar)["batch_mode"].value<std::string>()) {
      config.batch_mode = *v;
    }
    if (const auto v = (*sidecar)["memory_budget_bytes"].value<std::int64_t>()) {
      if (*v < 0) {
        throw std::invalid_argument(
            "TOML sidecar.memory_budget_bytes must be non-negative");
      }
      config.memory_budget_bytes = static_cast<std::uint64_t>(*v);
    }
    if (const auto v = read_toml_optional_string(*sidecar, "kv_accel_mode")) {
      config.kv_accel_mode =
          parse_serve_kv_accel_mode(*v, "TOML sidecar.kv_accel_mode");
    }
    read_toml_u32(*sidecar, "actkv_budget_tokens", config.actkv_budget_tokens,
                  "TOML sidecar");
    read_toml_u32(*sidecar, "actkv_reserve_tokens", config.actkv_reserve_tokens,
                  "TOML sidecar");
    read_toml_u32(*sidecar, "actkv_sink_pages", config.actkv_sink_pages,
                  "TOML sidecar");
    read_toml_bool_or_on_off(*sidecar, "actkv_adaptive_budget",
                             config.actkv_adaptive_budget);
    read_toml_double(*sidecar, "actkv_lrfu_decay", config.actkv_lrfu_decay);
    if (const auto v = read_toml_optional_string(*sidecar, "kvmem_disk_path")) {
      config.kvmem_disk_path = *v;
    }
    read_toml_kvmem_disk_gb(*sidecar, "kvmem_disk_gb", config.kvmem_disk_gb);
    read_toml_u32(*sidecar, "kvmem_recall_top_pages",
                  config.kvmem_recall_top_pages, "TOML sidecar");
    if (const auto v =
            read_toml_optional_string(*sidecar, "rope_scaling_mode")) {
      config.rope_scaling_mode =
          parse_serve_rope_scaling_mode(*v, "TOML sidecar.rope_scaling_mode");
    }
    read_toml_double(*sidecar, "rope_yarn_factor", config.rope_yarn_factor);
    read_toml_u32(*sidecar, "rope_yarn_original_max_position_embeddings",
                  config.rope_yarn_original_max_position_embeddings,
                  "TOML sidecar");
    read_toml_double(*sidecar, "rope_yarn_beta_fast",
                     config.rope_yarn_beta_fast);
    read_toml_double(*sidecar, "rope_yarn_beta_slow",
                     config.rope_yarn_beta_slow);
    read_toml_double(*sidecar, "rope_yarn_mscale", config.rope_yarn_mscale);
    if (const auto *sidecar_models = (*sidecar)["models"].as_table()) {
      for (const auto &[k, node] : *sidecar_models) {
        const auto *entry = node.as_table();
        if (entry == nullptr) {
          throw std::invalid_argument("TOML [sidecar.models.\"" +
                                      std::string(k.str()) +
                                      "\"] must be a table");
        }
        SidecarModelOverride ov = parse_sidecar_model_override(
            *entry, "TOML sidecar.models." + std::string(k.str()));
        config.sidecar_models[std::string(k.str())] = std::move(ov);
      }
    }
  }

  auto parse_model_entry = [&](const toml::table &entry,
                               std::string_view section,
                               std::string default_id) -> ModelServeConfig {
    ModelServeConfig m = default_model_from_serve_config(
        config, /*apply_sidecar_override=*/false);
    m.id = std::move(default_id);
    m.model_dir.clear();
    m.artifact.clear();
    m.draft_dir.clear();
    m.draft_dir_v1.clear();
    m.draft_dir_v2.clear();
    m.draft_artifact.clear();
    m.mtp_artifact.clear();
    m.engram_artifact.clear();
    m.chat_template.clear();

    if (const auto v = entry["id"].value<std::string>()) {
      m.id = *v;
    } else if (const auto v2 = entry["model_id"].value<std::string>()) {
      m.id = *v2;
    }
    if (const auto v = entry["model_dir"].value<std::string>()) {
      m.model_dir = *v;
    } else if (const auto v2 = entry["dir"].value<std::string>()) {
      m.model_dir = *v2;
    }
    apply_sidecar_model_override(m, config, /*respect_cli_overrides=*/false);

    if (const auto v = entry["provider"].value<std::string>()) {
      m.provider = *v;
    }
    if (const auto v = entry["artifact"].value<std::string>()) {
      m.artifact = *v;
    } else if (const auto v2 = entry["artifact_path"].value<std::string>()) {
      m.artifact = *v2;
    }
    if (const auto v = entry["draft_dir"].value<std::string>()) {
      m.draft_dir = *v;
    }
    if (const auto v = entry["draft_policy"].value<std::string>()) {
      m.draft_policy = v->empty() ? "auto" : *v;
    }
    if (const auto v = entry["draft_dir_v1"].value<std::string>()) {
      m.draft_dir_v1 = *v;
    }
    if (const auto v = entry["draft_dir_v2"].value<std::string>()) {
      m.draft_dir_v2 = *v;
    }
    if (const auto v = entry["draft_artifact"].value<std::string>()) {
      m.draft_artifact = *v;
    } else if (const auto v2 =
                   entry["draft_artifact_path"].value<std::string>()) {
      m.draft_artifact = *v2;
    }
    if (const auto v = entry["mtp_artifact"].value<std::string>()) {
      m.mtp_artifact = *v;
    } else if (const auto v2 =
                   entry["mtp_artifact_path"].value<std::string>()) {
      m.mtp_artifact = *v2;
    }
    if (const auto v = entry["engram_artifact"].value<std::string>()) {
      m.engram_artifact = *v;
    } else if (const auto v2 =
                   entry["engram_artifact_path"].value<std::string>()) {
      m.engram_artifact = *v2;
    }
    if (const auto v = entry["metallib_dir"].value<std::string>()) {
      m.kernel_dir = *v;
    } else if (const auto v2 = entry["kernel_dir"].value<std::string>()) {
      m.kernel_dir = *v2;
    }
    if (const auto v = entry["chat_template"].value<std::string>()) {
      m.chat_template = *v;
    }
    if (const auto v = read_toml_optional_string(entry, "lora_adapter")) {
      m.lora_adapter = *v;
    } else if (const auto v2 = read_toml_optional_string(entry, "lora")) {
      m.lora_adapter = *v2;
    }
    if (const auto v = read_toml_optional_string(entry, "lora_mode")) {
      m.lora_mode = parse_lora_mode(*v, std::string(section) + ".lora_mode");
    }
    if (const auto v = entry["max_concurrency"].value<std::int64_t>()) {
      m.max_concurrency = static_cast<std::int32_t>(*v);
    }
    if (const auto v = entry["max_context"].value<std::int64_t>()) {
      m.max_context = static_cast<std::int32_t>(*v);
    }
    if (const auto v = entry["ple_residency"].value<std::string>()) {
      m.ple_residency = *v;
    } else {
      std::optional<bool> ssd_offload;
      read_toml_optional_bool_or_on_off(entry, "ple_ssd_offload", ssd_offload);
      if (!ssd_offload.has_value()) {
        read_toml_optional_bool_or_on_off(entry, "ssd_offload", ssd_offload);
      }
      if (ssd_offload.has_value()) {
        m.ple_residency = *ssd_offload ? "mmap" : "resident";
      }
    }
    if (const auto v = entry["kv_dtype"].value<std::string>()) {
      m.kv_dtype = *v;
    }
    if (const auto v = entry["cached_states"].value<std::string>()) {
      m.cached_states = *v;
    }
    if (const auto v = entry["prefill_engine"].value<std::string>()) {
      m.prefill_engine = *v;
    }
    if (const auto v = read_toml_optional_string(entry, "prefill_linear_mode")) {
      m.prefill_linear_mode = parse_prefill_linear_mode(*v);
    }
    if (const auto v =
            read_toml_optional_string(entry, "prefill_attention_mode")) {
      m.prefill_attention_mode = parse_prefill_attention_mode(*v);
    }
    read_toml_bool_or_on_off(entry, "prefill_sparse_minference",
                             m.prefill_sparse_minference);
    read_toml_bool_or_on_off(entry, "prefill_cache_blend",
                             m.prefill_cache_blend);
    {
      if (const auto ane_mode_str =
              read_toml_optional_string(entry, "prefill_ane_mode")) {
        m.prefill_ane_mode = parse_prefill_ane_mode(*ane_mode_str);
        m.prefill_ane_mode_explicit = true;
        m.prefill_ane_offload = (m.prefill_ane_mode != PrefillAneMode::Off);
        m.prefill_ane_offload_explicit = true;
      } else {
        std::optional<bool> ane_opt;
        read_toml_optional_bool_or_on_off(entry, "prefill_ane_offload", ane_opt);
        if (ane_opt.has_value()) {
          m.prefill_ane_offload = *ane_opt;
          m.prefill_ane_offload_explicit = true;
          m.prefill_ane_mode =
              *ane_opt ? PrefillAneMode::Auto : PrefillAneMode::Off;
          m.prefill_ane_mode_explicit = false;
        } else if (entry["prefill_engine"].value<std::string>() ==
                   std::optional<std::string>("nax_ane")) {
          m.prefill_ane_mode = PrefillAneMode::Auto;
          m.prefill_ane_offload = true;
        }
      }
    }
    if (const auto v =
            read_toml_optional_string(entry, "prefill_workspace_mode")) {
      m.prefill_workspace_mode = *v;
    }
    if (const auto v = entry["spec_search"].value<std::string>()) {
      m.spec_search = *v;
    }
    if (const auto v = entry["sampling_contract"].value<std::string>()) {
      m.sampling_contract = *v;
    }
    if (const auto v = entry["spec_backend"].value<std::string>()) {
      parse_spec_backend_setting(*v, m.spec_backend, m.spec_backend_auto);
    } else if (const auto v2 =
                   entry["speculative_backend"].value<std::string>()) {
      parse_spec_backend_setting(*v2, m.spec_backend, m.spec_backend_auto);
    }
    if (const auto v = entry["draft_tokens"].value<std::int64_t>()) {
      if (*v < 0) {
        throw std::invalid_argument(std::string(section) +
                                    ".draft_tokens must be non-negative");
      }
      m.draft_tokens = static_cast<std::uint32_t>(*v);
    }
    read_toml_optional_rolling_prefix_cache(entry, "rolling_prefix_cache",
                                            m.rolling_prefix_cache);
    if (entry.get("prefix_cache_gb") != nullptr) {
      read_toml_optional_double(entry, "prefix_cache_gb", m.prefix_cache_gb);
      m.prefix_cache_gb_explicit = m.prefix_cache_gb.has_value();
    }
    if (entry.get("prefix_cache_elastic_max_gb") != nullptr) {
      read_toml_optional_prefix_cache_elastic_max_gb(
          entry, "prefix_cache_elastic_max_gb", m.prefix_cache_elastic_max_gb);
      m.prefix_cache_elastic_max_gb_explicit =
          m.prefix_cache_elastic_max_gb.has_value();
    }
    if (const auto v = entry["vision_max_pixels"].value<std::int64_t>()) {
      m.vision_max_pixels = *v;
      m.vision_max_pixels_explicit = true;
    }
    {
      std::optional<bool> nvme_spill;
      read_toml_optional_bool_or_on_off(entry, "prefix_cache_nvme_spill",
                                        nvme_spill);
      if (nvme_spill.has_value()) {
        m.prefix_cache_nvme_spill = *nvme_spill;
        m.prefix_cache_nvme_spill_explicit = true;
      }
    }
    {
      std::optional<bool> persist_shutdown;
      read_toml_optional_bool_or_on_off(entry, "prefix_cache_persist_on_shutdown",
                                        persist_shutdown);
      if (persist_shutdown.has_value()) {
        m.prefix_cache_persist_on_shutdown = *persist_shutdown;
        m.prefix_cache_persist_on_shutdown_explicit = true;
      }
    }
    if (const auto v = read_toml_optional_string(entry, "prompt_lookup")) {
      static_cast<void>(parse_prompt_lookup_mode(*v));
      m.prompt_lookup = *v;
    }
    if (const auto v = entry["max_output_tokens"].value<std::int64_t>()) {
      if (*v < 0) {
        throw std::invalid_argument(std::string(section) +
                                    ".max_output_tokens must be non-negative");
      }
      m.max_output_tokens = static_cast<std::int32_t>(*v);
    }
    read_thinking_effort_budgets(entry, m.thinking_effort_budgets, section);
    std::optional<bool> batch_mode;
    read_toml_optional_bool_or_on_off(entry, "batch_mode", batch_mode);
    if (batch_mode.has_value()) {
      m.batch_mode = *batch_mode ? "on" : "off";
    }
    if (entry.get("memory_budget_gb") != nullptr) {
      read_toml_optional_double(entry, "memory_budget_gb", m.memory_budget_gb);
      m.memory_budget_bytes = 0;
    }
    if (const auto v = entry["memory_budget_bytes"].value<std::int64_t>()) {
      if (*v < 0) {
        throw std::invalid_argument(
            std::string(section) +
            ".memory_budget_bytes must be non-negative");
      }
      m.memory_budget_bytes = static_cast<std::uint64_t>(*v);
    }
    if (const auto v = read_toml_optional_string(entry, "kv_accel_mode")) {
      m.kv_accel_mode =
          parse_serve_kv_accel_mode(*v, std::string(section) + ".kv_accel_mode");
      m.kv_accel_mode_explicit = true;
    }
    read_toml_u32(entry, "actkv_budget_tokens", m.actkv_budget_tokens, section,
                  &m.actkv_budget_tokens_explicit);
    read_toml_u32(entry, "actkv_reserve_tokens", m.actkv_reserve_tokens,
                  section, &m.actkv_reserve_tokens_explicit);
    read_toml_u32(entry, "actkv_sink_pages", m.actkv_sink_pages, section,
                  &m.actkv_sink_pages_explicit);
    {
      std::optional<bool> adaptive_opt;
      read_toml_optional_bool_or_on_off(entry, "actkv_adaptive_budget",
                                        adaptive_opt);
      if (adaptive_opt.has_value()) {
        m.actkv_adaptive_budget = *adaptive_opt;
        m.actkv_adaptive_budget_explicit = true;
      }
    }
    read_toml_double(entry, "actkv_lrfu_decay", m.actkv_lrfu_decay,
                     &m.actkv_lrfu_decay_explicit);
    if (const auto v = read_toml_optional_string(entry, "kvmem_disk_path")) {
      m.kvmem_disk_path = *v;
      m.kvmem_disk_path_explicit = true;
    }
    read_toml_kvmem_disk_gb(entry, "kvmem_disk_gb", m.kvmem_disk_gb,
                            &m.kvmem_disk_gb_explicit);
    read_toml_u32(entry, "kvmem_recall_top_pages", m.kvmem_recall_top_pages,
                  section, &m.kvmem_recall_top_pages_explicit);
    if (const auto v = read_toml_optional_string(entry, "rope_scaling_mode")) {
      m.rope_scaling_mode = parse_serve_rope_scaling_mode(
          *v, std::string(section) + ".rope_scaling_mode");
      m.rope_scaling_mode_explicit = true;
    }
    read_toml_double(entry, "rope_yarn_factor", m.rope_yarn_factor,
                     &m.rope_yarn_factor_explicit);
    read_toml_u32(entry, "rope_yarn_original_max_position_embeddings",
                  m.rope_yarn_original_max_position_embeddings, section,
                  &m.rope_yarn_original_max_position_embeddings_explicit);
    read_toml_double(entry, "rope_yarn_beta_fast", m.rope_yarn_beta_fast,
                     &m.rope_yarn_beta_fast_explicit);
    read_toml_double(entry, "rope_yarn_beta_slow", m.rope_yarn_beta_slow,
                     &m.rope_yarn_beta_slow_explicit);
    read_toml_double(entry, "rope_yarn_mscale", m.rope_yarn_mscale,
                     &m.rope_yarn_mscale_explicit);
    read_toml_bool_or_on_off(entry, "pinned", m.pinned);
    if (m.model_dir.empty()) {
      throw std::invalid_argument(std::string(section) +
                                  " entry is missing required 'model_dir'");
    }
    return m;
  };

  if (const auto *models_node = tbl.get("models")) {
    if (const auto *models_arr = models_node->as_array()) {
      for (const auto &item : *models_arr) {
        const auto *entry = item.as_table();
        if (entry == nullptr) {
          throw std::invalid_argument("TOML [[models]] elements must be tables");
        }
        config.models.push_back(
            parse_model_entry(*entry, "TOML [[models]]", {}));
      }
    } else if (const auto *models_tbl = models_node->as_table()) {
      for (const auto &[k, node] : *models_tbl) {
        const auto *entry = node.as_table();
        if (entry == nullptr) {
          throw std::invalid_argument("TOML [models.\"" + std::string(k.str()) +
                                      "\"] must be a table");
        }
        const std::string key_id(k.str());
        const bool has_dir =
            entry->get("model_dir") != nullptr || entry->get("dir") != nullptr;
        if (has_dir) {
          config.models.push_back(
              parse_model_entry(*entry, "TOML models." + key_id, key_id));
        } else {
          config.model_overrides[key_id] =
              parse_sidecar_model_override(*entry, "TOML models." + key_id);
        }
      }
    } else {
      throw std::invalid_argument(
          "TOML 'models' must be an array of tables or a table");
    }
  }

  if (!base_dir.empty()) {
    config.model_dir = resolve_relative_to_base(config.model_dir, base_dir);
    config.draft_dir = resolve_relative_to_base(config.draft_dir, base_dir);
    config.draft_dir_v1 =
        resolve_relative_to_base(config.draft_dir_v1, base_dir);
    config.draft_dir_v2 =
        resolve_relative_to_base(config.draft_dir_v2, base_dir);
    config.artifact = resolve_relative_to_base(config.artifact, base_dir);
    config.draft_artifact =
        resolve_relative_to_base(config.draft_artifact, base_dir);
    config.mtp_artifact =
        resolve_relative_to_base(config.mtp_artifact, base_dir);
    config.engram_artifact =
        resolve_relative_to_base(config.engram_artifact, base_dir);
    config.kernel_dir = resolve_relative_to_base(config.kernel_dir, base_dir);
    config.chat_template =
        resolve_relative_to_base(config.chat_template, base_dir);
    config.lora_adapter =
        resolve_relative_to_base(config.lora_adapter, base_dir);
    for (auto &m : config.models) {
      m.model_dir = resolve_relative_to_base(m.model_dir, base_dir);
      m.draft_dir = resolve_relative_to_base(m.draft_dir, base_dir);
      m.draft_dir_v1 = resolve_relative_to_base(m.draft_dir_v1, base_dir);
      m.draft_dir_v2 = resolve_relative_to_base(m.draft_dir_v2, base_dir);
      m.artifact = resolve_relative_to_base(m.artifact, base_dir);
      m.draft_artifact = resolve_relative_to_base(m.draft_artifact, base_dir);
      m.mtp_artifact = resolve_relative_to_base(m.mtp_artifact, base_dir);
      m.engram_artifact = resolve_relative_to_base(m.engram_artifact, base_dir);
      m.kernel_dir = resolve_relative_to_base(m.kernel_dir, base_dir);
      m.chat_template = resolve_relative_to_base(m.chat_template, base_dir);
      m.lora_adapter = resolve_relative_to_base(m.lora_adapter, base_dir);
    }
  }
  expand_serve_config_paths(config);
}

void load_serve_toml_file(const std::string &path, ServeConfig &config) {
  const std::string expanded_path = expand_user_path(path);
  toml::table tbl;
  try {
    tbl = toml::parse_file(expanded_path);
  } catch (const toml::parse_error &err) {
    throw std::runtime_error("failed to parse TOML config '" + expanded_path +
                             "': " + std::string(err.description()));
  }
  apply_serve_toml_table(tbl, config);
}

ServeConfig parse_serve_toml_string(std::string_view toml_text,
                                    const std::filesystem::path &base_dir) {
  toml::table tbl;
  try {
    tbl = toml::parse(toml_text);
  } catch (const toml::parse_error &err) {
    const auto &beg = err.source().begin;
    throw std::invalid_argument(
        "TOML parse error at line " + std::to_string(beg.line) + ", column " +
        std::to_string(beg.column) + ": " + std::string(err.description()));
  }
  ServeConfig config;
  apply_serve_toml_table(tbl, config, base_dir);
  validate_serve_config(config);
  return config;
}

std::string serialize_serve_config_to_toml(const ServeConfig &config) {
  std::ostringstream out;
  out << "# Generated by ninfer-metal-serve\n\n";
  out << "[server]\n";
  out << "host = " << escape_toml_string(config.host) << "\n";
  out << "port = " << config.port << "\n";
  if (!config.api_key.empty()) {
    out << "api_key = " << escape_toml_string(config.api_key) << "\n";
  }
  out << "cors = " << (config.cors ? "true" : "false") << "\n";
  out << "allow_empty = " << (config.allow_empty ? "true" : "false") << "\n";
  if (config.allow_unauthenticated_lan) {
    out << "allow_unauthenticated_lan = true\n";
  }
  out << "explicit_providers_only = "
      << (config.explicit_providers_only ? "true" : "false") << "\n";
  out << "clamp_max_tokens = " << (config.clamp_max_tokens ? "true" : "false")
      << "\n";
  out << "clamp_sampling_params = "
      << (config.clamp_sampling_params ? "true" : "false") << "\n";
  out << "unsupported_media_policy = "
      << escape_toml_string(
             unsupported_media_policy_to_string(config.unsupported_media_policy))
      << "\n";
  out << "strict_json_schema_policy = "
      << escape_toml_string(strict_json_schema_policy_to_string(
             config.strict_json_schema_policy))
      << "\n";
  out << "sse_keepalive_mode = " << escape_toml_string(config.sse_keepalive_mode)
      << "\n";
  out << "max_audio_upload_mb = " << config.max_audio_upload_mb << "\n";
  if (!config.server_aliases.empty()) {
    out << "server_aliases = [";
    for (std::size_t i = 0; i < config.server_aliases.size(); ++i) {
      if (i > 0) out << ", ";
      out << escape_toml_string(config.server_aliases[i]);
    }
    out << "]\n";
  }
  if (config.memory_budget_gb.has_value()) {
    out << "memory_budget_gb = " << *config.memory_budget_gb << "\n";
  }
  if (config.server_memory_budget_bytes > 0) {
    out << "memory_budget_bytes = " << config.server_memory_budget_bytes << "\n";
  }
  if (!config.fast_model.empty()) {
    out << "\n[routing]\n";
    out << "fast_model = " << escape_toml_string(config.fast_model) << "\n";
  }

  out << "\n[engine]\n";
  out << "max_concurrency = " << config.max_concurrency << "\n";
  out << "max_context = " << config.max_context << "\n";
  if (config.max_output_tokens > 0) {
    out << "max_output_tokens = " << config.max_output_tokens << "\n";
  }
  out << "kv_dtype = " << escape_toml_string(config.kv_dtype) << "\n";
  out << "ple_residency = " << escape_toml_string(config.ple_residency) << "\n";
  if (config.cached_states != "exact") {
    out << "cached_states = " << escape_toml_string(config.cached_states) << "\n";
  }
  out << "prefill_engine = " << escape_toml_string(config.prefill_engine)
      << "\n";
  out << "prefill_linear_mode = "
      << escape_toml_string(
             prefill_linear_mode_to_string(config.prefill_linear_mode))
      << "\n";
  out << "prefill_attention_mode = "
      << escape_toml_string(
             prefill_attention_mode_to_string(config.prefill_attention_mode))
      << "\n";
  out << "prefill_sparse_minference = "
      << (config.prefill_sparse_minference ? "true" : "false") << "\n";
  out << "prefill_cache_blend = "
      << (config.prefill_cache_blend ? "true" : "false") << "\n";
  out << "prefill_ane_mode = "
      << escape_toml_string(prefill_ane_mode_to_string(config.prefill_ane_mode))
      << "\n";
  out << "prefill_workspace_mode = "
      << escape_toml_string(config.prefill_workspace_mode) << "\n";
  out << "spec_search = " << escape_toml_string(config.spec_search) << "\n";
  out << "sampling_contract = " << escape_toml_string(config.sampling_contract)
      << "\n";
  if (config.rolling_prefix_cache.has_value()) {
    out << "rolling_prefix_cache = "
        << (*config.rolling_prefix_cache ? "true" : "false") << "\n";
  }
  if (config.prefix_cache_gb.has_value()) {
    out << "prefix_cache_gb = " << *config.prefix_cache_gb << "\n";
  }
  if (config.prefix_cache_elastic_max_gb.has_value()) {
    if (is_auto_kvmem_gb(*config.prefix_cache_elastic_max_gb)) {
      out << "prefix_cache_elastic_max_gb = \"auto\"\n";
    } else {
      out << "prefix_cache_elastic_max_gb = "
          << *config.prefix_cache_elastic_max_gb << "\n";
    }
  }
  if (config.vision_max_pixels.has_value()) {
    out << "vision_max_pixels = " << *config.vision_max_pixels << "\n";
  }
  out << "prefix_cache_nvme_spill = "
      << (config.prefix_cache_nvme_spill ? "true" : "false") << "\n";
  out << "prefix_cache_persist_on_shutdown = "
      << (config.prefix_cache_persist_on_shutdown ? "true" : "false") << "\n";
  if (config.chunked_prefill.has_value()) {
    out << "chunked_prefill = " << (*config.chunked_prefill ? "true" : "false")
        << "\n";
  }
  if (config.prefill_chunk_size.has_value()) {
    out << "prefill_chunk_size = " << *config.prefill_chunk_size << "\n";
  }
  out << "concurrent_priority = "
      << escape_toml_string(config.concurrent_priority) << "\n";
  out << "long_prompt_handling = "
      << escape_toml_string(config.long_prompt_handling) << "\n";
  out << "idle_timeout_seconds = " << config.idle_timeout_seconds << "\n";
  out << "memory_guard_enabled = "
      << (config.memory_guard_enabled ? "true" : "false") << "\n";
  out << "memory_guard_tier = "
      << escape_toml_string(config.memory_guard_tier) << "\n";
  if (config.memory_guard_custom_ceiling_gb.has_value()) {
    out << "memory_guard_custom_ceiling_gb = "
        << *config.memory_guard_custom_ceiling_gb << "\n";
  }
  out << "auto_restore_cooldown_seconds = "
      << config.auto_restore_cooldown_seconds << "\n";
  out << "initial_cache_blocks = " << config.initial_cache_blocks << "\n";
  out << "embedding_batch_size = " << config.embedding_batch_size << "\n";
  out << "kv_accel_mode = "
      << escape_toml_string(kv_accel_mode_to_string(config.kv_accel_mode))
      << "\n";
  if (!config.kvmem_disk_path.empty()) {
    out << "kvmem_disk_path = " << escape_toml_string(config.kvmem_disk_path)
        << "\n";
  }
  out << "kvmem_disk_gb = " << config.kvmem_disk_gb << "\n";
  out << "ssd_cache_mode = " << escape_toml_string(config.ssd_cache_mode)
      << "\n";
  out << "kv_hot_idle_demote_seconds = " << config.kv_hot_idle_demote_seconds
      << "\n";
  out << "kv_cold_ttl_seconds = " << config.kv_cold_ttl_seconds << "\n";
  out << "kv_cold_ttl_include_pinned = "
      << (config.kv_cold_ttl_include_pinned ? "true" : "false") << "\n";
  out << "rope_scaling_mode = "
      << escape_toml_string(rope_scaling_mode_to_string(config.rope_scaling_mode))
      << "\n";
  if (config.rope_yarn_factor > 0.0) {
    out << "rope_yarn_factor = " << config.rope_yarn_factor << "\n";
  }

  if (!config.thinking_effort_budgets.empty()) {
    out << "\n[engine.thinking_effort_budgets]\n";
    for (const auto &[tier, budget] : config.thinking_effort_budgets) {
      out << tier << " = " << budget << "\n";
    }
  }

  for (const auto &vol : config.ssd_cache_volumes) {
    out << "\n[[ssd_cache_volumes]]\n";
    out << "path = " << escape_toml_string(vol.path) << "\n";
    out << "priority = " << vol.priority << "\n";
    out << "enabled = " << (vol.enabled ? "true" : "false") << "\n";
    if (vol.max_gb.has_value()) {
      out << "max_gb = " << *vol.max_gb << "\n";
    }
  }

  out << "\n[speculative]\n";
  out << "backend = "
      << escape_toml_string(
             spec_backend_name(config.spec_backend, config.spec_backend_auto))
      << "\n";
  out << "draft_tokens = " << config.draft_tokens << "\n";
  out << "prompt_lookup = " << escape_toml_string(config.prompt_lookup) << "\n";
  if (!config.draft_dir.empty()) {
    out << "draft_dir = " << escape_toml_string(config.draft_dir) << "\n";
  }
  if (!config.draft_policy.empty() && config.draft_policy != "auto") {
    out << "draft_policy = " << escape_toml_string(config.draft_policy) << "\n";
  }
  if (!config.draft_dir_v1.empty()) {
    out << "draft_dir_v1 = " << escape_toml_string(config.draft_dir_v1) << "\n";
  }
  if (!config.draft_dir_v2.empty()) {
    out << "draft_dir_v2 = " << escape_toml_string(config.draft_dir_v2) << "\n";
  }
  if (!config.draft_artifact.empty()) {
    out << "draft_artifact = " << escape_toml_string(config.draft_artifact)
        << "\n";
  }

  if (!config.models.empty()) {
    for (const auto &m : config.models) {
      out << "\n[[models]]\n";
      if (!m.id.empty()) {
        out << "id = " << escape_toml_string(m.id) << "\n";
      }
      out << "model_dir = " << escape_toml_string(m.model_dir) << "\n";
      if (!m.provider.empty() && m.provider != "auto") {
        out << "provider = " << escape_toml_string(m.provider) << "\n";
      }
      if (!m.artifact.empty()) {
        out << "artifact = " << escape_toml_string(m.artifact) << "\n";
      }
      if (!m.chat_template.empty()) {
        out << "chat_template = " << escape_toml_string(m.chat_template) << "\n";
      }
      if (!m.lora_adapter.empty()) {
        out << "lora_adapter = " << escape_toml_string(m.lora_adapter) << "\n";
        out << "lora_mode = " << escape_toml_string(m.lora_mode) << "\n";
      }
      out << "max_concurrency = " << m.max_concurrency << "\n";
      out << "max_context = " << m.max_context << "\n";
      if (m.max_output_tokens > 0) {
        out << "max_output_tokens = " << m.max_output_tokens << "\n";
      }
      out << "kv_dtype = " << escape_toml_string(m.kv_dtype) << "\n";
      out << "spec_backend = "
          << escape_toml_string(
                 spec_backend_name(m.spec_backend, m.spec_backend_auto))
          << "\n";
      out << "draft_tokens = " << m.draft_tokens << "\n";
      out << "prompt_lookup = " << escape_toml_string(m.prompt_lookup) << "\n";
      if (m.rolling_prefix_cache.has_value()) {
        out << "rolling_prefix_cache = "
            << (*m.rolling_prefix_cache ? "true" : "false") << "\n";
      }
      if (m.prefix_cache_gb.has_value()) {
        out << "prefix_cache_gb = " << *m.prefix_cache_gb << "\n";
      }
      if (m.prefix_cache_elastic_max_gb.has_value()) {
        if (is_auto_kvmem_gb(*m.prefix_cache_elastic_max_gb)) {
          out << "prefix_cache_elastic_max_gb = \"auto\"\n";
        } else {
          out << "prefix_cache_elastic_max_gb = "
              << *m.prefix_cache_elastic_max_gb << "\n";
        }
      }
      if (m.vision_max_pixels.has_value()) {
        out << "vision_max_pixels = " << *m.vision_max_pixels << "\n";
      }
      out << "prefix_cache_nvme_spill = "
          << (m.prefix_cache_nvme_spill ? "true" : "false") << "\n";
      out << "prefix_cache_persist_on_shutdown = "
          << (m.prefix_cache_persist_on_shutdown ? "true" : "false") << "\n";
      if (m.memory_budget_gb.has_value()) {
        out << "memory_budget_gb = " << *m.memory_budget_gb << "\n";
      }
      out << "kv_accel_mode = "
          << escape_toml_string(kv_accel_mode_to_string(m.kv_accel_mode))
          << "\n";
      if (m.kvmem_disk_gb_explicit || !is_auto_kvmem_gb(m.kvmem_disk_gb)) {
        out << "kvmem_disk_gb = " << m.kvmem_disk_gb << "\n";
      }
      if (!m.kvmem_disk_path.empty()) {
        out << "kvmem_disk_path = " << escape_toml_string(m.kvmem_disk_path)
            << "\n";
      }
      out << "rope_scaling_mode = "
          << escape_toml_string(rope_scaling_mode_to_string(m.rope_scaling_mode))
          << "\n";
      if (m.pinned) {
        out << "pinned = true\n";
      }
      if (m.rope_yarn_factor > 0.0) {
        out << "rope_yarn_factor = " << m.rope_yarn_factor << "\n";
      }
    }
  } else if (!config.model_dir.empty()) {
    out << "\n[model]\n";
    out << "model_dir = " << escape_toml_string(config.model_dir) << "\n";
    if (!config.model_id.empty()) {
      out << "model_id = " << escape_toml_string(config.model_id) << "\n";
    }
    if (!config.artifact.empty()) {
      out << "artifact = " << escape_toml_string(config.artifact) << "\n";
    }
    if (!config.chat_template.empty()) {
      out << "chat_template = " << escape_toml_string(config.chat_template)
          << "\n";
    }
  }

  return out.str();
}

static void
normalize_legacy_kvmem_disk_gb_for_startup(ServeConfig &config) {
  const SsdCachePoolPlan pool_plan = resolve_ssd_cache_pool_plan(config);
  const auto exceeds_pool = [&](double gb) -> bool {
    return gb > 0.0 && std::isfinite(gb) &&
           (pool_plan.mode == "off" || pool_plan.total_quota_bytes == 0ULL ||
            gb > pool_plan.total_quota_gb + 1e-6);
  };
  for (auto &m : config.models) {
    if (!exceeds_pool(m.kvmem_disk_gb)) {
      continue;
    }
    const std::string label =
        m.id.empty() ? resolve_model_id(m) : m.id;
    std::cerr << "[ninfer-metal-serve] [WARN] Legacy startup config for model '"
              << label << "' sets kvmem_disk_gb=" << std::fixed
              << std::setprecision(2) << m.kvmem_disk_gb
              << " GiB, which is incompatible with shared SSD cache pool ("
              << pool_plan.mode << ", " << pool_plan.total_quota_gb
              << " GiB); falling back to kvmem_disk_gb=-1 (auto).\n";
    m.kvmem_disk_gb = -1.0;
    m.kvmem_disk_gb_explicit = false;
  }
  if (config.models.empty() && !config.model_dir.empty() &&
      exceeds_pool(config.kvmem_disk_gb)) {
    std::cerr << "[ninfer-metal-serve] [WARN] Legacy startup config sets "
              << "kvmem_disk_gb=" << std::fixed << std::setprecision(2)
              << config.kvmem_disk_gb
              << " GiB, which is incompatible with shared SSD cache pool ("
              << pool_plan.mode << ", " << pool_plan.total_quota_gb
              << " GiB); falling back to kvmem_disk_gb=-1 (auto).\n";
    config.kvmem_disk_gb = -1.0;
  }
}

ServeConfig parse_serve_config(int argc, char **argv) {
  ServeConfig config;
  if (const char *path = std::getenv("MIV_MODEL_FALLBACK_FILE"))
    config.model_fallback_file = path;

  // Pass 1: discover --config / --no-default-config / --version / --help first
  // so CLI flags always override TOML regardless of argument ordering.
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--version") {
      config.show_version = true;
      return config;
    }
    if (arg == "--help" || arg == "-h") {
      config.show_help = true;
      return config;
    }
    if (arg == "--no-default-config") {
      config.no_default_config = true;
    } else if (arg == "--config") {
      if (i + 1 >= argc) {
        throw std::invalid_argument("--config requires a path");
      }
      config.config_path = argv[++i];
    } else if (arg.starts_with("--config=")) {
      config.config_path = std::string(arg.substr(9));
    }
  }

  if (!config.config_path.empty()) {
    config.config_path = expand_user_path(config.config_path);
    load_serve_toml_file(config.config_path, config);
  } else if (!config.no_default_config) {
    if (const auto auto_cfg = discover_default_serve_config_path();
        auto_cfg.has_value()) {
      config.config_path = *auto_cfg;
      config.config_auto_discovered = true;
      load_serve_toml_file(config.config_path, config);
    }
  }

  std::string library_file;
  std::vector<std::string> cli_model_dirs;
  std::vector<std::string> cli_providers_dirs;
  struct CliModelOverrides {
    bool provider = false;
    bool artifact = false;
    bool draft_dir = false;
    bool draft_policy = false;
    bool draft_dir_v1 = false;
    bool draft_dir_v2 = false;
    bool draft_artifact = false;
    bool mtp_artifact = false;
    bool engram_artifact = false;
    bool kernel_dir = false;
    bool chat_template = false;
    bool model_id = false;
    bool lora_adapter = false;
    bool lora_mode = false;
    bool max_concurrency = false;
    bool max_context = false;
    bool kv_dtype = false;
    bool ple_residency = false;
    bool cached_states = false;
    bool spec_backend = false;
    bool draft_tokens = false;
    bool rolling_prefix_cache = false;
    bool prefix_cache_gb = false;
    bool prefix_cache_elastic_max_gb = false;
    bool vision_max_pixels = false;
    bool sampling_contract = false;
    bool prefill_linear_mode = false;
    bool prefill_attention_mode = false;
    bool prefill_sparse_minference = false;
    bool prefill_cache_blend = false;
    bool prefill_ane_mode = false;
    bool prefill_ane_offload = false;
    bool prefill_workspace_mode = false;
    bool kv_accel_mode = false;
    bool actkv_budget_tokens = false;
    bool actkv_reserve_tokens = false;
    bool actkv_sink_pages = false;
    bool actkv_adaptive_budget = false;
    bool actkv_lrfu_decay = false;
    bool kvmem_disk_path = false;
    bool kvmem_disk_gb = false;
    bool kvmem_recall_top_pages = false;
    bool rope_scaling_mode = false;
    bool rope_yarn_factor = false;
    bool rope_yarn_original_max_position_embeddings = false;
    bool rope_yarn_beta_fast = false;
    bool rope_yarn_beta_slow = false;
    bool rope_yarn_mscale = false;
    bool prompt_lookup = false;
    bool prefix_cache_nvme_spill = false;
    bool prefix_cache_persist_on_shutdown = false;
    bool max_output_tokens = false;
  } cli_overrides;

  struct EnvKvAccelOverrides {
    bool kv_accel_mode = false;
    bool actkv_budget_tokens = false;
    bool actkv_reserve_tokens = false;
    bool actkv_sink_pages = false;
    bool actkv_adaptive_budget = false;
    bool actkv_lrfu_decay = false;
    bool kvmem_disk_path = false;
    bool kvmem_disk_gb = false;
    bool kvmem_recall_top_pages = false;
    bool rope_scaling_mode = false;
    bool rope_yarn_factor = false;
    bool rope_yarn_original_max_position_embeddings = false;
    bool rope_yarn_beta_fast = false;
    bool rope_yarn_beta_slow = false;
    bool rope_yarn_mscale = false;
  } env_kv_accel;

  // Apply NINFER_PREFILL_* environment overrides on top of TOML (and before
  // CLI flags, so CLI > env > TOML > defaults).
  if (const char *env = std::getenv("NINFER_PREFILL_LINEAR_MODE");
      env && *env) {
    config.prefill_linear_mode = parse_prefill_linear_mode(env);
    cli_overrides.prefill_linear_mode = true;
    config.cli_prefill_linear_mode_override = true;
  }
  if (const char *env = std::getenv("NINFER_PREFILL_ATTENTION_MODE");
      env && *env) {
    config.prefill_attention_mode = parse_prefill_attention_mode(env);
    cli_overrides.prefill_attention_mode = true;
    config.cli_prefill_attention_mode_override = true;
  }
  if (const char *env = std::getenv("NINFER_PREFILL_SPARSE_MINFERENCE");
      env && *env) {
    config.prefill_sparse_minference =
        parse_on_off(env, "NINFER_PREFILL_SPARSE_MINFERENCE");
    cli_overrides.prefill_sparse_minference = true;
    config.cli_prefill_sparse_minference_override = true;
  }
  if (const char *env = std::getenv("NINFER_PREFILL_CACHE_BLEND");
      env && *env) {
    config.prefill_cache_blend = parse_on_off(env, "NINFER_PREFILL_CACHE_BLEND");
    cli_overrides.prefill_cache_blend = true;
    config.cli_prefill_cache_blend_override = true;
  }
  if (const char *env = std::getenv("NINFER_PREFILL_ANE_MODE"); env && *env) {
    config.prefill_ane_mode = parse_prefill_ane_mode(env);
    config.prefill_ane_mode_explicit = true;
    config.prefill_ane_offload =
        (config.prefill_ane_mode != PrefillAneMode::Off);
    config.prefill_ane_offload_explicit = true;
    cli_overrides.prefill_ane_mode = true;
    cli_overrides.prefill_ane_offload = true;
    config.cli_prefill_ane_mode_override = true;
    config.cli_prefill_ane_offload_override = true;
  } else if (const char *env = std::getenv("NINFER_PREFILL_ANE_OFFLOAD");
             env && *env) {
    config.prefill_ane_offload = parse_on_off(env, "NINFER_PREFILL_ANE_OFFLOAD");
    config.prefill_ane_offload_explicit = true;
    config.prefill_ane_mode =
        config.prefill_ane_offload ? PrefillAneMode::Auto : PrefillAneMode::Off;
    config.prefill_ane_mode_explicit = false;
    cli_overrides.prefill_ane_mode = true;
    cli_overrides.prefill_ane_offload = true;
    config.cli_prefill_ane_mode_override = true;
    config.cli_prefill_ane_offload_override = true;
  }

  // Apply global NINFER_KV_ACCEL_* / NINFER_ACTKV_* / NINFER_KVMEM_* env
  // defaults on top of global TOML ([engine]/[sidecar]), while preserving
  // explicit per-model TOML settings ([models.<id>] / [[models]] /
  // [sidecar.models.<id>]). Explicit CLI flags still override everything below.
  if (const char *env = std::getenv("NINFER_KV_ACCEL_MODE"); env && *env) {
    config.kv_accel_mode =
        parse_serve_kv_accel_mode(env, "NINFER_KV_ACCEL_MODE");
    env_kv_accel.kv_accel_mode = true;
  }
  if (const char *env = std::getenv("NINFER_ACTKV_BUDGET_TOKENS");
      env && *env) {
    config.actkv_budget_tokens =
        parse_u32_arg(env, "NINFER_ACTKV_BUDGET_TOKENS");
    env_kv_accel.actkv_budget_tokens = true;
  }
  if (const char *env = std::getenv("NINFER_ACTKV_RESERVE_TOKENS");
      env && *env) {
    config.actkv_reserve_tokens =
        parse_u32_arg(env, "NINFER_ACTKV_RESERVE_TOKENS");
    env_kv_accel.actkv_reserve_tokens = true;
  }
  if (const char *env = std::getenv("NINFER_ACTKV_SINK_PAGES"); env && *env) {
    config.actkv_sink_pages = parse_u32_arg(env, "NINFER_ACTKV_SINK_PAGES");
    env_kv_accel.actkv_sink_pages = true;
  }
  if (const char *env = std::getenv("NINFER_ACTKV_ADAPTIVE_BUDGET");
      env && *env) {
    config.actkv_adaptive_budget =
        parse_on_off(env, "NINFER_ACTKV_ADAPTIVE_BUDGET");
    env_kv_accel.actkv_adaptive_budget = true;
  }
  if (const char *env = std::getenv("NINFER_ACTKV_LRFU_DECAY"); env && *env) {
    config.actkv_lrfu_decay = parse_double_arg(env, "NINFER_ACTKV_LRFU_DECAY");
    env_kv_accel.actkv_lrfu_decay = true;
  }
  if (const char *env = std::getenv("NINFER_KVMEM_DISK_PATH"); env && *env) {
    config.kvmem_disk_path = env;
    env_kv_accel.kvmem_disk_path = true;
  }
  if (const char *env = std::getenv("NINFER_PREFIX_CACHE_ELASTIC_MAX_GB");
      env && *env) {
    config.prefix_cache_elastic_max_gb = parse_prefix_cache_elastic_max_gb_arg(
        env, "NINFER_PREFIX_CACHE_ELASTIC_MAX_GB");
    config.prefix_cache_elastic_max_gb_explicit = true;
  }
  if (const char *env = std::getenv("NINFER_KVMEM_DISK_GB"); env && *env) {
    config.kvmem_disk_gb = parse_kvmem_disk_gb_arg(env, "NINFER_KVMEM_DISK_GB");
    env_kv_accel.kvmem_disk_gb = true;
  }
  if (const char *env = std::getenv("NINFER_SSD_CACHE_MODE"); env && *env) {
    config.ssd_cache_mode =
        parse_ssd_cache_mode_str(env, "NINFER_SSD_CACHE_MODE");
  }
  if (const char *env = std::getenv("NINFER_SSD_CACHE_VOLUMES_JSON");
      env && *env) {
    config.ssd_cache_volumes =
        parse_ssd_cache_volumes_json_str(env, "NINFER_SSD_CACHE_VOLUMES_JSON");
  }
  if (const char *env = std::getenv("NINFER_KV_HOT_IDLE_DEMOTE_SECONDS");
      env && *env) {
    config.kv_hot_idle_demote_seconds =
        parse_u64_arg(env, "NINFER_KV_HOT_IDLE_DEMOTE_SECONDS");
  }
  if (const char *env = std::getenv("NINFER_KV_COLD_TTL_SECONDS");
      env && *env) {
    config.kv_cold_ttl_seconds =
        parse_u64_arg(env, "NINFER_KV_COLD_TTL_SECONDS");
  }
  if (const char *env = std::getenv("NINFER_KV_COLD_TTL_INCLUDE_PINNED");
      env && *env) {
    config.kv_cold_ttl_include_pinned =
        parse_on_off(env, "NINFER_KV_COLD_TTL_INCLUDE_PINNED");
  }
  if (const char *env = std::getenv("NINFER_KVMEM_RECALL_TOP_PAGES");
      env && *env) {
    config.kvmem_recall_top_pages =
        parse_u32_arg(env, "NINFER_KVMEM_RECALL_TOP_PAGES");
    env_kv_accel.kvmem_recall_top_pages = true;
  }
  if (const char *env = std::getenv("NINFER_ROPE_SCALING_MODE"); env && *env) {
    config.rope_scaling_mode =
        parse_serve_rope_scaling_mode(env, "NINFER_ROPE_SCALING_MODE");
    env_kv_accel.rope_scaling_mode = true;
  }
  if (const char *env = std::getenv("NINFER_ROPE_YARN_FACTOR"); env && *env) {
    config.rope_yarn_factor = parse_double_arg(env, "NINFER_ROPE_YARN_FACTOR");
    env_kv_accel.rope_yarn_factor = true;
  }
  if (const char *env =
          std::getenv("NINFER_ROPE_YARN_ORIGINAL_MAX_POSITION_EMBEDDINGS");
      env && *env) {
    config.rope_yarn_original_max_position_embeddings = parse_u32_arg(
        env, "NINFER_ROPE_YARN_ORIGINAL_MAX_POSITION_EMBEDDINGS");
    env_kv_accel.rope_yarn_original_max_position_embeddings = true;
  }
  if (const char *env = std::getenv("NINFER_ROPE_YARN_BETA_FAST");
      env && *env) {
    config.rope_yarn_beta_fast =
        parse_double_arg(env, "NINFER_ROPE_YARN_BETA_FAST");
    env_kv_accel.rope_yarn_beta_fast = true;
  }
  if (const char *env = std::getenv("NINFER_ROPE_YARN_BETA_SLOW");
      env && *env) {
    config.rope_yarn_beta_slow =
        parse_double_arg(env, "NINFER_ROPE_YARN_BETA_SLOW");
    env_kv_accel.rope_yarn_beta_slow = true;
  }
  if (const char *env = std::getenv("NINFER_ROPE_YARN_MSCALE"); env && *env) {
    config.rope_yarn_mscale = parse_double_arg(env, "NINFER_ROPE_YARN_MSCALE");
    env_kv_accel.rope_yarn_mscale = true;
  }

  std::optional<PrefillAneMode> cli_ane_mode_val;
  std::optional<bool> cli_ane_offload_val;

  // Pass 2: apply all CLI flags on top of TOML values.
  for (int i = 1; i < argc; ++i) {
    std::string_view raw(argv[i]);
    std::string_view flag = raw;
    std::optional<std::string_view> inline_value;
    if (raw.starts_with("--")) {
      const std::size_t eq = raw.find('=');
      if (eq != std::string_view::npos) {
        flag = raw.substr(0, eq);
        inline_value = raw.substr(eq + 1);
      }
    }

    const auto next_val = [&]() -> std::string_view {
      if (inline_value.has_value()) {
        return *inline_value;
      }
      if (i + 1 >= argc) {
        throw std::invalid_argument(std::string(flag) + " requires a value");
      }
      return std::string_view(argv[++i]);
    };

    if (flag == "--config") {
      (void)next_val();
    } else if (flag == "--no-default-config") {
      config.no_default_config = true;
    } else if (flag == "--model-overrides") {
      library_file = std::string(next_val());
    } else if (flag == "--explicit-providers-only") {
      config.explicit_providers_only = true;
    } else if (flag == "--allow-empty") {
      config.allow_empty = true;
    } else if (flag == "--allow-unauthenticated-lan") {
      config.allow_unauthenticated_lan = true;
    } else if (flag == "--describe-models") {
      config.describe_models = true;
    } else if (flag == "--model-dir") {
      cli_model_dirs.emplace_back(next_val());
    } else if (flag == "--providers-dir") {
      cli_providers_dirs.emplace_back(next_val());
    } else if (flag == "--provider") {
      config.provider = std::string(next_val());
      cli_overrides.provider = true;
    } else if (flag == "--artifact") {
      config.artifact = std::string(next_val());
      cli_overrides.artifact = true;
      config.cli_artifact_override = true;
    } else if (flag == "--draft-dir") {
      config.draft_dir = std::string(next_val());
      cli_overrides.draft_dir = true;
      config.cli_draft_dir_override = true;
    } else if (flag == "--draft-policy") {
      config.draft_policy = std::string(next_val());
      cli_overrides.draft_policy = true;
      config.cli_draft_policy_override = true;
    } else if (flag == "--draft-dir-v1") {
      config.draft_dir_v1 = std::string(next_val());
      cli_overrides.draft_dir_v1 = true;
      config.cli_draft_dir_v1_override = true;
    } else if (flag == "--draft-dir-v2") {
      config.draft_dir_v2 = std::string(next_val());
      cli_overrides.draft_dir_v2 = true;
      config.cli_draft_dir_v2_override = true;
    } else if (flag == "--draft-artifact") {
      config.draft_artifact = std::string(next_val());
      cli_overrides.draft_artifact = true;
      config.cli_draft_artifact_override = true;
    } else if (flag == "--mtp-artifact") {
      config.mtp_artifact = std::string(next_val());
      cli_overrides.mtp_artifact = true;
      config.cli_mtp_artifact_override = true;
    } else if (flag == "--engram-artifact") {
      config.engram_artifact = std::string(next_val());
      cli_overrides.engram_artifact = true;
      config.cli_engram_artifact_override = true;
    } else if (flag == "--metallib-dir" || flag == "--kernel-dir") {
      config.kernel_dir = std::string(next_val());
      cli_overrides.kernel_dir = true;
      config.cli_kernel_dir_override = true;
    } else if (flag == "--chat-template") {
      config.chat_template = std::string(next_val());
      cli_overrides.chat_template = true;
    } else if (flag == "--model-id") {
      config.model_id = std::string(next_val());
      cli_overrides.model_id = true;
    } else if (flag == "--lora" || flag == "--lora-adapter") {
      config.lora_adapter = std::string(next_val());
      cli_overrides.lora_adapter = true;
      config.cli_lora_adapter_override = true;
    } else if (flag == "--lora-mode") {
      config.lora_mode = parse_lora_mode(next_val(), flag);
      cli_overrides.lora_mode = true;
      config.cli_lora_mode_override = true;
    } else if (flag == "--host") {
      config.host = std::string(next_val());
    } else if (flag == "--port") {
      config.port = parse_int_arg(next_val(), flag);
    } else if (flag == "--api-key") {
      config.api_key = std::string(next_val());
    } else if (flag == "--sse-keepalive-mode") {
      config.sse_keepalive_mode = std::string(next_val());
    } else if (flag == "--max-audio-upload-mb") {
      config.max_audio_upload_mb = static_cast<std::uint64_t>(parse_u32_arg(next_val(), flag));
    } else if (flag == "--server-aliases") {
      config.server_aliases.clear();
      const std::string raw_aliases(next_val());
      std::size_t pos = 0;
      while (pos <= raw_aliases.size()) {
        const auto comma = raw_aliases.find(',', pos);
        std::string item = raw_aliases.substr(
            pos, comma == std::string::npos ? std::string::npos : comma - pos);
        while (!item.empty() && std::isspace(static_cast<unsigned char>(item.front()))) item.erase(item.begin());
        while (!item.empty() && std::isspace(static_cast<unsigned char>(item.back()))) item.pop_back();
        if (!item.empty()) config.server_aliases.push_back(std::move(item));
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
    } else if (flag == "--aux-service-url") {
      config.aux_service_url = std::string(next_val());
    } else if (flag == "--aux-service-token") {
      config.aux_service_token = std::string(next_val());
    } else if (flag == "--chunked-prefill") {
      config.chunked_prefill = parse_on_off(next_val(), flag);
    } else if (flag == "--prefill-chunk-size") {
      config.prefill_chunk_size = parse_int_arg(next_val(), flag);
    } else if (flag == "--concurrent-priority") {
      config.concurrent_priority = std::string(next_val());
    } else if (flag == "--long-prompt-handling") {
      config.long_prompt_handling = std::string(next_val());
    } else if (flag == "--prefill-workspace-mode") {
      config.prefill_workspace_mode = std::string(next_val());
      cli_overrides.prefill_workspace_mode = true;
      config.cli_prefill_workspace_mode_override = true;
    } else if (flag == "--idle-timeout") {
      config.idle_timeout_seconds = static_cast<std::uint64_t>(parse_u32_arg(next_val(), flag));
    } else if (flag == "--memory-guard") {
      config.memory_guard_enabled = parse_on_off(next_val(), flag);
    } else if (flag == "--memory-guard-tier") {
      config.memory_guard_tier = std::string(next_val());
    } else if (flag == "--memory-guard-custom-ceiling-gb") {
      config.memory_guard_custom_ceiling_gb = parse_double_arg(next_val(), flag);
    } else if (flag == "--auto-restore-cooldown-seconds") {
      config.auto_restore_cooldown_seconds =
          static_cast<std::uint64_t>(parse_u32_arg(next_val(), flag));
    } else if (flag == "--initial-cache-blocks") {
      config.initial_cache_blocks = parse_u32_arg(next_val(), flag);
    } else if (flag == "--embedding-batch-size") {
      config.embedding_batch_size = std::max<std::uint32_t>(1u, parse_u32_arg(next_val(), flag));
    } else if (flag == "--memory-budget-gb") {
      config.memory_budget_gb = parse_double_arg(next_val(), flag);
    } else if (flag == "--parent-pid") {
      config.parent_pid = parse_int_arg(next_val(), flag);
    } else if (flag == "--cors") {
      if (inline_value.has_value()) {
        config.cors = parse_on_off(*inline_value, flag);
      } else if (i + 1 < argc) {
        const std::string_view peek(argv[i + 1]);
        if (peek == "on" || peek == "off" || peek == "true" ||
            peek == "false" || peek == "1" || peek == "0") {
          config.cors = parse_on_off(peek, flag);
          ++i;
        } else {
          config.cors = true;
        }
      } else {
        config.cors = true;
      }
    } else if (flag == "--no-cors") {
      config.cors = false;
    } else if (flag == "--max-concurrency" || flag == "-c" || flag == "-b") {
      config.max_concurrency = parse_int_arg(next_val(), flag);
      cli_overrides.max_concurrency = true;
      config.cli_max_concurrency_override = true;
    } else if (flag == "--max-context") {
      config.max_context = parse_int_arg(next_val(), flag);
      cli_overrides.max_context = true;
      config.cli_max_context_override = true;
    } else if (flag == "--ple-residency") {
      config.ple_residency = std::string(next_val());
      cli_overrides.ple_residency = true;
      config.cli_ple_residency_override = true;
    } else if (flag == "--cached-states") {
      config.cached_states = std::string(next_val());
      cli_overrides.cached_states = true;
      config.cli_cached_states_override = true;
    } else if (flag == "--kv-dtype") {
      config.kv_dtype = std::string(next_val());
      cli_overrides.kv_dtype = true;
      config.cli_kv_dtype_override = true;
    } else if (flag == "--spec-backend") {
      parse_spec_backend_setting(next_val(), config.spec_backend,
                                 config.spec_backend_auto);
      cli_overrides.spec_backend = true;
      config.cli_spec_backend_override = true;
    } else if (flag == "--draft-tokens") {
      config.draft_tokens = parse_u32_arg(next_val(), flag);
      cli_overrides.draft_tokens = true;
      config.cli_draft_tokens_override = true;
    } else if (flag == "--rolling-prefix-cache") {
      config.rolling_prefix_cache =
          parse_rolling_prefix_cache_toggle(next_val(), flag);
      cli_overrides.rolling_prefix_cache = true;
      config.cli_rolling_prefix_cache_override = true;
    } else if (flag == "--prefix-cache-gb") {
      config.prefix_cache_gb = parse_double_arg(next_val(), flag);
      config.prefix_cache_gb_explicit = true;
      cli_overrides.prefix_cache_gb = true;
      config.cli_prefix_cache_gb_override = true;
    } else if (flag == "--prefix-cache-elastic-max-gb") {
      config.prefix_cache_elastic_max_gb =
          parse_prefix_cache_elastic_max_gb_arg(next_val(), flag);
      config.prefix_cache_elastic_max_gb_explicit = true;
      cli_overrides.prefix_cache_elastic_max_gb = true;
      config.cli_prefix_cache_elastic_max_gb_override = true;
    } else if (flag == "--vision-max-pixels") {
      const auto sv = next_val();
      std::int64_t parsed = 0;
      const auto [ptr, ec] =
          std::from_chars(sv.data(), sv.data() + sv.size(), parsed);
      if (ec != std::errc{} || ptr != sv.data() + sv.size()) {
        throw std::invalid_argument("--vision-max-pixels requires an integer");
      }
      config.vision_max_pixels = parsed;
      config.vision_max_pixels_explicit = true;
      cli_overrides.vision_max_pixels = true;
      config.cli_vision_max_pixels_override = true;
    } else if (flag == "--prefix-cache-nvme-spill") {
      config.prefix_cache_nvme_spill = parse_on_off(next_val(), flag);
      cli_overrides.prefix_cache_nvme_spill = true;
    } else if (flag == "--prefix-cache-persist-on-shutdown") {
      config.prefix_cache_persist_on_shutdown = parse_on_off(next_val(), flag);
      cli_overrides.prefix_cache_persist_on_shutdown = true;
    } else if (flag == "--prompt-lookup") {
      const std::string val(next_val());
      static_cast<void>(parse_prompt_lookup_mode(val));
      config.prompt_lookup = val;
      cli_overrides.prompt_lookup = true;
    } else if (flag == "--max-output-tokens") {
      config.max_output_tokens = parse_int_arg(next_val(), flag);
      cli_overrides.max_output_tokens = true;
    } else if (flag == "--clamp-max-tokens") {
      config.clamp_max_tokens = parse_on_off(next_val(), flag);
    } else if (flag == "--clamp-sampling-params") {
      config.clamp_sampling_params = parse_on_off(next_val(), flag);
    } else if (flag == "--unsupported-media-policy") {
      config.unsupported_media_policy =
          parse_unsupported_media_policy(next_val());
    } else if (flag == "--strict-json-schema-policy") {
      config.strict_json_schema_policy =
          parse_strict_json_schema_policy(next_val());
    } else if (flag == "--fast-model") {
      config.fast_model = std::string(next_val());
    } else if (flag == "--sampling-contract") {
      config.sampling_contract = std::string(next_val());
      cli_overrides.sampling_contract = true;
      config.cli_sampling_contract_override = true;
    } else if (flag == "--prefill-linear-mode") {
      config.prefill_linear_mode = parse_prefill_linear_mode(next_val());
      cli_overrides.prefill_linear_mode = true;
      config.cli_prefill_linear_mode_override = true;
    } else if (flag == "--prefill-attention-mode") {
      config.prefill_attention_mode = parse_prefill_attention_mode(next_val());
      cli_overrides.prefill_attention_mode = true;
      config.cli_prefill_attention_mode_override = true;
    } else if (flag == "--prefill-sparse-minference") {
      if (inline_value.has_value()) {
        config.prefill_sparse_minference = parse_on_off(*inline_value, flag);
      } else if (i + 1 < argc) {
        const std::string_view peek(argv[i + 1]);
        if (peek == "on" || peek == "off" || peek == "true" ||
            peek == "false" || peek == "1" || peek == "0") {
          config.prefill_sparse_minference = parse_on_off(peek, flag);
          ++i;
        } else {
          config.prefill_sparse_minference = true;
        }
      } else {
        config.prefill_sparse_minference = true;
      }
      cli_overrides.prefill_sparse_minference = true;
      config.cli_prefill_sparse_minference_override = true;
    } else if (flag == "--no-prefill-sparse-minference") {
      config.prefill_sparse_minference = false;
      cli_overrides.prefill_sparse_minference = true;
      config.cli_prefill_sparse_minference_override = true;
    } else if (flag == "--prefill-cache-blend") {
      if (inline_value.has_value()) {
        config.prefill_cache_blend = parse_on_off(*inline_value, flag);
      } else if (i + 1 < argc) {
        const std::string_view peek(argv[i + 1]);
        if (peek == "on" || peek == "off" || peek == "true" ||
            peek == "false" || peek == "1" || peek == "0") {
          config.prefill_cache_blend = parse_on_off(peek, flag);
          ++i;
        } else {
          config.prefill_cache_blend = true;
        }
      } else {
        config.prefill_cache_blend = true;
      }
      cli_overrides.prefill_cache_blend = true;
      config.cli_prefill_cache_blend_override = true;
    } else if (flag == "--no-prefill-cache-blend") {
      config.prefill_cache_blend = false;
      cli_overrides.prefill_cache_blend = true;
      config.cli_prefill_cache_blend_override = true;
    } else if (flag == "--prefill-ane-mode") {
      cli_ane_mode_val = parse_prefill_ane_mode(next_val());
    } else if (flag == "--prefill-ane-offload") {
      if (inline_value.has_value()) {
        cli_ane_offload_val = parse_on_off(*inline_value, flag);
      } else if (i + 1 < argc) {
        const std::string_view peek(argv[i + 1]);
        if (peek == "on" || peek == "off" || peek == "true" ||
            peek == "false" || peek == "1" || peek == "0") {
          cli_ane_offload_val = parse_on_off(peek, flag);
          ++i;
        } else {
          cli_ane_offload_val = true;
        }
      } else {
        cli_ane_offload_val = true;
      }
    } else if (flag == "--no-prefill-ane-offload") {
      cli_ane_offload_val = false;
    } else if (flag == "--kv-accel-mode") {
      config.kv_accel_mode = parse_serve_kv_accel_mode(next_val(), flag);
      cli_overrides.kv_accel_mode = true;
      config.cli_kv_accel_mode_override = true;
    } else if (flag == "--actkv-budget-tokens") {
      config.actkv_budget_tokens = parse_u32_arg(next_val(), flag);
      cli_overrides.actkv_budget_tokens = true;
      config.cli_actkv_budget_tokens_override = true;
    } else if (flag == "--actkv-reserve-tokens") {
      config.actkv_reserve_tokens = parse_u32_arg(next_val(), flag);
      cli_overrides.actkv_reserve_tokens = true;
      config.cli_actkv_reserve_tokens_override = true;
    } else if (flag == "--actkv-sink-pages") {
      config.actkv_sink_pages = parse_u32_arg(next_val(), flag);
      cli_overrides.actkv_sink_pages = true;
      config.cli_actkv_sink_pages_override = true;
    } else if (flag == "--actkv-adaptive-budget") {
      if (inline_value.has_value()) {
        config.actkv_adaptive_budget = parse_on_off(*inline_value, flag);
      } else if (i + 1 < argc) {
        const std::string_view peek(argv[i + 1]);
        if (peek == "on" || peek == "off" || peek == "true" ||
            peek == "false" || peek == "1" || peek == "0") {
          config.actkv_adaptive_budget = parse_on_off(peek, flag);
          ++i;
        } else {
          config.actkv_adaptive_budget = true;
        }
      } else {
        config.actkv_adaptive_budget = true;
      }
      cli_overrides.actkv_adaptive_budget = true;
      config.cli_actkv_adaptive_budget_override = true;
    } else if (flag == "--no-actkv-adaptive-budget") {
      config.actkv_adaptive_budget = false;
      cli_overrides.actkv_adaptive_budget = true;
      config.cli_actkv_adaptive_budget_override = true;
    } else if (flag == "--actkv-lrfu-decay") {
      config.actkv_lrfu_decay = parse_double_arg(next_val(), flag);
      cli_overrides.actkv_lrfu_decay = true;
      config.cli_actkv_lrfu_decay_override = true;
    } else if (flag == "--kvmem-disk-path") {
      config.kvmem_disk_path = std::string(next_val());
      cli_overrides.kvmem_disk_path = true;
      config.cli_kvmem_disk_path_override = true;
    } else if (flag == "--kvmem-disk-gb") {
      config.kvmem_disk_gb = parse_kvmem_disk_gb_arg(next_val(), flag);
      cli_overrides.kvmem_disk_gb = true;
      config.cli_kvmem_disk_gb_override = true;
    } else if (flag == "--ssd-cache-mode") {
      config.ssd_cache_mode = parse_ssd_cache_mode_str(next_val(), flag);
    } else if (flag == "--ssd-cache-volumes-json") {
      config.ssd_cache_volumes =
          parse_ssd_cache_volumes_json_str(next_val(), flag);
    } else if (flag == "--kv-hot-idle-demote-seconds") {
      config.kv_hot_idle_demote_seconds = parse_u64_arg(next_val(), flag);
    } else if (flag == "--kv-cold-ttl-seconds") {
      config.kv_cold_ttl_seconds = parse_u64_arg(next_val(), flag);
    } else if (flag == "--kv-cold-ttl-include-pinned") {
      config.kv_cold_ttl_include_pinned = true;
    } else if (flag == "--no-kv-cold-ttl-include-pinned") {
      config.kv_cold_ttl_include_pinned = false;
    } else if (flag == "--kvmem-recall-top-pages") {
      config.kvmem_recall_top_pages = parse_u32_arg(next_val(), flag);
      cli_overrides.kvmem_recall_top_pages = true;
      config.cli_kvmem_recall_top_pages_override = true;
    } else if (flag == "--rope-scaling-mode") {
      config.rope_scaling_mode =
          parse_serve_rope_scaling_mode(next_val(), flag);
      cli_overrides.rope_scaling_mode = true;
      config.cli_rope_scaling_mode_override = true;
    } else if (flag == "--rope-yarn-factor") {
      config.rope_yarn_factor = parse_double_arg(next_val(), flag);
      cli_overrides.rope_yarn_factor = true;
      config.cli_rope_yarn_factor_override = true;
    } else if (flag == "--rope-yarn-original-max-position-embeddings") {
      config.rope_yarn_original_max_position_embeddings =
          parse_u32_arg(next_val(), flag);
      cli_overrides.rope_yarn_original_max_position_embeddings = true;
      config.cli_rope_yarn_original_max_position_embeddings_override = true;
    } else if (flag == "--rope-yarn-beta-fast") {
      config.rope_yarn_beta_fast = parse_double_arg(next_val(), flag);
      cli_overrides.rope_yarn_beta_fast = true;
      config.cli_rope_yarn_beta_fast_override = true;
    } else if (flag == "--rope-yarn-beta-slow") {
      config.rope_yarn_beta_slow = parse_double_arg(next_val(), flag);
      cli_overrides.rope_yarn_beta_slow = true;
      config.cli_rope_yarn_beta_slow_override = true;
    } else if (flag == "--rope-yarn-mscale") {
      config.rope_yarn_mscale = parse_double_arg(next_val(), flag);
      cli_overrides.rope_yarn_mscale = true;
      config.cli_rope_yarn_mscale_override = true;
    } else if (flag == "--version") {
      config.show_version = true;
    } else if (flag == "--help" || flag == "-h") {
      config.show_help = true;
    } else {
      throw std::invalid_argument("unknown argument: " + std::string(raw));
    }
  }

  // Resolve CLI ANE overrides deterministically: --prefill-ane-mode > --[no-]prefill-ane-offload
  if (config.api_key.empty()) {
    if (const char *env_key = std::getenv("MIV_API_KEY"); env_key != nullptr && *env_key != '\0') {
      config.api_key = env_key;
    }
  }
  if (config.aux_service_url.empty()) {
    if (const char *env_url = std::getenv("MIV_AUX_SERVICE_URL"); env_url != nullptr && *env_url != '\0') {
      config.aux_service_url = env_url;
    }
  }
  if (config.aux_service_token.empty()) {
    if (const char *env_tok = std::getenv("MIV_AUX_SERVICE_TOKEN"); env_tok != nullptr && *env_tok != '\0') {
      config.aux_service_token = env_tok;
    }
  }
  if (cli_ane_mode_val.has_value()) {
    config.prefill_ane_mode = *cli_ane_mode_val;
    config.prefill_ane_mode_explicit = true;
    config.prefill_ane_offload =
        (config.prefill_ane_mode != PrefillAneMode::Off);
    config.prefill_ane_offload_explicit = true;
    cli_overrides.prefill_ane_mode = true;
    cli_overrides.prefill_ane_offload = true;
    config.cli_prefill_ane_mode_override = true;
    config.cli_prefill_ane_offload_override = true;
  } else if (cli_ane_offload_val.has_value()) {
    config.prefill_ane_offload = *cli_ane_offload_val;
    config.prefill_ane_offload_explicit = true;
    config.prefill_ane_mode =
        *cli_ane_offload_val ? PrefillAneMode::Auto : PrefillAneMode::Off;
    config.prefill_ane_mode_explicit = false;
    cli_overrides.prefill_ane_mode = true;
    cli_overrides.prefill_ane_offload = true;
    config.cli_prefill_ane_mode_override = true;
    config.cli_prefill_ane_offload_override = true;
  }

  // CLI --providers-dir entries take highest precedence (prepend before TOML).
  if (!cli_providers_dirs.empty()) {
    cli_providers_dirs.insert(cli_providers_dirs.end(),
                              config.providers_dirs.begin(),
                              config.providers_dirs.end());
    config.providers_dirs = std::move(cli_providers_dirs);
  }

  // Propagate all explicitly provided CLI overrides to TOML [[models]]
  // entries when no CLI --model-dir replaced them.
  if (cli_model_dirs.empty()) {
    for (auto &m : config.models) {
      if (cli_overrides.provider) {
        m.provider = config.provider;
      }
      if (cli_overrides.artifact) {
        m.artifact = config.artifact;
      }
      if (cli_overrides.draft_dir) {
        m.draft_dir = config.draft_dir;
      }
      if (cli_overrides.draft_policy) {
        m.draft_policy = config.draft_policy;
      }
      if (cli_overrides.draft_dir_v1) {
        m.draft_dir_v1 = config.draft_dir_v1;
      }
      if (cli_overrides.draft_dir_v2) {
        m.draft_dir_v2 = config.draft_dir_v2;
      }
      if (cli_overrides.draft_artifact) {
        m.draft_artifact = config.draft_artifact;
      }
      if (cli_overrides.mtp_artifact) {
        m.mtp_artifact = config.mtp_artifact;
      }
      if (cli_overrides.engram_artifact) {
        m.engram_artifact = config.engram_artifact;
      }
      if (cli_overrides.kernel_dir) {
        m.kernel_dir = config.kernel_dir;
      }
      if (cli_overrides.chat_template) {
        m.chat_template = config.chat_template;
      }
      if (cli_overrides.model_id && config.models.size() == 1) {
        m.id = config.model_id;
      }
      if (cli_overrides.lora_adapter) {
        m.lora_adapter = config.lora_adapter;
      }
      if (cli_overrides.lora_mode) {
        m.lora_mode = config.lora_mode;
      }
      if (cli_overrides.max_concurrency) {
        m.max_concurrency = config.max_concurrency;
      }
      if (cli_overrides.max_context) {
        m.max_context = config.max_context;
      }
      if (cli_overrides.ple_residency)
        m.ple_residency = config.ple_residency;
      if (cli_overrides.cached_states)
        m.cached_states = config.cached_states;
      if (cli_overrides.kv_dtype) {
        m.kv_dtype = config.kv_dtype;
      }
      if (cli_overrides.spec_backend) {
        m.spec_backend = config.spec_backend;
        m.spec_backend_auto = config.spec_backend_auto;
      }
      if (cli_overrides.draft_tokens) {
        m.draft_tokens = config.draft_tokens;
      }
      if (cli_overrides.rolling_prefix_cache) {
        m.rolling_prefix_cache = config.rolling_prefix_cache;
      }
      if (cli_overrides.prefix_cache_gb && !m.prefix_cache_gb_explicit) {
        m.prefix_cache_gb = config.prefix_cache_gb;
      }
      if (cli_overrides.prefix_cache_elastic_max_gb &&
          !m.prefix_cache_elastic_max_gb_explicit) {
        m.prefix_cache_elastic_max_gb = config.prefix_cache_elastic_max_gb;
      }
      if (cli_overrides.vision_max_pixels && !m.vision_max_pixels_explicit) {
        m.vision_max_pixels = config.vision_max_pixels;
      }
      if (cli_overrides.prefix_cache_nvme_spill &&
          !m.prefix_cache_nvme_spill_explicit) {
        m.prefix_cache_nvme_spill = config.prefix_cache_nvme_spill;
      }
      if (cli_overrides.prefix_cache_persist_on_shutdown &&
          !m.prefix_cache_persist_on_shutdown_explicit) {
        m.prefix_cache_persist_on_shutdown =
            config.prefix_cache_persist_on_shutdown;
      }
      if (cli_overrides.prompt_lookup) {
        m.prompt_lookup = config.prompt_lookup;
      }
      if (cli_overrides.max_output_tokens) {
        m.max_output_tokens = config.max_output_tokens;
      }
      if (cli_overrides.sampling_contract) {
        m.sampling_contract = config.sampling_contract;
      }
      if (cli_overrides.prefill_linear_mode) {
        m.prefill_linear_mode = config.prefill_linear_mode;
      }
      if (cli_overrides.prefill_attention_mode) {
        m.prefill_attention_mode = config.prefill_attention_mode;
      }
      if (cli_overrides.prefill_sparse_minference) {
        m.prefill_sparse_minference = config.prefill_sparse_minference;
      }
      if (cli_overrides.prefill_cache_blend) {
        m.prefill_cache_blend = config.prefill_cache_blend;
      }
      if (cli_overrides.prefill_ane_mode || cli_overrides.prefill_ane_offload) {
        m.prefill_ane_mode = config.prefill_ane_mode;
        m.prefill_ane_mode_explicit = config.prefill_ane_mode_explicit;
        m.prefill_ane_offload = config.prefill_ane_offload;
        m.prefill_ane_offload_explicit = true;
      }
      if (cli_overrides.prefill_workspace_mode) {
        m.prefill_workspace_mode = config.prefill_workspace_mode;
      }
      if (cli_overrides.kv_accel_mode ||
          (env_kv_accel.kv_accel_mode && !m.kv_accel_mode_explicit)) {
        m.kv_accel_mode = config.kv_accel_mode;
      }
      if (cli_overrides.actkv_budget_tokens ||
          (env_kv_accel.actkv_budget_tokens &&
           !m.actkv_budget_tokens_explicit)) {
        m.actkv_budget_tokens = config.actkv_budget_tokens;
      }
      if (cli_overrides.actkv_reserve_tokens ||
          (env_kv_accel.actkv_reserve_tokens &&
           !m.actkv_reserve_tokens_explicit)) {
        m.actkv_reserve_tokens = config.actkv_reserve_tokens;
      }
      if (cli_overrides.actkv_sink_pages ||
          (env_kv_accel.actkv_sink_pages && !m.actkv_sink_pages_explicit)) {
        m.actkv_sink_pages = config.actkv_sink_pages;
      }
      if (cli_overrides.actkv_adaptive_budget ||
          (env_kv_accel.actkv_adaptive_budget &&
           !m.actkv_adaptive_budget_explicit)) {
        m.actkv_adaptive_budget = config.actkv_adaptive_budget;
      }
      if (cli_overrides.actkv_lrfu_decay ||
          (env_kv_accel.actkv_lrfu_decay && !m.actkv_lrfu_decay_explicit)) {
        m.actkv_lrfu_decay = config.actkv_lrfu_decay;
      }
      if (cli_overrides.kvmem_disk_path ||
          (env_kv_accel.kvmem_disk_path && !m.kvmem_disk_path_explicit)) {
        m.kvmem_disk_path = config.kvmem_disk_path;
      }
      if (cli_overrides.kvmem_disk_gb ||
          (env_kv_accel.kvmem_disk_gb && !m.kvmem_disk_gb_explicit)) {
        m.kvmem_disk_gb = config.kvmem_disk_gb;
      }
      if (cli_overrides.kvmem_recall_top_pages ||
          (env_kv_accel.kvmem_recall_top_pages &&
           !m.kvmem_recall_top_pages_explicit)) {
        m.kvmem_recall_top_pages = config.kvmem_recall_top_pages;
      }
      if (cli_overrides.rope_scaling_mode ||
          (env_kv_accel.rope_scaling_mode && !m.rope_scaling_mode_explicit)) {
        m.rope_scaling_mode = config.rope_scaling_mode;
      }
      if (cli_overrides.rope_yarn_factor ||
          (env_kv_accel.rope_yarn_factor && !m.rope_yarn_factor_explicit)) {
        m.rope_yarn_factor = config.rope_yarn_factor;
      }
      if (cli_overrides.rope_yarn_original_max_position_embeddings ||
          (env_kv_accel.rope_yarn_original_max_position_embeddings &&
           !m.rope_yarn_original_max_position_embeddings_explicit)) {
        m.rope_yarn_original_max_position_embeddings =
            config.rope_yarn_original_max_position_embeddings;
      }
      if (cli_overrides.rope_yarn_beta_fast ||
          (env_kv_accel.rope_yarn_beta_fast &&
           !m.rope_yarn_beta_fast_explicit)) {
        m.rope_yarn_beta_fast = config.rope_yarn_beta_fast;
      }
      if (cli_overrides.rope_yarn_beta_slow ||
          (env_kv_accel.rope_yarn_beta_slow &&
           !m.rope_yarn_beta_slow_explicit)) {
        m.rope_yarn_beta_slow = config.rope_yarn_beta_slow;
      }
      if (cli_overrides.rope_yarn_mscale ||
          (env_kv_accel.rope_yarn_mscale && !m.rope_yarn_mscale_explicit)) {
        m.rope_yarn_mscale = config.rope_yarn_mscale;
      }
    }
  } else if (cli_model_dirs.size() == 1) {
    config.model_dir = cli_model_dirs.front();
    config.models.clear();
  } else {
    config.model_dir = cli_model_dirs.front();
    config.models.clear();
    for (const auto &dir : cli_model_dirs) {
      ModelServeConfig m = default_model_from_serve_config(
          config, /*apply_sidecar_override=*/false);
      m.model_dir = dir;
      m.id.clear();
      apply_sidecar_model_override(m, config, /*respect_cli_overrides=*/true);
      config.models.push_back(std::move(m));
    }
  }

  expand_serve_config_paths(config);
  if (!library_file.empty()) apply_library_config(config, library_file);
  normalize_legacy_kvmem_disk_gb_for_startup(config);
  validate_serve_config(config);
  return config;
}

std::string resolve_kernel_dir(const std::string &explicit_kernel_dir,
                               const std::string &model_dir) {
  if (!explicit_kernel_dir.empty()) {
    return expand_user_path(explicit_kernel_dir);
  }
  if (const char *env = std::getenv("OMLX_M5_METALLIB_DIR"); env && *env) {
    return expand_user_path(std::string(env));
  }
  if (const auto exe_dir = current_executable_dir(); exe_dir.has_value()) {
    const auto parent_metallib = exe_dir->parent_path() / "metallib";
    if (dir_has_metallib(parent_metallib)) {
      return parent_metallib.string();
    }
    const auto sibling_metallib = *exe_dir / "metallib";
    if (dir_has_metallib(sibling_metallib)) {
      return sibling_metallib.string();
    }
  }
#ifdef OMLX_M5_DEFAULT_METALLIB_DIR
  {
    const std::filesystem::path build_dir(OMLX_M5_DEFAULT_METALLIB_DIR);
    if (dir_has_metallib(build_dir)) {
      return build_dir.string();
    }
  }
#endif
  if (!model_dir.empty()) {
    const std::filesystem::path md(expand_user_path(model_dir));
    if (dir_has_metallib(md)) {
      return md.string();
    }
  }
  return {};
}

std::string resolve_model_id(const ModelServeConfig &model_cfg) {
  if (!model_cfg.id.empty()) {
    return model_cfg.id;
  }
  return derive_model_id_from_dir(model_cfg.model_dir);
}

std::string resolve_model_id(const ServeConfig &config) {
  if (!config.model_id.empty()) {
    return config.model_id;
  }
  if (!config.models.empty()) {
    return resolve_model_id(config.models.front());
  }
  return derive_model_id_from_dir(config.model_dir);
}

void resolve_companion_engram(ModelServeConfig &model_cfg) {
  if (!model_cfg.engram_artifact.empty() || model_cfg.model_dir.empty()) {
    return;
  }
  if (const auto cand =
          find_preferred_companion_engram(std::filesystem::path(model_cfg.model_dir));
      cand.has_value()) {
    model_cfg.engram_artifact = cand->string();
  }
}

void resolve_companion_mtp(ModelServeConfig &model_cfg) {
  if (model_cfg.spec_backend != SpeculativeBackend::mtp ||
      !model_cfg.mtp_artifact.empty() || model_cfg.model_dir.empty()) {
    return;
  }
  std::error_code ec;
  const std::filesystem::path model_dir(model_cfg.model_dir);
  for (const char *name : {"mtp.miv", "mtp.omlxm5"}) {
    const auto cand = model_dir / name;
    if (std::filesystem::is_regular_file(cand, ec)) {
      model_cfg.mtp_artifact = cand.string();
      return;
    }
  }
}

std::vector<ModelServeConfig> resolve_model_configs(const ServeConfig &config) {
  std::vector<ModelServeConfig> result;
  if (!config.models.empty()) {
    result = config.models;
  } else if (!config.model_dir.empty()) {
    result.push_back(default_model_from_serve_config(config));
  }

  assign_unique_names(result);
  for (auto &m : result) {
    expand_model_paths(m);
    resolve_companion_engram(m);
    resolve_auto_speculative(m);
    resolve_companion_mtp(m);
    if (m.provider.empty()) {
      m.provider = "auto";
    }
    if (m.memory_budget_bytes == 0 && m.memory_budget_gb.has_value() &&
        *m.memory_budget_gb > 0.0) {
      m.memory_budget_bytes = gb_to_bytes(*m.memory_budget_gb);
    }

  }
  return result;
}

ModelServeConfig resolve_dynamic_model_config(
    const ServeConfig &base_config, const nlohmann::json &model_entry,
    const nlohmann::json &defaults_json) {
  using Json = nlohmann::json;
  if (!model_entry.is_object()) {
    throw std::invalid_argument("model entry must be a JSON object");
  }
  if (!model_entry.contains("directory") ||
      !model_entry.at("directory").is_string()) {
    throw std::invalid_argument("model directory is required");
  }
  const std::string directory = model_entry.at("directory").get<std::string>();
  if (directory.empty()) {
    throw std::invalid_argument("Empty model directory");
  }

  Json defaults_wrapper = Json::object();
  if (defaults_json.is_object() && !defaults_json.empty()) {
    defaults_wrapper["defaults"] = defaults_json;
  } else if (base_config.global_generation_defaults.is_object() &&
             !base_config.global_generation_defaults.empty()) {
    defaults_wrapper["defaults"] = base_config.global_generation_defaults;
  }
  const auto defaults = generation_defaults(defaults_wrapper, "defaults");

  const auto canonical = [](const std::string &path) {
    return std::filesystem::weakly_canonical(expand_user_path(path));
  };
  const auto key = canonical(directory);

  const auto &templates = !base_config.configured_models_template.empty()
                              ? base_config.configured_models_template
                              : base_config.models;
  auto match = std::find_if(templates.begin(), templates.end(), [&](const auto &m) {
    return !m.model_dir.empty() && canonical(m.model_dir) == key &&
           (!model_entry.contains("source_id") ||
            resolve_model_id(m) == model_entry.at("source_id").get<std::string>());
  });

  ModelServeConfig model;
  if (match != templates.end()) {
    model = *match;
    model.generation_defaults = defaults;
  } else {
    model = default_model_from_serve_config(base_config, false);
    model.model_dir = directory;
    model.id = model_entry.value("source_id", std::string{});
    if (base_config.model_dir.empty() || canonical(base_config.model_dir) != key) {
      model.artifact.clear();
      model.draft_dir.clear();
      model.draft_dir_v1.clear();
      model.draft_dir_v2.clear();
      model.draft_artifact.clear();
      model.mtp_artifact.clear();
      model.engram_artifact.clear();
      model.chat_template.clear();
      model.lora_adapter.clear();
    }
    apply_sidecar_model_override(model, base_config, true);
    model.generation_defaults = defaults;
  }

  apply_library_entry_overrides(model, base_config, model_entry);
  expand_model_paths(model);
  resolve_companion_engram(model);
  resolve_auto_speculative(model);
  resolve_companion_mtp(model);
  if (model.provider.empty()) {
    model.provider = "auto";
  }
  if (model.id.empty()) {
    model.id = resolve_model_id(model);
  }
  if (model.memory_budget_bytes == 0 && model.memory_budget_gb.has_value() &&
      *model.memory_budget_gb > 0.0) {
    model.memory_budget_bytes = gb_to_bytes(*model.memory_budget_gb);
  }
  return model;
}

std::uint64_t resolve_total_memory_budget_bytes(const ServeConfig &config) {
  if (config.memory_budget_gb.has_value() && *config.memory_budget_gb > 0.0) {
    return gb_to_bytes(*config.memory_budget_gb);
  }
  if (config.server_memory_budget_bytes > 0) {
    return config.server_memory_budget_bytes;
  }
  return 0;
}

namespace {
std::string trim_lower_ascii(std::string_view sv) {
  while (!sv.empty() &&
         std::isspace(static_cast<unsigned char>(sv.front())) != 0) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() &&
         std::isspace(static_cast<unsigned char>(sv.back())) != 0) {
    sv.remove_suffix(1);
  }
  std::string out(sv);
  for (char &ch : out) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return out;
}
} // namespace

bool is_loopback_bind_host(std::string_view host) noexcept {
  const std::string lower = trim_lower_ascii(host);
  if (lower.empty() || lower == "127.0.0.1" || lower == "localhost" ||
      lower == "::1" || lower == "[::1]") {
    return true;
  }
  return lower.starts_with("127.");
}

bool validate_bind_auth_safety(const ServeConfig &config,
                               std::string *error_out) {
  if (is_loopback_bind_host(config.host)) {
    return true;
  }
  if (config.allow_unauthenticated_lan) {
    return true;
  }
  if (const char *env = std::getenv("OMLX_M5_ALLOW_UNAUTHENTICATED_LAN");
      env != nullptr &&
      (std::string_view(env) == "1" || trim_lower_ascii(env) == "true")) {
    return true;
  }
  if (!config.api_key.empty()) {
    return true;
  }
  if (const char *file = std::getenv("MIV_ACCESS_FILE"); file != nullptr && *file) {
    const char *admin_tok = std::getenv("MIV_ADMIN_TOKEN");
    const bool has_admin_token = (admin_tok != nullptr && *admin_tok != '\0');
    try {
      std::ifstream in(file);
      const auto rules = nlohmann::json::parse(in);
      const std::string mode = rules.value("mode", "");
      const std::string master = rules.value("master", "");
      const bool has_keys =
          rules.contains("keys") && rules.at("keys").is_array() &&
          !rules.at("keys").empty();
      if (!master.empty() || (has_admin_token && (has_keys || mode == "open"))) {
        return true;
      }
    } catch (...) {
    }
  }
  if (error_out != nullptr) {
    *error_out =
        "Refusing to bind non-loopback host '" + config.host +
        "' without API authentication configured. Set --api-key (or "
        "master key in access policy), or pass --allow-unauthenticated-lan.";
  }
  return false;
}

PrefillAneMode configured_prefill_ane_mode(const ModelServeConfig &m) noexcept {
  if (m.prefill_ane_mode_explicit) return m.prefill_ane_mode;
  if (m.prefill_ane_offload_explicit)
    return m.prefill_ane_offload ? PrefillAneMode::Auto : PrefillAneMode::Off;
  return effective_requested_prefill_ane_mode(
      m.prefill_ane_mode, m.prefill_ane_offload || m.prefill_engine == "nax_ane");
}

double compute_recommended_auto_ssd_gb(std::uint64_t available_bytes,
                                       std::uint64_t total_bytes,
                                       bool is_internal) noexcept {
  (void)total_bytes;
  if (const char *test_override = std::getenv("OMLX_M5_TEST_SSD_AUTO_GB");
      test_override != nullptr && *test_override != '\0') {
    std::size_t consumed = 0;
    try {
      const double val = std::stod(test_override, &consumed);
      if (consumed > 0 && std::isfinite(val) && val >= 0.0) {
        return val;
      }
    } catch (...) {
    }
  }
  constexpr double kBytesPerGiB = static_cast<double>(1ULL << 30);
  const double avail_gb = static_cast<double>(available_bytes) / kBytesPerGiB;
  const double headroom = is_internal ? 32.0 : 16.0;
  const double ratio = is_internal ? 0.15 : 0.25;
  const double cap = is_internal ? 128.0 : 512.0;
  double rec =
      std::clamp(std::min(avail_gb * ratio, std::max(0.0, avail_gb - headroom)),
                 0.0, cap);
  if (rec >= 2.0) {
    rec = std::floor(rec);
  } else {
    rec = std::floor(rec * 10.0) / 10.0;
  }
  return std::max(0.0, rec);
}

std::vector<DetectedStorageVolume> detect_local_storage_volumes() {
  std::vector<DetectedStorageVolume> out;
  std::unordered_set<std::string> seen_mounts;

  // Always report the internal startup volume ('/') using ~/Library/Caches/miv/kvmem.
  {
    const std::string internal_cache =
        expand_user_path("~/Library/Caches/miv/kvmem");
    const std::filesystem::path probe =
        nearest_existing_ancestor_path(internal_cache);
    std::error_code ec;
    const auto sp = std::filesystem::space(probe, ec);
    const std::uint64_t total_b = ec ? 0ULL : static_cast<std::uint64_t>(sp.capacity);
    const std::uint64_t avail_b =
        ec ? 0ULL : static_cast<std::uint64_t>(sp.available);
    const bool writable =
        (::access(probe.c_str(), W_OK | X_OK) == 0);
    out.push_back(DetectedStorageVolume{
        .id = "/",
        .name = "Macintosh HD",
        .mount_point = "/",
        .default_cache_path = internal_cache,
        .is_internal = true,
        .mounted = true,
        .writable = writable,
        .total_bytes = total_b,
        .available_bytes = avail_b,
        .recommended_auto_gb =
            compute_recommended_auto_ssd_gb(avail_b, total_b, true),
    });
    seen_mounts.insert("/");
  }

#ifdef __APPLE__
  struct statfs *mounts = nullptr;
  const int count = ::getmntinfo(&mounts, MNT_NOWAIT);
  if (count > 0 && mounts != nullptr) {
    for (int i = 0; i < count; ++i) {
      const std::string mount_pt(mounts[i].f_mntonname);
      if (!mount_pt.starts_with("/Volumes/")) {
        continue;
      }
      if (mount_pt == "/Volumes" ||
          mount_pt.starts_with("/Volumes/.") ||
          mount_pt.find("TimeMachine") != std::string::npos ||
          mount_pt.find(".timemachine") != std::string::npos) {
        continue;
      }
      if ((mounts[i].f_flags & MNT_LOCAL) == 0 ||
          (mounts[i].f_flags & MNT_RDONLY) != 0) {
        continue;
      }
      std::string fstype(mounts[i].f_fstypename);
      for (char &ch : fstype) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      }
      if (fstype != "apfs" && fstype != "hfs" && fstype != "exfat" &&
          fstype != "msdos" && fstype != "ntfs" && fstype != "ufs") {
        continue;
      }
      struct stat st {};
      if (::lstat(mount_pt.c_str(), &st) != 0 || S_ISLNK(st.st_mode)) {
        continue;
      }
      if (::access(mount_pt.c_str(), W_OK | X_OK) != 0) {
        continue;
      }
      if (!seen_mounts.insert(mount_pt).second) {
        continue;
      }
      std::error_code ec;
      const auto sp = std::filesystem::space(mount_pt, ec);
      const std::uint64_t total_b =
          ec ? 0ULL : static_cast<std::uint64_t>(sp.capacity);
      const std::uint64_t avail_b =
          ec ? 0ULL : static_cast<std::uint64_t>(sp.available);
      std::string vol_name =
          std::filesystem::path(mount_pt).filename().string();
      if (vol_name.empty()) {
        vol_name = mount_pt;
      }
      out.push_back(DetectedStorageVolume{
          .id = mount_pt,
          .name = std::move(vol_name),
          .mount_point = mount_pt,
          .default_cache_path = mount_pt + "/miv-kvcache",
          .is_internal = false,
          .mounted = true,
          .writable = true,
          .total_bytes = total_b,
          .available_bytes = avail_b,
          .recommended_auto_gb =
              compute_recommended_auto_ssd_gb(avail_b, total_b, false),
      });
    }
  }
#endif

  if (out.size() > 1U) {
    std::sort(out.begin() + 1, out.end(),
              [](const DetectedStorageVolume &a,
                 const DetectedStorageVolume &b) {
                return a.name < b.name;
              });
  }
  return out;
}

SsdCachePoolPlan resolve_ssd_cache_pool_plan(const ServeConfig &config) {
  SsdCachePoolPlan plan;
  plan.mode =
      parse_ssd_cache_mode_str(config.ssd_cache_mode, "ssd_cache_mode");
  plan.hot_idle_demote_seconds = config.kv_hot_idle_demote_seconds;
  plan.cold_ttl_seconds = config.kv_cold_ttl_seconds;
  plan.cold_ttl_include_pinned = config.kv_cold_ttl_include_pinned;
  if (plan.mode == "off") {
    return plan;
  }

  std::vector<SsdCacheVolumeConfig> specs;
  if (!config.ssd_cache_volumes.empty()) {
    specs = config.ssd_cache_volumes;
    std::stable_sort(specs.begin(), specs.end(),
                     [](const SsdCacheVolumeConfig &a,
                        const SsdCacheVolumeConfig &b) {
                       return a.priority < b.priority;
                     });
  } else if (plan.mode == "manual") {
    if (!config.kvmem_disk_path.empty() || config.kvmem_disk_gb >= 0.0) {
      specs.push_back(SsdCacheVolumeConfig{
          .path = config.kvmem_disk_path.empty() ? std::string("/")
                                                 : config.kvmem_disk_path,
          .priority = 0U,
          .enabled = true,
          .max_gb = config.kvmem_disk_gb >= 0.0
                        ? std::optional<double>(config.kvmem_disk_gb)
                        : std::nullopt,
      });
    }
  } else {
    // Auto mode default: only use internal volume (unless user opted into extra drives).
    specs.push_back(SsdCacheVolumeConfig{
        .path = config.kvmem_disk_path.empty() ? std::string("/")
                                               : config.kvmem_disk_path,
        .priority = 0U,
        .enabled = true,
        .max_gb = std::nullopt,
    });
  }

  plan.volumes.reserve(specs.size());
  for (std::size_t idx = 0; idx < specs.size(); ++idx) {
    const auto &spec = specs[idx];
    const auto target = normalize_volume_target_path(spec.path);
    ResolvedSsdPoolVolume vol;
    vol.cache_root = target.cache_root;
    vol.mount_point = target.mount_point;
    vol.priority = static_cast<std::uint32_t>(idx);
    vol.enabled = spec.enabled;
    vol.is_internal = target.is_internal;
    vol.mounted = NvmeKvTier::is_volume_mounted_for_path(vol.cache_root);
    if (!vol.mounted) {
      vol.failure_reason = "external volume is not mounted: " + vol.mount_point;
      vol.effective_quota_bytes = 0ULL;
    } else {
      const std::filesystem::path probe =
          nearest_existing_ancestor_path(vol.cache_root);
      std::error_code ec;
      const auto sp = std::filesystem::space(probe, ec);
      if (!ec) {
        vol.total_bytes = static_cast<std::uint64_t>(sp.capacity);
        vol.available_bytes = static_cast<std::uint64_t>(sp.available);
      }
      if (!vol.enabled) {
        vol.effective_quota_bytes = 0ULL;
      } else if (spec.max_gb.has_value()) {
        vol.is_manual_cap = true;
        vol.effective_quota_bytes = gb_to_bytes(*spec.max_gb);
      } else {
        vol.is_manual_cap = false;
        vol.effective_quota_bytes = gb_to_bytes(compute_recommended_auto_ssd_gb(
            vol.available_bytes, vol.total_bytes, vol.is_internal));
      }
      plan.total_quota_bytes += vol.effective_quota_bytes;
    }
    plan.volumes.push_back(std::move(vol));
  }
  plan.total_quota_gb =
      static_cast<double>(plan.total_quota_bytes) /
      static_cast<double>(1ULL << 30);
  return plan;
}

void validate_model_kvmem_against_pool(const ModelServeConfig &model_cfg,
                                       const SsdCachePoolPlan &plan) {
  if (model_cfg.kvmem_disk_gb < 0.0 ||
      std::fabs(model_cfg.kvmem_disk_gb) <= 1e-9) {
    return; // -1 (auto) and 0 (disabled) are always valid.
  }
  const std::string model_label =
      model_cfg.id.empty() ? resolve_model_id(model_cfg) : model_cfg.id;
  if (plan.mode == "off") {
    throw std::invalid_argument(
        "Model '" + model_label + "' sets kvmem_disk_gb=" +
        std::to_string(model_cfg.kvmem_disk_gb) +
        " GiB, but shared SSD cache pool is off (ssd_cache_mode='off'). Set "
        "kvmem_disk_gb=-1 (auto) or 0, or enable the SSD cache pool.");
  }
  if (plan.total_quota_bytes == 0ULL ||
      model_cfg.kvmem_disk_gb > plan.total_quota_gb + 1e-6) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "Model '" << model_label << "' kvmem_disk_gb ("
        << model_cfg.kvmem_disk_gb << " GiB) exceeds the shared SSD cache pool "
        << "total quota (" << plan.total_quota_gb
        << " GiB). Lower kvmem_disk_gb, expand the shared SSD pool, or set "
        << "kvmem_disk_gb=-1 (auto).";
    throw std::invalid_argument(oss.str());
  }
}

void apply_ssd_cache_pool_to_load_options(const ModelServeConfig &model_cfg,
                                          const SsdCachePoolPlan &plan,
                                          LoadOptions &opts) {
  opts.kv_cold_ttl_seconds = plan.cold_ttl_seconds;
  opts.kv_cold_ttl_include_pinned = plan.cold_ttl_include_pinned;
  opts.kvmem_volumes.clear();

  if (plan.mode == "off" ||
      (model_cfg.kvmem_disk_gb >= 0.0 && model_cfg.kvmem_disk_gb <= 1e-9) ||
      plan.total_quota_bytes == 0ULL) {
    opts.kvmem_disk_gb = 0.0;
    return;
  }

  constexpr double kBytesPerGiB = static_cast<double>(1ULL << 30);
  const bool is_auto = model_cfg.kvmem_disk_gb < 0.0;
  std::string first_active_root;
  for (const auto &v : plan.volumes) {
    const bool active = v.enabled && v.mounted && v.effective_quota_bytes > 0ULL;
    const double vol_gb =
        static_cast<double>(v.effective_quota_bytes) / kBytesPerGiB;
    const double cap_gb =
        !active ? 0.0 : (is_auto ? vol_gb : std::min(model_cfg.kvmem_disk_gb, vol_gb));
    if (active && first_active_root.empty()) {
      first_active_root = v.cache_root;
    }
    opts.kvmem_volumes.push_back(LoadOptions::NvmeVolumeSpec{
        .disk_path = v.cache_root,
        .disk_gb = cap_gb,
        .priority = v.priority,
        .enabled = v.enabled && v.mounted,
    });
  }

  if (opts.kvmem_disk_path.empty() && !first_active_root.empty()) {
    opts.kvmem_disk_path = first_active_root;
  }
  opts.kvmem_disk_gb = is_auto ? plan.total_quota_gb : model_cfg.kvmem_disk_gb;
}

LoadOptions to_load_options(const ModelServeConfig &model_cfg) {
  ModelServeConfig resolved = model_cfg;
  expand_model_paths(resolved);
  resolve_companion_engram(resolved);
  resolve_auto_speculative(resolved);
  resolve_companion_mtp(resolved);
  // [MODEL:Qwen4-35B-A3B] Also resolve sibling fused DFlash2-Q8 (is_causal=true) or BF16 companion
  // when `--spec-backend dflash2` is explicitly selected without `--draft-dir`.
  if (resolved.spec_backend == SpeculativeBackend::dflash2 &&
      resolved.draft_dir.empty() && resolved.draft_artifact.empty() &&
      (!resolved.draft_dir_v1.empty() || !resolved.draft_dir_v2.empty())) {
    const std::string chosen =
        (resolved.draft_policy == "v2")
            ? (!resolved.draft_dir_v2.empty() ? resolved.draft_dir_v2
                                              : resolved.draft_dir_v1)
            : (!resolved.draft_dir_v1.empty() ? resolved.draft_dir_v1
                                              : resolved.draft_dir_v2);
    if (!chosen.empty()) {
      resolved.draft_dir = resolve_draft_config_dir(chosen).string();
    }
  }
  if (resolved.spec_backend == SpeculativeBackend::dflash2 &&
      resolved.draft_dir.empty() && resolved.draft_artifact.empty() &&
      !resolved.model_dir.empty()) {
    std::error_code ec;
    const std::filesystem::path mdir(resolved.model_dir);
    const auto in_tree_df = mdir / "dflash2";
    if (std::filesystem::is_directory(in_tree_df, ec) &&
        find_omlxm5_in_dir(in_tree_df).has_value()) {
      resolved.draft_dir = resolve_draft_config_dir(in_tree_df).string();
    } else if (const auto [q4_v1, q4_v2] =
                   find_qwen4_35b_a3b_dual_dflash2_dirs(mdir);
               q4_v1.has_value() || q4_v2.has_value()) {
      if (q4_v1.has_value() && resolved.draft_dir_v1.empty()) {
        resolved.draft_dir_v1 = resolve_draft_config_dir(*q4_v1).string();
      }
      if (q4_v2.has_value() && resolved.draft_dir_v2.empty()) {
        resolved.draft_dir_v2 = resolve_draft_config_dir(*q4_v2).string();
      }
      const std::string chosen =
          (resolved.draft_policy == "v2")
              ? (!resolved.draft_dir_v2.empty() ? resolved.draft_dir_v2
                                                : resolved.draft_dir_v1)
              : (!resolved.draft_dir_v1.empty() ? resolved.draft_dir_v1
                                                : resolved.draft_dir_v2);
      if (!chosen.empty()) {
        resolved.draft_dir = resolve_draft_config_dir(chosen).string();
      }
    } else if (const auto comp_dir =
                   find_default_qwen4_35b_a3b_dflash2_dir(mdir);
               comp_dir.has_value()) {
      resolved.draft_dir = resolve_draft_config_dir(*comp_dir).string();
    }
  }

  LoadOptions opts;
  opts.model_dir = resolved.model_dir;
  opts.draft_dir = resolved.draft_dir;
  opts.draft_policy =
      resolved.draft_policy.empty() ? "auto" : resolved.draft_policy;
  opts.draft_dir_v1 = resolved.draft_dir_v1;
  opts.draft_dir_v2 = resolved.draft_dir_v2;
  opts.max_concurrency = resolved.max_concurrency;
  opts.max_context = resolved.max_context;
  opts.kv_dtype = resolved.kv_dtype;
  opts.ple_residency = resolved.ple_residency;
  opts.cached_states = resolved.cached_states;
  opts.prefill_engine = resolved.prefill_engine;
  opts.prefill_linear_mode = resolved.prefill_linear_mode;
  opts.prefill_attention_mode = resolved.prefill_attention_mode;
  opts.prefill_sparse_minference = resolved.prefill_sparse_minference;
  opts.prefill_cache_blend = resolved.prefill_cache_blend;
  opts.prefill_ane_mode = configured_prefill_ane_mode(resolved);
  opts.prefill_ane_offload = opts.prefill_ane_mode != PrefillAneMode::Off;
  opts.spec_search = resolved.spec_search;
  opts.sampling_contract = resolved.sampling_contract;
  opts.memory_budget_bytes = resolved.memory_budget_bytes;
  if (opts.memory_budget_bytes == 0 && resolved.memory_budget_gb.has_value() &&
      *resolved.memory_budget_gb > 0.0) {
    opts.memory_budget_bytes = gb_to_bytes(*resolved.memory_budget_gb);
  }
  opts.speculative.backend = resolved.spec_backend;
  opts.speculative.draft_tokens = resolved.draft_tokens;
  if (opts.speculative.draft_tokens < 0) {
    throw std::invalid_argument("draft_tokens must be non-negative");
  }
  switch (opts.speculative.backend) {
  case SpeculativeBackend::none:
    if (opts.speculative.draft_tokens != 0) {
      throw std::invalid_argument(
          "disabled speculative decoding requires draft_tokens=0");
    }
    break;
  case SpeculativeBackend::dflash2:
    if (opts.speculative.draft_tokens > kMaxDFlash2DraftTokens) {
      throw std::invalid_argument(
          "DFlash2 requires draft_tokens in [0, 15] (0 = auto)");
    }
    break;
  case SpeculativeBackend::mtp:
    if (opts.speculative.draft_tokens > kMaxMtpDraftTokens) {
      throw std::invalid_argument(
          "MTP requires draft_tokens in [0, 5] (0 = auto)");
    }
    break;
  case SpeculativeBackend::dflash:
    throw std::invalid_argument(
        "selected speculative backend is declared but not implemented in R1");
  }
  opts.speculative.prompt_lookup =
      parse_prompt_lookup_mode(resolved.prompt_lookup);
  opts.prefix_cache_nvme_spill = resolved.prefix_cache_nvme_spill;
  opts.prefix_cache_persist_on_shutdown =
      resolved.prefix_cache_persist_on_shutdown;
  if (resolved.spec_backend == SpeculativeBackend::none) {
    opts.path_overrides["enable_mtp"] = "off";
  }
  opts.lora_adapter = resolved.lora_adapter;
  opts.lora_mode = resolved.lora_mode.empty()
                       ? std::string("merge")
                       : parse_lora_mode(resolved.lora_mode, "--lora-mode");
  opts.kv_accel_mode = resolved.kv_accel_mode;
  opts.actkv_budget_tokens = resolved.actkv_budget_tokens;
  opts.actkv_reserve_tokens = resolved.actkv_reserve_tokens;
  opts.actkv_sink_pages = resolved.actkv_sink_pages;
  opts.actkv_adaptive_budget = resolved.actkv_adaptive_budget;
  opts.actkv_lrfu_decay = static_cast<float>(resolved.actkv_lrfu_decay);
  opts.kvmem_disk_path = resolved.kvmem_disk_path;
  opts.kvmem_disk_gb =
      is_auto_kvmem_gb(resolved.kvmem_disk_gb) ? 32.0 : resolved.kvmem_disk_gb;
  opts.kvmem_recall_top_pages = resolved.kvmem_recall_top_pages;
  opts.rope_scaling_mode = resolved.rope_scaling_mode;
  opts.rope_yarn_factor = resolved.rope_yarn_factor;
  opts.rope_yarn_original_max_position_embeddings =
      resolved.rope_yarn_original_max_position_embeddings;
  opts.rope_yarn_beta_fast = resolved.rope_yarn_beta_fast;
  opts.rope_yarn_beta_slow = resolved.rope_yarn_beta_slow;
  opts.rope_yarn_mscale = resolved.rope_yarn_mscale;

  const std::string kernel_dir =
      resolve_kernel_dir(resolved.kernel_dir, opts.model_dir);
  if (!kernel_dir.empty()) {
    opts.path_overrides["kernel_directory"] = kernel_dir;
  }
  if (!resolved.artifact.empty()) {
    opts.path_overrides["artifact"] = resolved.artifact;
  }
  if (resolved.draft_artifact.empty() &&
      resolved.spec_backend == SpeculativeBackend::dflash2 &&
      !resolved.draft_dir.empty()) {
    if (const auto art = find_omlxm5_in_dir(resolved.draft_dir);
        art.has_value()) {
      resolved.draft_artifact = art->string();
    }
  }
  if (!resolved.draft_artifact.empty()) {
    opts.path_overrides["draft_artifact"] = resolved.draft_artifact;
  }
  if (!resolved.mtp_artifact.empty()) {
    opts.path_overrides["mtp_artifact"] = resolved.mtp_artifact;
  }
  if (!resolved.engram_artifact.empty()) {
    opts.path_overrides["engram_artifact"] = resolved.engram_artifact;
  }
  if (resolved.rolling_prefix_cache.has_value()) {
    opts.path_overrides["rolling_prefix_cache"] =
        *resolved.rolling_prefix_cache ? "on" : "off";
  }
  if (resolved.prefix_cache_gb.has_value()) {
    const auto bytes = static_cast<std::uint64_t>(
        *resolved.prefix_cache_gb * static_cast<double>(1ULL << 30));
    opts.path_overrides["prefix_cache_bytes"] = std::to_string(bytes);
  } else if (resolved.rolling_prefix_cache.value_or(false)) {
    const auto bytes = static_cast<std::uint64_t>(
        default_auto_prefix_cache_gb() * static_cast<double>(1ULL << 30));
    opts.path_overrides["prefix_cache_bytes"] = std::to_string(bytes);
  }
  if (resolved.batch_mode.has_value() && !resolved.batch_mode->empty()) {
    opts.path_overrides["batch_mode"] = *resolved.batch_mode;
  } else if (resolved.max_concurrency >= 2) {
    opts.path_overrides["batch_mode"] = "on";
  }
  if (resolved.chunked_prefill.has_value()) {
    opts.path_overrides["chunked_prefill"] = *resolved.chunked_prefill ? "on" : "off";
  }
  if (resolved.prefill_chunk_size.has_value() && *resolved.prefill_chunk_size >= 64) {
    opts.path_overrides["prefill_chunk_size"] = std::to_string(*resolved.prefill_chunk_size);
  }
  if (!resolved.concurrent_priority.empty()) {
    opts.path_overrides["concurrent_priority"] = resolved.concurrent_priority;
  }
  if (!resolved.long_prompt_handling.empty()) {
    opts.path_overrides["long_prompt_handling"] = resolved.long_prompt_handling;
  }
  if (!resolved.prefill_workspace_mode.empty()) {
    opts.path_overrides["prefill_workspace_mode"] =
        resolved.prefill_workspace_mode;
  }
  if (resolved.initial_cache_blocks > 0) {
    opts.path_overrides["initial_cache_blocks"] = std::to_string(resolved.initial_cache_blocks);
  }
  if (resolved.vision_max_pixels.has_value()) {
    opts.vision_max_pixels = *resolved.vision_max_pixels;
  }
  return opts;
}

LoadOptions to_load_options(const ServeConfig &config) {
  ModelServeConfig m = default_model_from_serve_config(config);
  if (m.memory_budget_bytes == 0 && !m.memory_budget_gb.has_value()) {
    m.memory_budget_gb = config.memory_budget_gb;
    m.memory_budget_bytes = config.server_memory_budget_bytes;
  }
  return to_load_options(m);
}

std::string format_version_string() {
  std::ostringstream oss;
  oss << "ninfer-metal-serve " << NINFER_METAL_DISPLAY_VERSION
      << " (codename=" << NINFER_METAL_CODENAME
      << " semver=" << NINFER_METAL_SEMVER
      << " core_abi=" << NINFER_METAL_CORE_ABI << ")";
  return oss.str();
}

std::string format_help_string() {
  std::ostringstream oss;
  oss << format_version_string() << "\n"
      << "Standalone native Apple Silicon Metal 4 / NAX multi-microkernel "
         "OpenAI-compatible HTTP server.\n\n"
      << "Usage:\n"
      << "  ninfer-metal-serve --model-dir PATH [options]\n"
      << "  ninfer-metal-serve --model-dir MODEL_A --model-dir MODEL_B "
         "[--providers-dir DIR] [options]\n"
      << "  ninfer-metal-serve --config ninfer-metal.toml [overrides]\n\n"
      << "Configuration:\n"
      << "  --model-overrides FILE            App model library and per-model "
         "JSON overrides\n"
      << "  --describe-models                 Print selected model IDs and "
         "directories without loading weights\n"
      << "  --config PATH                    Load TOML config ([server], "
         "[model], [[models]], [engine], [speculative], [sidecar])\n"
      << "                                   Auto-discovers ninfer-metal.toml "
         "when omitted; CLI flags override TOML\n"
      << "  --no-default-config              Disable automatic "
         "ninfer-metal.toml "
         "discovery (use compiled defaults)\n\n"
      << "Models, Shaders & Parallel Microkernel Providers:\n"
      << "  --model-dir PATH                 Model directory (repeatable for "
         "multi-model parallel serving)\n"
      << "  --provider MODE                  Backend selection: auto | inproc "
         "| <provider_id> (default: auto)\n"
      << "  --providers-dir PATH             Directory of Path B SPI v2 "
         "microkernel sidecars (repeatable;\n"
      << "                                   scans "
         "<dir>/*/current/provider.json; also checks OMLX_PROVIDERS_DIR\n"
      << "                                   and ~/Library/Application "
         "Support/oMLX/Providers)\n"
      << "  --metallib-dir PATH              Metal 4 / NAX .metallib shader "
         "directory (alias: --kernel-dir;\n"
      << "                                   defaults to OMLX_M5_METALLIB_DIR, "
         "<exe>/../metallib, build fallback)\n"
      << "  --kernel-dir PATH                Alias for --metallib-dir (Metal "
         ".metallib shaders, not SPI providers)\n"
      << "  --artifact PATH                  Explicit model .miv (or "
         "provider) artifact override\n"
      << "  --draft-dir PATH                 Speculative draft model "
         "directory\n"
      << "  --draft-policy auto|v1|v2        Qwen4-35B-A3B dual-draft policy "
         "(default: auto)\n"
      << "  --draft-dir-v1 PATH              Qwen4-35B-A3B v1 draft directory "
         "(code/no-think/T=0/B>=2)\n"
      << "  --draft-dir-v2 PATH              Qwen4-35B-A3B v2 draft directory "
         "(solo thinking)\n"
      << "  --draft-artifact PATH            Explicit draft .miv artifact "
         "override\n"
      << "  --mtp-artifact PATH              External MTP head .miv "
         "artifact override\n"
      << "  --engram-artifact PATH           External PLE/Engram .miv "
         "artifact override\n"
      << "  --chat-template PATH             Explicit Jinja chat template file "
         "override\n"
      << "  --model-id NAME                  Exposed OpenAI model identifier "
         "(default: model-dir basename)\n"
      << "  --lora, --lora-adapter PATH      LoRA adapter directory (HF PEFT "
         "or mlx-lm safetensors)\n"
      << "  --lora-mode merge|bypass         LoRA execution mode: merge "
         "(load-time fusion, default) | bypass\n\n"
      << "HTTP Server & UMA Memory Coordination:\n"
      << "  --host ADDR                      Bind address (default: "
         "127.0.0.1)\n"
      << "  --port PORT                      Listen port (default: 8080)\n"
      << "  --api-key KEY                    Optional Bearer / x-api-key for "
         "/v1/* endpoints (also reads $MIV_API_KEY)\n"
      << "  --allow-empty                    Start in standby mode even with "
         "zero models configured\n"
      << "  --sse-keepalive-mode MODE        SSE keep-alive mode: chunk | "
         "comment | off "
         "(default: chunk)\n"
      << "  --max-audio-upload-mb N          Maximum audio upload size in MB "
         "(default: 100)\n"
      << "  --server-aliases A,B,...         Extra routable server "
         "hostnames/IPs "
         "(empty = auto-detect)\n"
      << "  --aux-service-url URL            Optional loopback aux service URL "
         "(Audio/Embeddings/MarkItDown/Web/MCP)\n"
      << "  --chunked-prefill on|off         Enable/disable chunked prefill "
         "interleaving\n"
      << "  --concurrent-priority MODE       prefill | balanced | decode "
         "(default: balanced)\n"
      << "  --long-prompt-handling MODE      context | speed (default: "
         "context)\n"
      << "  --prefill-workspace-mode MODE    Prefill scratch rows: performance "
         "(default) | balanced | memory\n"
      << "  --idle-timeout SECONDS           Auto-unload idle models after N "
         "seconds (0 = off)\n"
      << "  --initial-cache-blocks N         Pre-allocate N initial KV cache "
         "blocks (64 tok/block)\n"
      << "  --embedding-batch-size N         Max batch size for /v1/embeddings "
         "(default: 32)\n"
      << "  --memory-budget-gb FLOAT         Total UMA memory budget cap in "
         "GiB (default: tiered 65%-81% physical RAM)\n"
      << "  --parent-pid PID                 Auto-exit gracefully if parent PID "
         "terminates\n"
      << "  --cors [on|off]                  Enable/disable CORS headers "
         "(default: on)\n"
      << "  --no-cors                        Disable CORS headers\n\n"
      << "Engine & Speculative Decoding:\n"
      << "  --max-concurrency, -c, -b N      Max concurrent slots 1..8 "
         "(default: 1)\n"
      << "  --max-context N                  Max sequence context length "
         "(default: 32768)\n"
      << "  --ple-residency auto|resident|mmap  Qwen4 Engram table storage "
         "(default: auto)\n"
      << "  --cached-states exact|int8       Cached GDN recurrent state format "
         "(default: exact; opt-in int8 on Qwen4-35B-A3B)\n"
      << "  --kv-dtype bf16|affine4_g128|fp4 KV cache storage format (default: "
         "bf16)\n"
      << "  --spec-backend auto|none|mtp|dflash2\n"
      << "                                   Speculative decoding backend "
         "(auto detects dflash2/ -> mtp -> none)\n"
      << "  --draft-tokens N                 Speculative draft token depth "
         "(default: 0 = auto)\n"
      << "  --rolling-prefix-cache on|off|auto\n"
         "                                   Enable/disable rolling UMA prefix "
         "cache (auto-sizes budget if --prefix-cache-gb omitted)\n"
      << "  --prefix-cache-gb FLOAT          Prefix cache floor budget in GiB "
         "(0..128)\n"
      << "  --prefix-cache-elastic-max-gb VAL\n"
         "                                   L1 elastic RAM ceiling: auto|-1, "
         "0=off, or GiB in 0..256 (default: auto)\n"
      << "  --vision-max-pixels N            Per-image visual pixel budget "
         "(65536..16777216, default: 2073600)\n"
      << "  --sampling-contract NAME         Sampling contract "
         "(legacy_rejection_v1|position_coupled_v1)\n"
      << "  --prefill-linear-mode MODE       Prefill linear precision: "
         "bf16|w4a8|w4a4 (env: NINFER_PREFILL_LINEAR_MODE)\n"
      << "  --prefill-attention-mode MODE    Prefill attention kernel: "
         "exact_nax|sage2 (env: NINFER_PREFILL_ATTENTION_MODE)\n"
      << "  --[no-]prefill-sparse-minference MInference dynamic sparse tiles "
         "under sage2 (env: NINFER_PREFILL_SPARSE_MINFERENCE)\n"
      << "  --[no-]prefill-cache-blend       Cross-chunk non-contiguous RAG "
         "CacheBlend (env: NINFER_PREFILL_CACHE_BLEND)\n"
      << "  --prefill-ane-mode MODE          Dual-ANE collaboration mode: "
         "off|auto|compact_int8|ultra_fp16_swiglu (env: "
         "NINFER_PREFILL_ANE_MODE)\n"
      << "  --[no-]prefill-ane-offload       Legacy Dual-ANE boolean alias "
         "(env: NINFER_PREFILL_ANE_OFFLOAD)\n"
      << "  --kv-accel-mode MODE             KV acceleration mode: "
         "off|actkv_lite|kvmem|kvmem_actkv (env: NINFER_KV_ACCEL_MODE)\n"
      << "  --actkv-budget-tokens N          ActKV-Lite active KV token budget "
         "(0 = auto; env: NINFER_ACTKV_BUDGET_TOKENS)\n"
      << "  --actkv-reserve-tokens N         ActKV-Lite protected tail window "
         "(default: 2048; env: NINFER_ACTKV_RESERVE_TOKENS)\n"
      << "  --actkv-sink-pages N             ActKV-Lite protected sink pages "
         "(default: 2; env: NINFER_ACTKV_SINK_PAGES)\n"
      << "  --[no-]actkv-adaptive-budget     Confidence-driven adaptive budget "
         "(default: on; env: NINFER_ACTKV_ADAPTIVE_BUDGET)\n"
      << "  --actkv-lrfu-decay FLOAT         Action-Oriented LRFU decay in "
         "(0, 1] (default: 0.95; env: NINFER_ACTKV_LRFU_DECAY)\n"
      << "  --kvmem-disk-path PATH           KVMem NVMe SSD archive directory "
         "(env: NINFER_KVMEM_DISK_PATH)\n"
      << "  --kvmem-disk-gb FLOAT            KVMem NVMe quota in GiB "
         "(-1 or auto = shared SSD pool, default: -1; env: NINFER_KVMEM_DISK_GB)\n"
      << "  --kvmem-recall-top-pages N       Max cold pages recalled per turn "
         "(default: 16; env: NINFER_KVMEM_RECALL_TOP_PAGES)\n"
      << "  --ssd-cache-mode MODE            Shared SSD cache pool mode: "
         "auto|manual|off (default: auto; env: NINFER_SSD_CACHE_MODE)\n"
      << "  --ssd-cache-volumes-json JSON    Priority-ordered SSD volume specs JSON "
         "(env: NINFER_SSD_CACHE_VOLUMES_JSON)\n"
      << "  --kv-hot-idle-demote-seconds N   Hot UMA -> cold SSD idle demotion "
         "(default: 900s = 15m; 0 = off; env: NINFER_KV_HOT_IDLE_DEMOTE_SECONDS)\n"
      << "  --kv-cold-ttl-seconds N          Cold SSD idle deletion TTL "
         "(default: 3600s = 1h; 0 = off; env: NINFER_KV_COLD_TTL_SECONDS)\n"
      << "  --[no-]kv-cold-ttl-include-pinned Whether cold TTL expires pinned "
         "prefixes (default: off; env: NINFER_KV_COLD_TTL_INCLUDE_PINNED)\n"
      << "  --rope-scaling-mode MODE         RoPE context extension: "
         "off|dynamic_yarn|static_yarn (env: NINFER_ROPE_SCALING_MODE)\n"
      << "  --rope-yarn-factor FLOAT         YaRN scaling factor (0 = auto; "
         "static_yarn > 1.0; env: NINFER_ROPE_YARN_FACTOR)\n"
      << "  --rope-yarn-original-max-position-embeddings N\n"
      << "                                   Original model max context (0 = "
         "auto from config.json; env: "
         "NINFER_ROPE_YARN_ORIGINAL_MAX_POSITION_EMBEDDINGS)\n"
      << "  --rope-yarn-beta-fast FLOAT      YaRN high-freq beta bound "
         "(default: 32.0; env: NINFER_ROPE_YARN_BETA_FAST)\n"
      << "  --rope-yarn-beta-slow FLOAT      YaRN low-freq beta bound "
         "(default: 1.0; env: NINFER_ROPE_YARN_BETA_SLOW)\n"
      << "  --rope-yarn-mscale FLOAT         YaRN attention temperature mscale "
         "(0 = auto; env: NINFER_ROPE_YARN_MSCALE)\n\n"
      << "Info:\n"
      << "  --version                        Print version identity and exit\n"
      << "  --help, -h                       Show this help message and exit\n";
  return oss.str();
}

} // namespace omlx::m5::serve
