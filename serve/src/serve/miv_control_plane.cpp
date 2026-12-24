#include "serve/miv_control_plane.h"

#include "miv_dashboard.h"

#ifdef __APPLE__
#include <crt_externs.h>
#include <mach/mach.h>
#include <mach/task_info.h>
#else
extern char **environ;
#endif

#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <ifaddrs.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <random>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#ifndef NINFER_METAL_DISPLAY_VERSION
#define NINFER_METAL_DISPLAY_VERSION "miv-v0.03"
#endif

namespace omlx::m5::serve {

struct MivControlPlane::AuxRuntimeSnapshot {
  std::string url;
  std::string host;
  int port = 0;
  std::string token;
  bool mcp_expose_tools = false;
  bool markitdown_enabled = false;
  bool markitdown_expose_model = false;
  OrderedJson cached_mcp_tools_openai = OrderedJson::array();
  nlohmann::json cached_virtual_models = nlohmann::json::array();

  [[nodiscard]] bool endpoint_ready() const noexcept {
    return !host.empty() && port > 0;
  }
};

namespace {

using Json = nlohmann::json;

constexpr char kDashboardCspHeader[] =
    "default-src 'self'; object-src 'none'; base-uri 'none'; "
    "form-action 'none'; frame-ancestors 'none'";

std::int64_t unix_timestamp_now() noexcept {
  return static_cast<std::int64_t>(std::time(nullptr));
}

constexpr char ascii_lower_ch(char c) noexcept {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (ascii_lower_ch(a[i]) != ascii_lower_ch(b[i])) {
      return false;
    }
  }
  return true;
}

std::string to_lower_ascii(std::string_view sv) {
  std::string out(sv);
  for (char &c : out) {
    c = ascii_lower_ch(c);
  }
  return out;
}

std::string_view trim_ascii_sv(std::string_view sv) noexcept {
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                         sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1U);
  }
  while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                         sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1U);
  }
  return sv;
}

std::string trim_and_lower_ascii(std::string_view sv) {
  return to_lower_ascii(trim_ascii_sv(sv));
}

int hex_nibble(char c) noexcept {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

std::string url_decode_component(std::string_view sv, bool plus_as_space) {
  std::string out;
  out.reserve(sv.size());
  for (std::size_t i = 0; i < sv.size(); ++i) {
    const char c = sv[i];
    if (plus_as_space && c == '+') {
      out.push_back(' ');
    } else if (c == '%' && i + 2U < sv.size()) {
      const int hi = hex_nibble(sv[i + 1U]);
      const int lo = hex_nibble(sv[i + 2U]);
      if (hi >= 0 && lo >= 0) {
        out.push_back(static_cast<char>((hi << 4) | lo));
        i += 2U;
      } else {
        out.push_back(c);
      }
    } else {
      out.push_back(c);
    }
  }
  return out;
}

std::pair<std::string_view, std::string_view>
split_path_and_query(std::string_view raw_path) noexcept {
  const std::size_t qpos = raw_path.find('?');
  if (qpos == std::string_view::npos) {
    return {raw_path, {}};
  }
  return {raw_path.substr(0, qpos), raw_path.substr(qpos + 1U)};
}

std::optional<std::string> find_query_param_in_raw(std::string_view query,
                                                   std::string_view key) {
  if (!query.empty() && query.front() == '?') {
    query.remove_prefix(1U);
  }
  std::size_t cursor = 0;
  while (cursor < query.size()) {
    const std::size_t amp = query.find('&', cursor);
    const std::string_view pair =
        amp == std::string_view::npos ? query.substr(cursor)
                                      : query.substr(cursor, amp - cursor);
    if (!pair.empty()) {
      const std::size_t eq = pair.find('=');
      const std::string decoded_key = url_decode_component(
          eq == std::string_view::npos ? pair : pair.substr(0, eq), true);
      if (decoded_key == key) {
        if (eq == std::string_view::npos) {
          return std::string{};
        }
        return url_decode_component(pair.substr(eq + 1U), true);
      }
    }
    if (amp == std::string_view::npos) {
      break;
    }
    cursor = amp + 1U;
  }
  return std::nullopt;
}

std::string format_prometheus_double(double value) {
  if (!std::isfinite(value) || value <= 0.0) {
    value = 0.0;
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed << std::setprecision(6) << value;
  return out.str();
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

Json make_openai_error_json(std::string_view message, std::string_view type,
                            std::string_view code = "",
                            std::string_view param = "") {
  return {
      {"error",
       {
           {"message", std::string(message)},
           {"type", std::string(type)},
           {"param", param.empty() ? Json(nullptr) : Json(std::string(param))},
           {"code", code.empty() ? Json(nullptr) : Json(std::string(code))},
       }},
  };
}

MivControlResponse make_json_response(int status, const Json &payload) {
  return MivControlResponse{
      .status = status,
      .content_type = "application/json; charset=utf-8",
      .body = payload.dump(),
      .headers = {},
  };
}

MivControlResponse make_openai_error_response(int status,
                                              std::string_view message,
                                              std::string_view type,
                                              std::string_view code = "",
                                              std::string_view param = "") {
  return make_json_response(
      status, make_openai_error_json(message, type, code, param));
}

MivAuthDecision make_auth_denied(int status, std::string_view message,
                                 std::string_view type,
                                 std::string_view code) {
  return MivAuthDecision{
      .allowed = false,
      .status = status,
      .content_type = "application/json; charset=utf-8",
      .body = make_openai_error_json(message, type, code).dump(),
  };
}

std::string escape_prometheus_label(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (const char ch : input) {
    if (ch == '\\') {
      out += "\\\\";
    } else if (ch == '"') {
      out += "\\\"";
    } else if (ch == '\n') {
      out += "\\n";
    } else {
      out.push_back(ch);
    }
  }
  return out;
}

std::vector<std::string> detect_server_aliases(const std::string &bind_host) {
  std::vector<std::string> out;
  std::unordered_set<std::string> seen;
  auto add = [&](const std::string &item) {
    if (item.empty() || item == "0.0.0.0" || item == "::") return;
    if (seen.insert(item).second) out.push_back(item);
  };
  if (bind_host == "127.0.0.1" || bind_host == "localhost" ||
      bind_host == "0.0.0.0" || bind_host == "::" || bind_host.empty()) {
    add("localhost");
    add("127.0.0.1");
  } else {
    add(bind_host);
  }
  char hostbuf[256] = {};
  if (::gethostname(hostbuf, sizeof(hostbuf) - 1) == 0 && hostbuf[0] != '\0') {
    std::string h(hostbuf);
    add(h);
    if (h.find('.') == std::string::npos) {
      add(h + ".local");
    }
  }
  if (bind_host == "0.0.0.0" || bind_host == "::") {
    struct ifaddrs *ifaddr = nullptr;
    if (::getifaddrs(&ifaddr) == 0 && ifaddr != nullptr) {
      for (struct ifaddrs *ifa = ifaddr; ifa != nullptr; ifa = ifa->ifa_next) {
        if (ifa->ifa_addr == nullptr || ifa->ifa_addr->sa_family != AF_INET) {
          continue;
        }
        char addr_buf[INET_ADDRSTRLEN] = {};
        auto *sin = reinterpret_cast<struct sockaddr_in *>(ifa->ifa_addr);
        if (::inet_ntop(AF_INET, &sin->sin_addr, addr_buf, sizeof(addr_buf)) !=
            nullptr) {
          std::string ip(addr_buf);
          if (!ip.starts_with("127.") && !ip.starts_with("169.254.")) {
            add(ip);
          }
        }
      }
      ::freeifaddrs(ifaddr);
    }
  }
  return out;
}

bool parse_aux_url(const std::string &url, std::string &host, int &port) {
  std::string s = url;
  if (s.starts_with("http://")) {
    s.erase(0, 7);
  } else if (s.starts_with("https://")) {
    s.erase(0, 8);
  }
  const auto slash = s.find('/');
  if (slash != std::string::npos) {
    s.resize(slash);
  }
  const auto colon = s.rfind(':');
  if (colon == std::string::npos) {
    return false;
  }
  host = s.substr(0, colon);
  try {
    port = std::stoi(s.substr(colon + 1));
  } catch (...) {
    return false;
  }
  return !host.empty() && port > 0 && port <= 65535;
}

std::string generate_random_hex(std::size_t bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::random_device rd;
  std::mt19937_64 gen(
      (static_cast<std::uint64_t>(rd()) << 32U) ^
      static_cast<std::uint64_t>(
          std::chrono::steady_clock::now().time_since_epoch().count()));
  std::string out;
  out.reserve(bytes * 2U);
  for (std::size_t i = 0; i < bytes; ++i) {
    const std::uint8_t b = static_cast<std::uint8_t>(gen() & 0xFFU);
    out.push_back(kHex[(b >> 4U) & 0x0FU]);
    out.push_back(kHex[b & 0x0FU]);
  }
  return out;
}

std::optional<int> extract_line_number_from_error(std::string_view message) {
  static const std::regex kLineRe(R"(\bline\s*[:#]?\s*([0-9]+))",
                                  std::regex::icase);
  std::cmatch m;
  if (std::regex_search(message.data(), message.data() + message.size(), m,
                        kLineRe)) {
    try {
      return std::stoi(m[1].str());
    } catch (...) {
    }
  }
  return std::nullopt;
}

bool is_fast_model_alias(std::string_view requested) {
  const std::string lower = trim_and_lower_ascii(requested);
  return lower.find("haiku") != std::string::npos ||
         lower.find("mini") != std::string::npos ||
         lower.find("fast") != std::string::npos ||
         lower.find("small") != std::string::npos;
}

const char *thinking_control_mode_to_string(ThinkingControlMode mode) noexcept {
  switch (mode) {
  case ThinkingControlMode::None:
    return "none";
  case ThinkingControlMode::TemplateNative:
    return "template_native";
  case ThinkingControlMode::BudgetSynthesized:
    return "budget_synthesized";
  }
  return "none";
}

ThinkingCapabilities resolve_thinking_capabilities(const ModelInstance &m) {
  return resolve_model_thinking_capabilities(m.chat_template.get(),
                                             m.tokenizer.get());
}

void add_ane_request(Json &object, const ModelInstance &model) {
  if (model.configured_ane_mode) {
    object["prefill_ane_mode"] =
        prefill_ane_mode_to_string(*model.configured_ane_mode);
  }
}

void add_kv_accel_request(Json &object, const ModelInstance &model) {
  if (model.configured_kv_accel_mode) {
    object["kv_accel_mode"] =
        kv_accel_mode_to_string(*model.configured_kv_accel_mode);
  }
}

void add_rope_scaling_request(Json &object, const ModelInstance &model) {
  if (model.configured_rope_scaling_mode) {
    object["rope_scaling_mode"] =
        rope_scaling_mode_to_string(*model.configured_rope_scaling_mode);
  }
}

Json external_processes_json(
    const std::vector<omlx::m5::ExternalMemoryProcess> &procs) {
  Json arr = Json::array();
  for (const auto &p : procs) {
    arr.push_back({{"pid", p.pid},
                   {"name", p.name},
                   {"phys_footprint_bytes", p.phys_footprint_bytes}});
  }
  return arr;
}

Json slot_control_report_json(const omlx::m5::SlotControlReport &r) {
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
      {"top_external_processes",
       external_processes_json(r.top_external_processes)},
  };
}

void add_preflight_slot_advisory(Json &model, const ModelInstance &m) {
  if (m.preflight_slot_warning.empty()) {
    return;
  }
  const int ready = model.value("ready_slots", 1);
  const int configured =
      model.value("configured_max_concurrency", m.max_concurrency);
  const std::string live_warn = model.value("slot_capacity_warning", "");
  if (live_warn.empty() && ready < configured) {
    model["slot_capacity_warning"] = m.preflight_slot_warning;
    if (model.value("slot_shortfall_bytes", 0ULL) == 0ULL) {
      model["slot_shortfall_bytes"] = m.preflight_slot_shortfall_bytes;
    }
    if (!model.value("slot_recommend_mmap_ple", false) &&
        m.preflight_recommend_mmap_ple) {
      model["slot_recommend_mmap_ple"] = true;
    }
    if ((!model.contains("top_external_processes") ||
         !model["top_external_processes"].is_array() ||
         model["top_external_processes"].empty()) &&
        !m.preflight_top_external_processes.empty()) {
      model["top_external_processes"] =
          external_processes_json(m.preflight_top_external_processes);
    }
  }
}

void add_runtime_settings(Json &model, const StatsReport &stats) {
  if (stats.prefill_ane_effective_reported) {
    model["prefill_ane_mode_effective"] = stats.prefill_ane_mode_effective;
  }
  if (stats.prefill_ane_active_reported) {
    model["prefill_ane_active"] = stats.prefill_ane_active;
  }
  if (stats.prefill_ane_reason_reported) {
    model["prefill_ane_inactive_reason"] = stats.prefill_ane_inactive_reason;
  }
  if (stats.kv_arch_adapter_reported) {
    model["kv_arch_adapter"] = stats.kv_arch_adapter;
  }
  if (!stats.ple_residency_effective.empty()) {
    model["ple_residency_effective"] = stats.ple_residency_effective;
    if (!stats.ple_format.empty()) {
      model["ple_format"] = stats.ple_format;
    }
    if (!stats.ple_artifact_file.empty()) {
      model["ple_artifact_file"] = stats.ple_artifact_file;
    }
    model["ple_table_bytes"] = stats.ple_table_bytes;
    model["ple_resident_bytes"] = stats.ple_resident_bytes;
    model["ple_rows_read"] = stats.ple_rows_read;
    model["ple_read_bytes"] = stats.ple_read_bytes;
    model["ple_disk_read_bytes"] = stats.ple_disk_read_bytes;
    model["ple_cache_hits"] = stats.ple_cache_hits;
    model["ple_cache_misses"] = stats.ple_cache_misses;
    model["ple_cache_bytes"] = stats.ple_cache_bytes;
  }
  if (!stats.cached_states_effective.empty()) {
    model["cached_states_effective"] = stats.cached_states_effective;
  }
  if (!model.contains("kv_accel_mode") && !stats.kv_accel_mode.empty() &&
      (stats.kv_arch_adapter_reported || stats.kv_accel_effective_reported ||
       stats.kv_accel_active_reported || stats.kv_accel_reason_reported ||
       stats.kv_accel_counters_reported)) {
    model["kv_accel_mode"] = stats.kv_accel_mode;
  }
  if (stats.kv_accel_effective_reported) {
    model["kv_accel_mode_effective"] = stats.kv_accel_mode_effective;
  }
  if (stats.kv_accel_active_reported) {
    model["kv_accel_active"] = stats.kv_accel_active;
  }
  if (stats.kv_accel_reason_reported) {
    model["kv_accel_inactive_reason"] = stats.kv_accel_inactive_reason;
  }
  if (stats.kv_accel_counters_reported) {
    model["kv_active_pages"] = stats.kv_active_pages;
    model["kv_l1_parked_pages"] = stats.kv_l1_parked_pages;
    model["kv_l1_recalled_pages_total"] = stats.kv_l1_recalled_pages_total;
    model["kv_evicted_pages_total"] = stats.kv_evicted_pages_total;
    model["kvmem_offloaded_bytes"] = stats.kvmem_offloaded_bytes;
    model["kvmem_written_bytes_total"] = stats.kvmem_written_bytes_total;
    model["kvmem_recalled_pages_total"] = stats.kvmem_recalled_pages_total;
    model["kvmem_session_restores_total"] = stats.kvmem_session_restores_total;
    model["kvmem_bytes_read_total"] = stats.kvmem_bytes_read_total;
    model["kvmem_sparse_kv_bytes_read_total"] =
        stats.kvmem_sparse_kv_bytes_read_total;
    model["kvmem_sparse_kv_bytes_full_total"] =
        stats.kvmem_sparse_kv_bytes_full_total;
  }
  if (!model.contains("rope_scaling_mode") &&
      stats.rope_scaling_mode_reported && !stats.rope_scaling_mode.empty()) {
    model["rope_scaling_mode"] = stats.rope_scaling_mode;
  }
  if (stats.rope_yarn_effective_reported) {
    model["rope_yarn_factor_effective"] = stats.rope_yarn_factor_effective;
  }
  if (stats.rope_yarn_active_reported) {
    model["rope_yarn_active"] = stats.rope_yarn_active;
  }
  if (stats.kv_pool_geometry_reported) {
    model["kv_physical_pool_pages"] = stats.kv_physical_pool_pages;
    model["kv_logical_max_pages"] = stats.kv_logical_max_pages;
  }
  if (!stats.kv_dtype.empty()) {
    model["kv_dtype"] = stats.kv_dtype;
  }
  if (!stats.speculative_backend.empty()) {
    model["spec_backend"] = stats.speculative_backend;
  }
  model["mtp_shared_kv_pages"] = stats.mtp_shared_kv_pages;
  model["nvme_index_load_ms"] = stats.nvme_index_load_ms;
  model["nvme_index_entries"] = stats.nvme_index_entries;
  if (stats.max_context > 0) {
    model["max_context"] =
        std::min(model.at("max_context").get<int>(), stats.max_context);
  }
  model["vision_enabled"] = stats.has_vision;
  if (stats.vision_max_pixels > 0) {
    model["vision_max_pixels"] = stats.vision_max_pixels;
  }
  if (stats.vision_weight_bytes > 0) {
    model["vision_weight_bytes"] = stats.vision_weight_bytes;
  }
  const std::int32_t cfg_conc =
      std::max<std::int32_t>(stats.configured_max_concurrency,
                             std::max<std::int32_t>(1, stats.max_concurrency));
  const std::int32_t ready_n = std::max<std::int32_t>(1, stats.ready_slots);
  model["configured_max_concurrency"] = cfg_conc;
  model["ready_slots"] = ready_n;
  model["building_slots"] = std::max<std::int32_t>(0, stats.building_slots);
  model["slot_memory_capped"] = stats.slot_memory_capped;
  model["slot_shortfall_bytes"] = stats.slot_shortfall_bytes;
  model["per_extra_slot_bytes"] = stats.per_extra_slot_bytes;
  model["slot_capacity_warning"] = stats.slot_capacity_warning;
  model["slot_recommend_mmap_ple"] = stats.slot_recommend_mmap_ple;
  model["top_external_processes"] =
      external_processes_json(stats.top_external_processes);
}

Json transition_object(const ModelTransitionState &t) {
  Json obj = {
      {"id", t.id},
      {"alias", t.api_alias},
      {"state", t.state},
      {"phase", t.phase},
      {"bytes_done", t.bytes_done},
      {"bytes_total", t.bytes_total},
      {"progress", t.progress},
      {"bytes_per_second", t.bytes_per_second},
  };
  if (!t.error.empty()) {
    obj["error"] = t.error;
  }
  return obj;
}

Json ssd_cache_pool_snapshot_json(const SsdCachePoolSnapshot &snap) {
  Json vols = Json::array();
  for (const auto &v : snap.volumes) {
    vols.push_back({
        {"cache_root", v.cache_root},
        {"mount_point", v.mount_point},
        {"priority", v.priority},
        {"enabled", v.enabled},
        {"is_internal", v.is_internal},
        {"mounted", v.mounted},
        {"failure_reason", v.failure_reason},
        {"is_manual_cap", v.is_manual_cap},
        {"quota_bytes", v.quota_bytes},
        {"total_bytes", v.total_bytes},
        {"available_bytes", v.available_bytes},
        {"used_bytes", v.used_bytes},
        {"page_used_bytes", v.page_used_bytes},
        {"session_used_bytes", v.session_used_bytes},
        {"active_sessions", v.active_sessions},
        {"dormant_used_bytes", v.dormant_used_bytes},
        {"dormant_sessions", v.dormant_sessions},
        {"oldest_session_unix_ms", v.oldest_session_unix_ms},
    });
  }
  return {
      {"mode", snap.mode},
      {"hot_idle_demote_seconds", snap.hot_idle_demote_seconds},
      {"cold_ttl_seconds", snap.cold_ttl_seconds},
      {"cold_ttl_include_pinned", snap.cold_ttl_include_pinned},
      {"total_quota_bytes", snap.total_quota_bytes},
      {"total_used_bytes", snap.total_used_bytes},
      {"total_dormant_used_bytes", snap.total_dormant_used_bytes},
      {"total_sessions", snap.total_sessions},
      {"last_sweep_unix_ms", snap.last_sweep_unix_ms},
      {"cumulative_hot_demoted_entries", snap.cumulative_hot_demoted_entries},
      {"cumulative_hot_dedup_dropped_entries",
       snap.cumulative_hot_dedup_dropped_entries},
      {"cumulative_cold_ttl_deleted_sessions",
       snap.cumulative_cold_ttl_deleted_sessions},
      {"cumulative_cold_quota_evicted_sessions",
       snap.cumulative_cold_quota_evicted_sessions},
      {"volumes", std::move(vols)},
  };
}

Json kv_cache_reap_report_json(const KvCacheReapReport &r) {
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
}

bool is_model_available(const std::shared_ptr<ModelInstance> &model) {
  if (!model || !model->router || !model->router->is_running()) {
    return false;
  }
  try {
    return model->router->capacity().accepting;
  } catch (const std::exception &) {
    return false;
  }
}

bool is_localhost_remote(std::string_view addr) noexcept {
  const std::string_view trimmed = trim_ascii_sv(addr);
  return trimmed == "127.0.0.1" || trimmed == "::1" ||
         trimmed == "::ffff:127.0.0.1" || trimmed == "localhost" ||
         trimmed.starts_with("127.");
}

bool decode_chunked_body(std::string_view raw, std::string &decoded) {
  decoded.clear();
  std::size_t pos = 0;
  while (pos < raw.size()) {
    const std::size_t crlf = raw.find("\r\n", pos);
    if (crlf == std::string_view::npos) {
      return false;
    }
    std::string_view size_hdr = trim_ascii_sv(raw.substr(pos, crlf - pos));
    const std::size_t semi = size_hdr.find(';');
    if (semi != std::string_view::npos) {
      size_hdr = size_hdr.substr(0, semi);
    }
    if (size_hdr.empty()) {
      return false;
    }
    std::size_t chunk_len = 0;
    for (const char c : size_hdr) {
      const int nib = hex_nibble(c);
      if (nib < 0) {
        return false;
      }
      chunk_len = (chunk_len << 4U) | static_cast<std::size_t>(nib);
    }
    pos = crlf + 2U;
    if (chunk_len == 0U) {
      return true;
    }
    if (pos + chunk_len > raw.size()) {
      return false;
    }
    decoded.append(raw.data() + pos, chunk_len);
    pos += chunk_len;
    if (pos + 2U <= raw.size() && raw.substr(pos, 2U) == "\r\n") {
      pos += 2U;
    }
  }
  return true;
}

// Lightweight POSIX loopback HTTP/1.1 GET for refreshing cached MCP tools from
// the local Python auxiliary service without depending on cpp-httplib.
std::optional<Json> loopback_http_get_json(const std::string &host, int port,
                                           std::string_view path,
                                           std::string_view aux_token,
                                           int timeout_s) {
  if (host.empty() || port <= 0 || port > 65535) {
    return std::nullopt;
  }

  struct addrinfo hints {};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  struct addrinfo *res_list = nullptr;
  const std::string port_str = std::to_string(port);
  if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res_list) != 0 ||
      res_list == nullptr) {
    return std::nullopt;
  }
  struct AddrGuard {
    struct addrinfo *p;
    ~AddrGuard() { ::freeaddrinfo(p); }
  } addr_guard{res_list};

  int sock = -1;
  for (struct addrinfo *rp = res_list; rp != nullptr; rp = rp->ai_next) {
    sock = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
    if (sock < 0) {
      continue;
    }
#ifdef SO_NOSIGPIPE
    int one = 1;
    (void)::setsockopt(sock, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    const int flags = ::fcntl(sock, F_GETFL, 0);
    if (flags >= 0) {
      (void)::fcntl(sock, F_SETFL, flags | O_NONBLOCK);
    }
    const int rc = ::connect(sock, rp->ai_addr, rp->ai_addrlen);
    if (rc == 0) {
      break;
    }
    if (errno == EINPROGRESS) {
      struct pollfd pfd {};
      pfd.fd = sock;
      pfd.events = POLLOUT;
      if (::poll(&pfd, 1, 2000) > 0 && (pfd.revents & POLLOUT) != 0) {
        int so_err = 0;
        socklen_t slen = sizeof(so_err);
        if (::getsockopt(sock, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 &&
            so_err == 0) {
          break;
        }
      }
    }
    ::close(sock);
    sock = -1;
  }
  if (sock < 0) {
    return std::nullopt;
  }
  struct SockGuard {
    int fd;
    ~SockGuard() {
      if (fd >= 0) ::close(fd);
    }
  } sock_guard{sock};

  std::string req_wire = "GET " + std::string(path) +
                         " HTTP/1.1\r\nHost: " + host + ":" + port_str +
                         "\r\nAccept: application/json\r\nConnection: close\r\n";
  if (!aux_token.empty()) {
    req_wire += "X-MIV-Aux-Token: ";
    req_wire.append(aux_token);
    req_wire += "\r\n";
  }
  req_wire += "\r\n";

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
  std::size_t sent = 0;
  while (sent < req_wire.size()) {
    const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            deadline - std::chrono::steady_clock::now())
                            .count();
    if (rem_ms <= 0) {
      return std::nullopt;
    }
    struct pollfd pfd {};
    pfd.fd = sock;
    pfd.events = POLLOUT;
    if (::poll(&pfd, 1, static_cast<int>(std::min<long long>(rem_ms, 1000))) <=
        0) {
      continue;
    }
    const ssize_t n =
        ::send(sock, req_wire.data() + sent, req_wire.size() - sent, 0);
    if (n > 0) {
      sent += static_cast<std::size_t>(n);
    } else if (n < 0 && errno != EINTR && errno != EAGAIN &&
               errno != EWOULDBLOCK) {
      return std::nullopt;
    }
  }

  std::string raw_resp;
  raw_resp.reserve(4096);
  while (true) {
    const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            deadline - std::chrono::steady_clock::now())
                            .count();
    if (rem_ms <= 0) {
      break;
    }
    struct pollfd pfd {};
    pfd.fd = sock;
    pfd.events = POLLIN;
    const int pr =
        ::poll(&pfd, 1, static_cast<int>(std::min<long long>(rem_ms, 1000)));
    if (pr < 0) {
      if (errno == EINTR) continue;
      return std::nullopt;
    }
    if (pr == 0) {
      continue;
    }
    char buf[4096];
    const ssize_t n = ::recv(sock, buf, sizeof(buf), 0);
    if (n == 0) {
      break;
    }
    if (n > 0) {
      raw_resp.append(buf, static_cast<std::size_t>(n));
      if (raw_resp.size() > 16U * 1024U * 1024U) {
        return std::nullopt;
      }
    } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
      return std::nullopt;
    }
  }

  const std::size_t hdr_end = raw_resp.find("\r\n\r\n");
  if (hdr_end == std::string::npos) {
    return std::nullopt;
  }
  const std::string_view hdr_block(raw_resp.data(), hdr_end);
  const std::size_t status_end = hdr_block.find("\r\n");
  const std::string_view status_line =
      status_end == std::string_view::npos ? hdr_block
                                           : hdr_block.substr(0, status_end);
  const std::size_t sp1 = status_line.find(' ');
  if (sp1 == std::string_view::npos) {
    return std::nullopt;
  }
  int status_code = 0;
  try {
    status_code = std::stoi(std::string(trim_ascii_sv(status_line.substr(sp1 + 1U, 4U))));
  } catch (...) {
    return std::nullopt;
  }
  if (status_code < 200 || status_code >= 300) {
    return std::nullopt;
  }

  const std::string lower_hdrs = to_lower_ascii(hdr_block);
  std::string body_str(raw_resp.data() + hdr_end + 4U,
                       raw_resp.size() - (hdr_end + 4U));
  if (lower_hdrs.find("transfer-encoding: chunked") != std::string::npos) {
    std::string unchunked;
    if (!decode_chunked_body(body_str, unchunked)) {
      return std::nullopt;
    }
    body_str = std::move(unchunked);
  }
  auto parsed = Json::parse(body_str, nullptr, false);
  if (parsed.is_discarded()) {
    return std::nullopt;
  }
  return parsed;
}

} // namespace

std::string MivControlRequest::header_value(std::string_view key) const {
  for (const auto &h : headers) {
    if (ascii_iequals(h.name, key)) {
      return h.value;
    }
  }
  return {};
}

std::optional<std::string>
MivControlRequest::query_param(std::string_view key) const {
  if (!query.empty()) {
    if (auto found = find_query_param_in_raw(query, key); found.has_value()) {
      return found;
    }
  }
  const auto [clean_path, inline_query] = split_path_and_query(path);
  (void)clean_path;
  if (!inline_query.empty()) {
    return find_query_param_in_raw(inline_query, key);
  }
  return std::nullopt;
}

MivControlPlane::MivControlPlane(ServeConfig config,
                                 std::shared_ptr<MultiModelHost> host,
                                 ProviderRegistry registry,
                                 PromptPreparationCache *prompt_prep_cache)
    : config_(std::move(config)), host_(std::move(host)),
      registry_(std::move(registry)), prompt_prep_cache_(prompt_prep_cache),
      created_ts_(unix_timestamp_now()),
      aux_snapshot_(std::make_shared<AuxRuntimeSnapshot>()) {
  if (const char *tok = std::getenv("MIV_ADMIN_TOKEN"); tok && *tok) {
    admin_token_ = tok;
  }
  if (host_ == nullptr || (!config_.allow_empty && host_->model_count() == 0)) {
    throw std::invalid_argument(
        "MivControlPlane requires a MultiModelHost with at least one model");
  }
  primary_model_id_ = host_->primary_model_id();
  resolved_aliases_ = config_.server_aliases.empty()
                          ? detect_server_aliases(config_.host)
                          : config_.server_aliases;
  if (!config_.aux_service_url.empty()) {
    auto init_snap = std::make_shared<AuxRuntimeSnapshot>();
    init_snap->url = config_.aux_service_url;
    init_snap->token = config_.aux_service_token;
    (void)parse_aux_url(config_.aux_service_url, init_snap->host,
                        init_snap->port);
    std::unique_lock lock(aux_mutex_);
    aux_snapshot_ = std::move(init_snap);
  }
}

MivControlPlane::~MivControlPlane() { stop_managed_aux(); }

void MivControlPlane::stop_managed_aux() const noexcept {
  try {
    std::lock_guard lock(aux_launch_mutex_);
    if (managed_aux_pid_ <= 0) {
      return;
    }
    const pid_t pid = managed_aux_pid_;
    managed_aux_pid_ = -1;
    if (host_ != nullptr) {
      if (const auto arb = host_->uma_arbiter()) {
        arb->unregister_child_pid(static_cast<std::int32_t>(pid));
      }
    }
    {
      std::unique_lock aux_lock(aux_mutex_);
      if (aux_snapshot_ != nullptr) {
        auto cleared = std::make_shared<AuxRuntimeSnapshot>(*aux_snapshot_);
        cleared->url.clear();
        cleared->host.clear();
        cleared->port = 0;
        cleared->token.clear();
        aux_snapshot_ = std::move(cleared);
      }
    }
    (void)::kill(pid, SIGTERM);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    int status = 0;
    while (std::chrono::steady_clock::now() < deadline) {
      const pid_t w = ::waitpid(pid, &status, WNOHANG);
      if (w == pid || w < 0) {
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    (void)::kill(pid, SIGKILL);
    (void)::waitpid(pid, &status, 0);
  } catch (...) {
  }
}

void MivControlPlane::reap_dead_managed_aux() const noexcept {
  try {
    std::lock_guard lock(aux_launch_mutex_);
    if (managed_aux_pid_ <= 0) {
      return;
    }
    int status = 0;
    const pid_t w = ::waitpid(managed_aux_pid_, &status, WNOHANG);
    if (w == managed_aux_pid_ || (w < 0 && errno == ECHILD)) {
      const pid_t reaped_pid = managed_aux_pid_;
      managed_aux_pid_ = -1;
      if (host_ != nullptr) {
        if (const auto arb = host_->uma_arbiter()) {
          arb->unregister_child_pid(static_cast<std::int32_t>(reaped_pid));
        }
      }
      std::unique_lock aux_lock(aux_mutex_);
      if (aux_snapshot_ != nullptr) {
        auto next = std::make_shared<AuxRuntimeSnapshot>(*aux_snapshot_);
        next->url.clear();
        next->host.clear();
        next->port = 0;
        next->token.clear();
        aux_snapshot_ = std::move(next);
      }
    }
  } catch (...) {
  }
}

void MivControlPlane::record_client_disconnect(std::string_view route,
                                               bool is_stream,
                                               std::string_view phase) noexcept {
  (is_stream ? client_disconnects_stream_ : client_disconnects_non_stream_)
      .fetch_add(1, std::memory_order_relaxed);
  try {
    if (const char *path = std::getenv("MIV_LOG_LEVEL_FILE"); path && *path) {
      std::ifstream setting(path);
      std::string level;
      setting >> level;
      if (level == "ERROR" || level == "WARNING") {
        return;
      }
    }
    std::clog << "[ninfer-metal-serve] INFO client_disconnect route=" << route
              << " mode=" << (is_stream ? "stream" : "non_stream")
              << " phase=" << phase << "\n";
  } catch (...) {
  }
}

void MivControlPlane::log_http_access(std::string_view raw_path,
                                      int status) const noexcept {
  try {
    const char *log_file = std::getenv("MIV_LOG_LEVEL_FILE");
    if (!log_file || !*log_file) {
      return;
    }
    const auto [path, _] = split_path_and_query(raw_path);
    static constexpr std::array<const char *, 5> kLevels = {
        "ERROR", "WARNING", "INFO", "DEBUG", "TRACE"};
    const bool generation =
        path == "/v1/chat/completions" || path == "/v1/v1/chat/completions" ||
        path == "/v1/completions" || path == "/v1/v1/completions" ||
        path == "/v1/messages" || path == "/messages" ||
        path == "/v1/v1/messages" || path == "/v1/responses" ||
        path == "/responses" || path == "/v1/v1/responses";
    const int severity = status >= 500 ? 0
                         : status >= 400 ? 1
                         : generation ? 2
                         : path.starts_with("/v1/") ? 3
                                                    : 4;
    std::ifstream setting(log_file);
    std::string level;
    setting >> level;
    const auto found = std::find(kLevels.begin(), kLevels.end(), level);
    const int threshold =
        found == kLevels.end() ? 2 : static_cast<int>(found - kLevels.begin());
    if (severity > threshold) {
      return;
    }
    const char *route = generation ? "generation"
                        : path.starts_with("/v1/models") ? "models"
                        : path == "/health" ? "health"
                        : path == "/metrics" ? "metrics"
                                             : "web";
    std::clog << "[ninfer-metal-serve] " << kLevels[severity] << " HTTP "
              << route << " " << status << "\n";
  } catch (...) {
  }
}

bool MivControlPlane::constant_time_equals(std::string_view a,
                                           std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  unsigned char diff = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    diff |= static_cast<unsigned char>(a[i] ^ b[i]);
  }
  return diff == 0;
}

std::shared_ptr<const MivControlPlane::AuxRuntimeSnapshot>
MivControlPlane::get_aux_snapshot() const {
  std::shared_lock lock(aux_mutex_);
  return aux_snapshot_;
}

bool MivControlPlane::aux_enabled() const {
  reap_dead_managed_aux();
  const auto snap = get_aux_snapshot();
  return snap != nullptr && snap->endpoint_ready();
}

std::shared_ptr<const MivControlPlane::AuxRuntimeSnapshot>
MivControlPlane::ensure_aux_started_on_demand() const {
  reap_dead_managed_aux();
  auto snap = get_aux_snapshot();
  if (snap && snap->endpoint_ready()) {
    return snap;
  }
  std::lock_guard launch_lock(aux_launch_mutex_);
  if (managed_aux_pid_ > 0) {
    int status = 0;
    const pid_t w = ::waitpid(managed_aux_pid_, &status, WNOHANG);
    if (w == managed_aux_pid_ || (w < 0 && errno == ECHILD)) {
      const pid_t reaped_pid = managed_aux_pid_;
      managed_aux_pid_ = -1;
      if (host_ != nullptr) {
        if (const auto arb = host_->uma_arbiter()) {
          arb->unregister_child_pid(static_cast<std::int32_t>(reaped_pid));
        }
      }
      std::unique_lock aux_lock(aux_mutex_);
      if (aux_snapshot_ != nullptr) {
        auto cleared = std::make_shared<AuxRuntimeSnapshot>(*aux_snapshot_);
        cleared->url.clear();
        cleared->host.clear();
        cleared->port = 0;
        cleared->token.clear();
        aux_snapshot_ = std::move(cleared);
      }
    }
  }
  snap = get_aux_snapshot();
  if (snap && snap->endpoint_ready()) {
    return snap;
  }

  const char *py_env = std::getenv("MIV_AUX_PYTHON");
  const char *script_env = std::getenv("MIV_AUX_SCRIPT");
  if (!py_env || !*py_env || !script_env || !*script_env) {
    return snap;
  }
  const std::string py_path(py_env);
  const std::string script_path(script_env);
  const char *cfg_env = std::getenv("MIV_AUX_CONFIG_FILE");
  const std::string token = "aux-" + generate_random_hex(16);

  int pipe_fds[2] = {-1, -1};
  if (::pipe(pipe_fds) != 0) {
    return snap;
  }
  struct FdGuard {
    int fd = -1;
    ~FdGuard() {
      if (fd >= 0) ::close(fd);
    }
  };
  FdGuard read_guard{pipe_fds[0]};
  FdGuard write_guard{pipe_fds[1]};

  posix_spawn_file_actions_t actions;
  if (::posix_spawn_file_actions_init(&actions) != 0) {
    return snap;
  }
  struct ActionsGuard {
    posix_spawn_file_actions_t *a;
    ~ActionsGuard() { ::posix_spawn_file_actions_destroy(a); }
  } actions_guard{&actions};

  (void)::posix_spawn_file_actions_addclose(&actions, read_guard.fd);
  (void)::posix_spawn_file_actions_adddup2(&actions, write_guard.fd,
                                           STDOUT_FILENO);
  (void)::posix_spawn_file_actions_addclose(&actions, write_guard.fd);

  std::vector<std::string> argv_storage = {
      py_path, script_path, "--port", "0", "--token", token,
  };
  if (cfg_env && *cfg_env) {
    argv_storage.emplace_back("--config-file");
    argv_storage.emplace_back(cfg_env);
  }
  std::vector<char *> argv_ptrs;
  argv_ptrs.reserve(argv_storage.size() + 1U);
  for (auto &a : argv_storage) {
    argv_ptrs.push_back(a.data());
  }
  argv_ptrs.push_back(nullptr);

  std::unordered_map<std::string, std::string> env_map;
#ifdef __APPLE__
  char **base_env = *_NSGetEnviron();
#else
  char **base_env = environ;
#endif
  if (base_env != nullptr) {
    for (char **ep = base_env; *ep != nullptr; ++ep) {
      const std::string_view entry(*ep);
      const std::size_t eq = entry.find('=');
      if (eq != std::string_view::npos) {
        env_map[std::string(entry.substr(0, eq))] =
            std::string(entry.substr(eq + 1U));
      }
    }
  }
  if (const char *ph = std::getenv("MIV_AUX_PYTHONHOME"); ph && *ph) {
    env_map["PYTHONHOME"] = ph;
  }
  if (const char *pp = std::getenv("MIV_AUX_PYTHONPATH"); pp && *pp) {
    env_map["PYTHONPATH"] = pp;
  }
  env_map["PYTHONDONTWRITEBYTECODE"] = "1";
  env_map["PYTHONNOUSERSITE"] = "1";

  std::vector<std::string> env_storage;
  env_storage.reserve(env_map.size());
  for (const auto &[k, v] : env_map) {
    env_storage.push_back(k + "=" + v);
  }
  std::vector<char *> env_ptrs;
  env_ptrs.reserve(env_storage.size() + 1U);
  for (auto &e : env_storage) {
    env_ptrs.push_back(e.data());
  }
  env_ptrs.push_back(nullptr);

  pid_t child_pid = -1;
  const int rc = ::posix_spawn(&child_pid, py_path.c_str(), &actions, nullptr,
                               argv_ptrs.data(), env_ptrs.data());
  ::close(write_guard.fd);
  write_guard.fd = -1;
  if (rc != 0 || child_pid <= 0) {
    return snap;
  }

  std::string line_buf;
  int discovered_port = 0;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(15);
  while (std::chrono::steady_clock::now() < deadline) {
    struct pollfd pfd {};
    pfd.fd = read_guard.fd;
    pfd.events = POLLIN;
    const int pr = ::poll(&pfd, 1, 100);
    if (pr > 0 && (pfd.revents & POLLIN) != 0) {
      char buf[256];
      const ssize_t n = ::read(read_guard.fd, buf, sizeof(buf));
      if (n <= 0) break;
      line_buf.append(buf, static_cast<std::size_t>(n));
      const std::size_t nl = line_buf.find('\n');
      if (nl != std::string::npos) {
        const auto parsed = Json::parse(line_buf.substr(0, nl), nullptr, false);
        if (parsed.is_object() && parsed.contains("port") &&
            parsed.at("port").is_number_integer()) {
          const int p = parsed.at("port").get<int>();
          if (p > 0 && p <= 65535) {
            discovered_port = p;
            break;
          }
        }
        break;
      }
    } else {
      int st = 0;
      if (::waitpid(child_pid, &st, WNOHANG) == child_pid) {
        child_pid = -1;
        break;
      }
    }
  }

  if (discovered_port <= 0) {
    if (child_pid > 0) {
      (void)::kill(child_pid, SIGTERM);
      int st = 0;
      (void)::waitpid(child_pid, &st, 0);
    }
    return snap;
  }

  managed_aux_pid_ = child_pid;
  if (host_ != nullptr) {
    if (const auto arb = host_->uma_arbiter()) {
      arb->register_child_pid(static_cast<std::int32_t>(child_pid));
    }
  }
  auto next =
      std::make_shared<AuxRuntimeSnapshot>(snap ? *snap : AuxRuntimeSnapshot{});
  next->url = "http://127.0.0.1:" + std::to_string(discovered_port);
  next->host = "127.0.0.1";
  next->port = discovered_port;
  next->token = token;
  {
    std::unique_lock lock(aux_mutex_);
    aux_snapshot_ = next;
  }
  return next;
}

MivAuxUpstreamInfo
MivControlPlane::get_aux_upstream(bool spawn_on_demand) const {
  if (!spawn_on_demand) {
    reap_dead_managed_aux();
  }
  const auto snap =
      spawn_on_demand ? ensure_aux_started_on_demand() : get_aux_snapshot();
  MivAuxUpstreamInfo out;
  out.max_audio_upload_mb = config_.max_audio_upload_mb;
  out.embedding_batch_size = config_.embedding_batch_size;
  if (snap != nullptr) {
    out.available = snap->endpoint_ready();
    out.base_url = snap->url;
    out.host = snap->host;
    out.port = snap->port;
    out.token = snap->token;
    out.mcp_expose_tools = snap->mcp_expose_tools;
    out.markitdown_enabled = snap->markitdown_enabled;
    out.markitdown_expose_model = snap->markitdown_expose_model;
  }
  return out;
}

void MivControlPlane::merge_cached_mcp_tools_openai(OrderedJson &tools) const {
  const auto snap = get_aux_snapshot();
  if (!snap || !snap->mcp_expose_tools ||
      !snap->cached_mcp_tools_openai.is_array() ||
      snap->cached_mcp_tools_openai.empty()) {
    return;
  }
  if (!tools.is_array()) {
    tools = OrderedJson::array();
  }
  std::unordered_set<std::string> existing;
  for (const auto &t : tools) {
    if (t.is_object() && t.contains("function") &&
        t.at("function").is_object()) {
      existing.insert(t.at("function").value("name", ""));
    }
  }
  for (const auto &mt : snap->cached_mcp_tools_openai) {
    if (!mt.is_object() || !mt.contains("function") ||
        !mt.at("function").is_object()) {
      continue;
    }
    const std::string name = mt.at("function").value("name", "");
    if (!name.empty() && existing.insert(name).second) {
      tools.push_back(mt);
    }
  }
}

std::string MivControlPlane::get_merged_mcp_tools_json(
    std::string_view existing_tools_json) const {
  OrderedJson tools = OrderedJson::array();
  const std::string_view trimmed = trim_ascii_sv(existing_tools_json);
  if (!trimmed.empty() && trimmed != "null") {
    auto parsed = OrderedJson::parse(trimmed, nullptr, false);
    if (parsed.is_array()) {
      tools = std::move(parsed);
    }
  }
  merge_cached_mcp_tools_openai(tools);
  return tools.dump();
}

std::optional<MivControlPlane::AccessRulesData>
MivControlPlane::read_access_rules_cached(std::string_view path,
                                          bool *io_error_out) const {
  if (io_error_out != nullptr) {
    *io_error_out = false;
  }
  if (path.empty()) {
    return std::nullopt;
  }
  const std::string path_str(path);
  struct stat st {};
  if (::stat(path_str.c_str(), &st) != 0) {
    if (io_error_out != nullptr) {
      *io_error_out = true;
    }
    return std::nullopt;
  }
  FileStatSignature sig{};
#ifdef __APPLE__
  sig.mtime_sec = static_cast<std::int64_t>(st.st_mtimespec.tv_sec);
  sig.mtime_nsec = static_cast<std::int64_t>(st.st_mtimespec.tv_nsec);
#else
  sig.mtime_sec = static_cast<std::int64_t>(st.st_mtime);
#endif
  sig.size = static_cast<std::uint64_t>(st.st_size);
  sig.inode = static_cast<std::uint64_t>(st.st_ino);

  {
    std::shared_lock rlock(file_cache_mutex_);
    if (access_file_cache_.loaded && access_file_cache_.path == path_str &&
        access_file_cache_.sig == sig) {
      if (!access_file_cache_.valid) {
        if (io_error_out != nullptr) {
          *io_error_out = true;
        }
        return std::nullopt;
      }
      return access_file_cache_.rules;
    }
  }

  AccessRulesData parsed;
  bool valid = false;
  try {
    std::ifstream input(path_str);
    const auto rules = Json::parse(input);
    parsed.mode = rules.at("mode").get<std::string>();
    parsed.master = rules.at("master").get<std::string>();
    const auto &keys = rules.at("keys");
    if (!keys.is_array()) {
      throw std::invalid_argument("invalid key list");
    }
    parsed.keys.reserve(keys.size());
    for (const auto &item : keys) {
      if (!item.is_object()) {
        throw std::invalid_argument("invalid key item");
      }
      parsed.keys.emplace_back(item.at("key").get<std::string>(),
                               item.value("name", std::string{}));
    }
    if (parsed.mode != "open" && parsed.mode != "localhost_open" &&
        parsed.mode != "inference" && parsed.mode != "required" &&
        parsed.mode != "inherit") {
      throw std::invalid_argument("unknown access policy");
    }
    valid = true;
  } catch (const std::exception &) {
    valid = false;
  }

  {
    std::unique_lock wlock(file_cache_mutex_);
    access_file_cache_.path = path_str;
    access_file_cache_.sig = sig;
    access_file_cache_.loaded = true;
    access_file_cache_.valid = valid;
    access_file_cache_.rules = valid ? parsed : AccessRulesData{};
  }
  if (!valid) {
    if (io_error_out != nullptr) {
      *io_error_out = true;
    }
    return std::nullopt;
  }
  return parsed;
}

MivAuthDecision MivControlPlane::authorize_user(
    std::string_view method, std::string_view path,
    const HeaderValueLookupFn &get_header, bool allow_inference_bypass,
    std::string_view remote_addr, bool allow_sub_keys) const {
  const std::string auth = get_header ? get_header("Authorization") : std::string{};
  const std::string x_api_key = get_header ? get_header("x-api-key") : std::string{};
  std::string_view bearer_token;
  if (auth.size() > 7U && ascii_iequals(std::string_view(auth).substr(0, 7U), "Bearer ")) {
    bearer_token = std::string_view(auth).substr(7U);
  }
  auto matches = [&](std::string_view key) noexcept -> bool {
    if (key.empty()) {
      return false;
    }
    return (!bearer_token.empty() && constant_time_equals(bearer_token, key)) ||
           (!x_api_key.empty() && constant_time_equals(x_api_key, key));
  };

  if (const char *file = std::getenv("MIV_ACCESS_FILE"); file && *file) {
    bool io_err = false;
    const auto rules_opt = read_access_rules_cached(file, &io_err);
    if (io_err || !rules_opt.has_value()) {
      return make_auth_denied(503,
                              "Cannot read service authentication settings",
                              "server_error", "authentication_unavailable");
    }
    const auto &rules = *rules_opt;
    const std::string &effective =
        rules.master.empty() ? config_.api_key : rules.master;
    if (!allow_sub_keys && !matches(effective)) {
      for (const auto &[k, _name] : rules.keys) {
        if (matches(k)) {
          return make_auth_denied(
              403, "Sub-keys are not permitted to access admin endpoints",
              "permission_error", "insufficient_permissions");
        }
      }
    }
    if (rules.mode == "open") {
      return MivAuthDecision{.allowed = true};
    }
    if (rules.mode == "localhost_open" && is_localhost_remote(remote_addr)) {
      return MivAuthDecision{.allowed = true};
    }
    const bool is_inference_get =
        (ascii_iequals(method, "GET") || ascii_iequals(method, "HEAD")) &&
        (path == "/v1/models" || path.starts_with("/v1/models/") ||
         path == "/v1/v1/models" || path.starts_with("/v1/v1/models/") ||
         path == "/v1/responses" || path.starts_with("/v1/responses/") ||
         path == "/v1/v1/responses" || path.starts_with("/v1/v1/responses/") ||
         path == "/responses" || path.starts_with("/responses/"));
    if (allow_inference_bypass && rules.mode == "inference" &&
        (ascii_iequals(method, "POST") || is_inference_get)) {
      return MivAuthDecision{.allowed = true};
    }
    if ((rules.mode == "inherit" && effective.empty() && rules.keys.empty()) ||
        matches(effective)) {
      return MivAuthDecision{.allowed = true};
    }
    if (allow_sub_keys) {
      for (const auto &[k, _name] : rules.keys) {
        if (matches(k)) {
          return MivAuthDecision{.allowed = true};
        }
      }
    }
  } else if (config_.api_key.empty() || matches(config_.api_key)) {
    return MivAuthDecision{.allowed = true};
  }

  return make_auth_denied(401, "Invalid or missing API key",
                          "authentication_error", "invalid_api_key");
}

void MivActiveClientRegistry::add(const std::string &model,
                                  const std::string &client, int delta) {
  std::scoped_lock lock(mu_);
  auto key = std::make_pair(model, client);
  auto it = counts_.find(key);
  const int next = (it == counts_.end() ? 0 : it->second) + delta;
  if (next <= 0) {
    if (it != counts_.end()) {
      counts_.erase(it);
    }
  } else if (it == counts_.end()) {
    counts_.emplace(std::move(key), next);
  } else {
    it->second = next;
  }
}

void MivActiveClientRegistry::register_request(
    std::string id, std::string model, std::string client,
    std::string harness, std::uint64_t prompt_tokens,
    std::shared_ptr<PrefillProgressState> progress,
    std::function<void()> cancel_fn) {
  const auto now = std::chrono::steady_clock::now();
  std::scoped_lock lock(mu_);
  auto key = std::make_pair(model, client);
  counts_[std::move(key)] += 1;
  if (id.empty()) {
    return;
  }
  auto entry = std::make_shared<InFlightEntry>();
  entry->id = id;
  entry->model = std::move(model);
  entry->client = std::move(client);
  entry->harness = std::move(harness);
  entry->prompt_tokens = prompt_tokens;
  entry->started_at = now;
  entry->prefill_sample_at = now;
  entry->progress = std::move(progress);
  entry->cancel_fn = std::move(cancel_fn);
  if (!requests_.contains(id)) {
    request_order_.push_back(id);
  }
  requests_[std::move(id)] = std::move(entry);
}

void MivActiveClientRegistry::mark_request_generating(
    std::string_view id, std::size_t added_tokens) noexcept {
  if (id.empty()) {
    return;
  }
  try {
    std::scoped_lock lock(mu_);
    const auto it = requests_.find(std::string(id));
    if (it == requests_.end() || it->second == nullptr) {
      return;
    }
    it->second->generating_seen = true;
    it->second->output_tokens += added_tokens;
    if (it->second->progress != nullptr) {
      const auto tot =
          it->second->progress->total_tokens.load(std::memory_order_relaxed);
      if (tot > 0U) {
        it->second->progress->processed_tokens.store(tot,
                                                     std::memory_order_relaxed);
      }
      it->second->progress->phase.store(2U, std::memory_order_release);
    }
  } catch (...) {
  }
}

void MivActiveClientRegistry::remove_request(std::string_view id) {
  if (id.empty()) {
    return;
  }
  std::scoped_lock lock(mu_);
  const std::string key_id(id);
  const auto it = requests_.find(key_id);
  if (it == requests_.end()) {
    return;
  }
  if (it->second != nullptr) {
    const auto ckey = std::make_pair(it->second->model, it->second->client);
    const auto cit = counts_.find(ckey);
    if (cit != counts_.end()) {
      if (cit->second <= 1) {
        counts_.erase(cit);
      } else {
        --(cit->second);
      }
    }
  }
  requests_.erase(it);
  std::erase(request_order_, key_id);
}

bool MivActiveClientRegistry::cancel_request(std::string_view id) {
  if (id.empty()) {
    return false;
  }
  std::function<void()> fn;
  {
    std::scoped_lock lock(mu_);
    const auto it = requests_.find(std::string(id));
    if (it == requests_.end() || it->second == nullptr) {
      return false;
    }
    fn = it->second->cancel_fn;
  }
  if (fn) {
    try {
      fn();
    } catch (...) {
    }
  }
  return static_cast<bool>(fn);
}

std::vector<std::pair<std::string, int>>
MivActiveClientRegistry::clients_for(std::string_view model) const {
  std::vector<std::pair<std::string, int>> out;
  std::scoped_lock lock(mu_);
  for (const auto &[key, count] : counts_) {
    if (key.first == model && count > 0) {
      out.emplace_back(key.second, count);
    }
  }
  return out;
}

std::vector<MivActiveClientDetail>
MivActiveClientRegistry::detailed_clients_for(std::string_view model) const {
  const auto now = std::chrono::steady_clock::now();
  std::map<std::string, MivActiveClientDetail> by_client;
  std::scoped_lock lock(mu_);
  for (const auto &[key, count] : counts_) {
    if (key.first == model && count > 0) {
      auto &d = by_client[key.second];
      d.name = key.second;
      d.active_requests = count;
    }
  }
  for (const auto &rid : request_order_) {
    const auto it = requests_.find(rid);
    if (it == requests_.end() || it->second == nullptr ||
        it->second->model != model) {
      continue;
    }
    InFlightEntry &e = *it->second;
    auto &d = by_client[e.client];
    d.name = e.client;
    if (d.active_requests == 0) {
      d.active_requests = 1;
    }

    std::uint64_t total = e.prompt_tokens;
    std::uint64_t processed = 0;
    std::uint64_t cached = 0;
    bool is_prefill = !e.generating_seen;
    if (e.progress != nullptr) {
      const std::uint8_t raw_phase =
          e.progress->phase.load(std::memory_order_acquire);
      const std::uint64_t ptot =
          e.progress->total_tokens.load(std::memory_order_relaxed);
      const std::uint64_t pproc =
          e.progress->processed_tokens.load(std::memory_order_relaxed);
      const std::uint64_t pcache =
          e.progress->cached_tokens.load(std::memory_order_relaxed);
      if (ptot > 0U) {
        total = ptot;
      }
      processed = pproc;
      cached = std::min(pcache, total);
      if (raw_phase == 2U || e.generating_seen ||
          (total > 0U && processed >= total && raw_phase != 0U)) {
        is_prefill = false;
      } else {
        is_prefill = true;
      }
    }

    const double elapsed =
        std::max(0.0, std::chrono::duration<double>(now - e.started_at).count());
    double speed_tps = e.last_prefill_speed_tps;
    if (is_prefill) {
      ++d.prefill_active;
      const std::uint64_t base_proc = std::max(processed, cached);
      const double sample_dt =
          std::chrono::duration<double>(now - e.prefill_sample_at).count();
      if (base_proc > e.prefill_sample_processed && sample_dt > 0.02) {
        const double inst_tps =
            static_cast<double>(base_proc - e.prefill_sample_processed) /
            sample_dt;
        speed_tps = (speed_tps > 0.0) ? (0.4 * speed_tps + 0.6 * inst_tps)
                                      : inst_tps;
        e.prefill_sample_processed = base_proc;
        e.prefill_sample_at = now;
        e.last_prefill_speed_tps = speed_tps;
      } else if (speed_tps <= 0.0 && base_proc > cached && elapsed > 0.05) {
        speed_tps = static_cast<double>(base_proc - cached) / elapsed;
        e.prefill_sample_processed = base_proc;
        e.prefill_sample_at = now;
        e.last_prefill_speed_tps = speed_tps;
      }
    } else {
      ++d.generating_active;
      processed = std::max(processed, total);
    }

    std::optional<double> eta_s;
    if (is_prefill && speed_tps > 1.0 && total > processed) {
      eta_s = static_cast<double>(total - processed) / speed_tps;
    }

    MivActiveRequestSnapshot snap;
    snap.id = e.id;
    snap.client = e.client;
    snap.harness = e.harness;
    snap.phase = is_prefill ? "prefill" : "generating";
    snap.processed_tokens = processed;
    snap.total_tokens = total;
    snap.cached_tokens = cached;
    snap.speed_tps = std::round(speed_tps * 10.0) / 10.0;
    if (eta_s.has_value()) {
      snap.eta_seconds = std::round(*eta_s * 10.0) / 10.0;
    }
    snap.elapsed_seconds = std::round(elapsed * 10.0) / 10.0;
    snap.output_tokens = e.output_tokens;
    d.requests.push_back(std::move(snap));
  }

  std::vector<MivActiveClientDetail> out;
  out.reserve(by_client.size());
  for (auto &[_, detail] : by_client) {
    out.push_back(std::move(detail));
  }
  std::sort(out.begin(), out.end(),
            [](const MivActiveClientDetail &a, const MivActiveClientDetail &b) {
              return a.active_requests > b.active_requests ||
                     (a.active_requests == b.active_requests &&
                      a.name < b.name);
            });
  return out;
}

MivUsageLog::MivUsageLog() {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  epoch_ = std::to_string(
      std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

void MivUsageLog::push(MivUsageRecord record) {
  std::scoped_lock lock(mu_);
  record.id = next_id_++;
  records_.push_back(std::move(record));
  while (records_.size() > kCapacity) {
    records_.pop_front();
  }
}

nlohmann::json MivUsageLog::since(std::uint64_t after,
                                  std::size_t limit) const {
  auto out = nlohmann::json::array();
  std::uint64_t last_id = after;
  {
    std::scoped_lock lock(mu_);
    for (const auto &r : records_) {
      if (r.id <= after) {
        continue;
      }
      if (out.size() >= limit) {
        break;
      }
      out.push_back({{"id", r.id},
                     {"ts_ms", r.ts_ms},
                     {"model", r.model},
                     {"client", r.client},
                     {"harness", r.harness},
                     {"finish", r.finish},
                     {"prompt_tokens", r.prompt_tokens},
                     {"cached_tokens", r.cached_tokens},
                     {"output_tokens", r.output_tokens},
                     {"ttft_ms", r.ttft_ms},
                     {"decode_tps", r.decode_tps},
                     {"duration_ms", r.duration_ms}});
      last_id = r.id;
    }
  }
  return {{"epoch", epoch_}, {"last_id", last_id}, {"records", std::move(out)}};
}

MivClientLease::MivClientLease(
    std::shared_ptr<MivActiveClientRegistry> registry,
    std::shared_ptr<MivUsageLog> usage, std::string request_id,
    std::string model, std::string client, std::string harness,
    std::uint64_t prompt_tokens,
    std::shared_ptr<PrefillProgressState> progress,
    std::function<void()> cancel_fn)
    : registry_(std::move(registry)), usage_(std::move(usage)),
      request_id_(std::move(request_id)), model_(std::move(model)),
      client_(std::move(client)), harness_(std::move(harness)),
      prompt_tokens_(prompt_tokens),
      wall_ms_(std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
                   .count()),
      start_(std::chrono::steady_clock::now()) {
  if (registry_) {
    if (!request_id_.empty()) {
      registry_->register_request(request_id_, model_, client_, harness_,
                                  prompt_tokens_, std::move(progress),
                                  std::move(cancel_fn));
    } else {
      registry_->add(model_, client_, 1);
    }
  }
}

void MivClientLease::on_tokens(std::size_t count) noexcept {
  if (count == 0U) {
    return;
  }
  const auto now = std::chrono::steady_clock::now();
  bool should_mark = false;
  {
    std::scoped_lock lock(mu_);
    if (finished_) {
      return;
    }
    if (!has_first_) {
      has_first_ = true;
      first_ = now;
      first_event_tokens_ = count;
    }
    last_ = now;
    output_tokens_ += count;
    should_mark = !request_id_.empty();
  }
  if (should_mark && registry_) {
    registry_->mark_request_generating(request_id_, count);
  }
}

void MivClientLease::finish(std::string_view reason, bool has_cached,
                            std::uint64_t cached_tokens) noexcept {
  try {
    MivUsageRecord rec;
    {
      std::scoped_lock lock(mu_);
      if (finished_) {
        return;
      }
      finished_ = true;
      using ms = std::chrono::duration<double, std::milli>;
      const auto end = std::chrono::steady_clock::now();
      rec.ts_ms = wall_ms_;
      rec.model = model_;
      rec.client = client_;
      rec.harness = harness_;
      rec.finish = std::string(reason);
      rec.prompt_tokens = prompt_tokens_;
      rec.cached_tokens = has_cached ? std::min(cached_tokens, prompt_tokens_) : 0;
      rec.output_tokens = output_tokens_;
      rec.duration_ms = ms(end - start_).count();
      if (has_first_) {
        rec.ttft_ms = ms(first_ - start_).count();
        const double decode_s = std::chrono::duration<double>(last_ - first_).count();
        const auto decoded = output_tokens_ - first_event_tokens_;
        if (decoded > 0 && decode_s > 1e-4) {
          rec.decode_tps = static_cast<double>(decoded) / decode_s;
        }
      }
    }
    if (registry_) {
      if (!request_id_.empty()) {
        registry_->remove_request(request_id_);
      } else {
        registry_->add(model_, client_, -1);
      }
    }
    if (usage_) {
      usage_->push(std::move(rec));
    }
  } catch (...) {
  }
}

std::string
MivControlPlane::detect_harness(const HeaderValueLookupFn &get_header) {
  if (!get_header) {
    return "未知";
  }
  auto lower = [](std::string v) {
    for (auto &c : v) {
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return v;
  };
  const std::string ua = lower(get_header("User-Agent"));
  const std::string originator = lower(get_header("originator"));
  auto has = [&](std::string_view needle) {
    return ua.find(needle) != std::string::npos ||
           originator.find(needle) != std::string::npos;
  };
  if (has("codex") || !get_header("x-codex-turn-metadata").empty()) {
    return "Codex";
  }
  if (has("claude-cli") || has("claude-code") ||
      !get_header("x-claude-code-session-id").empty()) {
    return "Claude Code";
  }
  static const std::pair<std::string_view, std::string_view> kKnown[] = {
      {"opencode", "OpenCode"},   {"kilo", "Kilo Code"},
      {"roo", "Roo Code"},        {"cline", "Cline"},
      {"cursor", "Cursor"},       {"continue", "Continue"},
      {"zed", "Zed"},             {"aider", "Aider"},
      {"dsh", "DSH"},             {"pi-ai", "DSH / pi-ai"},
      {"open-webui", "Open WebUI"}, {"openwebui", "Open WebUI"},
      {"lobe", "LobeChat"},       {"cherry", "Cherry Studio"},
      {"chatbox", "Chatbox"},     {"librechat", "LibreChat"},
      {"goose", "Goose"},         {"gemini-cli", "Gemini CLI"},
      {"openclaw", "OpenClaw"},   {"hermes", "Hermes"},
      {"miv-bench", "MIV Bench"}, {"miv", "MIV"},
      {"langchain", "LangChain"}, {"llamaindex", "LlamaIndex"},
      {"litellm", "LiteLLM"},     {"openai/python", "OpenAI SDK (Python)"},
      {"openai/js", "OpenAI SDK (JS)"}, {"anthropic/python", "Anthropic SDK (Python)"},
      {"anthropic/js", "Anthropic SDK (JS)"}, {"curl", "curl"},
      {"python-httpx", "Python httpx"}, {"python-requests", "Python requests"},
      {"aiohttp", "Python aiohttp"},
  };
  for (const auto &[needle, name] : kKnown) {
    if (has(needle)) {
      return std::string(name);
    }
  }
  if (!get_header("anthropic-version").empty()) {
    return "Anthropic API";
  }
  if (ua.empty()) {
    return "未知";
  }
  const std::string raw = get_header("User-Agent");
  const auto cut = raw.find_first_of(" /");
  return raw.substr(0, std::min<std::size_t>(cut, 32U));
}

MivControlResponse
MivControlPlane::handle_usage_requests(const MivControlRequest &req) const {
  std::uint64_t after = 0;
  std::size_t limit = 2000;
  try {
    if (const auto v = req.query_param("after"); v && !v->empty()) {
      after = std::stoull(*v);
    }
    if (const auto v = req.query_param("limit"); v && !v->empty()) {
      limit = std::clamp<std::size_t>(std::stoull(*v), 1U, 5000U);
    }
  } catch (...) {
  }
  return make_json_response(200, usage_log_->since(after, limit));
}

std::string
MivControlPlane::identify_client(const HeaderValueLookupFn &get_header) const {
  const std::string auth = get_header ? get_header("Authorization") : std::string{};
  std::string token = get_header ? get_header("x-api-key") : std::string{};
  if (auth.size() > 7U && ascii_iequals(std::string_view(auth).substr(0, 7U), "Bearer ")) {
    token = auth.substr(7U);
  }
  if (token.empty()) {
    return "$anonymous";
  }
  std::string master = config_.api_key;
  if (const char *file = std::getenv("MIV_ACCESS_FILE"); file && *file) {
    if (const auto rules = read_access_rules_cached(file); rules.has_value()) {
      if (!rules->master.empty()) {
        master = rules->master;
      }
      for (const auto &[k, name] : rules->keys) {
        if (constant_time_equals(token, k)) {
          return name.empty() ? std::string("$unnamed") : name;
        }
      }
    }
  }
  if (!master.empty() && constant_time_equals(token, master)) {
    return "$master";
  }
  return "$unknown";
}

std::unique_ptr<MivClientLease> MivControlPlane::acquire_client_lease(
    std::string model_id, const HeaderValueLookupFn &get_header,
    std::uint64_t prompt_tokens, std::string request_id,
    std::shared_ptr<PrefillProgressState> progress,
    std::function<void()> cancel_fn) const {
  return std::make_unique<MivClientLease>(
      active_clients_, usage_log_, std::move(request_id), std::move(model_id),
      identify_client(get_header), detect_harness(get_header), prompt_tokens,
      std::move(progress), std::move(cancel_fn));
}

MivAuthDecision MivControlPlane::authorize_admin(
    const HeaderValueLookupFn &get_header) const {
  if (!admin_token_.empty()) {
    const std::string presented =
        get_header ? get_header("X-MIV-Admin-Token") : std::string{};
    if (constant_time_equals(presented, admin_token_)) {
      return MivAuthDecision{.allowed = true};
    }
    return make_auth_denied(401, "Invalid or missing admin token",
                            "authentication_error", "invalid_admin_token");
  }
  return authorize_user("POST", "/v1/admin", get_header,
                        /*allow_inference_bypass=*/false, {},
                        /*allow_sub_keys=*/false);
}

MivAuthDecision MivControlPlane::authorize_internal(
    const HeaderValueLookupFn &get_header) const {
  const auto snap = get_aux_snapshot();
  const std::string expected_aux_token =
      (snap && !snap->token.empty()) ? snap->token : config_.aux_service_token;
  const std::string presented_aux =
      get_header ? get_header("X-MIV-Aux-Token") : std::string{};

  if (!expected_aux_token.empty() && !presented_aux.empty()) {
    if (constant_time_equals(presented_aux, expected_aux_token)) {
      return MivAuthDecision{.allowed = true};
    }
    if (admin_token_.empty()) {
      return make_auth_denied(401, "Invalid auxiliary service token",
                              "authentication_error", "invalid_aux_token");
    }
  }
  return authorize_admin(get_header);
}

MivAuthDecision MivControlPlane::check_auth(
    std::string_view method, std::string_view raw_path,
    const HeaderValueLookupFn &get_header,
    std::string_view remote_addr) const {
  if (ascii_iequals(method, "OPTIONS")) {
    return MivAuthDecision{.allowed = true};
  }
  const auto [path, _] = split_path_and_query(raw_path);
  const bool is_request_cancel =
      path.starts_with("/v1/requests/") && path.ends_with("/cancel") &&
      path.size() > std::string_view("/v1/requests//cancel").size();
  const bool is_model_slots =
      (path.starts_with("/v1/models/") && path.ends_with("/slots") &&
       path.size() > std::string_view("/v1/models//slots").size()) ||
      (path.starts_with("/v1/v1/models/") && path.ends_with("/slots") &&
       path.size() > std::string_view("/v1/v1/models//slots").size());
  if (path == "/v1/models/load" || path == "/v1/models/unload" ||
      path == "/v1/models/pin" || path == "/v1/cache/clear" ||
      path == "/v1/cache/reap" || path == "/v1/storage/volumes" ||
      path == "/v1/usage/requests" || is_request_cancel || is_model_slots ||
      path == "/v1/config/toml" || path == "/v1/config/validate-toml") {
    return authorize_admin(get_header);
  }
  if (path == "/internal/aux/register" || path == "/internal/mcp/reload" ||
      path.starts_with("/internal/")) {
    return authorize_internal(get_header);
  }
  if (path.starts_with("/v1/") || path == "/rerank" ||
      path == "/responses" || path.starts_with("/responses/") ||
      path == "/messages" || path.starts_with("/messages/")) {
    return authorize_user(method, path, get_header,
                          /*allow_inference_bypass=*/true, remote_addr);
  }
  return MivAuthDecision{.allowed = true};
}

MivDashboardAsset
MivControlPlane::get_dashboard_asset(std::string_view raw_path) noexcept {
  const auto [path, _] = split_path_and_query(raw_path);
  if (path == "/" || path == "/miv" || path == "/miv/" ||
      path == "/miv/index.html") {
    return MivDashboardAsset{
        .found = true,
        .data = web::index,
        .size = sizeof(web::index) - 1U,
        .content_type = "text/html; charset=utf-8",
        .is_dashboard_index = true,
        .csp_header = kDashboardCspHeader,
    };
  }
  if (path == "/miv/dashboard.css") {
    return MivDashboardAsset{
        .found = true,
        .data = web::css,
        .size = sizeof(web::css) - 1U,
        .content_type = "text/css; charset=utf-8",
        .is_dashboard_index = false,
        .csp_header = nullptr,
    };
  }
  if (path == "/miv/dashboard.js") {
    return MivDashboardAsset{
        .found = true,
        .data = web::js,
        .size = sizeof(web::js) - 1U,
        .content_type = "text/javascript; charset=utf-8",
        .is_dashboard_index = false,
        .csp_header = nullptr,
    };
  }
  if (path == "/miv/logo.svg") {
    return MivDashboardAsset{
        .found = true,
        .data = web::logo,
        .size = sizeof(web::logo) - 1U,
        .content_type = "image/svg+xml",
        .is_dashboard_index = false,
        .csp_header = nullptr,
    };
  }
  return MivDashboardAsset{};
}

MivControlPlane::FallbackPolicyData
MivControlPlane::read_fallback_policy() const {
  FallbackPolicyData out;
  if (config_.model_fallback_file.empty()) {
    return out;
  }
  struct stat st {};
  if (::stat(config_.model_fallback_file.c_str(), &st) != 0) {
    return out;
  }
  FileStatSignature sig{};
#ifdef __APPLE__
  sig.mtime_sec = static_cast<std::int64_t>(st.st_mtimespec.tv_sec);
  sig.mtime_nsec = static_cast<std::int64_t>(st.st_mtimespec.tv_nsec);
#else
  sig.mtime_sec = static_cast<std::int64_t>(st.st_mtime);
#endif
  sig.size = static_cast<std::uint64_t>(st.st_size);
  sig.inode = static_cast<std::uint64_t>(st.st_ino);

  {
    std::shared_lock rlock(file_cache_mutex_);
    if (fallback_file_cache_.loaded &&
        fallback_file_cache_.path == config_.model_fallback_file &&
        fallback_file_cache_.sig == sig) {
      return fallback_file_cache_.policy;
    }
  }

  std::ifstream stream(config_.model_fallback_file);
  if (stream) {
    const Json policy = Json::parse(stream, nullptr, false);
    if (policy.is_object()) {
      out.enabled = policy.contains("enabled") && policy.at("enabled") == true;
      if (const auto id = policy.find("preferred");
          id != policy.end() && id->is_string()) {
        out.preferred = id->get<std::string>();
      }
      if (const auto fm = policy.find("fastModel");
          fm != policy.end() && fm->is_string()) {
        out.fast_model = fm->get<std::string>();
      } else if (const auto fm2 = policy.find("fast_model");
                 fm2 != policy.end() && fm2->is_string()) {
        out.fast_model = fm2->get<std::string>();
      }
      auto read_opt_str = [&](const char *k1, const char *k2, std::string &dst) {
        if (const auto it = policy.find(k1); it != policy.end() && it->is_string()) {
          dst = it->get<std::string>();
        } else if (const auto it2 = policy.find(k2);
                   it2 != policy.end() && it2->is_string()) {
          dst = it2->get<std::string>();
        }
      };
      read_opt_str("opusModel", "opus_model", out.opus_model);
      read_opt_str("sonnetModel", "sonnet_model", out.sonnet_model);
      read_opt_str("haikuModel", "haiku_model", out.haiku_model);
    }
  }
  {
    std::unique_lock wlock(file_cache_mutex_);
    fallback_file_cache_.path = config_.model_fallback_file;
    fallback_file_cache_.sig = sig;
    fallback_file_cache_.loaded = true;
    fallback_file_cache_.policy = out;
  }
  return out;
}

std::string MivControlPlane::effective_fast_model_id(
    const FallbackPolicyData &policy) const {
  if (!policy.fast_model.empty()) {
    return policy.fast_model;
  }
  return config_.fast_model;
}

std::shared_ptr<ModelInstance>
MivControlPlane::fallback_model(const FallbackPolicyData &policy) const {
  if (!policy.enabled) {
    return nullptr;
  }
  if (!policy.preferred.empty()) {
    const auto preferred = host_->find_model(policy.preferred);
    if (is_model_available(preferred)) {
      return preferred;
    }
  }
  for (const auto &model : host_->models()) {
    if (is_model_available(model)) {
      return model;
    }
  }
  return nullptr;
}

RequestPriority MivControlPlane::classify_request_priority(
    const ModelInstance &target, std::string_view requested_model,
    const HeaderValueLookupFn &get_header) const {
  if (get_header) {
    const std::string hdr =
        trim_and_lower_ascii(get_header("X-MIV-Priority"));
    if (hdr == "interactive") return RequestPriority::Interactive;
    if (hdr == "background") return RequestPriority::Background;
    if (hdr == "normal") return RequestPriority::Normal;
  }
  const auto policy = read_fallback_policy();
  const std::string fast_id = effective_fast_model_id(policy);
  if (!fast_id.empty() &&
      (target.id == fast_id ||
       (!target.api_alias.empty() && target.api_alias == fast_id))) {
    return RequestPriority::Interactive;
  }
  if (!requested_model.empty() && is_fast_model_alias(requested_model)) {
    return RequestPriority::Interactive;
  }
  return RequestPriority::Normal;
}

MivControlPlane::ResolvedModelSlot MivControlPlane::resolve_model_slot(
    std::string_view candidate, const FallbackPolicyData &policy) const {
  const std::string_view trimmed = trim_ascii_sv(candidate);
  if (trimmed.empty()) {
    return {};
  }
  const auto all = host_->models();
  const auto yielded = host_->yielded_models();
  const auto transitions = host_->transitions();

  auto lookup_direct = [&](std::string_view target_id) -> ResolvedModelSlot {
    if (target_id.empty()) {
      return {};
    }
    // Loaded (exact then CI)
    for (const auto &m : all) {
      if (m != nullptr &&
          (m->id == target_id ||
           (!m->api_alias.empty() && m->api_alias == target_id))) {
        return {.loaded = m};
      }
    }
    for (const auto &m : all) {
      if (m != nullptr &&
          (ascii_iequals(m->id, target_id) ||
           (!m->api_alias.empty() && ascii_iequals(m->api_alias, target_id)))) {
        return {.loaded = m};
      }
    }
    // Loading (exact then CI)
    for (const auto &t : transitions) {
      if (t.state == "loading" &&
          (t.id == target_id ||
           (!t.api_alias.empty() && t.api_alias == target_id))) {
        return {.loading = t};
      }
    }
    for (const auto &t : transitions) {
      if (t.state == "loading" &&
          (ascii_iequals(t.id, target_id) ||
           (!t.api_alias.empty() && ascii_iequals(t.api_alias, target_id)))) {
        return {.loading = t};
      }
    }
    // Yielded (exact / CI)
    if (const auto y = host_->find_yielded_model(target_id); y.has_value()) {
      return {.yielded = *y};
    }
    return {};
  };

  if (auto direct = lookup_direct(trimmed);
      direct.loaded != nullptr || direct.loading.has_value() ||
      direct.yielded.has_value()) {
    return direct;
  }

  // Independent fast-model & Claude tier resolution across loaded, loading, yielded.
  const std::string lower = trim_and_lower_ascii(trimmed);
  auto is_slot_available = [](const ResolvedModelSlot &s) {
    return (s.loaded != nullptr && is_model_available(s.loaded)) ||
           s.loading.has_value() || s.yielded.has_value();
  };

  const bool is_haiku_tier =
      lower == "haiku" || lower.starts_with("claude-haiku");
  const bool is_opus_tier = lower == "opus" || lower.starts_with("claude-opus");
  const bool is_sonnet_tier =
      lower == "sonnet" || lower.starts_with("claude-sonnet");
  const bool is_claude_tier =
      is_opus_tier || is_sonnet_tier || is_haiku_tier ||
      lower.starts_with("claude-");

  if (is_fast_model_alias(lower)) {
    if (is_haiku_tier && !policy.haiku_model.empty()) {
      if (auto hm = lookup_direct(policy.haiku_model); is_slot_available(hm)) {
        return hm;
      }
    }
    const std::string fast_id = effective_fast_model_id(policy);
    if (!fast_id.empty()) {
      if (auto fm = lookup_direct(fast_id); is_slot_available(fm)) {
        return fm;
      }
    }
  }

  if (is_claude_tier) {
    if (is_opus_tier && !policy.opus_model.empty()) {
      if (auto om = lookup_direct(policy.opus_model); is_slot_available(om)) {
        return om;
      }
    }
    if (is_sonnet_tier && !policy.sonnet_model.empty()) {
      if (auto sm = lookup_direct(policy.sonnet_model); is_slot_available(sm)) {
        return sm;
      }
    }
    if (!policy.preferred.empty()) {
      if (auto pref = lookup_direct(policy.preferred); is_slot_available(pref)) {
        return pref;
      }
    }
    for (const auto &m : all) {
      if (is_model_available(m)) {
        return {.loaded = m};
      }
    }
    for (const auto &t : transitions) {
      if (t.state == "loading") {
        return {.loading = t};
      }
    }
    if (!yielded.empty()) {
      return {.yielded = yielded.front()};
    }
  }
  return {};
}

std::shared_ptr<ModelInstance> MivControlPlane::resolve_model_candidate(
    std::string_view candidate, const FallbackPolicyData &policy) const {
  return resolve_model_slot(candidate, policy).loaded;
}

MivResolvedModel MivControlPlane::resolve_target_model(
    std::string_view requested_model, std::string_view request_path,
    const HeaderValueLookupFn &get_header, bool check_admission) const {
  (void)request_path;
  const std::string_view requested = trim_ascii_sv(requested_model);
  const bool paused = check_admission && host_->admission_paused();

  auto check_loaded_admission =
      [&](std::shared_ptr<ModelInstance> found,
          std::string_view match_key) -> MivResolvedModel {
    if (paused) {
      return MivResolvedModel{
          .error_status = 503,
          .error_type = "server_error",
          .error_code = "memory_pressure_paused",
          .error_message =
              "Server temporarily paused new admissions due to host memory pressure",
          .retry_after_1s = true,
      };
    }
    return MivResolvedModel{
        .model = found,
        .priority = classify_request_priority(*found, match_key, get_header),
    };
  };

  auto check_yielded_admission =
      [&](const YieldedModelEntry &y) -> MivResolvedModel {
    if (paused) {
      return MivResolvedModel{
          .error_status = 503,
          .error_type = "server_error",
          .error_code = "memory_pressure_yielded",
          .error_message =
              "Model '" + y.id +
              "' is currently yielded under host memory pressure",
          .retry_after_1s = true,
      };
    }
    return MivResolvedModel{
        .yielded_model_id = y.id,
        .priority = RequestPriority::Normal,
    };
  };

  auto realize_slot = [&](const ResolvedModelSlot &slot,
                          std::string_view match_key) -> std::optional<MivResolvedModel> {
    if (slot.loaded != nullptr) {
      return check_loaded_admission(slot.loaded, match_key);
    }
    if (!check_admission) {
      return std::nullopt;
    }
    if (slot.loading.has_value()) {
      std::string wait_err;
      if (host_->wait_for_loading_model(slot.loading->id,
                                        std::chrono::seconds(60), &wait_err)) {
        if (auto loaded = host_->find_model(slot.loading->id);
            loaded != nullptr) {
          return check_loaded_admission(std::move(loaded), match_key);
        }
      }
      return MivResolvedModel{
          .error_status = 503,
          .error_type = "server_error",
          .error_code = "model_loading_failed",
          .error_message = wait_err.empty()
                               ? ("Model '" + slot.loading->id +
                                  "' failed to become ready")
                               : wait_err,
          .retry_after_1s = true,
      };
    }
    if (slot.yielded.has_value()) {
      return check_yielded_admission(*slot.yielded);
    }
    return std::nullopt;
  };

  if (requested.empty()) {
    const auto all = host_->models();
    if (all.size() == 1U) {
      return check_loaded_admission(all.front(), requested);
    }
    if (check_admission && all.empty()) {
      for (const auto &t : host_->transitions()) {
        if (t.state == "loading") {
          if (auto res = realize_slot(ResolvedModelSlot{.loading = t}, requested)) {
            return *res;
          }
        }
      }
      const auto yielded = host_->yielded_models();
      if (yielded.size() == 1U) {
        return check_yielded_admission(yielded.front());
      }
    }
    return MivResolvedModel{
        .error_status = 400,
        .error_type = "invalid_request_error",
        .error_code = "missing_model",
        .error_message =
            "model field is required when multiple models are loaded",
    };
  }

  const auto policy = read_fallback_policy();
  if (auto res = realize_slot(resolve_model_slot(requested, policy), requested)) {
    return *res;
  }

  // (d) <provider>/<model> prefix stripping: strip first segment and retry
  if (const std::size_t slash = requested.find('/');
      slash != std::string_view::npos && slash + 1U < requested.size()) {
    const std::string_view stripped =
        trim_ascii_sv(requested.substr(slash + 1U));
    if (!stripped.empty()) {
      if (auto res = realize_slot(resolve_model_slot(stripped, policy), stripped)) {
        return *res;
      }
    }
  }

  if (auto fallback = fallback_model(policy); fallback != nullptr) {
    return check_loaded_admission(std::move(fallback), requested);
  }
  if (check_admission && policy.enabled) {
    if (!policy.preferred.empty()) {
      if (const auto py = host_->find_yielded_model(policy.preferred);
          py.has_value()) {
        return check_yielded_admission(*py);
      }
    }
    const auto yielded = host_->yielded_models();
    if (!yielded.empty()) {
      return check_yielded_admission(yielded.front());
    }
  }

  return MivResolvedModel{
      .error_status = 404,
      .error_type = "invalid_request_error",
      .error_code = "model_not_found",
      .error_message = "Model '" + std::string(requested) + "' not found",
  };
}

nlohmann::json MivControlPlane::build_model_object(const ModelInstance &m) const {
  std::string lora_adapter = m.lora_adapter;
  std::string lora_mode = m.lora_adapter.empty() ? std::string{} : m.lora_mode;
  std::uint64_t lora_buffer_bytes = 0;
  std::uint32_t lora_adapted_layers = 0;
  Json result = {
      {"id", m.id},
      {"object", "model"},
      {"alias", m.api_alias},
      {"created", created_ts_},
      {"owned_by", "ninfer-metal"},
      {"status", "loaded"},
      {"pinned", m.pinned},
      {"max_model_len", m.max_context},
      {"max_context", m.max_context},
      {"max_concurrency", m.max_concurrency},
      {"provider_id", m.provider_id},
      {"backend_mode", m.backend_mode},
  };
  add_ane_request(result, m);
  add_kv_accel_request(result, m);
  add_rope_scaling_request(result, m);
  if (m.router != nullptr && m.router->is_running()) {
    try {
      const auto st = m.router->stats();
      add_runtime_settings(result, st);
      add_preflight_slot_advisory(result, m);
      if (st.max_concurrency > 0) {
        result["max_concurrency"] = st.max_concurrency;
      }
      lora_adapter = st.lora_adapter;
      lora_mode = st.lora_mode;
      lora_buffer_bytes = st.lora_buffer_bytes;
      lora_adapted_layers = st.lora_adapted_layers;
    } catch (...) {
    }
  }
  const std::int32_t eff_max_ctx = result.at("max_context").get<std::int32_t>();
  const std::int32_t native_max_pos =
      (m.chat_template != nullptr &&
       m.chat_template->metadata().max_position_embeddings > 0)
          ? m.chat_template->metadata().max_position_embeddings
          : eff_max_ctx;
  const std::int32_t max_out =
      m.max_output_tokens > 0
          ? std::min(m.max_output_tokens, eff_max_ctx)
          : std::min<std::int32_t>(32768,
                                   std::max<std::int32_t>(1, eff_max_ctx / 2));

  result["max_model_len"] = eff_max_ctx;
  result["context_length"] = eff_max_ctx;
  result["context_window"] = eff_max_ctx;
  result["native_max_position_embeddings"] = native_max_pos;
  result["max_output_tokens"] = max_out;
  result["max_tokens"] = max_out;
  result["lora_adapter"] = std::move(lora_adapter);
  result["lora_mode"] = std::move(lora_mode);
  result["lora_buffer_bytes"] = lora_buffer_bytes;
  result["lora_adapted_layers"] = lora_adapted_layers;
  const ThinkingCapabilities thinking_caps = resolve_thinking_capabilities(m);
  const std::string lower_provider = to_lower_ascii(m.provider_id);
  const bool is_vlm =
      m.vision_enabled ||
      (m.generation_defaults.is_object() &&
       m.generation_defaults.value("model_type", "") == "vlm") ||
      (m.backend_mode == "sidecar" &&
       (lower_provider.find("vlm") != std::string::npos ||
        lower_provider.find("vision") != std::string::npos));
  result["vision_enabled"] = is_vlm;
  result["vision_max_pixels"] = m.vision_max_pixels;
  result["model_type"] = is_vlm ? "vlm" : "llm";
  result["modalities"] = {
      {"input", is_vlm ? Json::array({"text", "image"}) : Json::array({"text"})},
      {"output", Json::array({"text"})},
  };
  result["reasoning_efforts"] = thinking_caps.reasoning_effort.levels;
  result["reasoning_levels"] = thinking_caps.reasoning_effort.levels;
  result["enable_thinking"] = thinking_caps.supported;
  result["supported_endpoints"] = Json::array({
      "/v1/responses",
      "/v1/responses/compact",
      "/v1/responses/input_tokens",
      "/v1/messages",
      "/v1/messages/count_tokens",
      "/v1/chat/completions",
      "/v1/completions",
  });
  result["capabilities"] = {
      {"tool_call", true},
      {"structured_output", true},
      {"json_object_best_effort", true},
      {"stateful_responses", true},
      {"responses_compact", true},
      {"context_management", true},
      {"prompt_caching", true},
      {"zstd_compression", true},
      {"thinking",
       {
           {"supported", thinking_caps.supported},
           {"mode", thinking_control_mode_to_string(thinking_caps.mode)},
           {"default_enabled", thinking_caps.default_enabled},
           {"supports_thinking_budget", thinking_caps.supports_thinking_budget},
           {"reasoning_effort",
            {
                {"supported", thinking_caps.reasoning_effort.supported},
                {"levels", thinking_caps.reasoning_effort.levels},
                {"default",
                 thinking_caps.reasoning_effort.default_level.empty()
                     ? Json(nullptr)
                     : Json(thinking_caps.reasoning_effort.default_level)},
            }},
       }},
  };
  return result;
}

nlohmann::json MivControlPlane::build_yielded_model_object(
    const YieldedModelEntry &y) const {
  return Json{
      {"id", y.id},
      {"object", "model"},
      {"alias", y.api_alias},
      {"created", created_ts_},
      {"owned_by", "ninfer-metal"},
      {"status", "yielded"},
      {"pinned", y.pinned},
      {"kvmem_persisted", y.kvmem_persisted},
      {"auto_restore_eligible", y.auto_restore_eligible},
      {"yielded_reason", y.reason},
      {"yielded_at_ms", y.yielded_at_ms},
      {"estimated_resident_bytes", y.estimated_resident_bytes},
      {"max_model_len", y.config.max_context},
      {"max_context", y.config.max_context},
      {"max_concurrency", y.config.max_concurrency},
      {"provider_id", y.config.provider},
      {"model_type", "llm"},
  };
}

MivControlResponse
MivControlPlane::handle_list_models(const MivControlRequest &req) const {
  Json data = Json::array();
  std::unordered_set<std::string> existing_ids;
  const auto all_models = host_->models();
  for (const auto &m : all_models) {
    if (m == nullptr) continue;
    Json obj = build_model_object(*m);
    existing_ids.insert(m->id);
    data.push_back(obj);
    if (!m->api_alias.empty() && m->api_alias != m->id) {
      Json alias_obj = obj;
      alias_obj["id"] = m->api_alias;
      alias_obj["alias_of"] = m->id;
      existing_ids.insert(m->api_alias);
      data.push_back(std::move(alias_obj));
    }
  }

  const auto yielded_models = host_->yielded_models();
  for (const auto &y : yielded_models) {
    if (existing_ids.contains(y.id)) {
      continue;
    }
    Json obj = build_yielded_model_object(y);
    existing_ids.insert(y.id);
    data.push_back(obj);
    if (!y.api_alias.empty() && y.api_alias != y.id &&
        !existing_ids.contains(y.api_alias)) {
      Json alias_obj = obj;
      alias_obj["id"] = y.api_alias;
      alias_obj["alias_of"] = y.id;
      existing_ids.insert(y.api_alias);
      data.push_back(std::move(alias_obj));
    }
  }

  const auto snap = get_aux_snapshot();
  if (snap && snap->cached_virtual_models.is_array()) {
    for (const auto &vm : snap->cached_virtual_models) {
      if (vm.is_object() && vm.contains("id") && vm.at("id").is_string()) {
        existing_ids.insert(vm.at("id").get<std::string>());
      }
    }
  }

  if (!all_models.empty() || !yielded_models.empty()) {
    const auto policy = read_fallback_policy();
    bool include_claude_tiers =
        !policy.opus_model.empty() || !policy.sonnet_model.empty() ||
        !policy.haiku_model.empty();
    if (!include_claude_tiers) {
      if (const char *env_flag = std::getenv("MIV_CLAUDE_DESKTOP_MODELS");
          env_flag != nullptr &&
          (std::string_view(env_flag) == "1" ||
           ascii_iequals(env_flag, "true"))) {
        include_claude_tiers = true;
      }
    }
    if (!include_claude_tiers) {
      for (const auto &[hk, hv] : req.headers) {
        if (ascii_iequals(hk, "anthropic-version") ||
            ascii_iequals(hk, "anthropic-beta")) {
          include_claude_tiers = true;
          break;
        }
        if (ascii_iequals(hk, "user-agent")) {
          const std::string lower_ua = to_lower_ascii(hv);
          if (lower_ua.find("claude") != std::string::npos ||
              lower_ua.find("anthropic") != std::string::npos) {
            include_claude_tiers = true;
            break;
          }
        }
      }
    }
    if (include_claude_tiers) {
      struct ClaudeSlot {
        const char *id;
        const char *tier;
        const char *display_name;
      };
      static constexpr std::array<ClaudeSlot, 3> kClaudeSlots = {{
          {"claude-opus", "opus", "Claude Opus (MIV)"},
          {"claude-sonnet", "sonnet", "Claude Sonnet (MIV)"},
          {"claude-haiku", "haiku", "Claude Haiku (MIV)"},
      }};
      for (const auto &slot : kClaudeSlots) {
        if (existing_ids.contains(slot.id)) {
          continue;
        }
        const auto resolved_slot = resolve_model_slot(slot.id, policy);
        Json tier_obj;
        std::string alias_target;
        if (resolved_slot.loaded != nullptr) {
          tier_obj = build_model_object(*resolved_slot.loaded);
          alias_target = resolved_slot.loaded->id;
        } else if (resolved_slot.yielded.has_value()) {
          tier_obj = build_yielded_model_object(*resolved_slot.yielded);
          alias_target = resolved_slot.yielded->id;
        } else {
          continue;
        }
        tier_obj["id"] = slot.id;
        tier_obj["alias_of"] = alias_target;
        tier_obj["display_name"] = slot.display_name;
        tier_obj["created_at"] = "2026-01-01T00:00:00Z";
        tier_obj["anthropic_family_tier"] = slot.tier;
        tier_obj["is_family_default"] = true;
        existing_ids.insert(slot.id);
        data.push_back(std::move(tier_obj));
      }
    }
  }

  if (snap && snap->cached_virtual_models.is_array()) {
    for (const auto &vm : snap->cached_virtual_models) {
      data.push_back(vm);
    }
  }
  return make_json_response(200, {{"object", "list"}, {"data", std::move(data)}});
}

MivControlResponse MivControlPlane::handle_models_status() const {
  Json models = Json::array();
  for (const auto &m : host_->models()) {
    if (m == nullptr) continue;
    const Json obj = build_model_object(*m);
    models.push_back(Json{
        {"id", m->id},
        {"loaded", true},
        {"status", "loaded"},
        {"pinned", m->pinned},
        {"model_type", obj.at("model_type")},
        {"max_context_window", obj.at("max_context")},
        {"max_tokens", obj.at("max_tokens")},
        {"reasoning_levels", obj.at("reasoning_levels")},
        {"enable_thinking", obj.at("enable_thinking")},
        {"model_alias",
         m->api_alias.empty() ? Json(nullptr) : Json(m->api_alias)},
    });
  }
  for (const auto &y : host_->yielded_models()) {
    const std::int32_t max_out =
        y.config.max_output_tokens > 0
            ? std::min(y.config.max_output_tokens, y.config.max_context)
            : std::min<std::int32_t>(
                  32768, std::max<std::int32_t>(1, y.config.max_context / 2));
    models.push_back(Json{
        {"id", y.id},
        {"loaded", false},
        {"status", "yielded"},
        {"pinned", y.pinned},
        {"kvmem_persisted", y.kvmem_persisted},
        {"auto_restore_eligible", y.auto_restore_eligible},
        {"yielded_reason", y.reason},
        {"model_type", "llm"},
        {"max_context_window", y.config.max_context},
        {"max_tokens", max_out},
        {"reasoning_levels", Json::array()},
        {"enable_thinking", false},
        {"model_alias",
         y.api_alias.empty() ? Json(nullptr) : Json(y.api_alias)},
    });
  }
  const auto snap = get_aux_snapshot();
  if (snap && snap->cached_virtual_models.is_array()) {
    for (const auto &vm : snap->cached_virtual_models) {
      if (!vm.is_object()) continue;
      const std::string vid = vm.value("id", "");
      if (vid.empty()) continue;
      const std::string vtype =
          vm.value("model_type", vid == "markitdown" ? "markitdown" : "aux");
      models.push_back(Json{
          {"id", vid},
          {"loaded", true},
          {"pinned", false},
          {"model_type", vtype},
          {"max_context_window", nullptr},
          {"max_tokens", nullptr},
          {"reasoning_levels", Json::array()},
          {"enable_thinking", false},
          {"model_alias", nullptr},
      });
    }
  }
  return make_json_response(200, {{"models", std::move(models)}});
}

MivControlResponse
MivControlPlane::handle_get_model(std::string_view requested_id) const {
  const std::string decoded = url_decode_component(requested_id, false);
  const std::string_view trimmed = trim_ascii_sv(decoded);

  const auto snap = get_aux_snapshot();
  auto find_virtual = [&](std::string_view key) -> std::optional<Json> {
    if (!snap || !snap->cached_virtual_models.is_array()) {
      return std::nullopt;
    }
    for (const auto &vm : snap->cached_virtual_models) {
      if (vm.is_object() && ascii_iequals(vm.value("id", ""), key)) {
        return vm;
      }
    }
    return std::nullopt;
  };
  if (const auto vm = find_virtual(trimmed); vm.has_value()) {
    return make_json_response(200, *vm);
  }

  // Check if a physical or custom-aliased model matches directly before Claude tier synthesis.
  bool direct_physical_or_alias = false;
  for (const auto &m : host_->models()) {
    if (m != nullptr &&
        (ascii_iequals(m->id, trimmed) ||
         (!m->api_alias.empty() && ascii_iequals(m->api_alias, trimmed)))) {
      direct_physical_or_alias = true;
      break;
    }
  }

  std::string_view slot_check = trimmed;
  if (!direct_physical_or_alias) {
    if (const std::size_t slash = slot_check.find('/');
        slash != std::string_view::npos && slash + 1U < slot_check.size()) {
      slot_check = trim_ascii_sv(slot_check.substr(slash + 1U));
      if (const auto vm = find_virtual(slot_check); vm.has_value()) {
        return make_json_response(200, *vm);
      }
    }
  }

  const auto policy = read_fallback_policy();
  auto resolved_slot = resolve_model_slot(trimmed, policy);
  if (resolved_slot.loaded == nullptr && !resolved_slot.yielded.has_value() &&
      slot_check != trimmed && !slot_check.empty()) {
    resolved_slot = resolve_model_slot(slot_check, policy);
  }
  if (resolved_slot.loaded != nullptr || resolved_slot.yielded.has_value()) {
    if (!direct_physical_or_alias) {
      const std::string lower_slot = to_lower_ascii(slot_check);
      if (lower_slot == "claude-opus" || lower_slot == "claude-sonnet" ||
          lower_slot == "claude-haiku") {
        Json tier_obj =
            resolved_slot.loaded != nullptr
                ? build_model_object(*resolved_slot.loaded)
                : build_yielded_model_object(*resolved_slot.yielded);
        tier_obj["id"] = lower_slot;
        tier_obj["alias_of"] = resolved_slot.loaded != nullptr
                                   ? resolved_slot.loaded->id
                                   : resolved_slot.yielded->id;
        tier_obj["display_name"] = lower_slot == "claude-opus"
                                       ? "Claude Opus (MIV)"
                                       : (lower_slot == "claude-sonnet"
                                              ? "Claude Sonnet (MIV)"
                                              : "Claude Haiku (MIV)");
        tier_obj["created_at"] = "2026-01-01T00:00:00Z";
        tier_obj["anthropic_family_tier"] = lower_slot.substr(7U);
        tier_obj["is_family_default"] = true;
        return make_json_response(200, std::move(tier_obj));
      }
    }
    if (resolved_slot.loaded != nullptr) {
      return make_json_response(200, build_model_object(*resolved_slot.loaded));
    }
    return make_json_response(
        200, build_yielded_model_object(*resolved_slot.yielded));
  }
  if (const auto y = host_->find_yielded_model(trimmed); y.has_value()) {
    return make_json_response(200, build_yielded_model_object(*y));
  }
  return make_openai_error_response(404, "Model '" + decoded + "' not found",
                                    "invalid_request_error", "model_not_found");
}

MivControlResponse MivControlPlane::handle_server_info() const {
  const int port = bound_port_.load(std::memory_order_acquire);
  return make_json_response(
      200, {{"host", config_.host},
            {"port", port > 0 ? port : config_.port},
            {"aliases", resolved_aliases_},
            {"sse_keepalive_mode", config_.sse_keepalive_mode},
            {"max_audio_upload_mb", config_.max_audio_upload_mb},
            {"aux_available", aux_enabled()}});
}

MivControlResponse
MivControlPlane::handle_load_model(const MivControlRequest &req) const {
  Json body;
  try {
    body = Json::parse(req.body);
  } catch (const std::exception &err) {
    return make_openai_error_response(
        400, std::string("Invalid JSON body: ") + err.what(),
        "invalid_request_error", "invalid_json");
  }
  if (!body.is_object()) {
    return make_openai_error_response(400, "Request body must be a JSON object",
                                      "invalid_request_error",
                                      "invalid_request");
  }
  const Json &model_entry =
      (body.contains("model") && body.at("model").is_object())
          ? body.at("model")
          : body;
  const Json defaults =
      (body.contains("defaults") && body.at("defaults").is_object())
          ? body.at("defaults")
          : Json::object();
  const bool replace = body.value("replace", false);
  try {
    auto mcfg = resolve_dynamic_model_config(config_, model_entry, defaults);
    validate_model_kvmem_against_pool(mcfg,
                                      host_->current_ssd_cache_pool_plan());
    (void)to_load_options(mcfg);
    const auto state =
        host_->start_async_load(std::move(mcfg), registry_, replace);
    return make_json_response(202, transition_object(state));
  } catch (const std::invalid_argument &err) {
    return make_openai_error_response(400, err.what(), "invalid_request_error",
                                      "invalid_model_config");
  } catch (const std::runtime_error &err) {
    return make_openai_error_response(409, err.what(), "invalid_request_error",
                                      "model_load_conflict");
  }
}

MivControlResponse
MivControlPlane::handle_unload_model(const MivControlRequest &req) const {
  Json body;
  try {
    body = Json::parse(req.body);
  } catch (const std::exception &err) {
    return make_openai_error_response(
        400, std::string("Invalid JSON body: ") + err.what(),
        "invalid_request_error", "invalid_json");
  }
  if (!body.is_object() || !body.contains("model") ||
      !body.at("model").is_string() ||
      body.at("model").get<std::string>().empty()) {
    return make_openai_error_response(400, "model id string is required",
                                      "invalid_request_error", "missing_model");
  }
  const std::string model_id = body.at("model").get<std::string>();
  const bool force = body.value("force", false);
  try {
    const auto state = host_->start_async_unload(model_id, force);
    return make_json_response(202, transition_object(state));
  } catch (const std::out_of_range &err) {
    return make_openai_error_response(404, err.what(), "invalid_request_error",
                                      "model_not_found");
  } catch (const std::runtime_error &err) {
    return make_openai_error_response(409, err.what(), "invalid_request_error",
                                      "model_unload_conflict");
  }
}

MivControlResponse
MivControlPlane::handle_pin_model(const MivControlRequest &req) const {
  const Json body = Json::parse(req.body, nullptr, false);
  if (body.is_discarded() || !body.is_object()) {
    return make_openai_error_response(400, "Request body must be a JSON object",
                                      "invalid_request_error",
                                      "invalid_request");
  }
  if (!body.contains("model") || !body.at("model").is_string() ||
      body.at("model").get<std::string>().empty()) {
    return make_openai_error_response(400, "model id string is required",
                                      "invalid_request_error", "missing_model");
  }
  if (!body.contains("pinned") || !body.at("pinned").is_boolean()) {
    return make_openai_error_response(400, "pinned boolean is required",
                                      "invalid_request_error",
                                      "invalid_pinned");
  }
  const std::string model_id = body.at("model").get<std::string>();
  const bool pinned = body.at("pinned").get<bool>();
  if (!host_->set_model_pinned(model_id, pinned)) {
    return make_openai_error_response(404, "Model '" + model_id + "' not found",
                                      "invalid_request_error",
                                      "model_not_found");
  }
  return make_json_response(200, {{"id", model_id}, {"pinned", pinned}});
}

MivControlResponse
MivControlPlane::handle_cancel_request(std::string_view request_id) const {
  if (request_id.empty() || !active_clients_->cancel_request(request_id)) {
    return make_openai_error_response(
        404, "Active request '" + std::string(request_id) + "' not found",
        "invalid_request_error", "request_not_found");
  }
  return make_json_response(
      200, {{"id", std::string(request_id)}, {"status", "cancelled"}});
}

MivControlResponse
MivControlPlane::handle_cache_clear(const MivControlRequest &req) {
  bool hibernate = false;
  std::string scope = "hot";
  bool include_pinned = true;
  bool shrink_idle_slots = false;
  Json body = Json::object();
  if (!req.body.empty()) {
    const Json parsed = Json::parse(req.body, nullptr, false);
    if (parsed.is_object()) {
      body = parsed;
    }
  }
  if (const auto q = req.query_param("hibernate"); q.has_value()) {
    const std::string hv = trim_and_lower_ascii(*q);
    hibernate = (hv == "true" || hv == "1" || hv == "yes" || hv == "on");
  } else if (body.contains("hibernate") && body.at("hibernate").is_boolean()) {
    hibernate = body.at("hibernate").get<bool>();
  }
  if (const auto sq = req.query_param("scope"); sq.has_value()) {
    scope = trim_and_lower_ascii(*sq);
  } else if (body.contains("scope") && body.at("scope").is_string()) {
    scope = trim_and_lower_ascii(body.at("scope").get<std::string>());
  }
  if (scope != "hot" && scope != "cold" && scope != "vision" && scope != "all") {
    return make_openai_error_response(
        400, "scope must be 'hot', 'cold', 'vision', or 'all'",
        "invalid_request_error", "invalid_scope");
  }
  if (const auto pq = req.query_param("include_pinned"); pq.has_value()) {
    const std::string pv = trim_and_lower_ascii(*pq);
    include_pinned = !(pv == "false" || pv == "0" || pv == "no" || pv == "off");
  } else if (body.contains("include_pinned") &&
             body.at("include_pinned").is_boolean()) {
    include_pinned = body.at("include_pinned").get<bool>();
  }
  if (const auto sq = req.query_param("shrink_idle_slots"); sq.has_value()) {
    const std::string sv = trim_and_lower_ascii(*sq);
    shrink_idle_slots = (sv == "true" || sv == "1" || sv == "yes" || sv == "on");
  } else if (body.contains("shrink_idle_slots") &&
             body.at("shrink_idle_slots").is_boolean()) {
    shrink_idle_slots = body.at("shrink_idle_slots").get<bool>();
  }
  if (hibernate) {
    shrink_idle_slots = true;
  }

  std::uint64_t hot_freed = 0ULL;
  std::uint64_t hot_evicted = 0ULL;
  if (scope == "hot" || scope == "all") {
    if (prompt_prep_cache_ != nullptr) {
      prompt_prep_cache_->clear();
    }
    if (hibernate) {
      hot_freed =
          host_->trim_idle_caches(std::numeric_limits<std::uint64_t>::max());
    } else {
      const auto hot_rep = host_->clear_all_hot_caches(include_pinned);
      hot_freed = hot_rep.freed_bytes;
      hot_evicted = hot_rep.evicted_entries;
    }
  }

  std::uint64_t cold_freed = 0ULL;
  std::uint64_t cold_deleted = 0ULL;
  if (scope == "cold" || scope == "all") {
    const auto cold_rep = host_->clear_all_cold_caches(
        include_pinned, /*include_dormant=*/true);
    cold_freed = cold_rep.cold_quota_freed_bytes;
    cold_deleted = cold_rep.cold_quota_evicted_sessions;
  }

  std::uint64_t vision_freed = 0ULL;
  std::uint64_t vision_evicted = 0ULL;
  if (scope == "vision" || scope == "all") {
    if (vision_preprocess_clear_fn_) {
      const auto pre_res = vision_preprocess_clear_fn_();
      vision_freed += pre_res.freed_bytes;
      vision_evicted += pre_res.evicted_entries;
    }
    const auto feat_rep = host_->clear_all_vision_caches();
    vision_freed += feat_rep.freed_bytes;
    vision_evicted += feat_rep.evicted_entries;
  }

  std::uint64_t slots_freed = 0ULL;
  std::int32_t slots_shrunk = 0;
  if (shrink_idle_slots) {
    const auto srep = host_->shrink_all_idle_slots();
    slots_freed = srep.freed_bytes;
    slots_shrunk = srep.slots_changed;
  }

  return make_json_response(
      200, {{"freed_bytes", hot_freed + cold_freed + vision_freed + slots_freed},
            {"hibernate", hibernate},
            {"scope", scope},
            {"include_pinned", include_pinned},
            {"shrink_idle_slots", shrink_idle_slots},
            {"slots_shrunk", slots_shrunk},
            {"slots_freed_bytes", slots_freed},
            {"hot_freed_bytes", hot_freed},
            {"hot_evicted_entries", hot_evicted},
            {"cold_freed_bytes", cold_freed},
            {"cold_deleted_sessions", cold_deleted},
            {"vision_freed_bytes", vision_freed},
            {"vision_evicted_entries", vision_evicted}});
}

MivControlResponse
MivControlPlane::handle_model_slots(std::string_view model_id_raw,
                                    const MivControlRequest &req) const {
  const std::string model_id = url_decode_component(model_id_raw, false);
  auto model = host_->find_model(model_id);
  if (model == nullptr) {
    return make_openai_error_response(
        404, "Model '" + model_id + "' not found",
        "invalid_request_error", "model_not_found");
  }
  Json body = Json::object();
  if (!req.body.empty()) {
    const Json parsed = Json::parse(req.body, nullptr, false);
    if (!parsed.is_object()) {
      return make_openai_error_response(
          400, "request body must be valid JSON object",
          "invalid_request_error", "invalid_json");
    }
    body = parsed;
  }
  const std::string action =
      trim_and_lower_ascii(body.value("action", std::string{}));
  if (action == "shrink_idle") {
    const std::uint64_t target_free_bytes =
        body.value("target_free_bytes", 0ULL);
    return make_json_response(
        200, slot_control_report_json(
                 host_->shrink_model_idle_slots(model->id, target_free_bytes)));
  }
  if (action == "expand") {
    const std::size_t target_slots = body.value("target_slots", 0U);
    return make_json_response(
        200, slot_control_report_json(
                 host_->expand_model_slots(model->id, target_slots)));
  }
  return make_openai_error_response(
      400, "action must be 'shrink_idle' or 'expand'",
      "invalid_request_error", "invalid_action");
}

MivControlResponse
MivControlPlane::handle_cache_reap(const MivControlRequest &req) const {
  std::uint64_t now_override = 0ULL;
  if (const auto q = req.query_param("now_unix_ms_override"); q.has_value()) {
    try {
      now_override = std::stoull(*q);
    } catch (...) {
      return make_openai_error_response(
          400, "now_unix_ms_override must be an unsigned integer",
          "invalid_request_error", "invalid_request");
    }
  } else if (!req.body.empty()) {
    const Json body = Json::parse(req.body, nullptr, false);
    if (body.is_object() && body.contains("now_unix_ms_override") &&
        body.at("now_unix_ms_override").is_number_unsigned()) {
      now_override = body.at("now_unix_ms_override").get<std::uint64_t>();
    }
  }
  const auto reap_rep = host_->run_ssd_cache_sweep_once(now_override);
  const auto snap = host_->ssd_cache_pool_snapshot();
  return make_json_response(
      200, {{"reap", kv_cache_reap_report_json(reap_rep)},
            {"pool", ssd_cache_pool_snapshot_json(snap)}});
}

MivControlResponse MivControlPlane::handle_storage_volumes() const {
  const auto detected = detect_local_storage_volumes();
  Json vols_json = Json::array();
  for (const auto &v : detected) {
    vols_json.push_back({
        {"id", v.id},
        {"name", v.name},
        {"mount_point", v.mount_point},
        {"default_cache_path", v.default_cache_path},
        {"is_internal", v.is_internal},
        {"mounted", v.mounted},
        {"writable", v.writable},
        {"total_bytes", v.total_bytes},
        {"available_bytes", v.available_bytes},
        {"recommended_auto_gb", v.recommended_auto_gb},
    });
  }
  return make_json_response(
      200, {{"volumes", std::move(vols_json)},
            {"pool", ssd_cache_pool_snapshot_json(
                         host_->ssd_cache_pool_snapshot())}});
}

MivControlResponse
MivControlPlane::handle_get_config_toml(const MivControlRequest &req) const {
  ServeConfig effective_cfg = config_;
  const auto loaded_models = host_->models();
  const auto yielded_models = host_->yielded_models();
  if (!loaded_models.empty() || !yielded_models.empty()) {
    std::vector<ModelServeConfig> live_models;
    std::unordered_set<std::string> seen_ids;
    for (const auto &m : loaded_models) {
      if (m && !m->source_config.model_dir.empty()) {
        live_models.push_back(m->source_config);
        seen_ids.insert(m->source_config.id.empty() ? m->id : m->source_config.id);
      }
    }
    for (const auto &y : yielded_models) {
      const std::string &yid = y.config.id.empty() ? y.id : y.config.id;
      if (!y.config.model_dir.empty() && !seen_ids.contains(yid)) {
        live_models.push_back(y.config);
        seen_ids.insert(yid);
      }
    }
    if (!live_models.empty()) {
      effective_cfg.models = std::move(live_models);
      effective_cfg.model_dir.clear();
    }
  }
  const std::string toml = serialize_serve_config_to_toml(effective_cfg);
  if (const auto fmt = req.query_param("format");
      fmt.has_value() && *fmt == "json") {
    return make_json_response(200, {{"toml", toml}});
  }
  return MivControlResponse{
      .status = 200,
      .content_type = "application/toml; charset=utf-8",
      .body = toml,
      .headers = {},
  };
}

MivControlResponse MivControlPlane::handle_validate_config_toml(
    const MivControlRequest &req) const {
  std::string toml_text;
  std::filesystem::path base_dir;
  const std::string ct = trim_and_lower_ascii(req.header_value("Content-Type"));
  if (ct.find("json") != std::string::npos ||
      (!req.body.empty() && req.body.front() == '{')) {
    const Json body = Json::parse(req.body, nullptr, false);
    if (body.is_object() && body.contains("toml") &&
        body.at("toml").is_string()) {
      toml_text = body.at("toml").get<std::string>();
      if (body.contains("base_dir") && body.at("base_dir").is_string()) {
        base_dir = body.at("base_dir").get<std::string>();
      }
    } else {
      toml_text = req.body;
    }
  } else {
    toml_text = req.body;
  }

  if (toml_text.empty()) {
    return make_json_response(400, {{"valid", false},
                                    {"ok", false},
                                    {"error",
                                     {{"message", "TOML payload is empty"},
                                      {"line", nullptr},
                                      {"field", "toml"}}}});
  }

  try {
    const ServeConfig parsed = parse_serve_toml_string(toml_text, base_dir);
    const auto resolved_models = resolve_model_configs(parsed);
    Json models_preview = Json::array();
    for (const auto &m : resolved_models) {
      const std::string id = resolve_model_id(m);
      Json efforts = Json::array();
      if (const auto live = host_->find_model(id); live != nullptr) {
        efforts = resolve_thinking_capabilities(*live).reasoning_effort.levels;
      }
      Json entry = {
          {"id", id},
          {"alias", m.api_alias},
          {"directory", m.model_dir},
          {"model_dir", m.model_dir},
          {"max_context", m.max_context},
          {"max_concurrency", m.max_concurrency},
          {"max_output_tokens",
           m.max_output_tokens > 0
               ? m.max_output_tokens
               : std::min<std::int32_t>(32768,
                                        std::max<std::int32_t>(
                                            1, m.max_context / 2))},
          {"kv_dtype", m.kv_dtype},
          {"spec_backend",
           spec_backend_name(m.spec_backend, m.spec_backend_auto)},
          {"reasoning_efforts", std::move(efforts)},
      };
      if (m.prefix_cache_gb.has_value()) {
        entry["prefix_cache_gb"] = *m.prefix_cache_gb;
      }
      if (m.vision_max_pixels.has_value()) {
        entry["vision_max_pixels"] = *m.vision_max_pixels;
      }
      models_preview.push_back(std::move(entry));
    }
    const std::uint64_t mem_bytes = resolve_total_memory_budget_bytes(parsed);
    Json resp = {
        {"valid", true},
        {"ok", true},
        {"server",
         {{"host", parsed.host},
          {"port", parsed.port},
          {"clamp_max_tokens", parsed.clamp_max_tokens},
          {"clamp_sampling_params", parsed.clamp_sampling_params},
          {"unsupported_media_policy",
           unsupported_media_policy_to_string(parsed.unsupported_media_policy)},
          {"strict_json_schema_policy",
           strict_json_schema_policy_to_string(
               parsed.strict_json_schema_policy)},
          {"fast_model", parsed.fast_model}}},
        {"models", std::move(models_preview)},
    };
    if (mem_bytes > 0) {
      resp["estimated_memory_bytes"] = mem_bytes;
      resp["estimated_memory_gb"] =
          static_cast<double>(mem_bytes) /
          static_cast<double>(1024ULL * 1024ULL * 1024ULL);
    }
    return make_json_response(200, resp);
  } catch (const std::exception &err) {
    const std::string msg = err.what();
    const auto line = extract_line_number_from_error(msg);
    return make_json_response(
        400, {{"valid", false},
              {"ok", false},
              {"error",
               {{"message", msg},
                {"line", line.has_value() ? Json(*line) : Json(nullptr)},
                {"field", nullptr}}}});
  }
}

MivControlResponse MivControlPlane::handle_integrations_snippet(
    const MivControlRequest &req) const {
  const std::string client =
      trim_and_lower_ascii(req.query_param("client").value_or(""));
  if (client.empty()) {
    return make_openai_error_response(
        400,
        "Query parameter 'client' is required (codex|claude|dsh|opencode|crush)",
        "invalid_request_error", "missing_client");
  }

  std::string model_id = req.query_param("model").value_or("");
  std::shared_ptr<ModelInstance> target;
  if (!model_id.empty()) {
    target = host_->find_model(model_id);
  }
  if (!target) {
    const auto all = host_->models();
    if (!all.empty()) {
      target = all.front();
      if (model_id.empty()) model_id = target->id;
    }
  }
  if (model_id.empty()) {
    model_id = primary_model_id_.empty() ? "default" : primary_model_id_;
  }

  std::int32_t max_ctx = config_.max_context;
  std::int32_t max_out =
      std::min<std::int32_t>(32768, std::max<std::int32_t>(1, max_ctx / 2));
  ThinkingCapabilities caps;
  if (target) {
    max_ctx = target->max_context;
    max_out = target->max_output_tokens > 0
                  ? std::min(target->max_output_tokens, max_ctx)
                  : std::min<std::int32_t>(
                        32768, std::max<std::int32_t>(1, max_ctx / 2));
    caps = resolve_thinking_capabilities(*target);
  }
  std::string effort = req.query_param("effort").value_or("");
  if (effort.empty()) {
    effort = !caps.reasoning_effort.default_level.empty()
                 ? caps.reasoning_effort.default_level
                 : "xhigh";
  }

  const int port = bound_port_.load(std::memory_order_acquire);
  const std::string req_host = req.header_value("Host");
  const std::string base_url =
      !req_host.empty()
          ? ("http://" + req_host)
          : ("http://" +
             (config_.host == "0.0.0.0" || config_.host == "::"
                  ? std::string("127.0.0.1")
                  : config_.host) +
             ":" + std::to_string(port > 0 ? port : config_.port));
  const std::string fast_id = effective_fast_model_id(read_fallback_policy());

  std::string target_path;
  std::string format;
  std::string content;
  if (client == "codex") {
    target_path = "~/.codex/config.toml";
    format = "toml";
    const std::int32_t compact_limit =
        static_cast<std::int32_t>(static_cast<double>(max_ctx) * 0.85);
    std::ostringstream oss;
    oss << "model = \"" << model_id << "\"\n"
        << "model_provider = \"miv\"\n"
        << "model_reasoning_effort = \"" << effort << "\"\n"
        << "model_context_window = " << max_ctx << "\n"
        << "model_auto_compact_token_limit = " << compact_limit << "\n\n"
        << "[model_providers.miv]\n"
        << "name = \"MIV Local\"\n"
        << "base_url = \"" << base_url << "/v1\"\n"
        << "wire_api = \"responses\"\n"
        << "env_key = \"MIV_API_KEY\"\n"
        << "stream_idle_timeout_ms = 300000\n";
    content = oss.str();
  } else if (client == "claude" || client == "claude-code") {
    target_path = "~/.claude/settings.json";
    format = "json";
    Json env = {
        {"ANTHROPIC_BASE_URL", base_url},
        {"ANTHROPIC_MODEL", model_id},
        {"CLAUDE_CODE_MAX_CONTEXT_TOKENS", std::to_string(max_ctx)},
        {"CLAUDE_CODE_MAX_OUTPUT_TOKENS", std::to_string(max_out)},
    };
    if (max_ctx >= 100000) {
      env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = std::to_string(
          static_cast<std::int32_t>(static_cast<double>(max_ctx) * 0.90));
    } else {
      env["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] = "85";
    }
    if (!fast_id.empty()) {
      env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = fast_id;
    }
    Json cfg = {
        {"env", std::move(env)},
        {"effortLevel", effort},
    };
    content = cfg.dump(2) + "\n";
  } else if (client == "dsh") {
    target_path = "~/.dsh/profiles/desktop/cordis.patch.yml";
    format = "yaml";
    const std::int32_t dsh_max_out =
        std::min(max_out, std::max<std::int32_t>(1, max_ctx / 4));
    max_out = dsh_max_out;
    std::ostringstream oss;
    oss << "- id: llm-pi-ai\n"
        << "  name: \"@deepseek-ai/dsh-llm-pi-ai\"\n"
        << "  config:\n"
        << "    providers:\n"
        << "      miv:\n"
        << "        displayName: MIV\n"
        << "        api: openai-responses\n"
        << "        transport: sse\n"
        << "        baseURL: \"" << base_url << "/v1\"\n"
        << "        apiKeyEnv: MIV_API_KEY\n"
        << "        models:\n"
        << "          - id: \"" << model_id << "\"\n"
        << "            name: \"" << model_id << "\"\n"
        << "            contextWindow: " << max_ctx << "\n"
        << "            maxTokens: " << dsh_max_out << "\n";
    if (!caps.reasoning_effort.levels.empty()) {
      oss << "            reasoningEfforts: {";
      for (std::size_t i = 0; i < caps.reasoning_effort.levels.size(); ++i) {
        if (i > 0) {
          oss << ", ";
        }
        const auto &lvl = caps.reasoning_effort.levels[i];
        oss << lvl << ": " << lvl;
      }
      oss << "}\n";
    }
    oss << "            input: [text]\n"
        << "- id: agent-default-model\n"
        << "  name: \"@deepseek-ai/dsh-agent-default-model\"\n"
        << "  config:\n"
        << "    provider: miv\n"
        << "    model: \"" << model_id << "\"\n";
    content = oss.str();
  } else if (client == "opencode") {
    target_path = "~/.config/opencode/opencode.json";
    format = "json";
    Json cfg = {
        {"provider",
         {{"miv",
           {{"npm", "@ai-sdk/openai-compatible"},
            {"options", {{"baseURL", base_url + "/v1"}}},
            {"models",
             {{model_id,
               {{"name", model_id},
                {"reasoning", caps.supported},
                {"tool_call", true},
                {"limit",
                 {{"context", max_ctx}, {"output", max_out}}}}}}}}}}},
    };
    content = cfg.dump(2) + "\n";
  } else if (client == "crush") {
    target_path = ".crush.json";
    format = "json";
    Json cfg = {
        {"providers",
         {{"miv",
           {{"type", "openai-compat"},
            {"base_url", base_url + "/v1"},
            {"models",
             Json::array({{{"id", model_id},
                           {"name", model_id},
                           {"context_window", max_ctx},
                           {"default_max_tokens", max_out},
                           {"can_reason", caps.supported}}})}}}}},
    };
    content = cfg.dump(2) + "\n";
  } else {
    return make_openai_error_response(
        400,
        "Unsupported client '" + client +
            "' (supported: codex, claude, dsh, opencode, crush)",
        "invalid_request_error", "unsupported_client");
  }

  return make_json_response(200, {{"client", client},
                                  {"model", model_id},
                                  {"target_path", target_path},
                                  {"format", format},
                                  {"context_window", max_ctx},
                                  {"max_output_tokens", max_out},
                                  {"effort", effort},
                                  {"content", content}});
}

MivControlResponse MivControlPlane::handle_internal_aux_register(
    const MivControlRequest &req) {
  OrderedJson body;
  try {
    body = OrderedJson::parse(req.body);
  } catch (const std::exception &err) {
    return make_openai_error_response(
        400, std::string("Invalid JSON body: ") + err.what(),
        "invalid_request_error", "invalid_json");
  }
  if (!body.is_object()) {
    return make_openai_error_response(
        400, "Request body must be a JSON object", "invalid_request_error");
  }
  const auto prev = get_aux_snapshot();
  auto next =
      std::make_shared<AuxRuntimeSnapshot>(prev ? *prev : AuxRuntimeSnapshot{});
  if (body.contains("aux_service_url") &&
      body.at("aux_service_url").is_string()) {
    const std::string new_url = body.at("aux_service_url").get<std::string>();
    if (prev && !prev->url.empty() && new_url != prev->url) {
      stop_managed_aux();
    }
    next->url = new_url;
    next->host.clear();
    next->port = 0;
    if (!next->url.empty()) {
      (void)parse_aux_url(next->url, next->host, next->port);
    }
  }
  if (body.contains("aux_service_token") &&
      body.at("aux_service_token").is_string()) {
    next->token = body.at("aux_service_token").get<std::string>();
  }
  if (body.contains("mcp_expose_tools") &&
      body.at("mcp_expose_tools").is_boolean()) {
    next->mcp_expose_tools = body.at("mcp_expose_tools").get<bool>();
  }
  if (body.contains("markitdown_enabled") &&
      body.at("markitdown_enabled").is_boolean()) {
    next->markitdown_enabled = body.at("markitdown_enabled").get<bool>();
  }
  if (body.contains("markitdown_expose_model") &&
      body.at("markitdown_expose_model").is_boolean()) {
    next->markitdown_expose_model =
        body.at("markitdown_expose_model").get<bool>();
  }
  if (body.contains("mcp_tools") && body.at("mcp_tools").is_array()) {
    next->cached_mcp_tools_openai = body.at("mcp_tools");
  } else if (!next->mcp_expose_tools) {
    next->cached_mcp_tools_openai = OrderedJson::array();
  }
  if (body.contains("virtual_models") && body.at("virtual_models").is_array()) {
    next->cached_virtual_models =
        Json::parse(body.at("virtual_models").dump(), nullptr, false);
    if (!next->cached_virtual_models.is_array()) {
      next->cached_virtual_models = Json::array();
    }
    for (auto &vm : next->cached_virtual_models) {
      if (vm.is_object() && vm.value("id", "") == "markitdown" &&
          (!vm.contains("model_type") || !vm.at("model_type").is_string() ||
           vm.at("model_type").get<std::string>().empty())) {
        vm["model_type"] = "markitdown";
      }
    }
  } else {
    next->cached_virtual_models = Json::array();
    if (next->markitdown_enabled && next->markitdown_expose_model) {
      next->cached_virtual_models.push_back(Json{
          {"id", "markitdown"},
          {"object", "model"},
          {"created", created_ts_},
          {"owned_by", "miv-aux"},
          {"model_type", "markitdown"},
      });
    }
  }
  {
    std::unique_lock lock(aux_mutex_);
    aux_snapshot_ = next;
  }
  return make_json_response(
      200, {{"ok", true},
            {"aux_available", next->endpoint_ready()},
            {"mcp_tools_count", next->cached_mcp_tools_openai.size()}});
}

MivControlResponse
MivControlPlane::handle_internal_mcp_reload(const MivControlRequest &req) {
  const auto snap = get_aux_snapshot();
  // Support direct payload push (e.g. if Rust gateway fetched /internal/mcp/tools
  // asynchronously first) as well as standalone loopback pull from Aux.
  if (!req.body.empty()) {
    const auto pushed = OrderedJson::parse(req.body, nullptr, false);
    if (pushed.is_object() &&
        (pushed.contains("tools") || pushed.contains("expose_tools"))) {
      auto next = std::make_shared<AuxRuntimeSnapshot>(
          snap ? *snap : AuxRuntimeSnapshot{});
      if (pushed.contains("expose_tools") &&
          pushed.at("expose_tools").is_boolean()) {
        next->mcp_expose_tools = pushed.at("expose_tools").get<bool>();
      }
      if (pushed.contains("tools") && pushed.at("tools").is_array()) {
        next->cached_mcp_tools_openai = pushed.at("tools");
      }
      {
        std::unique_lock lock(aux_mutex_);
        aux_snapshot_ = next;
      }
      return make_json_response(
          200, {{"ok", true},
                {"aux_available", next->endpoint_ready()},
                {"mcp_tools_count", next->cached_mcp_tools_openai.size()}});
    }
  }

  if (!snap || !snap->endpoint_ready()) {
    return make_json_response(
        200, {{"ok", true}, {"aux_available", false}, {"mcp_tools_count", 0}});
  }

  if (auto fetched = loopback_http_get_json(
          snap->host, snap->port, "/internal/mcp/tools?format=openai",
          snap->token, 5);
      fetched && fetched->is_object()) {
    auto next = std::make_shared<AuxRuntimeSnapshot>(*snap);
    if (fetched->contains("expose_tools") &&
        fetched->at("expose_tools").is_boolean()) {
      next->mcp_expose_tools = fetched->at("expose_tools").get<bool>();
    }
    if (fetched->contains("tools") && fetched->at("tools").is_array()) {
      next->cached_mcp_tools_openai =
          OrderedJson::parse(fetched->at("tools").dump(), nullptr, false);
      if (!next->cached_mcp_tools_openai.is_array()) {
        next->cached_mcp_tools_openai = OrderedJson::array();
      }
    }
    {
      std::unique_lock lock(aux_mutex_);
      aux_snapshot_ = next;
    }
    return make_json_response(
        200, {{"ok", true},
              {"aux_available", true},
              {"mcp_tools_count", next->cached_mcp_tools_openai.size()}});
  }

  return make_json_response(
      200, {{"ok", true},
            {"aux_available", true},
            {"mcp_tools_count", snap->cached_mcp_tools_openai.size()}});
}

MivControlResponse MivControlPlane::handle_health() const {
  const auto all_models = host_->models();
  const auto all_transitions = host_->transitions();
  Json loading_models_json = Json::array();
  for (const auto &t : all_transitions) {
    loading_models_json.push_back(transition_object(t));
  }
  const std::string live_primary = host_->primary_model_id();
  const std::string &reported_primary =
      !live_primary.empty() ? live_primary : primary_model_id_;
  Json models_json = Json::array();
  if (host_->is_stopping() || (!all_models.empty() && !host_->all_running())) {
    for (const auto &m : all_models) {
      models_json.push_back({
          {"id", m->id},
          {"provider_id", m->provider_id},
          {"backend_mode", m->backend_mode},
      });
      add_ane_request(models_json.back(), *m);
      add_kv_accel_request(models_json.back(), *m);
      add_rope_scaling_request(models_json.back(), *m);
    }
    return make_json_response(
        503, {{"status", "shutting_down"},
              {"model", reported_primary},
              {"version", NINFER_METAL_DISPLAY_VERSION},
              {"models", std::move(models_json)},
              {"loading_models", std::move(loading_models_json)}});
  }

  std::int32_t total_max_concurrency = 0;
  std::int32_t total_active = 0;
  std::string primary_backend;
  std::string primary_lora_adapter;
  std::string primary_lora_mode;
  std::uint64_t total_lora_buffer_bytes = 0;
  std::uint32_t total_lora_adapted_layers = 0;
  bool captured_primary_lora = false;
  std::size_t healthy_count = 0;
  std::size_t unhealthy_count = 0;
  std::uint64_t hot_used_bytes = 0;
  std::uint64_t hot_pinned_bytes = 0;
  std::uint64_t hot_warm_bytes = 0;
  std::uint64_t hot_budget_bytes = 0;
  std::uint64_t hot_elastic_ceiling_bytes = 0;
  std::uint64_t hot_entries = 0;
  std::uint64_t hot_pinned_entries = 0;
  bool any_hot_elastic_enabled = false;
  std::uint64_t vision_feat_used = 0;
  std::uint64_t vision_feat_budget = 0;
  std::uint64_t vision_feat_entries = 0;
  bool any_has_vision = false;
  bool any_slot_memory_capped = false;
  for (const auto &m : all_models) {
    try {
      const auto cap = m->router->capacity();
      const auto st = m->router->stats();
      const auto resident = m->router->resident_memory_bytes();
      if (primary_backend.empty()) {
        primary_backend = st.backend_kind;
      }
      if (!captured_primary_lora) {
        primary_lora_adapter = st.lora_adapter;
        primary_lora_mode = st.lora_mode;
        captured_primary_lora = true;
      }
      total_lora_buffer_bytes += st.lora_buffer_bytes;
      total_lora_adapted_layers += st.lora_adapted_layers;
      total_max_concurrency += cap.max_concurrency;
      total_active += cap.active_requests;
      hot_used_bytes += st.prefix_cache_used_bytes;
      hot_pinned_bytes += st.prefix_cache_pinned_bytes;
      hot_warm_bytes += st.prefix_cache_warm_bytes;
      hot_budget_bytes += st.prefix_cache_budget_bytes;
      hot_elastic_ceiling_bytes += st.prefix_cache_elastic_ceiling_bytes;
      hot_entries += st.prefix_cache_entries;
      hot_pinned_entries += st.prefix_pinned_entries;
      if (st.prefix_cache_elastic_enabled) {
        any_hot_elastic_enabled = true;
      }
      if (st.has_vision) {
        any_has_vision = true;
      }
      vision_feat_used += st.vision_feature_cache_used_bytes;
      vision_feat_budget += st.vision_feature_cache_budget_bytes;
      vision_feat_entries += st.vision_feature_cache_entries;
      ++healthy_count;
      models_json.push_back({
          {"id", m->id},
          {"provider_id", m->provider_id},
          {"backend_mode", m->backend_mode},
          {"status", "ok"},
          {"pinned", m->pinned},
          {"max_context", m->max_context},
          {"backend", st.backend_kind},
          {"max_concurrency", cap.max_concurrency},
          {"active_requests", cap.active_requests},
          {"resident_memory_bytes", resident},
          {"lora_adapter", st.lora_adapter},
          {"lora_mode", st.lora_mode},
          {"lora_buffer_bytes", st.lora_buffer_bytes},
          {"lora_adapted_layers", st.lora_adapted_layers},
          {"prefix_cache_used_bytes", st.prefix_cache_used_bytes},
          {"prefix_cache_pinned_bytes", st.prefix_cache_pinned_bytes},
          {"prefix_cache_warm_bytes", st.prefix_cache_warm_bytes},
          {"prefix_cache_budget_bytes", st.prefix_cache_budget_bytes},
          {"prefix_cache_elastic_ceiling_bytes",
           st.prefix_cache_elastic_ceiling_bytes},
          {"prefix_cache_entries", st.prefix_cache_entries},
          {"prefix_pinned_entries", st.prefix_pinned_entries},
          {"prefix_cache_elastic_enabled", st.prefix_cache_elastic_enabled},
          {"vision_feature_cache_used_bytes",
           st.vision_feature_cache_used_bytes},
          {"vision_feature_cache_budget_bytes",
           st.vision_feature_cache_budget_bytes},
          {"vision_feature_cache_entries", st.vision_feature_cache_entries},
      });
      add_runtime_settings(models_json.back(), st);
      add_preflight_slot_advisory(models_json.back(), *m);
      if (st.slot_memory_capped) {
        any_slot_memory_capped = true;
      }
    } catch (const std::exception &err) {
      ++unhealthy_count;
      std::uint64_t resident = 0;
      try {
        resident = m->router->resident_memory_bytes();
      } catch (...) {
      }
      models_json.push_back({
          {"id", m->id},
          {"provider_id", m->provider_id},
          {"backend_mode", m->backend_mode},
          {"status", "error"},
          {"pinned", m->pinned},
          {"error", err.what()},
          {"max_concurrency", m->max_concurrency},
          {"active_requests",
           static_cast<std::int32_t>(m->router->active_requests())},
          {"resident_memory_bytes", resident},
          {"lora_adapter", m->lora_adapter},
          {"lora_mode",
           m->lora_adapter.empty() ? std::string{} : m->lora_mode},
          {"lora_buffer_bytes", 0ULL},
          {"lora_adapted_layers", 0U},
      });
    } catch (...) {
      ++unhealthy_count;
      models_json.push_back({
          {"id", m->id},
          {"provider_id", m->provider_id},
          {"backend_mode", m->backend_mode},
          {"status", "error"},
          {"pinned", m->pinned},
          {"error", "backend health check failed"},
          {"max_concurrency", m->max_concurrency},
          {"active_requests",
           static_cast<std::int32_t>(m->router->active_requests())},
          {"resident_memory_bytes", 0},
          {"lora_adapter", m->lora_adapter},
          {"lora_mode",
           m->lora_adapter.empty() ? std::string{} : m->lora_mode},
          {"lora_buffer_bytes", 0ULL},
          {"lora_adapted_layers", 0U},
      });
    }
    add_ane_request(models_json.back(), *m);
    add_kv_accel_request(models_json.back(), *m);
    add_rope_scaling_request(models_json.back(), *m);
    auto clients_json = Json::array();
    for (const auto &c : active_clients_->detailed_clients_for(m->id)) {
      Json reqs_json = Json::array();
      for (const auto &r : c.requests) {
        reqs_json.push_back({
            {"id", r.id},
            {"harness", r.harness},
            {"phase", r.phase},
            {"processed_tokens", r.processed_tokens},
            {"total_tokens", r.total_tokens},
            {"cached_tokens", r.cached_tokens},
            {"speed_tps", r.speed_tps},
            {"eta_seconds", r.eta_seconds.has_value() ? Json(*r.eta_seconds)
                                                      : Json(nullptr)},
            {"elapsed_seconds", r.elapsed_seconds},
            {"output_tokens", r.output_tokens},
        });
      }
      clients_json.push_back({
          {"name", c.name},
          {"active_requests", c.active_requests},
          {"prefill_active", c.prefill_active},
          {"generating_active", c.generating_active},
          {"requests", std::move(reqs_json)},
      });
    }
    models_json.back()["clients"] = std::move(clients_json);
  }
  Json yielded_json = Json::array();
  for (const auto &y : host_->yielded_models()) {
    yielded_json.push_back({
        {"id", y.id},
        {"pinned", y.pinned},
        {"kvmem_persisted", y.kvmem_persisted},
        {"auto_restore_eligible", y.auto_restore_eligible},
        {"reason", y.reason},
        {"yielded_at_ms", y.yielded_at_ms},
        {"estimated_resident_bytes", y.estimated_resident_bytes},
    });
  }
  UmaMemorySnapshot uma_snap{};
  if (const auto uma_arb = host_->uma_arbiter(); uma_arb != nullptr) {
    uma_snap = uma_arb->snapshot();
  }
  Json memory_pressure_json = {
      {"enabled", uma_snap.host_guard_enabled},
      {"tier", omlx::m5::uma_guard_tier_name(uma_snap.tier)},
      {"level", omlx::m5::uma_pressure_level_name(uma_snap.pressure_level)},
      {"os_pressure_level", uma_snap.os_pressure_level},
      {"static_ceiling_bytes", uma_snap.static_ceiling_bytes},
      {"dynamic_ceiling_bytes", uma_snap.dynamic_ceiling_bytes},
      {"metal_cap_effective_bytes", uma_snap.metal_cap_effective_bytes},
      {"effective_budget_bytes", uma_snap.effective_budget_bytes},
      {"abort_limit_bytes", uma_snap.abort_limit_bytes},
      {"own_phys_footprint_bytes", uma_snap.own_phys_footprint_bytes},
      {"own_graphics_footprint_bytes", uma_snap.own_graphics_footprint_bytes},
      {"free_headroom_bytes", uma_snap.free_headroom_bytes},
      {"release_credit_bytes", uma_snap.release_credit_bytes},
  };
  if (uma_snap.pressure_level >= omlx::m5::UmaPressureLevel::Soft ||
      any_slot_memory_capped) {
    std::vector<std::int32_t> exclude_pids;
    if (const auto uma_arb = host_->uma_arbiter(); uma_arb != nullptr) {
      exclude_pids = uma_arb->tracked_pids();
    }
    memory_pressure_json["top_external_processes"] = external_processes_json(
        omlx::m5::sample_top_external_memory_processes(3U, exclude_pids));
  }
  const double cfg_hot_budget_gb = host_->shared_prefix_cache_budget_gb();
  const double cfg_hot_elastic_gb =
      host_->shared_prefix_cache_elastic_max_gb();
  const std::uint64_t cfg_hot_budget_bytes =
      cfg_hot_budget_gb > 0.0
          ? static_cast<std::uint64_t>(cfg_hot_budget_gb *
                                       static_cast<double>(1ULL << 30))
          : 0ULL;
  const std::uint64_t cfg_hot_elastic_bytes =
      cfg_hot_elastic_gb > 0.0
          ? static_cast<std::uint64_t>(cfg_hot_elastic_gb *
                                       static_cast<double>(1ULL << 30))
          : 0ULL;
  const std::uint64_t eff_hot_budget =
      (hot_budget_bytes > 0ULL || healthy_count > 0U) ? hot_budget_bytes
                                                      : cfg_hot_budget_bytes;
  const char *hot_elastic_mode =
      (eff_hot_budget == 0ULL || std::fabs(cfg_hot_elastic_gb) <= 1e-9 ||
       (cfg_hot_elastic_gb > 0.0 && cfg_hot_budget_gb > 0.0 &&
        cfg_hot_elastic_gb <= cfg_hot_budget_gb + 1e-9))
          ? "off"
          : (cfg_hot_elastic_gb > 0.0 ? "manual" : "auto");
  std::uint64_t eff_hot_elastic_ceiling = hot_elastic_ceiling_bytes;
  if (healthy_count == 0U && eff_hot_budget > 0ULL) {
    if (std::string_view(hot_elastic_mode) == "manual") {
      eff_hot_elastic_ceiling =
          std::max(eff_hot_budget, cfg_hot_elastic_bytes);
    } else if (std::string_view(hot_elastic_mode) == "auto") {
      eff_hot_elastic_ceiling = std::max(
          eff_hot_budget,
          std::min<std::uint64_t>(
              std::max<std::uint64_t>(eff_hot_budget * 3ULL, 24ULL << 30),
              40ULL << 30));
    } else {
      eff_hot_elastic_ceiling = eff_hot_budget;
    }
  }
  Json hot_cache_json = {
      {"enabled", eff_hot_budget > 0ULL},
      {"elastic_enabled", healthy_count > 0U
                              ? any_hot_elastic_enabled
                              : (std::string_view(hot_elastic_mode) != "off")},
      {"elastic_mode", hot_elastic_mode},
      {"configured_budget_bytes", cfg_hot_budget_bytes},
      {"configured_elastic_max_bytes", cfg_hot_elastic_bytes},
      {"used_bytes", hot_used_bytes},
      {"pinned_bytes", hot_pinned_bytes},
      {"warm_bytes", hot_warm_bytes},
      {"budget_bytes", eff_hot_budget},
      {"elastic_ceiling_bytes", eff_hot_elastic_ceiling},
      {"entries", hot_entries},
      {"pinned_entries", hot_pinned_entries},
  };
  const VisionPreprocessCacheStats pre_vision =
      vision_preprocess_stats_fn_ ? vision_preprocess_stats_fn_()
                                  : VisionPreprocessCacheStats{};
  Json vision_cache_json = {
      {"has_vision_model", any_has_vision},
      {"used_bytes", pre_vision.used_bytes + vision_feat_used},
      {"budget_bytes", pre_vision.budget_bytes + vision_feat_budget},
      {"entries", pre_vision.entries + vision_feat_entries},
      {"preprocess_used_bytes", pre_vision.used_bytes},
      {"preprocess_budget_bytes", pre_vision.budget_bytes},
      {"preprocess_entries", pre_vision.entries},
      {"feature_used_bytes", vision_feat_used},
      {"feature_budget_bytes", vision_feat_budget},
      {"feature_entries", vision_feat_entries},
  };
  const int http_status = unhealthy_count == 0 ? 200 : 503;
  const char *health_status =
      unhealthy_count == 0 ? "ok"
                           : (healthy_count > 0 ? "degraded" : "unhealthy");
  return make_json_response(
      http_status,
      {{"status", health_status},
       {"model", reported_primary},
       {"version", NINFER_METAL_DISPLAY_VERSION},
       {"aliases", resolved_aliases_},
       {"sse_keepalive_mode", config_.sse_keepalive_mode},
       {"max_audio_upload_mb", config_.max_audio_upload_mb},
       {"aux_available", aux_enabled()},
       {"backend", primary_backend},
       {"max_concurrency", total_max_concurrency},
       {"active_requests", total_active},
       {"gpu_contended", host_->is_gpu_contended()},
       {"admission_paused", host_->admission_paused()},
       {"memory_budget_bytes", host_->effective_memory_budget_bytes()},
       {"memory_pressure", std::move(memory_pressure_json)},
       {"hot_cache", std::move(hot_cache_json)},
       {"vision_cache", std::move(vision_cache_json)},
       {"ssd_cache_pool",
        ssd_cache_pool_snapshot_json(host_->ssd_cache_pool_snapshot())},
       {"lora_adapter", primary_lora_adapter},
       {"lora_mode", primary_lora_mode},
       {"lora_buffer_bytes", total_lora_buffer_bytes},
       {"lora_adapted_layers", total_lora_adapted_layers},
       {"models", std::move(models_json)},
       {"yielded_models", std::move(yielded_json)},
       {"loading_models", std::move(loading_models_json)}});
}

MivControlResponse MivControlPlane::handle_metrics() const {
  const auto all_models = host_->models();
  const auto phys_bytes = current_phys_footprint_bytes();

  struct PerModelSnapshot {
    std::shared_ptr<ModelInstance> model;
    RouterMetricsSnapshot snap;
    std::uint64_t resident_bytes = 0;
  };
  std::vector<PerModelSnapshot> per_model;
  per_model.reserve(all_models.size());

  std::int32_t total_slots_configured = 0;
  std::int32_t total_slots_ready = 0;
  std::int32_t total_slots_building = 0;
  std::int32_t any_slot_memory_capped_metric = 0;
  RouterMetricsSnapshot agg{};
  agg.capacity.max_concurrency = 0;
  for (const auto &m : all_models) {
    RouterMetricsSnapshot snap;
    std::uint64_t res_bytes = 0;
    try {
      snap = m->router->metrics_snapshot();
    } catch (...) {
      snap.backend_healthy = false;
      snap.capacity.accepting = false;
    }
    try {
      res_bytes = m->router->resident_memory_bytes();
    } catch (...) {
    }
    agg.requests_total += snap.requests_total;
    agg.requests_succeeded += snap.requests_succeeded;
    agg.requests_failed += snap.requests_failed;
    agg.requests_cancelled += snap.requests_cancelled;
    agg.active_requests += snap.active_requests;
    agg.generated_tokens_total += snap.generated_tokens_total;
    agg.prompt_tokens_total += snap.prompt_tokens_total;
    agg.uncached_prompt_tokens_total += snap.uncached_prompt_tokens_total;
    agg.active_prompt_seconds_total += snap.active_prompt_seconds_total;
    agg.active_generation_seconds_total += snap.active_generation_seconds_total;
    if (snap.last_prompt_update_seq > agg.last_prompt_update_seq) {
      agg.last_prompt_update_seq = snap.last_prompt_update_seq;
      agg.last_prompt_tps = snap.last_prompt_tps;
    }
    if (snap.last_generation_update_seq > agg.last_generation_update_seq) {
      agg.last_generation_update_seq = snap.last_generation_update_seq;
      agg.last_generation_tps = snap.last_generation_tps;
    }
    agg.capacity.queued_requests += snap.capacity.queued_requests;
    agg.capacity.max_concurrency +=
        snap.backend_healthy ? snap.capacity.max_concurrency : m->max_concurrency;
    total_slots_configured += std::max<std::int32_t>(
        snap.engine_stats.configured_max_concurrency,
        snap.backend_healthy ? snap.capacity.max_concurrency : m->max_concurrency);
    total_slots_ready +=
        std::max<std::int32_t>(1, snap.engine_stats.ready_slots);
    total_slots_building +=
        std::max<std::int32_t>(0, snap.engine_stats.building_slots);
    if (snap.engine_stats.slot_memory_capped) {
      any_slot_memory_capped_metric = 1;
    }
    agg.engine_stats.emitted_tokens += snap.engine_stats.emitted_tokens;
    agg.engine_stats.prefix_hits += snap.engine_stats.prefix_hits;
    agg.engine_stats.prefix_partial_hits += snap.engine_stats.prefix_partial_hits;
    agg.engine_stats.prefix_misses += snap.engine_stats.prefix_misses;
    agg.engine_stats.prefix_evictions += snap.engine_stats.prefix_evictions;
    agg.engine_stats.prefix_restored_tokens +=
        snap.engine_stats.prefix_restored_tokens;
    agg.engine_stats.packed_mtp_classifier_calls +=
        snap.engine_stats.packed_mtp_classifier_calls;
    agg.engine_stats.spec_rounds += snap.engine_stats.spec_rounds;
    agg.engine_stats.spec_draft_v1_rounds +=
        snap.engine_stats.spec_draft_v1_rounds;
    agg.engine_stats.spec_draft_v2_rounds +=
        snap.engine_stats.spec_draft_v2_rounds;
    agg.engine_stats.spec_forced_draft_skip_rounds +=
        snap.engine_stats.spec_forced_draft_skip_rounds;
    agg.engine_stats.spec_forced_draft_skip_tokens +=
        snap.engine_stats.spec_forced_draft_skip_tokens;
    agg.engine_stats.spec_proposal_tokens +=
        snap.engine_stats.spec_proposal_tokens;
    agg.engine_stats.spec_accepted_tokens +=
        snap.engine_stats.spec_accepted_tokens;
    agg.engine_stats.prefill_w4a8_tokens +=
        snap.engine_stats.prefill_w4a8_tokens;
    agg.engine_stats.prefill_w4a4_tokens +=
        snap.engine_stats.prefill_w4a4_tokens;
    agg.engine_stats.prefill_sage2_tokens +=
        snap.engine_stats.prefill_sage2_tokens;
    agg.engine_stats.prefill_minference_blocks_skipped +=
        snap.engine_stats.prefill_minference_blocks_skipped;
    agg.engine_stats.prefill_minference_blocks_total +=
        snap.engine_stats.prefill_minference_blocks_total;
    agg.engine_stats.prefill_cache_blend_hit_tokens +=
        snap.engine_stats.prefill_cache_blend_hit_tokens;
    agg.engine_stats.prefill_cache_blend_recomputed_tokens +=
        snap.engine_stats.prefill_cache_blend_recomputed_tokens;
    agg.engine_stats.prefill_ane_offload_tokens +=
        snap.engine_stats.prefill_ane_offload_tokens;
    agg.engine_stats.prefill_ane_fallback_tokens +=
        snap.engine_stats.prefill_ane_fallback_tokens;
    agg.engine_stats.kv_active_pages += snap.engine_stats.kv_active_pages;
    agg.engine_stats.kv_l1_parked_pages += snap.engine_stats.kv_l1_parked_pages;
    agg.engine_stats.kv_l1_recalled_pages_total +=
        snap.engine_stats.kv_l1_recalled_pages_total;
    agg.engine_stats.kv_evicted_pages_total +=
        snap.engine_stats.kv_evicted_pages_total;
    agg.engine_stats.kvmem_offloaded_bytes +=
        snap.engine_stats.kvmem_offloaded_bytes;
    agg.engine_stats.kvmem_written_bytes_total +=
        snap.engine_stats.kvmem_written_bytes_total;
    agg.engine_stats.kvmem_recalled_pages_total +=
        snap.engine_stats.kvmem_recalled_pages_total;
    agg.engine_stats.kvmem_session_restores_total +=
        snap.engine_stats.kvmem_session_restores_total;
    agg.engine_stats.kvmem_bytes_read_total +=
        snap.engine_stats.kvmem_bytes_read_total;
    agg.engine_stats.kvmem_sparse_kv_bytes_read_total +=
        snap.engine_stats.kvmem_sparse_kv_bytes_read_total;
    agg.engine_stats.kvmem_sparse_kv_bytes_full_total +=
        snap.engine_stats.kvmem_sparse_kv_bytes_full_total;
    agg.engine_stats.kv_physical_pool_pages +=
        snap.engine_stats.kv_physical_pool_pages;
    agg.engine_stats.kv_logical_max_pages +=
        snap.engine_stats.kv_logical_max_pages;
    agg.engine_stats.nvme_index_load_ms += snap.engine_stats.nvme_index_load_ms;
    agg.engine_stats.nvme_index_entries += snap.engine_stats.nvme_index_entries;
    agg.engine_stats.mtp_shared_kv_pages +=
        snap.engine_stats.mtp_shared_kv_pages;
    per_model.push_back(PerModelSnapshot{
        .model = m,
        .snap = std::move(snap),
        .resident_bytes = res_bytes,
    });
  }

  const std::uint64_t l1_hits =
      prompt_prep_cache_ != nullptr ? prompt_prep_cache_->l1_hits() : 0ULL;
  const std::uint64_t l2_hits =
      prompt_prep_cache_ != nullptr ? prompt_prep_cache_->l2_hits() : 0ULL;
  const std::uint64_t l3_hits =
      prompt_prep_cache_ != nullptr ? prompt_prep_cache_->l3_hits() : 0ULL;

  std::ostringstream oss;
  oss << "# HELP ninfer_metal_requests_total Total inference requests "
         "submitted.\n"
      << "# TYPE ninfer_metal_requests_total counter\n"
      << "ninfer_metal_requests_total " << agg.requests_total << "\n"
      << "# HELP ninfer_metal_requests_succeeded_total Total completed "
         "requests.\n"
      << "# TYPE ninfer_metal_requests_succeeded_total counter\n"
      << "ninfer_metal_requests_succeeded_total " << agg.requests_succeeded << "\n"
      << "# HELP ninfer_metal_requests_failed_total Total failed requests.\n"
      << "# TYPE ninfer_metal_requests_failed_total counter\n"
      << "ninfer_metal_requests_failed_total " << agg.requests_failed << "\n"
      << "# HELP ninfer_metal_requests_cancelled_total Total cancelled "
         "requests.\n"
      << "# TYPE ninfer_metal_requests_cancelled_total counter\n"
      << "ninfer_metal_requests_cancelled_total " << agg.requests_cancelled << "\n"
      << "# HELP ninfer_metal_client_disconnects_total Client disconnects "
         "that cancelled generation.\n"
      << "# TYPE ninfer_metal_client_disconnects_total counter\n"
      << "ninfer_metal_client_disconnects_total{mode=\"stream\"} "
      << client_disconnects_stream_.load(std::memory_order_relaxed) << "\n"
      << "ninfer_metal_client_disconnects_total{mode=\"non_stream\"} "
      << client_disconnects_non_stream_.load(std::memory_order_relaxed) << "\n"
      << "# HELP ninfer_metal_active_requests Current in-flight requests.\n"
      << "# TYPE ninfer_metal_active_requests gauge\n"
      << "ninfer_metal_active_requests " << agg.active_requests << "\n"
      << "# HELP ninfer_metal_queued_requests Current queued requests in "
         "engine.\n"
      << "# TYPE ninfer_metal_queued_requests gauge\n"
      << "ninfer_metal_queued_requests " << agg.capacity.queued_requests << "\n"
      << "# HELP ninfer_metal_max_concurrency Configured max concurrent "
         "slots.\n"
      << "# TYPE ninfer_metal_max_concurrency gauge\n"
      << "ninfer_metal_max_concurrency " << agg.capacity.max_concurrency << "\n"
      << "# HELP ninfer_metal_slots_configured Total configured concurrency slots.\n"
      << "# TYPE ninfer_metal_slots_configured gauge\n"
      << "ninfer_metal_slots_configured " << total_slots_configured << "\n"
      << "# HELP ninfer_metal_slots_ready Total materialized ready concurrency slots.\n"
      << "# TYPE ninfer_metal_slots_ready gauge\n"
      << "ninfer_metal_slots_ready " << total_slots_ready << "\n"
      << "# HELP ninfer_metal_slots_building Total concurrency slots currently building.\n"
      << "# TYPE ninfer_metal_slots_building gauge\n"
      << "ninfer_metal_slots_building " << total_slots_building << "\n"
      << "# HELP ninfer_metal_slot_memory_capped Whether any model capped slot expansion due to UMA headroom.\n"
      << "# TYPE ninfer_metal_slot_memory_capped gauge\n"
      << "ninfer_metal_slot_memory_capped " << any_slot_memory_capped_metric << "\n"
      << "# HELP ninfer_metal_generated_tokens_total Total generated tokens "
         "delivered.\n"
      << "# TYPE ninfer_metal_generated_tokens_total counter\n"
      << "ninfer_metal_generated_tokens_total " << agg.generated_tokens_total
      << "\n"
      << "# HELP ninfer_metal_prompt_tokens_total Total prompt tokens "
         "processed.\n"
      << "# TYPE ninfer_metal_prompt_tokens_total counter\n"
      << "ninfer_metal_prompt_tokens_total " << agg.prompt_tokens_total << "\n"
      << "# HELP ninfer_metal_uncached_prompt_tokens_total Total uncached "
         "prompt tokens processed.\n"
      << "# TYPE ninfer_metal_uncached_prompt_tokens_total counter\n"
      << "ninfer_metal_uncached_prompt_tokens_total "
      << agg.uncached_prompt_tokens_total << "\n"
      << "# HELP ninfer_metal_active_prompt_seconds_total Cumulative active "
         "prefill seconds across requests.\n"
      << "# TYPE ninfer_metal_active_prompt_seconds_total counter\n"
      << "ninfer_metal_active_prompt_seconds_total "
      << format_prometheus_double(agg.active_prompt_seconds_total) << "\n"
      << "# HELP ninfer_metal_active_generation_seconds_total Cumulative "
         "active generation seconds across requests.\n"
      << "# TYPE ninfer_metal_active_generation_seconds_total counter\n"
      << "ninfer_metal_active_generation_seconds_total "
      << format_prometheus_double(agg.active_generation_seconds_total) << "\n"
      << "# HELP ninfer_metal_last_prompt_tps Uncached prompt tokens/sec of "
         "the most recent completed request.\n"
      << "# TYPE ninfer_metal_last_prompt_tps gauge\n"
      << "ninfer_metal_last_prompt_tps "
      << format_prometheus_double(agg.last_prompt_tps) << "\n"
      << "# HELP ninfer_metal_last_generation_tps Token generation "
         "tokens/sec of the most recent completed request.\n"
      << "# TYPE ninfer_metal_last_generation_tps gauge\n"
      << "ninfer_metal_last_generation_tps "
      << format_prometheus_double(agg.last_generation_tps) << "\n"
      << "# HELP ninfer_metal_engine_emitted_tokens_total Total tokens "
         "emitted by engine.\n"
      << "# TYPE ninfer_metal_engine_emitted_tokens_total counter\n"
      << "ninfer_metal_engine_emitted_tokens_total "
      << agg.engine_stats.emitted_tokens << "\n"
      << "# HELP ninfer_metal_prefix_cache_hits_total Prefix cache full hits.\n"
      << "# TYPE ninfer_metal_prefix_cache_hits_total counter\n"
      << "ninfer_metal_prefix_cache_hits_total " << agg.engine_stats.prefix_hits
      << "\n"
      << "# HELP ninfer_metal_prefix_cache_partial_hits_total Prefix cache "
         "partial hits.\n"
      << "# TYPE ninfer_metal_prefix_cache_partial_hits_total counter\n"
      << "ninfer_metal_prefix_cache_partial_hits_total "
      << agg.engine_stats.prefix_partial_hits << "\n"
      << "# HELP ninfer_metal_prefix_cache_misses_total Prefix cache misses.\n"
      << "# TYPE ninfer_metal_prefix_cache_misses_total counter\n"
      << "ninfer_metal_prefix_cache_misses_total "
      << agg.engine_stats.prefix_misses << "\n"
      << "# HELP ninfer_metal_prefix_cache_evictions_total Prefix cache "
         "evictions.\n"
      << "# TYPE ninfer_metal_prefix_cache_evictions_total counter\n"
      << "ninfer_metal_prefix_cache_evictions_total "
      << agg.engine_stats.prefix_evictions << "\n"
      << "# HELP ninfer_metal_prefix_cache_restored_tokens_total Total "
         "tokens restored from prefix cache.\n"
      << "# TYPE ninfer_metal_prefix_cache_restored_tokens_total counter\n"
      << "ninfer_metal_prefix_cache_restored_tokens_total "
      << agg.engine_stats.prefix_restored_tokens << "\n"
      << "# HELP ninfer_metal_packed_mtp_classifier_calls_total Packed "
         "forwards containing MTP verification and classifier AR.\n"
      << "# TYPE ninfer_metal_packed_mtp_classifier_calls_total counter\n"
      << "ninfer_metal_packed_mtp_classifier_calls_total "
      << agg.engine_stats.packed_mtp_classifier_calls << "\n"
      << "# HELP ninfer_metal_spec_rounds_total Speculative decoding rounds.\n"
      << "# TYPE ninfer_metal_spec_rounds_total counter\n"
      << "ninfer_metal_spec_rounds_total " << agg.engine_stats.spec_rounds
      << "\n"
      << "# HELP ninfer_metal_spec_draft_v1_rounds_total Speculative rounds executed on DFlash2 v1 draft.\n"
      << "# TYPE ninfer_metal_spec_draft_v1_rounds_total counter\n"
      << "ninfer_metal_spec_draft_v1_rounds_total "
      << agg.engine_stats.spec_draft_v1_rounds << "\n"
      << "# HELP ninfer_metal_spec_draft_v2_rounds_total Speculative rounds executed on DFlash2 v2 draft.\n"
      << "# TYPE ninfer_metal_spec_draft_v2_rounds_total counter\n"
      << "ninfer_metal_spec_draft_v2_rounds_total "
      << agg.engine_stats.spec_draft_v2_rounds << "\n"
      << "# HELP ninfer_metal_spec_forced_draft_skip_rounds_total Speculative rounds that skipped draft model on deterministic forced chains.\n"
      << "# TYPE ninfer_metal_spec_forced_draft_skip_rounds_total counter\n"
      << "ninfer_metal_spec_forced_draft_skip_rounds_total "
      << agg.engine_stats.spec_forced_draft_skip_rounds << "\n"
      << "# HELP ninfer_metal_spec_forced_draft_skip_tokens_total Forced tokens proposed while skipping draft model.\n"
      << "# TYPE ninfer_metal_spec_forced_draft_skip_tokens_total counter\n"
      << "ninfer_metal_spec_forced_draft_skip_tokens_total "
      << agg.engine_stats.spec_forced_draft_skip_tokens << "\n"
      << "# HELP ninfer_metal_spec_proposal_tokens_total Speculative "
         "proposed tokens.\n"
      << "# TYPE ninfer_metal_spec_proposal_tokens_total counter\n"
      << "ninfer_metal_spec_proposal_tokens_total "
      << agg.engine_stats.spec_proposal_tokens << "\n"
      << "# HELP ninfer_metal_spec_accepted_tokens_total Speculative "
         "accepted tokens.\n"
      << "# TYPE ninfer_metal_spec_accepted_tokens_total counter\n"
      << "ninfer_metal_spec_accepted_tokens_total "
      << agg.engine_stats.spec_accepted_tokens << "\n"
      << "# HELP ninfer_metal_prefill_w4a8_tokens_total Prefill tokens executed with W4A8.\n"
      << "# TYPE ninfer_metal_prefill_w4a8_tokens_total counter\n"
      << "ninfer_metal_prefill_w4a8_tokens_total "
      << agg.engine_stats.prefill_w4a8_tokens << "\n"
      << "# HELP ninfer_metal_prefill_w4a4_tokens_total Prefill tokens executed with native W4A4.\n"
      << "# TYPE ninfer_metal_prefill_w4a4_tokens_total counter\n"
      << "ninfer_metal_prefill_w4a4_tokens_total "
      << agg.engine_stats.prefill_w4a4_tokens << "\n"
      << "# HELP ninfer_metal_prefill_sage2_tokens_total Prefill tokens executed with Sage2.\n"
      << "# TYPE ninfer_metal_prefill_sage2_tokens_total counter\n"
      << "ninfer_metal_prefill_sage2_tokens_total "
      << agg.engine_stats.prefill_sage2_tokens << "\n"
      << "# HELP ninfer_metal_prefill_minference_blocks_skipped_total KV blocks skipped by MInference.\n"
      << "# TYPE ninfer_metal_prefill_minference_blocks_skipped_total counter\n"
      << "ninfer_metal_prefill_minference_blocks_skipped_total "
      << agg.engine_stats.prefill_minference_blocks_skipped << "\n"
      << "# HELP ninfer_metal_prefill_minference_blocks_total Total MInference candidate KV blocks.\n"
      << "# TYPE ninfer_metal_prefill_minference_blocks_total counter\n"
      << "ninfer_metal_prefill_minference_blocks_total "
      << agg.engine_stats.prefill_minference_blocks_total << "\n"
      << "# HELP ninfer_metal_prefill_cache_blend_hit_tokens_total Tokens matched by CacheBlend.\n"
      << "# TYPE ninfer_metal_prefill_cache_blend_hit_tokens_total counter\n"
      << "ninfer_metal_prefill_cache_blend_hit_tokens_total "
      << agg.engine_stats.prefill_cache_blend_hit_tokens << "\n"
      << "# HELP ninfer_metal_prefill_cache_blend_recomputed_tokens_total Tokens recomputed by CacheBlend.\n"
      << "# TYPE ninfer_metal_prefill_cache_blend_recomputed_tokens_total counter\n"
      << "ninfer_metal_prefill_cache_blend_recomputed_tokens_total "
      << agg.engine_stats.prefill_cache_blend_recomputed_tokens << "\n"
      << "# HELP ninfer_metal_prefill_ane_offload_tokens_total Tokens co-executed with Dual-ANE.\n"
      << "# TYPE ninfer_metal_prefill_ane_offload_tokens_total counter\n"
      << "ninfer_metal_prefill_ane_offload_tokens_total "
      << agg.engine_stats.prefill_ane_offload_tokens << "\n"
      << "# HELP ninfer_metal_prefill_ane_fallback_tokens_total Tokens executed on GPU fallback while ANE offload enabled.\n"
      << "# TYPE ninfer_metal_prefill_ane_fallback_tokens_total counter\n"
      << "ninfer_metal_prefill_ane_fallback_tokens_total "
      << agg.engine_stats.prefill_ane_fallback_tokens << "\n"
      << "# HELP ninfer_metal_kv_active_pages Current active KV pages across loaded models.\n"
      << "# TYPE ninfer_metal_kv_active_pages gauge\n"
      << "ninfer_metal_kv_active_pages " << agg.engine_stats.kv_active_pages
      << "\n"
      << "# HELP ninfer_metal_kv_l1_parked_pages Current L1 UMA-parked KV pages across loaded models.\n"
      << "# TYPE ninfer_metal_kv_l1_parked_pages gauge\n"
      << "ninfer_metal_kv_l1_parked_pages "
      << agg.engine_stats.kv_l1_parked_pages << "\n"
      << "# HELP ninfer_metal_kv_l1_recalled_pages_total Total L1 UMA-parked KV pages promoted zero-copy back to L0.\n"
      << "# TYPE ninfer_metal_kv_l1_recalled_pages_total counter\n"
      << "ninfer_metal_kv_l1_recalled_pages_total "
      << agg.engine_stats.kv_l1_recalled_pages_total << "\n"
      << "# HELP ninfer_metal_kv_evicted_pages_total Total KV pages evicted by ActKV-Lite.\n"
      << "# TYPE ninfer_metal_kv_evicted_pages_total counter\n"
      << "ninfer_metal_kv_evicted_pages_total "
      << agg.engine_stats.kv_evicted_pages_total << "\n"
      << "# HELP ninfer_metal_kvmem_offloaded_bytes Current NVMe bytes offloaded by KVMem.\n"
      << "# TYPE ninfer_metal_kvmem_offloaded_bytes gauge\n"
      << "ninfer_metal_kvmem_offloaded_bytes "
      << agg.engine_stats.kvmem_offloaded_bytes << "\n"
      << "# HELP ninfer_metal_kvmem_written_bytes_total Bytes written by KV page and session archives.\n"
      << "# TYPE ninfer_metal_kvmem_written_bytes_total counter\n"
      << "ninfer_metal_kvmem_written_bytes_total "
      << agg.engine_stats.kvmem_written_bytes_total << "\n"
      << "# HELP ninfer_metal_kvmem_recalled_pages_total Total cold KV pages recalled from NVMe into UMA.\n"
      << "# TYPE ninfer_metal_kvmem_recalled_pages_total counter\n"
      << "ninfer_metal_kvmem_recalled_pages_total "
      << agg.engine_stats.kvmem_recalled_pages_total << "\n"
      << "# HELP ninfer_metal_kvmem_session_restores_total Total KVMem session checkpoints restored from NVMe.\n"
      << "# TYPE ninfer_metal_kvmem_session_restores_total counter\n"
      << "ninfer_metal_kvmem_session_restores_total "
      << agg.engine_stats.kvmem_session_restores_total << "\n"
      << "# HELP ninfer_metal_kvmem_bytes_read_total Total bytes read from NVMe KVMem tier.\n"
      << "# TYPE ninfer_metal_kvmem_bytes_read_total counter\n"
      << "ninfer_metal_kvmem_bytes_read_total "
      << agg.engine_stats.kvmem_bytes_read_total << "\n"
      << "# HELP ninfer_metal_kvmem_sparse_kv_bytes_read_total Total sparse KV slice bytes read from v3 NVMe session files.\n"
      << "# TYPE ninfer_metal_kvmem_sparse_kv_bytes_read_total counter\n"
      << "ninfer_metal_kvmem_sparse_kv_bytes_read_total "
      << agg.engine_stats.kvmem_sparse_kv_bytes_read_total << "\n"
      << "# HELP ninfer_metal_kvmem_sparse_kv_bytes_full_total Total full KV bytes represented by sparse v3 NVMe session restores.\n"
      << "# TYPE ninfer_metal_kvmem_sparse_kv_bytes_full_total counter\n"
      << "ninfer_metal_kvmem_sparse_kv_bytes_full_total "
      << agg.engine_stats.kvmem_sparse_kv_bytes_full_total << "\n"
      << "# HELP ninfer_metal_kv_physical_pool_pages Total physical UMA KV pool pages allocated across loaded models.\n"
      << "# TYPE ninfer_metal_kv_physical_pool_pages gauge\n"
      << "ninfer_metal_kv_physical_pool_pages "
      << agg.engine_stats.kv_physical_pool_pages << "\n"
      << "# HELP ninfer_metal_kv_logical_max_pages Total logical max-context KV pages configured across loaded models.\n"
      << "# TYPE ninfer_metal_kv_logical_max_pages gauge\n"
      << "ninfer_metal_kv_logical_max_pages "
      << agg.engine_stats.kv_logical_max_pages << "\n"
      << "# HELP ninfer_metal_nvme_index_load_seconds Wall-clock seconds spent loading NVMe prefix-cache manifest index at boot.\n"
      << "# TYPE ninfer_metal_nvme_index_load_seconds gauge\n"
      << "ninfer_metal_nvme_index_load_seconds "
      << format_prometheus_double(agg.engine_stats.nvme_index_load_ms / 1000.0)
      << "\n"
      << "# HELP ninfer_metal_nvme_index_entries Total persisted NVMe prefix-cache index entries loaded at boot.\n"
      << "# TYPE ninfer_metal_nvme_index_entries gauge\n"
      << "ninfer_metal_nvme_index_entries " << agg.engine_stats.nvme_index_entries
      << "\n"
      << "# HELP ninfer_metal_mtp_shared_kv_pages Total shared lossless MTP KV pool pages allocated across loaded models.\n"
      << "# TYPE ninfer_metal_mtp_shared_kv_pages gauge\n"
      << "ninfer_metal_mtp_shared_kv_pages "
      << agg.engine_stats.mtp_shared_kv_pages << "\n"
      << "# HELP ninfer_metal_phys_footprint_bytes Process physical memory footprint in bytes.\n"
      << "# TYPE ninfer_metal_phys_footprint_bytes gauge\n"
      << "ninfer_metal_phys_footprint_bytes " << phys_bytes << "\n"
      << "# HELP ninfer_metal_loaded_models Number of loaded models hosted on this server.\n"
      << "# TYPE ninfer_metal_loaded_models gauge\n"
      << "ninfer_metal_loaded_models " << per_model.size() << "\n"
      << "# HELP ninfer_metal_gpu_contended Whether 2+ models are actively contending for GPU.\n"
      << "# TYPE ninfer_metal_gpu_contended gauge\n"
      << "ninfer_metal_gpu_contended " << (host_->is_gpu_contended() ? 1 : 0)
      << "\n"
      << "# HELP ninfer_metal_memory_budget_bytes Configured server UMA memory budget in bytes.\n"
      << "# TYPE ninfer_metal_memory_budget_bytes gauge\n"
      << "ninfer_metal_memory_budget_bytes " << host_->effective_memory_budget_bytes()
      << "\n";

  auto base_labels = [](const PerModelSnapshot &entry) {
    return "model=\"" + escape_prometheus_label(entry.model->id) +
           "\",provider=\"" +
           escape_prometheus_label(entry.model->provider_id) +
           "\",backend_mode=\"" +
           escape_prometheus_label(entry.model->backend_mode) + "\"";
  };

  oss << "# HELP ninfer_metal_model_requests_total Total inference requests per model.\n"
      << "# TYPE ninfer_metal_model_requests_total counter\n";
  for (const auto &entry : per_model) {
    oss << "ninfer_metal_model_requests_total{" << base_labels(entry) << "} "
        << entry.snap.requests_total << "\n";
  }
  oss << "# HELP ninfer_metal_model_active_requests Current in-flight requests per model.\n"
      << "# TYPE ninfer_metal_model_active_requests gauge\n";
  for (const auto &entry : per_model) {
    oss << "ninfer_metal_model_active_requests{" << base_labels(entry) << "} "
        << entry.snap.active_requests << "\n";
  }
  oss << "# HELP ninfer_metal_model_generated_tokens_total Total generated tokens per model.\n"
      << "# TYPE ninfer_metal_model_generated_tokens_total counter\n";
  for (const auto &entry : per_model) {
    oss << "ninfer_metal_model_generated_tokens_total{" << base_labels(entry)
        << "} " << entry.snap.generated_tokens_total << "\n";
  }
  oss << "# HELP ninfer_metal_model_resident_memory_bytes Resident UMA footprint per model.\n"
      << "# TYPE ninfer_metal_model_resident_memory_bytes gauge\n";
  for (const auto &entry : per_model) {
    oss << "ninfer_metal_model_resident_memory_bytes{" << base_labels(entry)
        << "} " << entry.resident_bytes << "\n";
  }
  oss << "# HELP ninfer_metal_model_healthy Whether the model backend is healthy (1) or faulted (0).\n"
      << "# TYPE ninfer_metal_model_healthy gauge\n";
  for (const auto &entry : per_model) {
    oss << "ninfer_metal_model_healthy{" << base_labels(entry) << "} "
        << (entry.snap.backend_healthy ? 1 : 0) << "\n";
  }
  oss << "# HELP ninfer_metal_model_kv_accel_active Whether KV acceleration is active (1) or inactive (0) per model.\n"
      << "# TYPE ninfer_metal_model_kv_accel_active gauge\n";
  for (const auto &entry : per_model) {
    const std::string configured_mode =
        entry.model->configured_kv_accel_mode.has_value()
            ? std::string(
                  kv_accel_mode_to_string(*entry.model->configured_kv_accel_mode))
            : (entry.snap.engine_stats.kv_accel_mode.empty()
                   ? std::string("off")
                   : entry.snap.engine_stats.kv_accel_mode);
    const std::string effective_mode =
        entry.snap.engine_stats.kv_accel_mode_effective.empty()
            ? std::string("off")
            : entry.snap.engine_stats.kv_accel_mode_effective;
    oss << "ninfer_metal_model_kv_accel_active{" << base_labels(entry)
        << ",kv_arch_adapter=\""
        << escape_prometheus_label(entry.snap.engine_stats.kv_arch_adapter)
        << "\",kv_accel_mode=\"" << escape_prometheus_label(configured_mode)
        << "\",kv_accel_mode_effective=\""
        << escape_prometheus_label(effective_mode) << "\"} "
        << (entry.snap.engine_stats.kv_accel_active ? 1 : 0) << "\n";
  }
  oss << "# HELP ninfer_metal_model_kv_active_pages Current active KV pages per model.\n"
      << "# TYPE ninfer_metal_model_kv_active_pages gauge\n";
  for (const auto &entry : per_model) {
    oss << "ninfer_metal_model_kv_active_pages{" << base_labels(entry) << "} "
        << entry.snap.engine_stats.kv_active_pages << "\n";
  }
  oss << "# HELP ninfer_metal_model_kv_evicted_pages_total Total KV pages evicted by ActKV-Lite per model.\n"
      << "# TYPE ninfer_metal_model_kv_evicted_pages_total counter\n";
  for (const auto &entry : per_model) {
    oss << "ninfer_metal_model_kv_evicted_pages_total{" << base_labels(entry)
        << "} " << entry.snap.engine_stats.kv_evicted_pages_total << "\n";
  }
  oss << "# HELP ninfer_metal_model_kvmem_offloaded_bytes Current NVMe bytes offloaded by KVMem per model.\n"
      << "# TYPE ninfer_metal_model_kvmem_offloaded_bytes gauge\n";
  for (const auto &entry : per_model) {
    oss << "ninfer_metal_model_kvmem_offloaded_bytes{" << base_labels(entry)
        << "} " << entry.snap.engine_stats.kvmem_offloaded_bytes << "\n";
  }
  oss << "# HELP ninfer_metal_model_kvmem_recalled_pages_total Total cold KV pages recalled from NVMe per model.\n"
      << "# TYPE ninfer_metal_model_kvmem_recalled_pages_total counter\n";
  for (const auto &entry : per_model) {
    oss << "ninfer_metal_model_kvmem_recalled_pages_total{" << base_labels(entry)
        << "} " << entry.snap.engine_stats.kvmem_recalled_pages_total << "\n";
  }
  oss << "# HELP ninfer_metal_model_kvmem_session_restores_total Total KVMem session checkpoints restored from NVMe per model.\n"
      << "# TYPE ninfer_metal_model_kvmem_session_restores_total counter\n";
  for (const auto &entry : per_model) {
    oss << "ninfer_metal_model_kvmem_session_restores_total{"
        << base_labels(entry) << "} "
        << entry.snap.engine_stats.kvmem_session_restores_total << "\n";
  }
  oss << "# HELP ninfer_metal_model_rope_yarn_active Whether YaRN RoPE scaling is currently active (1) or native lossless (0) per model.\n"
      << "# TYPE ninfer_metal_model_rope_yarn_active gauge\n";
  for (const auto &entry : per_model) {
    const std::string rope_mode =
        entry.model->configured_rope_scaling_mode.has_value()
            ? std::string(rope_scaling_mode_to_string(
                  *entry.model->configured_rope_scaling_mode))
            : (entry.snap.engine_stats.rope_scaling_mode.empty()
                   ? std::string("off")
                   : entry.snap.engine_stats.rope_scaling_mode);
    oss << "ninfer_metal_model_rope_yarn_active{" << base_labels(entry)
        << ",rope_scaling_mode=\"" << escape_prometheus_label(rope_mode)
        << "\"} " << (entry.snap.engine_stats.rope_yarn_active ? 1 : 0) << "\n";
  }
  oss << "# HELP ninfer_metal_model_rope_yarn_factor_effective Effective YaRN RoPE scaling factor per model.\n"
      << "# TYPE ninfer_metal_model_rope_yarn_factor_effective gauge\n";
  for (const auto &entry : per_model) {
    const std::string rope_mode =
        entry.model->configured_rope_scaling_mode.has_value()
            ? std::string(rope_scaling_mode_to_string(
                  *entry.model->configured_rope_scaling_mode))
            : (entry.snap.engine_stats.rope_scaling_mode.empty()
                   ? std::string("off")
                   : entry.snap.engine_stats.rope_scaling_mode);
    oss << "ninfer_metal_model_rope_yarn_factor_effective{" << base_labels(entry)
        << ",rope_scaling_mode=\"" << escape_prometheus_label(rope_mode)
        << "\"} " << entry.snap.engine_stats.rope_yarn_factor_effective << "\n";
  }
  oss << "# HELP ninfer_metal_model_kv_physical_pool_pages Physical UMA KV pool pages allocated per model.\n"
      << "# TYPE ninfer_metal_model_kv_physical_pool_pages gauge\n";
  for (const auto &entry : per_model) {
    oss << "ninfer_metal_model_kv_physical_pool_pages{" << base_labels(entry)
        << "} " << entry.snap.engine_stats.kv_physical_pool_pages << "\n";
  }
  oss << "# HELP ninfer_metal_model_kv_logical_max_pages Logical max-context KV pages configured per model.\n"
      << "# TYPE ninfer_metal_model_kv_logical_max_pages gauge\n";
  for (const auto &entry : per_model) {
    oss << "ninfer_metal_model_kv_logical_max_pages{" << base_labels(entry)
        << "} " << entry.snap.engine_stats.kv_logical_max_pages << "\n";
  }

  oss << "# HELP ninfer_metal_prompt_prep_cache_hits_total PromptPreparationCache hits by tier.\n"
      << "# TYPE ninfer_metal_prompt_prep_cache_hits_total counter\n"
      << "ninfer_metal_prompt_prep_cache_hits_total{level=\"l1_exact\"} "
      << l1_hits << "\n"
      << "ninfer_metal_prompt_prep_cache_hits_total{level=\"l2_delta\"} "
      << l2_hits << "\n"
      << "ninfer_metal_prompt_prep_cache_hits_total{level=\"l3_turn_splice\"} "
      << l3_hits << "\n"
      << "# HELP ninfer_metal_responses_store_records Current stored /v1/responses records.\n"
      << "# TYPE ninfer_metal_responses_store_records gauge\n"
      << "ninfer_metal_responses_store_records "
      << responses_store_records_.load(std::memory_order_relaxed) << "\n";

  double arbiter_wait_s = 0.0;
  std::uint64_t arbiter_grants = 0;
  if (const auto arbiter = host_->gpu_arbiter(); arbiter != nullptr) {
    arbiter_wait_s = arbiter->total_wait_seconds();
    arbiter_grants = arbiter->total_grants();
  }
  oss << "# HELP ninfer_metal_gpu_arbiter_wait_seconds_total Cumulative GPU execution arbiter wait seconds.\n"
      << "# TYPE ninfer_metal_gpu_arbiter_wait_seconds_total counter\n"
      << "ninfer_metal_gpu_arbiter_wait_seconds_total "
      << format_prometheus_double(arbiter_wait_s) << "\n"
      << "# HELP ninfer_metal_gpu_arbiter_grants_total Total GPU execution arbiter lease grants.\n"
      << "# TYPE ninfer_metal_gpu_arbiter_grants_total counter\n"
      << "ninfer_metal_gpu_arbiter_grants_total " << arbiter_grants << "\n";

  UmaMemorySnapshot uma_snap{};
  std::uint64_t uma_reclaimed_total = 0;
  std::uint64_t uma_hwm_drains_total = 0;
  if (const auto uma_arb = host_->uma_arbiter(); uma_arb != nullptr) {
    uma_snap = uma_arb->snapshot();
    uma_reclaimed_total = uma_arb->total_reclaimed_bytes();
    uma_hwm_drains_total = uma_arb->high_watermark_drains();
  }
  oss << "# HELP ninfer_metal_uma_budget_bytes System-wide UmaMemoryArbiter budget bytes.\n"
      << "# TYPE ninfer_metal_uma_budget_bytes gauge\n"
      << "ninfer_metal_uma_budget_bytes " << uma_snap.total_budget_bytes << "\n"
      << "# HELP ninfer_metal_uma_pinned_bytes Rigid non-reclaimable UMA bytes tracked by UmaMemoryArbiter.\n"
      << "# TYPE ninfer_metal_uma_pinned_bytes gauge\n"
      << "ninfer_metal_uma_pinned_bytes " << uma_snap.pinned_bytes << "\n"
      << "# HELP ninfer_metal_uma_warm_reclaimable_bytes Elastic warm reclaimable UMA bytes (L1 parked + dynamic prefixes).\n"
      << "# TYPE ninfer_metal_uma_warm_reclaimable_bytes gauge\n"
      << "ninfer_metal_uma_warm_reclaimable_bytes "
      << uma_snap.warm_reclaimable_bytes << "\n"
      << "# HELP ninfer_metal_uma_free_headroom_bytes Free UMA headroom bytes before budget cap.\n"
      << "# TYPE ninfer_metal_uma_free_headroom_bytes gauge\n"
      << "ninfer_metal_uma_free_headroom_bytes " << uma_snap.free_headroom_bytes
      << "\n"
      << "# HELP ninfer_metal_uma_reclaimed_bytes_total Cumulative warm UMA bytes reclaimed by UmaMemoryArbiter.\n"
      << "# TYPE ninfer_metal_uma_reclaimed_bytes_total counter\n"
      << "ninfer_metal_uma_reclaimed_bytes_total " << uma_reclaimed_total << "\n"
      << "# HELP ninfer_metal_uma_high_watermark_drains_total Total async high-watermark UMA drain cycles.\n"
      << "# TYPE ninfer_metal_uma_high_watermark_drains_total counter\n"
      << "ninfer_metal_uma_high_watermark_drains_total " << uma_hwm_drains_total
      << "\n"
      << "# HELP ninfer_metal_uma_static_ceiling_bytes Host guard static RAM ceiling bytes.\n"
      << "# TYPE ninfer_metal_uma_static_ceiling_bytes gauge\n"
      << "ninfer_metal_uma_static_ceiling_bytes "
      << uma_snap.static_ceiling_bytes << "\n"
      << "# HELP ninfer_metal_uma_dynamic_ceiling_bytes Host guard dynamic RAM ceiling bytes.\n"
      << "# TYPE ninfer_metal_uma_dynamic_ceiling_bytes gauge\n"
      << "ninfer_metal_uma_dynamic_ceiling_bytes "
      << uma_snap.dynamic_ceiling_bytes << "\n"
      << "# HELP ninfer_metal_uma_metal_cap_effective_bytes Effective Metal wired limit cap bytes.\n"
      << "# TYPE ninfer_metal_uma_metal_cap_effective_bytes gauge\n"
      << "ninfer_metal_uma_metal_cap_effective_bytes "
      << uma_snap.metal_cap_effective_bytes << "\n"
      << "# HELP ninfer_metal_uma_effective_budget_bytes Effective three-ceiling UMA budget bytes.\n"
      << "# TYPE ninfer_metal_uma_effective_budget_bytes gauge\n"
      << "ninfer_metal_uma_effective_budget_bytes "
      << uma_snap.effective_budget_bytes << "\n"
      << "# HELP ninfer_metal_uma_pressure_level Current UMA memory pressure level (0=ok, 1=soft, 2=hard, 3=emergency).\n"
      << "# TYPE ninfer_metal_uma_pressure_level gauge\n"
      << "ninfer_metal_uma_pressure_level "
      << static_cast<unsigned>(uma_snap.pressure_level) << "\n"
      << "# HELP ninfer_metal_uma_admission_paused Whether new inference admissions are paused due to memory pressure.\n"
      << "# TYPE ninfer_metal_uma_admission_paused gauge\n"
      << "ninfer_metal_uma_admission_paused "
      << (host_->admission_paused() ? 1 : 0) << "\n"
      << "# HELP ninfer_metal_yielded_models_count Current number of yielded standby models.\n"
      << "# TYPE ninfer_metal_yielded_models_count gauge\n"
      << "ninfer_metal_yielded_models_count "
      << host_->yielded_models().size() << "\n";

  return MivControlResponse{
      .status = 200,
      .content_type = "text/plain; version=0.0.4; charset=utf-8",
      .body = oss.str(),
      .headers = {},
  };
}

std::optional<MivControlResponse>
MivControlPlane::handle_route(const MivControlRequest &req) {
  const auto [path, _] = split_path_and_query(req.path);
  const bool is_get = ascii_iequals(req.method, "GET");
  const bool is_head = ascii_iequals(req.method, "HEAD");
  const bool is_post = ascii_iequals(req.method, "POST");
  const bool is_get_or_head = is_get || is_head;

  auto maybe_strip_head = [&](MivControlResponse resp) -> MivControlResponse {
    if (is_head) {
      resp.body.clear();
    }
    return resp;
  };

  if (is_get_or_head) {
    if (const auto asset = get_dashboard_asset(path); asset.found) {
      MivControlResponse resp{
          .status = 200,
          .content_type = asset.content_type,
          .body = is_head ? std::string{}
                          : std::string(asset.data, asset.size),
          .headers = {},
      };
      if (asset.is_dashboard_index) {
        resp.headers.push_back({"X-MIV-Dashboard", "1"});
        if (asset.csp_header != nullptr) {
          resp.headers.push_back(
              {"Content-Security-Policy", asset.csp_header});
        }
      }
      return resp;
    }
    if (path == "/health") {
      return maybe_strip_head(handle_health());
    }
    if (path == "/metrics") {
      return maybe_strip_head(handle_metrics());
    }
    if (path == "/v1/models" || path == "/v1/v1/models") {
      return maybe_strip_head(handle_list_models(req));
    }
    if (path == "/v1/models/status" || path == "/v1/v1/models/status") {
      return maybe_strip_head(handle_models_status());
    }
    if (path == "/v1/usage/requests") {
      return maybe_strip_head(handle_usage_requests(req));
    }
    if (path == "/v1/server-info") {
      return maybe_strip_head(handle_server_info());
    }
    if (path == "/v1/config/toml") {
      return maybe_strip_head(handle_get_config_toml(req));
    }
    if (path == "/v1/storage/volumes") {
      return maybe_strip_head(handle_storage_volumes());
    }
    if (path == "/v1/integrations/snippet") {
      return maybe_strip_head(handle_integrations_snippet(req));
    }
    if (path.starts_with("/v1/models/") && path.size() > 11U) {
      return maybe_strip_head(handle_get_model(path.substr(11U)));
    }
    if (path.starts_with("/v1/v1/models/") && path.size() > 14U) {
      return maybe_strip_head(handle_get_model(path.substr(14U)));
    }
  }

  if (is_post) {
    if (path == "/v1/models/load") {
      return handle_load_model(req);
    }
    if (path == "/v1/models/unload") {
      return handle_unload_model(req);
    }
    if (path == "/v1/models/pin") {
      return handle_pin_model(req);
    }
    if (path.starts_with("/v1/models/") && path.ends_with("/slots") &&
        path.size() > std::string_view("/v1/models//slots").size()) {
      const auto id_sv = path.substr(
          11U, path.size() - 11U - std::string_view("/slots").size());
      return handle_model_slots(id_sv, req);
    }
    if (path.starts_with("/v1/v1/models/") && path.ends_with("/slots") &&
        path.size() > std::string_view("/v1/v1/models//slots").size()) {
      const auto id_sv = path.substr(
          14U, path.size() - 14U - std::string_view("/slots").size());
      return handle_model_slots(id_sv, req);
    }
    if (path == "/v1/cache/clear") {
      return handle_cache_clear(req);
    }
    if (path == "/v1/cache/reap") {
      return handle_cache_reap(req);
    }
    if (path.starts_with("/v1/requests/") && path.ends_with("/cancel") &&
        path.size() > std::string_view("/v1/requests//cancel").size()) {
      const auto id_sv = path.substr(
          13U, path.size() - 13U - std::string_view("/cancel").size());
      return handle_cancel_request(id_sv);
    }
    if (path == "/v1/config/validate-toml") {
      return handle_validate_config_toml(req);
    }
    if (path == "/internal/aux/register") {
      return handle_internal_aux_register(req);
    }
    if (path == "/internal/mcp/reload") {
      return handle_internal_mcp_reload(req);
    }
  }

  return std::nullopt;
}

} // namespace omlx::m5::serve
