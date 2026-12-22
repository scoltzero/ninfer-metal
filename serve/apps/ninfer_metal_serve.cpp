#include "omlx_m5/metal.h"
#include "serve/chat_template.h"
#include "serve/config.h"
#include "serve/http_server.h"
#include "serve/multi_model_host.h"
#include "serve/provider_registry.h"
#include "serve/tokenizer.h"

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>

#ifdef __APPLE__
#include <sys/event.h>
#endif

namespace {

std::atomic<int> g_signal_pipe_write_fd{-1};

std::optional<std::string>
read_optional_text_file(const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::in | std::ios::binary);
  if (!in.is_open()) {
    return std::nullopt;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

const char *thinking_mode_to_string(
    omlx::m5::serve::ThinkingControlMode mode) noexcept {
  switch (mode) {
  case omlx::m5::serve::ThinkingControlMode::None:
    return "none";
  case omlx::m5::serve::ThinkingControlMode::TemplateNative:
    return "template_native";
  case omlx::m5::serve::ThinkingControlMode::BudgetSynthesized:
    return "budget_synthesized";
  }
  return "none";
}

struct LightweightModelDescriptor {
  std::int32_t native_max_position_embeddings = 0;
  omlx::m5::serve::ThinkingCapabilities thinking;
};

LightweightModelDescriptor
inspect_model_metadata_lightweight(const omlx::m5::serve::ModelServeConfig &m) {
  LightweightModelDescriptor out;
  if (m.model_dir.empty()) {
    return out;
  }
  const std::filesystem::path model_dir(m.model_dir);
  try {
    auto tok_json = read_optional_text_file(model_dir / "tokenizer.json");
    if (!tok_json.has_value() || tok_json->empty()) {
      tok_json = read_optional_text_file(model_dir / "tokenizer-compat" /
                                         "tokenizer.json");
    }
    if (tok_json.has_value() && !tok_json->empty()) {
      auto tok_cfg =
          read_optional_text_file(model_dir / "tokenizer_config.json");
      if (!tok_cfg.has_value() || tok_cfg->empty()) {
        tok_cfg = read_optional_text_file(model_dir / "tokenizer-compat" /
                                          "tokenizer_config.json");
      }
      omlx::m5::serve::TokenizerResources res;
      res.tokenizer_json = *tok_json;
      if (tok_cfg.has_value()) {
        res.tokenizer_config_json = *tok_cfg;
      }
      omlx::m5::serve::Tokenizer tokenizer(res);
      const auto ct =
          omlx::m5::serve::ChatTemplate::load(model_dir, tokenizer, m.chat_template);
      out.native_max_position_embeddings = ct.metadata().max_position_embeddings;
      out.thinking = ct.metadata().thinking;
      return out;
    }
  } catch (...) {
    // Fall back to config.json-only inspection below.
  }

  try {
    if (const auto cfg_text = read_optional_text_file(model_dir / "config.json");
        cfg_text.has_value() && !cfg_text->empty()) {
      const auto cfg_json = nlohmann::json::parse(*cfg_text);
      if (cfg_json.is_object()) {
        if (cfg_json.contains("max_position_embeddings") &&
            cfg_json.at("max_position_embeddings").is_number_integer()) {
          out.native_max_position_embeddings =
              cfg_json.at("max_position_embeddings").get<std::int32_t>();
        }
        if (cfg_json.contains("text_config") &&
            cfg_json.at("text_config").is_object()) {
          const auto &tc = cfg_json.at("text_config");
          if (tc.contains("max_position_embeddings") &&
              tc.at("max_position_embeddings").is_number_integer()) {
            out.native_max_position_embeddings =
                tc.at("max_position_embeddings").get<std::int32_t>();
          }
        }
      }
    }
  } catch (...) {
  }
  return out;
}

extern "C" void handle_shutdown_signal(int /*signum*/) {
  const int fd = g_signal_pipe_write_fd.load(std::memory_order_relaxed);
  if (fd >= 0) {
    const char byte = 1;
    const auto written = ::write(fd, &byte, 1);
    (void)written;
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    const auto config = omlx::m5::serve::parse_serve_config(argc, argv);
    if (config.show_version) {
      std::cout << omlx::m5::serve::format_version_string() << '\n';
      return 0;
    }
    if (config.show_help) {
      std::cout << omlx::m5::serve::format_help_string();
      return 0;
    }

    const auto model_configs = omlx::m5::serve::resolve_model_configs(config);
    if (config.describe_models) {
      nlohmann::json list = nlohmann::json::array();
      for (const auto &m : model_configs) {
        const auto ane_mode = omlx::m5::serve::configured_prefill_ane_mode(m);
        nlohmann::json engine = {
            {"max_context", m.max_context},
            {"max_concurrency", m.max_concurrency},
            {"kv_dtype", m.kv_dtype},
            {"ple_residency", m.ple_residency},
            {"draft_tokens", m.draft_tokens},
            {"spec_backend", omlx::m5::serve::spec_backend_name(
                                 m.spec_backend, m.spec_backend_auto)},
            {"artifact", m.artifact},
            {"draft_artifact", m.draft_artifact},
            {"mtp_artifact", m.mtp_artifact},
            {"engram_artifact", m.engram_artifact},
            {"draft_dir", m.draft_dir},
            {"draft_policy", m.draft_policy},
            {"draft_dir_v1", m.draft_dir_v1},
            {"draft_dir_v2", m.draft_dir_v2},
            {"metallib_dir", m.kernel_dir},
            {"chat_template", m.chat_template},
            {"lora_adapter", m.lora_adapter},
            {"lora_mode", m.lora_mode},
            {"sampling_contract", m.sampling_contract},
            {"prefill_linear_mode",
             omlx::m5::prefill_linear_mode_to_string(m.prefill_linear_mode)},
            {"prefill_attention_mode",
             omlx::m5::prefill_attention_mode_to_string(
                 m.prefill_attention_mode)},
            {"prefill_sparse_minference", m.prefill_sparse_minference},
            {"prefill_cache_blend", m.prefill_cache_blend},
            {"prefill_ane_mode",
             omlx::m5::prefill_ane_mode_to_string(ane_mode)},
            {"prefill_ane_offload", ane_mode != omlx::m5::PrefillAneMode::Off},
            {"kv_accel_mode",
             omlx::m5::kv_accel_mode_to_string(m.kv_accel_mode)},
            {"actkv_budget_tokens", m.actkv_budget_tokens},
            {"actkv_reserve_tokens", m.actkv_reserve_tokens},
            {"actkv_sink_pages", m.actkv_sink_pages},
            {"actkv_adaptive_budget", m.actkv_adaptive_budget},
            {"actkv_lrfu_decay", m.actkv_lrfu_decay},
            {"kvmem_disk_path", m.kvmem_disk_path},
            {"kvmem_disk_gb", m.kvmem_disk_gb},
            {"kvmem_recall_top_pages", m.kvmem_recall_top_pages},
            {"rope_scaling_mode",
             omlx::m5::rope_scaling_mode_to_string(m.rope_scaling_mode)},
            {"rope_yarn_factor", m.rope_yarn_factor},
            {"rope_yarn_original_max_position_embeddings",
             m.rope_yarn_original_max_position_embeddings},
            {"rope_yarn_beta_fast", m.rope_yarn_beta_fast},
            {"rope_yarn_beta_slow", m.rope_yarn_beta_slow},
            {"rope_yarn_mscale", m.rope_yarn_mscale},
        };
        if (m.rolling_prefix_cache) engine["rolling_prefix_cache"] = *m.rolling_prefix_cache;
        if (m.prefix_cache_gb) engine["prefix_cache_gb"] = *m.prefix_cache_gb;
        if (m.memory_budget_gb) engine["memory_budget_gb"] = *m.memory_budget_gb;
        if (m.batch_mode) engine["batch_mode"] = *m.batch_mode;
        for (auto &[key, value] : engine.items()) {
          if (!value.is_string()) value = value.dump();
        }
        const auto desc = inspect_model_metadata_lightweight(m);
        const std::int32_t max_output_tokens =
            m.max_output_tokens > 0
                ? m.max_output_tokens
                : std::min<std::int32_t>(
                      32768, std::max<std::int32_t>(1, m.max_context / 2));
        nlohmann::json reasoning_effort_obj = {
            {"supported", desc.thinking.reasoning_effort.supported},
            {"levels", desc.thinking.reasoning_effort.levels},
            {"default", desc.thinking.reasoning_effort.default_level.empty()
                            ? nlohmann::json(nullptr)
                            : nlohmann::json(
                                  desc.thinking.reasoning_effort.default_level)},
        };
        nlohmann::json thinking_obj = {
            {"supported", desc.thinking.supported},
            {"mode", thinking_mode_to_string(desc.thinking.mode)},
            {"default_enabled", desc.thinking.default_enabled},
            {"supports_thinking_budget", desc.thinking.supports_thinking_budget},
            {"reasoning_effort", reasoning_effort_obj},
        };
        nlohmann::json capabilities_obj = {
            {"tool_call", true},
            {"structured_output", true},
            {"json_object_best_effort", true},
            {"stateful_responses", true},
            {"prompt_caching", true},
            {"zstd_compression", true},
            {"thinking", thinking_obj},
        };
        list.push_back({
            {"engine", engine},
            {"id", m.id},
            {"directory", m.model_dir},
            {"max_model_len", m.max_context},
            {"max_context", m.max_context},
            {"context_window", m.max_context},
            {"context_length", m.max_context},
            {"native_max_position_embeddings",
             desc.native_max_position_embeddings},
            {"max_output_tokens", max_output_tokens},
            {"max_concurrency", m.max_concurrency},
            {"kv_dtype", m.kv_dtype},
            {"spec_backend",
             omlx::m5::serve::spec_backend_name(m.spec_backend,
                                                m.spec_backend_auto)},
            {"thinking", std::move(thinking_obj)},
            {"reasoning_efforts", desc.thinking.reasoning_effort.levels},
            {"supported_endpoints",
             nlohmann::json::array({"/v1/responses", "/v1/messages",
                                    "/v1/messages/count_tokens",
                                    "/v1/chat/completions",
                                    "/v1/completions"})},
            {"capabilities", std::move(capabilities_obj)},
        });
      }
      std::cout << list.dump() << '\n';
      return 0;
    }
    std::string bind_auth_error;
    if (!omlx::m5::serve::validate_bind_auth_safety(config, &bind_auth_error)) {
      std::cerr << "ninfer-metal-serve: " << bind_auth_error << '\n';
      return 2;
    }
    if (model_configs.empty() && !config.allow_empty) {
      std::cerr << "ninfer-metal-serve: --model-dir is required (or set "
                   "[model].model_dir / [[models]] in --config, or pass "
                   "--allow-empty for standby mode)\n"
                << "Run 'ninfer-metal-serve --help' for usage.\n";
      return 2;
    }

    omlx::m5::MetalContext::validate_supported_device();

    std::cerr << "[ninfer-metal-serve] "
              << omlx::m5::serve::format_version_string() << '\n';
    if (!config.config_path.empty()) {
      std::cerr << "[ninfer-metal-serve] Config: " << config.config_path
                << (config.config_auto_discovered ? " (auto-discovered)" : "")
                << '\n';
    }

    const auto registry =
        omlx::m5::serve::ProviderRegistry::discover(config.providers_dirs, !config.explicit_providers_only);
    if (!registry.providers().empty()) {
      std::cerr << "[ninfer-metal-serve] Discovered "
                << registry.providers().size()
                << " Path B SPI v2 provider(s):\n";
      for (const auto &p : registry.providers()) {
        std::cerr << "  - " << p.provider_id << " (engine=" << p.engine_id
                  << ", proto=v" << p.protocol_version << ", bin="
                  << p.binary_path.string() << ")\n";
      }
    }

    const std::uint64_t total_budget =
        omlx::m5::serve::resolve_total_memory_budget_bytes(config);
    auto host = std::make_shared<omlx::m5::serve::MultiModelHost>(total_budget);
    host->configure_ssd_cache_pool(omlx::m5::serve::SsdCachePoolConfig{
        .mode = config.ssd_cache_mode,
        .volumes = config.ssd_cache_volumes,
        .fallback_disk_path = config.kvmem_disk_path,
        .fallback_disk_gb = config.kvmem_disk_gb,
        .hot_idle_demote_seconds = config.kv_hot_idle_demote_seconds,
        .cold_ttl_seconds = config.kv_cold_ttl_seconds,
        .cold_ttl_include_pinned = config.kv_cold_ttl_include_pinned,
        .sweep_interval_seconds = 30U,
    });
    if (config.prefix_cache_gb.has_value()) {
      host->set_shared_prefix_cache_budget_gb(*config.prefix_cache_gb);
    }
    host->set_shared_prefix_cache_elastic_max_gb(
        config.prefix_cache_elastic_max_gb.value_or(-1.0));

    // Start the host memory guard BEFORE loading startup models so CLI and
    // config preloads see the exact Safe/Balanced/Aggressive/Custom ceiling and
    // aligned auto-PLE thresholds from the very first model.
    if (config.memory_guard_enabled) {
      omlx::m5::serve::MemoryGuardOptions guard_opts;
      guard_opts.enabled = true;
      guard_opts.tier =
          omlx::m5::parse_uma_guard_tier(config.memory_guard_tier)
              .value_or(omlx::m5::UmaGuardTier::Balanced);
      if (config.memory_guard_custom_ceiling_gb.has_value()) {
        guard_opts.custom_ceiling_bytes = static_cast<std::uint64_t>(
            *config.memory_guard_custom_ceiling_gb *
            static_cast<double>(1ULL << 30));
      }
      guard_opts.auto_restore_cooldown_seconds =
          config.auto_restore_cooldown_seconds;
      guard_opts.provider_registry = registry;
      host->start_memory_guard(std::move(guard_opts));
      std::cerr << "[ninfer-metal-serve] Memory guard enabled (tier="
                << omlx::m5::uma_guard_tier_name(guard_opts.tier)
                << ", auto_restore_cooldown="
                << config.auto_restore_cooldown_seconds << "s)\n";
    }
    const double budget_gib =
        static_cast<double>(host->effective_memory_budget_bytes()) /
        static_cast<double>(1ULL << 30);
    std::cerr << "[ninfer-metal-serve] UMA memory budget cap: " << std::fixed
              << std::setprecision(2) << budget_gib << " GiB\n";

    for (const auto &mcfg : model_configs) {
      try {
        const auto resolved =
            omlx::m5::serve::resolve_provider(mcfg, registry);
        std::cerr << "[ninfer-metal-serve] Loading model '" << mcfg.id
                  << "' from " << mcfg.model_dir << " (provider="
                  << resolved.provider_id << ", mode=" << resolved.backend_mode
                  << ", reason=" << resolved.reason
                  << ", max_concurrency=" << mcfg.max_concurrency
                  << ", max_context=" << mcfg.max_context
                  << ", kv_dtype=" << mcfg.kv_dtype << ", spec="
                  << omlx::m5::serve::spec_backend_name(mcfg.spec_backend,
                                                        mcfg.spec_backend_auto);
        if (!mcfg.lora_adapter.empty()) {
          std::cerr << ", lora=" << mcfg.lora_adapter << " (" << mcfg.lora_mode
                    << ")";
        }
        if (mcfg.kv_accel_mode != omlx::m5::KvAccelMode::off) {
          std::cerr << ", kv_accel="
                    << omlx::m5::kv_accel_mode_to_string(mcfg.kv_accel_mode);
        }
        if (mcfg.rope_scaling_mode != omlx::m5::RopeScalingMode::off) {
          std::cerr << ", rope_scaling="
                    << omlx::m5::rope_scaling_mode_to_string(
                           mcfg.rope_scaling_mode);
        }
        std::cerr << ")...\n";
        auto effective_mcfg = mcfg;
        if (!effective_mcfg.prefix_cache_gb_explicit &&
            config.prefix_cache_gb.has_value() && model_configs.size() > 1) {
          effective_mcfg.prefix_cache_gb =
              host->resolve_effective_prefix_cache_gb(effective_mcfg,
                                                      model_configs);
        }
        auto inst = host->load_model(effective_mcfg, registry,
                                     model_configs.size());
        std::cerr << "[ninfer-metal-serve] Ready: '" << inst->id
                  << "' (provider=" << inst->provider_id
                  << ", mode=" << inst->backend_mode
                  << ", template=" << inst->chat_template->metadata().source_name
                  << ", eos_ids="
                  << inst->chat_template->metadata().eos_token_ids.size()
                  << ")\n";
      } catch (const std::exception &ex) {
        if (!config.allow_empty) {
          throw;
        }
        std::cerr << "[ninfer-metal-serve] WARNING: skipping startup model '"
                  << mcfg.id << "' (" << mcfg.model_dir
                  << "): " << ex.what() << '\n';
        nlohmann::json failed_payload = {
            {"id", mcfg.id},
            {"alias", mcfg.api_alias},
            {"state", "failed"},
            {"phase", "failed"},
            {"bytes_done", 0},
            {"bytes_total", 0},
            {"progress", 0.0},
            {"bytes_per_second", 0.0},
            {"error", ex.what()},
        };
        std::cerr << "[ninfer-metal-serve] LOAD_PROGRESS "
                  << failed_payload.dump() << '\n'
                  << std::flush;
      }
    }

    if (config.idle_timeout_seconds > 0) {
      host->start_idle_reaper(config.idle_timeout_seconds);
      std::cerr << "[ninfer-metal-serve] Idle model unload enabled: "
                << config.idle_timeout_seconds << "s\n";
    }
    host->start_ssd_cache_coordinator();

    omlx::m5::serve::ServeHttpServer http_server(config, host, registry);
    const int bound_port = http_server.bind();

    // Signal self-pipe so SIGINT / SIGTERM cleanly stops HTTP + all backends.
    int sig_pipe[2] = {-1, -1};
    if (::pipe(sig_pipe) != 0) {
      throw std::runtime_error("failed to create signal pipe");
    }
    g_signal_pipe_write_fd.store(sig_pipe[1], std::memory_order_release);
    std::signal(SIGPIPE, SIG_IGN);

    struct sigaction action {};
    action.sa_handler = handle_shutdown_signal;
    sigemptyset(&action.sa_mask);
    action.sa_flags = 0;
    (void)::sigaction(SIGINT, &action, nullptr);
    (void)::sigaction(SIGTERM, &action, nullptr);

    std::atomic<bool> exiting{false};
    std::thread signal_watcher([&] {
      char byte = 0;
      const auto n = ::read(sig_pipe[0], &byte, 1);
      (void)n;
      if (!exiting.load(std::memory_order_acquire)) {
        std::cerr
            << "\n[ninfer-metal-serve] Shutdown signal received, draining...\n";
        http_server.stop();
      }
    });

    std::thread parent_watchdog;
#ifdef __APPLE__
    if (config.parent_pid > 1) {
      const pid_t watched_parent = static_cast<pid_t>(config.parent_pid);
      parent_watchdog = std::thread([watched_parent, &exiting] {
        const int kq = ::kqueue();
        if (kq < 0) {
          return;
        }
        struct kevent kev {};
        EV_SET(&kev, static_cast<uintptr_t>(watched_parent), EVFILT_PROC,
               EV_ADD | EV_ENABLE | EV_ONESHOT, NOTE_EXIT, 0, nullptr);
        if (::kevent(kq, &kev, 1, nullptr, 0, nullptr) < 0) {
          if (errno == ESRCH && !exiting.load(std::memory_order_acquire)) {
            std::cerr << "\n[ninfer-metal-serve] Parent PID " << watched_parent
                      << " already exited; initiating graceful shutdown...\n";
            handle_shutdown_signal(SIGTERM);
          }
          ::close(kq);
          return;
        }
        // Check once more after arming kqueue in case parent exited between fork and EV_ADD.
        if (::kill(watched_parent, 0) != 0 && errno == ESRCH &&
            !exiting.load(std::memory_order_acquire)) {
          std::cerr << "\n[ninfer-metal-serve] Parent PID " << watched_parent
                    << " exited; initiating graceful shutdown...\n";
          handle_shutdown_signal(SIGTERM);
          ::close(kq);
          return;
        }
        struct timespec ts {};
        ts.tv_sec = 0;
        ts.tv_nsec = 200 * 1000 * 1000;
        while (!exiting.load(std::memory_order_acquire)) {
          struct kevent ev {};
          const int n = ::kevent(kq, nullptr, 0, &ev, 1, &ts);
          if (n > 0 && (ev.fflags & NOTE_EXIT) != 0) {
            if (!exiting.load(std::memory_order_acquire)) {
              std::cerr << "\n[ninfer-metal-serve] Parent PID " << watched_parent
                        << " exited; initiating graceful shutdown...\n";
              handle_shutdown_signal(SIGTERM);
            }
            break;
          }
          if (n < 0 && errno != EINTR) {
            break;
          }
        }
        ::close(kq);
      });
    }
#endif

    std::cerr << "[ninfer-metal-serve] Listening on http://" << config.host
              << ':' << bound_port << " (" << host->model_count()
              << " model(s), auth="
              << (std::getenv("MIV_ACCESS_FILE") ? "app-policy" : (config.api_key.empty() ? "none" : "bearer"))
              << ", cors=" << (config.cors ? "on" : "off") << ")\n";

    http_server.listen_after_bind();

    exiting.store(true, std::memory_order_release);
    if (parent_watchdog.joinable()) {
      parent_watchdog.join();
    }
    {
      const char wake = 1;
      const auto written = ::write(sig_pipe[1], &wake, 1);
      (void)written;
    }
    if (signal_watcher.joinable()) {
      signal_watcher.join();
    }
    g_signal_pipe_write_fd.store(-1, std::memory_order_release);
    ::close(sig_pipe[0]);
    ::close(sig_pipe[1]);

    host->stop_all();
    std::cerr << "[ninfer-metal-serve] Clean shutdown complete.\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "ninfer-metal-serve: " << error.what() << '\n';
    return 1;
  }
}
