#include "omlx_m5/capability.h"

#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace omlx::m5 {

std::string_view to_string(MetalExecutionRoute route) {
  switch (route) {
  case MetalExecutionRoute::unavailable:
    return "unavailable";
  case MetalExecutionRoute::classic_msl:
    return "classic_msl";
  case MetalExecutionRoute::mlx_bridge:
    return "mlx_bridge";
  case MetalExecutionRoute::native_tensorops:
    return "native_tensorops";
  }
  return "unavailable";
}

bool force_nax_apple10_env_enabled() noexcept {
  const char *env = std::getenv("OMLX_M5_FORCE_NAX_APPLE10");
  return env != nullptr && std::string_view(env) == "1";
}

DeviceCapability
resolve_device_capability(const MetalCapabilityProbe &probe,
                          std::string_view device_name,
                          std::uint32_t probed_gpu_cores,
                          bool force_nax_apple10_env) noexcept {
  DeviceCapability cap;
  cap.apple_gpu_family = probe.apple_gpu_family;
  cap.force_nax_apple10_env = force_nax_apple10_env;
  cap.is_apple10_or_newer =
      (probe.apple_gpu_family >= kMinSupportedAppleGpuFamily);
  cap.metal4_runtime_ready =
      (probe.runtime_os_major >= 27 && probe.metal4_compiler &&
       probe.tensor_api);
  cap.metal4_diagnostic_ready =
      (probe.runtime_os_major >= 26 && probe.metal4_compiler &&
       probe.tensor_api);
  const bool nax_arch = cap.is_apple10_or_newer || force_nax_apple10_env;
  cap.nax_i8_fp8_layout_available = nax_arch;
  cap.nax_available = nax_arch && cap.metal4_runtime_ready;
  cap.nax_diagnostic_available = nax_arch && cap.metal4_diagnostic_ready;

  std::uint32_t cores = probed_gpu_cores;
  if (cores == 0) {
    if (device_name.find("Ultra") != std::string_view::npos) {
      cores = 64;
    } else if (device_name.find("Max") != std::string_view::npos) {
      cores = 40;
    } else if (device_name.find("Pro") != std::string_view::npos) {
      cores = 20;
    } else if (!device_name.empty()) {
      cores = 10;
    }
  }
  cap.gpu_cores = cores;
  if (cores >= 48) {
    cap.silicon_tier = AppleSiliconTier::Ultra;
  } else if (cores >= 28) {
    cap.silicon_tier = AppleSiliconTier::Max;
  } else if (cores >= 14) {
    cap.silicon_tier = AppleSiliconTier::Pro;
  } else if (cores > 0) {
    cap.silicon_tier = AppleSiliconTier::Base;
  } else {
    cap.silicon_tier = AppleSiliconTier::Unknown;
  }
  return cap;
}

void validate_apple10_runtime_device(std::uint32_t apple_gpu_family,
                                     std::string_view device_name,
                                     bool force_nax_apple10_env) {
  if (apple_gpu_family >= kMinSupportedAppleGpuFamily) {
    return;
  }
  const std::string_view shown_name =
      device_name.empty() ? std::string_view("unknown") : device_name;
  std::string msg =
      "Unsupported GPU: this inference engine requires Apple10 (Apple M5 "
      "series or newer); detected '" +
      std::string(shown_name) + "' (Apple" +
      std::to_string(apple_gpu_family) + ").";
  if (force_nax_apple10_env) {
    msg += " OMLX_M5_FORCE_NAX_APPLE10=1 cannot override the Apple10+ "
           "hardware requirement.";
  }
  throw std::runtime_error(msg);
}

MetalCapabilityProfile
select_metal_capability_profile(MetalCapabilityProbe probe) {
  MetalCapabilityProfile profile;
  profile.probe = std::move(probe);
  const auto &selected = profile.probe;
  profile.classic_msl_eligible =
      selected.classic_command_queue && selected.shared_event;
  profile.mlx_bridge_eligible =
      selected.mlx_bridge_available && selected.shared_event;
  profile.compute_icb_eligible =
      selected.classic_command_queue && selected.compute_icb_api &&
      selected.compute_icb_barrier && selected.residency_sets;
  profile.metal4_direct_eligible =
      selected.metal4_headers && selected.metal4_command_queue &&
      selected.metal4_command_allocator && selected.metal4_command_buffer &&
      selected.metal4_compute_encoder && selected.metal4_compiler &&
      selected.metal4_argument_table;
  profile.metal4_icb_eligible =
      profile.compute_icb_eligible && profile.metal4_direct_eligible;
  profile.native_tensorops_eligible =
      selected.metal4_headers && selected.metal4_command_queue &&
      selected.metal4_command_allocator && selected.tensor_api &&
      selected.native_tensorops_runtime && selected.shared_event;

  if (!selected.metal4_headers) {
    profile.fallback_reasons.emplace_back("metal4_headers_unavailable");
  }
  if (!selected.metal4_command_queue || !selected.metal4_command_allocator) {
    profile.fallback_reasons.emplace_back("metal4_runtime_unavailable");
  }
  if (!selected.tensor_api) {
    profile.fallback_reasons.emplace_back("tensor_api_unavailable");
  }
  if (!selected.native_tensorops_runtime) {
    profile.fallback_reasons.emplace_back("tensorops_not_runtime_validated");
  }
  if (!selected.shared_event) {
    profile.fallback_reasons.emplace_back("shared_event_unavailable");
  }
  if (!selected.compute_icb_api) {
    profile.icb_fallback_reasons.emplace_back("compute_icb_api_unavailable");
  }
  if (!selected.compute_icb_barrier) {
    profile.icb_fallback_reasons.emplace_back(
        "compute_icb_barrier_unavailable");
  }
  if (!selected.residency_sets) {
    profile.icb_fallback_reasons.emplace_back("residency_sets_unavailable");
  }
  if (!selected.classic_command_queue) {
    profile.icb_fallback_reasons.emplace_back(
        "classic_command_queue_unavailable");
  }
  if (!profile.metal4_icb_eligible) {
    profile.icb_fallback_reasons.emplace_back("metal4_icb_outer_unavailable");
  }
  if (!selected.metal4_headers) {
    profile.metal4_fallback_reasons.emplace_back("metal4_headers_unavailable");
  }
  if (!selected.metal4_command_queue || !selected.metal4_command_allocator ||
      !selected.metal4_command_buffer || !selected.metal4_compute_encoder) {
    profile.metal4_fallback_reasons.emplace_back(
        "metal4_submission_unavailable");
  }
  if (!selected.metal4_compiler) {
    profile.metal4_fallback_reasons.emplace_back("metal4_compiler_unavailable");
  }
  if (!selected.metal4_argument_table) {
    profile.metal4_fallback_reasons.emplace_back(
        "metal4_argument_table_unavailable");
  }

  if (profile.native_tensorops_eligible) {
    profile.selected_route = MetalExecutionRoute::native_tensorops;
  } else if (profile.classic_msl_eligible) {
    profile.selected_route = MetalExecutionRoute::classic_msl;
  } else if (profile.mlx_bridge_eligible) {
    profile.selected_route = MetalExecutionRoute::mlx_bridge;
  } else {
    profile.selected_route = MetalExecutionRoute::unavailable;
  }
  return profile;
}

} // namespace omlx::m5
