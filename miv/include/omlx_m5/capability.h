#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace omlx::m5 {

enum class MetalExecutionRoute : std::uint8_t {
  unavailable,
  classic_msl,
  mlx_bridge,
  native_tensorops,
};

[[nodiscard]] std::string_view to_string(MetalExecutionRoute route);

struct MetalCapabilityProbe {
  std::uint32_t runtime_os_major = 0;
  std::uint32_t runtime_os_minor = 0;
  std::uint32_t runtime_os_patch = 0;
  std::uint32_t sdk_max_allowed = 0;
  std::uint32_t apple_gpu_family = 0;
  bool classic_command_queue = false;
  bool shared_event = false;
  bool metal4_headers = false;
  bool metal4_command_queue = false;
  bool metal4_command_allocator = false;
  bool metal4_command_buffer = false;
  bool metal4_compute_encoder = false;
  bool metal4_compiler = false;
  bool metal4_argument_table = false;
  bool compute_icb_api = false;
  bool compute_icb_barrier = false;
  bool residency_sets = false;
  bool tensor_api = false;
  bool native_tensorops_runtime = false;
  bool mlx_bridge_available = false;
  std::string native_tensorops_source = "unverified";
};

struct MetalCapabilityProfile {
  MetalCapabilityProbe probe;
  MetalExecutionRoute selected_route = MetalExecutionRoute::unavailable;
  bool native_tensorops_eligible = false;
  bool classic_msl_eligible = false;
  bool mlx_bridge_eligible = false;
  bool compute_icb_eligible = false;
  bool metal4_direct_eligible = false;
  bool metal4_icb_eligible = false;
  std::vector<std::string> fallback_reasons;
  std::vector<std::string> metal4_fallback_reasons;
  std::vector<std::string> icb_fallback_reasons;
};

inline constexpr std::uint32_t kMinSupportedAppleGpuFamily = 10;

enum class AppleSiliconTier : std::uint8_t {
  Unknown = 0,
  Base,
  Pro,
  Max,
  Ultra,
};

// Unified, read-only, cached device capability snapshot.
// All model routing, kernel selection, and tuning gates query this struct
// instead of inspecting raw device_name / apple_gpu_family / env vars directly.
struct DeviceCapability {
  std::uint32_t apple_gpu_family = 0;
  std::uint32_t gpu_cores = 0;
  AppleSiliconTier silicon_tier = AppleSiliconTier::Unknown;
  bool is_apple10_or_newer = false;
  bool metal4_runtime_ready = false;
  bool metal4_diagnostic_ready = false;
  bool nax_available = false;
  bool nax_i8_fp8_layout_available = false;
  bool nax_diagnostic_available = false;
  bool force_nax_apple10_env = false;
};

// Single centralized reader for OMLX_M5_FORCE_NAX_APPLE10 (removed in Phase 2c).
[[nodiscard]] bool force_nax_apple10_env_enabled() noexcept;

[[nodiscard]] DeviceCapability
resolve_device_capability(const MetalCapabilityProbe &probe,
                          std::string_view device_name,
                          std::uint32_t probed_gpu_cores,
                          bool force_nax_apple10_env = false) noexcept;

// Validates that the physical GPU meets the Apple10+ (Apple M5 series or newer)
// requirement. Throws std::runtime_error on pre-Apple10 devices (even if
// OMLX_M5_FORCE_NAX_APPLE10=1 is set).
void validate_apple10_runtime_device(std::uint32_t apple_gpu_family,
                                     std::string_view device_name,
                                     bool force_nax_apple10_env = false);

[[nodiscard]] MetalCapabilityProfile
select_metal_capability_profile(MetalCapabilityProbe probe);

} // namespace omlx::m5
