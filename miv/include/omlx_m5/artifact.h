#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace omlx::m5 {

inline constexpr std::array<char, 8> kArtifactMagic = {
    'M', 'I', 'V', '0', '0', '0', '0', '1'};
inline constexpr std::array<char, 8> kLegacyArtifactMagic = {
    'O', 'M', 'L', 'X', 'M', '5', 'A', '1'};
inline constexpr std::string_view kArtifactSchemaV1 = "miv-artifact-v1";
inline constexpr std::string_view kArtifactSchemaV2 = "miv-artifact-v2";
inline constexpr std::string_view kLegacyArtifactSchemaV1 =
    "omlx-m5-artifact-v1";
inline constexpr std::string_view kLegacyArtifactSchemaV2 =
    "omlx-m5-artifact-v2";

inline constexpr std::uint64_t kPayloadAlignment = 16384;
inline constexpr std::uint64_t kLegacyPayloadAlignment = 4096;
inline constexpr std::uint32_t kArtifactFlagFwht64 = 0x00000001U;
inline constexpr std::uint32_t kArtifactFlagNaxLaneV2 = 0x00000002U;
// [MODEL:DeepSeek-V4.1-Flash] Flags for MIVT Trellis and Row-Interleaved Engram.
inline constexpr std::uint32_t kArtifactFlagMivtTrellis = 0x00000004U;
inline constexpr std::uint32_t kArtifactFlagEngramRowInterleaved = 0x00000008U;
inline constexpr std::uint32_t kArtifactValidFlagsMask =
    kArtifactFlagFwht64 | kArtifactFlagNaxLaneV2 | kArtifactFlagMivtTrellis |
    kArtifactFlagEngramRowInterleaved;

[[nodiscard]] constexpr bool is_mivfp4_format(std::string_view format) noexcept {
  return format == "mivfp4_e2m1_g64_s16_v1" ||
         format == "mivfp4_gauss_g64_s16_v1";
}

[[nodiscard]] constexpr bool
is_mivfp4_nax_v2_layout(std::string_view layout) noexcept {
  return layout == "mivfp4_nax_lane_g64_v2" ||
         layout == "mivfp4_expert_nax_lane_g64_v2" ||
         layout == "mivfp4_expert_gate_up_colocated_g64_v1";
}

// [MODEL:DeepSeek-V4.1-Flash] MIVT SyAv trellis and row-interleaved Engram.
[[nodiscard]] constexpr bool is_mivt_format(std::string_view format) noexcept {
  return format == "mivt_syav_t2_v1" || format == "mivt_syav_t2p5_v1" ||
         format == "mivt_syav_t3_v1";
}

[[nodiscard]] constexpr bool
is_engram_row_format(std::string_view format) noexcept {
  return format == "engram_fp8_e4m3_ue8m0_row_v1" ||
         format == "engram_affine_q6_g64_row_v1";
}

struct ArtifactPlane {
  std::string kind;
  std::uint64_t offset = 0;
  std::uint64_t bytes = 0;
  std::uint64_t alignment = 1;
  std::uint32_t crc32 = 0;
  std::string sha256;
};

struct ArtifactObject {
  std::uint32_t id = 0;
  std::string name;
  std::string format;
  std::string layout;
  std::vector<std::uint64_t> shape;
  std::uint64_t padded_k = 0;
  std::uint64_t object_offset = 0;
  std::uint64_t object_bytes = 0;
  std::string object_sha256;
  std::vector<ArtifactPlane> planes;
  std::vector<std::string> source_tensors;
  std::string input_transform = "none";
  std::string colocated_with;

  [[nodiscard]] bool has_fwht64() const noexcept {
    return input_transform == "fwht64";
  }

  // [MODEL:DeepSeek-V4.1-Flash] MIVT orthogonal RHT-64 / RHT-256 transform helpers.
  [[nodiscard]] bool has_rht() const noexcept {
    return input_transform == "rht64" || input_transform == "rht256";
  }

  [[nodiscard]] std::uint64_t rht_block_size() const noexcept {
    if (input_transform == "rht256") {
      return 256ULL;
    }
    if (input_transform == "rht64") {
      return 64ULL;
    }
    return 0ULL;
  }
};

struct ArtifactBinding {
  std::string name;
  std::uint32_t object_id = 0;
  std::string format;
  std::string use;
  std::string activation_policy;
  std::vector<std::uint64_t> leading_shape;
  std::uint64_t out_features = 0;
  std::uint64_t in_features = 0;
};

struct ArtifactUploadSpan {
  std::uint32_t object_id = 0;
  std::string object_name;
  std::string plane_kind;
  std::uint64_t source_file_offset = 0;
  std::uint64_t destination_offset = 0;
  std::uint64_t bytes = 0;
};

struct ArtifactMaterializationPlan {
  std::uint64_t alignment = 0;
  std::uint64_t payload_bytes = 0;
  std::uint64_t upload_bytes = 0;
  std::uint64_t arena_bytes = 0;
  std::uint64_t arena_padding_bytes = 0;
  std::vector<ArtifactUploadSpan> spans;
};

struct ArtifactSummary {
  std::uint32_t container_version = 0;
  std::uint64_t artifact_bytes = 0;
  std::uint64_t manifest_bytes = 0;
  std::uint64_t payload_offset = 0;
  std::uint64_t payload_bytes = 0;
  std::string source_repo;
  std::string source_revision;
  std::string source_profile;
  bool payload_verified = false;
  std::uint32_t container_flags = 0;
  std::string container_magic;
  std::string manifest_schema;
  bool spinquant_r1 = false;
  bool spinquant_mtp_unrotated = false;
  std::uint32_t spinquant_r2_layers = 0;
  bool awq_smoothing = false;
  std::string rotation_basis_file;
  std::string rotation_basis_sha256;
};

class ArtifactModel final {
public:
  static ArtifactModel open(const std::filesystem::path &path,
                            bool verify_payload = false);

  ArtifactModel(ArtifactModel &&) noexcept;
  ArtifactModel &operator=(ArtifactModel &&) noexcept;
  ArtifactModel(const ArtifactModel &) = delete;
  ArtifactModel &operator=(const ArtifactModel &) = delete;
  ~ArtifactModel();

  using ByteProgressCallback =
      std::function<void(std::uint64_t bytes_done, std::uint64_t bytes_total)>;

  [[nodiscard]] const std::filesystem::path &path() const;
  [[nodiscard]] const ArtifactSummary &summary() const;
  void verify_payload(ByteProgressCallback progress_cb = {});
  // The caller owns the duplicated descriptor. It refers to the validated
  // inode.
  [[nodiscard]] int duplicate_file_descriptor() const;
  [[nodiscard]] int open_nocache_descriptor() const;
  void read_plane_chunk(const ArtifactPlane &plane, std::uint64_t offset,
                        std::span<std::byte> out) const;
  void read_plane_chunk_from_fd(int fd, const ArtifactPlane &plane,
                                std::uint64_t offset,
                                std::span<std::byte> out) const;
  [[nodiscard]] const std::vector<ArtifactObject> &objects() const;
  [[nodiscard]] const std::vector<ArtifactBinding> &bindings() const;
  [[nodiscard]] const ArtifactObject &object(std::uint32_t id) const;
  [[nodiscard]] const ArtifactObject &object(std::string_view name) const;
  [[nodiscard]] const ArtifactPlane &plane(const ArtifactObject &object,
                                           std::string_view kind) const;
  [[nodiscard]] std::span<const std::byte>
  plane_bytes(const ArtifactObject &object, const ArtifactPlane &plane) const;
  [[nodiscard]] ArtifactMaterializationPlan
  materialization_plan(std::uint64_t alignment = 256) const;
  [[nodiscard]] std::vector<float>
  decode_weight_row(const ArtifactObject &object, std::uint64_t row,
                    std::uint64_t start, std::uint64_t count,
                    bool logical_unrotated = true) const;

private:
  class Impl;
  explicit ArtifactModel(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

[[nodiscard]] std::uint32_t artifact_crc32(std::span<const std::byte> bytes,
                                           std::uint32_t initial = 0);
[[nodiscard]] std::string artifact_sha256_hex(std::span<const std::byte> bytes);

} // namespace omlx::m5
