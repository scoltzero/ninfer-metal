// M3 Tri-State Metal 4 Inference Kernels & Hardware Throughput Acceptance Suite:
//   1. Dense Hybrid (GDN + Full-Attn) & 256-Expert MoE Hybrid Tri-State Parity:
//      - Link 1: T=1 SIMD QMV (`pretiled_qmv_mivfp4_{e2m1,gauss}_*` + `moe9_mivfp4_*_bt` B=1)
//        and T=2 `_m2` dual-row QMV (`pretiled_qmv_mivfp4_*_m2` + `moe9_mivfp4_*_bt` B=2)
//      - Link 2: T=8 Speculative Verify (`BM=8 W4A16 NAX` + `moe_mivfp4_*_nax`), asserting
//        100.00% 0-ULP bitwise BF16 parity against T=1 (`speculative_enabled=true`)!
//      - Link 3: T=64 Prefill (`INT8xINT8 W4A8 NAX` with full-projection FWHT-64,
//        GDN Stage-3 Mega-Prefill FWHT-64+A8, Mode B SwiGLU+FWHT64+A8, `skip_ra`,
//        and 3D MoE `moe_mivfp4_*_w4a8_nax`) vs W4A16 exact prefill (`cos > 0.998`).
//   2. Mixed `mivfp4e` (`mivfp4_gauss_g64_s16_v1` + `oq_affine_q8_g64_bf16_v1` `q8_lane_v2`
//      sensitive layers & MoE `shared_expert` `shared_tiled == 3u`) end-to-end verification.
//   3. `PrefillLinearMode::Auto` & `model_quant_format` (`"mivfp4"`, `"mivfp4e"`, `"oq_affine"`)
//      resolution via `Engine::create`.
//   4. Live Apple M5 Ultra throughput microbenchmarks:
//      - `omlx_m5_affine_w4a8_nax_mivfp4_gauss_bm64_bn64_sk1` on `[2048, 5120] x [17408, 5120]^T`
//      - `omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r4_t1` on `[1, 5120] x [17408, 5120]^T`

#include "affine_nax_cache.h"
#include "omlx_m5/artifact.h"
#include "omlx_m5/engine.h"
#include "omlx_m5/layer_schedule.h"
#include "omlx_m5/materialization.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/qwen_forward.h"
#include "w4a8_nax.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

using namespace omlx::m5;
using namespace std::chrono_literals;
using Json = nlohmann::json;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

void require(bool cond, std::string_view msg) {
  if (!cond) {
    throw std::runtime_error("M3-MIVFP4-TRISTATE FAIL: " + std::string(msg));
  }
}

struct TempDirGuard {
  std::filesystem::path path;
  ~TempDirGuard() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

std::uint16_t f32_to_bf16(float v) {
  const U32 bits = std::bit_cast<U32>(v);
  const U32 lsb = (bits >> 16U) & 1U;
  return static_cast<std::uint16_t>((bits + 0x7FFFU + lsb) >> 16U);
}

float bf16_to_f32(std::uint16_t b) {
  return std::bit_cast<float>(static_cast<U32>(b) << 16U);
}

U64 det_hash(U32 seed, U64 idx) {
  U64 x = (U64(seed) * 0x9E3779B97F4A7C15ULL) ^ (idx * 0xBF58476D1CE4E5B9ULL);
  x = (x ^ (x >> 30U)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31U);
}

float det_val(U32 seed, U64 idx, float amp = 0.04F) {
  const U64 x = det_hash(seed, idx);
  const float u =
      static_cast<float>(static_cast<std::int32_t>(x & 0xFFFFU) - 32768) /
      32768.0F;
  return u * amp;
}

std::string hex_crc32(U32 crc) {
  std::ostringstream out;
  out << std::hex << std::nouppercase << std::setfill('0') << std::setw(8)
      << crc;
  return out.str();
}

void append_u32(std::vector<std::byte> &out, U32 v) {
  for (int i = 0; i < 4; ++i) {
    out.push_back(static_cast<std::byte>((v >> (i * 8)) & 0xFFU));
  }
}

void append_u64(std::vector<std::byte> &out, U64 v) {
  for (int i = 0; i < 8; ++i) {
    out.push_back(static_cast<std::byte>((v >> (i * 8)) & 0xFFU));
  }
}

void write_binary_file(const std::filesystem::path &path,
                       std::span<const std::byte> bytes) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  require(out.good(), "failed to open file for write: " + path.string());
  out.write(reinterpret_cast<const char *>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  require(out.good(), "failed writing file: " + path.string());
}

void write_text_file(const std::filesystem::path &path, std::string_view text) {
  write_binary_file(
      path, std::as_bytes(std::span<const char>(text.data(), text.size())));
}

double cosine_similarity(std::span<const float> a, std::span<const float> b,
                         std::string_view label) {
  require(a.size() == b.size() && !a.empty(),
          std::string(label) + ": size mismatch");
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]),
            std::string(label) + ": non-finite logit");
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
  }
  const double denom = std::sqrt(na) * std::sqrt(nb);
  require(denom > 0.0, std::string(label) + ": zero vector");
  return dot / denom;
}

U32 pi64_col(U32 logical_off) {
  const U32 s = (logical_off >> 4U) & 3U;
  const U32 q = (logical_off >> 2U) & 3U;
  const U32 c = logical_off & 3U;
  return (q << 4U) | (s << 2U) | c;
}

enum class WeightEnc {
  DirectBf16,
  Mivfp4E2m1LaneV2,
  Mivfp4GaussLaneV2,
  OqQ8LaneV2,
  OqQ4LaneV2,
};

struct BuiltPlane {
  std::string kind;
  std::vector<std::byte> bytes;
};

struct BuiltObject {
  U32 id = 0;
  std::string name;
  std::string format;
  std::string layout;
  std::vector<U64> shape;
  std::optional<U64> padded_k;
  std::vector<BuiltPlane> planes;
  std::string binding_use;
  std::string activation_policy = "A16Only";
  std::string input_transform = "none";
};

class Mivfp4ArtifactBuilder {
public:
  U32 add_bf16(std::string name, std::vector<U64> shape, U32 seed,
               float base_bias = 0.0F, float amp = 0.04F,
               std::string binding_use = "") {
    U64 count = 1;
    for (U64 d : shape) {
      count *= d;
    }
    std::vector<std::uint16_t> bf(count);
    for (U64 i = 0; i < count; ++i) {
      bf[i] = f32_to_bf16(base_bias + det_val(seed, i, amp));
    }
    const auto raw = std::as_bytes(std::span<const std::uint16_t>(bf));
    BuiltObject obj{
        .id = static_cast<U32>(objects_.size()),
        .name = std::move(name),
        .format = "direct_bf16_v1",
        .layout = "contiguous_le_v1",
        .shape = std::move(shape),
        .planes = {{.kind = "data", .bytes = {raw.begin(), raw.end()}}},
        .binding_use = std::move(binding_use),
        .activation_policy = "A16Only",
    };
    objects_.push_back(std::move(obj));
    return objects_.back().id;
  }

  U32 add_linear_2d(std::string name, U32 n, U32 k, WeightEnc enc, U32 seed,
                    std::string use = "linear", float amp = 0.04F,
                    bool fwht64 = false) {
    if (enc == WeightEnc::DirectBf16) {
      return add_bf16(std::move(name), {n, k}, seed, 0.0F, amp, std::move(use));
    }
    const U32 id = static_cast<U32>(objects_.size());
    const U32 padded_k = ((k + 63U) / 64U) * 64U;
    const U32 bn = (n >= 65536U) ? 32U : 16U;
    const U32 padded_n = ((n + bn - 1U) / bn) * bn;
    const U32 groups64 = padded_k / 64U;

    BuiltObject obj{
        .id = id,
        .name = std::move(name),
        .shape = {n, k},
        .padded_k = padded_k,
        .binding_use = std::move(use),
        .activation_policy = "A16Only",
        .input_transform = fwht64 ? "fwht64" : "none",
    };

    if (enc == WeightEnc::Mivfp4E2m1LaneV2 ||
        enc == WeightEnc::Mivfp4GaussLaneV2) {
      const bool is_gauss = (enc == WeightEnc::Mivfp4GaussLaneV2);
      obj.format =
          is_gauss ? "mivfp4_gauss_g64_s16_v1" : "mivfp4_e2m1_g64_s16_v1";
      obj.layout = "mivfp4_nax_lane_g64_v2";
      const U32 u_max = is_gauss ? 7U : 10U;
      const float max_prod = is_gauss ? 126.0F : 120.0F;
      std::vector<std::byte> nax_codes(std::size_t(padded_n) * (padded_k / 2U),
                                       std::byte{0});
      std::vector<std::byte> nax_ms(std::size_t(groups64) * padded_n * 4U,
                                    std::byte{0});
      for (U32 r = 0; r < n; ++r) {
        const U32 tn = r / bn;
        const U32 rn = r % bn;
        for (U32 g = 0; g < groups64; ++g) {
          const float span =
              amp * (0.7F + 0.1F * float((r + g + seed) % 5U));
          const std::uint16_t sg_bf = f32_to_bf16(span / max_prod);
          U32 hi16 = 0U;
          for (U32 s = 0; s < 4U; ++s) {
            const U32 us =
                1U + (static_cast<U32>(
                          det_hash(seed + 7U, U64(r) * 1024ULL + g * 4ULL + s)) %
                      u_max);
            hi16 |= (us & 0xFU) << (s * 4U);
          }
          const U32 packed_ms = static_cast<U32>(sg_bf) | (hi16 << 16U);
          std::memcpy(nax_ms.data() + (std::size_t(g) * padded_n + r) * 4U,
                      &packed_ms, 4U);
          const std::size_t tile_idx = std::size_t(tn) * groups64 + g;
          for (U32 off = 0; off < 64U; ++off) {
            const U32 col = g * 64U + off;
            const U32 nib =
                (col < k)
                    ? (static_cast<U32>(
                           det_hash(seed, U64(r) * U64(padded_k) + col)) &
                       0xFU)
                    : 0U;
            const U32 p_off = pi64_col(off);
            const std::size_t cb_idx =
                tile_idx * (bn * 32U) + rn * 32U + (p_off >> 1U);
            const std::uint8_t cur =
                std::to_integer<std::uint8_t>(nax_codes[cb_idx]);
            nax_codes[cb_idx] = static_cast<std::byte>(
                cur | ((nib & 0xFU) << ((p_off & 1U) * 4U)));
          }
        }
      }
      obj.planes.push_back({"nax_codes", std::move(nax_codes)});
      obj.planes.push_back({"nax_ms", std::move(nax_ms)});
    } else {
      const U32 bits = (enc == WeightEnc::OqQ8LaneV2) ? 8U : 4U;
      const U32 max_q = (1U << bits) - 1U;
      obj.format = "oq_affine_q" + std::to_string(bits) + "_g64_bf16_v1";
      obj.layout = "oq_nax_lane_g64_v2";
      std::vector<std::byte> nax_codes(
          bits == 8U ? (std::size_t(padded_n) * padded_k)
                     : (std::size_t(padded_n) * (padded_k / 2U)),
          std::byte{0});
      std::vector<std::byte> nax_sb(std::size_t(groups64) * padded_n * 4U,
                                    std::byte{0});
      for (U32 r = 0; r < n; ++r) {
        const U32 tn = r / bn;
        const U32 rn = r % bn;
        for (U32 g = 0; g < groups64; ++g) {
          const float span =
              2.0F * amp * (0.6F + 0.1F * float((r + g + seed) % 5U));
          const std::uint16_t sc_bf = f32_to_bf16(span / float(max_q));
          const std::uint16_t bi_bf = f32_to_bf16(-0.5F * span);
          const U32 packed_sb =
              static_cast<U32>(sc_bf) | (static_cast<U32>(bi_bf) << 16U);
          std::memcpy(nax_sb.data() + (std::size_t(g) * padded_n + r) * 4U,
                      &packed_sb, 4U);
          const std::size_t tile_idx = std::size_t(tn) * groups64 + g;
          for (U32 off = 0; off < 64U; ++off) {
            const U32 col = g * 64U + off;
            const U32 q =
                (col < k)
                    ? (static_cast<U32>(
                           det_hash(seed, U64(r) * U64(padded_k) + col)) &
                       max_q)
                    : (max_q / 2U);
            const U32 p_off = pi64_col(off);
            if (bits == 8U) {
              nax_codes[tile_idx * (bn * 64U) + rn * 64U + p_off] =
                  static_cast<std::byte>(q);
            } else {
              const std::size_t cb_idx =
                  tile_idx * (bn * 32U) + rn * 32U + (p_off >> 1U);
              const std::uint8_t cur =
                  std::to_integer<std::uint8_t>(nax_codes[cb_idx]);
              nax_codes[cb_idx] = static_cast<std::byte>(
                  cur | ((q & 0xFU) << ((p_off & 1U) * 4U)));
            }
          }
        }
      }
      obj.planes.push_back({"nax_codes", std::move(nax_codes)});
      obj.planes.push_back({"nax_sb", std::move(nax_sb)});
    }

    objects_.push_back(std::move(obj));
    return id;
  }

  U32 add_moe_mivfp4_3d(std::string name, U32 num_experts, U32 n, U32 k,
                        bool is_gauss, U32 seed, bool fwht64 = false) {
    const U32 id = static_cast<U32>(objects_.size());
    const U32 padded_k = ((k + 63U) / 64U) * 64U;
    const U32 groups64 = padded_k / 64U;
    const U32 padded_n = ((n + 15U) / 16U) * 16U;
    const U32 tiles_n = padded_n / 16U;
    const std::size_t total_padded_rows = std::size_t(num_experts) * padded_n;
    const U32 u_max = is_gauss ? 7U : 10U;
    const float max_prod = is_gauss ? 126.0F : 120.0F;
    std::vector<std::byte> nax_codes(total_padded_rows * (padded_k / 2U),
                                     std::byte{0});
    std::vector<std::byte> nax_ms(total_padded_rows * groups64 * 4U,
                                  std::byte{0});
    for (U32 e = 0; e < num_experts; ++e) {
      for (U32 r = 0; r < n; ++r) {
        const std::size_t flat_r = std::size_t(e) * n + r;
        const U32 tile_n = r / 16U;
        const U32 rn = r % 16U;
        for (U32 g = 0; g < groups64; ++g) {
          const float span = 0.04F * (0.7F + 0.1F * float((flat_r + g + seed) % 5U));
          const std::uint16_t sg_bf = f32_to_bf16(span / max_prod);
          U32 hi16 = 0U;
          for (U32 s = 0; s < 4U; ++s) {
            const U32 us =
                1U + (static_cast<U32>(
                          det_hash(seed + 11U, flat_r * 256ULL + g * 4ULL + s)) %
                      u_max);
            hi16 |= (us & 0xFU) << (s * 4U);
          }
          const U32 packed_ms = static_cast<U32>(sg_bf) | (hi16 << 16U);
          const std::size_t ms_idx =
              (std::size_t(e) * groups64 + g) * padded_n + r;
          std::memcpy(nax_ms.data() + ms_idx * 4U, &packed_ms, 4U);
          const std::size_t tile_idx =
              (std::size_t(e) * tiles_n + tile_n) * groups64 + g;
          const std::size_t grp_base = tile_idx * 512U + rn * 32U;
          for (U32 off = 0; off < 64U; ++off) {
            const U32 col = g * 64U + off;
            const U32 nib =
                (col < k)
                    ? (static_cast<U32>(
                           det_hash(seed, flat_r * U64(padded_k) + col)) &
                       0xFU)
                    : 0U;
            const U32 p_off = pi64_col(off);
            const std::size_t cb_idx = grp_base + (p_off >> 1U);
            const std::uint8_t cur =
                std::to_integer<std::uint8_t>(nax_codes[cb_idx]);
            nax_codes[cb_idx] = static_cast<std::byte>(
                cur | ((nib & 0xFU) << ((p_off & 1U) * 4U)));
          }
        }
      }
    }
    BuiltObject obj{
        .id = id,
        .name = std::move(name),
        .format =
            is_gauss ? "mivfp4_gauss_g64_s16_v1" : "mivfp4_e2m1_g64_s16_v1",
        .layout = "mivfp4_expert_nax_lane_g64_v2",
        .shape = {num_experts, n, k},
        .padded_k = padded_k,
        .planes = {{"nax_codes", std::move(nax_codes)},
                   {"nax_ms", std::move(nax_ms)}},
        .binding_use = "moe",
        .activation_policy = "A16Only",
        .input_transform = fwht64 ? "fwht64" : "none",
    };
    objects_.push_back(std::move(obj));
    return id;
  }

  std::vector<std::byte> serialize(std::string_view source_profile,
                                   std::string_view source_repo,
                                   bool fwht64_flag = true) const {
    std::vector<std::byte> payload;
    const auto align_payload = [&](std::size_t align) {
      while ((payload.size() % align) != 0U) {
        payload.push_back(std::byte{0});
      }
    };
    Json j_objects = Json::array();
    Json j_bindings = Json::array();
    for (const auto &obj : objects_) {
      align_payload(256U);
      const U64 obj_offset = payload.size();
      Json j_planes = Json::array();
      for (std::size_t pi = 0; pi < obj.planes.size(); ++pi) {
        if (pi > 0U) {
          align_payload(256U);
        }
        const auto &pl = obj.planes[pi];
        const U64 p_off = payload.size();
        payload.insert(payload.end(), pl.bytes.begin(), pl.bytes.end());
        j_planes.push_back({
            {"alignment", 256},
            {"bytes", pl.bytes.size()},
            {"crc32", hex_crc32(artifact_crc32(pl.bytes))},
            {"kind", pl.kind},
            {"offset", p_off},
            {"sha256", artifact_sha256_hex(pl.bytes)},
        });
      }
      const U64 obj_bytes = payload.size() - obj_offset;
      const auto obj_sha = artifact_sha256_hex(
          std::span<const std::byte>(payload).subspan(obj_offset, obj_bytes));
      Json jo = {
          {"format", obj.format},
          {"id", obj.id},
          {"layout", obj.layout},
          {"name", obj.name},
          {"object_bytes", obj_bytes},
          {"object_offset", obj_offset},
          {"object_sha256", obj_sha},
          {"planes", std::move(j_planes)},
          {"shape", obj.shape},
          {"source_tensors", {obj.name}},
      };
      if (obj.padded_k.has_value()) {
        jo["padded_k"] = *obj.padded_k;
      }
      if (obj.input_transform != "none") {
        jo["input_transform"] = obj.input_transform;
      }
      j_objects.push_back(std::move(jo));

      if (!obj.format.starts_with("direct_") && !obj.binding_use.empty() &&
          obj.shape.size() >= 2U) {
        Json lead = Json::array();
        for (std::size_t i = 0; i + 2U < obj.shape.size(); ++i) {
          lead.push_back(obj.shape[i]);
        }
        j_bindings.push_back({
            {"activation_policy", obj.activation_policy},
            {"format", obj.format},
            {"in_features", obj.shape[obj.shape.size() - 1U]},
            {"leading_shape", std::move(lead)},
            {"name", obj.name},
            {"object_id", obj.id},
            {"out_features", obj.shape[obj.shape.size() - 2U]},
            {"use", obj.binding_use},
        });
      }
    }

    const U32 ver = 2U;
    const U32 flags =
        (fwht64_flag ? kArtifactFlagFwht64 : 0U) | kArtifactFlagNaxLaneV2;
    Json manifest = {
        {"bindings", std::move(j_bindings)},
        {"container_version", ver},
        {"model",
         {{"source_profile", source_profile},
          {"source_repo", source_repo},
          {"source_revision", "rev1"},
          {"spinquant_r1", true}}},
        {"objects", std::move(j_objects)},
        {"payload_bytes", payload.size()},
        {"schema", std::string(kArtifactSchemaV2)},
        {"views", Json::array()},
    };
    const std::string manifest_str = manifest.dump();
    const auto manifest_bytes = std::as_bytes(
        std::span<const char>(manifest_str.data(), manifest_str.size()));
    const U64 raw_end = 64ULL + manifest_bytes.size();
    const U64 payload_offset = (raw_end + 16383ULL) & ~16383ULL;
    const U32 manifest_crc = artifact_crc32(manifest_bytes);

    std::vector<std::byte> file;
    for (char c : kArtifactMagic) {
      file.push_back(static_cast<std::byte>(c));
    }
    append_u32(file, ver);
    append_u32(file, 64U);
    append_u64(file, 64ULL);
    append_u64(file, manifest_bytes.size());
    append_u64(file, payload_offset);
    append_u64(file, payload.size());
    append_u32(file, static_cast<U32>(objects_.size()));
    append_u32(file, manifest_crc);
    const U32 hdr_crc =
        artifact_crc32(std::span<const std::byte>(file.data(), 56U));
    append_u32(file, hdr_crc);
    append_u32(file, flags);
    file.insert(file.end(), manifest_bytes.begin(), manifest_bytes.end());
    file.resize(static_cast<std::size_t>(payload_offset), std::byte{0});
    file.insert(file.end(), payload.begin(), payload.end());
    return file;
  }

private:
  std::vector<BuiltObject> objects_;
};

struct BuiltModel {
  std::filesystem::path model_dir;
  std::filesystem::path artifact_path;
  QwenModelConfig config;
};

BuiltModel build_dense_model(const std::filesystem::path &dir, WeightEnc main_enc,
                             bool mixed_mivfp4e, bool all_fwht64) {
  std::filesystem::create_directories(dir);
  constexpr U32 kLayers = 2U;
  constexpr U32 h = 1024U;
  constexpr U32 f = 2048U;
  constexpr U32 v = 256U;
  constexpr U32 q_heads = 4U;
  constexpr U32 kv_heads = 2U;
  constexpr U32 hd = 256U;
  constexpr U32 q = q_heads * hd;
  constexpr U32 kv = kv_heads * hd;
  constexpr U32 gk_heads = 4U;
  constexpr U32 gv_heads = 8U;
  constexpr U32 gdn_kd = 128U;
  constexpr U32 gdn_vd = 128U;
  constexpr U32 gk = gk_heads * gdn_kd;
  constexpr U32 gv = gv_heads * gdn_vd;
  constexpr U32 conv = 2U * gk + gv;

  Json cfg = {
      {"model_type", "qwen3_5"},
      {"text_config",
       {{"model_type", "qwen3_5_text"},
        {"dtype", "bfloat16"},
        {"hidden_size", h},
        {"intermediate_size", f},
        {"vocab_size", v},
        {"num_hidden_layers", kLayers},
        {"num_attention_heads", q_heads},
        {"num_key_value_heads", kv_heads},
        {"head_dim", hd},
        {"max_position_embeddings", 8192},
        {"rms_norm_eps", 1e-6},
        {"rope_parameters",
         {{"rope_theta", 10000000.0},
          {"partial_rotary_factor", 0.25},
          {"mrope_interleaved", true}}},
        {"linear_num_key_heads", gk_heads},
        {"linear_num_value_heads", gv_heads},
        {"linear_key_head_dim", gdn_kd},
        {"linear_value_head_dim", gdn_vd},
        {"linear_conv_kernel_dim", 4},
        {"layer_types", {"linear_attention", "full_attention"}},
        {"tie_word_embeddings", false}}},
  };
  write_text_file(dir / "config.json", cfg.dump(2));

  const WeightEnc sens_enc =
      mixed_mivfp4e ? WeightEnc::OqQ8LaneV2 : main_enc;

  Mivfp4ArtifactBuilder b;
  if (main_enc == WeightEnc::OqQ4LaneV2) {
    b.add_bf16("model.embed_tokens.weight", {v, h}, 101U, 0.0F, 0.08F,
               "embedding");
  } else {
    b.add_linear_2d("model.embed_tokens.weight", v, h, main_enc, 101U,
                    "embedding", 0.08F, false);
  }
  b.add_bf16("model.norm.weight", {h}, 102U, 0.0F, 0.03F);
  b.add_linear_2d("lm_head.weight", v, h, sens_enc, 103U, "lm_head", 0.04F,
                  all_fwht64);

  for (U32 li = 0; li < kLayers; ++li) {
    const std::string p = "model.layers." + std::to_string(li);
    const U32 s = 1000U + li * 100U;
    b.add_bf16(p + ".input_layernorm.weight", {h}, s + 1U, 0.0F, 0.03F);
    if (li == 1U) {
      b.add_linear_2d(p + ".self_attn.q_proj.weight", 2U * q, h, main_enc,
                      s + 2U, "linear", 0.04F, all_fwht64);
      b.add_linear_2d(p + ".self_attn.k_proj.weight", kv, h, main_enc, s + 3U,
                      "linear", 0.04F, all_fwht64);
      b.add_linear_2d(p + ".self_attn.v_proj.weight", kv, h, sens_enc, s + 4U,
                      "linear", 0.04F, all_fwht64);
      b.add_bf16(p + ".self_attn.q_norm.weight", {hd}, s + 5U, 0.0F, 0.03F);
      b.add_bf16(p + ".self_attn.k_norm.weight", {hd}, s + 6U, 0.0F, 0.03F);
      b.add_linear_2d(p + ".self_attn.o_proj.weight", h, q, main_enc, s + 7U,
                      "linear", 0.04F, all_fwht64);
    } else {
      b.add_linear_2d(p + ".linear_attn.in_proj_qkv.weight", conv, h, main_enc,
                      s + 12U, "linear", 0.04F, all_fwht64);
      b.add_linear_2d(p + ".linear_attn.in_proj_z.weight", gv, h, main_enc,
                      s + 13U, "linear", 0.04F, all_fwht64);
      b.add_bf16(p + ".linear_attn.in_proj_a.weight", {gv_heads, h}, s + 14U,
                 0.0F, 0.04F, "linear");
      b.add_bf16(p + ".linear_attn.in_proj_b.weight", {gv_heads, h}, s + 15U,
                 0.0F, 0.04F, "linear");
      b.add_bf16(p + ".linear_attn.conv1d.weight", {conv, 1U, 4U}, s + 16U,
                 0.0F, 0.05F);
      b.add_bf16(p + ".linear_attn.A_log", {gv_heads}, s + 17U, 0.4F, 0.05F);
      b.add_bf16(p + ".linear_attn.dt_bias", {gv_heads}, s + 18U, -1.2F, 0.05F);
      b.add_bf16(p + ".linear_attn.norm.weight", {gdn_vd}, s + 19U, 1.0F,
                 0.03F);
      b.add_linear_2d(p + ".linear_attn.out_proj.weight", h, gv, main_enc,
                      s + 20U, "linear", 0.04F, all_fwht64);
    }
    b.add_bf16(p + ".post_attention_layernorm.weight", {h}, s + 30U, 0.0F,
               0.03F);
    b.add_linear_2d(p + ".mlp.gate_proj.weight", f, h, main_enc, s + 31U,
                    "linear", 0.04F, all_fwht64);
    b.add_linear_2d(p + ".mlp.up_proj.weight", f, h, main_enc, s + 32U,
                    "linear", 0.04F, all_fwht64);
    b.add_linear_2d(p + ".mlp.down_proj.weight", h, f, sens_enc, s + 33U,
                    "linear", 0.04F, all_fwht64);
  }

  const char *src_prof =
      (main_enc == WeightEnc::OqQ4LaneV2)
          ? "oq4_g64"
          : (mixed_mivfp4e ? "mivfp4e" : "mivfp4");
  const auto artifact_path = dir / "model.miv";
  write_binary_file(
      artifact_path,
      b.serialize(src_prof,
                  mixed_mivfp4e ? "test/qwen-dense-mivfp4e"
                                : "test/qwen-dense-mivfp4",
                  all_fwht64));
  return {
      .model_dir = dir,
      .artifact_path = artifact_path,
      .config = load_qwen_model_config(dir / "config.json"),
  };
}

BuiltModel build_moe_model(const std::filesystem::path &dir, bool is_gauss,
                           bool mixed_mivfp4e, bool all_fwht64,
                           U32 shared_f = 256U) {
  std::filesystem::create_directories(dir);
  constexpr U32 kLayers = 2U;
  constexpr U32 h = 512U;
  constexpr U32 f = 256U;
  constexpr U32 num_experts = 256U;
  constexpr U32 top_k = 8U;
  constexpr U32 v = 256U;
  constexpr U32 q_heads = 2U;
  constexpr U32 kv_heads = 1U;
  constexpr U32 hd = 256U;
  constexpr U32 q = q_heads * hd;
  constexpr U32 kv = kv_heads * hd;
  constexpr U32 gk_heads = 2U;
  constexpr U32 gv_heads = 4U;
  constexpr U32 gdn_kd = 128U;
  constexpr U32 gdn_vd = 128U;
  constexpr U32 gk = gk_heads * gdn_kd;
  constexpr U32 gv = gv_heads * gdn_vd;
  constexpr U32 conv = 2U * gk + gv;

  Json cfg = {
      {"model_type", "qwen3_5_moe"},
      {"text_config",
       {{"model_type", "qwen3_5_moe_text"},
        {"dtype", "bfloat16"},
        {"hidden_size", h},
        {"moe_intermediate_size", f},
        {"shared_expert_intermediate_size", shared_f},
        {"num_experts", num_experts},
        {"num_experts_per_tok", top_k},
        {"vocab_size", v},
        {"num_hidden_layers", kLayers},
        {"num_attention_heads", q_heads},
        {"num_key_value_heads", kv_heads},
        {"head_dim", hd},
        {"max_position_embeddings", 8192},
        {"rms_norm_eps", 1e-6},
        {"rope_parameters",
         {{"rope_theta", 10000000.0},
          {"partial_rotary_factor", 0.25},
          {"mrope_interleaved", true}}},
        {"linear_num_key_heads", gk_heads},
        {"linear_num_value_heads", gv_heads},
        {"linear_key_head_dim", gdn_kd},
        {"linear_value_head_dim", gdn_vd},
        {"linear_conv_kernel_dim", 4},
        {"layer_types", {"linear_attention", "full_attention"}},
        {"tie_word_embeddings", false}}},
  };
  write_text_file(dir / "config.json", cfg.dump(2));

  const WeightEnc main_enc = is_gauss ? WeightEnc::Mivfp4GaussLaneV2
                                      : WeightEnc::Mivfp4E2m1LaneV2;
  const WeightEnc shared_enc =
      mixed_mivfp4e ? WeightEnc::OqQ8LaneV2 : main_enc;

  Mivfp4ArtifactBuilder b;
  b.add_linear_2d("model.embed_tokens.weight", v, h, main_enc, 501U,
                  "embedding", 0.08F, false);
  b.add_bf16("model.norm.weight", {h}, 502U, 0.0F, 0.03F);
  b.add_linear_2d("lm_head.weight", v, h, shared_enc, 503U, "lm_head", 0.04F,
                  all_fwht64);

  for (U32 li = 0; li < kLayers; ++li) {
    const std::string p = "model.layers." + std::to_string(li);
    const U32 s = 2000U + li * 100U;
    b.add_bf16(p + ".input_layernorm.weight", {h}, s + 1U, 0.0F, 0.03F);
    if (li == 1U) {
      b.add_linear_2d(p + ".self_attn.q_proj.weight", 2U * q, h, main_enc,
                      s + 2U, "linear", 0.04F, all_fwht64);
      b.add_linear_2d(p + ".self_attn.k_proj.weight", kv, h, main_enc, s + 3U,
                      "linear", 0.04F, all_fwht64);
      b.add_linear_2d(p + ".self_attn.v_proj.weight", kv, h, shared_enc, s + 4U,
                      "linear", 0.04F, all_fwht64);
      b.add_bf16(p + ".self_attn.q_norm.weight", {hd}, s + 5U, 0.0F, 0.03F);
      b.add_bf16(p + ".self_attn.k_norm.weight", {hd}, s + 6U, 0.0F, 0.03F);
      b.add_linear_2d(p + ".self_attn.o_proj.weight", h, q, main_enc, s + 7U,
                      "linear", 0.04F, all_fwht64);
    } else {
      b.add_linear_2d(p + ".linear_attn.in_proj_qkv.weight", conv, h, main_enc,
                      s + 12U, "linear", 0.04F, all_fwht64);
      b.add_linear_2d(p + ".linear_attn.in_proj_z.weight", gv, h, main_enc,
                      s + 13U, "linear", 0.04F, all_fwht64);
      b.add_bf16(p + ".linear_attn.in_proj_a.weight", {gv_heads, h}, s + 14U,
                 0.0F, 0.04F, "linear");
      b.add_bf16(p + ".linear_attn.in_proj_b.weight", {gv_heads, h}, s + 15U,
                 0.0F, 0.04F, "linear");
      b.add_bf16(p + ".linear_attn.conv1d.weight", {conv, 1U, 4U}, s + 16U,
                 0.0F, 0.05F);
      b.add_bf16(p + ".linear_attn.A_log", {gv_heads}, s + 17U, 0.4F, 0.05F);
      b.add_bf16(p + ".linear_attn.dt_bias", {gv_heads}, s + 18U, -1.2F, 0.05F);
      b.add_bf16(p + ".linear_attn.norm.weight", {gdn_vd}, s + 19U, 1.0F,
                 0.03F);
      b.add_linear_2d(p + ".linear_attn.out_proj.weight", h, gv, main_enc,
                      s + 20U, "linear", 0.04F, all_fwht64);
    }
    b.add_bf16(p + ".post_attention_layernorm.weight", {h}, s + 30U, 0.0F,
               0.03F);
    b.add_bf16(p + ".mlp.gate.weight", {num_experts, h}, s + 31U, 0.0F, 0.04F,
               "linear");
    b.add_moe_mivfp4_3d(p + ".mlp.switch_mlp.gate_proj.weight", num_experts, f,
                        h, is_gauss, s + 32U, all_fwht64);
    b.add_moe_mivfp4_3d(p + ".mlp.switch_mlp.up_proj.weight", num_experts, f, h,
                        is_gauss, s + 33U, all_fwht64);
    b.add_moe_mivfp4_3d(p + ".mlp.switch_mlp.down_proj.weight", num_experts, h,
                        f, is_gauss, s + 34U, all_fwht64);
    b.add_bf16(p + ".mlp.shared_expert_gate.weight", {1U, h}, s + 35U, 0.0F,
               0.04F, "linear");
    b.add_linear_2d(p + ".mlp.shared_expert.gate_proj.weight", shared_f, h,
                    shared_enc, s + 36U, "linear", 0.04F, all_fwht64);
    b.add_linear_2d(p + ".mlp.shared_expert.up_proj.weight", shared_f, h,
                    shared_enc, s + 37U, "linear", 0.04F, all_fwht64);
    b.add_linear_2d(p + ".mlp.shared_expert.down_proj.weight", h, shared_f,
                    shared_enc, s + 38U, "linear", 0.04F, all_fwht64);
  }

  const auto artifact_path = dir / "model.miv";
  write_binary_file(
      artifact_path,
      b.serialize(mixed_mivfp4e ? "mivfp4e_moe" : "mivfp4_moe",
                  mixed_mivfp4e ? "test/qwen-moe-mivfp4e"
                                : "test/qwen-moe-mivfp4",
                  all_fwht64));
  return {
      .model_dir = dir,
      .artifact_path = artifact_path,
      .config = load_qwen_model_config(dir / "config.json"),
  };
}

void verify_model_tristate_and_zero_ulp(const MetalContext &ctx,
                                        const std::filesystem::path &lib_dir,
                                        const BuiltModel &bm,
                                        std::string_view label) {
  ArtifactModel artifact = ArtifactModel::open(bm.artifact_path, true);
  auto mat_plan = plan_model_materialization(artifact, ctx);
  MaterializedModel weights =
      materialize_model(artifact, std::move(mat_plan), ctx);
  QwenLayerCatalog catalog =
      build_qwen_layer_catalog(artifact, bm.config, 256U, 64U);

  const GpuSamplingOptions greedy{
      .temperature = 0.0F,
      .top_k = 1U,
      .top_p = 1.0F,
      .contract = SamplingContract::PositionCoupledV1,
  };
  const U32 vocab = U32(bm.config.vocab_size);
  auto read_last_f32 = [&](const QwenForward &fwd) {
    const auto raw = fwd.read_last_logits_bf16();
    require(raw.size() == std::size_t(vocab) * 2U,
            std::string(label) + ": unexpected last_logits_bf16 byte count");
    std::vector<float> out(vocab);
    for (U32 c = 0; c < vocab; ++c) {
      std::uint16_t b = 0;
      std::memcpy(&b, raw.data() + c * 2U, 2U);
      out[c] = bf16_to_f32(b);
    }
    return out;
  };

  std::vector<U32> prompt64(64U);
  for (U32 i = 0; i < 64U; ++i) {
    prompt64[i] = (i * 7U + 3U) % vocab;
  }

  // 1) Link 1 (T=1 SIMD QMV / moe9_mivfp4) vs Link 2 (T=8 W4A16 NAX) & 0-ULP Verify!
  {
    QwenForward fwd_qmv(
        ctx, weights, catalog, bm.config, 256U, lib_dir, {}, false,
        /*speculative=*/false, std::nullopt, false, false, std::nullopt,
        LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1,
        /*inspect_tensors_workspace=*/false);
    QwenForward fwd_spec_t1(
        ctx, weights, catalog, bm.config, 256U, lib_dir, {}, false,
        /*speculative=*/true, std::nullopt, false, false, std::nullopt,
        LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1,
        /*inspect_tensors_workspace=*/true);
    QwenForward fwd_spec_verify8(
        ctx, weights, catalog, bm.config, 256U, lib_dir, {}, false,
        /*speculative=*/true, std::nullopt, false, false, std::nullopt,
        LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1,
        /*inspect_tensors_workspace=*/true);

    std::vector<U32> seq8(prompt64.begin(), prompt64.begin() + 8);
    for (U32 i = 0; i < 8U; ++i) {
      const std::array<U32, 1> tok{seq8[i]};
      (void)fwd_qmv.run(tok, greedy);
    }
    const auto logits_qmv = read_last_f32(fwd_qmv);

    // Feed 1 prefix token + 8 draft tokens: step-by-step T=1 vs single T=8 verify!
    {
      const std::array<U32, 1> p0{seq8[0]};
      (void)fwd_spec_t1.run(p0, greedy);
      (void)fwd_spec_verify8.run(p0, greedy);
    }
    std::vector<U32> draft8(prompt64.begin() + 1, prompt64.begin() + 9);
    std::vector<std::vector<float>> t1_rows;
    for (U32 i = 0; i < 8U; ++i) {
      const std::array<U32, 1> dt{draft8[i]};
      (void)fwd_spec_t1.run(dt, greedy);
      if (i + 1U == 7U) {
        // Row index 6 corresponds to position 7 (8th token overall = seq8[7])
        const auto row_qmv_cmp = read_last_f32(fwd_spec_t1);
        const double cos_qmv =
            cosine_similarity(logits_qmv, row_qmv_cmp, std::string(label) + ".t1_qmv_vs_nax");
        require(cos_qmv > 0.9998,
                std::string(label) + ": T=1 SIMD QMV vs W4A16 NAX cosine too low: " +
                    std::to_string(cos_qmv));
      }
      t1_rows.push_back(read_last_f32(fwd_spec_t1));
    }

    (void)fwd_spec_verify8.verify(draft8, greedy);
    const auto verify_flat = fwd_spec_verify8.read_logits(8U);
    fwd_spec_verify8.abort_verify();
    U64 exact_bits = 0;
    U64 total_bits = U64(8U) * vocab;
    U32 max_ulp = 0;
    for (U32 r = 0; r < 8U; ++r) {
      for (U32 c = 0; c < vocab; ++c) {
        const std::uint16_t b_t1 = f32_to_bf16(t1_rows[r][c]);
        const std::uint16_t b_v8 = f32_to_bf16(verify_flat[std::size_t(r) * vocab + c]);
        if (b_t1 == b_v8) {
          ++exact_bits;
        } else {
          const U32 diff = (b_t1 > b_v8) ? (b_t1 - b_v8) : (b_v8 - b_t1);
          max_ulp = std::max(max_ulp, diff);
        }
      }
    }
    require(exact_bits == total_bits && max_ulp == 0U,
            std::string(label) + ": 0-ULP T=1 vs T=8 verify parity violated! exact=" +
                std::to_string(exact_bits) + "/" + std::to_string(total_bits) +
                " max_ulp=" + std::to_string(max_ulp));

    // Also exercise B=2 packed batch (`_m2` QMV / `moe9_mivfp4_*_bt` B=2)!
    QwenForward slot0(
        ctx, weights, catalog, bm.config, 256U, lib_dir, {}, false,
        /*speculative=*/false, std::nullopt, false, /*enable_batch=*/true,
        std::nullopt, LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1);
    QwenForward slot1(
        ctx, weights, catalog, bm.config, 256U, lib_dir, {}, false,
        /*speculative=*/false, std::nullopt, false, /*enable_batch=*/true,
        std::nullopt, LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1,
        false, "bf16", &slot0);
    for (U32 step = 0; step < 3U; ++step) {
      const std::array<U32, 1> t0{prompt64[step]};
      const std::array<U32, 1> t1{prompt64[step + 8U]};
      const std::array<PackedSlotSlice, 2> slices{{
          {.slot_program = &slot0, .slot_index = 0U, .tokens = t0, .sampling = greedy},
          {.slot_program = &slot1, .slot_index = 1U, .tokens = t1, .sampling = greedy},
      }};
      const auto res = slot0.run_packed_batch_and_sample(slices);
      require(res.slot_results.size() == 2U &&
                  res.slot_results[0].token < vocab &&
                  res.slot_results[1].token < vocab,
              std::string(label) + ": B=2 _m2 packed batch decode failed");
    }
  }

  // 2) Link 3: T=64 W4A8 INT8xINT8 NAX (via PrefillLinearMode::Auto) vs Exact W4A16!
  {
    QwenPrefillOptions opts_bf16{.linear_mode = PrefillLinearMode::BFloat16};
    QwenPrefillOptions opts_auto{.linear_mode = PrefillLinearMode::Auto};
    QwenForward fwd_bf16(
        ctx, weights, catalog, bm.config, 256U, lib_dir, {}, false, false,
        std::nullopt, false, false, std::nullopt,
        LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1,
        false, "bf16", nullptr, true, 0U, nullptr, nullptr, opts_bf16);
    QwenForward fwd_auto_w4a8(
        ctx, weights, catalog, bm.config, 256U, lib_dir, {}, false, false,
        std::nullopt, false, false, std::nullopt,
        LinearNumericPolicy::RowExactPortableV1,
        SamplingContract::PositionCoupledV1, AttentionNumericPolicy::RowExactV1,
        false, "bf16", nullptr, true, 0U, nullptr, nullptr, opts_auto);

    const auto r_bf16 = fwd_bf16.run(prompt64, greedy);
    const auto r_w4a8 = fwd_auto_w4a8.run(prompt64, greedy);
    require(r_bf16.prefill_delta.prefill_w4a8_tokens == 0U,
            std::string(label) + ": BF16 prefill unexpectedly recorded prefill_w4a8_tokens");
    require(r_w4a8.prefill_delta.prefill_w4a8_tokens == 64U,
            std::string(label) + ": Auto mode on MIVFP4 did not activate W4A8 prefill");

    const auto logits_bf16 = read_last_f32(fwd_bf16);
    const auto logits_w4a8 = read_last_f32(fwd_auto_w4a8);
    const double cos_w4a8 =
        cosine_similarity(logits_bf16, logits_w4a8, std::string(label) + ".w4a8_vs_w4a16");
    std::cout << "[m3] " << label << ": 0-ULP T1==T8 PASS | B=2 _m2 PASS | "
              << "T=64 Auto->W4A8 cos=" << std::fixed << std::setprecision(6)
              << cos_w4a8 << "\n";
    require(cos_w4a8 > 0.998,
            std::string(label) + ": W4A8 vs W4A16 cosine below 0.998: " +
                std::to_string(cos_w4a8));
  }
}

void test_engine_auto_linear_mode_and_lora_merge(
    const std::filesystem::path &tmp_root,
    const std::filesystem::path &lib_dir) {
  // 1) Pure mivfp4 -> model_quant_format="mivfp4", effective="w4a8"
  const auto m_pure = build_dense_model(
      tmp_root / "eng_pure", WeightEnc::Mivfp4GaussLaneV2, false, true);
  {
    LoadOptions lo;
    lo.model_dir = m_pure.model_dir.string();
    lo.max_context = 1024;
    lo.max_concurrency = 1;
    lo.prefill_linear_mode = PrefillLinearMode::Auto;
    lo.path_overrides["kernel_directory"] = lib_dir.string();
    auto eng = Engine::create(lo);
    const auto st0 = eng->stats();
    require(st0.model_quant_format == "mivfp4",
            "expected model_quant_format=mivfp4, got " + st0.model_quant_format);
    require(st0.prefill_linear_mode == "auto" &&
                st0.prefill_linear_mode_effective == "w4a8",
            "expected auto->w4a8 on mivfp4, got " + st0.prefill_linear_mode_effective);
    SubmitRequest req;
    req.prompt_tokens.resize(64, 1);
    req.max_new_tokens = 2;
    (void)eng->submit(std::move(req));
    bool finished = false;
    for (int i = 0; i < 200 && !finished; ++i) {
      for (const auto &ev : eng->poll_events(25ms)) {
        if (ev.kind == EventKind::finished) {
          finished = true;
        }
      }
    }
    require(finished, "mivfp4 Engine request timed out");
    const auto st1 = eng->stats();
    require(st1.prefill_w4a8_tokens >= 64U, "expected prefill_w4a8_tokens >= 64");
    eng->shutdown();
  }

  // 2) Mixed mivfp4e -> model_quant_format="mivfp4e", effective="w4a8"
  const auto m_mix = build_dense_model(
      tmp_root / "eng_mix", WeightEnc::Mivfp4GaussLaneV2, true, true);
  {
    LoadOptions lo;
    lo.model_dir = m_mix.model_dir.string();
    lo.max_context = 1024;
    lo.max_concurrency = 1;
    lo.prefill_linear_mode = PrefillLinearMode::Auto;
    lo.path_overrides["kernel_directory"] = lib_dir.string();
    auto eng = Engine::create(lo);
    const auto st = eng->stats();
    require(st.model_quant_format == "mivfp4e" &&
                st.prefill_linear_mode_effective == "w4a8",
            "expected mivfp4e auto->w4a8, got fmt=" + st.model_quant_format +
                " eff=" + st.prefill_linear_mode_effective);
    eng->shutdown();
  }

  // 3) oQ4e -> model_quant_format="oq_affine", effective="bf16"
  const auto m_oq = build_dense_model(
      tmp_root / "eng_oq4", WeightEnc::OqQ4LaneV2, false, false);
  {
    LoadOptions lo;
    lo.model_dir = m_oq.model_dir.string();
    lo.max_context = 1024;
    lo.max_concurrency = 1;
    lo.prefill_linear_mode = PrefillLinearMode::Auto;
    lo.path_overrides["kernel_directory"] = lib_dir.string();
    auto eng = Engine::create(lo);
    const auto st = eng->stats();
    require(st.model_quant_format == "oq_affine" &&
                st.prefill_linear_mode_effective == "bf16",
            "expected oq_affine auto->bf16, got fmt=" + st.model_quant_format +
                " eff=" + st.prefill_linear_mode_effective);
    eng->shutdown();
  }
  // 4) PEFT LoRA merge (`base_kind == 7` mivfp4_gauss -> q8_lane_v2) vs bypass
  {
    const auto lora_dir = tmp_root / "peft_lora";
    std::filesystem::create_directories(lora_dir);
    write_text_file(
        lora_dir / "adapter_config.json",
        Json{{"peft_type", "LORA"},
             {"r", 8},
             {"lora_alpha", 16.0},
             {"target_modules", {"q_proj", "down_proj"}}}
            .dump(2));
    // Build minimal safetensors with BF16 lora_A [8, 1024] & lora_B [2048, 8]
    const std::string tA =
        "base_model.model.model.layers.1.self_attn.q_proj.lora_A.weight";
    const std::string tB =
        "base_model.model.model.layers.1.self_attn.q_proj.lora_B.weight";
    std::vector<std::uint16_t> a_bf(8U * 1024U), b_bf(2048U * 8U);
    for (std::size_t i = 0; i < a_bf.size(); ++i)
      a_bf[i] = f32_to_bf16(det_val(777U, i, 0.02F));
    for (std::size_t i = 0; i < b_bf.size(); ++i)
      b_bf[i] = f32_to_bf16(det_val(888U, i, 0.02F));
    const std::size_t a_bytes = a_bf.size() * 2U;
    const std::size_t b_bytes = b_bf.size() * 2U;
    const std::string st_hdr =
        Json{{tA,
              {{"dtype", "BF16"},
               {"shape", {8, 1024}},
               {"data_offsets", {0, a_bytes}}}},
             {tB,
              {{"dtype", "BF16"},
               {"shape", {2048, 8}},
               {"data_offsets", {a_bytes, a_bytes + b_bytes}}}}}
            .dump();
    std::vector<std::byte> st_file;
    append_u64(st_file, st_hdr.size());
    const auto hdr_sp = std::as_bytes(std::span(st_hdr));
    st_file.insert(st_file.end(), hdr_sp.begin(), hdr_sp.end());
    const auto a_sp = std::as_bytes(std::span(a_bf));
    const auto b_sp = std::as_bytes(std::span(b_bf));
    st_file.insert(st_file.end(), a_sp.begin(), a_sp.end());
    st_file.insert(st_file.end(), b_sp.begin(), b_sp.end());
    write_binary_file(lora_dir / "adapter_model.safetensors", st_file);

    for (const char *mode : {"merge", "bypass"}) {
      LoadOptions lo;
      lo.model_dir = m_pure.model_dir.string();
      lo.max_context = 1024;
      lo.max_concurrency = 1;
      lo.prefill_linear_mode = PrefillLinearMode::Auto;
      lo.lora_adapter = lora_dir.string();
      lo.lora_mode = mode;
      lo.path_overrides["kernel_directory"] = lib_dir.string();
      auto eng = Engine::create(lo);
      const auto st = eng->stats();
      require(!st.lora_adapter.empty() && st.lora_adapted_layers >= 1U,
              std::string("expected LoRA active in mode=") + mode);
      SubmitRequest req;
      req.prompt_tokens = {1, 2, 3, 4, 5, 6, 7, 8};
      req.max_new_tokens = 2;
      (void)eng->submit(std::move(req));
      bool done = false;
      for (int i = 0; i < 200 && !done; ++i) {
        for (const auto &ev : eng->poll_events(25ms)) {
          if (ev.kind == EventKind::finished)
            done = true;
        }
      }
      require(done, std::string("LoRA request timed out in mode=") + mode);
      eng->shutdown();
    }
  }
  std::cout << "[m3] PASS: Engine PrefillLinearMode::Auto routing + LoRA "
               "(merge/bypass on mivfp4)\n";
}

void run_m5_ultra_microbenchmarks(const MetalContext &ctx,
                                  const std::filesystem::path &lib_dir) {
  using namespace detail::forward;
  const auto &caps = ctx.capabilities();
  const bool has_hw_nax = caps.metal4_nax_runtime;
  const U32 M = has_hw_nax ? 2048U : 256U;
  const U32 N = 17408U;
  const U32 K = 5120U;
  const U32 w4a8_N = has_hw_nax ? N : 2048U;
  const U32 w4a8_K = has_hw_nax ? K : 1024U;
  const U32 groups = K / 64U;
  const U32 w4a8_groups = w4a8_K / 64U;
  constexpr U32 bn = 16U;

  auto qa_buf = ctx.make_private_buffer(U64(M) * w4a8_K);
  auto sa_buf = ctx.make_private_buffer(U64(w4a8_groups) * M * 4ULL);
  auto ra_buf = ctx.make_private_buffer(U64(w4a8_groups) * M * 4ULL);
  auto codes_buf = ctx.make_private_buffer(U64(N) * (K / 2U));
  auto ms_buf = ctx.make_private_buffer(U64(groups) * N * 4ULL);
  auto y_buf = ctx.make_private_buffer(U64(M) * N * 2ULL);
  auto x1_buf = ctx.make_private_buffer(U64(K) * 2ULL);
  auto zero_buf = ctx.make_private_buffer(256ULL);

  // 1) W4A8 INT8xINT8 NAX GEMM & SwiGLU-FWHT64-A8 side-by-side ([2048, 5120] x [17408, 5120]^T on Apple10 NAX)
  {
    const U32 kBurst = has_hw_nax ? 16U : 1U;
    const int kWarmups = has_hw_nax ? 3 : 1;
    const int kSamples = has_hw_nax ? 7 : 3;
    auto codes2_buf = ctx.make_private_buffer(U64(w4a8_N) * (w4a8_K / 2U));
    auto ms2_buf = ctx.make_private_buffer(U64(w4a8_groups) * w4a8_N * 4ULL);
    std::vector<std::byte> mx_sc_init(U64(w4a8_N) * (w4a8_K / 32U), std::byte{127});
    auto mx_scales_buf = ctx.upload(mx_sc_init);
    auto mx_scales2_buf = ctx.upload(mx_sc_init);
    auto qa_out_buf = ctx.make_private_buffer(U64(M) * w4a8_N);
    auto sa_out_buf = ctx.make_private_buffer(U64(w4a8_N / 64U) * M * 4ULL);
    auto ra_out_buf = ctx.make_private_buffer(U64(w4a8_N / 64U) * M * 4ULL);

    auto run_w4a8_lin_case = [&](U32 bits_val, const char *tag) -> double {
      Encoder enc(ctx, lib_dir, M, std::string("m3.bench.w4a8.") + tag);
      enc.begin_stage("bench_w4a8");
      const TiledAffineWeight tw{
          Ref{&codes_buf, 0, U64(w4a8_N) * (w4a8_K / 2U)},
          Ref{&zero_buf, 0, zero_buf.size()},
          Ref{&ms_buf, 0, U64(w4a8_groups) * w4a8_N * 4ULL},
          w4a8_N,
          w4a8_K,
          bn,
          w4a8_N,
          8U,
          bits_val,
          64U,
          Ref{&ms_buf, 0, U64(w4a8_groups) * w4a8_N * 4ULL},
          Ref{&zero_buf, 0, zero_buf.size()},
      };
      for (U32 b = 0; b < kBurst; ++b) {
        linear_affine_w4a8_nax(
            enc, tw, Ref{&qa_buf, 0, qa_buf.size()},
            Ref{&sa_buf, 0, sa_buf.size()}, Ref{&ra_buf, 0, ra_buf.size()},
            Ref{&y_buf, 0, U64(M) * w4a8_N * 2ULL}, M);
      }
      auto prof = enc.finish();
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
      for (int w = 0; w < kWarmups; ++w) (void)ctx.execute_batch(calls);
      std::vector<double> samples_ms;
      for (int s = 0; s < kSamples; ++s) {
        const auto sub = ctx.execute_batch(calls);
        const double total_ms =
            (sub.timing.gpu_ms > 0.0) ? sub.timing.gpu_ms : sub.timing.wall_ms;
        samples_ms.push_back(total_ms / double(kBurst));
      }
      std::sort(samples_ms.begin(), samples_ms.end());
      const double med_ms = samples_ms[samples_ms.size() / 2U];
      const double flops = 2.0 * double(M) * double(w4a8_N) * double(w4a8_K);
      const double tflops = (flops / (med_ms * 1e-3)) * 1e-12;
      std::cout << "[m3-bench] " << tag << " W4A8 Lin "
                << (has_hw_nax ? "NAX" : "portable") << " [" << M << ","
                << w4a8_K << "]x[" << w4a8_N << "," << w4a8_K << "]^T: "
                << std::fixed << std::setprecision(3) << med_ms << " ms -> "
                << std::setprecision(2) << tflops << " TFLOPS\n";
      return tflops;
    };

    auto run_w4a8_mxfp4_lin = [&]() -> double {
      Encoder enc(ctx, lib_dir, M, "m3.bench.w4a8.mxfp4");
      enc.begin_stage("bench_w4a8");
      const TiledMxfp4Weight mw{
          Ref{&codes_buf, 0, U64(w4a8_N) * (w4a8_K / 2U)},
          Ref{&mx_scales_buf, 0, mx_scales_buf.size()},
          w4a8_N,
          w4a8_K,
          bn,
          w4a8_N,
          1U,
      };
      for (U32 b = 0; b < kBurst; ++b) {
        linear_mxfp4_w4a8_nax(
            enc, mw, Ref{&qa_buf, 0, qa_buf.size()},
            Ref{&sa_buf, 0, sa_buf.size()},
            Ref{&y_buf, 0, U64(M) * w4a8_N * 2ULL}, M);
      }
      auto prof = enc.finish();
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
      for (int w = 0; w < kWarmups; ++w) (void)ctx.execute_batch(calls);
      std::vector<double> samples_ms;
      for (int s = 0; s < kSamples; ++s) {
        const auto sub = ctx.execute_batch(calls);
        const double total_ms =
            (sub.timing.gpu_ms > 0.0) ? sub.timing.gpu_ms : sub.timing.wall_ms;
        samples_ms.push_back(total_ms / double(kBurst));
      }
      std::sort(samples_ms.begin(), samples_ms.end());
      const double med_ms = samples_ms[samples_ms.size() / 2U];
      const double flops = 2.0 * double(M) * double(w4a8_N) * double(w4a8_K);
      const double tflops = (flops / (med_ms * 1e-3)) * 1e-12;
      std::cout << "[m3-bench] mxfp4        W4A8 Lin "
                << (has_hw_nax ? "NAX" : "portable") << " [" << M << ","
                << w4a8_K << "]x[" << w4a8_N << "," << w4a8_K << "]^T: "
                << std::fixed << std::setprecision(3) << med_ms << " ms -> "
                << std::setprecision(2) << tflops << " TFLOPS\n";
      return tflops;
    };

    auto run_w4a8_swi_case = [&](U32 bits_val, const char *tag) -> double {
      Encoder enc(ctx, lib_dir, M, std::string("m3.bench.w4a8.swi.") + tag);
      enc.begin_stage("bench_w4a8_swi");
      const TiledAffineWeight twg{
          Ref{&codes_buf, 0, U64(w4a8_N) * (w4a8_K / 2U)},
          Ref{&zero_buf, 0, zero_buf.size()},
          Ref{&ms_buf, 0, U64(w4a8_groups) * w4a8_N * 4ULL},
          w4a8_N, w4a8_K, bn, w4a8_N, 8U, bits_val, 64U,
          Ref{&ms_buf, 0, U64(w4a8_groups) * w4a8_N * 4ULL},
          Ref{&zero_buf, 0, zero_buf.size()},
      };
      const TiledAffineWeight twu{
          Ref{&codes2_buf, 0, U64(w4a8_N) * (w4a8_K / 2U)},
          Ref{&zero_buf, 0, zero_buf.size()},
          Ref{&ms2_buf, 0, U64(w4a8_groups) * w4a8_N * 4ULL},
          w4a8_N, w4a8_K, bn, w4a8_N, 8U, bits_val, 64U,
          Ref{&ms2_buf, 0, U64(w4a8_groups) * w4a8_N * 4ULL},
          Ref{&zero_buf, 0, zero_buf.size()},
      };
      for (U32 b = 0; b < (has_hw_nax ? 8U : 1U); ++b) {
        linear_affine_w4a8_nax_swiglu_fwht64_a8(
            enc, twg, twu, Ref{&qa_buf, 0, qa_buf.size()},
            Ref{&sa_buf, 0, sa_buf.size()}, Ref{&ra_buf, 0, ra_buf.size()},
            Ref{&qa_out_buf, 0, qa_out_buf.size()},
            Ref{&sa_out_buf, 0, sa_out_buf.size()},
            Ref{&ra_out_buf, 0, ra_out_buf.size()},
            Ref{&y_buf, 0, U64(M) * w4a8_N * 2ULL}, false, M);
      }
      auto prof = enc.finish();
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
      for (int w = 0; w < kWarmups; ++w) (void)ctx.execute_batch(calls);
      std::vector<double> samples_ms;
      const U32 b_cnt = has_hw_nax ? 8U : 1U;
      for (int s = 0; s < kSamples; ++s) {
        const auto sub = ctx.execute_batch(calls);
        const double total_ms =
            (sub.timing.gpu_ms > 0.0) ? sub.timing.gpu_ms : sub.timing.wall_ms;
        samples_ms.push_back(total_ms / double(b_cnt));
      }
      std::sort(samples_ms.begin(), samples_ms.end());
      const double med_ms = samples_ms[samples_ms.size() / 2U];
      const double flops = 4.0 * double(M) * double(w4a8_N) * double(w4a8_K);
      const double tflops = (flops / (med_ms * 1e-3)) * 1e-12;
      std::cout << "[m3-bench] " << tag << " W4A8 Swi "
                << (has_hw_nax ? "NAX" : "portable") << " [" << M << ","
                << w4a8_K << "]x2*[" << w4a8_N << "," << w4a8_K << "]^T: "
                << std::fixed << std::setprecision(3) << med_ms << " ms -> "
                << std::setprecision(2) << tflops << " TFLOPS\n";
      return tflops;
    };

    auto run_w4a8_mxfp4_swi = [&]() -> double {
      Encoder enc(ctx, lib_dir, M, "m3.bench.w4a8.swi.mxfp4");
      enc.begin_stage("bench_w4a8_swi");
      const TiledMxfp4Weight mwg{
          Ref{&codes_buf, 0, U64(w4a8_N) * (w4a8_K / 2U)},
          Ref{&mx_scales_buf, 0, mx_scales_buf.size()},
          w4a8_N, w4a8_K, bn, w4a8_N, 1U};
      const TiledMxfp4Weight mwu{
          Ref{&codes2_buf, 0, U64(w4a8_N) * (w4a8_K / 2U)},
          Ref{&mx_scales2_buf, 0, mx_scales2_buf.size()},
          w4a8_N, w4a8_K, bn, w4a8_N, 1U};
      const U32 b_cnt = has_hw_nax ? 8U : 1U;
      for (U32 b = 0; b < b_cnt; ++b) {
        linear_mxfp4_w4a8_nax_swiglu_fwht64_a8(
            enc, mwg, mwu, Ref{&qa_buf, 0, qa_buf.size()},
            Ref{&sa_buf, 0, sa_buf.size()},
            Ref{&qa_out_buf, 0, qa_out_buf.size()},
            Ref{&sa_out_buf, 0, sa_out_buf.size()},
            Ref{&ra_out_buf, 0, ra_out_buf.size()},
            Ref{&y_buf, 0, U64(M) * w4a8_N * 2ULL}, false, M);
      }
      auto prof = enc.finish();
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
      for (int w = 0; w < kWarmups; ++w) (void)ctx.execute_batch(calls);
      std::vector<double> samples_ms;
      for (int s = 0; s < kSamples; ++s) {
        const auto sub = ctx.execute_batch(calls);
        const double total_ms =
            (sub.timing.gpu_ms > 0.0) ? sub.timing.gpu_ms : sub.timing.wall_ms;
        samples_ms.push_back(total_ms / double(b_cnt));
      }
      std::sort(samples_ms.begin(), samples_ms.end());
      const double med_ms = samples_ms[samples_ms.size() / 2U];
      const double flops = 4.0 * double(M) * double(w4a8_N) * double(w4a8_K);
      const double tflops = (flops / (med_ms * 1e-3)) * 1e-12;
      std::cout << "[m3-bench] mxfp4        W4A8 Swi "
                << (has_hw_nax ? "NAX" : "portable") << " [" << M << ","
                << w4a8_K << "]x2*[" << w4a8_N << "," << w4a8_K << "]^T: "
                << std::fixed << std::setprecision(3) << med_ms << " ms -> "
                << std::setprecision(2) << tflops << " TFLOPS\n";
      return tflops;
    };

    if (has_hw_nax) {
      (void)run_w4a8_lin_case(4U, "oq4         ");
      (void)run_w4a8_mxfp4_lin();
      (void)run_w4a8_lin_case(40U, "mivfp4_e2m1 ");
    }
    const double tflops = run_w4a8_lin_case(41U, "mivfp4_gauss");
    if (has_hw_nax) {
      (void)run_w4a8_swi_case(4U, "oq4         ");
      (void)run_w4a8_mxfp4_swi();
      (void)run_w4a8_swi_case(40U, "mivfp4_e2m1 ");
      (void)run_w4a8_swi_case(41U, "mivfp4_gauss");
    }
    const char *sv_env = std::getenv("MTL_SHADER_VALIDATION");
    const bool shader_validation =
        (sv_env != nullptr && sv_env[0] != '\0' &&
         std::string_view(sv_env) != "0");
    const bool is_m5_ultra = caps.profile.probe.apple_gpu_family >= 10 &&
                             caps.device_name.find("Ultra") != std::string::npos;
    if (is_m5_ultra && !shader_validation) {
      require(tflops > 100.0,
              "unexpectedly low W4A8 NAX TFLOPS: " + std::to_string(tflops));
    } else {
      require(tflops > 0.05,
              "non-positive W4A8 TFLOPS: " + std::to_string(tflops));
    }
  }

  // 1b) Verify T=8 & T=32 (BM=16 / BM=32, SK=4) affine_nax Linear & SwiGLU (8 distinct weight buffers, uncached DRAM!)
  if (has_hw_nax) {
    constexpr U32 kDistinct = 8U;
    const U64 codes_bytes = U64(N) * (K / 2U);
    const U64 ms_bytes = U64(groups) * N * 4ULL;
    auto x32_buf = ctx.make_private_buffer(U64(32U) * K * 2ULL);
    auto xsum_buf = ctx.make_private_buffer(U64(32U) * groups * 4ULL);
    std::vector<MetalBuffer> vc1, vm1, vc2, vm2;
    for (U32 i = 0; i < kDistinct; ++i) {
      vc1.push_back(ctx.make_private_buffer(codes_bytes));
      vm1.push_back(ctx.make_private_buffer(ms_bytes));
      vc2.push_back(ctx.make_private_buffer(codes_bytes));
      vm2.push_back(ctx.make_private_buffer(ms_bytes));
    }
    auto run_verify_lin = [&](U32 T_val, U32 bits_val, const char *tag) {
      Encoder enc(ctx, lib_dir, T_val, std::string("m3.bench.verify.lin.") + tag);
      enc.begin_stage("bench_verify");
      for (U32 i = 0; i < kDistinct; ++i) {
        const TiledAffineWeight tw{
            Ref{&vc1[i], 0, codes_bytes}, Ref{&zero_buf, 0, zero_buf.size()},
            Ref{&vm1[i], 0, ms_bytes}, N, K, bn, N, 8U, bits_val, 64U,
            Ref{&vm1[i], 0, ms_bytes}, Ref{&zero_buf, 0, zero_buf.size()}};
        linear_affine_nax(enc, tw, Ref{&x32_buf, 0, U64(T_val) * K * 2ULL},
                          Ref{&xsum_buf, 0, U64(T_val) * groups * 4ULL},
                          Ref{&y_buf, 0, U64(T_val) * N * 2ULL}, T_val, 80U);
      }
      auto prof = enc.finish();
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
      for (int w = 0; w < 3; ++w) (void)ctx.execute_batch(calls);
      std::vector<double> samples_ms;
      for (int s = 0; s < 7; ++s) {
        const auto sub = ctx.execute_batch(calls);
        samples_ms.push_back(((sub.timing.gpu_ms > 0.0) ? sub.timing.gpu_ms : sub.timing.wall_ms) / double(kDistinct));
      }
      std::sort(samples_ms.begin(), samples_ms.end());
      const double med_ms = samples_ms[samples_ms.size() / 2U];
      const double gbs = double(codes_bytes + ms_bytes + U64(T_val) * (K + N) * 2ULL) / (med_ms * 1e-3) / 1e9;
      std::cout << "[m3-bench] verify T=" << std::setw(2) << T_val << " " << tag
                << " Lin [N=17408,K=5120]: " << std::fixed << std::setprecision(4)
                << med_ms << " ms (" << std::setprecision(1) << gbs << " GB/s)\n";
    };
    auto run_verify_swi = [&](U32 T_val, U32 bits_val, const char *tag) {
      Encoder enc(ctx, lib_dir, T_val, std::string("m3.bench.verify.swi.") + tag);
      enc.begin_stage("bench_verify");
      for (U32 i = 0; i < kDistinct; ++i) {
        const TiledAffineWeight twg{
            Ref{&vc1[i], 0, codes_bytes}, Ref{&zero_buf, 0, zero_buf.size()},
            Ref{&vm1[i], 0, ms_bytes}, N, K, bn, N, 8U, bits_val, 64U,
            Ref{&vm1[i], 0, ms_bytes}, Ref{&zero_buf, 0, zero_buf.size()}};
        const TiledAffineWeight twu{
            Ref{&vc2[i], 0, codes_bytes}, Ref{&zero_buf, 0, zero_buf.size()},
            Ref{&vm2[i], 0, ms_bytes}, N, K, bn, N, 8U, bits_val, 64U,
            Ref{&vm2[i], 0, ms_bytes}, Ref{&zero_buf, 0, zero_buf.size()}};
        linear_affine_nax_swiglu(enc, twg, twu, Ref{&x32_buf, 0, U64(T_val) * K * 2ULL},
                                 Ref{&xsum_buf, 0, U64(T_val) * groups * 4ULL},
                                 Ref{&y_buf, 0, U64(T_val) * N * 2ULL}, 80U, T_val);
      }
      auto prof = enc.finish();
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
      for (int w = 0; w < 3; ++w) (void)ctx.execute_batch(calls);
      std::vector<double> samples_ms;
      for (int s = 0; s < 7; ++s) {
        const auto sub = ctx.execute_batch(calls);
        samples_ms.push_back(((sub.timing.gpu_ms > 0.0) ? sub.timing.gpu_ms : sub.timing.wall_ms) / double(kDistinct));
      }
      std::sort(samples_ms.begin(), samples_ms.end());
      const double med_ms = samples_ms[samples_ms.size() / 2U];
      const double gbs = double(2ULL * (codes_bytes + ms_bytes) + U64(T_val) * (K + N) * 2ULL) / (med_ms * 1e-3) / 1e9;
      std::cout << "[m3-bench] verify T=" << std::setw(2) << T_val << " " << tag
                << " Swi [N=17408,K=5120]: " << std::fixed << std::setprecision(4)
                << med_ms << " ms (" << std::setprecision(1) << gbs << " GB/s)\n";
    };
    run_verify_lin(8U, 4U, "oq4         ");
    run_verify_lin(8U, 41U, "mivfp4_gauss");
    run_verify_swi(8U, 4U, "oq4         ");
    run_verify_swi(8U, 41U, "mivfp4_gauss");
    run_verify_lin(32U, 4U, "oq4         ");
    run_verify_lin(32U, 41U, "mivfp4_gauss");
    run_verify_swi(32U, 4U, "oq4         ");
    run_verify_swi(32U, 41U, "mivfp4_gauss");
  }

  // 2) T=1 SIMD QMV [1, 5120] x [17408, 5120]^T across 8 distinct weight buffers (uncached DRAM!)
  {
    constexpr U32 kDistinct = 8U;
    const U64 codes_bytes = U64(N) * (K / 2U);
    const U64 ms_bytes = U64(groups) * N * 4ULL;
    const double bytes_per_call = double(codes_bytes + ms_bytes + K * 2ULL + N * 2ULL);
    std::vector<MetalBuffer> w_codes;
    std::vector<MetalBuffer> w_ms;
    w_codes.reserve(kDistinct);
    w_ms.reserve(kDistinct);
    for (U32 i = 0; i < kDistinct; ++i) {
      w_codes.push_back(ctx.make_private_buffer(codes_bytes));
      w_ms.push_back(ctx.make_private_buffer(ms_bytes));
    }
    auto run_qmv_case = [&](const char *fn_name, U32 rows_per_tg, U32 k_flags,
                            U32 bits_val, const char *tag) -> double {
      Encoder enc(ctx, lib_dir, 1U, std::string("m3.bench.qmv.") + tag);
      enc.begin_stage("bench_qmv");
      const U32 tgs = (N + rows_per_tg - 1U) / rows_per_tg;
      for (U32 i = 0; i < kDistinct; ++i) {
        auto &d = enc.emit(
            "row_exact", fn_name,
            {.width = U64(tgs) * 64ULL}, {.width = 64ULL},
            {Ref{&x1_buf, 0, x1_buf.size()},
             Ref{&w_codes[i], 0, codes_bytes},
             Ref{&zero_buf, 0, zero_buf.size()},
             Ref{&w_ms[i], 0, ms_bytes},
             Ref{&y_buf, 0, U64(N) * 2ULL}});
        enc.dynamic(d, 5, words({N, 1U, 0U, k_flags, bits_val}));
      }
      auto prof = enc.finish();
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
      for (int w = 0; w < 5; ++w) {
        (void)ctx.execute_batch(calls);
      }
      std::vector<double> samples_ms;
      for (int s = 0; s < 9; ++s) {
        const auto sub = ctx.execute_batch(calls);
        const double total_ms =
            (sub.timing.gpu_ms > 0.0) ? sub.timing.gpu_ms : sub.timing.wall_ms;
        samples_ms.push_back(total_ms / double(kDistinct));
      }
      std::sort(samples_ms.begin(), samples_ms.end());
      const double med_ms = samples_ms[samples_ms.size() / 2U];
      const double gbps = (bytes_per_call / (med_ms * 1e-3)) * 1e-9;
      const double pct = (gbps / 992.1) * 100.0;
      std::cout << "[m3-bench] " << tag << " [1,5120]x[17408,5120]^T: "
                << std::fixed << std::setprecision(4) << med_ms << " ms -> "
                << std::setprecision(1) << gbps << " GB/s (" << pct
                << "% of 992.1 GB/s)\n";
      return gbps;
    };
    const double gbps_oq4 = run_qmv_case(
        "omlx_m5_pretiled_qmv_affine_q4_bn16_r4_t1", 8U, K | 0x40000000U, 4U,
        "oq4_q4_bn16_r4_t1");
    (void)gbps_oq4;
    const double gbps_nofw = run_qmv_case(
        "omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r2_t1", 4U, K | 0x40000000U, 41U,
        "mivfp4_gauss_bn16_r2_t1");
    const double gbps_fwht = run_qmv_case(
        "omlx_m5_pretiled_qmv_mivfp4_gauss_bn16_r4_fwht_t1", 8U, K | 0xC0000000U, 41U,
        "mivfp4_gauss_bn16_r4_fwht_t1");
    const char *sv_env = std::getenv("MTL_SHADER_VALIDATION");
    const bool shader_validation =
        (sv_env != nullptr && sv_env[0] != '\0' &&
         std::string_view(sv_env) != "0");
    const auto &caps = ctx.capabilities();
    const bool is_m5_ultra = caps.profile.probe.apple_gpu_family >= 10 &&
                             caps.device_name.find("Ultra") != std::string::npos;
    if (is_m5_ultra && !shader_validation) {
      require(gbps_nofw > 950.0 && gbps_fwht > 950.0,
              "unexpectedly low T=1 QMV bandwidth GB/s: nofw=" +
                  std::to_string(gbps_nofw) + " fwht=" + std::to_string(gbps_fwht));
    } else {
      require(gbps_nofw > 20.0 && gbps_fwht > 20.0,
              "unexpectedly low T=1 QMV bandwidth GB/s: nofw=" +
                  std::to_string(gbps_nofw) + " fwht=" + std::to_string(gbps_fwht));
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    const std::filesystem::path lib_dir =
        (argc > 1) ? std::filesystem::path(argv[1])
                   : std::filesystem::current_path() / "build/release/miv/metallib";
    const auto ctx = MetalContext::create();
    const auto &caps = ctx.capabilities();
    if (caps.profile.probe.runtime_os_major < 27 ||
        !caps.profile.probe.metal4_compiler || !caps.profile.probe.tensor_api) {
      std::cout << "[m3] SKIP: Metal 4 TensorOps hardware required\n";
      return 0;
    }

    TempDirGuard tmp{
        std::filesystem::temp_directory_path() /
        ("omlx_m5_m3_tristate_" + std::to_string(::getpid()))};
    std::filesystem::create_directories(tmp.path);

    const auto dense_e2m1 = build_dense_model(
        tmp.path / "dense_e2m1", WeightEnc::Mivfp4E2m1LaneV2, false, true);
    verify_model_tristate_and_zero_ulp(ctx, lib_dir, dense_e2m1,
                                       "dense_mivfp4_e2m1_fwht64");

    const auto dense_gauss = build_dense_model(
        tmp.path / "dense_gauss", WeightEnc::Mivfp4GaussLaneV2, false, true);
    verify_model_tristate_and_zero_ulp(ctx, lib_dir, dense_gauss,
                                       "dense_mivfp4_gauss_fwht64");

    const auto dense_mivfp4e = build_dense_model(
        tmp.path / "dense_mivfp4e", WeightEnc::Mivfp4GaussLaneV2, true, true);
    verify_model_tristate_and_zero_ulp(ctx, lib_dir, dense_mivfp4e,
                                       "dense_mivfp4e_mixed_q8_fwht64");

    const auto moe_gauss =
        build_moe_model(tmp.path / "moe_gauss", true, false, true);
    verify_model_tristate_and_zero_ulp(ctx, lib_dir, moe_gauss,
                                       "moe256_mivfp4_gauss_fwht64");

    const auto moe_mivfp4e =
        build_moe_model(tmp.path / "moe_mivfp4e", true, true, true);
    verify_model_tristate_and_zero_ulp(ctx, lib_dir, moe_mivfp4e,
                                       "moe256_mivfp4e_shared_q8_fwht64");

    test_engine_auto_linear_mode_and_lora_merge(tmp.path, lib_dir);
    const char *run_bench = std::getenv("OMLX_M5_M3_RUN_PERF_BENCH");
    if (run_bench != nullptr && std::string_view(run_bench) == "1") {
      run_m5_ultra_microbenchmarks(ctx, lib_dir);
    }

    std::cout << "[m3] ALL M3 TRI-STATE & THROUGHPUT TESTS PASSED\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << "ERROR: " << ex.what() << "\n";
    return 1;
  }
}
