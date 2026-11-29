#include "omlx_m5/artifact.h"
#include "omlx_m5/layer_schedule.h"
#include "omlx_m5/materialization.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/qwen_forward.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <numeric>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

using namespace omlx::m5;
using Json = nlohmann::json;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

void require(bool cond, std::string_view msg) {
  if (!cond) {
    throw std::runtime_error("DEEPSEEK-MLA TEST FAIL: " + std::string(msg));
  }
}

std::uint16_t f32_to_bf16(float v) {
  const U32 bits = std::bit_cast<U32>(v);
  const U32 lsb = (bits >> 16U) & 1U;
  return static_cast<std::uint16_t>((bits + 0x7FFFU + lsb) >> 16U);
}

float bf16_to_f32(std::uint16_t b) {
  return std::bit_cast<float>(static_cast<U32>(b) << 16U);
}

float det_val(U32 seed, U64 idx, float amp = 0.08F) {
  U64 x = (U64(seed) * 0x9E3779B97F4A7C15ULL) ^ (idx * 0xBF58476D1CE4E5B9ULL);
  x = (x ^ (x >> 30U)) * 0x94D049BB133111EBULL;
  x = x ^ (x >> 31U);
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
  const auto bytes =
      std::as_bytes(std::span<const char>(text.data(), text.size()));
  write_binary_file(path, bytes);
}

inline U32 pi64_slot(U32 off) {
  return ((off & 12U) << 2U) | ((off >> 2U) & 12U) | (off & 3U);
}

void fwht64_rows_inplace(std::vector<float> &mat, U32 rows, U32 k) {
  require((k % 64U) == 0U, "fwht64 requires k divisible by 64");
  const float inv8 = 0.125F;
  for (U32 r = 0; r < rows; ++r) {
    float *row = mat.data() + std::size_t(r) * k;
    for (U32 g = 0; g < k; g += 64U) {
      float *blk = row + g;
      for (U32 h = 1U; h < 64U; h <<= 1U) {
        for (U32 i = 0; i < 64U; i += (h << 1U)) {
          for (U32 j = i; j < i + h; ++j) {
            const float a = blk[j];
            const float b = blk[j + h];
            blk[j] = a + b;
            blk[j + h] = a - b;
          }
        }
      }
      for (U32 j = 0; j < 64U; ++j) {
        blk[j] *= inv8;
      }
    }
  }
}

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
  std::string activation_policy;
  std::string input_transform = "none";
};

class MlaArtifactBuilder {
public:
  std::map<std::string, std::vector<float>> ref_weights;

  U32 add_bf16(std::string name, std::vector<U64> shape,
               const std::vector<float> &vals, std::string binding_use = "") {
    U64 count = 1;
    for (U64 d : shape) {
      count *= d;
    }
    require(vals.size() == count, "add_bf16 element count mismatch");
    std::vector<std::uint16_t> bf(count);
    std::vector<float> ref(count);
    for (U64 i = 0; i < count; ++i) {
      bf[i] = f32_to_bf16(vals[i]);
      ref[i] = bf16_to_f32(bf[i]);
    }
    ref_weights[name] = std::move(ref);
    const auto raw = std::as_bytes(std::span<const std::uint16_t>(bf));
    objects_.push_back(BuiltObject{
        .id = static_cast<U32>(objects_.size()),
        .name = std::move(name),
        .format = "direct_bf16_v1",
        .layout = "contiguous_le_v1",
        .shape = std::move(shape),
        .planes = {{.kind = "data", .bytes = {raw.begin(), raw.end()}}},
        .binding_use = std::move(binding_use),
        .activation_policy = "A16Only",
    });
    return objects_.back().id;
  }

  U32 add_oq8_lane_v2(std::string name, U32 n, U32 k,
                      const std::vector<float> &vals,
                      std::string use = "linear",
                      bool apply_fwht64 = false) {
    require((k % 64U) == 0U && vals.size() == std::size_t(n) * k,
            "add_oq8_lane_v2 geometry invalid");
    std::vector<float> w_rot = vals;
    if (apply_fwht64) {
      fwht64_rows_inplace(w_rot, n, k);
    }
    const U32 bn = (n >= 65536U) ? 32U : 16U;
    const U32 padded_n = ((n + bn - 1U) / bn) * bn;
    const U32 groups = k / 64U;
    std::vector<std::byte> codes(std::size_t(padded_n) * k, std::byte{0});
    std::vector<U32> nax_sb(std::size_t(groups) * padded_n, 0U);
    std::vector<U32> sb_tiled(std::size_t(padded_n / bn) * groups * bn, 0U);
    std::vector<float> deq_rot(std::size_t(n) * k, 0.0F);

    for (U32 r = 0; r < n; ++r) {
      const U32 tn = r / bn;
      const U32 rn = r % bn;
      for (U32 g = 0; g < groups; ++g) {
        float vmin = std::numeric_limits<float>::infinity();
        float vmax = -std::numeric_limits<float>::infinity();
        for (U32 off = 0; off < 64U; ++off) {
          const float v = w_rot[std::size_t(r) * k + g * 64U + off];
          vmin = std::min(vmin, v);
          vmax = std::max(vmax, v);
        }
        const std::uint16_t bi_bf = f32_to_bf16(vmin);
        const float bi = bf16_to_f32(bi_bf);
        const float span = std::max(0.0F, vmax - bi);
        const std::uint16_t sc_bf =
            (span > 0.0F) ? f32_to_bf16(span / 255.0F) : 0U;
        const float sc = bf16_to_f32(sc_bf);
        const float inv_sc = (sc > 0.0F) ? (1.0F / sc) : 0.0F;
        const U32 packed_sb = U32(sc_bf) | (U32(bi_bf) << 16U);
        nax_sb[std::size_t(g) * padded_n + r] = packed_sb;
        sb_tiled[(std::size_t(tn) * groups + g) * bn + rn] = packed_sb;
        const std::size_t tile_idx = std::size_t(tn) * groups + g;
        for (U32 off = 0; off < 64U; ++off) {
          const float v = w_rot[std::size_t(r) * k + g * 64U + off];
          const U32 q = static_cast<U32>(
              std::clamp(std::rint((v - bi) * inv_sc), 0.0F, 255.0F));
          const U32 slot = pi64_slot(off);
          codes[tile_idx * (std::size_t(bn) * 64U) + std::size_t(rn) * 64U +
                slot] = static_cast<std::byte>(q);
          deq_rot[std::size_t(r) * k + g * 64U + off] =
              std::fma(sc, float(q), bi);
        }
      }
    }
    if (apply_fwht64) {
      fwht64_rows_inplace(deq_rot, n, k);
    }
    ref_weights[name] = std::move(deq_rot);
    const auto sb_raw = std::as_bytes(std::span<const U32>(nax_sb));
    (void)sb_tiled;
    objects_.push_back(BuiltObject{
        .id = static_cast<U32>(objects_.size()),
        .name = std::move(name),
        .format = "oq_affine_q8_g64_bf16_v1",
        .layout = "oq_nax_lane_g64_v2",
        .shape = {n, k},
        .padded_k = k,
        .planes =
            {
                {.kind = "nax_codes", .bytes = std::move(codes)},
                {.kind = "nax_sb", .bytes = {sb_raw.begin(), sb_raw.end()}},
            },
        .binding_use = std::move(use),
        .activation_policy = "A16Only",
        .input_transform = apply_fwht64 ? "fwht64" : "none",
    });
    return objects_.back().id;
  }

  U32 add_mivfp4_gauss_lane_v2(std::string name, U32 n, U32 k,
                               const std::vector<float> &vals,
                               std::string use = "linear",
                               bool apply_fwht64 = false) {
    require((k % 64U) == 0U && vals.size() == std::size_t(n) * k,
            "add_mivfp4_gauss_lane_v2 geometry invalid");
    static constexpr std::array<int, 8> kGaussMag{0, 1, 3, 5, 7, 10, 13, 18};
    std::vector<float> w_rot = vals;
    if (apply_fwht64) {
      fwht64_rows_inplace(w_rot, n, k);
    }
    const U32 bn = (n >= 65536U) ? 32U : 16U;
    const U32 padded_n = ((n + bn - 1U) / bn) * bn;
    const U32 groups = k / 64U;
    std::vector<std::byte> codes(std::size_t(padded_n) * (k / 2U),
                                 std::byte{0});
    std::vector<U32> nax_ms(std::size_t(groups) * padded_n, 0U);
    std::vector<U32> ms_tiled(std::size_t(padded_n / bn) * groups * bn, 0U);
    std::vector<float> deq_rot(std::size_t(n) * k, 0.0F);

    for (U32 r = 0; r < n; ++r) {
      const U32 tn = r / bn;
      const U32 rn = r % bn;
      for (U32 g = 0; g < groups; ++g) {
        std::array<float, 4> sub_max{};
        float g_max = 0.0F;
        for (U32 s = 0; s < 4U; ++s) {
          float sm = 0.0F;
          for (U32 i = 0; i < 16U; ++i) {
            sm = std::max(
                sm, std::abs(w_rot[std::size_t(r) * k + g * 64U + s * 16U + i]));
          }
          sub_max[s] = sm;
          g_max = std::max(g_max, sm);
        }
        const float super_raw = (g_max > 0.0F) ? (g_max / 126.0F) : 0.0F;
        const std::uint16_t super_bf = f32_to_bf16(super_raw);
        const float super_f = bf16_to_f32(super_bf);
        U32 ms_u = U32(super_bf);
        std::array<U32, 4> u_sub{};
        for (U32 s = 0; s < 4U; ++s) {
          U32 us = 0U;
          if (super_f > 0.0F && sub_max[s] > 0.0F) {
            us = static_cast<U32>(std::clamp(
                std::ceil(sub_max[s] / (18.0F * super_f)), 1.0F, 7.0F));
          }
          u_sub[s] = us;
          ms_u |= (us << (16U + s * 4U));
        }
        nax_ms[std::size_t(g) * padded_n + r] = ms_u;
        ms_tiled[(std::size_t(tn) * groups + g) * bn + rn] = ms_u;
        const std::size_t tile_idx = std::size_t(tn) * groups + g;
        for (U32 off = 0; off < 64U; ++off) {
          const U32 s = off >> 4U;
          const float v = w_rot[std::size_t(r) * k + g * 64U + off];
          const float unit = super_f * float(u_sub[s]);
          U32 best_nib = 0U;
          float best_err = std::numeric_limits<float>::infinity();
          float best_val = 0.0F;
          for (U32 nib = 0; nib < 16U; ++nib) {
            const int m = kGaussMag[nib & 7U];
            const int sm = (nib & 8U) ? -m : m;
            const float cand = unit * float(sm);
            const float err = std::abs(v - cand);
            if (err < best_err) {
              best_err = err;
              best_nib = nib;
              best_val = cand;
            }
          }
          const U32 slot = pi64_slot(off);
          const std::size_t byte_off =
              tile_idx * (std::size_t(bn) * 32U) + std::size_t(rn) * 32U +
              (slot >> 1U);
          const U32 shift = (slot & 1U) * 4U;
          const auto cur = static_cast<U32>(codes[byte_off]);
          codes[byte_off] = static_cast<std::byte>(
              (cur & ~(0xFU << shift)) | (best_nib << shift));
          deq_rot[std::size_t(r) * k + g * 64U + off] = best_val;
        }
      }
    }
    if (apply_fwht64) {
      fwht64_rows_inplace(deq_rot, n, k);
    }
    ref_weights[name] = std::move(deq_rot);
    const auto ms_raw = std::as_bytes(std::span<const U32>(nax_ms));
    (void)ms_tiled;
    objects_.push_back(BuiltObject{
        .id = static_cast<U32>(objects_.size()),
        .name = std::move(name),
        .format = "mivfp4_gauss_g64_s16_v1",
        .layout = "mivfp4_nax_lane_g64_v2",
        .shape = {n, k},
        .padded_k = k,
        .planes =
            {
                {.kind = "nax_codes", .bytes = std::move(codes)},
                {.kind = "nax_ms", .bytes = {ms_raw.begin(), ms_raw.end()}},
            },
        .binding_use = std::move(use),
        .activation_policy = "A16Only",
        .input_transform = apply_fwht64 ? "fwht64" : "none",
    });
    return objects_.back().id;
  }

  U32 add_mivfp4_gauss_experts_3d(std::string name, U32 num_exp, U32 n, U32 k,
                                  const std::vector<float> &vals,
                                  bool apply_fwht64 = false) {
    require((k % 64U) == 0U && vals.size() == std::size_t(num_exp) * n * k,
            "add_mivfp4_gauss_experts_3d geometry invalid");
    static constexpr std::array<int, 8> kGaussMag{0, 1, 3, 5, 7, 10, 13, 18};
    const U32 total_rows = num_exp * n;
    std::vector<float> w_rot = vals;
    if (apply_fwht64) {
      fwht64_rows_inplace(w_rot, total_rows, k);
    }
    const U32 groups = k / 64U;
    std::vector<std::byte> codes(std::size_t(total_rows) * (k / 2U),
                                 std::byte{0});
    std::vector<U32> ms(std::size_t(total_rows) * groups, 0U);
    std::vector<float> deq_rot(vals.size(), 0.0F);
    for (U32 r = 0; r < total_rows; ++r) {
      for (U32 g = 0; g < groups; ++g) {
        std::array<float, 4> sub_max{};
        float g_max = 0.0F;
        for (U32 s = 0; s < 4U; ++s) {
          float sm = 0.0F;
          for (U32 i = 0; i < 16U; ++i) {
            sm = std::max(
                sm, std::abs(w_rot[std::size_t(r) * k + g * 64U + s * 16U + i]));
          }
          sub_max[s] = sm;
          g_max = std::max(g_max, sm);
        }
        const float super_raw = (g_max > 0.0F) ? (g_max / 126.0F) : 0.0F;
        const std::uint16_t super_bf = f32_to_bf16(super_raw);
        const float super_f = bf16_to_f32(super_bf);
        U32 ms_u = U32(super_bf);
        std::array<U32, 4> u_sub{};
        for (U32 s = 0; s < 4U; ++s) {
          U32 us = 0U;
          if (super_f > 0.0F && sub_max[s] > 0.0F) {
            us = static_cast<U32>(std::clamp(
                std::ceil(sub_max[s] / (18.0F * super_f)), 1.0F, 7.0F));
          }
          u_sub[s] = us;
          ms_u |= (us << (16U + s * 4U));
        }
        ms[std::size_t(r) * groups + g] = ms_u;
        for (U32 off = 0; off < 64U; ++off) {
          const U32 s = off >> 4U;
          const float v = w_rot[std::size_t(r) * k + g * 64U + off];
          const float unit = super_f * float(u_sub[s]);
          U32 best_nib = 0U;
          float best_err = std::numeric_limits<float>::infinity();
          float best_val = 0.0F;
          for (U32 nib = 0; nib < 16U; ++nib) {
            const int m = kGaussMag[nib & 7U];
            const int sm = (nib & 8U) ? -m : m;
            const float cand = unit * float(sm);
            const float err = std::abs(v - cand);
            if (err < best_err) {
              best_err = err;
              best_nib = nib;
              best_val = cand;
            }
          }
          const U32 col = g * 64U + off;
          const std::size_t byte_off = std::size_t(r) * (k / 2U) + (col >> 1U);
          const U32 shift = (col & 1U) * 4U;
          const auto cur = static_cast<U32>(codes[byte_off]);
          codes[byte_off] = static_cast<std::byte>(
              (cur & ~(0xFU << shift)) | (best_nib << shift));
          deq_rot[std::size_t(r) * k + col] = best_val;
        }
      }
    }
    if (apply_fwht64) {
      fwht64_rows_inplace(deq_rot, total_rows, k);
    }
    ref_weights[name] = std::move(deq_rot);
    const auto ms_raw = std::as_bytes(std::span<const U32>(ms));
    objects_.push_back(BuiltObject{
        .id = static_cast<U32>(objects_.size()),
        .name = std::move(name),
        .format = "mivfp4_gauss_g64_s16_v1",
        .layout = "mivfp4_expert_rowsplit_g64_v1",
        .shape = {num_exp, n, k},
        .padded_k = k,
        .planes =
            {
                {.kind = "codes", .bytes = std::move(codes)},
                {.kind = "ms", .bytes = {ms_raw.begin(), ms_raw.end()}},
            },
        .binding_use = "moe_expert",
        .activation_policy = "A16Only",
        .input_transform = apply_fwht64 ? "fwht64" : "none",
    });
    return objects_.back().id;
  }

  std::vector<std::byte> serialize(std::string_view source_profile,
                                   bool v2_mivfp4) const {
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
        for (std::size_t li = 0; li + 2U < obj.shape.size(); ++li) {
          lead.push_back(obj.shape[li]);
        }
        j_bindings.push_back({
            {"activation_policy", obj.activation_policy},
            {"format", obj.format},
            {"in_features", obj.shape.back()},
            {"leading_shape", std::move(lead)},
            {"name", obj.name},
            {"object_id", obj.id},
            {"out_features", obj.shape[obj.shape.size() - 2U]},
            {"use", obj.binding_use},
        });
      }
    }

    const U32 cver = v2_mivfp4 ? 2U : 1U;
    Json manifest = {
        {"bindings", std::move(j_bindings)},
        {"container_version", cver},
        {"model",
         {{"source_profile", source_profile},
          {"source_repo", "test/deepseek-v3-mla"},
          {"source_revision", "rev-mla-gpu"}}},
        {"objects", std::move(j_objects)},
        {"payload_bytes", payload.size()},
        {"schema",
         std::string(cver == 2U ? kArtifactSchemaV2 : kArtifactSchemaV1)},
        {"views", Json::array()},
    };
    if (v2_mivfp4) {
      manifest["format_features"] = {
          {"mivfp4", true},
          {"fwht64", true},
          {"spinquant_r1", false},
      };
    }
    const std::string manifest_str = manifest.dump();
    const auto manifest_bytes = std::as_bytes(
        std::span<const char>(manifest_str.data(), manifest_str.size()));
    const U64 raw_end = 64ULL + manifest_bytes.size();
    const U64 payload_offset = (raw_end + 16383ULL) & ~16383ULL;
    const U32 manifest_crc = artifact_crc32(manifest_bytes);

    std::vector<std::byte> file;
    file.reserve(payload_offset + payload.size());
    for (char c : kArtifactMagic) {
      file.push_back(static_cast<std::byte>(c));
    }
    append_u32(file, cver);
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
    append_u32(file, v2_mivfp4 ? (kArtifactFlagFwht64 | kArtifactFlagNaxLaneV2)
                               : 0U);
    require(file.size() == 64U, "header must be 64 bytes");
    file.insert(file.end(), manifest_bytes.begin(), manifest_bytes.end());
    while (file.size() < payload_offset) {
      file.push_back(std::byte{0});
    }
    file.insert(file.end(), payload.begin(), payload.end());
    return file;
  }

private:
  std::vector<BuiltObject> objects_;
};

std::vector<float> make_det_vec(U64 count, U32 seed, float base = 0.0F,
                                float amp = 0.08F) {
  std::vector<float> v(count);
  for (U64 i = 0; i < count; ++i) {
    v[i] = base + det_val(seed, i, amp);
  }
  return v;
}

// Exact FP32 CPU reference for DeepSeek-V3 MLA + Hybrid Dense/MoE (Sigmoid + Bias + Grouped Top-K)
struct DeepSeekCpuRef {
  const QwenModelConfig &cfg;
  const std::map<std::string, std::vector<float>> &w;

  static std::vector<float> rmsnorm(std::span<const float> x,
                                    std::span<const float> g, U32 rows, U32 d,
                                    float eps) {
    std::vector<float> out(std::size_t(rows) * d, 0.0F);
    for (U32 r = 0; r < rows; ++r) {
      float sq = 0.0F;
      for (U32 c = 0; c < d; ++c) {
        const float v = x[std::size_t(r) * d + c];
        sq += v * v;
      }
      const float inv = 1.0F / std::sqrt(sq / float(d) + eps);
      for (U32 c = 0; c < d; ++c) {
        out[std::size_t(r) * d + c] = x[std::size_t(r) * d + c] * inv * g[c];
      }
    }
    return out;
  }

  static std::vector<float> matmul_nt(std::span<const float> x,
                                      std::span<const float> mat, U32 rows,
                                      U32 n, U32 k) {
    std::vector<float> y(std::size_t(rows) * n, 0.0F);
    for (U32 r = 0; r < rows; ++r) {
      for (U32 o = 0; o < n; ++o) {
        float acc = 0.0F;
        for (U32 c = 0; c < k; ++c) {
          acc += x[std::size_t(r) * k + c] * mat[std::size_t(o) * k + c];
        }
        y[std::size_t(r) * n + o] = acc;
      }
    }
    return y;
  }

  static void apply_rope(float *vec, U32 d_rope, U32 pos, float theta,
                         bool interleaved) {
    const U32 half = d_rope / 2U;
    for (U32 pair = 0; pair < half; ++pair) {
      const U32 i0 = interleaved ? (2U * pair) : pair;
      const U32 i1 = interleaved ? (2U * pair + 1U) : (pair + half);
      const float exp_f = float(2U * pair) / float(d_rope);
      const float ang = float(pos) / std::pow(theta, exp_f);
      const float ca = std::cos(ang);
      const float sa = std::sin(ang);
      const float x0 = vec[i0];
      const float x1 = vec[i1];
      vec[i0] = x0 * ca - x1 * sa;
      vec[i1] = x0 * sa + x1 * ca;
    }
  }

  std::vector<float> forward_last_logits(std::span<const U32> tokens) const {
    const U32 T = static_cast<U32>(tokens.size());
    const U32 H = static_cast<U32>(cfg.hidden_size);
    const U32 V = static_cast<U32>(cfg.vocab_size);
    const U32 n_heads = static_cast<U32>(cfg.num_attention_heads);
    const U32 q_rank = static_cast<U32>(cfg.q_lora_rank);
    const U32 kv_rank = static_cast<U32>(cfg.kv_lora_rank);
    const U32 d_nope = static_cast<U32>(cfg.qk_nope_head_dim);
    const U32 d_rope = static_cast<U32>(cfg.qk_rope_head_dim);
    const U32 d_v = static_cast<U32>(cfg.v_head_dim);
    const U32 q_head = d_nope + d_rope;
    const float eps = float(cfg.rms_norm_eps);
    const float theta = float(cfg.rope_theta);

    const auto &emb = w.at("model.embed_tokens.weight");
    std::vector<float> hidden(std::size_t(T) * H, 0.0F);
    for (U32 t = 0; t < T; ++t) {
      std::copy_n(emb.data() + std::size_t(tokens[t]) * H, H,
                  hidden.data() + std::size_t(t) * H);
    }

    for (std::int32_t li = 0; li < cfg.num_hidden_layers; ++li) {
      const std::string lp = "model.layers." + std::to_string(li) + ".";
      auto x = rmsnorm(hidden, w.at(lp + "input_layernorm.weight"), T, H, eps);

      // MLA Attention
      std::vector<float> q_all;
      if (q_rank > 0) {
        auto ql = matmul_nt(x, w.at(lp + "self_attn.q_a_proj"), T, q_rank, H);
        ql = rmsnorm(ql, w.at(lp + "self_attn.q_a_layernorm.weight"), T, q_rank,
                     eps);
        q_all = matmul_nt(ql, w.at(lp + "self_attn.q_b_proj"), T,
                          n_heads * q_head, q_rank);
      } else {
        q_all = matmul_nt(x, w.at(lp + "self_attn.q_proj"), T, n_heads * q_head,
                          H);
      }
      auto kv_a = matmul_nt(x, w.at(lp + "self_attn.kv_a_proj_with_mqa"), T,
                            kv_rank + d_rope, H);
      std::vector<float> c_kv_raw(std::size_t(T) * kv_rank);
      std::vector<float> k_pe(std::size_t(T) * d_rope);
      for (U32 t = 0; t < T; ++t) {
        std::copy_n(kv_a.data() + std::size_t(t) * (kv_rank + d_rope), kv_rank,
                    c_kv_raw.data() + std::size_t(t) * kv_rank);
        std::copy_n(kv_a.data() + std::size_t(t) * (kv_rank + d_rope) + kv_rank,
                    d_rope, k_pe.data() + std::size_t(t) * d_rope);
        apply_rope(k_pe.data() + std::size_t(t) * d_rope, d_rope, t, theta,
                   cfg.rope_interleaved);
        for (U32 h_i = 0; h_i < n_heads; ++h_i) {
          apply_rope(q_all.data() +
                         std::size_t(t * n_heads + h_i) * q_head + d_nope,
                     d_rope, t, theta, cfg.rope_interleaved);
        }
      }
      auto c_kv = rmsnorm(c_kv_raw,
                          w.at(lp + "self_attn.kv_a_layernorm.weight"), T,
                          kv_rank, eps);
      auto kv_b = matmul_nt(c_kv, w.at(lp + "self_attn.kv_b_proj"), T,
                            n_heads * (d_nope + d_v), kv_rank);

      const float scale = 1.0F / std::sqrt(float(q_head));
      std::vector<float> attn_out(std::size_t(T) * n_heads * d_v, 0.0F);
      for (U32 t = 0; t < T; ++t) {
        for (U32 h_i = 0; h_i < n_heads; ++h_i) {
          const float *q_row =
              q_all.data() + std::size_t(t * n_heads + h_i) * q_head;
          std::vector<float> scores(t + 1U, 0.0F);
          float m = -std::numeric_limits<float>::infinity();
          for (U32 j = 0; j <= t; ++j) {
            const float *kn = kv_b.data() +
                              std::size_t(j * n_heads + h_i) * (d_nope + d_v);
            const float *kp = k_pe.data() + std::size_t(j) * d_rope;
            float dot = 0.0F;
            for (U32 d = 0; d < d_nope; ++d) {
              dot += q_row[d] * kn[d];
            }
            for (U32 r = 0; r < d_rope; ++r) {
              dot += q_row[d_nope + r] * kp[r];
            }
            scores[j] = dot * scale;
            m = std::max(m, scores[j]);
          }
          float denom = 0.0F;
          for (U32 j = 0; j <= t; ++j) {
            scores[j] = std::exp(scores[j] - m);
            denom += scores[j];
          }
          float *dst = attn_out.data() + std::size_t(t * n_heads + h_i) * d_v;
          for (U32 j = 0; j <= t; ++j) {
            const float p = scores[j] / denom;
            const float *v_row =
                kv_b.data() + std::size_t(j * n_heads + h_i) * (d_nope + d_v) +
                d_nope;
            for (U32 vd = 0; vd < d_v; ++vd) {
              dst[vd] += p * v_row[vd];
            }
          }
        }
      }
      auto delta =
          matmul_nt(attn_out, w.at(lp + "self_attn.o_proj"), T, H, n_heads * d_v);
      for (std::size_t i = 0; i < hidden.size(); ++i) {
        hidden[i] += delta[i];
      }

      // MLP or DeepSeek MoE
      auto xm =
          rmsnorm(hidden, w.at(lp + "post_attention_layernorm.weight"), T, H, eps);
      const bool is_moe = (cfg.num_experts > 0) && (li >= cfg.first_k_dense_replace);
      std::vector<float> mlp_delta(std::size_t(T) * H, 0.0F);
      if (!is_moe) {
        const U32 df = static_cast<U32>(
            cfg.dense_intermediate_size > 0 ? cfg.dense_intermediate_size
                                            : cfg.intermediate_size);
        auto g = matmul_nt(xm, w.at(lp + "mlp.gate_proj"), T, df, H);
        auto u = matmul_nt(xm, w.at(lp + "mlp.up_proj"), T, df, H);
        std::vector<float> prod(g.size());
        for (std::size_t i = 0; i < g.size(); ++i) {
          prod[i] = (g[i] / (1.0F + std::exp(-g[i]))) * u[i];
        }
        mlp_delta = matmul_nt(prod, w.at(lp + "mlp.down_proj"), T, H, df);
      } else {
        const U32 E = static_cast<U32>(cfg.num_experts);
        const U32 K = static_cast<U32>(cfg.num_experts_per_token);
        const U32 mf = static_cast<U32>(cfg.intermediate_size);
        const U32 ng = static_cast<U32>(std::max(1, cfg.moe_n_group));
        const U32 tkg = static_cast<U32>(std::max(1, cfg.moe_topk_group));
        auto rlogits = matmul_nt(xm, w.at(lp + "mlp.gate"), T, E, H);
        const auto &rbias = w.at(lp + "mlp.gate.e_score_correction_bias");
        const auto &eg_all = w.at(lp + "mlp.experts.gate_proj");
        const auto &eu_all = w.at(lp + "mlp.experts.up_proj");
        const auto &ed_all = w.at(lp + "mlp.experts.down_proj");

        for (U32 t = 0; t < T; ++t) {
          std::vector<float> s(E), c(E);
          for (U32 e = 0; e < E; ++e) {
            s[e] = 1.0F / (1.0F + std::exp(-rlogits[std::size_t(t) * E + e]));
            c[e] = s[e] + rbias[e];
          }
          if (ng > 1U && tkg < ng && (E % ng) == 0U) {
            const U32 gsz = E / ng;
            std::vector<float> gs(ng, -1e30F);
            std::vector<bool> keep(ng, false);
            for (U32 g = 0; g < ng; ++g) {
              float m1 = -1e30F, m2 = -1e30F;
              for (U32 j = 0; j < gsz; ++j) {
                const float v = c[g * gsz + j];
                if (v > m1) {
                  m2 = m1;
                  m1 = v;
                } else if (v > m2) {
                  m2 = v;
                }
              }
              gs[g] = (gsz >= 2U) ? (m1 + m2) : m1;
            }
            for (U32 kg = 0; kg < tkg; ++kg) {
              U32 bg = 0;
              float bv = -1e30F;
              for (U32 g = 0; g < ng; ++g) {
                if (!keep[g] && gs[g] > bv) {
                  bv = gs[g];
                  bg = g;
                }
              }
              keep[bg] = true;
            }
            for (U32 g = 0; g < ng; ++g) {
              if (!keep[g]) {
                for (U32 j = 0; j < gsz; ++j) {
                  c[g * gsz + j] = -1e30F;
                }
              }
            }
          }
          std::vector<U32> ids(K, 0U);
          std::vector<float> ws(K, 0.0F);
          float wsum = 0.0F;
          for (U32 k = 0; k < K; ++k) {
            U32 be = 0;
            float bv = -1e30F;
            for (U32 e = 0; e < E; ++e) {
              if (c[e] > bv) {
                bv = c[e];
                be = e;
              }
            }
            c[be] = -1e30F;
            ids[k] = be;
            ws[k] = s[be];
            wsum += s[be];
          }
          const float denom =
              (cfg.norm_topk_prob && K > 1U) ? (wsum + 1.0e-20F) : 1.0F;
          std::span<const float> xt(xm.data() + std::size_t(t) * H, H);
          for (U32 k = 0; k < K; ++k) {
            const float wt = (ws[k] / denom) * float(cfg.routed_scaling_factor);
            const U32 e = ids[k];
            std::span<const float> wg(
                eg_all.data() + std::size_t(e) * mf * H, std::size_t(mf) * H);
            std::span<const float> wu(
                eu_all.data() + std::size_t(e) * mf * H, std::size_t(mf) * H);
            std::span<const float> wd(
                ed_all.data() + std::size_t(e) * H * mf, std::size_t(H) * mf);
            auto g = matmul_nt(xt, wg, 1, mf, H);
            auto u = matmul_nt(xt, wu, 1, mf, H);
            std::vector<float> prod(mf);
            for (U32 i = 0; i < mf; ++i) {
              prod[i] = (g[i] / (1.0F + std::exp(-g[i]))) * u[i];
            }
            auto eo = matmul_nt(prod, wd, 1, H, mf);
            for (U32 i = 0; i < H; ++i) {
              mlp_delta[std::size_t(t) * H + i] += wt * eo[i];
            }
          }
        }
        // Ungated shared_experts
        const U32 sf = static_cast<U32>(cfg.shared_expert_intermediate_size);
        if (sf > 0) {
          auto sg = matmul_nt(xm, w.at(lp + "mlp.shared_experts.gate_proj"), T,
                              sf, H);
          auto su = matmul_nt(xm, w.at(lp + "mlp.shared_experts.up_proj"), T,
                              sf, H);
          std::vector<float> sp(sg.size());
          for (std::size_t i = 0; i < sg.size(); ++i) {
            sp[i] = (sg[i] / (1.0F + std::exp(-sg[i]))) * su[i];
          }
          auto so = matmul_nt(sp, w.at(lp + "mlp.shared_experts.down_proj"), T,
                              H, sf);
          for (std::size_t i = 0; i < mlp_delta.size(); ++i) {
            mlp_delta[i] += so[i];
          }
        }
      }
      for (std::size_t i = 0; i < hidden.size(); ++i) {
        hidden[i] += mlp_delta[i];
      }
    }

    auto fn = rmsnorm(hidden, w.at("model.norm.weight"), T, H, eps);
    std::span<const float> last_h(fn.data() + std::size_t(T - 1U) * H, H);
    return matmul_nt(last_h, w.at("lm_head.weight"), 1, V, H);
  }
};

struct ParityStats {
  double cos_sim = 0.0;
  float max_abs_err = 0.0F;
  U32 argmax_a = 0;
  U32 argmax_b = 0;
};

ParityStats compare_logits(std::span<const float> a, std::span<const float> b) {
  require(a.size() == b.size() && !a.empty(), "logit length mismatch");
  double dot = 0.0, na = 0.0, nb = 0.0;
  float max_err = 0.0F;
  U32 ia = 0, ib = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite logits");
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
    max_err = std::max(max_err, std::abs(a[i] - b[i]));
    if (a[i] > a[ia])
      ia = static_cast<U32>(i);
    if (b[i] > b[ib])
      ib = static_cast<U32>(i);
  }
  const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
  return {cos, max_err, ia, ib};
}

struct BuiltFixture {
  std::filesystem::path dir;
  std::filesystem::path artifact_path;
  std::filesystem::path config_path;
  QwenModelConfig config;
  std::map<std::string, std::vector<float>> ref_weights;
};

BuiltFixture create_deepseek_fixture(const std::filesystem::path &dir,
                                     bool quantized_mivfp4e,
                                     U32 q_lora_rank,
                                     bool rope_interleaved) {
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  constexpr U32 H = 128;
  constexpr U32 DF = 128;
  constexpr U32 MF = 64;
  constexpr U32 SF = 64;
  constexpr U32 V = 96;
  constexpr U32 NH = 4;
  constexpr U32 KV_RANK = 64;
  constexpr U32 D_NOPE = 32;
  constexpr U32 D_ROPE = 16;
  constexpr U32 D_V = 32;
  constexpr U32 E = 4;
  constexpr U32 TOPK = 2;
  constexpr U32 L = 2;
  constexpr U32 FIRST_K = 1;

  Json cfg_json = {
      {"model_type", "deepseek_v3"},
      {"hidden_size", H},
      {"intermediate_size", DF},
      {"moe_intermediate_size", MF},
      {"shared_expert_intermediate_size", SF},
      {"num_hidden_layers", L},
      {"first_k_dense_replace", FIRST_K},
      {"vocab_size", V},
      {"num_attention_heads", NH},
      {"num_key_value_heads", NH},
      {"kv_lora_rank", KV_RANK},
      {"qk_nope_head_dim", D_NOPE},
      {"qk_rope_head_dim", D_ROPE},
      {"v_head_dim", D_V},
      {"n_routed_experts", E},
      {"n_shared_experts", 1},
      {"num_experts_per_tok", TOPK},
      {"scoring_func", "sigmoid"},
      {"n_group", 2},
      {"topk_group", 1},
      {"routed_scaling_factor", 2.5},
      {"norm_topk_prob", true},
      {"rms_norm_eps", 1e-6},
      {"rope_theta", 10000.0},
      {"rope_interleaved", rope_interleaved},
      {"tie_word_embeddings", false},
  };
  if (q_lora_rank > 0) {
    cfg_json["q_lora_rank"] = q_lora_rank;
  }
  const auto cfg_path = dir / "config.json";
  write_text_file(cfg_path, cfg_json.dump(2));

  MlaArtifactBuilder b;
  U32 seed = quantized_mivfp4e ? 7001U : 3001U;
  b.add_bf16("model.embed_tokens.weight", {V, H},
             make_det_vec(U64(V) * H, seed++, 0.0F, 0.20F), "embedding");
  b.add_bf16("model.norm.weight", {H},
             make_det_vec(H, seed++, 1.0F, 0.15F));
  if (quantized_mivfp4e) {
    b.add_oq8_lane_v2("lm_head.weight", V, H,
                      make_det_vec(U64(V) * H, seed++, 0.0F, 0.12F),
                      "lm_head", /*apply_fwht64=*/false);
  } else {
    b.add_bf16("lm_head.weight", {V, H},
               make_det_vec(U64(V) * H, seed++, 0.0F, 0.12F), "lm_head");
  }

  auto add_proj = [&](const std::string &name, U32 n, U32 k,
                      const std::string &use, bool protect_q8,
                      bool fwht64) {
    auto vals = make_det_vec(U64(n) * k, seed++, 0.0F, 0.10F);
    if (!quantized_mivfp4e) {
      b.add_bf16(name, {n, k}, vals, use);
    } else if (protect_q8) {
      b.add_oq8_lane_v2(name, n, k, vals, use, fwht64);
    } else {
      b.add_mivfp4_gauss_lane_v2(name, n, k, vals, use, fwht64);
    }
  };

  for (U32 li = 0; li < L; ++li) {
    const std::string lp = "model.layers." + std::to_string(li) + ".";
    b.add_bf16(lp + "input_layernorm.weight", {H},
               make_det_vec(H, seed++, 1.0F, 0.15F));
    b.add_bf16(lp + "post_attention_layernorm.weight", {H},
               make_det_vec(H, seed++, 1.0F, 0.15F));
    const std::string ap = lp + "self_attn.";
    if (q_lora_rank > 0) {
      add_proj(ap + "q_a_proj", q_lora_rank, H, "mla_q_a", /*protect_q8=*/true,
               /*fwht64=*/false);
      b.add_bf16(ap + "q_a_layernorm.weight", {q_lora_rank},
                 make_det_vec(q_lora_rank, seed++, 1.0F, 0.10F));
      add_proj(ap + "q_b_proj", NH * (D_NOPE + D_ROPE), q_lora_rank, "mla_q_b",
               /*protect_q8=*/false, /*fwht64=*/true);
    } else {
      add_proj(ap + "q_proj", NH * (D_NOPE + D_ROPE), H, "attention_q",
               /*protect_q8=*/false, /*fwht64=*/true);
    }
    add_proj(ap + "kv_a_proj_with_mqa", KV_RANK + D_ROPE, H, "mla_kv_a",
             /*protect_q8=*/true, /*fwht64=*/false);
    b.add_bf16(ap + "kv_a_layernorm.weight", {KV_RANK},
               make_det_vec(KV_RANK, seed++, 1.0F, 0.10F));
    // kv_b_proj is NEVER FWHT-64 rotated (preserves Decode Matrix Absorption!).
    add_proj(ap + "kv_b_proj", NH * (D_NOPE + D_V), KV_RANK, "mla_kv_b",
             /*protect_q8=*/false, /*fwht64=*/false);
    add_proj(ap + "o_proj", H, NH * D_V, "attention_o", /*protect_q8=*/false,
             /*fwht64=*/true);

    const std::string mp = lp + "mlp.";
    if (li < FIRST_K) {
      add_proj(mp + "gate_proj", DF, H, "mlp_gate", false, true);
      add_proj(mp + "up_proj", DF, H, "mlp_up", false, true);
      add_proj(mp + "down_proj", H, DF, "mlp_down", false, true);
    } else {
      add_proj(mp + "gate", E, H, "moe_router", /*protect_q8=*/true, false);
      b.add_bf16(mp + "gate.e_score_correction_bias", {E},
                 make_det_vec(E, seed++, 0.0F, 0.25F));
      if (quantized_mivfp4e) {
        b.add_mivfp4_gauss_experts_3d(
            mp + "experts.gate_proj", E, MF, H,
            make_det_vec(U64(E) * MF * H, seed++, 0.0F, 0.10F), true);
        b.add_mivfp4_gauss_experts_3d(
            mp + "experts.up_proj", E, MF, H,
            make_det_vec(U64(E) * MF * H, seed++, 0.0F, 0.10F), true);
        b.add_mivfp4_gauss_experts_3d(
            mp + "experts.down_proj", E, H, MF,
            make_det_vec(U64(E) * H * MF, seed++, 0.0F, 0.10F), true);
      } else {
        b.add_bf16(mp + "experts.gate_proj", {E, MF, H},
                   make_det_vec(U64(E) * MF * H, seed++, 0.0F, 0.10F));
        b.add_bf16(mp + "experts.up_proj", {E, MF, H},
                   make_det_vec(U64(E) * MF * H, seed++, 0.0F, 0.10F));
        b.add_bf16(mp + "experts.down_proj", {E, H, MF},
                   make_det_vec(U64(E) * H * MF, seed++, 0.0F, 0.10F));
      }
      add_proj(mp + "shared_experts.gate_proj", SF, H, "moe_shared_mlp_gate",
               false, true);
      add_proj(mp + "shared_experts.up_proj", SF, H, "moe_shared_mlp_up",
               false, true);
      add_proj(mp + "shared_experts.down_proj", H, SF, "moe_shared_mlp_down",
               false, true);
    }
  }

  const auto art_path = dir / "model.miv";
  const auto bytes =
      b.serialize(quantized_mivfp4e ? "mivfp4e" : "direct_bf16",
                  quantized_mivfp4e);
  write_binary_file(art_path, bytes);
  auto cfg = load_qwen_model_config(cfg_path);
  return {dir, art_path, cfg_path, std::move(cfg), std::move(b.ref_weights)};
}

void run_mla_case(const MetalContext &ctx,
                  const std::filesystem::path &metallibs,
                  const std::filesystem::path &dir,
                  std::string_view label,
                  bool quantized_mivfp4e,
                  U32 q_lora_rank,
                  bool rope_interleaved) {
  auto fx =
      create_deepseek_fixture(dir, quantized_mivfp4e, q_lora_rank, rope_interleaved);
  ArtifactModel art = ArtifactModel::open(fx.artifact_path, /*verify_payload=*/true);
  reconcile_qwen_config_with_artifact(fx.config, art);
  require(fx.config.is_mla, "reconciled config must have is_mla=true");
  require(fx.config.mla_attention_layers() == 2,
          "expected 2 mla_attention layers");
  require(fx.config.first_k_dense_replace == 1,
          "expected first_k_dense_replace == 1");
  require(fx.config.moe_scoring_func == "sigmoid",
          "expected DeepSeek sigmoid scoring_func");

  MaterializedModel mat =
      materialize_model(art, plan_model_materialization(art, ctx), ctx);
  constexpr U32 kMaxCtx = 64U;
  QwenLayerCatalog cat = build_qwen_layer_catalog(art, fx.config, kMaxCtx);
  require(cat.stats().mla_attention_layers == 2U, "catalog MLA count mismatch");
  require(cat.stats().dense_mlp_layers == 1U, "catalog dense count mismatch");
  require(cat.stats().moe_mlp_layers == 1U, "catalog MoE count mismatch");

  QwenForward fwd(ctx, mat, cat, fx.config, kMaxCtx, metallibs);
  GpuSamplingOptions samp{};
  samp.temperature = 0.0F;
  samp.top_k = 1U;

  std::vector<U32> prompt(32U);
  for (U32 i = 0; i < 32U; ++i) {
    prompt[i] = (i * 7U + 3U) % U32(fx.config.vocab_size);
  }

  // 1) CPU FP32 reference vs GPU Prefill (T=32, expanded W4A8/BF16 path)
  const U32 V = U32(fx.config.vocab_size);
  auto last_v = [&](const std::vector<float> &all) -> std::span<const float> {
    require(all.size() >= V && (all.size() % V) == 0U,
            "unexpected logits buffer size: " + std::to_string(all.size()));
    return std::span<const float>(all).last(V);
  };
  DeepSeekCpuRef cpu{fx.config, fx.ref_weights};
  const auto cpu_logits = cpu.forward_last_logits(prompt);
  const auto prefill_res = fwd.run(prompt, samp, /*inspect_tensors=*/true);
  const auto prefill_last = last_v(prefill_res.logits);
  const auto st_cpu = compare_logits(cpu_logits, prefill_last);
  std::cout << "[" << label << "] Prefill(T=32) vs CPU FP32: cos="
            << std::fixed << std::setprecision(6) << st_cpu.cos_sim
            << " max_err=" << st_cpu.max_abs_err
            << " top1=" << st_cpu.argmax_a << "/" << st_cpu.argmax_b << "\n";
  require(st_cpu.cos_sim > 0.9985,
          std::string(label) + ": Prefill vs CPU cosine similarity too low");
  require(st_cpu.max_abs_err < 0.10F,
          std::string(label) + ": Prefill vs CPU max_abs_err too large");
  require(st_cpu.argmax_a == st_cpu.argmax_b,
          std::string(label) + ": Prefill vs CPU argmax mismatch");

  // 2) Token-by-Token Decode (T=1 x 32 via Matrix Absorption + Compressed Latent KV Cache)
  fwd.reset();
  QwenForwardResult dec_res;
  for (U32 i = 0; i < 32U; ++i) {
    const std::array<U32, 1> one{prompt[i]};
    dec_res = fwd.run(one, samp, /*inspect_tensors=*/(i == 31U));
  }
  const auto dec_last = last_v(dec_res.logits);
  const auto st_abs = compare_logits(prefill_last, dec_last);
  std::cout << "[" << label << "] Decode-MatrixAbsorption(T=1x32) vs Prefill(T=32): cos="
            << std::fixed << std::setprecision(6) << st_abs.cos_sim
            << " max_err=" << st_abs.max_abs_err
            << " top1=" << st_abs.argmax_a << "/" << st_abs.argmax_b << "\n";
  require(st_abs.cos_sim > 0.9990,
          std::string(label) + ": Matrix Absorption vs Prefill cosine too low");
  require(st_abs.max_abs_err < 0.08F,
          std::string(label) + ": Matrix Absorption vs Prefill max_err too large");
  require(st_abs.argmax_a == st_abs.argmax_b,
          std::string(label) + ": Matrix Absorption vs Prefill argmax mismatch");

  // 3) Multi-chunk Continuation (24 + 8) + Checkpoint/Restore on Compressed Latent KV Cache
  fwd.reset();
  static_cast<void>(fwd.run(std::span<const U32>(prompt).first(24U), samp, false));
  auto ckpt = fwd.checkpoint();
  const auto cont_res =
      fwd.run(std::span<const U32>(prompt).subspan(24U, 8U), samp, true);
  const auto st_cont = compare_logits(prefill_last, last_v(cont_res.logits));
  require(st_cont.cos_sim > 0.9990 && st_cont.argmax_a == st_cont.argmax_b,
          std::string(label) + ": Continuation chunk mismatch");

  // Restore back to pos=24 and replay last 8 tokens 1-by-1 -> must match!
  fwd.restore(ckpt);
  QwenForwardResult restored_res;
  for (U32 i = 24U; i < 32U; ++i) {
    const std::array<U32, 1> one{prompt[i]};
    restored_res = fwd.run(one, samp, /*inspect_tensors=*/(i == 31U));
  }
  const auto st_rst = compare_logits(dec_last, last_v(restored_res.logits));
  std::cout << "[" << label << "] Checkpoint/Restore(pos=24->32): cos="
            << std::fixed << std::setprecision(6) << st_rst.cos_sim
            << " max_err=" << st_rst.max_abs_err << "\n";
  require(st_rst.cos_sim > 0.9998 && st_rst.max_abs_err < 0.02F,
          std::string(label) + ": Checkpoint/Restore mismatch");
  fwd.release(ckpt);
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc >= 2, "usage: omlx_m5_deepseek_mla_tests <metallib_dir>");
    const std::filesystem::path metallibs(argv[1]);
    MetalContext ctx = MetalContext::create();
    const auto tmp_root =
        std::filesystem::temp_directory_path() /
        ("omlx_m5_deepseek_mla_" + std::to_string(static_cast<long>(::getpid())));

    // Case 1: DeepSeek-V3 Direct BF16 (q_lora_rank=64, interleaved RoPE, first_k_dense_replace=1, Sigmoid+Bias+GroupedTopK)
    run_mla_case(ctx, metallibs, tmp_root / "bf16_v3", "BF16_DeepSeekV3",
                 /*quantized_mivfp4e=*/false, /*q_lora_rank=*/64U,
                 /*rope_interleaved=*/true);

    // Case 2: DeepSeek-V3 mivfp4e (.miv v2.1 mivfp4_gauss pi64 + Q8 bottlenecks + FWHT64 + unrotated kv_b_proj Matrix Absorption!)
    run_mla_case(ctx, metallibs, tmp_root / "mivfp4e_v3", "MIVFP4e_DeepSeekV3",
                 /*quantized_mivfp4e=*/true, /*q_lora_rank=*/64U,
                 /*rope_interleaved=*/true);

    // Case 3: DeepSeek-V2-Lite style (q_lora_rank=0, half-split RoPE, mivfp4e)
    run_mla_case(ctx, metallibs, tmp_root / "mivfp4e_noq", "MIVFP4e_NoQLora",
                 /*quantized_mivfp4e=*/true, /*q_lora_rank=*/0U,
                 /*rope_interleaved=*/false);

    std::filesystem::remove_all(tmp_root);
    std::cout << "ALL DEEPSEEK MLA GPU TESTS PASSED!\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << "FAIL: " << ex.what() << "\n";
    return 1;
  }
}
