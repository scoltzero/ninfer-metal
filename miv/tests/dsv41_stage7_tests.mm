// [MODEL:DeepSeek-V4.1-Flash] Stage 7 GPU-Resident MIVT2.5e + DSpark + Engram
// End-to-End Parity Unit Suite & M5 Ultra 763B Certification Driver.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "omlx_m5/artifact.h"
#include "omlx_m5/deepseek_engram.h"
#include "omlx_m5/deepseek_v41_backend.h"
#include "omlx_m5/deepseek_v41_forward.h"
#include "omlx_m5/deepseek_v41_mivt.h"
#include "omlx_m5/engine.h"
#include "omlx_m5/uma_memory_arbiter.h"
#include "omlx_m5/vision.h"

#include <nlohmann/json.hpp>

#include <mach/mach.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

using Json = nlohmann::json;

namespace {

using namespace omlx::m5;
using namespace omlx::m5::dsv41;

constexpr std::uint64_t kGiB = 1ULL << 30;

void require(bool cond, const std::string &msg) {
  if (!cond) {
    throw std::runtime_error(msg);
  }
}

struct TempDirCleanup {
  std::filesystem::path dir;
  ~TempDirCleanup() {
    if (!dir.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  }
};

struct HostVmCounters {
  std::uint64_t phys_footprint = 0;
  std::uint64_t resident_size = 0;
  std::uint64_t compressions = 0;
  std::uint64_t decompressions = 0;
  std::uint64_t swapins = 0;
  std::uint64_t swapouts = 0;
};

HostVmCounters sample_vm_counters() {
  HostVmCounters out{};
  task_vm_info_data_t vm{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&vm), &count) == KERN_SUCCESS) {
    out.phys_footprint = vm.phys_footprint;
    out.resident_size = vm.resident_size;
  }
  vm_statistics64_data_t hvm{};
  mach_msg_type_number_t hcount = HOST_VM_INFO64_COUNT;
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                        reinterpret_cast<host_info64_t>(&hvm),
                        &hcount) == KERN_SUCCESS) {
    out.compressions = hvm.compressions;
    out.decompressions = hvm.decompressions;
    out.swapins = hvm.swapins;
    out.swapouts = hvm.swapouts;
  }
  return out;
}

double fp16_bits_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t s = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
  const std::uint32_t e = (h >> 10U) & 0x1FU;
  const std::uint32_t m = h & 0x03FFU;
  std::uint32_t fbits = 0U;
  if (e == 0U) {
    if (m == 0U) {
      fbits = s;
    } else {
      std::uint32_t em = m;
      int shift = -14;
      while ((em & 0x0400U) == 0U) {
        em <<= 1U;
        --shift;
      }
      em &= 0x03FFU;
      fbits = s | (static_cast<std::uint32_t>(shift + 127) << 23U) | (em << 13U);
    }
  } else if (e == 31U) {
    fbits = s | 0x7F800000U | (m << 13U);
  } else {
    fbits = s | ((e + 112U) << 23U) | (m << 13U);
  }
  return static_cast<double>(std::bit_cast<float>(fbits));
}

std::uint16_t f32_to_fp16_bits(float val) noexcept {
  const std::uint32_t x = std::bit_cast<std::uint32_t>(val);
  const std::uint16_t sign = static_cast<std::uint16_t>((x >> 16U) & 0x8000U);
  const std::int32_t exp = static_cast<std::int32_t>((x >> 23U) & 0xFFU) - 127 + 15;
  const std::uint32_t mant = x & 0x007FFFFFU;
  if (exp <= 0) {
    return sign;
  }
  if (exp >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  return static_cast<std::uint16_t>(
      sign | (static_cast<std::uint16_t>(exp) << 10U) |
      static_cast<std::uint16_t>(mant >> 13U));
}

double cosine_sim(std::span<const float> a, std::span<const float> b) {
  require(a.size() == b.size(), "cosine_sim size mismatch");
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double va = static_cast<double>(a[i]);
    const double vb = static_cast<double>(b[i]);
    if (!std::isfinite(va) || !std::isfinite(vb)) {
      return -1.0;
    }
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  if (na == 0.0 && nb == 0.0) return 1.0;
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

// Minimal CRC32 + SHA256 for writing valid v2 .miv files in unit mode
std::uint32_t crc32_bytes(std::span<const std::byte> data) {
  std::uint32_t crc = 0xFFFFFFFFU;
  for (std::byte b : data) {
    crc ^= static_cast<std::uint8_t>(b);
    for (int i = 0; i < 8; ++i) {
      crc = (crc >> 1U) ^ ((crc & 1U) ? 0xEDB88320U : 0U);
    }
  }
  return ~crc;
}

std::string hex_crc32(std::uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%08x", v);
  return std::string(buf);
}

std::uint16_t f32_to_bf16(float v) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
    return static_cast<std::uint16_t>((bits >> 16U) | 0x0040U);
  }
  const std::uint32_t lsb = (bits >> 16U) & 1U;
  return static_cast<std::uint16_t>((bits + 0x7FFFU + lsb) >> 16U);
}

std::uint16_t f32_to_f16(float v) noexcept {
  const std::uint32_t x = std::bit_cast<std::uint32_t>(v);
  const std::uint32_t sign = (x >> 16U) & 0x8000U;
  std::int32_t exp = static_cast<std::int32_t>((x >> 23U) & 0xFFU) - 127 + 15;
  std::uint32_t mant = x & 0x7FFFFFU;
  if (exp <= 0) return static_cast<std::uint16_t>(sign);
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00U);
  return static_cast<std::uint16_t>(
      sign | (static_cast<std::uint32_t>(exp) << 10U) | (mant >> 13U));
}

void append_u32(std::vector<std::byte> &out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) {
    out.push_back(static_cast<std::byte>((v >> (i * 8)) & 0xFFU));
  }
}

void append_u64(std::vector<std::byte> &out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    out.push_back(static_cast<std::byte>((v >> (i * 8)) & 0xFFU));
  }
}

struct PlaneSpec {
  std::string kind;
  std::vector<std::byte> data;
};

struct ObjSpec {
  std::string name;
  std::string format;
  std::string layout;
  std::string input_transform = "none";
  std::string use = "linear";
  std::string component = "text";
  std::uint64_t padded_k = 0;
  std::vector<std::uint64_t> shape;
  std::vector<PlaneSpec> planes;
};

// Note: CommonCrypto SHA256 isn't needed if verify_payload checks CRC32 first or we use CF/CommonCrypto.
// Wait: ArtifactModel::open(..., verify_payload=true) checks SHA256! Import CommonCrypto on Darwin.
} // namespace

#include <CommonCrypto/CommonDigest.h>

namespace {

std::string sha256_hex_cc(std::span<const std::byte> data) {
  std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
  CC_SHA256(data.data(), static_cast<CC_LONG>(data.size()), digest.data());
  static constexpr std::string_view kHex = "0123456789abcdef";
  std::string out;
  out.reserve(64);
  for (unsigned char c : digest) {
    out.push_back(kHex[c >> 4U]);
    out.push_back(kHex[c & 0x0FU]);
  }
  return out;
}

void write_miv_v2(const std::filesystem::path &path,
                  const std::vector<ObjSpec> &specs,
                  std::uint32_t container_flags = 0U) {
  std::vector<std::byte> payload;
  auto align_p = [&](std::size_t a) {
    while (payload.size() % a != 0U) {
      payload.push_back(std::byte{0});
    }
  };
  Json objs = Json::array();
  Json bindings = Json::array();
  for (std::size_t i = 0; i < specs.size(); ++i) {
    const auto &s = specs[i];
    align_p(256U);
    const std::uint64_t obj_off = payload.size();
    Json pl_arr = Json::array();
    std::vector<std::byte> obj_concat;
    for (const auto &pl : s.planes) {
      align_p(256U);
      const std::uint64_t po = payload.size();
      payload.insert(payload.end(), pl.data.begin(), pl.data.end());
      obj_concat.insert(obj_concat.end(), pl.data.begin(), pl.data.end());
      const std::span<const std::byte> pspan(pl.data.data(), pl.data.size());
      pl_arr.push_back({
          {"alignment", 256},
          {"bytes", pl.data.size()},
          {"crc32", hex_crc32(crc32_bytes(pspan))},
          {"kind", pl.kind},
          {"offset", po},
          {"sha256", sha256_hex_cc(pspan)},
      });
    }
    const std::uint64_t obj_end = payload.size();
    const std::uint64_t obj_bytes = obj_end - obj_off;
    Json obj_j = {
        {"component", s.component},
        {"format", s.format},
        {"id", i},
        {"input_transform", s.input_transform},
        {"layout", s.layout},
        {"name", s.name},
        {"object_bytes", obj_bytes},
        {"object_offset", obj_off},
        {"object_sha256", sha256_hex_cc(std::span<const std::byte>(
                              payload.data() + obj_off, obj_bytes))},
        {"padded_k", s.padded_k},
        {"planes", pl_arr},
        {"shape", s.shape},
        {"source_tensors", Json::array({s.name})},
    };
    objs.push_back(std::move(obj_j));

    if (!s.format.starts_with("direct_") && s.shape.size() >= 2U) {
      Json lead = Json::array();
      for (std::size_t li = 0; li + 2U < s.shape.size(); ++li) {
        lead.push_back(s.shape[li]);
      }
      bindings.push_back({
          {"activation_policy", "A16Only"},
          {"format", s.format},
          {"in_features", s.shape.back()},
          {"leading_shape", lead},
          {"name", s.name},
          {"object_id", i},
          {"out_features", s.shape[s.shape.size() - 2U]},
          {"use", s.use},
      });
    }
  }
  const Json manifest = {
      {"bindings", bindings},
      {"container_flags", container_flags},
      {"container_version", 2},
      {"model",
       {{"source_profile", "mivt_v25e"},
        {"source_repo", "test/dsv41_stage7"},
        {"source_revision", "r1"}}},
      {"objects", objs},
      {"payload_bytes", payload.size()},
      {"schema", std::string(kArtifactSchemaV2)},
      {"views", Json::array()},
  };
  const std::string mstr = manifest.dump();
  const auto mbytes =
      std::as_bytes(std::span<const char>(mstr.data(), mstr.size()));
  const std::uint64_t po =
      ((64ULL + mbytes.size() + kPayloadAlignment - 1ULL) / kPayloadAlignment) *
      kPayloadAlignment;

  std::vector<std::byte> file;
  for (char c : kArtifactMagic) file.push_back(static_cast<std::byte>(c));
  append_u32(file, 2U);
  append_u32(file, 64U);
  append_u64(file, 64ULL);
  append_u64(file, mbytes.size());
  append_u64(file, po);
  append_u64(file, payload.size());
  append_u32(file, static_cast<std::uint32_t>(specs.size()));
  append_u32(file, crc32_bytes(mbytes));
  append_u32(file,
             crc32_bytes(std::span<const std::byte>(file.data(), 56U)));
  append_u32(file, container_flags);
  file.insert(file.end(), mbytes.begin(), mbytes.end());
  file.resize(static_cast<std::size_t>(po), std::byte{0});
  file.insert(file.end(), payload.begin(), payload.end());

  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs) throw std::runtime_error("Cannot create miv: " + path.string());
  ofs.write(reinterpret_cast<const char *>(file.data()),
            static_cast<std::streamsize>(file.size()));
}

ObjSpec make_direct_obj(std::string name, std::vector<std::uint64_t> shape,
                        bool is_f32, std::string comp, std::mt19937 &rng,
                        float scale = 0.25F) {
  std::uint64_t elems = 1;
  for (auto d : shape) elems *= d;
  std::normal_distribution<float> dist(0.0F, scale);
  std::vector<std::byte> raw(elems * (is_f32 ? 4ULL : 2ULL));
  for (std::uint64_t i = 0; i < elems; ++i) {
    float v = dist(rng);
    if (name.find("norm") != std::string::npos ||
        (name.find("hc_") != std::string::npos && name.find("_scale") != std::string::npos)) {
      v = is_f32 ? 0.5F : (0.8F + 0.2F * std::sin(static_cast<float>(i)));
    }
    if (is_f32) {
      std::memcpy(raw.data() + i * 4ULL, &v, 4ULL);
    } else {
      const std::uint16_t b = f32_to_bf16(v);
      std::memcpy(raw.data() + i * 2ULL, &b, 2ULL);
    }
  }
  return ObjSpec{
      .name = std::move(name),
      .format = is_f32 ? "direct_f32_v1" : "direct_bf16_v1",
      .layout = "contiguous_le_v1",
      .input_transform = "none",
      .use = "direct",
      .component = std::move(comp),
      .padded_k = 0,
      .shape = std::move(shape),
      .planes = {{.kind = "data", .data = std::move(raw)}},
  };
}

ObjSpec make_q8_obj(std::string name, std::uint64_t rows, std::uint64_t cols,
                    std::string comp, std::mt19937 &rng, float scale_sd = 0.04F) {
  const std::uint64_t pk = ((cols + 127ULL) / 128ULL) * 128ULL;
  const std::uint64_t groups = pk / 64ULL;
  std::vector<std::byte> code(rows * pk);
  std::vector<std::byte> scale(rows * groups * 2ULL);
  std::vector<std::byte> bias(rows * groups * 2ULL);
  std::uniform_int_distribution<int> qdist(0, 255);
  std::normal_distribution<float> sdist(scale_sd, scale_sd * 0.25F);
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t c = 0; c < cols; ++c) {
      code[r * pk + c] = static_cast<std::byte>(qdist(rng));
    }
    for (std::uint64_t g = 0; g < groups; ++g) {
      const float sc =
          (g * 64ULL < cols)
              ? (std::max(1.0e-4F, std::fabs(sdist(rng))) / 128.0F)
              : 0.0F;
      const float bi = (g * 64ULL < cols) ? (-128.0F * sc) : 0.0F;
      const std::uint16_t sb = f32_to_bf16(sc);
      const std::uint16_t bb = f32_to_bf16(bi);
      std::memcpy(scale.data() + (r * groups + g) * 2ULL, &sb, 2ULL);
      std::memcpy(bias.data() + (r * groups + g) * 2ULL, &bb, 2ULL);
    }
  }
  return ObjSpec{
      .name = std::move(name),
      .format = "oq_affine_q8_g64_bf16_v1",
      .layout = "oq_rowsplit_k128_v1",
      .input_transform = "none",
      .use = "linear",
      .component = std::move(comp),
      .padded_k = pk,
      .shape = {rows, cols},
      .planes = {{"code", std::move(code)},
                 {"scale", std::move(scale)},
                 {"bias", std::move(bias)}},
  };
}

ObjSpec make_mivfp4_obj(std::string name, std::uint64_t rows, std::uint64_t cols,
                        std::string comp, std::mt19937 &rng,
                        float scale_v = 0.02F) {
  const std::uint64_t bn = (rows >= 65536ULL) ? 32ULL : 16ULL;
  const std::uint64_t pn = ((rows + bn - 1ULL) / bn) * bn;
  const std::uint64_t pk = ((cols + 63ULL) / 64ULL) * 64ULL;
  const std::uint64_t groups = pk / 64ULL;
  const std::uint64_t tiles_n = pn / bn;
  std::vector<std::byte> codes(tiles_n * groups * bn * 32ULL);
  std::vector<std::byte> ms(groups * pn * 4ULL);
  std::uniform_int_distribution<int> bdist(0, 255);
  for (auto &b : codes) b = static_cast<std::byte>(bdist(rng));
  for (std::uint64_t g = 0; g < groups; ++g) {
    for (std::uint64_t r = 0; r < pn; ++r) {
      const std::uint16_t sc16 = f32_to_bf16(r < rows ? scale_v : 0.0F);
      const std::uint32_t pack =
          static_cast<std::uint32_t>(sc16) |
          (0x2222U << 16U); // sub_scales = 2
      std::memcpy(ms.data() + (g * pn + r) * 4ULL, &pack, 4ULL);
    }
  }
  return ObjSpec{
      .name = std::move(name),
      .format = "mivfp4_gauss_g64_s16_v1",
      .layout = "mivfp4_nax_lane_g64_v2",
      .input_transform = "fwht64",
      .use = "linear",
      .component = std::move(comp),
      .padded_k = pk,
      .shape = {rows, cols},
      .planes = {{"nax_codes", std::move(codes)}, {"nax_ms", std::move(ms)}},
  };
}

ObjSpec make_mivt_experts_obj(std::string name, MivtFormatId fmt,
                              std::uint64_t num_experts, std::uint64_t rows,
                              std::uint64_t cols, std::string comp,
                              std::mt19937 &rng,
                              const std::vector<std::byte> *shared_isign = nullptr) {
  const std::uint64_t nt = rows / 16ULL;
  const std::uint64_t kt = cols / 16ULL;
  const std::uint32_t wpt = mivt_words_per_tile(fmt);
  std::vector<std::byte> words(num_experts * nt * kt * wpt * 4ULL);
  std::vector<std::byte> rscale(num_experts * rows * 2ULL);
  std::vector<std::byte> isign(num_experts * (cols / 8ULL));
  std::vector<std::byte> osign(num_experts * (rows / 8ULL));
  std::uniform_int_distribution<int> bdist(0, 255);
  for (auto &b : words) b = static_cast<std::byte>(bdist(rng));
  for (std::uint64_t i = 0; i < num_experts * rows; ++i) {
    const std::uint16_t rs = f32_to_f16(0.03F);
    std::memcpy(rscale.data() + i * 2ULL, &rs, 2ULL);
  }
  if (shared_isign != nullptr) {
    isign = *shared_isign;
  } else {
    const std::uint64_t row_b = cols / 8ULL;
    for (std::uint64_t c = 0; c < row_b; ++c) {
      isign[c] = static_cast<std::byte>(bdist(rng));
    }
    for (std::uint64_t e = 1; e < num_experts; ++e) {
      std::copy_n(isign.data(), row_b, isign.data() + e * row_b);
    }
  }
  for (auto &b : osign) b = static_cast<std::byte>(bdist(rng));
  return ObjSpec{
      .name = std::move(name),
      .format = std::string(mivt_format_name(fmt)),
      .layout = "mivt_expert_tile16_q4_v1",
      .input_transform = "rht64",
      .use = "moe_experts",
      .component = std::move(comp),
      .padded_k = cols,
      .shape = {num_experts, rows, cols},
      .planes = {{"tq_words", std::move(words)},
                 {"tq_rscale", std::move(rscale)},
                 {"tq_isign", std::move(isign)},
                 {"tq_osign", std::move(osign)}},
  };
}

std::vector<float> load_direct_flat(const ArtifactModel &art,
                                    const ArtifactObject &obj) {
  const auto bytes = art.plane_bytes(obj, art.plane(obj, "data"));
  if (obj.format == "direct_f32_v1" || obj.format == "direct_fp32_v1") {
    std::vector<float> out(bytes.size() / sizeof(float));
    std::memcpy(out.data(), bytes.data(), out.size() * sizeof(float));
    return out;
  }
  if (obj.format == "direct_bf16_v1") {
    const std::size_t n = bytes.size() / 2U;
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) {
      std::uint16_t b = 0U;
      std::memcpy(&b, bytes.data() + i * 2U, 2U);
      const std::uint32_t u = static_cast<std::uint32_t>(b) << 16U;
      out[i] = std::bit_cast<float>(u);
    }
    return out;
  }
  throw std::runtime_error("Expected direct_* format for " + obj.name);
}

// Decode a single ArtifactModel 2D or 3D object into row-major float weights for forward_backbone
LinearWeight load_cpu_lin(const ArtifactModel &art, std::string_view name) {
  const auto &obj = art.object(name);
  LinearWeight lw;
  lw.out_features = static_cast<std::int32_t>(obj.shape.at(0));
  lw.in_features = static_cast<std::int32_t>(obj.shape.at(1));
  if (obj.format.starts_with("direct_")) {
    lw.weight = load_direct_flat(art, obj);
    return lw;
  }
  lw.weight.resize(static_cast<std::size_t>(lw.out_features) * lw.in_features);
  for (std::int32_t r = 0; r < lw.out_features; ++r) {
    const auto row = art.decode_weight_row(
        obj, static_cast<std::uint64_t>(r), 0ULL,
        static_cast<std::uint64_t>(lw.in_features), true);
    std::copy(row.begin(), row.end(),
              lw.weight.begin() +
                  static_cast<std::ptrdiff_t>(r) * lw.in_features);
  }
  return lw;
}

std::vector<float> load_cpu_vec(const ArtifactModel &art, std::string_view name) {
  const auto &obj = art.object(name);
  if (obj.format.starts_with("direct_")) {
    return load_direct_flat(art, obj);
  }
  return load_cpu_lin(art, name).weight;
}

ExpertWeights load_cpu_exp3d(const ArtifactModel &art, std::string_view pfx,
                             std::int32_t eid) {
  ExpertWeights ex;
  auto load_slice = [&](std::string_view suffix) {
    const auto &obj = art.object(std::string(pfx) + std::string(suffix));
    const std::uint64_t rows = obj.shape[1];
    const std::uint64_t cols = obj.shape[2];
    LinearWeight lw;
    lw.out_features = static_cast<std::int32_t>(rows);
    lw.in_features = static_cast<std::int32_t>(cols);
    lw.weight.resize(rows * cols);
    for (std::uint64_t r = 0; r < rows; ++r) {
      const auto row = art.decode_weight_row(
          obj, static_cast<std::uint64_t>(eid) * rows + r, 0ULL, cols, true);
      std::copy(row.begin(), row.end(),
                lw.weight.begin() + static_cast<std::ptrdiff_t>(r * cols));
    }
    return lw;
  };
  ex.w1 = load_slice(".w1");
  ex.w2 = load_slice(".w2");
  ex.w3 = load_slice(".w3");
  return ex;
}

void write_tiny_engram_miv(const std::filesystem::path &path,
                           std::uint32_t num_emb, std::uint32_t head_dim,
                           std::mt19937 &rng,
                           std::vector<std::uint8_t> &raw_out) {
  const std::uint64_t rb =
      engram_row_bytes(head_dim, EngramRowFormat::fp8_e4m3_ue8m0_row_v1);
  raw_out.resize(static_cast<std::size_t>(num_emb) * rb);
  for (std::uint32_t r = 0; r < num_emb; ++r) {
    auto *p = raw_out.data() + static_cast<std::size_t>(r) * rb;
    for (std::uint32_t c = 0; c < head_dim; ++c) {
      const std::uint8_t sgn = ((rng() & 1U) != 0U) ? 0x80U : 0x00U;
      const std::uint8_t code = static_cast<std::uint8_t>(0x18U + (rng() % 56U));
      p[c] = static_cast<std::uint8_t>(sgn | code);
    }
    for (std::uint32_t g = 0; g < head_dim / 32U; ++g) {
      p[head_dim + g] = static_cast<std::uint8_t>(124U + (rng() % 4U));
    }
  }
  std::vector<std::byte> bdata(
      reinterpret_cast<const std::byte *>(raw_out.data()),
      reinterpret_cast<const std::byte *>(raw_out.data()) + raw_out.size());
  ObjSpec sp{
      .name = "layers.1.engram.embed",
      .format = "engram_fp8_e4m3_ue8m0_row_v1",
      .layout = "engram_row_interleaved_v1",
      .use = "deepseek_engram_embed",
      .component = "engram",
      .padded_k = head_dim,
      .shape = {num_emb, head_dim},
      .planes = {{"data", std::move(bdata)}},
  };
  write_miv_v2(path, {std::move(sp)}, kArtifactFlagEngramRowInterleaved);
}

void build_tiny_dsv41_fixture(const std::filesystem::path &out_dir) {
  std::filesystem::create_directories(out_dir);

  const Json cfg_json = {
      {"architectures", {"DeepseekV41ForCausalLM"}},
      {"model_type", "deepseek_v41"},
      {"vocab_size", 256},
      {"hidden_size", 128},
      {"num_hidden_layers", 4},
      {"num_attention_heads", 4},
      {"head_dim", 64},
      {"qk_rope_head_dim", 16},
      {"q_lora_rank", 64},
      {"o_lora_rank", 64},
      {"o_groups", 2},
      {"rms_norm_eps", 1e-6},
      {"swiglu_limit", 10.0},
      {"sliding_window", 4},
      {"n_routed_experts", 8},
      {"num_experts_per_tok", 2},
      {"moe_intermediate_size", 128},
      {"scoring_func", "sqrtsoftplus"},
      {"norm_topk_prob", true},
      {"routed_scaling_factor", 1.5},
      {"compress_ratios", {0, 0, 2, 1}},
      {"kv_source_layer_ids", {2, 3}},
      {"index_source_layer_ids", {2, 3}},
      {"index_n_heads", 2},
      {"index_head_dim", 64},
      {"index_topk", 4},
      {"candidate_source_layer_id", 2},
      {"candidate_topk_blocks", 2},
      {"candidate_block_size", 2},
      {"rope_theta", 10000.0},
      {"compress_rope_theta", 160000.0},
      {"rope_scaling",
       {{"rope_type", "yarn"},
        {"factor", 16.0},
        {"original_max_position_embeddings", 64},
        {"beta_fast", 32.0},
        {"beta_slow", 1.0}}},
      {"hc_mult", 4},
      {"hc_sinkhorn_iters", 4},
      {"hc_eps", 1e-6},
      {"engram_layer_ids", {1}},
      {"engram_max_ngram_size", 3},
      {"engram_n_heads", 2},
      {"engram_head_dim", 64},
      {"engram_num_embeddings", {64}},
      {"engram_compressed_vocab_size", 64},
      {"engram_pad_token_id", 2},
      {"num_nextn_predict_layers", 1},
      {"dspark_block_size", 3},
      {"dspark_noise_token_id", 7},
      {"dspark_target_layer_ids", {2, 3}},
      {"dspark_markov_rank", 64},
      {"dspark_n_routed_experts", 4},
      {"dspark_num_experts_per_tok", 2},
  };
  {
    std::ofstream cf(out_dir / "config.json");
    cf << cfg_json.dump(2);
  }

  std::mt19937 rng(20261216U);
  std::vector<ObjSpec> main_objs;
  main_objs.push_back(make_q8_obj("embed", 256, 128, "text", rng, 0.25F));
  main_objs.push_back(make_q8_obj("head", 256, 128, "text", rng, 0.15F));
  main_objs.push_back(make_direct_obj("norm.weight", {128}, false, "text", rng));

  auto add_block = [&](std::vector<ObjSpec> &dst, std::string pfx,
                       std::string comp, std::uint32_t exp_n, bool is_kv_src,
                       bool is_idx_src, bool is_eng, MivtFormatId fmt13) {
    dst.push_back(make_direct_obj(pfx + ".attn_norm.weight", {128}, false, comp, rng));
    dst.push_back(make_direct_obj(pfx + ".ffn_norm.weight", {128}, false, comp, rng));
    dst.push_back(make_direct_obj(pfx + ".hc_attn_fn", {24, 512}, true, comp, rng, 0.05F));
    dst.push_back(make_direct_obj(pfx + ".hc_attn_scale", {3}, true, comp, rng));
    dst.push_back(make_direct_obj(pfx + ".hc_attn_base", {24}, true, comp, rng, 0.05F));
    dst.push_back(make_direct_obj(pfx + ".hc_ffn_fn", {24, 512}, true, comp, rng, 0.05F));
    dst.push_back(make_direct_obj(pfx + ".hc_ffn_scale", {3}, true, comp, rng));
    dst.push_back(make_direct_obj(pfx + ".hc_ffn_base", {24}, true, comp, rng, 0.05F));

    dst.push_back(make_q8_obj(pfx + ".attn.wq_a", 64, 128, comp, rng));
    dst.push_back(make_direct_obj(pfx + ".attn.q_norm.weight", {64}, false, comp, rng));
    dst.push_back(make_mivfp4_obj(pfx + ".attn.wq_b", 256, 64, comp, rng));
    dst.push_back(make_q8_obj(pfx + ".attn.wkv", 64, 128, comp, rng));
    dst.push_back(make_direct_obj(pfx + ".attn.kv_norm.weight", {64}, false, comp, rng));
    dst.push_back(make_q8_obj(pfx + ".attn.wo_a", 128, 128, comp, rng));
    dst.push_back(make_mivfp4_obj(pfx + ".attn.wo_b", 128, 128, comp, rng));
    dst.push_back(make_direct_obj(pfx + ".attn.attn_sink", {4}, true, comp, rng, 0.1F));

    if (is_kv_src) {
      dst.push_back(make_direct_obj(pfx + ".attn.compressor.wkv", {64, 128}, false, comp, rng, 0.05F));
      dst.push_back(make_direct_obj(pfx + ".attn.compressor.wgate", {64, 128}, false, comp, rng, 0.05F));
      dst.push_back(make_direct_obj(pfx + ".attn.compressor.norm.weight", {64}, false, comp, rng));
    }
    if (is_idx_src) {
      dst.push_back(make_q8_obj(pfx + ".attn.indexer.wq_b", 128, 64, comp, rng));
      dst.push_back(make_direct_obj(pfx + ".attn.indexer.weights_proj", {2, 128}, false, comp, rng, 0.1F));
      if (is_kv_src) {
        dst.push_back(make_direct_obj(pfx + ".attn.indexer.wk", {64, 64}, false, comp, rng, 0.05F));
        dst.push_back(make_direct_obj(pfx + ".attn.indexer.k_norm.weight", {64}, false, comp, rng));
      }
    }
    if (is_eng) {
      dst.push_back(make_q8_obj(pfx + ".engram.wkv", 640, 256, comp, rng, 0.02F));
      dst.push_back(make_direct_obj(pfx + ".engram.q_weight", {4, 128}, false, comp, rng));
      dst.push_back(make_direct_obj(pfx + ".engram.k_weight", {4, 128}, false, comp, rng));
    }

    dst.push_back(make_direct_obj(pfx + ".ffn.gate", {exp_n, 128}, false, comp, rng, 0.1F));
    dst.push_back(make_direct_obj(pfx + ".ffn.gate.bias", {exp_n}, true, comp, rng, 0.05F));
    dst.push_back(make_direct_obj(pfx + ".ffn.gate.bias_vl", {exp_n}, true, comp, rng, 0.05F));
    dst.push_back(make_mivfp4_obj(pfx + ".ffn.shared_experts.w1", 128, 128, comp, rng));
    dst.push_back(make_mivfp4_obj(pfx + ".ffn.shared_experts.w2", 128, 128, comp, rng));
    dst.push_back(make_mivfp4_obj(pfx + ".ffn.shared_experts.w3", 128, 128, comp, rng));

    auto e_w1 = make_mivt_experts_obj(pfx + ".ffn.experts.w1", fmt13, exp_n, 128, 128, comp, rng);
    const auto &shared_isign = e_w1.planes[2].data;
    auto e_w3 = make_mivt_experts_obj(pfx + ".ffn.experts.w3", fmt13, exp_n, 128, 128, comp, rng, &shared_isign);
    auto e_w2 = make_mivt_experts_obj(pfx + ".ffn.experts.w2", MivtFormatId::t3, exp_n, 128, 128, comp, rng);
    dst.push_back(std::move(e_w1));
    dst.push_back(std::move(e_w2));
    dst.push_back(std::move(e_w3));
  };

  for (int l = 0; l < 4; ++l) {
    const MivtFormatId f13 = (l == 0) ? MivtFormatId::t2
                           : (l == 1) ? MivtFormatId::t2p5
                           : (l == 2) ? MivtFormatId::t3
                                      : MivtFormatId::t2;
    add_block(main_objs, "layers." + std::to_string(l), "text", 8,
              (l == 2 || l == 3), (l == 2 || l == 3), (l == 1), f13);
  }
  write_miv_v2(
      out_dir / "model.miv", main_objs,
      kArtifactFlagFwht64 | kArtifactFlagNaxLaneV2 | kArtifactFlagMivtTrellis);

  std::vector<ObjSpec> mtp_objs;
  mtp_objs.push_back(make_mivfp4_obj("mtp.0.main_proj", 128, 256, "mtp", rng));
  mtp_objs.push_back(make_direct_obj("mtp.0.main_norm.weight", {128}, false, "mtp", rng));
  add_block(mtp_objs, "mtp.0", "mtp", 4, false, false, false, MivtFormatId::t3);
  mtp_objs.push_back(make_direct_obj("mtp.0.norm.weight", {128}, false, "mtp", rng));
  mtp_objs.push_back(make_q8_obj("mtp.0.markov_head.embed", 256, 64, "mtp", rng));
  mtp_objs.push_back(make_q8_obj("mtp.0.markov_head.head", 256, 64, "mtp", rng));
  mtp_objs.push_back(make_direct_obj("mtp.0.confidence_head.proj.weight", {1, 192}, false, "mtp", rng));
  write_miv_v2(
      out_dir / "mtp.miv", mtp_objs,
      kArtifactFlagFwht64 | kArtifactFlagNaxLaneV2 | kArtifactFlagMivtTrellis);

  std::vector<std::uint8_t> raw_eng;
  write_tiny_engram_miv(out_dir / "engram.miv", 64, 64, rng, raw_eng);

  {
    std::vector<std::int64_t> tmap(256);
    for (int i = 0; i < 256; ++i) tmap[i] = i % 64;
    Json ht_j = {
        {"schema", "dsv41-engram-hash-table-v1"},
        {"vocab_size", 256},
        {"compressed_vocab_size", 64},
        {"pad_id", 2},
        {"max_ngram_size", 3},
        {"n_heads", 2},
        {"n_hash_cols", 4},
        {"layer_ids", {1}},
        {"multipliers", Json::array({Json::array({131, 257, 521})})},
        {"primes", Json::array({Json::array({13, 17, 13, 17})})},
        {"offsets", Json::array({Json::array({0, 13, 30, 43})})},
        {"token_map", tmap},
    };
    std::ofstream hof(out_dir / "engram_hash_table.json");
    hof << ht_j.dump();
  }
}

int run_kl_eval(const std::filesystem::path &kernel_dir,
                const std::filesystem::path &model_dir,
                const std::filesystem::path &tokens_bin,
                const std::filesystem::path &meta_json,
                const std::filesystem::path &teacher_bin,
                const std::filesystem::path &out_json,
                std::uint32_t chunk_size, std::uint32_t max_docs,
                std::uint32_t aya_docs = 0U, std::uint32_t code_docs = 0U);

int run_emit_tiny_mode(const std::filesystem::path &out_dir) {
  require(!out_dir.empty(), "--mode emit-tiny requires --out-dir <path>");
  build_tiny_dsv41_fixture(out_dir);
  std::cout << Json{{"mode", "emit-tiny"}, {"out_dir", out_dir.string()}, {"passed", true}}.dump(2)
            << '\n';
  return 0;
}

int run_unit_mode(const std::filesystem::path &kernel_dir) {
  TempDirCleanup cleanup;
  cleanup.dir = std::filesystem::temp_directory_path() /
                ("dsv41_stage7_unit_" + std::to_string(::getpid()));
  std::filesystem::create_directories(cleanup.dir);
  build_tiny_dsv41_fixture(cleanup.dir);

  // Load CPU reference weights from the exact .miv artifacts
  const auto qcfg = load_qwen_model_config(cleanup.dir / "config.json");
  auto cpu_cfg = DeepSeekV41Config::from_qwen_config(qcfg, 2, 128);
  const auto m_art = ArtifactModel::open(cleanup.dir / "model.miv", true);
  DeepSeekV41Weights cpu_w;
  cpu_w.embed = load_cpu_lin(m_art, "embed");
  cpu_w.head = load_cpu_lin(m_art, "head");
  cpu_w.norm = load_cpu_vec(m_art, "norm.weight");
  cpu_w.layers.resize(4);
  const auto eng_art = ArtifactModel::open(cleanup.dir / "engram.miv", true);
  const auto eng_tbl =
      DeepSeekEngramTable::from_artifact(eng_art, "layers.1.engram.embed");
  for (int l = 0; l < 4; ++l) {
    const std::string p = "layers." + std::to_string(l);
    auto &lw = cpu_w.layers[static_cast<std::size_t>(l)];
    lw.attn_norm = load_cpu_vec(m_art, p + ".attn_norm.weight");
    lw.ffn_norm = load_cpu_vec(m_art, p + ".ffn_norm.weight");
    lw.hc_attn_fn = load_cpu_vec(m_art, p + ".hc_attn_fn");
    lw.hc_attn_scale = load_cpu_vec(m_art, p + ".hc_attn_scale");
    lw.hc_attn_base = load_cpu_vec(m_art, p + ".hc_attn_base");
    lw.hc_ffn_fn = load_cpu_vec(m_art, p + ".hc_ffn_fn");
    lw.hc_ffn_scale = load_cpu_vec(m_art, p + ".hc_ffn_scale");
    lw.hc_ffn_base = load_cpu_vec(m_art, p + ".hc_ffn_base");
    lw.wq_a = load_cpu_lin(m_art, p + ".attn.wq_a");
    lw.q_norm = load_cpu_vec(m_art, p + ".attn.q_norm.weight");
    lw.wq_b = load_cpu_lin(m_art, p + ".attn.wq_b");
    lw.wkv = load_cpu_lin(m_art, p + ".attn.wkv");
    lw.kv_norm = load_cpu_vec(m_art, p + ".attn.kv_norm.weight");
    lw.wo_a = load_cpu_lin(m_art, p + ".attn.wo_a");
    lw.wo_b = load_cpu_lin(m_art, p + ".attn.wo_b");
    lw.attn_sink = load_cpu_vec(m_art, p + ".attn.attn_sink");
    if (l >= 2) {
      CompressorWeights cw;
      cw.wkv = load_cpu_lin(m_art, p + ".attn.compressor.wkv");
      cw.wgate = load_cpu_lin(m_art, p + ".attn.compressor.wgate");
      cw.norm = load_cpu_vec(m_art, p + ".attn.compressor.norm.weight");
      lw.compressor = std::move(cw);

      IndexerWeights iw;
      iw.wk = load_cpu_lin(m_art, p + ".attn.indexer.wk");
      iw.k_norm = load_cpu_vec(m_art, p + ".attn.indexer.k_norm.weight");
      iw.wq_b = load_cpu_lin(m_art, p + ".attn.indexer.wq_b");
      iw.weights_proj = load_cpu_lin(m_art, p + ".attn.indexer.weights_proj");
      lw.indexer = std::move(iw);
    }
    if (l == 1) {
      EngramWeights ew;
      ew.num_embeddings = 64;
      ew.wkv = load_cpu_lin(m_art, p + ".engram.wkv");
      ew.q_weight = load_cpu_vec(m_art, p + ".engram.q_weight");
      ew.k_weight = load_cpu_vec(m_art, p + ".engram.k_weight");
      ew.offload_table = eng_tbl;
      lw.engram = std::move(ew);
    }
    lw.gate.weight = load_cpu_lin(m_art, p + ".ffn.gate");
    lw.gate.bias = load_cpu_vec(m_art, p + ".ffn.gate.bias");
    lw.gate.bias_vl = load_cpu_vec(m_art, p + ".ffn.gate.bias_vl");
    lw.shared_experts.w1 = load_cpu_lin(m_art, p + ".ffn.shared_experts.w1");
    lw.shared_experts.w2 = load_cpu_lin(m_art, p + ".ffn.shared_experts.w2");
    lw.shared_experts.w3 = load_cpu_lin(m_art, p + ".ffn.shared_experts.w3");
    lw.experts.resize(8);
    for (int e = 0; e < 8; ++e) {
      lw.experts[static_cast<std::size_t>(e)] =
          load_cpu_exp3d(m_art, p + ".ffn.experts", e);
    }
  }

  EngramHashTable cpu_ht;
  {
    std::ifstream hin(cleanup.dir / "engram_hash_table.json");
    Json hd = Json::parse(hin);
    cpu_ht.compressed_vocab_size = 64;
    cpu_ht.pad_id = 2;
    cpu_ht.n_hash_cols = 4;
    cpu_ht.token_map = hd["token_map"].get<std::vector<std::int64_t>>();
    for (auto &x : hd["multipliers"][0]) cpu_ht.multipliers.push_back(x.get<std::int64_t>());
    for (auto &x : hd["primes"][0]) cpu_ht.primes.push_back(x.get<std::int64_t>());
    for (auto &x : hd["offsets"][0]) cpu_ht.offsets.push_back(x.get<std::int64_t>());
  }
  cpu_w.engram_hash_table = std::move(cpu_ht);

  const std::vector<std::int32_t> prompt = {5, 19, 42, 7, 101, 200, 13, 88, 64, 9, 15, 21};
  auto cpu_state = DeepSeekV41State::allocate(cpu_cfg, 1, KvCacheMode::official_fp4_kv);
  const auto cpu_out = forward_backbone(
      cpu_cfg, cpu_w, cpu_state, prompt, 1,
      static_cast<std::int32_t>(prompt.size()), 0,
      PrecisionMode::fp32_reference, true);

  // 1. Direct DeepSeekV41Backend GPU parity vs forward_backbone
  LoadOptions opts;
  opts.model_dir = cleanup.dir.string();
  opts.max_concurrency = 2;
  opts.max_context = 128;
  opts.kv_dtype = "fp4";
  opts.sampling_contract = "position_coupled_v1";
  opts.path_overrides["kernel_directory"] = kernel_dir.string();
  opts.speculative.backend = SpeculativeBackend::mtp;

  DeepSeekV41Backend be(opts);
  require(be.mtp_loaded(), "Expected companion mtp.miv loaded");
  require(be.engram_loaded(), "Expected engram.miv loaded");
  require(be.engram_metal_bytes() == 0ULL, "Engram Metal bytes must be 0");

  std::vector<float> gpu_full(prompt.size() * 256U);
  be.compute_full_logits(
      prompt, 12,
      [&](std::int32_t r0, std::int32_t rc, std::span<const float> logits) {
        std::copy(logits.begin(), logits.end(),
                  gpu_full.begin() + static_cast<std::ptrdiff_t>(r0) * 256);
        (void)rc;
      });
  const double cos_full = cosine_sim(cpu_out.logits, gpu_full);
  std::cout << "[unit] full prefill (W8A8/W4A8) logits cosine=" << cos_full << "\n";
  require(cos_full >= 0.999, "Full prefill cosine < 0.999: " + std::to_string(cos_full));

  // Verify FP32 activation path (chunk=1 / decode GEMV+v3) vs CPU fp32_reference
  std::vector<float> gpu_seq1(prompt.size() * 256U);
  be.compute_full_logits(
      prompt, 1,
      [&](std::int32_t r0, std::int32_t rc, std::span<const float> logits) {
        std::copy(logits.begin(), logits.end(),
                  gpu_seq1.begin() + static_cast<std::ptrdiff_t>(r0) * 256);
        (void)rc;
      });
  const double cos_seq1 = cosine_sim(cpu_out.logits, gpu_seq1);
  std::cout << "[unit] seq1 (FP32 act) vs cpu cosine=" << cos_seq1 << "\n";
  require(cos_seq1 >= 0.9999, "Seq1 prefill cosine < 0.9999: " + std::to_string(cos_seq1));

  // Verify strict 100% top-1 parity on FP32 path and >= 10/12 on W8A8/W4A8 prefill path
  std::size_t full_top1_matches = 0;
  for (std::size_t r = 0; r < prompt.size(); ++r) {
    auto argmax_row = [&](const std::vector<float> &v) {
      std::size_t best = 0;
      for (std::size_t c = 1; c < 256U; ++c) {
        if (v[r * 256U + c] > v[r * 256U + best]) best = c;
      }
      return best;
    };
    const std::size_t c_best = argmax_row(cpu_out.logits);
    require(c_best == argmax_row(gpu_seq1),
            "Seq1 top-1 mismatch at row " + std::to_string(r));
    if (c_best == argmax_row(gpu_full)) {
      ++full_top1_matches;
    }
  }
  std::cout << "[unit] seq1 top1=12/12 full top1=" << full_top1_matches << "/12\n";
  require(full_top1_matches >= 10U,
          "Full prefill top-1 agreement < 10/12: " + std::to_string(full_top1_matches));

  // 2. Chunked prefill (chunk=4) vs Full prefill (chunk=12)
  std::vector<float> gpu_chunked(prompt.size() * 256U);
  be.compute_full_logits(
      prompt, 4,
      [&](std::int32_t r0, std::int32_t rc, std::span<const float> logits) {
        std::copy(logits.begin(), logits.end(),
                  gpu_chunked.begin() + static_cast<std::ptrdiff_t>(r0) * 256);
        (void)rc;
      });
  const double cos_chk = cosine_sim(gpu_full, gpu_chunked);
  const double cos_chk_fp32 = cosine_sim(gpu_seq1, gpu_chunked);
  std::cout << "[unit] chunked vs full prefill cosine=" << cos_chk
            << " chunked vs seq1=" << cos_chk_fp32 << "\n";
  require(cos_chk_fp32 >= 0.9999 && cos_chk >= 0.999,
          "Chunked prefill diverged: " + std::to_string(cos_chk));

  // 2b. Diagnostic chunk=6 vs seq1 / full (bf16 KV) and fp4 KV c1/c6/c12 parity
  {
    auto row_cos = [&](const std::vector<float> &a, const std::vector<float> &b, std::size_t r) {
      std::vector<float> va(a.begin() + r * 256U, a.begin() + (r + 1U) * 256U);
      std::vector<float> vb(b.begin() + r * 256U, b.begin() + (r + 1U) * 256U);
      return cosine_sim(va, vb);
    };
    auto argmax_r = [&](const std::vector<float> &v, std::size_t r) {
      return static_cast<std::size_t>(
          std::max_element(v.begin() + r * 256U, v.begin() + (r + 1U) * 256U) -
          (v.begin() + r * 256U));
    };
    std::vector<float> gpu_c6(prompt.size() * 256U);
    be.compute_full_logits(
        prompt, 6,
        [&](std::int32_t r0, std::int32_t rc, std::span<const float> logits) {
          std::copy(logits.begin(), logits.end(),
                    gpu_c6.begin() + static_cast<std::ptrdiff_t>(r0) * 256);
          (void)rc;
        });
    const double cos_1_6 = cosine_sim(gpu_seq1, gpu_c6);
    const double cos_6_12 = cosine_sim(gpu_c6, gpu_full);
    std::cout << "[unit] bf16 KV cos(seq1, c6)=" << cos_1_6
              << " cos(c6, full)=" << cos_6_12 << "\n";
    for (std::size_t r = 0; r < prompt.size(); ++r) {
      std::cout << "  [bf16 r=" << r << "] cos(1,6)=" << row_cos(gpu_seq1, gpu_c6, r)
                << " top1(1,6,12)=(" << argmax_r(gpu_seq1, r) << ","
                << argmax_r(gpu_c6, r) << "," << argmax_r(gpu_full, r) << ")\n";
    }
    require(cos_1_6 >= 0.999 && cos_6_12 >= 0.999, "bf16 c1/c6/c12 diverged");

    LoadOptions opts_fp4 = opts;
    opts_fp4.kv_dtype = "fp4";
    DeepSeekV41Backend be_fp4(opts_fp4);
    std::vector<float> fp4_c1(prompt.size() * 256U), fp4_c6(prompt.size() * 256U),
        fp4_c12(prompt.size() * 256U);
    auto run_c = [&](std::int32_t c, std::vector<float> &dst) {
      be_fp4.compute_full_logits(
          prompt, c,
          [&](std::int32_t r0, std::int32_t rc, std::span<const float> logits) {
            std::copy(logits.begin(), logits.end(),
                      dst.begin() + static_cast<std::ptrdiff_t>(r0) * 256);
            (void)rc;
          });
    };
    run_c(1, fp4_c1);
    run_c(6, fp4_c6);
    run_c(12, fp4_c12);
    const double fp4_1_6 = cosine_sim(fp4_c1, fp4_c6);
    const double fp4_6_12 = cosine_sim(fp4_c6, fp4_c12);
    const double fp4_1_12 = cosine_sim(fp4_c1, fp4_c12);
    std::cout << "[unit] fp4 KV cos(1,6)=" << fp4_1_6
              << " cos(6,12)=" << fp4_6_12
              << " cos(1,12)=" << fp4_1_12 << "\n";
    for (std::size_t r = 0; r < prompt.size(); ++r) {
      std::cout << "  [fp4  r=" << r << "] cos(1,6)=" << row_cos(fp4_c1, fp4_c6, r)
                << " cos(6,12)=" << row_cos(fp4_c6, fp4_c12, r)
                << " top1(1,6,12)=(" << argmax_r(fp4_c1, r) << ","
                << argmax_r(fp4_c6, r) << "," << argmax_r(fp4_c12, r) << ")\n";
    }
    require(fp4_1_6 >= 0.999 && fp4_6_12 >= 0.999 && fp4_1_12 >= 0.999,
            "fp4 c1/c6/c12 diverged");
  }

  // 3. M=1 Decode & DSpark 3L MTP parity
  const auto ar_m = be.bench_prefill_and_decode(prompt, 4, false, 4);
  const auto mtp_m = be.bench_prefill_and_decode(prompt, 4, true, 4);
  require(ar_m.output_tokens.size() == 5U, "Expected 5 AR tokens");
  require(mtp_m.output_tokens.size() >= 5U, "Expected >= 5 MTP tokens");
  for (std::size_t i = 0; i < 5U; ++i) {
    require(ar_m.output_tokens[i] == mtp_m.output_tokens[i],
            "Greedy DSpark lossless verification mismatch at step " + std::to_string(i));
  }
  const auto b2_m = be.bench_batched_decode(2, prompt, 3, false, 4);
  require(b2_m.output_tokens.size() == 8U, "Expected 2*(1+3)=8 batched tokens");

  // 3b. Stage S0 9-bucket profile_json verification on Tiny-4L
  {
    LoadOptions popts = opts;
    popts.path_overrides["profile"] = "1";
    DeepSeekV41Backend pbe(popts);
    const auto par = pbe.bench_prefill_and_decode(prompt, 4, false, 4);
    require(!par.profile_json.empty(), "profile_json should be populated when profile=1");
    const Json pj = Json::parse(par.profile_json);
    require(pj.contains("ar_buckets_ms") && pj.contains("prefill_buckets_ms"),
            "profile_json missing bucket dicts");
    for (const char *bk : {"mla_proj", "indexer", "csa2_attn", "hc_rmsnorm",
                           "shared_expert", "routed_moe", "engram", "lm_head", "other"}) {
      require(pj["ar_buckets_ms"].contains(bk),
              std::string("ar_buckets_ms missing bucket: ") + bk);
    }
    const auto pb2 = pbe.bench_batched_decode(2, prompt, 4, false, 4);
    require(!pb2.profile_json.empty(), "batched profile_json should be populated when profile=1");
    const Json bpj = Json::parse(pb2.profile_json);
    require(bpj.contains("batched_buckets_ms") && bpj["batched"]["buckets_captured"].get<bool>(),
            "batched_buckets_ms was not captured");
    require(bpj["batched_buckets_ms"].contains("routed_moe") &&
                bpj["batched_buckets_ms"].contains("csa2_attn"),
            "batched_buckets_ms missing expected keys");
  }

  // 4. Engine::create() automatic routing + B=2 concurrency + PositionCoupledV1 0-bit determinism + trim_cache
  auto run_engine_once = [&]() {
    auto eng = Engine::create(opts);
    const auto st = eng->stats();
    require(st.backend_kind == "deepseek_v41_mivt25e",
            "Engine::create did not route to DeepSeekV41Backend");
    require(st.ple_resident_bytes == 0ULL, "Engram resident bytes != 0");

    SubmitRequest r1;
    r1.prompt_tokens = prompt;
    r1.max_new_tokens = 4;
    r1.sampling.temperature = 0.6F;
    r1.sampling.top_p = 0.95F;
    r1.sampling.seed = 999ULL;

    SubmitRequest r2 = r1;
    r2.prompt_tokens = {3, 8, 22, 45, 77, 120};
    r2.sampling.seed = 777ULL;

    const auto id1 = eng->submit(r1);
    const auto id2 = eng->submit(r2);
    std::vector<std::int32_t> o1, o2;
    bool done1 = false, done2 = false;
    while (!done1 || !done2) {
      for (auto &ev : eng->poll_events(std::chrono::milliseconds(50))) {
        if (ev.kind == EventKind::tokens) {
          auto &dst = (ev.request_id == id1) ? o1 : o2;
          dst.insert(dst.end(), ev.tokens.begin(), ev.tokens.end());
        } else if (ev.kind == EventKind::finished || ev.kind == EventKind::failed) {
          require(ev.kind == EventKind::finished, "Engine error: " + ev.error);
          if (ev.request_id == id1) done1 = true;
          if (ev.request_id == id2) done2 = true;
        }
      }
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto tr = eng->trim_cache(0ULL);
    const auto t1 = std::chrono::steady_clock::now();
    const double trim_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    require(trim_ms <= 100.0, "trim_cache took > 100ms");
    require(tr.evicted_entries >= 1ULL, "trim_cache evicted 0 entries");
    return std::make_pair(o1, o2);
  };

  const auto [run1_a, run1_b] = run_engine_once();
  const auto [run2_a, run2_b] = run_engine_once();
  require(run1_a == run2_a && run1_b == run2_b,
          "PositionCoupledV1 dual-run determinism mismatch");

  // 5. WP1 Engine::create(kv_dtype="fp4", mtp, draft_tokens=5): T=0 parity + T=0.6 determinism
  auto run_eng_sync = [](Engine &eng, SubmitRequest req) {
    const auto id = eng.submit(std::move(req));
    std::vector<std::int32_t> out;
    bool done = false;
    while (!done) {
      for (auto &ev : eng.poll_events(std::chrono::milliseconds(50))) {
        if (ev.request_id != id) continue;
        if (ev.kind == EventKind::tokens) {
          out.insert(out.end(), ev.tokens.begin(), ev.tokens.end());
        } else if (ev.kind == EventKind::finished || ev.kind == EventKind::failed) {
          require(ev.kind == EventKind::finished, "Engine error: " + ev.error);
          done = true;
        }
      }
    }
    return out;
  };
  {
    LoadOptions mtp_opts = opts;
    mtp_opts.speculative.backend = SpeculativeBackend::mtp;
    mtp_opts.speculative.draft_tokens = 5;
    auto run_t06 = [&]() {
      auto e = Engine::create(mtp_opts);
      require(e->stats().speculative_backend == "dspark_mtp",
              "Expected speculative_backend == dspark_mtp");
      require(e->stats().max_draft_tokens == 3U,
              "Expected max_draft_tokens == 3 for Tiny dspark_block_size=3");
      SubmitRequest g;
      g.prompt_tokens = prompt;
      g.max_new_tokens = 5;
      g.sampling.temperature = 0.0F;
      auto g_toks = run_eng_sync(*e, g);
      require(g_toks.size() == 5U, "Expected 5 greedy MTP tokens in Engine");
      for (std::size_t i = 0; i < 5U; ++i) {
        require(g_toks[i] == ar_m.output_tokens[i],
                "Engine MTP draft_tokens=5 greedy parity mismatch at step " + std::to_string(i));
      }
      require(e->stats().spec_rounds > 0ULL, "Expected spec_rounds > 0 with draft_tokens=5");

      SubmitRequest s;
      s.prompt_tokens = prompt;
      s.max_new_tokens = 5;
      s.sampling.temperature = 0.6F;
      s.sampling.top_p = 0.95F;
      s.sampling.seed = 999ULL;
      return run_eng_sync(*e, s);
    };
    const auto mtp_t06_a = run_t06();
    const auto mtp_t06_b = run_t06();
    require(mtp_t06_a == mtp_t06_b,
            "Engine MTP draft_tokens=5 T=0.6 PositionCoupledV1 determinism mismatch");
  }

  // 6. WP1 Slot Token-Prefix multi-turn reuse vs cold baseline
  std::vector<std::int32_t> turn2_prompt = prompt;
  std::vector<std::int32_t> cold_ext_toks;
  {
    LoadOptions pfx_opts = opts;
    pfx_opts.max_concurrency = 1;
    pfx_opts.speculative.backend = SpeculativeBackend::none;
    auto e_warm = Engine::create(pfx_opts);
    SubmitRequest r1;
    r1.prompt_tokens = prompt;
    r1.max_new_tokens = 2;
    r1.sampling.temperature = 0.0F;
    const auto t1_toks = run_eng_sync(*e_warm, r1);
    require(t1_toks.size() == 2U, "Expected 2 turn-1 tokens");
    turn2_prompt.insert(turn2_prompt.end(), t1_toks.begin(), t1_toks.end());
    turn2_prompt.push_back(30);
    turn2_prompt.push_back(31);

    SubmitRequest r2;
    r2.prompt_tokens = turn2_prompt;
    r2.max_new_tokens = 3;
    r2.sampling.temperature = 0.0F;
    const auto warm_ext_toks = run_eng_sync(*e_warm, r2);
    require(e_warm->stats().prefix_hits >= 1ULL,
            "Expected Slot Token-Prefix hit >= 1 on turn 2");
    {
      auto e_cold = Engine::create(pfx_opts);
      SubmitRequest rc;
      rc.prompt_tokens = turn2_prompt;
      rc.max_new_tokens = 3;
      rc.sampling.temperature = 0.0F;
      cold_ext_toks = run_eng_sync(*e_cold, rc);
    }
    require(warm_ext_toks == cold_ext_toks,
            "Slot Token-Prefix reuse tokens diverge from cold prefill baseline");
  }

  // 7. WP1 NvmeKvTier suspend (trim_cache) & restore
  {
    LoadOptions kv_opts = opts;
    kv_opts.max_concurrency = 1;
    kv_opts.speculative.backend = SpeculativeBackend::none;
    kv_opts.kv_accel_mode = KvAccelMode::kvmem;
    kv_opts.kvmem_disk_path = (cleanup.dir / "kvmem_tier").string();
    auto e_kv = Engine::create(kv_opts);
    SubmitRequest r1;
    r1.prompt_tokens = prompt;
    r1.max_new_tokens = 2;
    r1.sampling.temperature = 0.0F;
    (void)run_eng_sync(*e_kv, r1);
    (void)e_kv->trim_cache(0ULL);
    SubmitRequest r2;
    r2.prompt_tokens = turn2_prompt;
    r2.max_new_tokens = 3;
    r2.sampling.temperature = 0.0F;
    const auto rest_toks = run_eng_sync(*e_kv, r2);
    require(e_kv->stats().kvmem_session_restores_total >= 1ULL,
            "Expected kvmem_session_restores_total >= 1 after trim_cache + prefix reuse");
    require(rest_toks == cold_ext_toks,
            "NvmeKvTier restored state diverges from cold prefill baseline");
  }

  // 8. WP1 UmaMemoryArbiter 16 GiB Engram reserve lifecycle
  {
    auto arbiter = std::make_shared<UmaMemoryArbiter>(240ULL * kGiB);
    LoadOptions uma_opts = opts;
    uma_opts.uma_arbiter = arbiter;
    uma_opts.path_overrides["force_engram_reserve_16g"] = "1";
    {
      auto e_uma = Engine::create(uma_opts);
      require(arbiter->engram_page_cache_reserve_bytes() == (16ULL << 30),
              "Expected UmaMemoryArbiter engram_page_cache_reserve_bytes == 16 GiB");
    }
    require(arbiter->engram_page_cache_reserve_bytes() == 0ULL,
            "Expected UmaMemoryArbiter engram_page_cache_reserve_bytes released to 0");
  }

  // 9. WP1 Fail-Closed missing engram_hash_table.json (realistic config) + vision unsupported
  {
    const auto miss_dir = cleanup.dir / "missing_ht";
    std::filesystem::create_directories(miss_dir);
    for (const char *f : {"model.miv", "mtp.miv", "engram.miv"}) {
      std::error_code ec;
      std::filesystem::create_symlink(cleanup.dir / f, miss_dir / f, ec);
      if (ec) {
        std::filesystem::copy_file(cleanup.dir / f, miss_dir / f);
      }
    }
    Json miss_cfg = Json::parse(std::ifstream(cleanup.dir / "config.json"));
    miss_cfg["engram_compressed_vocab_size"] = 70000;
    {
      std::ofstream cf(miss_dir / "config.json");
      cf << miss_cfg.dump(2);
    }
    LoadOptions miss_opts = opts;
    miss_opts.model_dir = miss_dir.string();
    bool threw_ht = false;
    try {
      DeepSeekV41Backend miss_be(miss_opts);
    } catch (const std::runtime_error &ex) {
      if (std::string(ex.what()).find("engram_hash_table.json") != std::string::npos) {
        threw_ht = true;
      }
    }
    require(threw_ht, "Expected Fail-Closed throw when engram_hash_table.json is missing");

    auto e_vis = Engine::create(opts);
    SubmitRequest vr;
    vr.prompt_tokens = prompt;
    vr.max_new_tokens = 2;
    auto vi = std::make_shared<VisionRequestInput>();
    vi->images.resize(1);
    vr.vision_input = vi;
    bool threw_vis = false;
    try {
      const auto vid = e_vis->submit(std::move(vr));
      for (auto &ev : e_vis->poll_events(std::chrono::milliseconds(50))) {
        if (ev.request_id == vid && ev.kind == EventKind::failed) {
          threw_vis = true;
        }
      }
    } catch (const std::invalid_argument &) {
      threw_vis = true;
    }
    require(threw_vis, "Expected Fail-Closed rejection for unmounted vision input");
  }

  // 10. WP1/WP2 rollback switches (5x OMLX_M5_DISABLE_MIVT_*, RowExactPortableV1) & Split-KV parity
  {
    auto compute_full_vec = [&](DeepSeekV41Backend &b) {
      std::vector<float> out(prompt.size() * 256U, 0.0F);
      b.compute_full_logits(
          prompt, 12, [&](std::int32_t r0, std::int32_t /*rc*/, std::span<const float> logits) {
            std::copy(logits.begin(), logits.end(),
                      out.begin() + static_cast<std::ptrdiff_t>(r0) * 256);
          });
      return out;
    };
    const auto base_logits = compute_full_vec(be);

    LoadOptions split_opts = opts;
    split_opts.path_overrides["force_csa2_splitkv"] = "1";
    DeepSeekV41Backend be_split(split_opts);
    const auto split_logits = compute_full_vec(be_split);
    const double split_cos = cosine_sim(base_logits, split_logits);
    require(split_cos >= 0.9999,
            "CSA2 Split-KV parity mismatch: cosine=" + std::to_string(split_cos));

    LoadOptions re_opts = opts;
    re_opts.path_overrides["numeric_policy"] = "row_exact_portable_v1";
    DeepSeekV41Backend be_re(re_opts);
    const auto re_logits = compute_full_vec(be_re);
    const double re_cos = cosine_sim(base_logits, re_logits);
    require(re_cos >= 0.999,
            "RowExactPortableV1 parity mismatch: cosine=" + std::to_string(re_cos));

    struct EnvGuard {
      std::array<const char *, 5> keys = {
          "OMLX_M5_DISABLE_MIVT_DECODE",
          "OMLX_M5_DISABLE_MIVT_VERIFY",
          "OMLX_M5_DISABLE_MIVT_WXA8",
          "OMLX_M5_DISABLE_MIVT_HETERO_BM",
          "OMLX_M5_DISABLE_MIVT_SHARED_EVENT_ENGRAM",
      };
      EnvGuard() {
        for (const char *k : keys) ::setenv(k, "1", 1);
      }
      ~EnvGuard() {
        for (const char *k : keys) ::unsetenv(k);
      }
    } env_guard;

    DeepSeekV41Backend be_dis(opts);
    const auto dis_logits = compute_full_vec(be_dis);
    const double dis_cos = cosine_sim(base_logits, dis_logits);
    require(dis_cos >= 0.999,
            "5x OMLX_M5_DISABLE_MIVT_* rollback logits mismatch: cosine=" + std::to_string(dis_cos));
    const auto dis_mtp = be_dis.bench_prefill_and_decode(prompt, 3, true, 4);
    for (std::size_t i = 0; i < 4U; ++i) {
      require(dis_mtp.output_tokens[i] == ar_m.output_tokens[i],
              "5x OMLX_M5_DISABLE_MIVT_* MTP parity mismatch at step " + std::to_string(i));
    }
  }

  // 12. Stage S1 512-dim 64-head CSA2 GPU parity tests (reg_attn, mqa_splitkv+reduce, nax_prefill)
  {
    struct Csa2AttnP {
      std::uint32_t bsz, seq_len, heads, head_dim, rope_dim, win_size, start_pos;
      std::uint32_t comp_k, max_compress_len, is_fp4, record_bytes, disable_sink, inverse_rope;
      float softmax_scale;
    };
    struct Csa2SplitP {
      std::uint32_t bsz, seq_len, heads, head_dim, rope_dim, win_size, start_pos;
      std::uint32_t comp_k, max_compress_len, is_fp4, record_bytes, disable_sink, inverse_rope;
      std::uint32_t num_splits;
      float softmax_scale;
    };
    struct CompStoreP {
      std::uint32_t bsz, new_latents, head_dim, prev_compress_len, max_compress_len, is_fp4, record_bytes;
    };

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    require(dev != nil, "No Metal device for CSA2 512-dim parity");
    id<MTLCommandQueue> q_cmd = [dev newCommandQueue];
    NSError *err = nil;
    const auto lib_path = kernel_dir / "omlx_m5_deepseek_v41_backend.metallib";
    id<MTLLibrary> lib = [dev
        newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:lib_path.c_str()]]
                    error:&err];
    require(lib != nil, "Failed to load deepseek_v41_backend.metallib");
    auto make_pso = [&](const char *fn) -> id<MTLComputePipelineState> {
      id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn]];
      require(f != nil, std::string("Missing kernel: ") + fn);
      NSError *perr = nil;
      id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:f error:&perr];
      require(pso != nil, std::string("Failed PSO: ") + fn);
      return pso;
    };
    id<MTLComputePipelineState> p_store = make_pso("dsv41_compress_kv_store");
    id<MTLComputePipelineState> p_ref = make_pso("dsv41_csa2_sparse_attn_f32");
    id<MTLComputePipelineState> p_reg = make_pso("dsv41_csa2_reg_attn_f32");
    id<MTLComputePipelineState> p_mqa_s = make_pso("dsv41_csa2_mqa_splitkv_f32");
    id<MTLComputePipelineState> p_mqa_r = make_pso("dsv41_csa2_mqa_reduce_f32");
    id<MTLComputePipelineState> p_nax_p = make_pso("dsv41_csa2_nax_prefill_f32");

    constexpr std::uint32_t kHeads = 64U;
    constexpr std::uint32_t kHd = 512U;
    constexpr std::uint32_t kRd = 64U;
    constexpr std::uint32_t kWin = 128U;
    constexpr std::uint32_t kMaxComp = 512U;
    const float scale = 1.0F / std::sqrt(static_cast<float>(kHd));

    std::mt19937 rng(20261219U);
    std::normal_distribution<float> nd(0.0F, 0.35F);

    auto make_buf = [&](std::size_t bytes) -> id<MTLBuffer> {
      id<MTLBuffer> b = [dev newBufferWithLength:std::max<std::size_t>(16U, bytes)
                                         options:MTLResourceStorageModeShared];
      require(b != nil, "Failed CSA2 test buffer alloc");
      return b;
    };

    id<MTLBuffer> b_win = make_buf(static_cast<std::size_t>(kWin) * kHd * sizeof(float));
    id<MTLBuffer> b_lat = make_buf(static_cast<std::size_t>(kMaxComp) * kHd * sizeof(float));
    id<MTLBuffer> b_sink = make_buf(kHeads * sizeof(float));
    id<MTLBuffer> b_invf = make_buf((kRd / 2U) * sizeof(float));
    for (std::uint32_t i = 0; i < kWin * kHd; ++i)
      static_cast<float *>(b_win.contents)[i] = nd(rng);
    for (std::uint32_t i = 0; i < kMaxComp * kHd; ++i)
      static_cast<float *>(b_lat.contents)[i] = nd(rng);
    for (std::uint32_t i = 0; i < kHeads; ++i)
      static_cast<float *>(b_sink.contents)[i] = nd(rng) * 0.5F;
    for (std::uint32_t i = 0; i < kRd / 2U; ++i)
      static_cast<float *>(b_invf.contents)[i] =
          std::pow(10000.0F, -2.0F * static_cast<float>(i) / static_cast<float>(kRd));

    auto run_store = [&](bool is_fp4) -> id<MTLBuffer> {
      const std::uint32_t rec_b = is_fp4 ? (kHd / 2U + kHd / 16U) : (kHd * 2U);
      id<MTLBuffer> b_comp = make_buf(static_cast<std::size_t>(kMaxComp) * rec_b);
      CompStoreP sp{1U, kMaxComp, kHd, 0U, kMaxComp, is_fp4 ? 1U : 0U, rec_b};
      const std::uint32_t tot = is_fp4 ? (kMaxComp * (kHd / 16U)) : (kMaxComp * kHd);
      id<MTLCommandBuffer> cb = [q_cmd commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:p_store];
      [enc setBuffer:b_lat offset:0 atIndex:0];
      [enc setBuffer:b_comp offset:0 atIndex:1];
      [enc setBytes:&sp length:sizeof(sp) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake((tot + 255U) / 256U, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      require([cb error] == nil, "dsv41_compress_kv_store failed");
      return b_comp;
    };

    auto check_case = [&](const char *tag, std::uint32_t seq_len, std::uint32_t start_pos,
                          std::uint32_t comp_k, bool is_fp4, int kind) {
      // kind: 0=reg_attn, 1=mqa_splitkv+reduce, 2=nax_prefill
      const std::uint32_t rec_b = is_fp4 ? (kHd / 2U + kHd / 16U) : (kHd * 2U);
      id<MTLBuffer> b_comp = run_store(is_fp4);
      id<MTLBuffer> b_q = make_buf(static_cast<std::size_t>(seq_len) * kHeads * kHd * sizeof(float));
      id<MTLBuffer> b_kvc = make_buf(static_cast<std::size_t>(seq_len) * kHd * sizeof(float));
      id<MTLBuffer> b_topk = make_buf(std::max<std::size_t>(1U, static_cast<std::size_t>(seq_len) * comp_k) * sizeof(std::int32_t));
      id<MTLBuffer> b_ref = make_buf(static_cast<std::size_t>(seq_len) * kHeads * kHd * sizeof(float));
      id<MTLBuffer> b_got = make_buf(static_cast<std::size_t>(seq_len) * kHeads * kHd * sizeof(float));
      for (std::uint32_t i = 0; i < seq_len * kHeads * kHd; ++i)
        static_cast<float *>(b_q.contents)[i] = nd(rng);
      for (std::uint32_t i = 0; i < seq_len * kHd; ++i)
        static_cast<float *>(b_kvc.contents)[i] = nd(rng);
      auto *tp = static_cast<std::int32_t *>(b_topk.contents);
      for (std::uint32_t t = 0; t < seq_len; ++t) {
        for (std::uint32_t k = 0; k < comp_k; ++k) {
          tp[t * comp_k + k] = (k + 7U == comp_k) ? -1 : static_cast<std::int32_t>((t * 13U + k * 7U) % kMaxComp);
        }
      }
      Csa2AttnP ap{1U, seq_len, kHeads, kHd, kRd, kWin, start_pos, comp_k, kMaxComp,
                   is_fp4 ? 1U : 0U, rec_b, 0U, 1U, scale};
      {
        id<MTLCommandBuffer> cb = [q_cmd commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_ref];
        [enc setBuffer:b_q offset:0 atIndex:0];
        [enc setBuffer:b_win offset:0 atIndex:1];
        [enc setBuffer:b_comp offset:0 atIndex:2];
        [enc setBuffer:b_sink offset:0 atIndex:3];
        [enc setBuffer:b_topk offset:0 atIndex:4];
        [enc setBuffer:b_invf offset:0 atIndex:5];
        [enc setBuffer:b_ref offset:0 atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        [enc setBuffer:b_kvc offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(seq_len * kHeads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        require([cb error] == nil, std::string("ref CSA2 failed: ") + tag);
      }
      {
        id<MTLCommandBuffer> cb = [q_cmd commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (kind == 0) {
          [enc setComputePipelineState:p_reg];
          [enc setBuffer:b_q offset:0 atIndex:0];
          [enc setBuffer:b_win offset:0 atIndex:1];
          [enc setBuffer:b_comp offset:0 atIndex:2];
          [enc setBuffer:b_sink offset:0 atIndex:3];
          [enc setBuffer:b_topk offset:0 atIndex:4];
          [enc setBuffer:b_invf offset:0 atIndex:5];
          [enc setBuffer:b_got offset:0 atIndex:6];
          [enc setBytes:&ap length:sizeof(ap) atIndex:7];
          [enc setBuffer:b_kvc offset:0 atIndex:8];
          [enc dispatchThreadgroups:MTLSizeMake(seq_len * kHeads, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (kind == 1) {
          constexpr std::uint32_t kSplits = 16U;
          id<MTLBuffer> b_lse = make_buf(static_cast<std::size_t>(seq_len) * kHeads * kSplits * 2U * sizeof(float));
          id<MTLBuffer> b_acc = make_buf(static_cast<std::size_t>(seq_len) * kHeads * kSplits * kHd * sizeof(float));
          Csa2SplitP sp{1U, seq_len, kHeads, kHd, kRd, kWin, start_pos, comp_k, kMaxComp,
                        is_fp4 ? 1U : 0U, rec_b, 0U, 1U, kSplits, scale};
          [enc setComputePipelineState:p_mqa_s];
          [enc setBuffer:b_q offset:0 atIndex:0];
          [enc setBuffer:b_win offset:0 atIndex:1];
          [enc setBuffer:b_comp offset:0 atIndex:2];
          [enc setBuffer:b_topk offset:0 atIndex:3];
          [enc setBuffer:b_kvc offset:0 atIndex:4];
          [enc setBuffer:b_lse offset:0 atIndex:5];
          [enc setBuffer:b_acc offset:0 atIndex:6];
          [enc setBytes:&sp length:sizeof(sp) atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake(seq_len * (kHeads >> 2U), kSplits, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding];
          enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:p_mqa_r];
          [enc setBuffer:b_lse offset:0 atIndex:0];
          [enc setBuffer:b_acc offset:0 atIndex:1];
          [enc setBuffer:b_sink offset:0 atIndex:2];
          [enc setBuffer:b_invf offset:0 atIndex:3];
          [enc setBuffer:b_got offset:0 atIndex:4];
          [enc setBytes:&sp length:sizeof(sp) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(seq_len * kHeads, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
          [enc setComputePipelineState:p_nax_p];
          [enc setBuffer:b_q offset:0 atIndex:0];
          [enc setBuffer:b_win offset:0 atIndex:1];
          [enc setBuffer:b_comp offset:0 atIndex:2];
          [enc setBuffer:b_sink offset:0 atIndex:3];
          [enc setBuffer:b_topk offset:0 atIndex:4];
          [enc setBuffer:b_invf offset:0 atIndex:5];
          [enc setBuffer:b_got offset:0 atIndex:6];
          [enc setBytes:&ap length:sizeof(ap) atIndex:7];
          [enc setBuffer:b_kvc offset:0 atIndex:8];
          [enc dispatchThreadgroups:MTLSizeMake(seq_len, kHeads >> 4U, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        require([cb error] == nil, std::string("fast CSA2 failed: ") + tag);
      }
      const std::size_t n = static_cast<std::size_t>(seq_len) * kHeads * kHd;
      std::vector<float> vref(n), vgot(n);
      std::memcpy(vref.data(), b_ref.contents, n * sizeof(float));
      std::memcpy(vgot.data(), b_got.contents, n * sizeof(float));
      float max_abs = 0.0F;
      for (std::size_t i = 0; i < n; ++i) {
        require(std::isfinite(vgot[i]), std::string("Non-finite CSA2 output: ") + tag);
        max_abs = std::max(max_abs, std::fabs(vref[i] - vgot[i]));
      }
      const double cs = cosine_sim(vref, vgot);
      std::cout << "[unit] CSA2-512 " << tag << " max_abs=" << max_abs << " cos=" << cs << "\n";
      require(max_abs <= 2.0e-3F && cs >= 0.99999,
              std::string("CSA2-512 parity failed for ") + tag +
                  " max_abs=" + std::to_string(max_abs) + " cos=" + std::to_string(cs));
    };

    const bool is_apple10 = ([dev supportsFamily:MTLGPUFamilyApple10] == YES);
    check_case("reg_attn_bf16", 1U, 12U, 6U, false, 0);
    check_case("reg_attn_fp4", 1U, 12U, 6U, true, 0);
    check_case("mqa_splitkv_s1_bf16", 1U, 512U, 512U, false, 1);
    check_case("mqa_splitkv_s1_fp4", 1U, 512U, 512U, true, 1);
    check_case("mqa_splitkv_s6_bf16", 6U, 512U, 512U, false, 1);
    check_case("mqa_splitkv_s6_fp4", 6U, 512U, 512U, true, 1);
    if (is_apple10) {
      check_case("nax_prefill_s32_bf16", 32U, 512U, 512U, false, 2);
      check_case("nax_prefill_s32_fp4", 32U, 512U, 512U, true, 2);
    } else {
      std::cout << "[unit] CSA2-512 nax_prefill_s32 skipped (Apple10 only)\n";
    }
  }

  // 13. Stage S2 GPU parity tests (fused HC, 16-lane Sinkhorn, coalesced MIVFP4/Q8)
  {
    struct HcMixP { std::uint32_t rows, mix_hc, hc_dim; float norm_eps; };
    struct HcSplitP { std::uint32_t n, hc_mult, sinkhorn_iters; float eps; };
    struct HcSplitSKP {
      std::uint32_t n, hc_mult, mix_hc, hc_dim, sinkhorn_iters;
      float eps, norm_eps;
    };
    struct HcPreRmsP { std::uint32_t rows, dim, hc_mult, write_bf16; float eps; };
    struct HcPostV4P { std::uint32_t n, d, hc_mult; };
    struct HcPostColP {
      std::uint32_t rows, dim, hc_mult, has_x_sub_add;
      float eps;
    };
    struct Mivfp4P { std::uint32_t n, k, padded_k, bn, padded_n; };
    struct Mivfp4SmP { std::uint32_t n, k, padded_k, bn, padded_n, rows; };
    struct Mivfp4SwP { std::uint32_t n, k, padded_k, bn, padded_n; float swiglu_limit; };
    struct Mivfp4SwSmP {
      std::uint32_t n, k, padded_k, bn, padded_n, rows;
      float swiglu_limit;
    };
    struct Q8SmP {
      std::uint32_t n_per_group, group_in, o_groups, groups_per_row, q8_out_k;
      std::uint32_t rows, y_stride;
    };

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    require(dev != nil, "No Metal device for Stage S2 parity");
    id<MTLCommandQueue> q_cmd = [dev newCommandQueue];
    NSError *err = nil;
    auto load_lib = [&](const char *fname) -> id<MTLLibrary> {
      const auto lp = kernel_dir / fname;
      id<MTLLibrary> l = [dev
          newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:lp.c_str()]]
                      error:&err];
      require(l != nil, std::string("Failed to load ") + fname);
      return l;
    };
    id<MTLLibrary> lib_be = load_lib("omlx_m5_deepseek_v41_backend.metallib");
    id<MTLLibrary> lib_hc = load_lib("omlx_m5_deepseek_v41_hc.metallib");
    auto make_pso = [&](id<MTLLibrary> l, const char *fn) -> id<MTLComputePipelineState> {
      id<MTLFunction> f = [l newFunctionWithName:[NSString stringWithUTF8String:fn]];
      require(f != nil, std::string("Missing S2 kernel: ") + fn);
      NSError *perr = nil;
      id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:f error:&perr];
      require(pso != nil, std::string("Failed S2 PSO: ") + fn);
      return pso;
    };
    auto make_buf = [&](std::size_t bytes) -> id<MTLBuffer> {
      id<MTLBuffer> b = [dev newBufferWithLength:std::max<std::size_t>(16U, bytes)
                                         options:MTLResourceStorageModeShared];
      require(b != nil, "Failed S2 test buffer alloc");
      return b;
    };
    auto f32_to_bf16 = [](float x) -> std::uint16_t {
      std::uint32_t u = 0;
      std::memcpy(&u, &x, 4);
      u += 0x7FFFU + ((u >> 16U) & 1U);
      return static_cast<std::uint16_t>(u >> 16U);
    };
    auto check_pair = [&](const char *tag, id<MTLBuffer> b_ref, id<MTLBuffer> b_got,
                          std::size_t n, float tol) {
      std::vector<float> vr(n), vg(n);
      std::memcpy(vr.data(), b_ref.contents, n * sizeof(float));
      std::memcpy(vg.data(), b_got.contents, n * sizeof(float));
      float max_abs = 0.0F;
      float max_ref = 0.0F;
      float max_rel = 0.0F;
      for (std::size_t i = 0; i < n; ++i) {
        require(std::isfinite(vg[i]), std::string("Non-finite S2 output: ") + tag);
        const float d = std::fabs(vr[i] - vg[i]);
        const float ar = std::fabs(vr[i]);
        max_abs = std::max(max_abs, d);
        max_ref = std::max(max_ref, ar);
        max_rel = std::max(max_rel, d / std::max(1.0F, ar));
      }
      const double cs = cosine_sim(vr, vg);
      std::cout << "[unit] S2 " << tag << " max_abs=" << max_abs
                << " max_ref=" << max_ref << " rel=" << max_rel
                << " cos=" << cs << "\n";
      require(max_rel <= tol && cs >= 0.999999,
              std::string("S2 parity failed for ") + tag +
                  " max_abs=" + std::to_string(max_abs) +
                  " rel=" + std::to_string(max_rel) +
                  " cos=" + std::to_string(cs));
    };

    std::mt19937 rng(20261220U);
    std::normal_distribution<float> nd(0.0F, 0.35F);

    // 13a. HC post+collapse+rmsnorm + SmallM mix_proj + 16-lane Sinkhorn (dim=5120, hc=4)
    {
      id<MTLComputePipelineState> p_add = make_pso(lib_be, "dsv41_add_f32");
      id<MTLComputePipelineState> p_post = make_pso(lib_be, "dsv41_hc_post_vec4_f32");
      id<MTLComputePipelineState> p_pre = make_pso(lib_be, "dsv41_hc_pre_rmsnorm_bf16w_f32");
      id<MTLComputePipelineState> p_fuse = make_pso(lib_be, "dsv41_hc_post_collapse_rmsnorm_f32");
      id<MTLComputePipelineState> p_mix_ref = make_pso(lib_be, "dsv41_hc_mix_proj_f32");
      id<MTLComputePipelineState> p_sk_ref = make_pso(lib_hc, "dsv41_hc_split_sinkhorn_f32");
      id<MTLComputePipelineState> p_mix_sm = make_pso(lib_be, "dsv41_hc_mix_proj_splitk_smallm_f32");
      id<MTLComputePipelineState> p_sk_sk = make_pso(lib_be, "dsv41_hc_split_sinkhorn_splitk_f32");

      constexpr std::uint32_t kDim = 5120U;
      constexpr std::uint32_t kHc = 4U;
      constexpr std::uint32_t kMix = (2U + kHc) * kHc; // 24
      constexpr std::uint32_t kHcDim = kHc * kDim;
      constexpr float kEps = 1.0e-6F;

      for (std::uint32_t rows : {1U, 6U}) {
        for (std::uint32_t has_add : {0U, 1U}) {
          id<MTLBuffer> b_xs = make_buf(rows * kDim * sizeof(float));
          id<MTLBuffer> b_xa = make_buf(rows * kDim * sizeof(float));
          id<MTLBuffer> b_res = make_buf(rows * kHcDim * sizeof(float));
          id<MTLBuffer> b_post = make_buf(rows * kHc * sizeof(float));
          id<MTLBuffer> b_comb = make_buf(rows * kHc * kHc * sizeof(float));
          id<MTLBuffer> b_pre = make_buf(rows * kHc * sizeof(float));
          id<MTLBuffer> b_nw = make_buf(kDim * sizeof(std::uint16_t));
          id<MTLBuffer> b_tmp = make_buf(rows * kDim * sizeof(float));
          id<MTLBuffer> b_h_ref = make_buf(rows * kHcDim * sizeof(float));
          id<MTLBuffer> b_x_ref = make_buf(rows * kDim * sizeof(float));
          id<MTLBuffer> b_h_got = make_buf(rows * kHcDim * sizeof(float));
          id<MTLBuffer> b_x_got = make_buf(rows * kDim * sizeof(float));
          id<MTLBuffer> b_bf16 = make_buf(rows * kDim * sizeof(std::uint16_t));
          for (std::size_t i = 0; i < rows * kDim; ++i) {
            static_cast<float *>(b_xs.contents)[i] = nd(rng);
            static_cast<float *>(b_xa.contents)[i] = nd(rng);
          }
          for (std::size_t i = 0; i < rows * kHcDim; ++i)
            static_cast<float *>(b_res.contents)[i] = nd(rng);
          for (std::size_t i = 0; i < rows * kHc; ++i) {
            static_cast<float *>(b_post.contents)[i] = 0.5F + 0.1F * nd(rng);
            static_cast<float *>(b_pre.contents)[i] = 0.25F + 0.05F * nd(rng);
          }
          for (std::size_t i = 0; i < rows * kHc * kHc; ++i)
            static_cast<float *>(b_comb.contents)[i] = 0.25F + 0.05F * nd(rng);
          for (std::size_t i = 0; i < kDim; ++i)
            static_cast<std::uint16_t *>(b_nw.contents)[i] = f32_to_bf16(1.0F + 0.2F * nd(rng));

          id<MTLCommandBuffer> cb = [q_cmd commandBuffer];
          {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            id<MTLBuffer> x_use = b_xs;
            if (has_add) {
              std::uint32_t cnt = rows * kDim;
              [enc setComputePipelineState:p_add];
              [enc setBuffer:b_xs offset:0 atIndex:0];
              [enc setBuffer:b_xa offset:0 atIndex:1];
              [enc setBuffer:b_tmp offset:0 atIndex:2];
              [enc setBytes:&cnt length:4 atIndex:3];
              [enc dispatchThreadgroups:MTLSizeMake((cnt + 255U) / 256U, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              [enc endEncoding];
              enc = [cb computeCommandEncoder];
              x_use = b_tmp;
            }
            HcPostV4P pp{rows, kDim, kHc};
            const std::uint32_t tot4 = rows * kHc * (kDim >> 2U);
            [enc setComputePipelineState:p_post];
            [enc setBuffer:x_use offset:0 atIndex:0];
            [enc setBuffer:b_res offset:0 atIndex:1];
            [enc setBuffer:b_post offset:0 atIndex:2];
            [enc setBuffer:b_comb offset:0 atIndex:3];
            [enc setBuffer:b_h_ref offset:0 atIndex:4];
            [enc setBytes:&pp length:sizeof(pp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((tot4 + 255U) / 256U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            enc = [cb computeCommandEncoder];
            HcPreRmsP rp{rows, kDim, kHc, 0U, kEps};
            [enc setComputePipelineState:p_pre];
            [enc setBuffer:b_h_ref offset:0 atIndex:0];
            [enc setBuffer:b_pre offset:0 atIndex:1];
            [enc setBuffer:b_nw offset:0 atIndex:2];
            [enc setBuffer:b_x_ref offset:0 atIndex:3];
            [enc setBuffer:b_bf16 offset:0 atIndex:4];
            [enc setBytes:&rp length:sizeof(rp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            enc = [cb computeCommandEncoder];
            HcPostColP fp{rows, kDim, kHc, has_add, kEps};
            [enc setComputePipelineState:p_fuse];
            [enc setBuffer:b_xs offset:0 atIndex:0];
            [enc setBuffer:b_xa offset:0 atIndex:1];
            [enc setBuffer:b_res offset:0 atIndex:2];
            [enc setBuffer:b_post offset:0 atIndex:3];
            [enc setBuffer:b_comb offset:0 atIndex:4];
            [enc setBuffer:b_pre offset:0 atIndex:5];
            [enc setBuffer:b_nw offset:0 atIndex:6];
            [enc setBuffer:b_h_got offset:0 atIndex:7];
            [enc setBuffer:b_x_got offset:0 atIndex:8];
            [enc setBytes:&fp length:sizeof(fp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
          }
          [cb commit];
          [cb waitUntilCompleted];
          require([cb error] == nil, "HC fused parity CB failed");
          std::string t1 = "hc_fuse_h_r" + std::to_string(rows) + "_a" + std::to_string(has_add);
          std::string t2 = "hc_fuse_x_r" + std::to_string(rows) + "_a" + std::to_string(has_add);
          check_pair(t1.c_str(), b_h_ref, b_h_got, rows * kHcDim, 1.0e-5F);
          check_pair(t2.c_str(), b_x_ref, b_x_got, rows * kDim, 1.0e-5F);
        }
      }

      // SmallM hc_mix_proj + 16-lane Sinkhorn (rows=6, hc=4, dim=5120)
      {
        constexpr std::uint32_t rows = 6U;
        id<MTLBuffer> b_h = make_buf(rows * kHcDim * sizeof(float));
        id<MTLBuffer> b_fn = make_buf(kMix * kHcDim * sizeof(float));
        id<MTLBuffer> b_mix = make_buf(rows * kMix * sizeof(float));
        id<MTLBuffer> b_part = make_buf(rows * kMix * 4U * 2U * sizeof(float));
        id<MTLBuffer> b_sc = make_buf(3U * sizeof(float));
        id<MTLBuffer> b_bs = make_buf(kMix * sizeof(float));
        id<MTLBuffer> b_pre_r = make_buf(rows * kHc * sizeof(float));
        id<MTLBuffer> b_post_r = make_buf(rows * kHc * sizeof(float));
        id<MTLBuffer> b_comb_r = make_buf(rows * kHc * kHc * sizeof(float));
        id<MTLBuffer> b_pre_g = make_buf(rows * kHc * sizeof(float));
        id<MTLBuffer> b_post_g = make_buf(rows * kHc * sizeof(float));
        id<MTLBuffer> b_comb_g = make_buf(rows * kHc * kHc * sizeof(float));
        for (std::size_t i = 0; i < rows * kHcDim; ++i)
          static_cast<float *>(b_h.contents)[i] = nd(rng);
        for (std::size_t i = 0; i < kMix * kHcDim; ++i)
          static_cast<float *>(b_fn.contents)[i] = nd(rng) * 0.05F;
        for (std::size_t i = 0; i < 3U; ++i)
          static_cast<float *>(b_sc.contents)[i] = 0.5F;
        for (std::size_t i = 0; i < kMix; ++i)
          static_cast<float *>(b_bs.contents)[i] = nd(rng) * 0.2F;

        id<MTLCommandBuffer> cb = [q_cmd commandBuffer];
        HcMixP mp{rows, kMix, kHcDim, kEps};
        HcSplitP sp{rows, kHc, 20U, kEps};
        HcSplitSKP skp{rows, kHc, kMix, kHcDim, 20U, kEps, kEps};
        {
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:p_mix_ref];
          [enc setBuffer:b_h offset:0 atIndex:0];
          [enc setBuffer:b_fn offset:0 atIndex:1];
          [enc setBuffer:b_mix offset:0 atIndex:2];
          [enc setBytes:&mp length:sizeof(mp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(kMix, rows, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding];
          enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:p_sk_ref];
          [enc setBuffer:b_mix offset:0 atIndex:0];
          [enc setBuffer:b_sc offset:0 atIndex:1];
          [enc setBuffer:b_bs offset:0 atIndex:2];
          [enc setBuffer:b_pre_r offset:0 atIndex:3];
          [enc setBuffer:b_post_r offset:0 atIndex:4];
          [enc setBuffer:b_comb_r offset:0 atIndex:5];
          [enc setBytes:&sp length:sizeof(sp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          [enc endEncoding];
          enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:p_mix_sm];
          [enc setBuffer:b_h offset:0 atIndex:0];
          [enc setBuffer:b_fn offset:0 atIndex:1];
          [enc setBuffer:b_part offset:0 atIndex:2];
          [enc setBytes:&mp length:sizeof(mp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(kMix, 1, 4)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding];
          enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:p_sk_sk];
          [enc setBuffer:b_part offset:0 atIndex:0];
          [enc setBuffer:b_sc offset:0 atIndex:1];
          [enc setBuffer:b_bs offset:0 atIndex:2];
          [enc setBuffer:b_pre_g offset:0 atIndex:3];
          [enc setBuffer:b_post_g offset:0 atIndex:4];
          [enc setBuffer:b_comb_g offset:0 atIndex:5];
          [enc setBytes:&skp length:sizeof(skp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        require([cb error] == nil, "HC smallm+sinkhorn CB failed");
        check_pair("hc_sm_pre", b_pre_r, b_pre_g, rows * kHc, 1.0e-5F);
        check_pair("hc_sm_post", b_post_r, b_post_g, rows * kHc, 1.0e-5F);
        check_pair("hc_sm_comb", b_comb_r, b_comb_g, rows * kHc * kHc, 1.0e-5F);
      }
    }

    // 13b. Coalesced 16-row MIVFP4 GEMV / SmallM / SwiGLU (N=1024, K=1280)
    {
      id<MTLComputePipelineState> p_g1_r = make_pso(lib_be, "dsv41_mivfp4_nax_v2_gemv_f32");
      id<MTLComputePipelineState> p_g1_g = make_pso(lib_be, "dsv41_mivfp4_nax_v2_gemv_coal16_f32");
      id<MTLComputePipelineState> p_sm_r = make_pso(lib_be, "dsv41_mivfp4_nax_v2_gemv_smallm_f32");
      id<MTLComputePipelineState> p_sm_g = make_pso(lib_be, "dsv41_mivfp4_nax_v2_gemv_smallm_coal16_f32");
      id<MTLComputePipelineState> p_sw1_r = make_pso(lib_be, "dsv41_mivfp4_nax_v2_gate_up_swiglu_gemv_f32");
      id<MTLComputePipelineState> p_sw1_g = make_pso(lib_be, "dsv41_mivfp4_nax_v2_gate_up_swiglu_gemv_coal16_f32");
      id<MTLComputePipelineState> p_swm_r = make_pso(lib_be, "dsv41_mivfp4_nax_v2_gate_up_swiglu_smallm_f32");
      id<MTLComputePipelineState> p_swm_g = make_pso(lib_be, "dsv41_mivfp4_nax_v2_gate_up_swiglu_smallm_coal16_f32");

      constexpr std::uint32_t kN = 1024U, kK = 1280U, kBn = 16U;
      constexpr std::uint32_t kGrps = kK / 64U;
      id<MTLBuffer> b_x = make_buf(6U * kK * sizeof(float));
      id<MTLBuffer> b_c1 = make_buf((kN / kBn) * kGrps * kBn * 32U);
      id<MTLBuffer> b_m1 = make_buf(kGrps * kN * sizeof(std::uint32_t));
      id<MTLBuffer> b_c3 = make_buf((kN / kBn) * kGrps * kBn * 32U);
      id<MTLBuffer> b_m3 = make_buf(kGrps * kN * sizeof(std::uint32_t));
      for (std::size_t i = 0; i < 6U * kK; ++i)
        static_cast<float *>(b_x.contents)[i] = nd(rng);
      for (std::size_t i = 0; i < b_c1.length; ++i) {
        static_cast<std::uint8_t *>(b_c1.contents)[i] = static_cast<std::uint8_t>(rng() & 0xFFU);
        static_cast<std::uint8_t *>(b_c3.contents)[i] = static_cast<std::uint8_t>(rng() & 0xFFU);
      }
      const std::uint32_t super_bf16 = static_cast<std::uint32_t>(f32_to_bf16(0.02F));
      for (std::size_t i = 0; i < kGrps * kN; ++i) {
        // valid bfloat16 super-scale in low 16 bits + random 4x4b sub-scales
        static_cast<std::uint32_t *>(b_m1.contents)[i] =
            super_bf16 | ((static_cast<std::uint32_t>(rng()) & 0xFFFFU) << 16U);
        static_cast<std::uint32_t *>(b_m3.contents)[i] =
            super_bf16 | ((static_cast<std::uint32_t>(rng()) & 0xFFFFU) << 16U);
      }

      // M=1 GEMV
      {
        id<MTLBuffer> b_r = make_buf(kN * sizeof(float));
        id<MTLBuffer> b_g = make_buf(kN * sizeof(float));
        Mivfp4P p{kN, kK, kK, kBn, kN};
        id<MTLCommandBuffer> cb = [q_cmd commandBuffer];
        {
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:p_g1_r];
          [enc setBuffer:b_x offset:0 atIndex:0];
          [enc setBuffer:b_c1 offset:0 atIndex:1];
          [enc setBuffer:b_m1 offset:0 atIndex:2];
          [enc setBuffer:b_r offset:0 atIndex:3];
          [enc setBytes:&p length:sizeof(p) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(kN / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding];
          enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:p_g1_g];
          [enc setBuffer:b_x offset:0 atIndex:0];
          [enc setBuffer:b_c1 offset:0 atIndex:1];
          [enc setBuffer:b_m1 offset:0 atIndex:2];
          [enc setBuffer:b_g offset:0 atIndex:3];
          [enc setBytes:&p length:sizeof(p) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(kN / 16U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        require([cb error] == nil, "mivfp4 coal16 M=1 failed");
        check_pair("mivfp4_coal16_m1", b_r, b_g, kN, 1.0e-4F);
      }
      // SmallM M=2,4,6
      for (std::uint32_t rows : {2U, 4U, 6U}) {
        id<MTLBuffer> b_r = make_buf(rows * kN * sizeof(float));
        id<MTLBuffer> b_g = make_buf(rows * kN * sizeof(float));
        Mivfp4SmP p{kN, kK, kK, kBn, kN, rows};
        id<MTLCommandBuffer> cb = [q_cmd commandBuffer];
        {
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:p_sm_r];
          [enc setBuffer:b_x offset:0 atIndex:0];
          [enc setBuffer:b_c1 offset:0 atIndex:1];
          [enc setBuffer:b_m1 offset:0 atIndex:2];
          [enc setBuffer:b_r offset:0 atIndex:3];
          [enc setBytes:&p length:sizeof(p) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(kN / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding];
          enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:p_sm_g];
          [enc setBuffer:b_x offset:0 atIndex:0];
          [enc setBuffer:b_c1 offset:0 atIndex:1];
          [enc setBuffer:b_m1 offset:0 atIndex:2];
          [enc setBuffer:b_g offset:0 atIndex:3];
          [enc setBytes:&p length:sizeof(p) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(kN / 16U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        require([cb error] == nil, "mivfp4 smallm coal16 failed");
        check_pair(("mivfp4_sm_coal16_m" + std::to_string(rows)).c_str(), b_r, b_g, rows * kN, 1.0e-4F);
      }
      // SwiGLU M=1 & M=6
      {
        id<MTLBuffer> b_r = make_buf(kN * sizeof(float));
        id<MTLBuffer> b_g = make_buf(kN * sizeof(float));
        Mivfp4SwP p{kN, kK, kK, kBn, kN, 10.0F};
        id<MTLCommandBuffer> cb = [q_cmd commandBuffer];
        {
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:p_sw1_r];
          [enc setBuffer:b_x offset:0 atIndex:0];
          [enc setBuffer:b_c1 offset:0 atIndex:1];
          [enc setBuffer:b_m1 offset:0 atIndex:2];
          [enc setBuffer:b_c3 offset:0 atIndex:3];
          [enc setBuffer:b_m3 offset:0 atIndex:4];
          [enc setBuffer:b_r offset:0 atIndex:5];
          [enc setBytes:&p length:sizeof(p) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(kN / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding];
          enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:p_sw1_g];
          [enc setBuffer:b_x offset:0 atIndex:0];
          [enc setBuffer:b_c1 offset:0 atIndex:1];
          [enc setBuffer:b_m1 offset:0 atIndex:2];
          [enc setBuffer:b_c3 offset:0 atIndex:3];
          [enc setBuffer:b_m3 offset:0 atIndex:4];
          [enc setBuffer:b_g offset:0 atIndex:5];
          [enc setBytes:&p length:sizeof(p) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(kN / 16U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        require([cb error] == nil, "mivfp4 swiglu coal16 M=1 failed");
        check_pair("mivfp4_swiglu_coal16_m1", b_r, b_g, kN, 1.0e-4F);
      }
      {
        constexpr std::uint32_t rows = 6U;
        id<MTLBuffer> b_r = make_buf(rows * kN * sizeof(float));
        id<MTLBuffer> b_g = make_buf(rows * kN * sizeof(float));
        Mivfp4SwSmP p{kN, kK, kK, kBn, kN, rows, 10.0F};
        id<MTLCommandBuffer> cb = [q_cmd commandBuffer];
        {
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:p_swm_r];
          [enc setBuffer:b_x offset:0 atIndex:0];
          [enc setBuffer:b_c1 offset:0 atIndex:1];
          [enc setBuffer:b_m1 offset:0 atIndex:2];
          [enc setBuffer:b_c3 offset:0 atIndex:3];
          [enc setBuffer:b_m3 offset:0 atIndex:4];
          [enc setBuffer:b_r offset:0 atIndex:5];
          [enc setBytes:&p length:sizeof(p) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(kN / 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding];
          enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:p_swm_g];
          [enc setBuffer:b_x offset:0 atIndex:0];
          [enc setBuffer:b_c1 offset:0 atIndex:1];
          [enc setBuffer:b_m1 offset:0 atIndex:2];
          [enc setBuffer:b_c3 offset:0 atIndex:3];
          [enc setBuffer:b_m3 offset:0 atIndex:4];
          [enc setBuffer:b_g offset:0 atIndex:5];
          [enc setBytes:&p length:sizeof(p) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(kN / 16U, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        require([cb error] == nil, "mivfp4 swiglu smallm coal16 M=6 failed");
        check_pair("mivfp4_swiglu_coal16_m6", b_r, b_g, rows * kN, 1.0e-4F);
      }
    }

    // 13c. Coalesced 16-row Q8 SmallM (o_groups=1 & o_groups=8, odd k_groups=5)
    {
      id<MTLComputePipelineState> p_q8_r = make_pso(lib_be, "dsv41_q8_g64_gemv_smallm_f32");
      id<MTLComputePipelineState> p_q8_g = make_pso(lib_be, "dsv41_q8_g64_gemv_smallm_coal16_f32");
      for (std::uint32_t og : {1U, 8U}) {
        const std::uint32_t n_pg = (og == 1U) ? 1024U : 128U;
        const std::uint32_t g_in = 320U; // odd k_groups = 5
        const std::uint32_t grps = g_in / 64U;
        const std::uint32_t n_tot = og * n_pg;
        id<MTLBuffer> b_x = make_buf(6U * og * g_in * sizeof(float));
        id<MTLBuffer> b_c = make_buf(n_tot * g_in);
        id<MTLBuffer> b_s = make_buf(n_tot * grps * sizeof(std::uint16_t));
        id<MTLBuffer> b_b = make_buf(n_tot * grps * sizeof(std::uint16_t));
        for (std::size_t i = 0; i < 6U * og * g_in; ++i)
          static_cast<float *>(b_x.contents)[i] = nd(rng);
        for (std::size_t i = 0; i < n_tot * g_in; ++i)
          static_cast<std::uint8_t *>(b_c.contents)[i] = static_cast<std::uint8_t>(rng() & 0xFFU);
        for (std::size_t i = 0; i < n_tot * grps; ++i) {
          static_cast<std::uint16_t *>(b_s.contents)[i] = f32_to_bf16(0.01F);
          static_cast<std::uint16_t *>(b_b.contents)[i] = f32_to_bf16(-1.28F);
        }
        for (std::uint32_t rows : {2U, 4U, 6U}) {
          id<MTLBuffer> b_r = make_buf(rows * n_tot * sizeof(float));
          id<MTLBuffer> b_g = make_buf(rows * n_tot * sizeof(float));
          Q8SmP p{n_pg, g_in, og, grps, g_in, rows, n_tot};
          id<MTLCommandBuffer> cb = [q_cmd commandBuffer];
          {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_q8_r];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_c offset:0 atIndex:1];
            [enc setBuffer:b_s offset:0 atIndex:2];
            [enc setBuffer:b_b offset:0 atIndex:3];
            [enc setBuffer:b_r offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((n_pg + 3U) / 4U, og, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_q8_g];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_c offset:0 atIndex:1];
            [enc setBuffer:b_s offset:0 atIndex:2];
            [enc setBuffer:b_b offset:0 atIndex:3];
            [enc setBuffer:b_g offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((n_pg + 15U) / 16U, og, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
          }
          [cb commit];
          [cb waitUntilCompleted];
          require([cb error] == nil, "q8 smallm coal16 failed");
          std::string tag = "q8_coal16_og" + std::to_string(og) + "_m" + std::to_string(rows);
          check_pair(tag.c_str(), b_r, b_g, rows * n_tot, 1.0e-4F);
        }
      }
    }
  }

  // 11. WP3 run_kl_eval boundary check (len rows read for stream alignment, pos in [0..len-2] scored)
  {
    const auto kl_dir = cleanup.dir / "kl_unit";
    std::filesystem::create_directories(kl_dir);
    const std::vector<std::int32_t> doc0 = {5, 19, 42, 7, 101, 200};   // 5 scored
    const std::vector<std::int32_t> doc1 = {3, 8, 22, 45, 77};         // 4 scored
    const auto write_u32 = [](std::ofstream &os, std::uint32_t v) {
      os.write(reinterpret_cast<const char *>(&v), 4);
    };
    const auto tok_path = kl_dir / "tokens.ds7c";
    {
      std::ofstream os(tok_path, std::ios::binary);
      os.write("DS7C", 4);
      write_u32(os, 2U);
      for (const auto *dp : {&doc0, &doc1}) {
        write_u32(os, static_cast<std::uint32_t>(dp->size()));
        os.write(reinterpret_cast<const char *>(dp->data()),
                 static_cast<std::streamsize>(dp->size() * sizeof(std::int32_t)));
      }
    }
    const auto meta_path = kl_dir / "meta.json";
    {
      Json mj = {
          {"docs", Json::array({
                       {{"subset", "aya"}, {"lang", "en"}},
                       {{"subset", "code"}, {"lang", "py"}},
                   })},
      };
      std::ofstream mf(meta_path);
      mf << mj.dump();
    }
    const auto teacher_path = kl_dir / "teacher.bin";
    {
      std::ofstream tf(teacher_path, std::ios::binary);
      for (const auto *dp : {&doc0, &doc1}) {
        be.compute_full_logits(
            *dp, 4, [&](std::int32_t /*rs*/, std::int32_t rc, std::span<const float> logits) {
              const std::uint32_t V = static_cast<std::uint32_t>(be.config().vocab_size);
              std::vector<std::uint16_t> fp16_row(V);
              for (std::int32_t r = 0; r < rc; ++r) {
                const float *lp = logits.data() + static_cast<std::size_t>(r) * V;
                for (std::uint32_t v = 0; v < V; ++v) fp16_row[v] = f32_to_fp16_bits(lp[v]);
                tf.write(reinterpret_cast<const char *>(fp16_row.data()),
                         static_cast<std::streamsize>(V * sizeof(std::uint16_t)));
              }
            });
      }
    }
    const auto out_kl = kl_dir / "kl_out.json";
    require(run_kl_eval(kernel_dir, cleanup.dir, tok_path, meta_path, teacher_path, out_kl, 4U, 0U) == 0,
            "run_kl_eval failed in unit boundary check");
    const Json kj = Json::parse(std::ifstream(out_kl));
    require(kj.at("aya_tokens").get<std::uint64_t>() == 5ULL,
            "Expected aya_tokens == 5 (excluding trailing len-1)");
    require(kj.at("code_tokens").get<std::uint64_t>() == 4ULL,
            "Expected code_tokens == 4 (excluding trailing len-1)");
    require(kj.at("aya_kl").get<double>() < 1e-4 && kj.at("code_kl").get<double>() < 1e-4,
            "Expected self-teacher KL < 1e-4");
    require(kj.at("top1_agreement").get<double>() == 1.0,
            "Expected self-teacher top1_agreement == 1.0");

    // 11b. Verify --aya-docs / --code-docs subset skipping keeps teacher stream aligned
    const std::vector<std::int32_t> doc_skip = {11, 13, 17, 23, 29, 31, 37}; // skipped aya doc (7 rows)
    const auto tok3_path = kl_dir / "tokens3.ds7c";
    {
      std::ofstream os(tok3_path, std::ios::binary);
      os.write("DS7C", 4);
      write_u32(os, 3U);
      for (const auto *dp : {&doc0, &doc_skip, &doc1}) {
        write_u32(os, static_cast<std::uint32_t>(dp->size()));
        os.write(reinterpret_cast<const char *>(dp->data()),
                 static_cast<std::streamsize>(dp->size() * sizeof(std::int32_t)));
      }
    }
    const auto meta3_path = kl_dir / "meta3.json";
    {
      Json mj = {
          {"docs", Json::array({
                       {{"subset", "aya"}, {"lang", "en"}},
                       {{"subset", "aya"}, {"lang", "zh"}},
                       {{"subset", "code"}, {"lang", "py"}},
                   })},
      };
      std::ofstream mf(meta3_path);
      mf << mj.dump();
    }
    const auto teacher3_path = kl_dir / "teacher3.bin";
    {
      std::ofstream tf(teacher3_path, std::ios::binary);
      for (const auto *dp : {&doc0, &doc_skip, &doc1}) {
        be.compute_full_logits(
            *dp, 4, [&](std::int32_t /*rs*/, std::int32_t rc, std::span<const float> logits) {
              const std::uint32_t V = static_cast<std::uint32_t>(be.config().vocab_size);
              std::vector<std::uint16_t> fp16_row(V);
              for (std::int32_t r = 0; r < rc; ++r) {
                const float *lp = logits.data() + static_cast<std::size_t>(r) * V;
                for (std::uint32_t v = 0; v < V; ++v) fp16_row[v] = f32_to_fp16_bits(lp[v]);
                tf.write(reinterpret_cast<const char *>(fp16_row.data()),
                         static_cast<std::streamsize>(V * sizeof(std::uint16_t)));
              }
            });
      }
    }
    const auto out_kl3 = kl_dir / "kl_out3.json";
    require(run_kl_eval(kernel_dir, cleanup.dir, tok3_path, meta3_path, teacher3_path, out_kl3, 4U, 0U, 1U, 1U) == 0,
            "run_kl_eval subset seek failed in unit check");
    const Json k3j = Json::parse(std::ifstream(out_kl3));
    require(k3j.at("aya_docs_evaluated").get<std::uint32_t>() == 1U &&
                k3j.at("code_docs_evaluated").get<std::uint32_t>() == 1U,
            "Expected 1 aya doc and 1 code doc evaluated");
    require(k3j.at("aya_tokens").get<std::uint64_t>() == 5ULL &&
                k3j.at("code_tokens").get<std::uint64_t>() == 4ULL,
            "Expected skipped doc rows not scored and alignment preserved");
    require(k3j.at("aya_kl").get<double>() < 1e-4 && k3j.at("code_kl").get<double>() < 1e-4 &&
                k3j.at("top1_agreement").get<double>() == 1.0,
            "Expected subset seek self-teacher KL < 1e-4 & top1 == 1.0");
  }

  // S3-A parity checks: V3 (M=1) vs RowExact fallback, V4_BM8 (M=4, M=6) vs BM=16 NAX fallback
  {
    auto eval_with_flags = [&](const char *dis_dec, const char *dis_ver,
                               std::int32_t chunk) -> std::vector<float> {
      if (dis_dec) ::setenv("OMLX_M5_DISABLE_MIVT_DECODE", dis_dec, 1);
      else ::unsetenv("OMLX_M5_DISABLE_MIVT_DECODE");
      if (dis_ver) ::setenv("OMLX_M5_DISABLE_DSV41_VERIFY_VIA_DECODE", dis_ver, 1);
      else ::unsetenv("OMLX_M5_DISABLE_DSV41_VERIFY_VIA_DECODE");
      LoadOptions s_opts;
      s_opts.model_dir = cleanup.dir.string();
      s_opts.max_concurrency = 4;
      s_opts.max_context = 128;
      s_opts.path_overrides["kernel_directory"] = kernel_dir.string();
      s_opts.path_overrides["kv_dtype"] = "bf16";
      DeepSeekV41Backend s_be(std::move(s_opts));
      std::vector<float> out(prompt.size() * 256U);
      s_be.compute_full_logits(
          prompt, chunk,
          [&](std::int32_t r0, std::int32_t, std::span<const float> logits) {
            std::copy(logits.begin(), logits.end(),
                      out.begin() + static_cast<std::ptrdiff_t>(r0) * 256);
          });
      ::unsetenv("OMLX_M5_DISABLE_MIVT_DECODE");
      ::unsetenv("OMLX_M5_DISABLE_DSV41_VERIFY_VIA_DECODE");
      return out;
    };
    auto max_abs_diff = [](const std::vector<float> &a, const std::vector<float> &b) {
      double m = 0.0;
      for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(double(a[i]) - double(b[i])));
      return m;
    };
    const auto ar_on  = eval_with_flags("0", "0", 1);
    const auto ar_off = eval_with_flags("1", "0", 1);
    const double ar_cos = cosine_sim(ar_off, ar_on);
    const double ar_max = max_abs_diff(ar_off, ar_on);
    std::cout << "[unit] S3-A V3 (M=1) vs RowExact: cos=" << ar_cos
              << " max_abs=" << ar_max << "\n";
    require(ar_cos >= 0.999999 && ar_max <= 1e-4,
            "S3-A V3 M=1 parity failed: cos=" + std::to_string(ar_cos) +
                " max_abs=" + std::to_string(ar_max));
    for (std::int32_t m_chk : {4, 6}) {
      const auto v_on  = eval_with_flags("0", "0", m_chk);
      const auto v_off = eval_with_flags("0", "1", m_chk);
      const double v_cos = cosine_sim(v_off, v_on);
      const double v_max = max_abs_diff(v_off, v_on);
      std::cout << "[unit] S3-A V4_BM8 (M=" << m_chk
                << ") vs BM16 NAX: cos=" << v_cos << " max_abs=" << v_max << "\n";
      require(v_cos >= 0.9999 && v_max <= 5e-2,
              "S3-A V4_BM8 M=" + std::to_string(m_chk) +
                  " parity failed: cos=" + std::to_string(v_cos) +
                  " max_abs=" + std::to_string(v_max));
    }
  }

  std::cout << "[unit] ALL Stage 7 parity, chunked prefill, MTP lossless, B=2 Engine & 0-bit determinism checks PASSED\n";
  return 0;
}

// Binary corpus loader for 763B KL / Passkey / Perf tools:
// Format: magic "DS7C" (4B), uint32 n_docs, then per doc:
//   uint32 len, int32[len] tokens
struct CorpusDoc {
  std::vector<std::int32_t> tokens;
};

std::vector<CorpusDoc> load_tokens_bin(const std::filesystem::path &p) {
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) throw std::runtime_error("Cannot open tokens bin: " + p.string());
  char magic[4]{};
  ifs.read(magic, 4);
  require(std::string_view(magic, 4) == "DS7C", "Bad DS7C tokens magic");
  std::uint32_t ndocs = 0;
  ifs.read(reinterpret_cast<char *>(&ndocs), 4);
  std::vector<CorpusDoc> out(ndocs);
  for (std::uint32_t i = 0; i < ndocs; ++i) {
    std::uint32_t len = 0;
    ifs.read(reinterpret_cast<char *>(&len), 4);
    out[i].tokens.resize(len);
    ifs.read(reinterpret_cast<char *>(out[i].tokens.data()),
             static_cast<std::streamsize>(len * sizeof(std::int32_t)));
  }
  return out;
}

int run_smoke763b(const std::filesystem::path &kernel_dir,
                  const std::filesystem::path &model_dir,
                  const std::filesystem::path &out_json) {
  const auto vm0 = sample_vm_counters();
  LoadOptions opts;
  opts.model_dir = model_dir.string();
  opts.max_concurrency = 1;
  opts.max_context = 4096;
  opts.sampling_contract = "position_coupled_v1";
  opts.path_overrides["kernel_directory"] = kernel_dir.string();
  opts.speculative.backend = SpeculativeBackend::mtp;

  const auto tl0 = std::chrono::steady_clock::now();
  DeepSeekV41Backend be(opts);
  const auto tl1 = std::chrono::steady_clock::now();
  const double load_s = std::chrono::duration<double>(tl1 - tl0).count();

  require(be.weight_resident_bytes() <= 205000000000ULL,
          "Resident weights > 205 GB");
  require(be.engram_metal_bytes() == 0ULL, "Engram Metal bytes != 0");

  // Fixed real 1214-tokenized prompt ("<｜begin▁of▁sentence｜>The capital of France is")
  const std::vector<std::int32_t> p1 = {0, 671, 6102, 294, 8760, 344};
  const auto m1 = be.bench_prefill_and_decode(p1, 16, false, 64);
  const auto m2 = be.bench_prefill_and_decode(p1, 16, false, 64);
  const bool dual_run_det = (m1.output_tokens == m2.output_tokens);
  const auto m_mtp = be.bench_prefill_and_decode(p1, 16, true, 64);

  std::int64_t first_mtp_diff_idx = -1;
  const std::size_t cmp_n = std::min(m1.output_tokens.size(), m_mtp.output_tokens.size());
  for (std::size_t i = 0; i < cmp_n; ++i) {
    if (m_mtp.output_tokens[i] != m1.output_tokens[i]) {
      first_mtp_diff_idx = static_cast<std::int64_t>(i);
      break;
    }
  }
  if (first_mtp_diff_idx < 0 && m_mtp.output_tokens.size() < m1.output_tokens.size()) {
    first_mtp_diff_idx = static_cast<std::int64_t>(m_mtp.output_tokens.size());
  }
  const bool mtp_matches_ar_prefix =
      (m_mtp.output_tokens.size() >= m1.output_tokens.size()) && (first_mtp_diff_idx < 0);

  // Quick chunk=1 vs chunk=6 full-logits parity probe on 12 tokens (p1 + first 6 AR tokens)
  std::vector<std::int32_t> probe_seq = p1;
  for (std::size_t i = 0; i < 6U && i < m1.output_tokens.size(); ++i) {
    probe_seq.push_back(m1.output_tokens[i]);
  }
  const std::size_t V = static_cast<std::size_t>(be.config().vocab_size);
  const std::size_t P = probe_seq.size();
  std::vector<float> logits_c1(P * V, 0.0F);
  std::vector<float> logits_c6(P * V, 0.0F);
  std::vector<float> logits_c12(P * V, 0.0F);
  be.compute_full_logits(
      probe_seq, 1,
      [&](std::int32_t r0, std::int32_t rc, std::span<const float> logits) {
        std::copy(logits.begin(), logits.end(),
                  logits_c1.begin() + static_cast<std::ptrdiff_t>(r0) * V);
        (void)rc;
      });
  be.compute_full_logits(
      probe_seq, 6,
      [&](std::int32_t r0, std::int32_t rc, std::span<const float> logits) {
        std::copy(logits.begin(), logits.end(),
                  logits_c6.begin() + static_cast<std::ptrdiff_t>(r0) * V);
        (void)rc;
      });
  be.compute_full_logits(
      probe_seq, 12,
      [&](std::int32_t r0, std::int32_t rc, std::span<const float> logits) {
        std::copy(logits.begin(), logits.end(),
                  logits_c12.begin() + static_cast<std::ptrdiff_t>(r0) * V);
        (void)rc;
      });
  const double cos_chunk1_vs_chunk6 = cosine_sim(logits_c1, logits_c6);
  const double cos_chunk1_vs_chunk12 = cosine_sim(logits_c1, logits_c12);
  const double cos_chunk6_vs_chunk12 = cosine_sim(logits_c6, logits_c12);
  std::uint32_t top1_chunk1_vs_chunk6 = 0U;
  std::uint32_t top1_chunk1_vs_chunk12 = 0U;
  std::uint32_t top1_chunk6_vs_chunk12 = 0U;
  Json per_row_probe = Json::array();
  for (std::size_t r = 0; r < P; ++r) {
    const float *a = logits_c1.data() + r * V;
    const float *b = logits_c6.data() + r * V;
    const float *c = logits_c12.data() + r * V;
    std::vector<float> va(a, a + V), vb(b, b + V), vc(c, c + V);
    const std::ptrdiff_t ia = std::max_element(a, a + V) - a;
    const std::ptrdiff_t ib = std::max_element(b, b + V) - b;
    const std::ptrdiff_t ic = std::max_element(c, c + V) - c;
    if (ia == ib) ++top1_chunk1_vs_chunk6;
    if (ia == ic) ++top1_chunk1_vs_chunk12;
    if (ib == ic) ++top1_chunk6_vs_chunk12;
    per_row_probe.push_back({
        {"pos", r},
        {"tok_in", probe_seq[r]},
        {"cos_1_6", cosine_sim(va, vb)},
        {"cos_1_12", cosine_sim(va, vc)},
        {"cos_6_12", cosine_sim(vb, vc)},
        {"top1_c1", ia},
        {"top1_c6", ib},
        {"top1_c12", ic},
        {"max_c1", a[ia]},
        {"max_c6", b[ib]},
        {"max_c12", c[ic]},
    });
  }

  const auto vm1 = sample_vm_counters();
  const Json rep = {
      {"mode", "smoke763b"},
      {"load_seconds", load_s},
      {"weight_resident_bytes", be.weight_resident_bytes()},
      {"weight_resident_gb", static_cast<double>(be.weight_resident_bytes()) / 1e9},
      {"engram_metal_bytes", be.engram_metal_bytes()},
      {"kv_cache_bytes", be.kv_cache_bytes()},
      {"kv_cache_mode", be.kv_cache_mode_name()},
      {"mtp_loaded", be.mtp_loaded()},
      {"engram_loaded", be.engram_loaded()},
      {"dual_run_0bit_deterministic", dual_run_det},
      {"ar_16_tokens", m1.output_tokens},
      {"mtp_16_tokens", m_mtp.output_tokens},
      {"mtp_matches_ar_prefix", mtp_matches_ar_prefix},
      {"first_mtp_diff_idx", first_mtp_diff_idx},
      {"ar_decode_ms", m1.decode_ms},
      {"mtp_decode_ms", m_mtp.decode_ms},
      {"mtp_draft_proposed", m_mtp.draft_proposed},
      {"mtp_draft_accepted", m_mtp.draft_accepted},
      {"cos_chunk1_vs_chunk6", cos_chunk1_vs_chunk6},
      {"cos_chunk1_vs_chunk12", cos_chunk1_vs_chunk12},
      {"cos_chunk6_vs_chunk12", cos_chunk6_vs_chunk12},
      {"top1_chunk1_vs_chunk6", top1_chunk1_vs_chunk6},
      {"top1_chunk1_vs_chunk12", top1_chunk1_vs_chunk12},
      {"top1_chunk6_vs_chunk12", top1_chunk6_vs_chunk12},
      {"probe_seq_len", P},
      {"per_row_probe", per_row_probe},
      {"phys_footprint_gib", static_cast<double>(vm1.phys_footprint) / kGiB},
      {"compressions_delta", vm1.compressions - vm0.compressions},
      {"swapins_delta", vm1.swapins - vm0.swapins},
  };
  std::cout << rep.dump(2) << "\n";
  if (!out_json.empty()) {
    std::ofstream o(out_json);
    o << rep.dump(2);
  }
  require(dual_run_det, "763B dual-run 0-bit determinism mismatch!");
  require(cos_chunk1_vs_chunk6 >= 0.9995,
          "763B chunk1 vs chunk6 cosine < 0.9995");
  require(cos_chunk6_vs_chunk12 >= 0.999,
          "763B chunk6 vs chunk12 cosine < 0.999");
  require(top1_chunk1_vs_chunk6 >= 11U,
          "763B chunk1 vs chunk6 top1 < 11/12");
  require(mtp_matches_ar_prefix, "763B DSpark MTP vs AR mismatch!");
  require(vm1.phys_footprint <= 235ULL * kGiB, "phys_footprint > 235 GiB");
  require(vm1.swapins == vm0.swapins, "swapins observed during 763B smoke");
  return 0;
}

int run_kl_eval(const std::filesystem::path &kernel_dir,
                const std::filesystem::path &model_dir,
                const std::filesystem::path &tokens_bin,
                const std::filesystem::path &meta_json,
                const std::filesystem::path &teacher_bin,
                const std::filesystem::path &out_json,
                std::uint32_t chunk_size, std::uint32_t max_docs,
                std::uint32_t aya_docs, std::uint32_t code_docs) {
  constexpr double kStage7bAyaKlBaseline = 0.09014839580654607;
  constexpr double kStage7bCodeKlBaseline = 0.03252204528390624;
  const auto docs = load_tokens_bin(tokens_bin);
  Json meta;
  {
    std::ifstream mf(meta_json);
    meta = Json::parse(mf);
  }
  std::ifstream tf(teacher_bin, std::ios::binary);
  if (!tf) throw std::runtime_error("Cannot open teacher logits bin: " + teacher_bin.string());

  LoadOptions opts;
  opts.model_dir = model_dir.string();
  opts.max_concurrency = 1;
  opts.max_context = 8192;
  opts.sampling_contract = "position_coupled_v1";
  opts.path_overrides["kernel_directory"] = kernel_dir.string();
  opts.speculative.backend = SpeculativeBackend::none;
  DeepSeekV41Backend be(opts);

  const std::uint32_t V = static_cast<std::uint32_t>(be.config().vocab_size);
  const bool use_subset = (aya_docs > 0U || code_docs > 0U);
  const std::uint32_t n_run =
      (!use_subset && max_docs > 0U && max_docs < docs.size())
          ? max_docs
          : static_cast<std::uint32_t>(docs.size());

  std::vector<std::uint16_t> t_row_f16(V);
  double aya_kl_sum = 0.0;
  std::uint64_t aya_tok_cnt = 0;
  double code_kl_sum = 0.0;
  std::uint64_t code_tok_cnt = 0;
  std::uint32_t aya_docs_seen = 0U;
  std::uint32_t code_docs_seen = 0U;
  std::uint64_t top1_hits = 0;
  std::uint64_t total_toks = 0;
  std::unordered_map<std::string, std::pair<double, std::uint64_t>> lang_acc;
  Json per_doc = Json::array();

  for (std::uint32_t di = 0; di < n_run; ++di) {
    if (use_subset && aya_docs_seen >= aya_docs && code_docs_seen >= code_docs) {
      break;
    }
    const auto &toks = docs[di].tokens;
    const std::string subset = meta["docs"][di]["subset"].get<std::string>();
    const std::string lang = meta["docs"][di].value("lang", "unknown");

    if (use_subset) {
      const bool take_aya = (subset == "aya" && aya_docs_seen < aya_docs);
      const bool take_code = (subset == "code" && code_docs_seen < code_docs);
      if (!take_aya && !take_code) {
        const std::streamoff skip_bytes =
            static_cast<std::streamoff>(toks.size()) *
            static_cast<std::streamoff>(V) *
            static_cast<std::streamoff>(sizeof(std::uint16_t));
        tf.seekg(skip_bytes, std::ios::cur);
        if (!tf) throw std::runtime_error("Failed seeking teacher logits bin at doc=" + std::to_string(di));
        continue;
      }
    }

    double doc_kl = 0.0;
    std::uint64_t doc_n = 0;
    std::uint64_t doc_top1 = 0;
    double max_tok_kl = 0.0;
    std::int32_t max_tok_pos = -1;
    be.compute_full_logits(
        toks, static_cast<std::int32_t>(chunk_size),
        [&](std::int32_t row_start, std::int32_t row_count,
            std::span<const float> logits) {
          for (std::int32_t r = 0; r < row_count; ++r) {
            const std::int32_t pos = row_start + r;
            // Read teacher fp16 row
            tf.read(reinterpret_cast<char *>(t_row_f16.data()),
                    static_cast<std::streamsize>(V * sizeof(std::uint16_t)));
            if (!tf) throw std::runtime_error("Unexpected EOF in teacher logits bin");
            if (pos + 1 >= static_cast<std::int32_t>(toks.size())) {
              // Teacher writes all `len` rows [0..len-1] to align the stream,
              // but valid next-token predictions are strictly pos in [0..len-2].
              continue;
            }
            const float *s_ptr = logits.data() + static_cast<std::size_t>(r) * V;
            double tmax = -1e300;
            double smax = -1e300;
            std::uint32_t t_best = 0;
            std::uint32_t s_best = 0;
            for (std::uint32_t v = 0; v < V; ++v) {
              const double tv = fp16_bits_to_f32(t_row_f16[v]);
              const double sv = static_cast<double>(s_ptr[v]);
              if (!std::isfinite(tv) || !std::isfinite(sv)) {
                throw std::runtime_error("Non-finite logit in KL eval at doc=" +
                                         std::to_string(di) + " pos=" + std::to_string(pos));
              }
              if (tv > tmax) { tmax = tv; t_best = v; }
              if (sv > smax) { smax = sv; s_best = v; }
            }
            double tsum = 0.0;
            double ssum = 0.0;
            for (std::uint32_t v = 0; v < V; ++v) {
              tsum += std::exp(fp16_bits_to_f32(t_row_f16[v]) - tmax);
              ssum += std::exp(static_cast<double>(s_ptr[v]) - smax);
            }
            const double logZt = tmax + std::log(tsum);
            const double logZs = smax + std::log(ssum);
            double kl = 0.0;
            for (std::uint32_t v = 0; v < V; ++v) {
              const double tv = fp16_bits_to_f32(t_row_f16[v]);
              const double sv = static_cast<double>(s_ptr[v]);
              const double lp_t = tv - logZt;
              const double lp_s = sv - logZs;
              const double pt = std::exp(lp_t);
              if (pt > 0.0) {
                kl += pt * (lp_t - lp_s);
              }
            }
            if (kl < 0.0 && kl > -1e-9) kl = 0.0;
            doc_kl += kl;
            ++doc_n;
            ++total_toks;
            if (kl > max_tok_kl || max_tok_pos < 0) {
              max_tok_kl = kl;
              max_tok_pos = pos;
            }
            if (t_best == s_best) {
              ++top1_hits;
              ++doc_top1;
            }
          }
        });
    if (subset == "aya") {
      aya_kl_sum += doc_kl;
      aya_tok_cnt += doc_n;
      ++aya_docs_seen;
      lang_acc[lang].first += doc_kl;
      lang_acc[lang].second += doc_n;
    } else if (subset == "code") {
      code_kl_sum += doc_kl;
      code_tok_cnt += doc_n;
      ++code_docs_seen;
    }
    if (use_subset) {
      per_doc.push_back({
          {"di", di},
          {"subset", subset},
          {"len", toks.size()},
          {"scored", doc_n},
          {"kl", doc_n ? (doc_kl / doc_n) : 0.0},
          {"sum_kl", doc_kl},
          {"top1", doc_n ? (static_cast<double>(doc_top1) / doc_n) : 0.0},
          {"max_tok_kl", max_tok_kl},
          {"max_tok_pos", max_tok_pos},
      });
    }
    const std::uint32_t done_docs = aya_docs_seen + code_docs_seen;
    if ((done_docs % 8U == 0U) ||
        (use_subset && aya_docs_seen >= aya_docs && code_docs_seen >= code_docs) ||
        (!use_subset && di + 1U == n_run)) {
      std::cout << "[kl-eval] evaluated " << done_docs << " (aya=" << aya_docs_seen
                << ", code=" << code_docs_seen << ", idx=" << (di + 1U) << "/" << n_run << ")"
                << " aya_kl=" << (aya_tok_cnt ? aya_kl_sum / aya_tok_cnt : 0.0)
                << " code_kl=" << (code_tok_cnt ? code_kl_sum / code_tok_cnt : 0.0)
                << " top1=" << (total_toks ? static_cast<double>(top1_hits) / total_toks : 0.0)
                << std::endl;
    }
  }

  Json lang_j = Json::object();
  for (const auto &[k, v] : lang_acc) {
    lang_j[k] = {
        {"tokens", v.second},
        {"kl", v.second ? v.first / v.second : 0.0},
    };
  }
  const double aya_kl_val = aya_tok_cnt ? aya_kl_sum / aya_tok_cnt : 0.0;
  const double code_kl_val = code_tok_cnt ? code_kl_sum / code_tok_cnt : 0.0;
  const auto vm1 = sample_vm_counters();
  Json rep = {
      {"mode", "kl-eval"},
      {"docs_evaluated", aya_docs_seen + code_docs_seen},
      {"aya_docs_evaluated", aya_docs_seen},
      {"code_docs_evaluated", code_docs_seen},
      {"total_tokens", total_toks},
      {"top1_agreement", total_toks ? static_cast<double>(top1_hits) / total_toks : 0.0},
      {"aya_tokens", aya_tok_cnt},
      {"aya_kl", aya_kl_val},
      {"aya_kl_delta_vs_stage7b", aya_tok_cnt ? (aya_kl_val - kStage7bAyaKlBaseline) : 0.0},
      {"aya_by_lang", lang_j},
      {"code_tokens", code_tok_cnt},
      {"code_kl", code_kl_val},
      {"code_kl_delta_vs_stage7b", code_tok_cnt ? (code_kl_val - kStage7bCodeKlBaseline) : 0.0},
      {"phys_footprint_gib", static_cast<double>(vm1.phys_footprint) / kGiB},
  };
  if (use_subset) {
    rep["per_doc"] = per_doc;
  }
  std::cout << rep.dump(2) << "\n";
  if (!out_json.empty()) {
    std::ofstream o(out_json);
    o << rep.dump(2);
  }
  return 0;
}

int run_layer_probe(const std::filesystem::path &kernel_dir,
                    const std::filesystem::path &model_dir,
                    const std::filesystem::path &tokens_bin,
                    const std::filesystem::path &dump_dir,
                    std::uint32_t chunk_size, std::uint32_t max_docs) {
  auto docs_raw = load_tokens_bin(tokens_bin);
  const std::size_t n_run =
      (max_docs > 0U && max_docs < docs_raw.size()) ? max_docs : docs_raw.size();
  std::vector<std::vector<std::int32_t>> docs;
  docs.reserve(n_run);
  for (std::size_t i = 0; i < n_run; ++i) {
    docs.push_back(std::move(docs_raw[i].tokens));
  }
  LoadOptions opts;
  opts.model_dir = model_dir.string();
  opts.max_concurrency = 1;
  opts.max_context = 8192;
  opts.sampling_contract = "position_coupled_v1";
  opts.path_overrides["kernel_directory"] = kernel_dir.string();
  opts.speculative.backend = SpeculativeBackend::none;
  DeepSeekV41Backend be(opts);
  be.probe_layer_states(docs, static_cast<std::int32_t>(chunk_size), dump_dir);
  std::cout << "[layer-probe] dumped states to " << dump_dir << "\n";
  return 0;
}

int run_passkey_or_toolcall(const std::filesystem::path &kernel_dir,
                            const std::filesystem::path &model_dir,
                            const std::filesystem::path &tokens_bin,
                            const std::filesystem::path &out_json,
                            std::uint32_t max_new_tokens,
                            std::uint32_t max_context_opt,
                            bool use_mtp) {
  const auto vm0 = sample_vm_counters();
  const auto docs = load_tokens_bin(tokens_bin);
  LoadOptions opts;
  opts.model_dir = model_dir.string();
  opts.max_concurrency = 1;
  opts.max_context = static_cast<std::int32_t>(max_context_opt);
  opts.sampling_contract = "position_coupled_v1";
  opts.path_overrides["kernel_directory"] = kernel_dir.string();
  opts.speculative.backend =
      use_mtp ? SpeculativeBackend::mtp : SpeculativeBackend::none;
  DeepSeekV41Backend be(opts);

  Json cases = Json::array();
  for (std::size_t i = 0; i < docs.size(); ++i) {
    const auto &prompt = docs[i].tokens;
    const auto m =
        be.bench_prefill_and_decode(prompt, max_new_tokens, use_mtp, 512U);
    cases.push_back({
        {"case_idx", i},
        {"prompt_len", prompt.size()},
        {"prefill_ms", m.prefill_ms},
        {"decode_ms", m.decode_ms},
        {"output_tokens", m.output_tokens},
    });
    std::cout << "[gen] case " << i << " prompt_len=" << prompt.size()
              << " prefill_ms=" << m.prefill_ms << " decode_ms=" << m.decode_ms
              << "\n";
  }
  const auto vm1 = sample_vm_counters();
  const Json rep = {
      {"cases", cases},
      {"phys_footprint_gib", static_cast<double>(vm1.phys_footprint) / kGiB},
      {"swapins_delta", vm1.swapins - vm0.swapins},
  };
  if (!out_json.empty()) {
    std::ofstream o(out_json);
    o << rep.dump(2);
  }
  return 0;
}

int run_perf_gate(const std::filesystem::path &kernel_dir,
                  const std::filesystem::path &model_dir,
                  const std::filesystem::path &tokens_bin,
                  const std::filesystem::path &out_json) {
  const auto vm0 = sample_vm_counters();
  LoadOptions opts;
  opts.model_dir = model_dir.string();
  opts.max_concurrency = 4;
  opts.max_context = 131072; // Covers 2K..128K cold prefill & B=2/B=4 cleanly
  opts.sampling_contract = "position_coupled_v1";
  opts.path_overrides["kernel_directory"] = kernel_dir.string();
  opts.speculative.backend = SpeculativeBackend::mtp;
  DeepSeekV41Backend be(opts);

  std::vector<std::int32_t> seed_prompt;
  if (!tokens_bin.empty()) {
    const auto docs = load_tokens_bin(tokens_bin);
    for (auto it = docs.rbegin(); it != docs.rend(); ++it) {
      if (it->tokens.size() >= 256U) {
        const std::size_t n = std::min<std::size_t>(512U, it->tokens.size());
        seed_prompt.assign(it->tokens.begin(), it->tokens.begin() + static_cast<std::ptrdiff_t>(n));
        break;
      }
    }
  }
  if (seed_prompt.empty()) {
    seed_prompt.resize(512);
    for (std::size_t i = 0; i < seed_prompt.size(); ++i) {
      seed_prompt[i] = static_cast<std::int32_t>(100 + (i % 5000));
    }
  }

  // Warmup once
  static_cast<void>(be.bench_prefill_and_decode(
      std::span<const std::int32_t>(seed_prompt.data(), 64), 8, false, 64));

  // 1. B=1 Decode (MTP OFF, 64 steps)
  const auto b1_ar = be.bench_prefill_and_decode(seed_prompt, 64, false, 512);
  // 2. B=1 Decode (DSpark 3L MTP ON, 64 steps)
  const auto b1_mtp = be.bench_prefill_and_decode(seed_prompt, 64, true, 512);

  // 3. B=2 Concurrent Decode
  const auto b2 = be.bench_batched_decode(2, seed_prompt, 32, false, 512);
  static_cast<void>(be.trim_cache(0ULL));

  // 4. B=4 Concurrent Decode
  const auto b4 = be.bench_batched_decode(4, seed_prompt, 32, false, 512);
  static_cast<void>(be.trim_cache(0ULL));

  // 5. Cold Prefill 2K / 8K / 32K / 128K
  Json prefill_j = Json::array();
  for (std::uint32_t plen : {2048U, 8192U, 32768U, 131072U}) {
    std::vector<std::int32_t> pbuf(plen);
    for (std::uint32_t i = 0; i < plen; ++i) {
      pbuf[i] = static_cast<std::int32_t>(100 + (i % 9000));
    }
    const auto pm = be.bench_prefill_and_decode(pbuf, 1, false, 512);
    const double tok_s = (plen * 1000.0) / std::max(1.0e-3, pm.prefill_ms);
    prefill_j.push_back({
        {"prompt_len", plen},
        {"prefill_ms", pm.prefill_ms},
        {"prefill_tok_s", tok_s},
    });
    std::cout << "[perf-gate] prefill len=" << plen << " ms=" << pm.prefill_ms
              << " tok/s=" << tok_s << "\n";
  }

  const auto vm1 = sample_vm_counters();
  const Json rep = {
      {"mode", "perf-gate"},
      {"weight_resident_bytes", be.weight_resident_bytes()},
      {"weight_resident_gb", static_cast<double>(be.weight_resident_bytes()) / 1e9},
      {"engram_metal_bytes", be.engram_metal_bytes()},
      {"kv_cache_bytes", be.kv_cache_bytes()},
      {"kv_cache_mode", be.kv_cache_mode_name()},
      {"b1_ar_decode_tok_s", (64.0 * 1000.0) / std::max(1.0e-3, b1_ar.decode_ms)},
      {"b1_ar_decode_ms", b1_ar.decode_ms},
      {"b1_mtp_eff_tok_s", (static_cast<double>(b1_mtp.tokens_emitted - 1ULL) * 1000.0) /
                               std::max(1.0e-3, b1_mtp.decode_ms)},
      {"b1_mtp_accept_rate", b1_mtp.draft_proposed > 0
                                 ? static_cast<double>(b1_mtp.draft_accepted) /
                                       static_cast<double>(b1_mtp.draft_proposed)
                                 : 0.0},
      {"b1_mtp_draft_proposed", b1_mtp.draft_proposed},
      {"b1_mtp_draft_accepted", b1_mtp.draft_accepted},
      {"b2_total_decode_tok_s", (64.0 * 1000.0) / std::max(1.0e-3, b2.decode_ms)},
      {"b4_total_decode_tok_s", (128.0 * 1000.0) / std::max(1.0e-3, b4.decode_ms)},
      {"cold_prefill", prefill_j},
      {"phys_footprint_gib", static_cast<double>(vm1.phys_footprint) / kGiB},
      {"compressions_delta", vm1.compressions - vm0.compressions},
      {"swapins_delta", vm1.swapins - vm0.swapins},
  };
  std::cout << rep.dump(2) << "\n";
  if (!out_json.empty()) {
    std::ofstream o(out_json);
    o << rep.dump(2);
  }
  return 0;
}

int run_s0_profile(const std::filesystem::path &kernel_dir,
                   const std::filesystem::path &model_dir,
                   const std::filesystem::path &tokens_bin,
                   const std::filesystem::path &out_json,
                   std::uint32_t decode_steps = 0U,
                   std::uint32_t repeats = 1U,
                   bool skip_long_prefill = false) {
  const std::uint32_t n_rep = std::max(1U, repeats);
  const std::uint32_t ar12_steps = (decode_steps > 0U) ? decode_steps : 12U;
  const std::uint32_t ar512_steps = (decode_steps > 0U) ? decode_steps : 16U;
  const std::uint32_t mtp12_steps = (decode_steps > 0U) ? std::max(decode_steps, 64U) : 24U;
  const std::uint32_t mtp512_steps = (decode_steps > 0U) ? std::max(decode_steps, 64U) : 32U;
  const std::uint32_t b_steps = (decode_steps > 0U) ? decode_steps : 16U;

  const auto vm0 = sample_vm_counters();
  LoadOptions opts;
  opts.model_dir = model_dir.string();
  opts.max_concurrency = 4;
  opts.max_context = 40960;
  opts.sampling_contract = "position_coupled_v1";
  opts.path_overrides["kernel_directory"] = kernel_dir.string();
  opts.path_overrides["profile"] = "1";
  opts.speculative.backend = SpeculativeBackend::mtp;
  DeepSeekV41Backend be(opts);

  constexpr std::size_t kNeedTokens = 33280U;
  std::vector<std::int32_t> corpus;
  corpus.reserve(kNeedTokens + 1024U);
  if (!tokens_bin.empty()) {
    const auto docs = load_tokens_bin(tokens_bin);
    for (const auto &d : docs) {
      if (corpus.size() >= kNeedTokens) break;
      corpus.insert(corpus.end(), d.tokens.begin(), d.tokens.end());
    }
  }
  while (corpus.size() < kNeedTokens) {
    corpus.push_back(static_cast<std::int32_t>(100 + (corpus.size() % 9000)));
  }

  auto slice = [&](std::size_t off, std::size_t len) {
    return std::span<const std::int32_t>(corpus.data() + off, len);
  };
  auto parse_prof = [](const DeepSeekV41StepMetrics &m) -> Json {
    return m.profile_json.empty() ? Json::object() : Json::parse(m.profile_json);
  };
  auto run_median_probe = [&](std::function<DeepSeekV41StepMetrics()> fn,
                              Json &runs_out) -> DeepSeekV41StepMetrics {
    std::vector<std::pair<double, std::size_t>> order;
    std::vector<DeepSeekV41StepMetrics> all;
    all.reserve(n_rep);
    runs_out = Json::array();
    for (std::uint32_t r = 0; r < n_rep; ++r) {
      auto m = fn();
      runs_out.push_back({
          {"decode_ms", m.decode_ms},
          {"prefill_ms", m.prefill_ms},
          {"tokens_emitted", m.tokens_emitted},
          {"draft_proposed", m.draft_proposed},
          {"draft_accepted", m.draft_accepted},
      });
      order.emplace_back(m.decode_ms, all.size());
      all.push_back(std::move(m));
    }
    std::sort(order.begin(), order.end());
    return all[order[order.size() / 2].second];
  };
  auto pack_probe = [&](std::uint32_t plen, std::uint32_t req_dec,
                        const DeepSeekV41StepMetrics &m,
                        const Json &runs = Json::array()) -> Json {
    const double emitted_dec =
        (m.tokens_emitted > 1ULL) ? static_cast<double>(m.tokens_emitted - 1ULL)
                                  : static_cast<double>(req_dec);
    Json j{
        {"prompt_len", plen},
        {"prefill_ms", m.prefill_ms},
        {"prefill_tok_s", (plen * 1000.0) / std::max(1.0e-3, m.prefill_ms)},
        {"decode_ms", m.decode_ms},
        {"decode_tok_s", (emitted_dec * 1000.0) / std::max(1.0e-3, m.decode_ms)},
        {"verify_ms", m.verify_ms},
        {"tokens_emitted", m.tokens_emitted},
        {"draft_proposed", m.draft_proposed},
        {"draft_accepted", m.draft_accepted},
        {"accept_rate", m.draft_proposed > 0
                            ? static_cast<double>(m.draft_accepted) /
                                  static_cast<double>(m.draft_proposed)
                            : 0.0},
        {"profile", parse_prof(m)},
    };
    if (n_rep > 1U) j["runs"] = runs;
    return j;
  };
  auto pack_batched = [&](std::uint32_t bsz, std::uint32_t plen,
                          std::uint32_t steps,
                          const DeepSeekV41StepMetrics &m,
                          const Json &runs = Json::array()) -> Json {
    const double tot_dec = static_cast<double>(bsz) * static_cast<double>(steps);
    Json j{
        {"batch_size", bsz},
        {"prompt_len", plen},
        {"decode_steps", steps},
        {"prefill_ms", m.prefill_ms},
        {"decode_ms", m.decode_ms},
        {"decode_tok_s", (tot_dec * 1000.0) / std::max(1.0e-3, m.decode_ms)},
        {"tokens_emitted", m.tokens_emitted},
        {"profile", parse_prof(m)},
    };
    if (n_rep > 1U) j["runs"] = runs;
    return j;
  };

  // Warmup from tail slice so corpus[0..512] stays COLD for ctx512_cold!
  std::cout << "[s0-profile] warmup (tail ctx=64)...\n";
  static_cast<void>(be.bench_prefill_and_decode(slice(32768U, 64U), 4U, false, 64U));

  std::cout << "[s0-profile] ctx12_ar & ctx12_mtp (max_conc=4, tail slice, reps=" << n_rep << ")...\n";
  Json r_ar12, r_mtp12, r_ar512c, r_mtp512c, r_ar512w, r_b2, r_b4;
  const auto ctx12_ar = run_median_probe([&] { return be.bench_prefill_and_decode(slice(32832U, 12U), ar12_steps, false, 64U); }, r_ar12);
  const auto ctx12_mtp = run_median_probe([&] { return be.bench_prefill_and_decode(slice(32832U, 12U), mtp12_steps, true, 64U); }, r_mtp12);

  std::cout << "[s0-profile] ctx512_cold_ar & ctx512_cold_mtp...\n";
  const auto ctx512_cold_ar = run_median_probe([&] { return be.bench_prefill_and_decode(slice(0U, 512U), ar512_steps, false, 512U); }, r_ar512c);
  const auto ctx512_cold_mtp = run_median_probe([&] { return be.bench_prefill_and_decode(slice(0U, 512U), mtp512_steps, true, 512U); }, r_mtp512c);

  std::cout << "[s0-profile] ctx512_warm_ar...\n";
  const auto ctx512_warm_ar = run_median_probe([&] { return be.bench_prefill_and_decode(slice(0U, 512U), ar512_steps, false, 512U); }, r_ar512w);

  std::cout << "[s0-profile] b2_ctx512 & b4_ctx512...\n";
  const auto b2_m = run_median_probe([&] { auto m = be.bench_batched_decode(2U, slice(0U, 512U), b_steps, false, 512U); static_cast<void>(be.trim_cache(0ULL)); return m; }, r_b2);
  const auto b4_m = run_median_probe([&] { auto m = be.bench_batched_decode(4U, slice(0U, 512U), b_steps, false, 512U); static_cast<void>(be.trim_cache(0ULL)); return m; }, r_b4);

  DeepSeekV41StepMetrics ctx8k{}, ctx32k{};
  if (!skip_long_prefill) {
    std::cout << "[s0-profile] ctx8192_prefill_ar (cold slice 512..8704)...\n";
    ctx8k = be.bench_prefill_and_decode(slice(512U, 8192U), 8U, false, 512U);

    std::cout << "[s0-profile] ctx32768_prefill_ar (slice 0..32768)...\n";
    ctx32k = be.bench_prefill_and_decode(slice(0U, 32768U), 8U, false, 512U);
  } else {
    std::cout << "[s0-profile] skipping ctx8192/ctx32768 (--skip-long-prefill)\n";
  }

  const auto vm1 = sample_vm_counters();
  const Json rep = {
      {"mode", "s0-profile"},
      {"max_concurrency", 4},
      {"max_context", 40960},
      {"decode_steps_opt", decode_steps},
      {"repeats", n_rep},
      {"weight_resident_bytes", be.weight_resident_bytes()},
      {"weight_resident_gb", static_cast<double>(be.weight_resident_bytes()) / 1e9},
      {"engram_metal_bytes", be.engram_metal_bytes()},
      {"kv_cache_bytes", be.kv_cache_bytes()},
      {"kv_cache_mode", be.kv_cache_mode_name()},
      {"phys_footprint_gib", static_cast<double>(vm1.phys_footprint) / kGiB},
      {"compressions_delta", vm1.compressions - vm0.compressions},
      {"swapins_delta", vm1.swapins - vm0.swapins},
      {"probes", {
          {"ctx12_ar", pack_probe(12U, ar12_steps, ctx12_ar, r_ar12)},
          {"ctx12_mtp", pack_probe(12U, mtp12_steps, ctx12_mtp, r_mtp12)},
          {"ctx512_cold_ar", pack_probe(512U, ar512_steps, ctx512_cold_ar, r_ar512c)},
          {"ctx512_cold_mtp", pack_probe(512U, mtp512_steps, ctx512_cold_mtp, r_mtp512c)},
          {"ctx512_warm_ar", pack_probe(512U, ar512_steps, ctx512_warm_ar, r_ar512w)},
          {"b2_ctx512", pack_batched(2U, 512U, b_steps, b2_m, r_b2)},
          {"b4_ctx512", pack_batched(4U, 512U, b_steps, b4_m, r_b4)},
          {"ctx8192_prefill_ar", pack_probe(8192U, 8U, ctx8k)},
          {"ctx32768_prefill_ar", pack_probe(32768U, 8U, ctx32k)},
      }},
  };
  std::cout << rep.dump(2) << "\n";
  if (!out_json.empty()) {
    std::ofstream o(out_json);
    o << rep.dump(2);
  }
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2) {
      std::cerr << "Usage: " << argv[0] << " <metal_lib_dir> --mode <unit|smoke763b|kl-eval|passkey|toolcall|perf-gate|s0-profile> ...\n";
      return 2;
    }
    const std::filesystem::path kernel_dir = argv[1];
    std::string mode = "unit";
    std::filesystem::path model_dir, tokens_bin, meta_json, teacher_bin, out_json, dump_dir, out_dir;
    std::uint32_t chunk_size = 64U;
    std::uint32_t max_docs = 0U;
    std::uint32_t aya_docs = 0U;
    std::uint32_t code_docs = 0U;
    std::uint32_t decode_steps = 0U;
    std::uint32_t repeats = 1U;
    std::uint32_t max_new = 64U;
    std::uint32_t max_ctx = 4096U;
    bool use_mtp = false;
    bool skip_long_prefill = false;

    for (int i = 2; i < argc; ++i) {
      const std::string_view a = argv[i];
      auto next_val = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("Missing arg value after " + std::string(a));
        return argv[++i];
      };
      if (a == "--mode") mode = next_val();
      else if (a == "--model-dir") model_dir = next_val();
      else if (a == "--tokens-bin") tokens_bin = next_val();
      else if (a == "--meta-json") meta_json = next_val();
      else if (a == "--teacher-logits") teacher_bin = next_val();
      else if (a == "--out") out_json = next_val();
      else if (a == "--out-dir") out_dir = next_val();
      else if (a == "--dump-dir") dump_dir = next_val();
      else if (a == "--chunk-size") chunk_size = static_cast<std::uint32_t>(std::stoul(next_val()));
      else if (a == "--max-docs") max_docs = static_cast<std::uint32_t>(std::stoul(next_val()));
      else if (a == "--aya-docs") aya_docs = static_cast<std::uint32_t>(std::stoul(next_val()));
      else if (a == "--code-docs") code_docs = static_cast<std::uint32_t>(std::stoul(next_val()));
      else if (a == "--decode-steps") decode_steps = static_cast<std::uint32_t>(std::stoul(next_val()));
      else if (a == "--repeats") repeats = static_cast<std::uint32_t>(std::stoul(next_val()));
      else if (a == "--max-new") max_new = static_cast<std::uint32_t>(std::stoul(next_val()));
      else if (a == "--max-context") max_ctx = static_cast<std::uint32_t>(std::stoul(next_val()));
      else if (a == "--use-mtp") use_mtp = true;
      else if (a == "--skip-long-prefill") skip_long_prefill = true;
    }

    if (mode == "unit") return run_unit_mode(kernel_dir);
    if (mode == "emit-tiny") return run_emit_tiny_mode(out_dir);
    if (mode == "smoke763b") return run_smoke763b(kernel_dir, model_dir, out_json);
    if (mode == "kl-eval") {
      return run_kl_eval(kernel_dir, model_dir, tokens_bin, meta_json,
                         teacher_bin, out_json, chunk_size, max_docs,
                         aya_docs, code_docs);
    }
    if (mode == "layer-probe") {
      return run_layer_probe(kernel_dir, model_dir, tokens_bin, dump_dir,
                             chunk_size, max_docs);
    }
    if (mode == "passkey" || mode == "toolcall") {
      return run_passkey_or_toolcall(kernel_dir, model_dir, tokens_bin, out_json,
                                     max_new, max_ctx, use_mtp);
    }
    if (mode == "perf-gate") return run_perf_gate(kernel_dir, model_dir, tokens_bin, out_json);
    if (mode == "s0-profile") return run_s0_profile(kernel_dir, model_dir, tokens_bin, out_json, decode_steps, repeats, skip_long_prefill);
    throw std::invalid_argument("Unknown mode: " + mode);
  } catch (const std::exception &ex) {
    std::cerr << "ERROR: " << ex.what() << "\n";
    return 1;
  }
}
