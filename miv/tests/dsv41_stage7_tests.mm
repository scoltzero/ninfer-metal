// [MODEL:DeepSeek-V4.1-Flash] Stage 7 GPU-Resident MIVT2.5e + DSpark + Engram
// End-to-End Parity Unit Suite & M5 Ultra 763B Certification Driver.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "omlx_m5/artifact.h"
#include "omlx_m5/deepseek_engram.h"
#include "omlx_m5/deepseek_v41_backend.h"
#include "omlx_m5/deepseek_v41_context_copy.h"
#include "omlx_m5/deepseek_v41_forward.h"
#include "omlx_m5/deepseek_v41_mivt.h"
#include "omlx_m5/engine.h"
#include "omlx_m5/uma_memory_arbiter.h"
#include "omlx_m5/vision.h"
#include "nvme_kv_tier.h"
#include "spec_controller.h"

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

void build_tiny_dsv41_fixture(const std::filesystem::path &out_dir,
                              bool ced_topology = false,
                              int sliding_window_opt = 4) {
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
      {"sliding_window", sliding_window_opt},
      {"n_routed_experts", 8},
      {"num_experts_per_tok", 2},
      {"moe_intermediate_size", 128},
      {"scoring_func", "sqrtsoftplus"},
      {"norm_topk_prob", true},
      {"routed_scaling_factor", 1.5},
      {"compress_ratios", ced_topology ? Json{0, 2, 1, 1} : Json{0, 0, 2, 1}},
      {"kv_source_layer_ids", ced_topology ? Json{1, 2} : Json{2, 3}},
      {"index_source_layer_ids", ced_topology ? Json{1, 2, 3} : Json{2, 3}},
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
    const bool is_kv_src = ced_topology ? (l == 1 || l == 2) : (l == 2 || l == 3);
    const bool is_idx_src = ced_topology ? (l == 1 || l == 2 || l == 3) : (l == 2 || l == 3);
    add_block(main_objs, "layers." + std::to_string(l), "text", 8,
              is_kv_src, is_idx_src, (l == 1), f13);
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
    require(e_warm->stats().prefix_cache_entries >= 1ULL,
            "Expected RAM PrefixSnapshotCache prompt_end entry >= 1");

    // S4: Verify EventKind::started carries prefix_restored_tokens and
    // prefill_progress->cached_tokens is populated immediately on admission.
    {
      SubmitRequest r2p;
      r2p.prompt_tokens = turn2_prompt;
      r2p.max_new_tokens = 2;
      r2p.sampling.temperature = 0.0F;
      r2p.emit_started_event = true;
      r2p.prefill_progress = std::make_shared<PrefillProgressState>();
      const std::uint64_t id = e_warm->submit(r2p);
      bool saw_started = false;
      std::uint64_t started_cached = 0;
      bool done_p = false;
      while (!done_p) {
        for (auto &ev : e_warm->poll_events(std::chrono::milliseconds(50))) {
          if (ev.request_id != id) continue;
          if (ev.kind == EventKind::started) {
            saw_started = true;
            started_cached =
                ev.request_stats ? ev.request_stats->prefix_restored_tokens : 0ULL;
          }
          if (ev.kind == EventKind::finished || ev.kind == EventKind::failed ||
              ev.kind == EventKind::aborted) {
            done_p = true;
          }
        }
      }
      require(saw_started && started_cached > 0ULL,
              "Expected EventKind::started with prefix_restored_tokens > 0");
      require(r2p.prefill_progress->cached_tokens.load() == started_cached,
              "Expected prefill_progress->cached_tokens == started prefix_restored_tokens");
    }

    // S4: Extend Turn 1's prompt_end with a DIFFERENT suffix (tests RAM PrefixSnapshotCache hit)
    {
      std::vector<std::int32_t> alt_prompt = prompt;
      alt_prompt.push_back(42);
      alt_prompt.push_back(43);
      SubmitRequest ra;
      ra.prompt_tokens = alt_prompt;
      ra.max_new_tokens = 3;
      ra.sampling.temperature = 0.0F;
      ra.prefill_progress = std::make_shared<PrefillProgressState>();
      const auto warm_alt = run_eng_sync(*e_warm, ra);
      require(ra.prefill_progress->cached_tokens.load() == prompt.size(),
              "Expected PrefixSnapshotCache prompt_end hit on alt suffix");
      auto e_cold_alt = Engine::create(pfx_opts);
      SubmitRequest rca;
      rca.prompt_tokens = alt_prompt;
      rca.max_new_tokens = 3;
      rca.sampling.temperature = 0.0F;
      const auto cold_alt = run_eng_sync(*e_cold_alt, rca);
      require(warm_alt == cold_alt,
              "PrefixSnapshotCache prompt_end restore diverged from cold baseline");
    }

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
      std::uint32_t win_floor_pos;
    };
    struct Csa2SplitP {
      std::uint32_t bsz, seq_len, heads, head_dim, rope_dim, win_size, start_pos;
      std::uint32_t comp_k, max_compress_len, is_fp4, record_bytes, disable_sink, inverse_rope;
      std::uint32_t num_splits;
      float softmax_scale;
      std::uint32_t win_floor_pos;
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
    id<MTLComputePipelineState> p_nax_k16 = make_pso("dsv41_csa2_nax_prefill_k16_f32");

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
                          std::uint32_t comp_k, bool is_fp4, int kind,
                          std::uint32_t win_floor_pos = 0U) {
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
                   is_fp4 ? 1U : 0U, rec_b, 0U, 1U, scale, win_floor_pos};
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
                        is_fp4 ? 1U : 0U, rec_b, 0U, 1U, kSplits, scale, win_floor_pos};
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
        } else if (kind == 2) {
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
        } else {
          [enc setComputePipelineState:p_nax_k16];
          [enc setBuffer:b_q offset:0 atIndex:0];
          [enc setBuffer:b_win offset:0 atIndex:1];
          [enc setBuffer:b_comp offset:0 atIndex:2];
          [enc setBuffer:b_sink offset:0 atIndex:3];
          [enc setBuffer:b_topk offset:0 atIndex:4];
          [enc setBuffer:b_invf offset:0 atIndex:5];
          [enc setBuffer:b_got offset:0 atIndex:6];
          [enc setBytes:&ap length:sizeof(ap) atIndex:7];
          [enc setBuffer:b_kvc offset:0 atIndex:8];
          [enc dispatchThreadgroups:MTLSizeMake(kHeads >> 4U, seq_len, 1)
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
      check_case("nax_prefill_k16_s20_bf16", 20U, 512U, 512U, false, 3);
      check_case("nax_prefill_k16_s20_fp4", 20U, 512U, 512U, true, 3);
      check_case("nax_prefill_wfloor_fp4", 32U, 512U, 512U, true, 2, 512U);
      check_case("nax_prefill_k16_wfloor_fp4", 20U, 512U, 512U, true, 3, 512U);
    } else {
      std::cout << "[unit] CSA2-512 nax_prefill_s32/k16 skipped (Apple10 only)\n";
    }
    check_case("reg_attn_wfloor_fp4", 1U, 12U, 6U, true, 0, 12U);
    check_case("mqa_splitkv_wfloor_fp4", 6U, 512U, 512U, true, 1, 512U);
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

    // 13d. S3-B NAX SmallM & deterministic Split-K parity (Q8, MIVFP4 b16/b64, SwiGLU)
    {
      struct Q8NaxP {
        std::uint32_t n_per_group, group_in, o_groups, groups_per_row, q8_out_k, rows, y_stride, split_k;
      };
      struct M4NaxP {
        std::uint32_t n, k, padded_k, bn, padded_n, rows, split_k;
      };
      struct M4SwNaxP {
        std::uint32_t n, k, padded_k, bn, padded_n, rows, split_k;
        float swiglu_limit;
      };
      struct RedP { std::uint32_t count, split_k; };
      struct RedSwP { std::uint32_t count, split_k; float swiglu_limit; };

      id<MTLComputePipelineState> p_q8_ref = make_pso(lib_be, "dsv41_q8_g64_gemv_smallm_f32");
      id<MTLComputePipelineState> p_q8_nax = make_pso(lib_be, "dsv41_q8_g64_nax_smallm_f32");
      id<MTLComputePipelineState> p_q8_m32 = make_pso(lib_be, "dsv41_q8_g64_nax_m32_bn64_smallm_f32");
      id<MTLComputePipelineState> p_m4_ref = make_pso(lib_be, "dsv41_mivfp4_nax_v2_gemv_smallm_f32");
      id<MTLComputePipelineState> p_m4_b16 = make_pso(lib_be, "dsv41_mivfp4_nax_v2_smallm_nax_f32");
      id<MTLComputePipelineState> p_m4_b64 = make_pso(lib_be, "dsv41_mivfp4_nax_v2_smallm_nax_bn64_f32");
      id<MTLComputePipelineState> p_sw_ref = make_pso(lib_be, "dsv41_mivfp4_nax_v2_gate_up_swiglu_smallm_f32");
      id<MTLComputePipelineState> p_sw_nax = make_pso(lib_be, "dsv41_mivfp4_nax_v2_gate_up_swiglu_smallm_nax_f32");
      id<MTLComputePipelineState> p_red = make_pso(lib_be, "dsv41_splitk_reduce_f32");
      id<MTLComputePipelineState> p_red_sw = make_pso(lib_be, "dsv41_splitk_reduce_swiglu_f32");

      auto check_cos_max = [](const char *tag, id<MTLBuffer> br, id<MTLBuffer> bg,
                              std::size_t n, double min_cos, double max_tol) {
        const float *r = static_cast<const float *>(br.contents);
        const float *g = static_cast<const float *>(bg.contents);
        double dot = 0.0, nr = 0.0, ng = 0.0, mx = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
          double rv = r[i], gv = g[i];
          mx = std::max(mx, std::abs(rv - gv));
          dot += rv * gv;
          nr += rv * rv;
          ng += gv * gv;
        }
        const double cv = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
        require(cv >= min_cos && mx <= max_tol,
                std::string(tag) + " parity failed: cos=" + std::to_string(cv) +
                    " max=" + std::to_string(mx));
      };

      // Q8: o_groups=1 & 8, odd k_groups=5, non-aligned tail N=1000 (og=1) / 125 (og=8)
      for (std::uint32_t og : {1U, 8U}) {
        const std::uint32_t n_pg = (og == 1U) ? 1000U : 125U;
        const std::uint32_t g_in = 320U; // odd k_groups = 5
        const std::uint32_t grps = g_in / 64U;
        const std::uint32_t n_tot = og * n_pg;
        id<MTLBuffer> b_x = make_buf(8U * og * g_in * sizeof(float));
        id<MTLBuffer> b_c = make_buf(n_tot * g_in);
        id<MTLBuffer> b_s = make_buf(n_tot * grps * sizeof(std::uint16_t));
        id<MTLBuffer> b_b = make_buf(n_tot * grps * sizeof(std::uint16_t));
        for (std::size_t i = 0; i < 8U * og * g_in; ++i)
          static_cast<float *>(b_x.contents)[i] = nd(rng) * 0.5F;
        for (std::size_t i = 0; i < n_tot * g_in; ++i)
          static_cast<std::uint8_t *>(b_c.contents)[i] = static_cast<std::uint8_t>(rng() & 0xFFU);
        for (std::size_t i = 0; i < n_tot * grps; ++i) {
          static_cast<std::uint16_t *>(b_s.contents)[i] = f32_to_bf16(0.005F);
          static_cast<std::uint16_t *>(b_b.contents)[i] = f32_to_bf16(-0.64F);
        }
        for (std::uint32_t rows : {2U, 4U, 6U, 8U}) {
          for (std::uint32_t sk : {1U, 4U}) {
            const std::uint32_t cnt = rows * n_tot;
            id<MTLBuffer> b_r = make_buf(cnt * sizeof(float));
            id<MTLBuffer> b_g = make_buf(cnt * sizeof(float));
            id<MTLBuffer> b_gm32 = make_buf(cnt * sizeof(float));
            id<MTLBuffer> b_p = make_buf(sk * cnt * sizeof(float));
            Q8SmP rp_ref{n_pg, g_in, og, grps, g_in, rows, n_tot};
            Q8NaxP rp_nax{n_pg, g_in, og, grps, g_in, rows, n_tot, sk};
            RedP redp{cnt, sk};
            id<MTLCommandBuffer> cb = [q_cmd commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_q8_ref];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_c offset:0 atIndex:1];
            [enc setBuffer:b_s offset:0 atIndex:2];
            [enc setBuffer:b_b offset:0 atIndex:3];
            [enc setBuffer:b_r offset:0 atIndex:4];
            [enc setBytes:&rp_ref length:sizeof(rp_ref) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((n_pg + 3U) / 4U, og, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:p_q8_nax];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_c offset:0 atIndex:1];
            [enc setBuffer:b_s offset:0 atIndex:2];
            [enc setBuffer:b_b offset:0 atIndex:3];
            [enc setBuffer:(sk > 1U ? b_p : b_g) offset:0 atIndex:4];
            [enc setBytes:&rp_nax length:sizeof(rp_nax) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((n_pg + 15U) / 16U, og, sk)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (sk > 1U) {
              [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
              [enc setComputePipelineState:p_red];
              [enc setBuffer:b_p offset:0 atIndex:0];
              [enc setBuffer:b_g offset:0 atIndex:1];
              [enc setBytes:&redp length:sizeof(redp) atIndex:2];
              [enc dispatchThreadgroups:MTLSizeMake((((cnt + 3U) / 4U) + 255U) / 256U, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:p_q8_m32];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_c offset:0 atIndex:1];
            [enc setBuffer:b_s offset:0 atIndex:2];
            [enc setBuffer:b_b offset:0 atIndex:3];
            [enc setBuffer:(sk > 1U ? b_p : b_gm32) offset:0 atIndex:4];
            [enc setBytes:&rp_nax length:sizeof(rp_nax) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((n_pg + 63U) / 64U, og, sk)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (sk > 1U) {
              [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
              [enc setComputePipelineState:p_red];
              [enc setBuffer:b_p offset:0 atIndex:0];
              [enc setBuffer:b_gm32 offset:0 atIndex:1];
              [enc setBytes:&redp length:sizeof(redp) atIndex:2];
              [enc dispatchThreadgroups:MTLSizeMake((((cnt + 3U) / 4U) + 255U) / 256U, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            require([cb error] == nil, "S3-B q8 nax smallm failed");
            std::string tag = "s3b_q8_og" + std::to_string(og) + "_m" +
                              std::to_string(rows) + "_sk" + std::to_string(sk);
            check_cos_max(tag.c_str(), b_r, b_g, cnt, 0.99999, 2.0e-2);
            check_cos_max(("m32_" + tag).c_str(), b_r, b_gm32, cnt, 0.99999, 2.0e-2);
          }
        }
      }

      // MIVFP4 linear (b16 & b64) and SwiGLU: bn in {16, 32}, odd k_groups=5, tail N=1008
      for (std::uint32_t bn : {16U, 32U}) {
        constexpr std::uint32_t kN = 1008U, kK = 320U; // tail N not mult of 64, odd k_groups=5
        const std::uint32_t kPaddedN = ((kN + bn - 1U) / bn) * bn;
        constexpr std::uint32_t kGrps = kK / 64U;
        id<MTLBuffer> b_x = make_buf(8U * kK * sizeof(float));
        id<MTLBuffer> b_c1 = make_buf((kPaddedN / bn) * kGrps * bn * 32U);
        id<MTLBuffer> b_m1 = make_buf(kGrps * kPaddedN * sizeof(std::uint32_t));
        id<MTLBuffer> b_c3 = make_buf((kPaddedN / bn) * kGrps * bn * 32U);
        id<MTLBuffer> b_m3 = make_buf(kGrps * kPaddedN * sizeof(std::uint32_t));
        for (std::size_t i = 0; i < 8U * kK; ++i)
          static_cast<float *>(b_x.contents)[i] = nd(rng) * 0.5F;
        for (std::size_t i = 0; i < b_c1.length; ++i) {
          static_cast<std::uint8_t *>(b_c1.contents)[i] = static_cast<std::uint8_t>(rng() & 0xFFU);
          static_cast<std::uint8_t *>(b_c3.contents)[i] = static_cast<std::uint8_t>(rng() & 0xFFU);
        }
        const std::uint32_t super_bf16 = static_cast<std::uint32_t>(f32_to_bf16(0.01F));
        for (std::size_t i = 0; i < kGrps * kPaddedN; ++i) {
          static_cast<std::uint32_t *>(b_m1.contents)[i] =
              super_bf16 | ((static_cast<std::uint32_t>(rng()) & 0x7777U) << 16U);
          static_cast<std::uint32_t *>(b_m3.contents)[i] =
              super_bf16 | ((static_cast<std::uint32_t>(rng()) & 0x7777U) << 16U);
        }
        for (std::uint32_t rows : {2U, 4U, 6U, 8U}) {
          for (std::uint32_t sk : {1U, 4U}) {
            const std::uint32_t cnt = rows * kN;
            id<MTLBuffer> b_r = make_buf(cnt * sizeof(float));
            id<MTLBuffer> b_g16 = make_buf(cnt * sizeof(float));
            id<MTLBuffer> b_g64 = make_buf(cnt * sizeof(float));
            id<MTLBuffer> b_p = make_buf(sk * cnt * sizeof(float));
            id<MTLBuffer> b_pu = make_buf(sk * cnt * sizeof(float));
            id<MTLBuffer> b_sr = make_buf(cnt * sizeof(float));
            id<MTLBuffer> b_sg = make_buf(cnt * sizeof(float));
            Mivfp4SmP mp_ref{kN, kK, kK, bn, kPaddedN, rows};
            M4NaxP mp_nax{kN, kK, kK, bn, kPaddedN, rows, sk};
            Mivfp4SwSmP sw_ref{kN, kK, kK, bn, kPaddedN, rows, 10.0F};
            M4SwNaxP sw_nax{kN, kK, kK, bn, kPaddedN, rows, sk, 10.0F};
            RedP redp{cnt, sk};
            RedSwP redswp{cnt, sk, 10.0F};

            id<MTLCommandBuffer> cb = [q_cmd commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_m4_ref];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_c1 offset:0 atIndex:1];
            [enc setBuffer:b_m1 offset:0 atIndex:2];
            [enc setBuffer:b_r offset:0 atIndex:3];
            [enc setBytes:&mp_ref length:sizeof(mp_ref) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((kN + 3U) / 4U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            // b16
            [enc setComputePipelineState:p_m4_b16];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_c1 offset:0 atIndex:1];
            [enc setBuffer:b_m1 offset:0 atIndex:2];
            [enc setBuffer:(sk > 1U ? b_p : b_g16) offset:0 atIndex:3];
            [enc setBytes:&mp_nax length:sizeof(mp_nax) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((kN + 15U) / 16U, 1, sk)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (sk > 1U) {
              [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
              [enc setComputePipelineState:p_red];
              [enc setBuffer:b_p offset:0 atIndex:0];
              [enc setBuffer:b_g16 offset:0 atIndex:1];
              [enc setBytes:&redp length:sizeof(redp) atIndex:2];
              [enc dispatchThreadgroups:MTLSizeMake((((cnt + 3U) / 4U) + 255U) / 256U, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            // b64
            [enc setComputePipelineState:p_m4_b64];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_c1 offset:0 atIndex:1];
            [enc setBuffer:b_m1 offset:0 atIndex:2];
            [enc setBuffer:(sk > 1U ? b_p : b_g64) offset:0 atIndex:3];
            [enc setBytes:&mp_nax length:sizeof(mp_nax) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((kN + 63U) / 64U, 1, sk)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (sk > 1U) {
              [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
              [enc setComputePipelineState:p_red];
              [enc setBuffer:b_p offset:0 atIndex:0];
              [enc setBuffer:b_g64 offset:0 atIndex:1];
              [enc setBytes:&redp length:sizeof(redp) atIndex:2];
              [enc dispatchThreadgroups:MTLSizeMake((((cnt + 3U) / 4U) + 255U) / 256U, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            // SwiGLU
            [enc setComputePipelineState:p_sw_ref];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_c1 offset:0 atIndex:1];
            [enc setBuffer:b_m1 offset:0 atIndex:2];
            [enc setBuffer:b_c3 offset:0 atIndex:3];
            [enc setBuffer:b_m3 offset:0 atIndex:4];
            [enc setBuffer:b_sr offset:0 atIndex:5];
            [enc setBytes:&sw_ref length:sizeof(sw_ref) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((kN + 3U) / 4U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:p_sw_nax];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_c1 offset:0 atIndex:1];
            [enc setBuffer:b_m1 offset:0 atIndex:2];
            [enc setBuffer:b_c3 offset:0 atIndex:3];
            [enc setBuffer:b_m3 offset:0 atIndex:4];
            [enc setBuffer:(sk > 1U ? b_p : b_sg) offset:0 atIndex:5];
            [enc setBuffer:b_pu offset:0 atIndex:6];
            [enc setBytes:&sw_nax length:sizeof(sw_nax) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((kN + 15U) / 16U, 1, sk)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (sk > 1U) {
              [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
              [enc setComputePipelineState:p_red_sw];
              [enc setBuffer:b_p offset:0 atIndex:0];
              [enc setBuffer:b_pu offset:0 atIndex:1];
              [enc setBuffer:b_sg offset:0 atIndex:2];
              [enc setBytes:&redswp length:sizeof(redswp) atIndex:3];
              [enc dispatchThreadgroups:MTLSizeMake((((cnt + 3U) / 4U) + 255U) / 256U, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            require([cb error] == nil, "S3-B mivfp4 swar nax smallm failed");
            const std::string sfx = "_bn" + std::to_string(bn) + "_m" +
                                    std::to_string(rows) + "_sk" + std::to_string(sk);
            check_cos_max(("s3b_m4_b16" + sfx).c_str(), b_r, b_g16, cnt, 0.99999, 2.0e-2);
            check_cos_max(("s3b_m4_b64" + sfx).c_str(), b_r, b_g64, cnt, 0.99999, 2.0e-2);
            check_cos_max(("s3b_sw" + sfx).c_str(), b_sr, b_sg, cnt, 0.99999, 1.5e-1);
          }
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

  // S3-B Tiny 4L end-to-end equivalence: OMLX_M5_DISABLE_DSV41_SMALLM_NAX=0 vs =1
  {
    auto eval_smallm_flag = [&](const char *dis_smnax,
                                std::int32_t chunk) -> std::vector<float> {
      const char *prev_smnax = std::getenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX");
      const std::string saved_smnax = prev_smnax ? prev_smnax : "";
      if (dis_smnax) ::setenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX", dis_smnax, 1);
      else ::unsetenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX");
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
      if (prev_smnax) ::setenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX", saved_smnax.c_str(), 1);
      else ::unsetenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX");
      return out;
    };
    auto max_abs_diff = [](const std::vector<float> &a, const std::vector<float> &b) {
      double m = 0.0;
      for (std::size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::abs(double(a[i]) - double(b[i])));
      return m;
    };
    for (std::int32_t m_chk : {4, 6}) {
      const auto n_on = eval_smallm_flag("0", m_chk);
      const auto n_off = eval_smallm_flag("1", m_chk);
      const double n_cos = cosine_sim(n_off, n_on);
      const double n_max = max_abs_diff(n_off, n_on);
      std::cout << "[unit] S3-B SMALLM_NAX (M=" << m_chk
                << ") vs coal16: cos=" << n_cos << " max_abs=" << n_max << "\n";
      require(n_cos >= 0.9999 && n_max <= 5e-2,
              "S3-B SMALLM_NAX M=" + std::to_string(m_chk) +
                  " parity failed: cos=" + std::to_string(n_cos) +
                  " max_abs=" + std::to_string(n_max));
    }

    // S3-B Tiny 4L B=4 concurrent advance_batch parity (exercises overlap_batched_attn & disjoint ws_splitk_part slices)
    auto eval_b4_flag = [&](const char *dis_smnax) -> std::vector<std::vector<std::int32_t>> {
      const char *prev_smnax = std::getenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX");
      const std::string saved_smnax = prev_smnax ? prev_smnax : "";
      if (dis_smnax) ::setenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX", dis_smnax, 1);
      else ::unsetenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX");
      LoadOptions b_opts;
      b_opts.model_dir = cleanup.dir.string();
      b_opts.max_concurrency = 4;
      b_opts.max_context = 128;
      b_opts.path_overrides["kernel_directory"] = kernel_dir.string();
      b_opts.path_overrides["kv_dtype"] = "bf16";
      DeepSeekV41Backend b_be(std::move(b_opts));
      std::vector<std::vector<std::int32_t>> emitted(4);
      std::vector<std::unique_ptr<detail::BackendTask>> tasks;
      std::vector<std::shared_ptr<std::atomic<bool>>> cancels;
      for (std::size_t s = 0; s < 4; ++s) {
        SubmitRequest req;
        req.prompt_tokens = prompt;
        for (std::size_t t = 0; t < req.prompt_tokens.size(); ++t)
          req.prompt_tokens[t] = (req.prompt_tokens[t] + static_cast<std::int32_t>(s * 7)) % 256;
        req.max_new_tokens = 6;
        req.sampling.temperature = 0.0F;
        auto c = std::make_shared<std::atomic<bool>>(false);
        auto task = b_be.start(
            std::move(req), c,
            [&, s](std::span<const std::int32_t> toks) {
              emitted[s].insert(emitted[s].end(), toks.begin(), toks.end());
            });
        tasks.push_back(std::move(task));
        cancels.push_back(std::move(c));
      }
      for (int step = 0; step < 32; ++step) {
        std::vector<detail::BackendTask *> active;
        for (auto &t : tasks) {
          if (t != nullptr) active.push_back(t.get());
        }
        if (active.empty()) break;
        const auto res = b_be.advance_batch(active);
        std::size_t ai = 0;
        for (auto &t : tasks) {
          if (t == nullptr) continue;
          if (ai < res.size() && res[ai].has_value()) {
            t.reset();
          }
          ++ai;
        }
      }
      if (prev_smnax) ::setenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX", saved_smnax.c_str(), 1);
      else ::unsetenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX");
      return emitted;
    };
    const auto b4_on = eval_b4_flag("0");
    const auto b4_off = eval_b4_flag("1");
    for (std::size_t s = 0; s < 4; ++s) {
      require(b4_on[s].size() == 6U && b4_on[s] == b4_off[s],
              "S3-B B=4 batched parity mismatch on slot " + std::to_string(s));
    }
    std::cout << "[unit] S3-B B=4 overlap_batched_attn parity (4 slots x 6 tokens) vs coal16: EXACT MATCH\n";

    // S6-D-1 Tiny 4L B=2/4 advance_batch vs B=1 advance parity (T=0 & T=0.6 top_p=0.95, short & long ctx, mixed seeds/lengths)
    auto run_s6d1_case = [&](std::size_t B, float temp, float top_p, std::size_t base_len, bool mix_lens) {
      ::unsetenv("OMLX_M5_DISABLE_DSV41_BATCH_SMALLOPS");
      ::unsetenv("OMLX_M5_DISABLE_DSV41_BATCH_GPU_SAMPLE");
      std::vector<std::vector<std::int32_t>> prompts(B);
      std::vector<std::uint64_t> seeds(B);
      for (std::size_t s = 0; s < B; ++s) {
        const std::size_t plen = base_len + (mix_lens ? (s * 3U) : 0U);
        prompts[s].resize(plen);
        for (std::size_t t = 0; t < plen; ++t) {
          prompts[s][t] = static_cast<std::int32_t>((t * 13U + s * 19U + 7U) % 256U);
        }
        seeds[s] = 1000ULL + s * 37ULL;
      }
      auto mk_opts = [&]() {
        LoadOptions o;
        o.model_dir = cleanup.dir.string();
        o.max_concurrency = static_cast<std::uint32_t>(B);
        o.max_context = 128;
        o.path_overrides["kernel_directory"] = kernel_dir.string();
        o.path_overrides["kv_dtype"] = "bf16";
        return o;
      };
      // Reference: B=1 per request
      std::vector<std::vector<std::int32_t>> ref(B);
      {
        DeepSeekV41Backend rbe(mk_opts());
        for (std::size_t s = 0; s < B; ++s) {
          SubmitRequest req;
          req.prompt_tokens = prompts[s];
          req.max_new_tokens = 8;
          req.sampling.temperature = temp;
          req.sampling.top_p = top_p;
          req.sampling.seed = seeds[s];
          auto c = std::make_shared<std::atomic<bool>>(false);
          auto task = rbe.start(std::move(req), c, [&](std::span<const std::int32_t> toks) {
            ref[s].insert(ref[s].end(), toks.begin(), toks.end());
          });
          for (int step = 0; step < 32; ++step) {
            if (task->advance().has_value()) break;
          }
          static_cast<void>(rbe.trim_cache(0ULL));
        }
      }
      // Batched: advance_batch across all B slots simultaneously
      std::vector<std::vector<std::int32_t>> got(B);
      {
        DeepSeekV41Backend bbe(mk_opts());
        std::vector<std::unique_ptr<detail::BackendTask>> tasks;
        std::vector<std::shared_ptr<std::atomic<bool>>> cancels;
        for (std::size_t s = 0; s < B; ++s) {
          SubmitRequest req;
          req.prompt_tokens = prompts[s];
          req.max_new_tokens = 8;
          req.sampling.temperature = temp;
          req.sampling.top_p = top_p;
          req.sampling.seed = seeds[s];
          auto c = std::make_shared<std::atomic<bool>>(false);
          tasks.push_back(bbe.start(std::move(req), c, [&, s](std::span<const std::int32_t> toks) {
            got[s].insert(got[s].end(), toks.begin(), toks.end());
          }));
          cancels.push_back(std::move(c));
        }
        for (int step = 0; step < 48; ++step) {
          std::vector<detail::BackendTask *> active;
          for (auto &t : tasks) if (t != nullptr) active.push_back(t.get());
          if (active.empty()) break;
          const auto res = bbe.advance_batch(active);
          std::size_t ai = 0;
          for (auto &t : tasks) {
            if (t == nullptr) continue;
            if (ai < res.size() && res[ai].has_value()) t.reset();
            ++ai;
          }
        }
      }
      for (std::size_t s = 0; s < B; ++s) {
        if (got[s].size() != 8U || got[s] != ref[s]) {
          std::cerr << "S6-D-1 MISMATCH B=" << B << " temp=" << temp << " len=" << base_len << " slot=" << s << "\n  ref:";
          for (auto x : ref[s]) std::cerr << " " << x;
          std::cerr << "\n  got:";
          for (auto x : got[s]) std::cerr << " " << x;
          std::cerr << "\n";
        }
        require(got[s].size() == 8U && got[s] == ref[s],
                "S6-D-1 parity mismatch B=" + std::to_string(B) +
                    " temp=" + std::to_string(temp) +
                    " len=" + std::to_string(base_len) +
                    " slot=" + std::to_string(s));
      }
    };
    run_s6d1_case(2U, 0.0F, 1.0F, 5U, false);
    run_s6d1_case(4U, 0.0F, 1.0F, 5U, true);
    run_s6d1_case(2U, 0.6F, 0.95F, 5U, true);
    run_s6d1_case(4U, 0.6F, 0.95F, 24U, true);
    std::cout << "[unit] S6-D-1 Tiny 4L B=2/4 advance_batch vs B=1 (T=0 & T=0.6 top_p=0.95, short & long ctx): EXACT MATCH\n";

    // S6-D-2 Tiny 4L BATCH_GEMV_V5=0 vs =1 parity (FP32-vs-FP32 & default SMALLM_NAX, M=2,3,4,6 & B=2,3,4 T=0/T=0.6)
    auto eval_s6d2_logits = [&](const char *dis_flag, const char *dis_smnax, std::int32_t chunk) -> std::vector<float> {
      const char *prev_bg = std::getenv("OMLX_M5_DISABLE_DSV41_BATCH_GEMV_V5");
      const std::string saved_bg = prev_bg ? prev_bg : "";
      const char *prev_sm = std::getenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX");
      const std::string saved_sm = prev_sm ? prev_sm : "";
      if (dis_flag) ::setenv("OMLX_M5_DISABLE_DSV41_BATCH_GEMV_V5", dis_flag, 1);
      else ::unsetenv("OMLX_M5_DISABLE_DSV41_BATCH_GEMV_V5");
      if (dis_smnax) ::setenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX", dis_smnax, 1);
      else ::unsetenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX");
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
      if (prev_bg) ::setenv("OMLX_M5_DISABLE_DSV41_BATCH_GEMV_V5", saved_bg.c_str(), 1);
      else ::unsetenv("OMLX_M5_DISABLE_DSV41_BATCH_GEMV_V5");
      if (prev_sm) ::setenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX", saved_sm.c_str(), 1);
      else ::unsetenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX");
      return out;
    };
    auto s6d2_max_abs = [](const std::vector<float> &a, const std::vector<float> &b) {
      double m = 0.0;
      for (std::size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::abs(double(a[i]) - double(b[i])));
      return m;
    };
    for (std::int32_t m_chk : {2, 3, 4, 6}) {
      const auto f_on = eval_s6d2_logits("0", "1", m_chk);
      const auto f_off = eval_s6d2_logits("1", "1", m_chk);
      const double f_cos = cosine_sim(f_off, f_on);
      const double f_max = s6d2_max_abs(f_off, f_on);
      std::cout << "[unit] S6-D-2 BATCH_GEMV_V5 FP32 M=" << m_chk
                << " cos=" << f_cos << " max_abs=" << f_max << "\n";
      require(f_cos >= 0.9999999 && f_max <= 1e-4,
              "S6-D-2 BATCH_GEMV_V5 FP32 M=" + std::to_string(m_chk) +
                  " parity failed: cos=" + std::to_string(f_cos) +
                  " max_abs=" + std::to_string(f_max));

      const auto v_on = eval_s6d2_logits("0", "0", m_chk);
      const auto v_off = eval_s6d2_logits("1", "0", m_chk);
      const double v_cos = cosine_sim(v_off, v_on);
      const double v_max = s6d2_max_abs(v_off, v_on);
      std::cout << "[unit] S6-D-2 BATCH_GEMV_V5 M=" << m_chk
                << " cos=" << v_cos << " max_abs=" << v_max << "\n";
      require(v_cos >= 0.99999 && v_max <= 2e-2,
              "S6-D-2 BATCH_GEMV_V5 M=" + std::to_string(m_chk) +
                  " parity failed: cos=" + std::to_string(v_cos) +
                  " max_abs=" + std::to_string(v_max));
    }
    auto run_s6d2_batch = [&](std::size_t B, float temp, float top_p) {
      auto eval_side = [&](const char *dis_flag) -> std::vector<std::vector<std::int32_t>> {
        if (dis_flag) ::setenv("OMLX_M5_DISABLE_DSV41_BATCH_GEMV_V5", dis_flag, 1);
        else ::unsetenv("OMLX_M5_DISABLE_DSV41_BATCH_GEMV_V5");
        LoadOptions o;
        o.model_dir = cleanup.dir.string();
        o.max_concurrency = static_cast<std::uint32_t>(B);
        o.max_context = 128;
        o.path_overrides["kernel_directory"] = kernel_dir.string();
        o.path_overrides["kv_dtype"] = "bf16";
        DeepSeekV41Backend bbe(std::move(o));
        std::vector<std::vector<std::int32_t>> got(B);
        std::vector<std::unique_ptr<detail::BackendTask>> tasks;
        std::vector<std::shared_ptr<std::atomic<bool>>> cancels;
        for (std::size_t s = 0; s < B; ++s) {
          SubmitRequest req;
          req.prompt_tokens.resize(5U + s * 2U);
          for (std::size_t t = 0; t < req.prompt_tokens.size(); ++t)
            req.prompt_tokens[t] = static_cast<std::int32_t>((t * 17U + s * 23U + 5U) % 256U);
          req.max_new_tokens = 8;
          req.sampling.temperature = temp;
          req.sampling.top_p = top_p;
          req.sampling.seed = 2000ULL + s * 41ULL;
          auto c = std::make_shared<std::atomic<bool>>(false);
          tasks.push_back(bbe.start(std::move(req), c, [&, s](std::span<const std::int32_t> toks) {
            got[s].insert(got[s].end(), toks.begin(), toks.end());
          }));
          cancels.push_back(std::move(c));
        }
        for (int step = 0; step < 48; ++step) {
          std::vector<detail::BackendTask *> active;
          for (auto &t : tasks) if (t != nullptr) active.push_back(t.get());
          if (active.empty()) break;
          const auto res = bbe.advance_batch(active);
          std::size_t ai = 0;
          for (auto &t : tasks) {
            if (t == nullptr) continue;
            if (ai < res.size() && res[ai].has_value()) t.reset();
            ++ai;
          }
        }
        ::unsetenv("OMLX_M5_DISABLE_DSV41_BATCH_GEMV_V5");
        return got;
      };
      const auto g_on = eval_side("0");
      const auto g_off = eval_side("1");
      for (std::size_t s = 0; s < B; ++s) {
        require(g_on[s].size() == 8U && g_on[s] == g_off[s],
                "S6-D-2 batch parity mismatch B=" + std::to_string(B) +
                    " temp=" + std::to_string(temp) +
                    " slot=" + std::to_string(s));
      }
    };
    run_s6d2_batch(2U, 0.0F, 1.0F);
    run_s6d2_batch(3U, 0.0F, 1.0F);
    run_s6d2_batch(4U, 0.0F, 1.0F);
    run_s6d2_batch(2U, 0.6F, 0.95F);
    run_s6d2_batch(4U, 0.6F, 0.95F);
    std::cout << "[unit] S6-D-2 Tiny 4L BATCH_GEMV_V5=0 vs =1 (M=2,3,4,6 & B=2,3,4 T=0/T=0.6): EXACT MATCH\n";

    // S6-D-3 Tiny 4L BATCH_MOE_V5=0 vs =1 parity (B=2/4 same-prompt & diff-prompt + M=6 logits)
    auto run_s6d3_batch = [&](std::size_t B, bool same_prompt) {
      auto eval_side = [&](const char *dis_flag) -> std::vector<std::vector<std::int32_t>> {
        const char *prev_bm = std::getenv("OMLX_M5_DISABLE_DSV41_BATCH_MOE_V5");
        const std::string saved_bm = prev_bm ? prev_bm : "";
        if (dis_flag) ::setenv("OMLX_M5_DISABLE_DSV41_BATCH_MOE_V5", dis_flag, 1);
        else ::unsetenv("OMLX_M5_DISABLE_DSV41_BATCH_MOE_V5");
        LoadOptions o;
        o.model_dir = cleanup.dir.string();
        o.max_concurrency = static_cast<std::uint32_t>(B);
        o.max_context = 128;
        o.path_overrides["kernel_directory"] = kernel_dir.string();
        o.path_overrides["kv_dtype"] = "bf16";
        DeepSeekV41Backend bbe(std::move(o));
        std::vector<std::vector<std::int32_t>> got(B);
        std::vector<std::unique_ptr<detail::BackendTask>> tasks;
        std::vector<std::shared_ptr<std::atomic<bool>>> cancels;
        for (std::size_t s = 0; s < B; ++s) {
          SubmitRequest req;
          req.prompt_tokens.resize(same_prompt ? 6U : (5U + s * 2U));
          for (std::size_t t = 0; t < req.prompt_tokens.size(); ++t) {
            req.prompt_tokens[t] = same_prompt
                ? static_cast<std::int32_t>((t * 11U + 9U) % 256U)
                : static_cast<std::int32_t>((t * 13U + s * 29U + 7U) % 256U);
          }
          req.max_new_tokens = 8;
          req.sampling.temperature = 0.0F;
          auto c = std::make_shared<std::atomic<bool>>(false);
          tasks.push_back(bbe.start(std::move(req), c, [&, s](std::span<const std::int32_t> toks) {
            got[s].insert(got[s].end(), toks.begin(), toks.end());
          }));
          cancels.push_back(std::move(c));
        }
        for (int step = 0; step < 48; ++step) {
          std::vector<detail::BackendTask *> active;
          for (auto &t : tasks) if (t != nullptr) active.push_back(t.get());
          if (active.empty()) break;
          const auto res = bbe.advance_batch(active);
          std::size_t ai = 0;
          for (auto &t : tasks) {
            if (t == nullptr) continue;
            if (ai < res.size() && res[ai].has_value()) t.reset();
            ++ai;
          }
        }
        if (prev_bm) ::setenv("OMLX_M5_DISABLE_DSV41_BATCH_MOE_V5", saved_bm.c_str(), 1);
        else ::unsetenv("OMLX_M5_DISABLE_DSV41_BATCH_MOE_V5");
        return got;
      };
      const auto g_on = eval_side("0");
      const auto g_off = eval_side("1");
      for (std::size_t s = 0; s < B; ++s) {
        require(g_on[s].size() == 8U && g_on[s] == g_off[s],
                "S6-D-3 batch parity mismatch B=" + std::to_string(B) +
                    " same=" + std::to_string(same_prompt) +
                    " slot=" + std::to_string(s));
      }
    };
    run_s6d3_batch(2U, true);
    run_s6d3_batch(2U, false);
    run_s6d3_batch(4U, true);
    run_s6d3_batch(4U, false);
    {
      auto eval_m6 = [&](const char *dis_flag) -> std::vector<float> {
        const char *prev_bm = std::getenv("OMLX_M5_DISABLE_DSV41_BATCH_MOE_V5");
        const std::string saved_bm = prev_bm ? prev_bm : "";
        if (dis_flag) ::setenv("OMLX_M5_DISABLE_DSV41_BATCH_MOE_V5", dis_flag, 1);
        else ::unsetenv("OMLX_M5_DISABLE_DSV41_BATCH_MOE_V5");
        LoadOptions o;
        o.model_dir = cleanup.dir.string();
        o.max_concurrency = 4;
        o.max_context = 128;
        o.path_overrides["kernel_directory"] = kernel_dir.string();
        o.path_overrides["kv_dtype"] = "bf16";
        DeepSeekV41Backend be(std::move(o));
        std::vector<float> out(prompt.size() * 256U);
        be.compute_full_logits(prompt, 6, [&](std::int32_t r0, std::int32_t, std::span<const float> logits) {
          std::copy(logits.begin(), logits.end(), out.begin() + static_cast<std::ptrdiff_t>(r0) * 256);
        });
        if (prev_bm) ::setenv("OMLX_M5_DISABLE_DSV41_BATCH_MOE_V5", saved_bm.c_str(), 1);
        else ::unsetenv("OMLX_M5_DISABLE_DSV41_BATCH_MOE_V5");
        return out;
      };
      const auto m_on = eval_m6("0");
      const auto m_off = eval_m6("1");
      const double m_cos = cosine_sim(m_off, m_on);
      const double m_max = s6d2_max_abs(m_off, m_on);
      std::cout << "[unit] S6-D-3 BATCH_MOE_V5 M=6 cos=" << m_cos << " max_abs=" << m_max << "\n";
      require(m_cos >= 0.999999 && m_max <= 1e-4,
              "S6-D-3 M=6 parity failed: cos=" + std::to_string(m_cos) + " max_abs=" + std::to_string(m_max));
    }
    std::cout << "[unit] S6-D-3 Tiny 4L BATCH_MOE_V5=0 vs =1 (B=2/4 same/diff & M=6): EXACT MATCH\n";
  }

  // 13e. S3-C Fast Draft (zero-copy MTP MQA Split-KV, fused Markov Head) + Dynamic K
  {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    NSError *err = nil;
    NSString *be_path = [NSString stringWithUTF8String:(kernel_dir / "omlx_m5_deepseek_v41_backend.metallib").c_str()];
    id<MTLLibrary> lib_be = [dev newLibraryWithURL:[NSURL fileURLWithPath:be_path] error:&err];
    require(lib_be != nil, "S3-C failed to load backend metallib");
    auto mk_pso = [&](id<MTLLibrary> lib, const char *fn_name) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
      require(fn != nil, std::string("S3-C missing kernel: ") + fn_name);
      NSError *perr = nil;
      id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
      require(pso != nil, std::string("S3-C PSO failed: ") + fn_name);
      return pso;
    };

    // (a) Zero-copy MTP MQA Split-KV + Reduce vs CPU reference (cos >= 0.999999)
    {
      auto pso_skv = mk_pso(lib_be, "dsv41_mtp_mqa_splitkv_f32");
      auto pso_red = mk_pso(lib_be, "dsv41_csa2_mqa_reduce_f32");
      constexpr std::uint32_t blk = 5U, heads = 16U, hd = 512U, rd = 64U, n_win = 37U, ns = 4U;
      constexpr std::uint32_t draft_sp = n_win + 1U;
      constexpr float scale = 1.0F / 22.627416998F;
      std::mt19937 rng(4242);
      std::normal_distribution<float> nd(0.0F, 0.25F);
      std::vector<float> qh(blk * heads * hd), wh(n_win * hd), kh(blk * hd), sk(heads), iv(rd / 2U);
      for (auto &v : qh) v = nd(rng);
      for (auto &v : wh) v = nd(rng);
      for (auto &v : kh) v = nd(rng);
      for (auto &v : sk) v = nd(rng);
      for (std::uint32_t i = 0; i < rd / 2U; ++i)
        iv[i] = std::pow(10000.0F, -static_cast<float>(2U * i) / static_cast<float>(rd));

      id<MTLBuffer> bq = [dev newBufferWithBytes:qh.data() length:qh.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bw = [dev newBufferWithBytes:wh.data() length:wh.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bk = [dev newBufferWithBytes:kh.data() length:kh.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bs = [dev newBufferWithBytes:sk.data() length:sk.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bi = [dev newBufferWithBytes:iv.data() length:iv.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bl = [dev newBufferWithLength:blk * heads * ns * 2 * 4 options:MTLResourceStorageModePrivate];
      id<MTLBuffer> ba = [dev newBufferWithLength:blk * heads * ns * hd * 4 options:MTLResourceStorageModePrivate];
      id<MTLBuffer> bo = [dev newBufferWithLength:blk * heads * hd * 4 options:MTLResourceStorageModeShared];

      struct SplitKvP {
        std::uint32_t bsz, seq_len, heads, head_dim, rope_dim, win_size, start_pos;
        std::uint32_t comp_k, max_compress_len, is_fp4, record_bytes, disable_sink;
        std::uint32_t inverse_rope, num_splits;
        float softmax_scale;
      } sp{1U, blk, heads, hd, rd, 64U, draft_sp, n_win, 0U, 0U, 0U, 0U, 1U, ns, scale};

      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso_skv];
      [enc setBuffer:bq offset:0 atIndex:0];
      [enc setBuffer:bw offset:0 atIndex:1];
      [enc setBuffer:bk offset:0 atIndex:2];
      [enc setBuffer:bl offset:0 atIndex:3];
      [enc setBuffer:ba offset:0 atIndex:4];
      [enc setBytes:&sp length:sizeof(sp) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(blk * (heads / 4U), ns, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      [enc setComputePipelineState:pso_red];
      [enc setBuffer:bl offset:0 atIndex:0];
      [enc setBuffer:ba offset:0 atIndex:1];
      [enc setBuffer:bs offset:0 atIndex:2];
      [enc setBuffer:bi offset:0 atIndex:3];
      [enc setBuffer:bo offset:0 atIndex:4];
      [enc setBytes:&sp length:sizeof(sp) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(blk * heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];

      std::vector<float> ref_o(blk * heads * hd, 0.0F);
      const std::uint32_t tot_k = n_win + blk;
      for (std::uint32_t s = 0; s < blk; ++s) {
        const std::uint32_t pos = draft_sp + s;
        for (std::uint32_t h = 0; h < heads; ++h) {
          const float *qp = qh.data() + (s * heads + h) * hd;
          std::vector<float> lg(tot_k);
          float mx = sk[h];
          for (std::uint32_t ki = 0; ki < tot_k; ++ki) {
            const float *kp = (ki < n_win) ? (wh.data() + ki * hd) : (kh.data() + (ki - n_win) * hd);
            double acc = 0.0;
            for (std::uint32_t d = 0; d < hd; ++d) acc += double(qp[d]) * double(kp[d]);
            lg[ki] = static_cast<float>(acc) * scale;
            mx = std::max(mx, lg[ki]);
          }
          double se = std::exp(sk[h] - mx);
          float *op = ref_o.data() + (s * heads + h) * hd;
          for (std::uint32_t ki = 0; ki < tot_k; ++ki) {
            const float w = std::exp(lg[ki] - mx);
            se += w;
            const float *kp = (ki < n_win) ? (wh.data() + ki * hd) : (kh.data() + (ki - n_win) * hd);
            for (std::uint32_t d = 0; d < hd; ++d) op[d] += w * kp[d];
          }
          for (std::uint32_t d = 0; d < hd; ++d) op[d] = static_cast<float>(op[d] / se);
          const std::uint32_t r_off = hd - rd;
          for (std::uint32_t pair = 0; pair < rd / 2U; ++pair) {
            const float ang = static_cast<float>(pos) * iv[pair];
            const float cs = std::cos(ang), sn = -std::sin(ang);
            const float x0 = op[r_off + pair * 2U], x1 = op[r_off + pair * 2U + 1U];
            op[r_off + pair * 2U] = x0 * cs - x1 * sn;
            op[r_off + pair * 2U + 1U] = x1 * cs + x0 * sn;
          }
        }
      }
      const float *gp = static_cast<const float *>([bo contents]);
      std::vector<float> gpu_o(gp, gp + ref_o.size());
      const double cos_m = cosine_sim(ref_o, gpu_o);
      require(cos_m >= 0.999999, "S3-C mtp_mqa_splitkv parity cos < 0.999999: " + std::to_string(cos_m));
      std::cout << "[unit] S3-C dsv41_mtp_mqa_splitkv_f32 + reduce cos=" << cos_m << "\n";
    }

    // (b) Fused Markov Head Q8 GEMV + add + argmax + bf16 + online softmax top-1 prob
    {
      auto pso_mp = mk_pso(lib_be, "dsv41_markov_head_add_argmax_part_f32");
      auto pso_mr = mk_pso(lib_be, "dsv41_markov_argmax_reduce_f32");
      auto pso_ma = mk_pso(lib_be, "dsv41_markov_add_argmax_f32");
      std::mt19937 rng(9876);
      std::normal_distribution<float> nd(0.0F, 0.3F);
      std::uniform_int_distribution<int> ud(0, 255);
      for (std::uint32_t rank : {64U, 256U}) {
        constexpr std::uint32_t vocab = 317U; // non-multiple of 64/8 tail test
        const std::uint32_t kg = rank >> 6U;
        const std::uint32_t num_tgs = (vocab + 63U) / 64U;
        std::vector<float> xh(rank), base(vocab);
        std::vector<std::uint8_t> codes(vocab * rank);
        std::vector<std::uint16_t> sc(vocab * kg), bi(vocab * kg);
        for (auto &v : xh) v = nd(rng);
        for (auto &v : base) v = nd(rng);
        for (auto &v : codes) v = static_cast<std::uint8_t>(ud(rng));
        auto bf16_to_f32 = [](std::uint16_t u) noexcept {
          return std::bit_cast<float>(static_cast<std::uint32_t>(u) << 16U);
        };
        for (std::size_t i = 0; i < vocab * kg; ++i) {
          sc[i] = f32_to_bf16(0.004F * nd(rng));
          bi[i] = f32_to_bf16(0.02F * nd(rng));
        }
        base[213] += 6.5F;
        std::vector<float> ref_sum(vocab);
        std::vector<float> ref_mv(vocab);
        float best_s = -1e30F;
        std::int32_t best_id = -1;
        for (std::uint32_t v = 0; v < vocab; ++v) {
          float acc = 0.0F;
          for (std::uint32_t g = 0; g < kg; ++g) {
            const float sf = bf16_to_f32(sc[v * kg + g]);
            const float bf = bf16_to_f32(bi[v * kg + g]);
            for (std::uint32_t c = 0; c < 64U; ++c) {
              acc += xh[g * 64U + c] * (sf * float(codes[v * rank + g * 64U + c]) + bf);
            }
          }
          ref_mv[v] = acc;
          ref_sum[v] = base[v] + acc;
          if (ref_sum[v] > best_s) {
            best_s = ref_sum[v];
            best_id = static_cast<std::int32_t>(v);
          }
        }
        double ref_lse = 0.0;
        for (std::uint32_t v = 0; v < vocab; ++v) {
          ref_lse += std::exp(static_cast<double>(ref_sum[v]) - static_cast<double>(best_s));
        }
        const double ref_prob = 1.0 / ref_lse;

        id<MTLBuffer> bx = [dev newBufferWithBytes:xh.data() length:xh.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [dev newBufferWithBytes:codes.data() length:codes.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [dev newBufferWithBytes:sc.data() length:sc.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithBytes:bi.data() length:bi.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bbase = [dev newBufferWithBytes:base.data() length:base.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bmv = [dev newBufferWithBytes:ref_mv.data() length:ref_mv.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bbf = [dev newBufferWithLength:vocab * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bps = [dev newBufferWithLength:num_tgs * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bpi = [dev newBufferWithLength:num_tgs * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bpl = [dev newBufferWithLength:num_tgs * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> btk = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bcf = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];

        struct MkP {
          std::uint32_t vocab, rank, padded_k, groups_per_row, step_idx, rows_per_tg;
          std::uint32_t write_bf16, do_argmax;
        } mp{vocab, rank, rank, kg, 0U, 64U, 1U, 1U};
        struct MkR {
          std::uint32_t num_tgs, step_idx, write_draft_tok;
        } mr{num_tgs, 0U, 1U};
        struct MkA {
          std::uint32_t vocab, step_idx, write_bf16, do_argmax, write_draft_tok;
        } ma{vocab, 0U, 0U, 1U, 1U};

        // 1) Fused part + reduce with write_draft_tok=1
        {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:pso_mp];
          [enc setBuffer:bx offset:0 atIndex:0];
          [enc setBuffer:bc offset:0 atIndex:1];
          [enc setBuffer:bs offset:0 atIndex:2];
          [enc setBuffer:bb offset:0 atIndex:3];
          [enc setBuffer:bbase offset:0 atIndex:4];
          [enc setBuffer:bbf offset:0 atIndex:5];
          [enc setBuffer:bps offset:0 atIndex:6];
          [enc setBuffer:bpi offset:0 atIndex:7];
          [enc setBuffer:bpl offset:0 atIndex:8];
          [enc setBytes:&mp length:sizeof(mp) atIndex:9];
          [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          [enc setComputePipelineState:pso_mr];
          [enc setBuffer:bps offset:0 atIndex:0];
          [enc setBuffer:bpi offset:0 atIndex:1];
          [enc setBuffer:bpl offset:0 atIndex:2];
          [enc setBuffer:btk offset:0 atIndex:3];
          [enc setBuffer:bcf offset:0 atIndex:4];
          [enc setBytes:&mr length:sizeof(mr) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
        }
        const std::int32_t gpu_id = static_cast<const std::int32_t *>([btk contents])[0];
        const float gpu_prob = static_cast<const float *>([bcf contents])[0];
        require(gpu_id == best_id, "S3-C fused markov argmax mismatch rank=" + std::to_string(rank));
        require(std::abs(double(gpu_prob) - ref_prob) <= 1.0e-5,
                "S6-B fused markov top-1 prob mismatch rank=" + std::to_string(rank) +
                    " gpu=" + std::to_string(gpu_prob) + " ref=" + std::to_string(ref_prob));
        const std::uint16_t *bfp = static_cast<const std::uint16_t *>([bbf contents]);
        std::vector<float> gpu_bf(vocab);
        for (std::uint32_t v = 0; v < vocab; ++v) gpu_bf[v] = bf16_to_f32(bfp[v]);
        const double cos_bf = cosine_sim(ref_sum, gpu_bf);
        require(cos_bf >= 0.9999, "S3-C fused markov bf16 cos < 0.9999 rank=" + std::to_string(rank));

        // 2) Verify write_draft_tok=0 preserves draft_tokens while updating draft_conf
        static_cast<std::int32_t *>([btk contents])[0] = 77;
        static_cast<float *>([bcf contents])[0] = -1.0F;
        mr.write_draft_tok = 0U;
        {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:pso_mr];
          [enc setBuffer:bps offset:0 atIndex:0];
          [enc setBuffer:bpi offset:0 atIndex:1];
          [enc setBuffer:bpl offset:0 atIndex:2];
          [enc setBuffer:btk offset:0 atIndex:3];
          [enc setBuffer:bcf offset:0 atIndex:4];
          [enc setBytes:&mr length:sizeof(mr) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
        }
        require(static_cast<const std::int32_t *>([btk contents])[0] == 77,
                "S6-B write_draft_tok=0 must preserve draft_tokens");
        require(std::abs(double(static_cast<const float *>([bcf contents])[0]) - ref_prob) <= 1.0e-5,
                "S6-B write_draft_tok=0 prob mismatch");

        // 3) Fallback dsv41_markov_add_argmax_f32 parity
        static_cast<std::int32_t *>([btk contents])[0] = -1;
        static_cast<float *>([bcf contents])[0] = -1.0F;
        {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:pso_ma];
          [enc setBuffer:bbase offset:0 atIndex:0];
          [enc setBuffer:bmv offset:0 atIndex:1];
          [enc setBuffer:bbf offset:0 atIndex:2];
          [enc setBuffer:btk offset:0 atIndex:3];
          [enc setBuffer:bcf offset:0 atIndex:4];
          [enc setBytes:&ma length:sizeof(ma) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
        }
        require(static_cast<const std::int32_t *>([btk contents])[0] == best_id,
                "S6-B fallback markov argmax mismatch rank=" + std::to_string(rank));
        require(std::abs(double(static_cast<const float *>([bcf contents])[0]) - ref_prob) <= 1.0e-5,
                "S6-B fallback markov prob mismatch rank=" + std::to_string(rank));
        std::cout << "[unit] S3-C/S6-B fused+fallback markov rank=" << rank
                  << " argmax=EXACT top1_prob=" << gpu_prob
                  << " ref=" << ref_prob << " bf16_cos=" << cos_bf << "\n";
      }
    }

    // (c) AdaptiveSpecController is_deepseek_v41_dspark policy unit checks
    {
      detail::SpecControllerConfig sc{};
      sc.mode = detail::SpecSearchMode::Auto;
      sc.max_draft_tokens = 5U;
      sc.max_slots = 1U;
      sc.hidden_size = 5120U;
      sc.num_layers = 40U;
      sc.num_experts = 384U;
      sc.experts_per_token = 6U;
      sc.warmup_rounds = 2U;
      sc.gpu_cores = 80U;
      sc.is_deepseek_v41_dspark = true;

      // Warmup: T=0 -> K=5, T=0.6 -> K=4; low acc drops to K=3, never K=0
      detail::AdaptiveSpecController ctrl_t0(sc);
      detail::SpecSlotQuery q0{.slot = 0U, .max_k = 5U, .context_tokens = 512U, .temperature = 0.0F};
      require(ctrl_t0.select_single_depth(q0).k == 5U, "DSV41 warmup T=0 should be K=5");
      ctrl_t0.observe_round(0U, 5U, 1U, true, 3.0, 38.0, 0.45, 6U);
      require(ctrl_t0.dsv41_verify_ema_ms(6U) > 37.0 && ctrl_t0.dsv41_verify_ema_ms(4U) < 35.0,
              "DSV41 verify EMA scaling sanity");
      require(ctrl_t0.select_single_depth(q0).k == 5U, "DSV41 warmup round 2 T=0 should be K=5");
      for (int r = 0; r < 12; ++r) {
        ctrl_t0.observe_round(0U, 5U, 1U, true, 3.0, 37.2, 0.45, 6U);
      }
      const auto d_low = ctrl_t0.select_single_depth(q0);
      require(d_low.k == 3U && !d_low.gated, "DSV41 low acceptance must drop to K=3, never K=0");

      detail::AdaptiveSpecController ctrl_t06(sc);
      detail::SpecSlotQuery q06{.slot = 0U, .max_k = 5U, .context_tokens = 512U, .temperature = 0.6F};
      require(ctrl_t06.select_single_depth(q06).k == 4U, "DSV41 warmup T=0.6 should be K=4");
      for (int r = 0; r < 15; ++r) {
        const auto dk = ctrl_t06.select_single_depth(q06).k;
        const double vms = (dk >= 5U) ? 37.2 : ((dk == 4U) ? 31.2 : 25.0);
        ctrl_t06.observe_round(0U, dk, dk, true, 3.0, vms, 0.45, dk + 1U);
      }
      require(ctrl_t06.select_single_depth(q06).k == 5U, "DSV41 high acceptance must hold/ramp to K=5");

      // +1 probe after 12 rounds below max_k when smooth_survival[chosen-1] >= 0.50
      detail::AdaptiveSpecController ctrl_pr(sc);
      ctrl_pr.observe_round(0U, 5U, 5U, true, 3.0, 37.2, 0.45, 6U);
      ctrl_pr.observe_round(0U, 4U, 3U, true, 3.0, 31.2, 0.45, 5U);
      for (int r = 0; r < 15; ++r) {
        const auto dec = ctrl_pr.select_single_depth(q06);
        ctrl_pr.observe_round(0U, dec.k, 3U, true, 3.0, 25.0, 0.45, dec.k + 1U);
        if (dec.probe) {
          require(dec.k >= 4U, "DSV41 probe must step +1");
          break;
        }
      }
      std::cout << "[unit] S3-C AdaptiveSpecController DSpark policy checks: PASS\n";
    }

    // (d) Tiny 4L AR vs MTP (DYNAMIC_K=0 and DYNAMIC_K=1) parity at T=0 and T=0.6 PositionCoupledV1
    {
      for (const char *dk_val : {"1", "0"}) {
        ::setenv("OMLX_M5_DISABLE_DSV41_DYNAMIC_K", dk_val, 1);
        DeepSeekV41Backend dbe(opts);
        const SamplingSpec sp0{.temperature = 0.0F, .top_p = 1.0F};
        const SamplingSpec sp06{.temperature = 0.6F, .top_p = 0.95F, .seed = 42ULL};
        const auto ar0 = dbe.bench_prefill_and_decode(prompt, 10, false, 4, sp0);
        const auto mtp0 = dbe.bench_prefill_and_decode(prompt, 10, true, 4, sp0);
        require(ar0.output_tokens.size() == 11U && mtp0.output_tokens.size() >= 11U, "S3-C Tiny T=0 size");
        for (std::size_t i = 0; i < 11U; ++i) {
          require(ar0.output_tokens[i] == mtp0.output_tokens[i],
                  std::string("S3-C Tiny T=0 mismatch dynk_off=") + dk_val + " idx=" + std::to_string(i));
        }
        const auto ar06 = dbe.bench_prefill_and_decode(prompt, 10, false, 4, sp06);
        const auto mtp06 = dbe.bench_prefill_and_decode(prompt, 10, true, 4, sp06);
        require(ar06.output_tokens.size() == 11U && mtp06.output_tokens.size() >= 11U, "S3-C Tiny T=0.6 size");
        for (std::size_t i = 0; i < 11U; ++i) {
          require(ar06.output_tokens[i] == mtp06.output_tokens[i],
                  std::string("S3-C Tiny T=0.6 mismatch dynk_off=") + dk_val + " idx=" + std::to_string(i));
        }
        ::unsetenv("OMLX_M5_DISABLE_DSV41_DYNAMIC_K");
      }
      std::cout << "[unit] S3-C Tiny 4L AR vs MTP (DYNAMIC_K=0/1, T=0 & T=0.6 PositionCoupledV1): EXACT MATCH\n";
    }
  }

  // 13f. S3-D WxA8 v2 vs v1 kernel parity (BM64 & BM16, t2/t2p5/t3) + Tiny 4L chunk=16 vs 64 & WXA8_V2 toggle
  {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    NSError *err = nil;
    NSString *wx_path = [NSString stringWithUTF8String:(kernel_dir / "omlx_m5_mivt_wxa8_nax.metallib").c_str()];
    id<MTLLibrary> wx_lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:wx_path] error:&err];
    require(wx_lib != nil, "S3-D failed to load mivt_wxa8_nax metallib");
    auto make_pso = [&](id<MTLDevice>, id<MTLLibrary> lib, const char *fn_name) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
      require(fn != nil, std::string("S3-D missing kernel: ") + fn_name);
      NSError *perr = nil;
      id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
      require(pso != nil, std::string("S3-D PSO failed: ") + fn_name);
      return pso;
    };
    struct S3dWxA8GemmParamsHost {
      std::uint32_t n, k, padded_k, mp, mid_mp, n_tiles_n, kt_groups;
      std::uint64_t expert_stride_u32;
      std::uint32_t osign_stride_bytes, w2_isign_stride_bytes, total_tiles, has_route_weights;
      float swiglu_limit;
    };
    constexpr std::uint32_t kN = 128U, kK = 128U, kE = 2U;
    constexpr std::uint32_t kNt = kN / 16U, kKt = kK / 64U;
    auto mk_buf = [&](const void *src, std::size_t nbytes) -> id<MTLBuffer> {
      id<MTLBuffer> b = [dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
      if (src) std::memcpy(b.contents, src, nbytes);
      else std::memset(b.contents, 0, nbytes);
      return b;
    };
    auto cosine_sim = [](const float *a, const float *b, std::size_t n) -> double {
      double dot = 0.0, na = 0.0, nb = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
      }
      return (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
    };
    std::mt19937 rng(20261220U);
    std::vector<std::int8_t> qa_v(64ULL * kK);
    std::vector<float> sa_v(kKt * 64ULL), xsum_v(64ULL), rw_v(64ULL);
    for (auto &v : qa_v) v = static_cast<std::int8_t>((int(rng() % 127U)) - 63);
    for (auto &v : sa_v) v = 0.01F + 0.05F * (float(rng() % 100U) / 100.0F);
    for (auto &v : xsum_v) v = 0.1F + 0.2F * (float(rng() % 100U) / 100.0F);
    for (auto &v : rw_v) v = 0.2F + 0.6F * (float(rng() % 100U) / 100.0F);
    std::vector<std::uint16_t> rs_v(kE * kN);
    for (auto &v : rs_v) v = f32_to_f16(0.05F + 0.1F * (float(rng() % 100U) / 100.0F));
    std::vector<std::uint8_t> os_v(kE * (kN / 8U)), is_v(kE * (kN / 8U));
    for (auto &v : os_v) v = static_cast<std::uint8_t>(rng() & 0xFFU);
    for (auto &v : is_v) v = static_cast<std::uint8_t>(rng() & 0xFFU);
    std::vector<std::uint32_t> te_v = {1U}; // expert 1, rb=0
    std::vector<std::uint32_t> ta_v(64U);
    for (std::uint32_t i = 0; i < 64U; ++i) ta_v[i] = (i * 7U + 3U) % 64U;

    id<MTLBuffer> b_qa = mk_buf(qa_v.data(), qa_v.size());
    id<MTLBuffer> b_sa = mk_buf(sa_v.data(), sa_v.size() * sizeof(float));
    id<MTLBuffer> b_xs = mk_buf(xsum_v.data(), xsum_v.size() * sizeof(float));
    id<MTLBuffer> b_rw = mk_buf(rw_v.data(), rw_v.size() * sizeof(float));
    id<MTLBuffer> b_rs = mk_buf(rs_v.data(), rs_v.size() * sizeof(std::uint16_t));
    id<MTLBuffer> b_os = mk_buf(os_v.data(), os_v.size());
    id<MTLBuffer> b_is = mk_buf(is_v.data(), is_v.size());
    id<MTLBuffer> b_te = mk_buf(te_v.data(), sizeof(std::uint32_t));
    id<MTLBuffer> b_ta = mk_buf(ta_v.data(), ta_v.size() * sizeof(std::uint32_t));

    struct FmtSpec { const char *name; std::uint32_t wg; };
    const FmtSpec fmts[3] = {{"t2", 4U}, {"t2p5", 5U}, {"t3", 6U}};
    for (const auto &fs : fmts) {
      const std::uint64_t stride = std::uint64_t(kNt) * kKt * fs.wg * 16ULL;
      std::vector<std::uint32_t> w1(kE * stride), w3(kE * stride), w2(kE * stride);
      for (auto &w : w1) w = rng();
      for (auto &w : w3) w = rng();
      for (auto &w : w2) w = rng();
      id<MTLBuffer> b_w1 = mk_buf(w1.data(), w1.size() * sizeof(std::uint32_t));
      id<MTLBuffer> b_w3 = mk_buf(w3.data(), w3.size() * sizeof(std::uint32_t));
      id<MTLBuffer> b_w2 = mk_buf(w2.data(), w2.size() * sizeof(std::uint32_t));
      for (std::uint32_t bm : {64U, 16U}) {
        const std::uint32_t vr_val = (bm == 64U) ? 59U : 12U;
        const std::string bm_s = (bm == 64U) ? "bm64" : "bm16";
        id<MTLBuffer> b_vr = mk_buf(&vr_val, sizeof(std::uint32_t));
        id<MTLBuffer> mqa1 = mk_buf(nullptr, 64ULL * kN), mqa2 = mk_buf(nullptr, 64ULL * kN);
        id<MTLBuffer> msa1 = mk_buf(nullptr, kKt * 64ULL * sizeof(float)), msa2 = mk_buf(nullptr, kKt * 64ULL * sizeof(float));
        id<MTLBuffer> mra1 = mk_buf(nullptr, kKt * 64ULL * sizeof(float)), mra2 = mk_buf(nullptr, kKt * 64ULL * sizeof(float));
        S3dWxA8GemmParamsHost gp{kN, kK, kK, 64U, 64U, kN / 64U, kKt, stride, kN / 8U, kN / 8U, 1U, 0U, 10.0F};
        auto run_gu = [&](const std::string &fn, id<MTLBuffer> mqa, id<MTLBuffer> msa, id<MTLBuffer> mra) {
          id<MTLComputePipelineState> pso = make_pso(dev, wx_lib, fn.c_str());
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:pso];
          [enc setBuffer:b_qa offset:0 atIndex:0];
          [enc setBuffer:b_sa offset:0 atIndex:1];
          [enc setBuffer:b_xs offset:0 atIndex:2];
          [enc setBuffer:b_w1 offset:0 atIndex:3];
          [enc setBuffer:b_rs offset:0 atIndex:4];
          [enc setBuffer:b_os offset:0 atIndex:5];
          [enc setBuffer:b_w3 offset:0 atIndex:6];
          [enc setBuffer:b_rs offset:0 atIndex:7];
          [enc setBuffer:b_os offset:0 atIndex:8];
          [enc setBuffer:b_is offset:0 atIndex:9];
          [enc setBuffer:b_te offset:0 atIndex:10];
          [enc setBuffer:b_vr offset:0 atIndex:11];
          [enc setBuffer:b_ta offset:0 atIndex:12];
          [enc setBuffer:mqa offset:0 atIndex:13];
          [enc setBuffer:msa offset:0 atIndex:14];
          [enc setBuffer:mra offset:0 atIndex:15];
          [enc setBytes:&gp length:sizeof(gp) atIndex:16];
          [enc dispatchThreadgroups:MTLSizeMake(kN / 64U, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(128U, 1U, 1U)];
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          require(cb.status == MTLCommandBufferStatusCompleted, "WxA8 GU failed: " + fn);
        };
        run_gu(std::string("omlx_m5_mivt_wxa8_nax_gate_up_swiglu_") + bm_s + "_" + fs.name, mqa1, msa1, mra1);
        run_gu(std::string("omlx_m5_mivt_wxa8_nax_v2_gate_up_swiglu_") + bm_s + "_" + fs.name, mqa2, msa2, mra2);
        const auto *p1 = static_cast<const std::int8_t *>(mqa1.contents);
        const auto *p2 = static_cast<const std::int8_t *>(mqa2.contents);
        int max_i8_diff = 0;
        for (std::uint32_t r = 0; r < vr_val; ++r) {
          for (std::uint32_t c = 0; c < kN; ++c) {
            max_i8_diff = std::max(max_i8_diff, std::abs(int(p1[r * kN + c]) - int(p2[r * kN + c])));
          }
        }
        require(max_i8_diff == 0, std::string("WxA8 v2 vs v1 GU mismatch ") + bm_s + "_" + fs.name + " diff=" + std::to_string(max_i8_diff));

        id<MTLBuffer> out1 = mk_buf(nullptr, 64ULL * kN * sizeof(float));
        id<MTLBuffer> out2 = mk_buf(nullptr, 64ULL * kN * sizeof(float));
        S3dWxA8GemmParamsHost dp{kN, kK, kK, 64U, 64U, kN / 64U, kKt, stride, kN / 8U, kN / 8U, 1U, 1U, 10.0F};
        auto run_dn = [&](const std::string &fn, id<MTLBuffer> outb) {
          id<MTLComputePipelineState> pso = make_pso(dev, wx_lib, fn.c_str());
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:pso];
          [enc setBuffer:mqa1 offset:0 atIndex:0];
          [enc setBuffer:msa1 offset:0 atIndex:1];
          [enc setBuffer:mra1 offset:0 atIndex:2];
          [enc setBuffer:b_rw offset:0 atIndex:3];
          [enc setBuffer:b_w2 offset:0 atIndex:4];
          [enc setBuffer:b_rs offset:0 atIndex:5];
          [enc setBuffer:b_os offset:0 atIndex:6];
          [enc setBuffer:b_te offset:0 atIndex:7];
          [enc setBuffer:b_vr offset:0 atIndex:8];
          [enc setBuffer:outb offset:0 atIndex:9];
          [enc setBytes:&dp length:sizeof(dp) atIndex:10];
          [enc dispatchThreadgroups:MTLSizeMake(kN / 64U, 1U, 1U) threadsPerThreadgroup:MTLSizeMake(128U, 1U, 1U)];
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          require(cb.status == MTLCommandBufferStatusCompleted, "WxA8 DN failed: " + fn);
        };
        run_dn(std::string("omlx_m5_mivt_wxa8_nax_down_scatter_") + bm_s + "_" + fs.name, out1);
        run_dn(std::string("omlx_m5_mivt_wxa8_nax_v2_down_scatter_") + bm_s + "_" + fs.name, out2);
        const auto *f1 = static_cast<const float *>(out1.contents);
        const auto *f2 = static_cast<const float *>(out2.contents);
        double max_f = 0.0;
        for (std::uint32_t r = 0; r < vr_val; ++r) {
          for (std::uint32_t c = 0; c < kN; ++c) {
            max_f = std::max(max_f, std::fabs(double(f1[r * kN + c]) - double(f2[r * kN + c])));
          }
        }
        const double cs = cosine_sim(f1, f2, std::size_t(vr_val) * kN);
        require(cs >= 0.999999 && max_f <= 1e-4,
                std::string("WxA8 v2 vs v1 DN mismatch ") + bm_s + "_" + fs.name + " cos=" + std::to_string(cs) + " max_f=" + std::to_string(max_f));
      }
    }
    std::cout << "[unit] S3-D WxA8 v2 vs v1 parity (bm64/bm16 x t2/t2p5/t3): 0-diff GU & cos>=0.999999 DN PASS\n";

    // Tiny 4L chunk=16 vs chunk=64 & WXA8_V2 toggle + no chunk*vocab logits invariant
    std::vector<std::int32_t> p96(96U);
    for (std::size_t i = 0; i < p96.size(); ++i) p96[i] = static_cast<std::int32_t>(1 + (i * 13U) % 50U);
    ::setenv("OMLX_M5_DISABLE_DSV41_WXA8_V3", "1", 1);
    ::setenv("OMLX_M5_DISABLE_DSV41_WXA8_V2", "1", 1);
    DeepSeekV41Backend dbe_v1(opts);
    const auto m_c16_v1 = dbe_v1.bench_prefill_and_decode(p96, 6, false, 16);
    const auto m_c64_v1 = dbe_v1.bench_prefill_and_decode(p96, 6, false, 64);
    ::unsetenv("OMLX_M5_DISABLE_DSV41_WXA8_V2");
    DeepSeekV41Backend dbe_v2(opts);
    const auto m_c64_v2 = dbe_v2.bench_prefill_and_decode(p96, 6, false, 64);
    ::unsetenv("OMLX_M5_DISABLE_DSV41_WXA8_V3");
    DeepSeekV41Backend dbe_v3(opts);
    const auto m_c64_v3 = dbe_v3.bench_prefill_and_decode(p96, 6, false, 64);
    const auto m_c96_v3 = dbe_v3.bench_prefill_and_decode(p96, 6, false, 96);
    require(m_c16_v1.output_tokens == m_c64_v1.output_tokens, "S3-D Tiny chunk=16 vs 64 token mismatch");
    require(m_c64_v1.output_tokens == m_c64_v2.output_tokens, "S3-D Tiny WXA8_V2=0 vs 1 token mismatch");
    require(m_c64_v2.output_tokens == m_c64_v3.output_tokens, "S6-E-1 Tiny WXA8_V3=0 vs 1 token mismatch");
    require(m_c64_v3.output_tokens == m_c96_v3.output_tokens, "S6-E-1 Tiny V3 chunk=64 vs 96 token mismatch");
    require(m_c16_v1.workspace_bytes == m_c64_v1.workspace_bytes &&
                m_c64_v2.workspace_bytes < 2048ULL * 129280ULL * sizeof(float),
            "S3-D workspace must not allocate chunk*vocab logits");
    std::cout << "[unit] S3-D/S6-E-1 Tiny 4L chunk=16/64/96 & WXA8 V1/V2/V3 exact token parity + logits invariant PASS\n";

    // S6-E-2a parity: OMLX_M5_DISABLE_DSV41_INDEXER_V2=0 vs 1 on Tiny 4L (prefill seq=96)
    {
      ::setenv("OMLX_M5_DISABLE_DSV41_INDEXER_V2", "1", 1);
      DeepSeekV41Backend dbe_iv1(opts);
      const auto m_iv1 = dbe_iv1.bench_prefill_and_decode(p96, 8, false, 96);
      ::unsetenv("OMLX_M5_DISABLE_DSV41_INDEXER_V2");
      DeepSeekV41Backend dbe_iv2(opts);
      const auto m_iv2 = dbe_iv2.bench_prefill_and_decode(p96, 8, false, 96);
      require(m_iv1.output_tokens == m_iv2.output_tokens,
              "S6-E-2a Tiny INDEXER_V2=0 vs 1 token mismatch");

      // Direct kernel-level parity checks for S6-E-2a kernels
      NSString *be_path = [NSString stringWithUTF8String:(kernel_dir / "omlx_m5_deepseek_v41_backend.metallib").c_str()];
      id<MTLLibrary> be_lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:be_path] error:&err];
      require(be_lib != nil, "S6-E-2a failed to load backend metallib");
      std::mt19937 rng2(2026);
      std::normal_distribution<float> nd2(0.0f, 0.5f);

      // (1) comp_pool_r2_par + tail vs serial comp_pool (odd start_pos carry!)
      {
        auto pso_cp_ref = make_pso(dev, be_lib, "dsv41_compressor_pool_f32");
        auto pso_cp_par = make_pso(dev, be_lib, "dsv41_compressor_pool_r2_par_f32");
        auto pso_cp_tail = make_pso(dev, be_lib, "dsv41_compressor_pool_r2_tail_f32");
        const std::uint32_t seq = 65U, hd = 64U, sp = 7U, nl = (sp + seq) / 2U - sp / 2U;
        struct CpP { std::uint32_t bsz, seq_len, head_dim, ratio, start_pos, new_latents; } cp{1U, seq, hd, 2U, sp, nl};
        id<MTLBuffer> b_kv = [dev newBufferWithLength:seq * hd * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sc = [dev newBufferWithLength:seq * hd * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_dm = [dev newBufferWithLength:hd * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_skr = [dev newBufferWithLength:2 * hd * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ssr = [dev newBufferWithLength:2 * hd * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_skg = [dev newBufferWithLength:2 * hd * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ssg = [dev newBufferWithLength:2 * hd * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lr = [dev newBufferWithLength:nl * hd * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lg = [dev newBufferWithLength:nl * hd * 4 options:MTLResourceStorageModeShared];
        for (std::size_t i = 0; i < seq * hd; ++i) {
          static_cast<float *>(b_kv.contents)[i] = nd2(rng2);
          static_cast<float *>(b_sc.contents)[i] = nd2(rng2);
        }
        for (std::size_t i = 0; i < 2 * hd; ++i) {
          const float a = nd2(rng2), b = nd2(rng2);
          static_cast<float *>(b_skr.contents)[i] = a; static_cast<float *>(b_skg.contents)[i] = a;
          static_cast<float *>(b_ssr.contents)[i] = b; static_cast<float *>(b_ssg.contents)[i] = b;
        }
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_cp_ref];
        [enc setBuffer:b_kv offset:0 atIndex:0]; [enc setBuffer:b_sc offset:0 atIndex:1];
        [enc setBuffer:b_dm offset:0 atIndex:2]; [enc setBuffer:b_skr offset:0 atIndex:3];
        [enc setBuffer:b_ssr offset:0 atIndex:4]; [enc setBuffer:b_lr offset:0 atIndex:5];
        [enc setBytes:&cp length:sizeof(cp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:pso_cp_par];
        [enc setBuffer:b_kv offset:0 atIndex:0]; [enc setBuffer:b_sc offset:0 atIndex:1];
        [enc setBuffer:b_skg offset:0 atIndex:2]; [enc setBuffer:b_ssg offset:0 atIndex:3];
        [enc setBuffer:b_lg offset:0 atIndex:4]; [enc setBytes:&cp length:sizeof(cp) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(hd, nl, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:pso_cp_tail];
        [enc setBuffer:b_kv offset:0 atIndex:0]; [enc setBuffer:b_sc offset:0 atIndex:1];
        [enc setBuffer:b_skg offset:0 atIndex:2]; [enc setBuffer:b_ssg offset:0 atIndex:3];
        [enc setBytes:&cp length:sizeof(cp) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(hd, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        require(cb.error == nil, "S6-E-2a comp_pool_r2_par GPU error");
        for (std::size_t i = 0; i < nl * hd; ++i) {
          require(std::fabs(static_cast<float *>(b_lr.contents)[i] - static_cast<float *>(b_lg.contents)[i]) <= 1e-6f,
                  "S6-E-2a comp_pool_r2_par latent mismatch");
        }
        for (std::size_t i = 0; i < 2 * hd; ++i) {
          require(static_cast<float *>(b_skr.contents)[i] == static_cast<float *>(b_skg.contents)[i] &&
                      static_cast<float *>(b_ssr.contents)[i] == static_cast<float *>(b_ssg.contents)[i],
                  "S6-E-2a comp_pool_r2_tail state mismatch");
        }
      }

      // (2) rope_interleaved_prefill vs rope_interleaved_pos (bit-exact!)
      {
        auto pso_rp_ref = make_pso(dev, be_lib, "dsv41_rope_interleaved_pos_f32");
        auto pso_rp_pf = make_pso(dev, be_lib, "dsv41_rope_interleaved_prefill_f32");
        const std::uint32_t seq = 32U, heads = 16U, hd = 64U, rd = 32U;
        const std::size_t n = seq * heads * hd;
        struct RpP { std::uint32_t bsz, seq_len, heads, stride, rope_dim, inverse, start_pos, use_pos_buf; } rp{1U, seq, heads, hd, rd, 0U, 123U, 0U};
        id<MTLBuffer> b_r = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_g = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_f = [dev newBufferWithLength:(rd / 2U) * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pos = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        for (std::size_t i = 0; i < n; ++i) {
          const float v = nd2(rng2);
          static_cast<float *>(b_r.contents)[i] = v; static_cast<float *>(b_g.contents)[i] = v;
        }
        for (std::uint32_t i = 0; i < rd / 2U; ++i) static_cast<float *>(b_f.contents)[i] = std::pow(10000.0f, -float(i) / (rd / 2.0f));
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_rp_ref];
        [enc setBuffer:b_r offset:0 atIndex:0]; [enc setBuffer:b_f offset:0 atIndex:1];
        [enc setBuffer:b_pos offset:0 atIndex:2]; [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(seq * heads * (rd / 2U), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:pso_rp_pf];
        [enc setBuffer:b_g offset:0 atIndex:0]; [enc setBuffer:b_f offset:0 atIndex:1];
        [enc setBytes:&rp length:sizeof(rp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(seq * (rd / 2U), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        require(cb.error == nil, "S6-E-2a rope_prefill GPU error");
        require(std::memcmp(b_r.contents, b_g.contents, n * 4) == 0, "S6-E-2a rope_prefill not bit-exact");
      }

      // (3) fp4_act_quant_e8m0_coal_bf16 vs dual_f32_f16 (cast bf16 matches)
      {
        auto pso_q_ref = make_pso(dev, be_lib, "dsv41_fp4_act_quant_e8m0_dual_f32_f16");
        auto pso_q_bf = make_pso(dev, be_lib, "dsv41_fp4_act_quant_e8m0_coal_bf16");
        const std::uint32_t elems = 4096U, groups = elems / 32U;
        id<MTLBuffer> b_src = [dev newBufferWithLength:elems * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_f32 = [dev newBufferWithLength:elems * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_f16 = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_bf = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
        for (std::uint32_t i = 0; i < elems; ++i) {
          const float v = nd2(rng2);
          static_cast<float *>(b_src.contents)[i] = v; static_cast<float *>(b_f32.contents)[i] = v;
        }
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_q_ref];
        [enc setBuffer:b_f32 offset:0 atIndex:0]; [enc setBuffer:b_f16 offset:0 atIndex:1]; [enc setBytes:&groups length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:pso_q_bf];
        [enc setBuffer:b_src offset:0 atIndex:0]; [enc setBuffer:b_bf offset:0 atIndex:1]; [enc setBytes:&groups length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(groups * 4U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        require(cb.error == nil, "S6-E-2a fp4_act_coal_bf16 GPU error");
        for (std::uint32_t i = 0; i < elems; ++i) {
          const float ref_v = static_cast<const float *>(b_f32.contents)[i];
          const std::uint16_t bf_u = static_cast<const std::uint16_t *>(b_bf.contents)[i];
          const std::uint32_t f_u = static_cast<std::uint32_t>(bf_u) << 16U;
          float bf_v = 0.0f; std::memcpy(&bf_v, &f_u, 4);
          require(std::fabs(ref_v - bf_v) <= std::max(1e-6f, std::fabs(ref_v) * 0.01f),
                  "S6-E-2a fp4_act_coal_bf16 value mismatch");
        }
      }

      // (4) r2048 cand_blocks & topk vs r256 with adversarial ties / +/-0 / -inf / ULP ties
      {
        auto pso_cb256 = make_pso(dev, be_lib, "dsv41_indexer_cand_blocks_r256_f32");
        auto pso_cb2048 = make_pso(dev, be_lib, "dsv41_indexer_cand_blocks_r2048_f32");
        auto pso_tk256 = make_pso(dev, be_lib, "dsv41_indexer_topk_r256_f32");
        auto pso_tk2048 = make_pso(dev, be_lib, "dsv41_indexer_topk_r2048_f32");
        const std::uint32_t rows = 8U, cols = 4096U, topk = 512U;
        struct TkP { std::uint32_t rows, total_c, score_cols, topk, ratio, start_pos, seq_len, use_cand_mask, cand_stride, use_compact_cands, topk_blocks, block_size; }
          tp{rows, cols, cols, topk, 1U, cols, rows, 0U, cols, 0U, 128U, 8U};
        struct CbP { std::uint32_t bsz, seq_len, total_c, ratio, start_pos, topk_blocks, block_size, cand_stride; }
          cp{1U, rows, cols, 1U, cols, 128U, 8U, cols};
        id<MTLBuffer> bs = [dev newBufferWithLength:rows * cols * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdm = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tr = [dev newBufferWithLength:rows * topk * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tg = [dev newBufferWithLength:rows * topk * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cr = [dev newBufferWithLength:rows * 128 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_cg = [dev newBufferWithLength:rows * 128 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ccr = [dev newBufferWithLength:rows * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ccg = [dev newBufferWithLength:rows * 4 options:MTLResourceStorageModeShared];
        auto *sp_f = static_cast<float *>(bs.contents);
        for (std::uint32_t r = 0; r < rows; ++r) {
          for (std::uint32_t c = 0; c < cols; ++c) {
            float v = 0.0f;
            if (r == 0) v = nd2(rng2);
            else if (r == 1) v = 1.0f;
            else if (r == 2) v = (c & 1U) ? 0.0f : -0.0f;
            else if (r == 3) v = (c % 3U == 0U) ? -INFINITY : ((c % 5U == 0U) ? 1.5f : 1.49999f);
            else if (r == 4) v = (c < 40U) ? 2.0f : -INFINITY;
            else if (r == 5) v = 1.0f + float(c & 7U) * 1e-7f;
            else v = -std::fabs(nd2(rng2));
            sp_f[r * cols + c] = v;
          }
        }
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_tk256];
        [enc setBuffer:bs offset:0 atIndex:0]; [enc setBuffer:bdm offset:0 atIndex:1];
        [enc setBuffer:bdm offset:0 atIndex:2]; [enc setBuffer:bdm offset:0 atIndex:3];
        [enc setBuffer:b_tr offset:0 atIndex:4]; [enc setBytes:&tp length:sizeof(tp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:pso_tk2048];
        [enc setBuffer:bs offset:0 atIndex:0]; [enc setBuffer:bdm offset:0 atIndex:1];
        [enc setBuffer:bdm offset:0 atIndex:2]; [enc setBuffer:b_tg offset:0 atIndex:3];
        [enc setBytes:&tp length:sizeof(tp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:pso_cb256];
        [enc setBuffer:bs offset:0 atIndex:0]; [enc setBuffer:b_cr offset:0 atIndex:1];
        [enc setBuffer:b_ccr offset:0 atIndex:2]; [enc setBytes:&cp length:sizeof(cp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:pso_cb2048];
        [enc setBuffer:bs offset:0 atIndex:0]; [enc setBuffer:b_cg offset:0 atIndex:1];
        [enc setBuffer:b_ccg offset:0 atIndex:2]; [enc setBytes:&cp length:sizeof(cp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        require(cb.error == nil, "S6-E-2a r2048 GPU error");
        for (std::uint32_t r = 0; r < rows; ++r) {
          std::vector<int> sr(static_cast<const int *>(b_tr.contents) + r * topk,
                              static_cast<const int *>(b_tr.contents) + (r + 1) * topk);
          std::vector<int> sg(static_cast<const int *>(b_tg.contents) + r * topk,
                              static_cast<const int *>(b_tg.contents) + (r + 1) * topk);
          std::sort(sr.begin(), sr.end());
          std::sort(sg.begin(), sg.end());
          require(sr == sg, "S6-E-2a topk_r2048 tie-stress mismatch row=" + std::to_string(r));
          const std::uint32_t cnr = static_cast<const std::uint32_t *>(b_ccr.contents)[r];
          const std::uint32_t cng = static_cast<const std::uint32_t *>(b_ccg.contents)[r];
          require(cnr == cng, "S6-E-2a cand_r2048 count mismatch row=" + std::to_string(r));
          std::vector<std::uint32_t> cr(static_cast<const std::uint32_t *>(b_cr.contents) + r * 128U,
                                        static_cast<const std::uint32_t *>(b_cr.contents) + r * 128U + cnr);
          std::vector<std::uint32_t> cg(static_cast<const std::uint32_t *>(b_cg.contents) + r * 128U,
                                        static_cast<const std::uint32_t *>(b_cg.contents) + r * 128U + cng);
          std::sort(cr.begin(), cr.end());
          std::sort(cg.begin(), cg.end());
          require(cr == cg, "S6-E-2a cand_r2048 set mismatch row=" + std::to_string(r));
        }
      }

      std::cout << "[unit] S6-E-2a Tiny 4L INDEXER_V2=0 vs 1 + comp_pool_r2_par + rope_prefill + fp4_coal_bf16 + r2048 tie-stress PASS\n";
    }

    // S6-E-2b parity: compile-time specialized 0-spill CSA2 Prefill V2 (BF16 & FP4)
    {
      ::setenv("OMLX_M5_DISABLE_DSV41_CSA2_PREFILL_V2", "1", 1);
      DeepSeekV41Backend dbe_cv1(opts);
      const auto m_cv1 = dbe_cv1.bench_prefill_and_decode(p96, 8, false, 96);
      ::unsetenv("OMLX_M5_DISABLE_DSV41_CSA2_PREFILL_V2");
      DeepSeekV41Backend dbe_cv2(opts);
      const auto m_cv2 = dbe_cv2.bench_prefill_and_decode(p96, 8, false, 96);
      require(m_cv1.output_tokens == m_cv2.output_tokens,
              "S6-E-2b Tiny CSA2_PREFILL_V2=0 vs 1 token mismatch");

      NSString *be_path = [NSString stringWithUTF8String:(kernel_dir / "omlx_m5_deepseek_v41_backend.metallib").c_str()];
      id<MTLLibrary> be_lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:be_path] error:&err];
      require(be_lib != nil, "S6-E-2b failed to load backend metallib");
      auto pso_k16 = make_pso(dev, be_lib, "dsv41_csa2_nax_prefill_k16_f32");
      auto pso_v2_bf16 = make_pso(dev, be_lib, "dsv41_csa2_nax_prefill_v2_bf16_f32");
      auto pso_v2_fp4 = make_pso(dev, be_lib, "dsv41_csa2_nax_prefill_v2_fp4_f32");

      struct Csa2P {
        std::uint32_t bsz, seq_len, heads, head_dim, rope_dim, win_size, start_pos;
        std::uint32_t comp_k, max_compress_len, is_fp4, record_bytes, disable_sink, inverse_rope;
        float softmax_scale;
        std::uint32_t win_floor_pos;
      };
      const std::uint32_t seq = 24U, heads = 64U, hd = 512U, rd = 64U, win = 16U, comp_k = 20U, max_c = 64U, rec_b = 288U;
      std::mt19937 rng3(42);
      std::normal_distribution<float> nd3(0.0f, 0.3f);
      id<MTLBuffer> b_q = [dev newBufferWithLength:seq * heads * hd * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b_wc = [dev newBufferWithLength:win * hd * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b_kc = [dev newBufferWithLength:seq * hd * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b_cc_bf = [dev newBufferWithLength:max_c * hd * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b_cc_fp = [dev newBufferWithLength:max_c * rec_b options:MTLResourceStorageModeShared];
      id<MTLBuffer> b_sk = [dev newBufferWithLength:heads * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b_fq = [dev newBufferWithLength:(rd / 2) * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b_tk = [dev newBufferWithLength:seq * comp_k * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b_ref = [dev newBufferWithLength:seq * heads * hd * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b_got = [dev newBufferWithLength:seq * heads * hd * 4 options:MTLResourceStorageModeShared];
      for (std::size_t i = 0; i < seq * heads * hd; ++i) static_cast<float *>(b_q.contents)[i] = nd3(rng3);
      for (std::size_t i = 0; i < win * hd; ++i) static_cast<float *>(b_wc.contents)[i] = nd3(rng3);
      for (std::size_t i = 0; i < seq * hd; ++i) static_cast<float *>(b_kc.contents)[i] = nd3(rng3);
      for (std::size_t i = 0; i < max_c * hd; ++i) {
        float x = nd3(rng3);
        std::uint32_t u; std::memcpy(&u, &x, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        static_cast<std::uint16_t *>(b_cc_bf.contents)[i] = static_cast<std::uint16_t>(u >> 16);
      }
      {
        auto *p = static_cast<std::uint8_t *>(b_cc_fp.contents);
        for (std::uint32_t r = 0; r < max_c; ++r) {
          auto *row = p + std::size_t(r) * rec_b;
          for (std::uint32_t i = 0; i < 256; ++i) row[i] = static_cast<std::uint8_t>(rng3() & 0xFFu);
          for (std::uint32_t i = 0; i < 32; ++i) row[256 + i] = static_cast<std::uint8_t>(0x38u + (rng3() & 3u));
        }
      }
      for (std::uint32_t i = 0; i < heads; ++i) static_cast<float *>(b_sk.contents)[i] = nd3(rng3) * 0.1f;
      for (std::uint32_t i = 0; i < rd / 2; ++i) static_cast<float *>(b_fq.contents)[i] = std::pow(10000.0f, -float(i) / float(rd / 2));
      for (std::uint32_t s = 0; s < seq; ++s) {
        for (std::uint32_t j = 0; j < comp_k; ++j) {
          static_cast<int *>(b_tk.contents)[s * comp_k + j] = (j >= comp_k - 3u && (s & 1u)) ? -1 : int((s * 3u + j * 5u) % max_c);
        }
      }
      if ([dev supportsFamily:MTLGPUFamilyApple10]) {
      for (std::uint32_t is_fp4 : {0U, 1U}) {
        for (std::uint32_t inv_rope : {0U, 1U}) {
          for (std::uint32_t dis_sink : {0U, 1U}) {
            const std::uint32_t sp = 10U;
            const std::uint32_t w_floor = (inv_rope != 0U) ? 14U : 0U;
            Csa2P cp{1U, seq, heads, hd, rd, win, sp, comp_k, max_c, is_fp4, rec_b, dis_sink, inv_rope,
                     1.0f / std::sqrt(float(hd)), w_floor};
            id<MTLBuffer> cc = (is_fp4 != 0U) ? b_cc_fp : b_cc_bf;
            std::memset(b_ref.contents, 0, seq * heads * hd * 4);
            std::memset(b_got.contents, 0, seq * heads * hd * 4);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            {
              id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
              [e setComputePipelineState:pso_k16];
              [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_wc offset:0 atIndex:1]; [e setBuffer:cc offset:0 atIndex:2];
              [e setBuffer:b_sk offset:0 atIndex:3]; [e setBuffer:b_tk offset:0 atIndex:4]; [e setBuffer:b_fq offset:0 atIndex:5];
              [e setBuffer:b_ref offset:0 atIndex:6]; [e setBytes:&cp length:sizeof(cp) atIndex:7]; [e setBuffer:b_kc offset:0 atIndex:8];
              [e dispatchThreadgroups:MTLSizeMake(heads >> 4U, seq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              [e endEncoding];
            }
            {
              id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
              [e setComputePipelineState:(is_fp4 != 0U) ? pso_v2_fp4 : pso_v2_bf16];
              [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_wc offset:0 atIndex:1]; [e setBuffer:cc offset:0 atIndex:2];
              [e setBuffer:b_sk offset:0 atIndex:3]; [e setBuffer:b_tk offset:0 atIndex:4]; [e setBuffer:b_fq offset:0 atIndex:5];
              [e setBuffer:b_got offset:0 atIndex:6]; [e setBytes:&cp length:sizeof(cp) atIndex:7]; [e setBuffer:b_kc offset:0 atIndex:8];
              [e dispatchThreadgroups:MTLSizeMake((is_fp4 != 0U) ? (heads >> 5U) : (heads >> 4U), seq, 1)
                  threadsPerThreadgroup:MTLSizeMake((is_fp4 != 0U) ? 512 : 256, 1, 1)];
              [e endEncoding];
            }
            [cb commit]; [cb waitUntilCompleted];
            require(cb.error == nil, "S6-E-2b CSA2 V2 GPU error");
            double dot = 0.0, na = 0.0, nb = 0.0;
            float mx = 0.0f;
            const auto *rp = static_cast<const float *>(b_ref.contents);
            const auto *gp = static_cast<const float *>(b_got.contents);
            for (std::size_t i = 0; i < seq * heads * hd; ++i) {
              double rv = rp[i], gv = gp[i];
              dot += rv * gv; na += rv * rv; nb += gv * gv;
              mx = std::max(mx, float(std::fabs(rv - gv)));
            }
            const double cs = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
            const double min_cs = 0.9999999;
            const float max_err = 2.0e-3f;
            require(cs >= min_cs && mx <= max_err,
                    "S6-E-2b CSA2 V2 parity fail is_fp4=" + std::to_string(is_fp4) +
                        " inv=" + std::to_string(inv_rope) + " sink=" + std::to_string(dis_sink) +
                        " cos=" + std::to_string(cs) + " max_abs=" + std::to_string(mx));
          }
        }
      }
      }
      std::cout << "[unit] S6-E-2b Tiny 4L CSA2_PREFILL_V2=0 vs 1 + BF16/FP4 direct kernel parity (rope/sink/floor/-1) PASS\n";
    }

    // S3-D-3 parity: dsv41_hc_mix_proj_prefill_f32 & dsv41_direct_linear_prefill_f32
    {
      NSString *be_path = [NSString stringWithUTF8String:(kernel_dir / "omlx_m5_deepseek_v41_backend.metallib").c_str()];
      id<MTLLibrary> be_lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:be_path] error:&err];
      require(be_lib != nil, "S3-D-3 failed to load backend metallib");
      auto pso_hc_ref = make_pso(dev, be_lib, "dsv41_hc_mix_proj_splitk_f32");
      auto pso_hc_pf = make_pso(dev, be_lib, "dsv41_hc_mix_proj_prefill_f32");
      auto pso_dl_ref = make_pso(dev, be_lib, "dsv41_direct_linear_f32");
      auto pso_dl_pf = make_pso(dev, be_lib, "dsv41_direct_linear_prefill_f32");

      struct HcP { std::uint32_t rows, mix_hc, hc_dim; float eps; };
      for (std::uint32_t mix_hc : {24U, 8U}) {
        constexpr std::uint32_t R = 53U, D = 256U;
        std::vector<float> hv(R * D), wv(mix_hc * D);
        for (auto &v : hv) v = 0.01F * float((int(rng() % 200U)) - 100);
        for (auto &v : wv) v = 0.01F * float((int(rng() % 200U)) - 100);
        id<MTLBuffer> bh = mk_buf(hv.data(), hv.size() * 4);
        id<MTLBuffer> bw = mk_buf(wv.data(), wv.size() * 4);
        id<MTLBuffer> bo1 = mk_buf(nullptr, R * mix_hc * 4ULL * 8ULL);
        id<MTLBuffer> bo2 = mk_buf(nullptr, R * mix_hc * 4ULL * 8ULL);
        HcP hp{R, mix_hc, D, 1e-6F};
        {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:pso_hc_ref];
          [enc setBuffer:bh offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
          [enc setBuffer:bo1 offset:0 atIndex:2]; [enc setBytes:&hp length:sizeof(hp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(mix_hc, R, 4) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
          require(cb.status == MTLCommandBufferStatusCompleted, "hc_mix_proj_splitk failed");
        }
        {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:pso_hc_pf];
          [enc setBuffer:bh offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
          [enc setBuffer:bo2 offset:0 atIndex:2]; [enc setBytes:&hp length:sizeof(hp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(R, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
          require(cb.status == MTLCommandBufferStatusCompleted, "hc_mix_proj_prefill failed");
        }
        const auto *f1 = static_cast<const float *>(bo1.contents);
        const auto *f2 = static_cast<const float *>(bo2.contents);
        const std::size_t n_el = std::size_t(R) * mix_hc * 8U;
        double max_d = 0.0;
        for (std::size_t i = 0; i < n_el; ++i) max_d = std::max(max_d, std::fabs(double(f1[i]) - double(f2[i])));
        const double cs = cosine_sim(f1, f2, n_el);
        require(cs >= 0.999999 && max_d <= 1e-4, "hc_mix_proj_prefill parity fail mix=" + std::to_string(mix_hc) + " max_d=" + std::to_string(max_d));
      }

      struct DlP { std::uint32_t rows, n, k, is_f32; float scale; };
      for (std::uint32_t is_f32 : {1U, 0U}) {
        constexpr std::uint32_t R = 53U, N = 38U, K = 256U;
        std::vector<float> xv(R * K);
        for (auto &v : xv) v = 0.01F * float((int(rng() % 200U)) - 100);
        id<MTLBuffer> bx = mk_buf(xv.data(), xv.size() * 4);
        id<MTLBuffer> bw = nil;
        if (is_f32) {
          std::vector<float> wv(N * K);
          for (auto &v : wv) v = 0.01F * float((int(rng() % 200U)) - 100);
          bw = mk_buf(wv.data(), wv.size() * 4);
        } else {
          std::vector<std::uint16_t> wv(N * K);
          for (auto &v : wv) v = f32_to_bf16(0.01F * float((int(rng() % 200U)) - 100));
          bw = mk_buf(wv.data(), wv.size() * 2);
        }
        id<MTLBuffer> bo1 = mk_buf(nullptr, R * N * 4ULL);
        id<MTLBuffer> bo2 = mk_buf(nullptr, R * N * 4ULL);
        DlP dp{R, N, K, is_f32, 0.75F};
        {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:pso_dl_ref];
          [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
          [enc setBuffer:bo1 offset:0 atIndex:2]; [enc setBytes:&dp length:sizeof(dp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((N + 3U) / 4U, R, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
          require(cb.status == MTLCommandBufferStatusCompleted, "direct_linear_ref failed");
        }
        {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:pso_dl_pf];
          [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
          [enc setBuffer:bo2 offset:0 atIndex:2]; [enc setBytes:&dp length:sizeof(dp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((N + 7U) / 8U, (R + 7U) / 8U, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
          require(cb.status == MTLCommandBufferStatusCompleted, "direct_linear_prefill failed");
        }
        const auto *f1 = static_cast<const float *>(bo1.contents);
        const auto *f2 = static_cast<const float *>(bo2.contents);
        const std::size_t n_el = std::size_t(R) * N;
        double max_d = 0.0;
        for (std::size_t i = 0; i < n_el; ++i) max_d = std::max(max_d, std::fabs(double(f1[i]) - double(f2[i])));
        const double cs = cosine_sim(f1, f2, n_el);
        require(cs >= 0.999999 && max_d <= 1e-4, "direct_linear_prefill parity fail is_f32=" + std::to_string(is_f32) + " max_d=" + std::to_string(max_d));
      }
      std::cout << "[unit] S3-D-3 hc_mix_proj_prefill & direct_linear_prefill parity (mix=24/8, f32/bf16): PASS\n";
    }
  }

  // 15. Stage S3-E GPU parity tests: Radix-256 compact cand/topk, FP16 NAX Indexer,
  //     and verify_bucketize_split + v4_r1 vs unified ver8_v4.
  {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    require(dev != nil, "S3-E Metal device unavailable");
    id<MTLCommandQueue> q = [dev newCommandQueue];
    NSError *err = nil;
    auto load_lib = [&](const char *name) -> id<MTLLibrary> {
      const std::string p = (kernel_dir / name).string();
      id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]] error:&err];
      require(lib != nil, std::string("S3-E failed to load metallib: ") + p);
      return lib;
    };
    id<MTLLibrary> be_lib = load_lib("omlx_m5_deepseek_v41_backend.metallib");
    id<MTLLibrary> ver_lib = load_lib("omlx_m5_mivt_verify_nax.metallib");
    auto make_pso = [&](id<MTLLibrary> lib, const char *fn_name) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
      require(fn != nil, std::string("S3-E missing kernel: ") + fn_name);
      id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
      require(pso != nil, std::string("S3-E PSO failed: ") + fn_name);
      return pso;
    };
    auto mk_buf = [&](const void *src, std::size_t nbytes) -> id<MTLBuffer> {
      id<MTLBuffer> b = [dev newBufferWithLength:std::max<std::size_t>(16U, nbytes)
                                         options:MTLResourceStorageModeShared];
      if (src) std::memcpy(b.contents, src, nbytes);
      else std::memset(b.contents, 0, nbytes);
      return b;
    };
    auto cosine_sim = [](const float *a, const float *b, std::size_t n) -> double {
      double dot = 0.0, na = 0.0, nb = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
      }
      return (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
    };
    struct IdxScoreP { std::uint32_t bsz, seq_len, total_c, inh, ihd, start_pos, ratio, max_compress_len, full_c_stride; };
    struct IdxScoreNaxP {
      std::uint32_t bsz, seq_len, total_c, score_cols, inh, ihd, start_pos, ratio;
      std::uint32_t max_compress_len, use_cand_ids, topk_blocks, block_size;
    };
    struct IdxCandP { std::uint32_t bsz, seq_len, total_c, ratio, start_pos, topk_blocks, block_size, cand_stride; };
    struct IdxTopkP {
      std::uint32_t rows, total_c, score_cols, topk, ratio, start_pos, seq_len;
      std::uint32_t use_cand_mask, cand_stride, use_compact_cands, topk_blocks, block_size;
    };

    // 15a. Radix-256 cand_blocks + topk bit-exact parity (ties, -0/+0, negatives, small/large cases)
    {
      id<MTLComputePipelineState> p_cand_ref = make_pso(be_lib, "dsv41_indexer_cand_blocks_f32");
      id<MTLComputePipelineState> p_cand_r256 = make_pso(be_lib, "dsv41_indexer_cand_blocks_r256_f32");
      id<MTLComputePipelineState> p_tk_ref = make_pso(be_lib, "dsv41_indexer_topk_f32");
      id<MTLComputePipelineState> p_tk_r256 = make_pso(be_lib, "dsv41_indexer_topk_r256_f32");

      constexpr std::uint32_t kRows = 6U, kTotalC = 600U, kBlkSz = 8U, kTopkBlks = 16U, kTopk = 32U;
      constexpr std::uint32_t kStartPos = 594U; // clen in [595..600] <= kTotalC for ratio=1
      std::vector<float> scores(kRows * kTotalC, 0.0F);
      std::mt19937 rng(123456U);
      for (std::uint32_t r = 0; r < kRows; ++r) {
        float *row = scores.data() + r * kTotalC;
        for (std::uint32_t c = 0; c < kTotalC; ++c) {
          if (r == 0U) row[c] = (c % 5U == 0U) ? -0.0F : ((c % 5U == 1U) ? 0.0F : (c % 3U == 0U ? 1.5F : -2.5F));
          else if (r == 1U) row[c] = -10.0F + float(int(rng() % 7U)) * 0.5F;
          else if (r == 2U) row[c] = (c % 4U == 0U) ? -INFINITY : (float(int(rng() % 200U) - 100) * 0.1F);
          else if (r == 3U) row[c] = (c < 10U) ? 0.0F : -INFINITY;
          else if (r == 4U) row[c] = float(int(rng() % 1000U) - 500) * 0.01F;
          else row[c] = (c == 17U || c == 99U || c == 400U) ? 3.0F : 3.0F;
        }
      }
      id<MTLBuffer> b_sc = mk_buf(scores.data(), scores.size() * 4ULL);
      id<MTLBuffer> b_mask = mk_buf(nullptr, kRows * kTotalC);
      id<MTLBuffer> b_cids = mk_buf(nullptr, kRows * kTopkBlks * 4ULL);
      id<MTLBuffer> b_ccnt = mk_buf(nullptr, kRows * 4ULL);
      id<MTLBuffer> b_tk_ref = mk_buf(nullptr, kRows * kTopk * 4ULL);
      id<MTLBuffer> b_tk_r256_d = mk_buf(nullptr, kRows * kTopk * 4ULL);
      id<MTLBuffer> b_tk_r256_c = mk_buf(nullptr, kRows * kTopk * 4ULL);
      id<MTLBuffer> b_comp_sc = mk_buf(nullptr, kRows * kTopkBlks * kBlkSz * 4ULL);
      id<MTLBuffer> b_dummy = mk_buf(nullptr, 64ULL);

      IdxCandP cp{1U, kRows, kTotalC, 1U, kStartPos, kTopkBlks, kBlkSz, kTotalC};
      auto run_one = [&](auto fn) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        fn(enc);
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        require(cb.status == MTLCommandBufferStatusCompleted, "S3-E radix256 dispatch failed");
      };
      run_one([&](id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_cand_ref];
        [enc setBuffer:b_sc offset:0 atIndex:0]; [enc setBuffer:b_mask offset:0 atIndex:1];
        [enc setBytes:&cp length:sizeof(cp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(kRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });
      run_one([&](id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_cand_r256];
        [enc setBuffer:b_sc offset:0 atIndex:0]; [enc setBuffer:b_cids offset:0 atIndex:1];
        [enc setBuffer:b_ccnt offset:0 atIndex:2]; [enc setBytes:&cp length:sizeof(cp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(kRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });

      const auto *m_ptr = static_cast<const std::uint8_t *>(b_mask.contents);
      const auto *id_ptr = static_cast<const std::uint32_t *>(b_cids.contents);
      const auto *cn_ptr = static_cast<const std::uint32_t *>(b_ccnt.contents);
      auto *cs_ptr = static_cast<float *>(b_comp_sc.contents);
      for (std::uint32_t r = 0; r < kRows; ++r) {
        std::vector<std::uint32_t> ref_blks;
        if (r == 3U) {
          // Row 3 has only 3 finite blocks (0, 1, last_blk=74) < kTopkBlks=16.
          // Old cand_blocks_f32 returns 0 due to NaN threshold; r256 returns exact {0, 1, 74}.
          ref_blks = {0U, 1U, (kStartPos + r) / kBlkSz};
          require(cn_ptr[r] == ref_blks.size(), "cand_blocks_r256 sparse count mismatch row=3");
        } else {
          for (std::uint32_t blk = 0; blk * kBlkSz < kTotalC; ++blk) {
            if (m_ptr[r * kTotalC + blk * kBlkSz] != 0U) ref_blks.push_back(blk);
          }
          require(cn_ptr[r] == ref_blks.size(), "cand_blocks_r256 count mismatch row=" + std::to_string(r) +
                  " got=" + std::to_string(cn_ptr[r]) + " ref=" + std::to_string(ref_blks.size()));
        }
        for (std::size_t i = 0; i < ref_blks.size(); ++i) {
          require(id_ptr[r * kTopkBlks + i] == ref_blks[i], "cand_blocks_r256 id mismatch row=" + std::to_string(r));
          for (std::uint32_t j = 0; j < kBlkSz; ++j) {
            const std::uint32_t pos = ref_blks[i] * kBlkSz + j;
            const std::uint32_t clen_r = kStartPos + r + 1U;
            cs_ptr[r * (kTopkBlks * kBlkSz) + i * kBlkSz + j] = (pos < clen_r && pos < kTotalC) ? scores[r * kTotalC + pos] : -INFINITY;
          }
        }
      }

      IdxTopkP tp_ref{kRows, kTotalC, kTotalC, kTopk, 1U, kStartPos, kRows, 1U, kTotalC, 0U, kTopkBlks, kBlkSz};
      IdxTopkP tp_comp{kRows, kTotalC, kTopkBlks * kBlkSz, kTopk, 1U, kStartPos, kRows, 0U, kTotalC, 1U, kTopkBlks, kBlkSz};
      run_one([&](id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_tk_ref];
        [enc setBuffer:b_sc offset:0 atIndex:0]; [enc setBuffer:b_mask offset:0 atIndex:1];
        [enc setBuffer:b_tk_ref offset:0 atIndex:2]; [enc setBytes:&tp_ref length:sizeof(tp_ref) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(kRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });
      run_one([&](id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_tk_r256];
        [enc setBuffer:b_sc offset:0 atIndex:0]; [enc setBuffer:b_mask offset:0 atIndex:1];
        [enc setBuffer:b_dummy offset:0 atIndex:2]; [enc setBuffer:b_dummy offset:0 atIndex:3];
        [enc setBuffer:b_tk_r256_d offset:0 atIndex:4]; [enc setBytes:&tp_ref length:sizeof(tp_ref) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(kRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });
      run_one([&](id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_tk_r256];
        [enc setBuffer:b_comp_sc offset:0 atIndex:0]; [enc setBuffer:b_dummy offset:0 atIndex:1];
        [enc setBuffer:b_cids offset:0 atIndex:2]; [enc setBuffer:b_ccnt offset:0 atIndex:3];
        [enc setBuffer:b_tk_r256_c offset:0 atIndex:4]; [enc setBytes:&tp_comp length:sizeof(tp_comp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(kRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });
      const auto *tr = static_cast<const int *>(b_tk_ref.contents);
      const auto *td = static_cast<const int *>(b_tk_r256_d.contents);
      const auto *tc = static_cast<const int *>(b_tk_r256_c.contents);
      for (std::uint32_t r = 0; r < kRows; ++r) {
        for (std::uint32_t k = 0; k < kTopk; ++k) {
          const std::size_t i = std::size_t(r) * kTopk + k;
          if (r == 3U) {
            // Row 3 has only 10 finite positions (0..9) < kTopk=32.
            const int expect = (k < 10U) ? int(k) : -1;
            require(tc[i] == expect, "topk_r256 compact sparse row=3 mismatch at " + std::to_string(k));
          } else {
            require(td[i] == tr[i], "topk_r256 dense mismatch at " + std::to_string(i));
            require(tc[i] == tr[i], "topk_r256 compact mismatch at " + std::to_string(i));
          }
        }
      }
      // Also test avail <= topk & num_valid_blocks <= topk_blocks
      {
        IdxCandP cp_s{1U, 2U, 40U, 1U, 39U, 16U, 8U, 40U};
        id<MTLBuffer> b_cids_s = mk_buf(nullptr, 2U * 16U * 4ULL);
        id<MTLBuffer> b_ccnt_s = mk_buf(nullptr, 2U * 4ULL);
        run_one([&](id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:p_cand_r256];
          [enc setBuffer:b_sc offset:0 atIndex:0]; [enc setBuffer:b_cids_s offset:0 atIndex:1];
          [enc setBuffer:b_ccnt_s offset:0 atIndex:2]; [enc setBytes:&cp_s length:sizeof(cp_s) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        require(static_cast<const std::uint32_t *>(b_ccnt_s.contents)[0] == 5U, "cand_blocks_r256 small count fail");
      }
      // Regression guard: NAX r256/r2048 use Dsv41IndexerCandParams::cand_stride as row_scores
      // row stride (must equal total_c, NOT max_comp_len) for seq_len > 1.
      {
        id<MTLComputePipelineState> p_cand_r2048 = make_pso(be_lib, "dsv41_indexer_cand_blocks_r2048_f32");
        constexpr std::uint32_t kMR = 4U, kMC = 64U, kMB = 8U, kMTB = 2U;
        std::vector<float> msc(static_cast<std::size_t>(kMR) * kMC, -1.0F);
        for (std::uint32_t r = 0; r < kMR; ++r) {
          // Put peak score at block 7 (cols 56..63) on all 4 rows.
          msc[static_cast<std::size_t>(r) * kMC + 56U] = 100.0F;
          msc[static_cast<std::size_t>(r) * kMC + 57U] = 50.0F;
        }
        id<MTLBuffer> mb_sc = mk_buf(msc.data(), msc.size() * sizeof(float));
        id<MTLBuffer> mb_ids = mk_buf(nullptr, static_cast<std::size_t>(kMR) * kMTB * sizeof(std::uint32_t));
        id<MTLBuffer> mb_cnt = mk_buf(nullptr, static_cast<std::size_t>(kMR) * sizeof(std::uint32_t));
        IdxCandP cp_m{1U, kMR, kMC, 1U, kMC - 1U, kMTB, kMB, kMC};
        for (auto pso : {p_cand_r256, p_cand_r2048}) {
          std::memset(mb_ids.contents, 0, mb_ids.length);
          std::memset(mb_cnt.contents, 0, mb_cnt.length);
          run_one([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso];
            [enc setBuffer:mb_sc offset:0 atIndex:0];
            [enc setBuffer:mb_ids offset:0 atIndex:1];
            [enc setBuffer:mb_cnt offset:0 atIndex:2];
            [enc setBytes:&cp_m length:sizeof(cp_m) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(kMR, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          });
          const auto *ids = static_cast<const std::uint32_t *>(mb_ids.contents);
          const auto *cnt = static_cast<const std::uint32_t *>(mb_cnt.contents);
          for (std::uint32_t r = 0; r < kMR; ++r) {
            require(cnt[r] == kMTB, "NAX cand multi-row count mismatch");
            bool has_b7 = false;
            for (std::uint32_t k = 0; k < kMTB; ++k) if (ids[r * kMTB + k] == 7U) has_b7 = true;
            require(has_b7, "NAX cand multi-row missed peak block 7 on row " + std::to_string(r));
          }
        }
      }
      // Large 512x1024 5-repeat determinism + bit-exact parity guard (catches tg_meta[2] WAR race)
      {
        constexpr std::uint32_t kLR = 512U, kLC = 1024U, kLB = 8U, kLTB = 32U, kLTK = 256U;
        constexpr std::uint32_t kLSP = 1024U - kLR;
        std::vector<float> lsc(static_cast<std::size_t>(kLR) * kLC);
        std::mt19937 lrng(20261220U);
        std::uniform_real_distribution<float> ld(-2.0F, 4.0F);
        for (auto &v : lsc) v = ld(lrng);
        id<MTLBuffer> lb_sc = mk_buf(lsc.data(), lsc.size() * 4ULL);
        id<MTLBuffer> lb_mask = mk_buf(nullptr, static_cast<std::size_t>(kLR) * kLC);
        id<MTLBuffer> lb_cids = mk_buf(nullptr, static_cast<std::size_t>(kLR) * kLTB * 4ULL);
        id<MTLBuffer> lb_ccnt = mk_buf(nullptr, static_cast<std::size_t>(kLR) * 4ULL);
        id<MTLBuffer> lb_cids_r = mk_buf(nullptr, static_cast<std::size_t>(kLR) * kLTB * 4ULL);
        id<MTLBuffer> lb_ccnt_r = mk_buf(nullptr, static_cast<std::size_t>(kLR) * 4ULL);
        id<MTLBuffer> lb_tk_ref = mk_buf(nullptr, static_cast<std::size_t>(kLR) * kLTK * 4ULL);
        id<MTLBuffer> lb_tk_r = mk_buf(nullptr, static_cast<std::size_t>(kLR) * kLTK * 4ULL);
        IdxCandP lcp{1U, kLR, kLC, 1U, kLSP, kLTB, kLB, kLC};
        IdxTopkP ltp_ref{kLR, kLC, kLC, kLTK, 1U, kLSP, kLR, 0U, kLC, 0U, kLTB, kLB};
        IdxTopkP ltp_r{kLR, kLC, kLC, kLTK, 1U, kLSP, kLR, 0U, kLC, 0U, kLTB, kLB};
        run_one([&](id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:p_cand_ref];
          [enc setBuffer:lb_sc offset:0 atIndex:0]; [enc setBuffer:lb_mask offset:0 atIndex:1];
          [enc setBytes:&lcp length:sizeof(lcp) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(kLR, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        run_one([&](id<MTLComputeCommandEncoder> enc) {
          [enc setComputePipelineState:p_tk_ref];
          [enc setBuffer:lb_sc offset:0 atIndex:0]; [enc setBuffer:b_dummy offset:0 atIndex:1];
          [enc setBuffer:lb_tk_ref offset:0 atIndex:2]; [enc setBytes:&ltp_ref length:sizeof(ltp_ref) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(kLR, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        for (int rep = 0; rep < 5; ++rep) {
          std::memset(lb_cids.contents, 0x5A, lb_cids.length);
          std::memset(lb_ccnt.contents, 0x5A, lb_ccnt.length);
          std::memset(lb_tk_r.contents, 0x5A, lb_tk_r.length);
          run_one([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:p_cand_r256];
            [enc setBuffer:lb_sc offset:0 atIndex:0]; [enc setBuffer:lb_cids offset:0 atIndex:1];
            [enc setBuffer:lb_ccnt offset:0 atIndex:2]; [enc setBytes:&lcp length:sizeof(lcp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(kLR, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          });
          run_one([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:p_tk_r256];
            [enc setBuffer:lb_sc offset:0 atIndex:0]; [enc setBuffer:b_dummy offset:0 atIndex:1];
            [enc setBuffer:b_dummy offset:0 atIndex:2]; [enc setBuffer:b_dummy offset:0 atIndex:3];
            [enc setBuffer:lb_tk_r offset:0 atIndex:4]; [enc setBytes:&ltp_r length:sizeof(ltp_r) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(kLR, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          });
          require(std::memcmp(lb_tk_r.contents, lb_tk_ref.contents,
                              static_cast<std::size_t>(kLR) * kLTK * 4ULL) == 0,
                  "topk_r256 512x1024 mismatch vs ref on rep=" + std::to_string(rep));
          if (rep == 0) {
            std::memcpy(lb_cids_r.contents, lb_cids.contents, lb_cids.length);
            std::memcpy(lb_ccnt_r.contents, lb_ccnt.contents, lb_ccnt.length);
            const auto *mp = static_cast<const std::uint8_t *>(lb_mask.contents);
            const auto *cp = static_cast<const std::uint32_t *>(lb_cids.contents);
            const auto *cnp = static_cast<const std::uint32_t *>(lb_ccnt.contents);
            for (std::uint32_t r = 0; r < kLR; ++r) {
              const std::uint32_t clen = kLSP + r + 1U;
              const std::uint32_t nblk = (clen - 1U) / kLB + 1U;
              std::vector<std::uint32_t> exp_ids;
              for (std::uint32_t b = 0; b < nblk; ++b) {
                if (mp[static_cast<std::size_t>(r) * kLC + b * kLB] != 0U) exp_ids.push_back(b);
              }
              require(cnp[r] == exp_ids.size(),
                      "cand_blocks_r256 512x1024 count mismatch at row=" + std::to_string(r));
              for (std::size_t j = 0; j < exp_ids.size(); ++j) {
                require(cp[static_cast<std::size_t>(r) * kLTB + j] == exp_ids[j],
                        "cand_blocks_r256 512x1024 id mismatch at row=" + std::to_string(r));
              }
            }
          } else {
            require(std::memcmp(lb_cids.contents, lb_cids_r.contents, lb_cids.length) == 0 &&
                        std::memcmp(lb_ccnt.contents, lb_ccnt_r.contents, lb_ccnt.length) == 0,
                    "cand_blocks_r256 512x1024 non-deterministic on rep=" + std::to_string(rep));
          }
        }
      }
      std::cout << "[unit] S3-E Radix-256 cand_blocks + topk (dense & compact, ties/-0/+0/small/512x1024x5): PASS (bit-exact)\n";
    }

    // 15b. FP16 NAX Indexer Score parity (Apple10 only)
    const bool is_apple10 = ([dev supportsFamily:MTLGPUFamilyApple10] == YES);
    if (is_apple10) {
      id<MTLComputePipelineState> p_dual = make_pso(be_lib, "dsv41_fp4_act_quant_e8m0_dual_f32_f16");
      id<MTLComputePipelineState> p_sc_ref = make_pso(be_lib, "dsv41_indexer_score_f32");
      id<MTLComputePipelineState> p_sc_bt2 = make_pso(be_lib, "dsv41_indexer_score_nax_fp16_bt2");
      id<MTLComputePipelineState> p_sc_cand = make_pso(be_lib, "dsv41_indexer_score_nax_fp16_cand");

      constexpr std::uint32_t kSeq = 5U, kC = 300U, kInh = 32U, kIhd = 128U, kSp = 295U;
      constexpr std::uint32_t kTopkBlks = 16U, kBlkSz = 8U, kCompCols = kTopkBlks * kBlkSz;
      std::mt19937 rng(777888U);
      std::normal_distribution<float> nd(0.0F, 0.5F);
      std::vector<float> q_f32(kSeq * kInh * kIhd), w_f32(kSeq * kInh);
      std::vector<std::uint16_t> k_bf16(kC * kIhd);
      for (auto &v : q_f32) v = nd(rng);
      for (auto &v : w_f32) v = nd(rng) * 0.25F;
      for (auto &v : k_bf16) v = f32_to_bf16(nd(rng));
      id<MTLBuffer> b_qf32 = mk_buf(q_f32.data(), q_f32.size() * 4ULL);
      id<MTLBuffer> b_qf16 = mk_buf(nullptr, q_f32.size() * 2ULL);
      id<MTLBuffer> b_k = mk_buf(k_bf16.data(), k_bf16.size() * 2ULL);
      id<MTLBuffer> b_w = mk_buf(w_f32.data(), w_f32.size() * 4ULL);
      id<MTLBuffer> b_ref = mk_buf(nullptr, kSeq * kC * 4ULL);
      id<MTLBuffer> b_bt2 = mk_buf(nullptr, kSeq * kC * 4ULL);
      id<MTLBuffer> b_cand_out = mk_buf(nullptr, kSeq * kCompCols * 4ULL);
      std::vector<std::uint32_t> cids(kSeq * kTopkBlks), ccnt(kSeq, kTopkBlks);
      for (std::uint32_t r = 0; r < kSeq; ++r) {
        for (std::uint32_t bi = 0; bi < kTopkBlks; ++bi) cids[r * kTopkBlks + bi] = bi * 2U;
      }
      id<MTLBuffer> b_cids = mk_buf(cids.data(), cids.size() * 4ULL);
      id<MTLBuffer> b_ccnt = mk_buf(ccnt.data(), ccnt.size() * 4ULL);

      auto run_one = [&](auto fn) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        fn(enc);
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        require(cb.status == MTLCommandBufferStatusCompleted, "S3-E indexer NAX failed");
      };
      std::uint32_t n_grp = static_cast<std::uint32_t>(q_f32.size() / 32U);
      run_one([&](id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_dual];
        [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_qf16 offset:0 atIndex:1];
        [enc setBytes:&n_grp length:sizeof(n_grp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n_grp + 255U) / 256U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });
      IdxScoreP sp_r{1U, kSeq, kC, kInh, kIhd, kSp, 1U, kC, kC};
      IdxScoreNaxP sp_bt2{1U, kSeq, kC, kC, kInh, kIhd, kSp, 1U, kC, 0U, kTopkBlks, kBlkSz};
      IdxScoreNaxP sp_c{1U, kSeq, kC, kCompCols, kInh, kIhd, kSp, 1U, kC, 1U, kTopkBlks, kBlkSz};
      run_one([&](id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_sc_ref];
        [enc setBuffer:b_qf32 offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1];
        [enc setBuffer:b_w offset:0 atIndex:2]; [enc setBuffer:b_ref offset:0 atIndex:3];
        [enc setBytes:&sp_r length:sizeof(sp_r) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((kC + 3U) / 4U, kSeq, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      });
      run_one([&](id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_sc_bt2];
        [enc setBuffer:b_qf16 offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1];
        [enc setBuffer:b_w offset:0 atIndex:2]; [enc setBuffer:b_bt2 offset:0 atIndex:3];
        [enc setBytes:&sp_bt2 length:sizeof(sp_bt2) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((kC + 255U) / 256U, (kSeq + 1U) / 2U, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      });
      run_one([&](id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:p_sc_cand];
        [enc setBuffer:b_qf16 offset:0 atIndex:0]; [enc setBuffer:b_k offset:0 atIndex:1];
        [enc setBuffer:b_w offset:0 atIndex:2]; [enc setBuffer:b_cids offset:0 atIndex:3];
        [enc setBuffer:b_ccnt offset:0 atIndex:4]; [enc setBuffer:b_cand_out offset:0 atIndex:5];
        [enc setBytes:&sp_c length:sizeof(sp_c) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((kCompCols + 255U) / 256U, kSeq, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      });
      const auto *f_ref = static_cast<const float *>(b_ref.contents);
      const auto *f_bt2 = static_cast<const float *>(b_bt2.contents);
      const auto *f_cnd = static_cast<const float *>(b_cand_out.contents);
      std::vector<float> vr_fin, vb_fin;
      double max_d = 0.0, max_dc = 0.0;
      for (std::uint32_t r = 0; r < kSeq; ++r) {
        const std::uint32_t clen = kSp + r + 1U;
        for (std::uint32_t c = 0; c < kC; ++c) {
          const float rv = f_ref[r * kC + c], bv = f_bt2[r * kC + c];
          if (c >= clen) {
            require(rv == -INFINITY && bv == -INFINITY, "NAX Indexer bt2 causal mask fail");
          } else {
            vr_fin.push_back(rv); vb_fin.push_back(bv);
            max_d = std::max(max_d, std::fabs(double(rv) - double(bv)));
          }
        }
        for (std::uint32_t ci = 0; ci < kCompCols; ++ci) {
          const std::uint32_t pos = cids[r * kTopkBlks + ci / kBlkSz] * kBlkSz + (ci % kBlkSz);
          const float cv = f_cnd[r * kCompCols + ci];
          if (pos >= clen) require(cv == -INFINITY, "NAX Indexer cand causal mask fail");
          else max_dc = std::max(max_dc, std::fabs(double(f_ref[r * kC + pos]) - double(cv)));
        }
      }
      const double cs = cosine_sim(vr_fin.data(), vb_fin.data(), vr_fin.size());
      std::cout << "[unit] S3-E FP16 NAX Indexer bt2 cos=" << cs << " max_d=" << max_d << " cand_max_d=" << max_dc << "\n";
      require(cs >= 0.999999 && max_d <= 1e-3 && max_dc <= 1e-3, "FP16 NAX Indexer parity fail");
    } else {
      std::cout << "[unit] S3-E FP16 NAX Indexer skipped (Apple10 only)\n";
    }

    // 15c. verify_bucketize_split + v4_r1 vs unified ver8_v4 parity
    {
      struct MivtVerP {
        std::uint32_t n, k, padded_k, n_tiles_n, kt_groups;
        std::uint64_t expert_stride_u32;
        std::uint32_t osign_stride_bytes, w2_isign_stride_bytes, inter_blocks, total_tiles, has_route_weights;
        float swiglu_limit;
      };
      constexpr std::uint32_t kN = 128U, kK = 128U, kE = 2U;
      constexpr std::uint32_t kNt = kN / 16U, kKt = kK / 64U;
      std::mt19937 rng(999111U);
      std::vector<float> xr(kK), xs(1, 0.25F), rw(1, 0.7F);
      for (auto &v : xr) v = 0.05F * float(int(rng() % 40U) - 20);
      std::vector<std::uint16_t> rs(kE * kN);
      for (auto &v : rs) v = f32_to_f16(0.05F + 0.05F * float(rng() % 20U) / 20.0F);
      std::vector<std::uint8_t> os(kE * (kN / 8U), 0x5AU), is(kE * (kN / 8U), 0x33U);
      std::uint32_t te_v = 1U, vr_v = 1U, ta_v = 0U;
      id<MTLBuffer> b_xr = mk_buf(xr.data(), xr.size() * 4ULL);
      id<MTLBuffer> b_xs = mk_buf(xs.data(), 4ULL);
      id<MTLBuffer> b_rw = mk_buf(rw.data(), 4ULL);
      id<MTLBuffer> b_rs = mk_buf(rs.data(), rs.size() * 2ULL);
      id<MTLBuffer> b_os = mk_buf(os.data(), os.size());
      id<MTLBuffer> b_is = mk_buf(is.data(), is.size());
      id<MTLBuffer> b_te = mk_buf(&te_v, 4ULL);
      id<MTLBuffer> b_vr = mk_buf(&vr_v, 4ULL);
      id<MTLBuffer> b_ta = mk_buf(&ta_v, 4ULL);
      struct FmtS { const char *name; std::uint32_t wg; };
      for (const FmtS fs : {FmtS{"t2", 4U}, FmtS{"t2p5", 5U}, FmtS{"t3", 6U}}) {
        const std::uint64_t stride = std::uint64_t(kNt) * kKt * fs.wg * 16ULL;
        std::vector<std::uint32_t> w1(kE * stride), w3(kE * stride), w2(kE * stride);
        for (auto &w : w1) w = rng();
        for (auto &w : w3) w = rng();
        for (auto &w : w2) w = rng();
        id<MTLBuffer> b_w1 = mk_buf(w1.data(), w1.size() * 4ULL);
        id<MTLBuffer> b_w3 = mk_buf(w3.data(), w3.size() * 4ULL);
        id<MTLBuffer> b_w2 = mk_buf(w2.data(), w2.size() * 4ULL);
        id<MTLBuffer> b_mr1 = mk_buf(nullptr, kN * 4ULL), b_mr2 = mk_buf(nullptr, kN * 4ULL);
        id<MTLBuffer> b_mx1 = mk_buf(nullptr, (kN / 64U) * 4ULL), b_mx2 = mk_buf(nullptr, (kN / 64U) * 4ULL);
        id<MTLBuffer> b_eo1 = mk_buf(nullptr, kN * 4ULL), b_eo2 = mk_buf(nullptr, kN * 4ULL);
        MivtVerP gp{kN, kK, kK, kN / 64U, kKt, stride, kN / 8U, kN / 8U, kN / 64U, 1U, 1U, 10.0F};
        auto run_pair = [&](const char *gu_fn, const char *dn_fn, id<MTLBuffer> mr, id<MTLBuffer> mx, id<MTLBuffer> eo) {
          id<MTLComputePipelineState> pgu = make_pso(ver_lib, gu_fn);
          id<MTLComputePipelineState> pdn = make_pso(ver_lib, dn_fn);
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:pgu];
          [enc setBuffer:b_w1 offset:0 atIndex:0]; [enc setBuffer:b_rs offset:0 atIndex:1]; [enc setBuffer:b_os offset:0 atIndex:2];
          [enc setBuffer:b_w3 offset:0 atIndex:3]; [enc setBuffer:b_rs offset:0 atIndex:4]; [enc setBuffer:b_os offset:0 atIndex:5];
          [enc setBuffer:b_is offset:0 atIndex:6]; [enc setBuffer:b_xr offset:0 atIndex:7]; [enc setBuffer:b_xs offset:0 atIndex:8];
          [enc setBuffer:b_te offset:0 atIndex:9]; [enc setBuffer:b_vr offset:0 atIndex:10]; [enc setBuffer:b_ta offset:0 atIndex:11];
          [enc setBuffer:mr offset:0 atIndex:12]; [enc setBuffer:mx offset:0 atIndex:13]; [enc setBytes:&gp length:sizeof(gp) atIndex:14];
          [enc dispatchThreadgroups:MTLSizeMake(kN / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc endEncoding];
          enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:pdn];
          [enc setBuffer:b_w2 offset:0 atIndex:0]; [enc setBuffer:b_rs offset:0 atIndex:1]; [enc setBuffer:b_os offset:0 atIndex:2];
          [enc setBuffer:mr offset:0 atIndex:3]; [enc setBuffer:mx offset:0 atIndex:4]; [enc setBuffer:b_rw offset:0 atIndex:5];
          [enc setBuffer:b_te offset:0 atIndex:6]; [enc setBuffer:b_vr offset:0 atIndex:7]; [enc setBuffer:b_ta offset:0 atIndex:8];
          [enc setBuffer:eo offset:0 atIndex:9]; [enc setBytes:&gp length:sizeof(gp) atIndex:10];
          [enc dispatchThreadgroups:MTLSizeMake(kN / 64U, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
          require(cb.status == MTLCommandBufferStatusCompleted, std::string("S3-E v4_r1 failed: ") + gu_fn);
        };
        const std::string f(fs.name);
        run_pair(("omlx_m5_mivt_verify_gate_up_swiglu_v4_bm8_" + f).c_str(),
                 ("omlx_m5_mivt_verify_down_v4_bm8_" + f).c_str(), b_mr1, b_mx1, b_eo1);
        run_pair(("omlx_m5_mivt_verify_gate_up_swiglu_v4_r1_" + f).c_str(),
                 ("omlx_m5_mivt_verify_down_v4_r1_" + f).c_str(), b_mr2, b_mx2, b_eo2);
        const auto *o1 = static_cast<const float *>(b_eo1.contents);
        const auto *o2 = static_cast<const float *>(b_eo2.contents);
        double max_d = 0.0;
        for (std::uint32_t i = 0; i < kN; ++i) max_d = std::max(max_d, std::fabs(double(o1[i]) - double(o2[i])));
        const double cs = cosine_sim(o1, o2, kN);
        require(cs >= 0.999999 && max_d <= 1e-4, "v4_r1 parity fail fmt=" + f + " max_d=" + std::to_string(max_d));
      }
      std::cout << "[unit] S3-E verify v4_r1 vs ver8_v4 (t2/t2p5/t3): PASS\n";
    }
  }

  // S4-1: Engram coalesced sorted pread + cross-chunk lookahead prefetch parity
  {
    TempDirCleanup s4_tmp{
        std::filesystem::temp_directory_path() /
        ("dsv41_s4_eng_" + std::to_string(::getpid()))};
    std::filesystem::create_directories(s4_tmp.dir);
    // Write synthetic raw FP8 Engram table (2048 rows, head_dim=256 -> 264 B/row)
    const std::uint64_t kRows = 2048ULL;
    const std::uint32_t kHd = 256U;
    const std::uint64_t kRb = engram_row_bytes(kHd, EngramRowFormat::fp8_e4m3_ue8m0_row_v1);
    const auto raw_path = s4_tmp.dir / "eng_raw.bin";
    {
      std::vector<std::uint8_t> raw(kRows * kRb);
      for (std::uint64_t r = 0; r < kRows; ++r) {
        for (std::uint64_t c = 0; c < kHd; ++c) {
          raw[r * kRb + c] = static_cast<std::uint8_t>(((r * 17U + c * 7U) & 0x7FU));
        }
        for (std::uint64_t s = 0; s < kHd / 32U; ++s) {
          raw[r * kRb + kHd + s] = 127U;
        }
      }
      std::ofstream ofs(raw_path, std::ios::binary);
      ofs.write(reinterpret_cast<const char *>(raw.data()),
                static_cast<std::streamsize>(raw.size()));
    }
    auto tbl_a = DeepSeekEngramTable::from_raw_file(
        raw_path, 0ULL, kRows, kHd, EngramRowFormat::fp8_e4m3_ue8m0_row_v1,
        EngramResidency::mmap_offload);
    std::vector<std::int64_t> sorted_ids;
    sorted_ids.reserve(300U);
    for (int i = 0; i < 300; ++i) sorted_ids.push_back((i * 3) % static_cast<int>(kRows));
    std::sort(sorted_ids.begin(), sorted_ids.end());
    std::vector<std::uint8_t> dst_coalesced(sorted_ids.size() * kRb, 0U);
    tbl_a->read_sorted_rows_packed_range(sorted_ids, dst_coalesced.data(), true);
    const auto dst_ref = tbl_a->read_rows_packed(sorted_ids);
    require(dst_coalesced == dst_ref,
            "S4-1 read_sorted_rows_packed_range mismatch vs read_rows_packed");
    std::cout << "[unit] S4-1 Engram coalesced sorted pread parity (300 rows): PASS\n";

    // Cross-chunk lookahead prefetch parity on Tiny 4L backend
    build_tiny_dsv41_fixture(s4_tmp.dir / "tiny_s4");
    const auto tiny_s4 = s4_tmp.dir / "tiny_s4";
    std::vector<std::int32_t> long_p(192U);
    for (std::size_t i = 0; i < long_p.size(); ++i) {
      long_p[i] = static_cast<std::int32_t>(10 + (i * 13U) % 200U);
    }
    auto run_eng_mode = [&](const char *disable_val) {
      if (disable_val != nullptr) ::setenv("OMLX_M5_DISABLE_DSV41_ENGRAM_OVERLAP", disable_val, 1);
      else ::unsetenv("OMLX_M5_DISABLE_DSV41_ENGRAM_OVERLAP");
      LoadOptions o;
      o.model_dir = tiny_s4.string();
      o.max_concurrency = 1;
      o.max_context = 512;
      o.sampling_contract = "position_coupled_v1";
      o.path_overrides["kernel_directory"] = kernel_dir.string();
      DeepSeekV41Backend be(o);
      auto m = be.bench_prefill_and_decode(long_p, 8, false, 64);
      // Verify mismatch drain safety with a different prompt
      std::vector<std::int32_t> p2(128U, 19);
      auto m2 = be.bench_prefill_and_decode(p2, 4, false, 64);
      m.output_tokens.insert(m.output_tokens.end(), m2.output_tokens.begin(), m2.output_tokens.end());
      return m.output_tokens;
    };
    const auto tok_off = run_eng_mode("1");
    const auto tok_on = run_eng_mode("0");
    ::unsetenv("OMLX_M5_DISABLE_DSV41_ENGRAM_OVERLAP");
    require(tok_off == tok_on,
            "S4-1 Engram cross-chunk lookahead prefetch diverged from baseline");
    std::cout << "[unit] S4-1 Engram lookahead prefetch + drain parity: PASS\n";

    // S5 stress test: 200-step mixed-width Engram I/O worker pool loop
    // Exercises rapid switching across sync path, active_workers < 24, and == 24
    // with exact bit-for-bit BF16 row parity vs single-threaded reference.
    {
      auto stress_tbl = DeepSeekEngramTable::from_raw_file(
          raw_path, 0ULL, kRows, kHd, EngramRowFormat::fp8_e4m3_ue8m0_row_v1,
          EngramResidency::mmap_offload);
      std::vector<std::shared_ptr<const DeepSeekEngramTable>> stress_tables = {stress_tbl};
      constexpr std::array<std::size_t, 8> kWidths = {1U, 4U, 9U, 16U, 32U, 64U, 96U, 192U};
      MetalContext ctx_stress = MetalContext::create();
      auto dst_bf16 = ctx_stress.make_buffer(256U * kHd * sizeof(std::uint16_t));
      id<MTLCommandQueue> stress_q =
          [(__bridge id<MTLDevice>)ctx_stress.native_mtl_device() newCommandQueue];
      std::vector<std::uint16_t> ref_rows(kRows * kHd, 0U);
      {
        ::setenv("OMLX_M5_DISABLE_DSV41_ENGRAM_MT", "1", 1);
        DeepSeekEngramSharedEventBridge ref_bridge(
            ctx_stress, kernel_dir, stress_tables, 256U,
            /*disable_shared_event=*/true, /*enable_overlap_opt=*/false);
        ::unsetenv("OMLX_M5_DISABLE_DSV41_ENGRAM_MT");
        for (std::uint64_t off = 0ULL; off < kRows; off += 256ULL) {
          const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(256ULL, kRows - off));
          std::vector<std::int64_t> ids(n);
          for (std::size_t i = 0U; i < n; ++i) ids[i] = static_cast<std::int64_t>(off + i);
          ref_bridge.begin_step_async(off / 256ULL + 1ULL, {ids});
          id<MTLCommandBuffer> cb = [stress_q commandBuffer];
          ref_bridge.encode_wait_and_dequant_into_cb(
              (__bridge void *)cb, off / 256ULL + 1ULL, 0U, dst_bf16);
          [cb commit];
          [cb waitUntilCompleted];
          require([cb error] == nil, "S5 Engram ref CB failed");
          const auto *p = static_cast<const std::uint16_t *>(
              [(__bridge id<MTLBuffer>)dst_bf16.native_mtl_buffer() contents]);
          std::memcpy(ref_rows.data() + off * kHd, p, n * kHd * sizeof(std::uint16_t));
        }
      }
      DeepSeekEngramSharedEventBridge bridge(
          ctx_stress, kernel_dir, stress_tables, 256U,
          /*disable_shared_event=*/false, /*enable_overlap_opt=*/true);
      std::uint64_t checked_rows = 0ULL;
      for (std::size_t step = 0U; step < 200U; ++step) {
        const std::size_t w = kWidths[step % kWidths.size()];
        std::vector<std::int64_t> ids(w);
        for (std::size_t r = 0U; r < w; ++r) {
          ids[r] = static_cast<std::int64_t>((step * 17U + r * 7U) % kRows);
        }
        bridge.begin_step_async(step + 1ULL, {ids});
        id<MTLCommandBuffer> cb = [stress_q commandBuffer];
        bridge.encode_wait_and_dequant_into_cb(
            (__bridge void *)cb, step + 1ULL, 0U, dst_bf16);
        [cb commit];
        [cb waitUntilCompleted];
        require([cb error] == nil, "S5 Engram stress CB failed");
        require(bridge.step_rows_read(step + 1ULL) == w,
                "S5 Engram stress step_rows_read mismatch");
        const auto *got = static_cast<const std::uint16_t *>(
            [(__bridge id<MTLBuffer>)dst_bf16.native_mtl_buffer() contents]);
        for (std::size_t r = 0U; r < w; ++r) {
          const std::int64_t rid = ids[r];
          require(std::memcmp(got + r * kHd,
                              ref_rows.data() + static_cast<std::size_t>(rid) * kHd,
                              kHd * sizeof(std::uint16_t)) == 0,
                  "S5 Engram stress row BF16 mismatch");
        }
        checked_rows += w;
      }
      std::cout << "[unit] S5 Engram mixed-width worker pool stress (200 steps, "
                << checked_rows << " rows, 0 mismatches): PASS\n";
    }
  }

  // 15. Stage S6-A Exact CED Prefill unit tests (ced_tail=7 on Tiny 4L CED topology)
  {
    const auto ced_dir = cleanup.dir / "tiny_ced";
    build_tiny_dsv41_fixture(ced_dir, /*ced_topology=*/true);

    LoadOptions ced_opts;
    ced_opts.model_dir = ced_dir.string();
    ced_opts.max_concurrency = 1;
    ced_opts.max_context = 128;
    ced_opts.sampling_contract = "position_coupled_v1";
    ced_opts.path_overrides["kernel_directory"] = kernel_dir.string();
    ced_opts.speculative.backend = SpeculativeBackend::mtp;

    DeepSeekV41Backend be_ced(ced_opts);
    require(be_ced.ced_tail_len() == 7U,
            "Expected Tiny 4L CED tail len == 7 (2*(4-1)+1), got " +
                std::to_string(be_ced.ced_tail_len()));
    require(be_ced.ced_prefill_enabled(), "Expected CED prefill enabled on CED topology");

    std::vector<std::int32_t> p32(32);
    for (std::size_t i = 0; i < p32.size(); ++i) {
      p32[i] = static_cast<std::int32_t>(5 + (i * 7) % 240);
    }

    auto max_abs_diff = [](const std::vector<float> &a, const std::vector<float> &b) {
      require(a.size() == b.size(), "CED parity vector size mismatch");
      float mx = 0.0F;
      for (std::size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
      }
      return mx;
    };

    // Test A: Cold 32-token CED ON vs OFF across chunk=8, chunk=5, chunk=4.
    // ch=5 stays in identical dispatch regime (no rows=1 split -> bit-exact 0-ULP);
    // ch=8 and ch=4 intentionally cross the rows=1 encoder boundary at pos=24.
    for (std::uint32_t ch : {8U, 5U, 4U}) {
      be_ced.set_ced_prefill_enabled(false);
      const auto d_off = be_ced.bench_prefill_and_dump_state(p32, ch, true);
      const auto ar_off = be_ced.bench_prefill_and_decode(p32, 16U, false, ch);
      const auto mtp_off = be_ced.bench_prefill_and_decode(p32, 16U, true, ch);

      be_ced.set_ced_prefill_enabled(true);
      const auto d_on = be_ced.bench_prefill_and_dump_state(p32, ch, true);
      const auto ar_on = be_ced.bench_prefill_and_decode(p32, 16U, false, ch);
      const auto mtp_on = be_ced.bench_prefill_and_decode(p32, 16U, true, ch);

      const double l_cos = cosine_sim(d_off.last_row_logits, d_on.last_row_logits);
      const float l_max = max_abs_diff(d_off.last_row_logits, d_on.last_row_logits);
      const double w_cos = cosine_sim(d_off.decoder_win_kv, d_on.decoder_win_kv);
      const float w_max = max_abs_diff(d_off.decoder_win_kv, d_on.decoder_win_kv);
      const bool c_eq = (d_off.compress_kv_bytes == d_on.compress_kv_bytes);
      const bool ik_eq = (d_off.index_k_bytes == d_on.index_k_bytes);
      const bool strict_exact = (ch == 5U);
      // ch=4 crosses rows=4 (wo_a FP16 NAX) vs tail_rows=3 (wo_a FP32 V5).
      const double cos_tol = (ch == 4U) ? 0.99995 : 0.999999;
      const float max_tol = strict_exact ? 0.0F : ((ch == 4U) ? 2.5e-2F : 2.0e-3F);
      require(l_cos >= cos_tol && l_max <= max_tol,
              "CED logits mismatch at chunk=" + std::to_string(ch) +
                  " cos=" + std::to_string(l_cos) + " max_abs=" + std::to_string(l_max));
      require(w_cos >= cos_tol && w_max <= max_tol,
              "CED decoder win KV mismatch at chunk=" + std::to_string(ch) +
                  " cos=" + std::to_string(w_cos) + " max_abs=" + std::to_string(w_max));
      if (strict_exact) {
        require(c_eq && ik_eq,
                "CED compress_kv/index_k mismatch at chunk=" + std::to_string(ch));
      }
      require(ar_off.output_tokens == ar_on.output_tokens,
              "CED AR decode tokens diverged at chunk=" + std::to_string(ch));
      require(mtp_off.output_tokens == mtp_on.output_tokens,
              "CED MTP decode tokens diverged at chunk=" + std::to_string(ch));
      std::cout << "[unit] CED Tiny4L chunk=" << ch << " logits_max=" << l_max
                << " win_max=" << w_max << " ckv_eq=" << c_eq << " ik_eq=" << ik_eq
                << " ar/mtp_16_eq=true\n";
    }
    // FP32-vs-FP32 CED chunk=4 sub-check (disables FP16 NAX staging)
    {
      const char *prev_sm = std::getenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX");
      const std::string saved_sm = prev_sm ? prev_sm : "";
      ::setenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX", "1", 1);
      DeepSeekV41Backend be_fp32(ced_opts);
      be_fp32.set_ced_prefill_enabled(false);
      const auto d_off = be_fp32.bench_prefill_and_dump_state(p32, 4U, true);
      be_fp32.set_ced_prefill_enabled(true);
      const auto d_on = be_fp32.bench_prefill_and_dump_state(p32, 4U, true);
      if (prev_sm) ::setenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX", saved_sm.c_str(), 1);
      else ::unsetenv("OMLX_M5_DISABLE_DSV41_SMALLM_NAX");
      const double l_cos = cosine_sim(d_off.last_row_logits, d_on.last_row_logits);
      const float l_max = max_abs_diff(d_off.last_row_logits, d_on.last_row_logits);
      require(l_cos >= 0.9999999 && l_max <= 1e-4F,
              "CED FP32 chunk=4 mismatch cos=" + std::to_string(l_cos) +
                  " max_abs=" + std::to_string(l_max));
      std::cout << "[unit] CED Tiny4L FP32 chunk=4 logits_cos=" << l_cos
                << " logits_max=" << l_max << "\n";
    }

    // Test A2: A8/WxA8 prefill-path CED parity (rows=19 > 16, win=10, ced_tail=19, len=57)
    {
      const auto ced_a8_dir = cleanup.dir / "tiny_ced_a8";
      build_tiny_dsv41_fixture(ced_a8_dir, /*ced_topology=*/true, /*sliding_window_opt=*/10);
      LoadOptions ced_a8_opts = ced_opts;
      ced_a8_opts.model_dir = ced_a8_dir.string();
      DeepSeekV41Backend be_ced_a8(ced_a8_opts);
      require(be_ced_a8.ced_tail_len() == 19U,
              "Expected Tiny 4L CED A8 tail len == 19 (2*(10-1)+1), got " +
                  std::to_string(be_ced_a8.ced_tail_len()));
      std::vector<std::int32_t> p57(57);
      for (std::size_t i = 0; i < p57.size(); ++i) {
        p57[i] = static_cast<std::int32_t>(5 + (i * 11) % 240);
      }
      // ch=19 splits [19,19,19]; ch=20 splits [20,18,19] (ON) vs [20,20,17] (OFF) —
      // all chunks stay > 16 (WxA8 regime) with differing chunk boundaries.
      for (std::uint32_t ch : {19U, 20U}) {
        be_ced_a8.set_ced_prefill_enabled(false);
        const auto d_off = be_ced_a8.bench_prefill_and_dump_state(p57, ch, true);
        const auto ar_off = be_ced_a8.bench_prefill_and_decode(p57, 16U, false, ch);
        const auto mtp_off = be_ced_a8.bench_prefill_and_decode(p57, 16U, true, ch);

        be_ced_a8.set_ced_prefill_enabled(true);
        const auto d_on = be_ced_a8.bench_prefill_and_dump_state(p57, ch, true);
        const auto ar_on = be_ced_a8.bench_prefill_and_decode(p57, 16U, false, ch);
        const auto mtp_on = be_ced_a8.bench_prefill_and_decode(p57, 16U, true, ch);

        const double l_cos = cosine_sim(d_off.last_row_logits, d_on.last_row_logits);
        const float l_max = max_abs_diff(d_off.last_row_logits, d_on.last_row_logits);
        const double w_cos = cosine_sim(d_off.decoder_win_kv, d_on.decoder_win_kv);
        const float w_max = max_abs_diff(d_off.decoder_win_kv, d_on.decoder_win_kv);
        const bool c_eq = (d_off.compress_kv_bytes == d_on.compress_kv_bytes);
        const bool ik_eq = (d_off.index_k_bytes == d_on.index_k_bytes);
        require(l_cos >= 0.999999 && l_max == 0.0F,
                "CED A8 logits mismatch at chunk=" + std::to_string(ch) +
                    " cos=" + std::to_string(l_cos) +
                    " max_abs=" + std::to_string(l_max));
        require(w_cos >= 0.999999 && w_max == 0.0F,
                "CED A8 decoder win KV mismatch at chunk=" + std::to_string(ch) +
                    " cos=" + std::to_string(w_cos) +
                    " max_abs=" + std::to_string(w_max));
        require(c_eq && ik_eq,
                "CED A8 compress_kv/index_k mismatch at chunk=" + std::to_string(ch));
        require(ar_off.output_tokens == ar_on.output_tokens,
                "CED A8 AR decode tokens diverged at chunk=" + std::to_string(ch));
        require(mtp_off.output_tokens == mtp_on.output_tokens,
                "CED A8 MTP decode tokens diverged at chunk=" + std::to_string(ch));
        std::cout << "[unit] CED Tiny4L A8 chunk=" << ch << " logits_max=" << l_max
                  << " win_max=" << w_max << " ckv_eq=" << c_eq << " ik_eq=" << ik_eq
                  << " ar/mtp_16_eq=true\n";
      }
    }

    // Test B (warm suffix <= ced_tail=7) & Test C (long warm suffix > ced_tail=7)
    {
      be_ced.set_ced_prefill_enabled(true);
      std::vector<std::int32_t> p28(p32.begin(), p32.begin() + 28);
      static_cast<void>(be_ced.bench_prefill_and_decode(p28, 1U, false, 8U,
                                                        SamplingSpec{.temperature = 0.0F, .top_p = 1.0F},
                                                        false, /*save_prefix_snapshot=*/true));
      // Split p28->p27 saved inside bench_prefill_and_decode; warm p32 has rem=5 <= ced_tail=7
      const auto warm_short = be_ced.bench_prefill_and_decode(
          p32, 8U, false, 8U, SamplingSpec{.temperature = 0.0F, .top_p = 1.0F},
          /*reuse_prefix=*/true, false);
      require(warm_short.cached_tokens == 27U,
              "Expected CED warm short suffix cached_tokens=27");
      be_ced.set_ced_prefill_enabled(false);
      const auto cold_ref = be_ced.bench_prefill_and_decode(p32, 8U, false, 8U);
      require(warm_short.output_tokens == cold_ref.output_tokens,
              "CED warm short suffix diverged from cold reference");

      // Long suffix: cache p10, then extend to p32 (rem=23 > ced_tail=7 -> win_floor discard!)
      static_cast<void>(be_ced.trim_cache(0ULL));
      be_ced.set_ced_prefill_enabled(true);
      std::vector<std::int32_t> p10(p32.begin(), p32.begin() + 10);
      static_cast<void>(be_ced.bench_prefill_and_decode(p10, 1U, false, 8U,
                                                        SamplingSpec{.temperature = 0.0F, .top_p = 1.0F},
                                                        false, /*save_prefix_snapshot=*/true));
      const auto warm_long = be_ced.bench_prefill_and_decode(
          p32, 8U, false, 8U, SamplingSpec{.temperature = 0.0F, .top_p = 1.0F},
          /*reuse_prefix=*/true, false);
      require(warm_long.cached_tokens == 9U,
              "Expected CED warm long suffix cached_tokens=9");
      require(warm_long.output_tokens == cold_ref.output_tokens,
              "CED warm long suffix (win_floor discard) diverged from cold reference");
      std::cout << "[unit] CED warm short (rem=5) & long (rem=23) parity: PASS\n";
    }

    // Test D: OMLX_M5_DISABLE_DSV41_CED_PREFILL=1
    {
      struct CedEnvGuard {
        CedEnvGuard() { setenv("OMLX_M5_DISABLE_DSV41_CED_PREFILL", "1", 1); }
        ~CedEnvGuard() { unsetenv("OMLX_M5_DISABLE_DSV41_CED_PREFILL"); }
      } g;
      DeepSeekV41Backend be_off(ced_opts);
      require(!be_off.ced_prefill_enabled(),
              "Expected OMLX_M5_DISABLE_DSV41_CED_PREFILL=1 to disable CED");
      std::cout << "[unit] OMLX_M5_DISABLE_DSV41_CED_PREFILL=1 switch: PASS\n";
    }

    // Test E: NvmeKvTier CED version guard (legacy dsv41_v1 / mismatched noced rejected!)
    {
      const auto kv_dir = cleanup.dir / "ced_nvme_guard";
      std::filesystem::create_directories(kv_dir);
      {
        NvmeKvTierConfig kc{};
        kc.disk_path = kv_dir.string();
        kc.quota_bytes_override = 64ULL << 20;
        kc.persist_on_shutdown = true;
        NvmeKvTier tier(kc);
        const std::vector<std::uint32_t> u32p(p32.begin(), p32.begin() + 12);
        const std::string legacy_id = "dsv41_v1:4:128:fp4";
        const std::uint64_t legacy_key =
            NvmeKvTier::compute_content_session_key(legacy_id, u32p);
        NvmeSessionCheckpointData ck{};
        ck.execution_identity = legacy_id;
        ck.position = static_cast<std::uint32_t>(u32p.size());
        ck.logical_rope_tokens = ck.position;
        ck.active_kv_tokens = ck.position;
        ck.kv_page_count = 1U;
        ck.kv_page_bytes = 36U;
        ck.prompt_tokens = u32p;
        ck.kv_pages_blob.resize(36U);
        const std::uint32_t old_magic = 0x44533431U; // "DS41"
        std::memcpy(ck.kv_pages_blob.data(), &old_magic, 4);
        require(tier.write_session(legacy_key, ck),
                "Failed to write legacy DS41 fixture to NvmeKvTier");
      }
      LoadOptions kv_opts = ced_opts;
      kv_opts.kv_accel_mode = KvAccelMode::kvmem;
      kv_opts.kvmem_disk_path = kv_dir.string();
      auto e_ced_kv = Engine::create(kv_opts);
      SubmitRequest rk;
      rk.prompt_tokens.assign(p32.begin(), p32.begin() + 16);
      rk.max_new_tokens = 2;
      rk.sampling.temperature = 0.0F;
      static_cast<void>(run_eng_sync(*e_ced_kv, rk));
      require(e_ced_kv->stats().prefix_hits == 0ULL,
              "Legacy dsv41_v1/DS41 NvmeKvTier snapshot must NOT be reused under CED v2");
      std::cout << "[unit] CED NvmeKvTier DS42/dsv41_ced_v2 version guard: PASS\n";

    // Stage S6-D-4: Tiny-4L Batched MTP lossless parity tests vs B=1 AR
    // Covers: T=0 (same/mixed), T=0.6 top_p=0.95 (PositionCoupledV1 distinct seeds/lengths),
    // ratio>1 compressor rollback, mixed budgets (mid-verify finish), ContextCopy+DSpark,
    // and OMLX_M5_DISABLE_DSV41_BATCH_MTP=1 fallback.
    auto run_s6d4_parity = [&](const char *label, std::size_t B,
                               std::vector<std::vector<std::int32_t>> prompts,
                               std::vector<int> max_new,
                               std::vector<float> temps,
                               std::vector<float> top_ps,
                               std::vector<std::uint64_t> seeds,
                               bool disable_bmtp = false,
                               bool allow_cc = true) {
      auto run_mode = [&](bool batched_mtp) -> std::vector<std::vector<std::int32_t>> {
        const char *p_bm = std::getenv("OMLX_M5_DISABLE_DSV41_BATCH_MTP");
        const std::string s_bm = p_bm ? p_bm : "";
        const char *p_cc = std::getenv("OMLX_M5_DISABLE_DSV41_CONTEXT_COPY");
        const std::string s_cc = p_cc ? p_cc : "";
        ::setenv("OMLX_M5_DISABLE_DSV41_BATCH_MTP", disable_bmtp ? "1" : "0", 1);
        ::setenv("OMLX_M5_DISABLE_DSV41_CONTEXT_COPY", allow_cc ? "0" : "1", 1);
        LoadOptions o;
        o.model_dir = ced_dir.string();
        o.max_concurrency = static_cast<std::uint32_t>(batched_mtp ? B : 1U);
        o.max_context = 128;
        o.sampling_contract = "position_coupled_v1";
        o.path_overrides["kernel_directory"] = kernel_dir.string();
        if (batched_mtp) o.speculative.backend = SpeculativeBackend::mtp;
        DeepSeekV41Backend be(std::move(o));
        std::vector<std::vector<std::int32_t>> out(B);
        if (!batched_mtp) {
          for (std::size_t s = 0; s < B; ++s) {
            SubmitRequest req;
            req.prompt_tokens = prompts[s];
            req.max_new_tokens = max_new[s];
            req.sampling.temperature = temps[s];
            req.sampling.top_p = top_ps[s];
            req.sampling.seed = seeds[s];
            auto c = std::make_shared<std::atomic<bool>>(false);
            auto task = be.start(std::move(req), c, [&, s](std::span<const std::int32_t> toks) {
              out[s].insert(out[s].end(), toks.begin(), toks.end());
            });
            for (int step = 0; step < 64; ++step) {
              if (task->advance().has_value()) break;
            }
            static_cast<void>(be.trim_cache(0ULL));
          }
        } else {
          std::vector<std::unique_ptr<detail::BackendTask>> tasks;
          std::vector<std::shared_ptr<std::atomic<bool>>> cancels;
          for (std::size_t s = 0; s < B; ++s) {
            SubmitRequest req;
            req.prompt_tokens = prompts[s];
            req.max_new_tokens = max_new[s];
            req.sampling.temperature = temps[s];
            req.sampling.top_p = top_ps[s];
            req.sampling.seed = seeds[s];
            auto c = std::make_shared<std::atomic<bool>>(false);
            tasks.push_back(be.start(std::move(req), c, [&, s](std::span<const std::int32_t> toks) {
              out[s].insert(out[s].end(), toks.begin(), toks.end());
            }));
            cancels.push_back(std::move(c));
          }
          for (int step = 0; step < 64; ++step) {
            std::vector<detail::BackendTask *> active;
            for (auto &t : tasks) if (t != nullptr) active.push_back(t.get());
            if (active.empty()) break;
            const auto res = be.advance_batch(active);
            std::size_t ai = 0;
            for (auto &t : tasks) {
              if (t == nullptr) continue;
              if (ai < res.size() && res[ai].has_value()) t.reset();
              ++ai;
            }
          }
        }
        if (p_bm) ::setenv("OMLX_M5_DISABLE_DSV41_BATCH_MTP", s_bm.c_str(), 1);
        else ::unsetenv("OMLX_M5_DISABLE_DSV41_BATCH_MTP");
        if (p_cc) ::setenv("OMLX_M5_DISABLE_DSV41_CONTEXT_COPY", s_cc.c_str(), 1);
        else ::unsetenv("OMLX_M5_DISABLE_DSV41_CONTEXT_COPY");
        return out;
      };
      const auto ref = run_mode(false);
      const auto got = run_mode(true);
      for (std::size_t s = 0; s < B; ++s) {
        if (got[s] != ref[s]) {
          std::cerr << "S6-D-4 MISMATCH [" << label << "] slot=" << s << "\n  ref:";
          for (auto x : ref[s]) std::cerr << " " << x;
          std::cerr << "\n  got:";
          for (auto x : got[s]) std::cerr << " " << x;
          std::cerr << "\n";
        }
        require(got[s].size() == static_cast<std::size_t>(max_new[s]) && got[s] == ref[s],
                std::string("S6-D-4 parity mismatch [") + label + "] slot=" + std::to_string(s));
      }
      std::cout << "[unit] S6-D-4 Tiny4L batched MTP [" << label << "] vs B=1 AR: EXACT MATCH\n";
    };
    auto mk_p = [](std::size_t len, std::uint32_t seed_add) {
      std::vector<std::int32_t> p(len);
      for (std::size_t i = 0; i < len; ++i) p[i] = static_cast<std::int32_t>(5 + (i * 13 + seed_add) % 240);
      return p;
    };
    // 1. B=2 T=0 same prompt
    run_s6d4_parity("B2_T0_same", 2U, {mk_p(12, 0), mk_p(12, 0)}, {12, 12}, {0, 0}, {1, 1}, {1, 1});
    // 2. B=2 T=0 mixed lengths + ratio>1 compressor rollback across boundary
    run_s6d4_parity("B2_T0_mix_comp", 2U, {mk_p(15, 3), mk_p(10, 29)}, {16, 16}, {0, 0}, {1, 1}, {1, 2});
    // 3. B=2 T=0.6 top_p=0.95 distinct seeds/lengths (PositionCoupledV1)
    run_s6d4_parity("B2_T06_pos_coupled", 2U, {mk_p(11, 7), mk_p(15, 41)}, {14, 14}, {0.6F, 0.6F}, {0.95F, 0.95F}, {101, 202});
    // 4. B=4 T=0 mixed lengths
    run_s6d4_parity("B4_T0_mix", 4U, {mk_p(9, 1), mk_p(12, 7), mk_p(15, 13), mk_p(10, 19)}, {10, 10, 10, 10}, {0, 0, 0, 0}, {1, 1, 1, 1}, {1, 2, 3, 4});
    // 5. B=4 T=0.6 top_p=0.95 distinct seeds/lengths
    run_s6d4_parity("B4_T06_pos_coupled", 4U, {mk_p(9, 2), mk_p(13, 11), mk_p(11, 23), mk_p(15, 37)}, {10, 10, 10, 10}, {0.6F, 0.6F, 0.6F, 0.6F}, {0.95F, 0.95F, 0.95F, 0.95F}, {11, 22, 33, 44});
    // 6. Mixed budgets (slot 0 hits max_new_tokens=3 mid-verify while slot 1 continues to 12)
    run_s6d4_parity("B2_mixed_budget", 2U, {mk_p(12, 5), mk_p(14, 17)}, {3, 12}, {0, 0}, {1, 1}, {1, 1});
    // 7. Hybrid ContextCopy (slot 0 repeated pattern) + DSpark (slot 1 non-repeating)
    {
      std::vector<std::int32_t> rep_p = {10, 20, 30, 40, 50, 10, 20, 30, 40, 50, 10, 20, 30, 40};
      run_s6d4_parity("B2_CC_plus_DSpark", 2U, {rep_p, mk_p(14, 55)}, {12, 12}, {0, 0}, {1, 1}, {1, 2}, false, true);
    }
    // 8. OMLX_M5_DISABLE_DSV41_BATCH_MTP=1 fallback parity
    run_s6d4_parity("B2_DISABLE_FALLBACK", 2U, {mk_p(12, 5), mk_p(15, 9)}, {10, 10}, {0, 0}, {1, 1}, {1, 1}, true, true);
    }
  }

  // Section 16: Stage S6-B Deterministic ConfidenceCut + ContextCopy Hybrid Drafting
  {
    // 16a. Dsv41ContextCopy core mechanics: threshold, newest-wins, wide arming, quiet cooldown
    {
      detail::Dsv41ContextCopy cc;
      std::vector<std::int32_t> hist = {
          1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
          50, 51, 52, 53, 54, 55, 56, 57,
          99, 98, 97, 96,
      };
      // Append 11-token repeat (< 12 enter_match) -> must NOT propose
      for (std::int32_t i = 2; i <= 12; ++i) hist.push_back(i);
      require(cc.init_or_sync(hist), "S6-B ContextCopy initial build should return true");
      require(!cc.init_or_sync(hist), "S6-B ContextCopy matching sync should be O(1) false");
      require(cc.propose(5U, 7U).tokens.empty(), "S6-B <12 match must not propose");

      // Now prepend a 12-token match at tail (1..12)
      std::vector<std::int32_t> hist12 = {
          1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
          50, 51, 52, 53, 54, 55, 56, 57,
          99, 98, 97, 96,
          1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
      };
      require(cc.init_or_sync(hist12), "S6-B rebuild expected");
      auto p1 = cc.propose(5U, 7U);
      require(p1.tokens.size() == 5U && !p1.is_wide && p1.match_len == 12U,
              "S6-B expected narrow=5 match=12 proposal");
      require(p1.tokens == std::vector<std::int32_t>({50, 51, 52, 53, 54}),
              "S6-B unexpected narrow copy tokens");

      // Newest-wins tie-break: insert second identical 24-token span with different continuation
      std::vector<std::int32_t> tie_hist;
      std::vector<std::int32_t> pat(24);
      for (int i = 0; i < 24; ++i) pat[i] = 200 + i;
      tie_hist.insert(tie_hist.end(), pat.begin(), pat.end());
      for (int i = 0; i < 8; ++i) tie_hist.push_back(300 + i);
      tie_hist.insert(tie_hist.end(), pat.begin(), pat.end());
      for (int i = 0; i < 8; ++i) tie_hist.push_back(400 + i);
      tie_hist.insert(tie_hist.end(), pat.begin(), pat.end());
      cc.reset();
      cc.init_or_sync(tie_hist);
      auto ptie = cc.propose(5U, 7U);
      require(ptie.tokens == std::vector<std::int32_t>({400, 401, 402, 403, 404}),
              "S6-B newest-wins tie-break failed");
      // Arm wide copy after full accept on match_len >= 16
      cc.observe(5U, 5U);
      auto pwide = cc.propose(5U, 7U);
      require(pwide.is_wide && pwide.tokens == std::vector<std::int32_t>({400, 401, 402, 403, 404, 405, 406}),
              "S6-B expected verbatim wide=7 copy after full accept");
      // Partial accept disarms wide copy
      cc.observe(3U, 7U);
      auto pnar = cc.propose(5U, 7U);
      require(!pnar.is_wide && pnar.tokens.size() == 5U, "S6-B partial accept should disarm wide");
      // 4 consecutive 0-accept rounds -> 8 quiet cycles
      for (int m = 0; m < 4; ++m) cc.observe(0U, 5U);
      require(cc.is_quiet(), "S6-B 4 misses must trigger quiet cooldown");
      for (int q_i = 0; q_i < 8; ++q_i) {
        require(cc.propose(5U, 7U).tokens.empty(), "S6-B quiet cycle must return empty");
      }
      require(!cc.is_quiet(), "S6-B cooldown should expire after 8 cycles");
      require(cc.propose(5U, 7U).tokens.size() == 5U, "S6-B should recover after cooldown");
      // Incremental append_committed
      const std::vector<std::int32_t> add = {400, 401};
      cc.append_committed(add);
      require(cc.size() == tie_hist.size() + 2U, "S6-B append_committed size mismatch");
      std::cout << "[unit] S6-B Dsv41ContextCopy mechanics (threshold/newest/wide/cooldown): PASS\n";
    }

    // 16b. SpecController isolated ConfidenceCut + EMA arbitration (Qwen untouched)
    {
      detail::SpecControllerConfig sc{};
      sc.mode = detail::SpecSearchMode::Auto;
      sc.max_draft_tokens = 5U;
      sc.max_slots = 1U;
      sc.hidden_size = 5120U;
      sc.num_layers = 40U;
      sc.num_experts = 384U;
      sc.experts_per_token = 6U;
      sc.is_deepseek_v41_dspark = true;
      sc.dsv41_confidence_threshold = 0.60;
      detail::AdaptiveSpecController ctrl(sc);

      const std::array<float, 5> c_low{0.40F, 0.99F, 0.99F, 0.99F, 0.99F};
      const std::uint32_t dk_low = ctrl.choose_dsv41_confidence_depth(c_low, 5U);
      require(dk_low == 1U, "S6-B conf cut floor=1 failed got=" + std::to_string(dk_low));
      // Cost-aware picker may look past a borderline step if step >= step_floor (0.558) and reach >= hard_reach_floor (0.42)
      const std::array<float, 5> c_recover{0.58F, 0.99F, 0.99F, 0.99F, 0.99F};
      const std::uint32_t dk_rec = ctrl.choose_dsv41_confidence_depth(c_recover, 5U);
      require(dk_rec >= 2U && dk_rec <= 5U, "S6-B cost-aware recover failed got=" + std::to_string(dk_rec));
      // Weak tail drops below step_floor (0.558) -> cost-aware picker cuts cleanly
      const std::array<float, 5> c_drop{0.92F, 0.85F, 0.25F, 0.95F, 0.95F};
      const std::uint32_t dk_drop = ctrl.choose_dsv41_confidence_depth(c_drop, 5U);
      require(dk_drop >= 1U && dk_drop <= 2U, "S6-B conf cut weak tail failed got=" + std::to_string(dk_drop));
      const std::array<float, 5> c_hi{0.98F, 0.98F, 0.98F, 0.98F, 0.98F};
      require(ctrl.choose_dsv41_confidence_depth(c_hi, 5U) == 5U, "S6-B conf cut hi=5 failed");
      require(ctrl.allow_dsv41_context_copy(0U, 5U, 12U, 5U), "S6-B initial CC probe should be allowed");
      require(!ctrl.allow_dsv41_context_copy(0U, 4U, 12U, 5U), "S6-B short CC must be rejected");
      for (int i = 0; i < 4; ++i) ctrl.observe_dsv41_hybrid_round(0U, true, 5U, 0U, 5U, 0.0, 35.0);
      require(!ctrl.allow_dsv41_context_copy(0U, 5U, 30U, 5U), "S6-B CC cooldown must block");
      for (int i = 0; i < 8; ++i) ctrl.observe_dsv41_hybrid_round(0U, false, 5U, 5U, 5U, 2.8, 35.0);
      require(ctrl.allow_dsv41_context_copy(0U, 5U, 30U, 5U), "S6-B strong match after cooldown should re-allow");
      std::cout << "[unit] S6-B SpecController cost-aware ConfidenceCut + EMA arbitration: PASS\n";
    }

    // 16c. Tiny4L End-to-End Lossless Hybrid Test (T=0 & T=0.6 PositionCoupledV1 + Engine TaskImpl)
    {
      LoadOptions h_opts;
      h_opts.model_dir = (cleanup.dir / "tiny_ced").string();
      h_opts.max_concurrency = 1;
      h_opts.max_context = 128;
      h_opts.sampling_contract = "position_coupled_v1";
      h_opts.path_overrides["kernel_directory"] = kernel_dir.string();
      h_opts.speculative.backend = SpeculativeBackend::mtp;

      // Repeating 16-token pattern exercises ContextCopy hits + DSpark fallback transitions
      std::vector<std::int32_t> rep_prompt;
      for (int i = 0; i < 16; ++i) rep_prompt.push_back(3 + (i % 13));
      for (int i = 0; i < 8; ++i) rep_prompt.push_back(20 + (i % 11));
      for (int i = 0; i < 16; ++i) rep_prompt.push_back(3 + (i % 13));

      const SamplingSpec greedy{.temperature = 0.0F, .top_p = 1.0F};
      const SamplingSpec sp06{.temperature = 0.6F, .top_p = 0.95F, .seed = 123ULL};

      std::vector<std::int32_t> ref_ar0;
      {
        DeepSeekV41Backend be_h(h_opts);
        const auto ar0 = be_h.bench_prefill_and_decode(rep_prompt, 14U, false, 16U, greedy);
        const auto mtp0 = be_h.bench_prefill_and_decode(rep_prompt, 14U, true, 16U, greedy);
        require(ar0.output_tokens == mtp0.output_tokens,
                "S6-B Tiny4L T=0 AR vs Hybrid(ConfidenceCut+ContextCopy) mismatch");
        const auto mtp0_warm = be_h.bench_prefill_and_decode(rep_prompt, 14U, true, 16U, greedy);
        require(mtp0_warm.output_tokens == mtp0.output_tokens,
                "S6-B Tiny4L T=0 cold vs warm Hybrid mismatch");
        const auto ar06 = be_h.bench_prefill_and_decode(rep_prompt, 14U, false, 16U, sp06);
        const auto mtp06 = be_h.bench_prefill_and_decode(rep_prompt, 14U, true, 16U, sp06);
        require(ar06.output_tokens == mtp06.output_tokens,
                "S6-B Tiny4L T=0.6 PositionCoupledV1 AR vs Hybrid mismatch");
        ref_ar0 = ar0.output_tokens;
        std::cout << "[unit] S6-B Tiny4L Hybrid (steps=14 cc_rounds=" << mtp0.context_copy_rounds
                  << " cc_acc=" << mtp0.context_copy_accepted << "/" << mtp0.context_copy_proposed
                  << ") T=0 & T=0.6 PositionCoupledV1: EXACT MATCH\n";
      }
      {
        setenv("OMLX_M5_DISABLE_DSV41_CONTEXT_COPY", "1", 1);
        DeepSeekV41Backend be_nocc(h_opts);
        const auto mtp_nocc = be_nocc.bench_prefill_and_decode(rep_prompt, 14U, true, 16U, greedy);
        unsetenv("OMLX_M5_DISABLE_DSV41_CONTEXT_COPY");
        require(mtp_nocc.output_tokens == ref_ar0, "S6-B DISABLE_CONTEXT_COPY=1 T=0 mismatch");
        require(mtp_nocc.context_copy_rounds == 0ULL, "S6-B DISABLE_CONTEXT_COPY=1 must have 0 cc_rounds");
      }
      {
        setenv("OMLX_M5_DISABLE_DSV41_CONFIDENCE_CUT", "1", 1);
        DeepSeekV41Backend be_nocut(h_opts);
        const auto mtp_nocut = be_nocut.bench_prefill_and_decode(rep_prompt, 14U, true, 16U, greedy);
        unsetenv("OMLX_M5_DISABLE_DSV41_CONFIDENCE_CUT");
        require(mtp_nocut.output_tokens == ref_ar0, "S6-B DISABLE_CONFIDENCE_CUT=1 T=0 mismatch");
      }
      {
        auto eng_h = Engine::create(h_opts);
        SubmitRequest sr;
        sr.prompt_tokens = rep_prompt;
        sr.max_new_tokens = 14;
        sr.sampling = greedy;
        const auto res = run_eng_sync(*eng_h, sr);
        require(res.size() == 14U, "S6-B Engine TaskImpl emitted unexpected token count");
        for (std::size_t i = 0; i < 14U; ++i) {
          require(res[i] == ref_ar0[i],
                  "S6-B Engine TaskImpl T=0 mismatch at idx=" + std::to_string(i));
        }
        std::cout << "[unit] S6-B Engine TaskImpl + rollback switches: PASS\n";
      }

      // 16d. S6-B telemetry U(M)/bytes, max_context fail-closed guard, and bench_prefill_buckets
      {
        DeepSeekV41Backend be_tel(h_opts);
        const auto m_tel = be_tel.bench_prefill_and_decode(rep_prompt, 12U, true, 16U, greedy);
        require(m_tel.spec_rounds > 0ULL, "S6-B telemetry spec_rounds must be > 0");
        require(m_tel.verify_unique_experts_sum > 0.0,
                "S6-B telemetry verify_unique_experts_sum must be > 0");
        require(m_tel.verify_read_bytes_total > m_tel.verify_routed_bytes_total &&
                    m_tel.verify_routed_bytes_total > 0ULL,
                "S6-B telemetry verify read/routed bytes must be positive");
        std::uint64_t k_sum = 0ULL, m_sum = 0ULL;
        for (auto c : m_tel.k_hist) k_sum += c;
        for (auto c : m_tel.m_hist) m_sum += c;
        require(k_sum == m_tel.spec_rounds && m_sum == m_tel.spec_rounds,
                "S6-B telemetry k_hist/m_hist must sum to spec_rounds");

        // Fail-closed max_context overflow guard (must throw std::out_of_range, never corrupt heap)
        std::vector<std::int32_t> too_long(160U, 5);
        bool caught_oob = false;
        try {
          static_cast<void>(be_tel.bench_prefill_and_decode(too_long, 2U, false, 32U, greedy));
        } catch (const std::out_of_range &) {
          caught_oob = true;
        }
        require(caught_oob, "S6-B max_context overflow must throw std::out_of_range");

        const auto pb = be_tel.bench_prefill_buckets(rep_prompt, 16U);
        require(pb.prompt_len == rep_prompt.size() && pb.unprofiled_prefill_ms > 0.0 &&
                    pb.mid_chunk.valid && pb.last_chunk.valid,
                "S6-B bench_prefill_buckets invalid report on Tiny4L");
        std::cout << "[unit] S6-B telemetry (rounds=" << m_tel.spec_rounds
                  << " avg_U=" << (m_tel.verify_unique_experts_sum / m_tel.spec_rounds)
                  << "), max_context guard & prefill-buckets: PASS\n";
      }
    }
  }

  // 16e. S6-C-2e mivt_moe_decode V5 t3 direct 763B-shape kernel parity
  @autoreleasepool {
    struct MivtTestDecodeGateUpParams {
      std::uint32_t num_active, nt, kt, kt_groups, n_dim, padded_k;
      std::uint64_t expert_stride_u32;
      std::uint32_t osign_stride_bytes, w2_isign_stride_bytes, inter_blocks;
      float swiglu_limit;
    };
    struct MivtTestDecodeDownParams {
      std::uint32_t top_k, nt, kt, kt_groups, n_dim, padded_k;
      std::uint64_t expert_stride_u32;
      std::uint32_t osign_stride_bytes, mid_xsum_blocks, has_shared, has_residual;
    };
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    require(dev != nil, "S6-C-2e Metal device unavailable");
    id<MTLCommandQueue> q = [dev newCommandQueue];
    require(q != nil, "S6-C-2e Metal queue unavailable");
    NSError *err = nil;
    NSString *lib_path = [NSString
        stringWithUTF8String:(kernel_dir / "omlx_m5_mivt_moe_decode.metallib")
                                 .c_str()];
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:lib_path]
                                          error:&err];
    require(lib != nil, "S6-C-2e failed to load omlx_m5_mivt_moe_decode.metallib");
    auto mk_pso = [&](const char *name) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn =
          [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
      require(fn != nil, std::string("S6-C-2e missing kernel: ") + name);
      NSError *perr = nil;
      id<MTLComputePipelineState> pso =
          [dev newComputePipelineStateWithFunction:fn error:&perr];
      require(pso != nil, std::string("S6-C-2e PSO creation failed: ") + name);
      return pso;
    };
    id<MTLComputePipelineState> pso_gu_v3 =
        mk_pso("omlx_m5_mivt_moe_gate_up_swiglu_decode_v3_t3");
    id<MTLComputePipelineState> pso_gu_v5 =
        mk_pso("omlx_m5_mivt_moe_gate_up_swiglu_decode_v5_128t_t3");
    id<MTLComputePipelineState> pso_dn_v3 =
        mk_pso("omlx_m5_mivt_moe_down_reduce_decode_v3_t3");
    id<MTLComputePipelineState> pso_dn_v5 =
        mk_pso("omlx_m5_mivt_moe_down_reduce_decode_v5_flat24_96t_t3");

    constexpr std::uint32_t kTopK = 6U;
    constexpr std::uint32_t kNumE = 6U;
    constexpr std::uint32_t kDim = 5120U;
    constexpr std::uint32_t kInter = 2304U;
    constexpr std::uint32_t kNtGu = kInter / 16U;     // 144
    constexpr std::uint32_t kKtGrpGu = kDim / 64U;    // 80
    constexpr std::uint32_t kNtDn = kDim / 16U;       // 320
    constexpr std::uint32_t kKtGrpDn = kInter / 64U;  // 36
    constexpr std::uint32_t kInterBlks = kInter / 64U;
    constexpr std::uint64_t kWG = 6ULL;
    constexpr std::uint64_t kStrideGu = kNtGu * kKtGrpGu * kWG * 16ULL;
    constexpr std::uint64_t kStrideDn = kNtDn * kKtGrpDn * kWG * 16ULL;

    std::mt19937 rng(20261221U);
    std::uniform_real_distribution<float> dist_x(-0.5F, 0.5F);
    std::uniform_real_distribution<float> dist_rs(0.01F, 0.04F);
    std::uniform_real_distribution<float> dist_rw(0.05F, 0.30F);
    auto mk_shared = [&](std::size_t bytes) -> id<MTLBuffer> {
      id<MTLBuffer> b = [dev newBufferWithLength:bytes
                                         options:MTLResourceStorageModeShared];
      require(b != nil, "S6-C-2e buffer allocation failed");
      return b;
    };
    auto fill_u32 = [&](id<MTLBuffer> b, std::size_t n) {
      auto *p = static_cast<std::uint32_t *>([b contents]);
      for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t v = rng();
        p[i] = (v == 0U) ? 0xA55A3CC3U : v;
      }
    };
    auto fill_f16 = [&](id<MTLBuffer> b, std::size_t n) {
      auto *p = static_cast<_Float16 *>([b contents]);
      for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<_Float16>(dist_rs(rng));
    };
    auto fill_u8 = [&](id<MTLBuffer> b, std::size_t n) {
      auto *p = static_cast<std::uint8_t *>([b contents]);
      for (std::size_t i = 0; i < n; ++i) p[i] = static_cast<std::uint8_t>(rng() & 0xFFU);
    };
    auto fill_f32 = [&](id<MTLBuffer> b, std::size_t n) {
      auto *p = static_cast<float *>([b contents]);
      for (std::size_t i = 0; i < n; ++i) p[i] = dist_x(rng);
    };

    const std::size_t gu_words_n = kNumE * kStrideGu;
    const std::size_t dn_words_n = kNumE * kStrideDn;
    id<MTLBuffer> w1_w = mk_shared(gu_words_n * 4U); fill_u32(w1_w, gu_words_n);
    id<MTLBuffer> w3_w = mk_shared(gu_words_n * 4U); fill_u32(w3_w, gu_words_n);
    id<MTLBuffer> w2_w = mk_shared(dn_words_n * 4U); fill_u32(w2_w, dn_words_n);
    id<MTLBuffer> w1_rs = mk_shared(kNumE * kInter * 2U); fill_f16(w1_rs, kNumE * kInter);
    id<MTLBuffer> w3_rs = mk_shared(kNumE * kInter * 2U); fill_f16(w3_rs, kNumE * kInter);
    id<MTLBuffer> w2_rs = mk_shared(kNumE * kDim * 2U); fill_f16(w2_rs, kNumE * kDim);
    id<MTLBuffer> w1_os = mk_shared(kNumE * (kInter / 8U)); fill_u8(w1_os, kNumE * (kInter / 8U));
    id<MTLBuffer> w3_os = mk_shared(kNumE * (kInter / 8U)); fill_u8(w3_os, kNumE * (kInter / 8U));
    id<MTLBuffer> w2_os = mk_shared(kNumE * (kDim / 8U)); fill_u8(w2_os, kNumE * (kDim / 8U));
    id<MTLBuffer> w2_is = mk_shared(kNumE * (kInter / 8U)); fill_u8(w2_is, kNumE * (kInter / 8U));
    id<MTLBuffer> x_rot = mk_shared(kDim * 4U); fill_f32(x_rot, kDim);
    id<MTLBuffer> xsum = mk_shared(64U);
    {
      float xs = 0.0F;
      const auto *xp = static_cast<const float *>([x_rot contents]);
      for (std::uint32_t i = 0; i < kDim; ++i) xs += xp[i];
      static_cast<float *>([xsum contents])[0] = xs;
    }
    id<MTLBuffer> eids = mk_shared(kTopK * 4U);
    id<MTLBuffer> rw = mk_shared(kTopK * 4U);
    {
      auto *ep = static_cast<std::uint32_t *>([eids contents]);
      auto *rp = static_cast<float *>([rw contents]);
      for (std::uint32_t i = 0; i < kTopK; ++i) {
        ep[i] = i;
        rp[i] = dist_rw(rng);
      }
    }
    id<MTLBuffer> mid_v3 = mk_shared(kTopK * kInter * 4U);
    id<MTLBuffer> mid_v5 = mk_shared(kTopK * kInter * 4U);
    id<MTLBuffer> mxs_v3 = mk_shared(kTopK * kInterBlks * 4U);
    id<MTLBuffer> mxs_v5 = mk_shared(kTopK * kInterBlks * 4U);
    id<MTLBuffer> mxs_scalar = mk_shared(kTopK * 4U);
    id<MTLBuffer> shared_out = mk_shared(kDim * 4U); fill_f32(shared_out, kDim);
    id<MTLBuffer> residual = mk_shared(kDim * 4U); fill_f32(residual, kDim);
    id<MTLBuffer> y_v3_a = mk_shared(kDim * 4U);
    id<MTLBuffer> y_v5_a = mk_shared(kDim * 4U);
    id<MTLBuffer> y_v3_b = mk_shared(kDim * 4U);
    id<MTLBuffer> y_v5_b = mk_shared(kDim * 4U);

    MivtTestDecodeGateUpParams gp{
        kTopK, kNtGu, kDim / 16U, kKtGrpGu, kInter, kDim,
        kStrideGu, kInter / 8U, kInter / 8U, kInterBlks, 10.0F,
    };
    MivtTestDecodeDownParams dp_a{
        kTopK, kNtDn, kInter / 16U, kKtGrpDn, kDim, kInter,
        kStrideDn, kDim / 8U, kInterBlks, 1U, 1U,
    };
    MivtTestDecodeDownParams dp_b{
        kTopK, kNtDn, kInter / 16U, kKtGrpDn, kDim, kInter,
        kStrideDn, kDim / 8U, 0U, 0U, 0U,
    };

    auto run_gu = [&](id<MTLComputePipelineState> pso, NSUInteger tg_t,
                      id<MTLBuffer> mrot, id<MTLBuffer> mxs) {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:w1_w offset:0 atIndex:0];
      [enc setBuffer:w1_rs offset:0 atIndex:1];
      [enc setBuffer:w1_os offset:0 atIndex:2];
      [enc setBuffer:w3_w offset:0 atIndex:3];
      [enc setBuffer:w3_rs offset:0 atIndex:4];
      [enc setBuffer:w3_os offset:0 atIndex:5];
      [enc setBuffer:w2_is offset:0 atIndex:6];
      [enc setBuffer:x_rot offset:0 atIndex:7];
      [enc setBuffer:xsum offset:0 atIndex:8];
      [enc setBuffer:eids offset:0 atIndex:9];
      [enc setBuffer:mrot offset:0 atIndex:10];
      [enc setBuffer:mxs offset:0 atIndex:11];
      [enc setBytes:&gp length:sizeof(gp) atIndex:12];
      [enc dispatchThreadgroups:MTLSizeMake(kInterBlks * kTopK, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tg_t, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      require([cb error] == nil, "S6-C-2e GU GPU fault");
    };
    run_gu(pso_gu_v3, 256, mid_v3, mxs_v3);
    run_gu(pso_gu_v5, 128, mid_v5, mxs_v5);

    {
      const auto *mp = static_cast<const float *>([mxs_v3 contents]);
      auto *sp = static_cast<float *>([mxs_scalar contents]);
      for (std::uint32_t s = 0; s < kTopK; ++s) {
        float acc = 0.0F;
        for (std::uint32_t b = 0; b < kInterBlks; ++b) acc += mp[s * kInterBlks + b];
        sp[s] = acc;
      }
    }
    auto run_dn = [&](id<MTLComputePipelineState> pso, NSUInteger tg_t,
                      const MivtTestDecodeDownParams &dp, id<MTLBuffer> mxs_buf,
                      id<MTLBuffer> yout) {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:w2_w offset:0 atIndex:0];
      [enc setBuffer:w2_rs offset:0 atIndex:1];
      [enc setBuffer:w2_os offset:0 atIndex:2];
      [enc setBuffer:mid_v3 offset:0 atIndex:3];
      [enc setBuffer:mxs_buf offset:0 atIndex:4];
      [enc setBuffer:eids offset:0 atIndex:5];
      [enc setBuffer:rw offset:0 atIndex:6];
      [enc setBuffer:shared_out offset:0 atIndex:7];
      [enc setBuffer:residual offset:0 atIndex:8];
      [enc setBuffer:yout offset:0 atIndex:9];
      [enc setBytes:&dp length:sizeof(dp) atIndex:10];
      [enc dispatchThreadgroups:MTLSizeMake(kNtDn, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tg_t, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      require([cb error] == nil, "S6-C-2e DN GPU fault");
    };
    run_dn(pso_dn_v3, 192, dp_a, mxs_v3, y_v3_a);
    run_dn(pso_dn_v5, 96, dp_a, mxs_v3, y_v5_a);
    run_dn(pso_dn_v3, 192, dp_b, mxs_scalar, y_v3_b);
    run_dn(pso_dn_v5, 96, dp_b, mxs_scalar, y_v5_b);

    auto cmp = [&](id<MTLBuffer> a, id<MTLBuffer> b, std::size_t n) {
      const auto *pa = static_cast<const float *>([a contents]);
      const auto *pb = static_cast<const float *>([b contents]);
      std::vector<float> va(pa, pa + n), vb(pb, pb + n);
      float mx = 0.0F;
      for (std::size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(va[i] - vb[i]));
      return std::pair<double, float>(cosine_sim(va, vb), mx);
    };
    const auto [gu_cos, gu_max] = cmp(mid_v3, mid_v5, kTopK * kInter);
    const auto [gxs_cos, gxs_max] = cmp(mxs_v3, mxs_v5, kTopK * kInterBlks);
    const auto [dna_cos, dna_max] = cmp(y_v3_a, y_v5_a, kDim);
    const auto [dnb_cos, dnb_max] = cmp(y_v3_b, y_v5_b, kDim);
    require(gu_cos >= 0.9999999 && gu_max <= 1.0e-4F,
            "S6-C-2e GU v5 parity failed cos=" + std::to_string(gu_cos) +
                " max=" + std::to_string(gu_max));
    require(gxs_cos >= 0.9999999 && gxs_max <= 1.0e-4F,
            "S6-C-2e GU xsum v5 parity failed cos=" + std::to_string(gxs_cos) +
                " max=" + std::to_string(gxs_max));
    require(dna_cos >= 0.9999999 && dna_max <= 1.0e-4F,
            "S6-C-2e DN-A v5 parity failed cos=" + std::to_string(dna_cos) +
                " max=" + std::to_string(dna_max));
    require(dnb_cos >= 0.9999999 && dnb_max <= 1.0e-4F,
            "S6-C-2e DN-B v5 parity failed cos=" + std::to_string(dnb_cos) +
                " max=" + std::to_string(dnb_max));
    std::cout << "[unit] S6-C-2e MIVT t3 V5 parity (763B shape): gu_cos="
              << gu_cos << " gu_max=" << gu_max << " gxs_max=" << gxs_max
              << " dnA_cos=" << dna_cos << " dnA_max=" << dna_max
              << " dnB_cos=" << dnb_cos << " dnB_max=" << dnb_max << ": PASS\n";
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

  // S3-C: temp=0.6 PositionCoupledV1 16-token lossless check (AR vs MTP)
  const SamplingSpec sp06{.temperature = 0.6F, .top_p = 0.95F, .seed = 42ULL};
  const auto m_ar_t06 = be.bench_prefill_and_decode(p1, 16, false, 64, sp06);
  const auto m_mtp_t06 = be.bench_prefill_and_decode(p1, 16, true, 64, sp06);
  std::int64_t first_mtp_temp06_diff_idx = -1;
  const std::size_t cmp_t06 =
      std::min(m_ar_t06.output_tokens.size(), m_mtp_t06.output_tokens.size());
  for (std::size_t i = 0; i < cmp_t06; ++i) {
    if (m_mtp_t06.output_tokens[i] != m_ar_t06.output_tokens[i]) {
      first_mtp_temp06_diff_idx = static_cast<std::int64_t>(i);
      break;
    }
  }
  if (first_mtp_temp06_diff_idx < 0 &&
      m_mtp_t06.output_tokens.size() < m_ar_t06.output_tokens.size()) {
    first_mtp_temp06_diff_idx = static_cast<std::int64_t>(m_mtp_t06.output_tokens.size());
  }
  const bool mtp_temp06_matches_ar =
      (m_mtp_t06.output_tokens.size() >= m_ar_t06.output_tokens.size()) &&
      (first_mtp_temp06_diff_idx < 0);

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
      {"ar_t06_16_tokens", m_ar_t06.output_tokens},
      {"mtp_t06_16_tokens", m_mtp_t06.output_tokens},
      {"mtp_temp06_matches_ar", mtp_temp06_matches_ar},
      {"first_mtp_temp06_diff_idx", first_mtp_temp06_diff_idx},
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
  require(mtp_temp06_matches_ar, "763B DSpark MTP vs AR temp=0.6 PositionCoupledV1 mismatch!");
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
                            bool use_mtp,
                            std::uint32_t max_docs = 0U,
                            std::uint32_t chunk_size = 0U) {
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

  const std::size_t n_cases =
      (max_docs > 0U && max_docs < docs.size()) ? max_docs : docs.size();
  Json cases = Json::array();
  for (std::size_t i = 0; i < n_cases; ++i) {
    const auto &prompt = docs[i].tokens;
    const auto m =
        be.bench_prefill_and_decode(prompt, max_new_tokens, use_mtp, chunk_size);
    cases.push_back({
        {"case_idx", i},
        {"prompt_len", prompt.size()},
        {"prefill_ms", m.prefill_ms},
        {"prefill_tok_s", (prompt.size() * 1000.0) / std::max(1.0e-3, m.prefill_ms)},
        {"decode_ms", m.decode_ms},
        {"output_tokens", m.output_tokens},
    });
    std::cout << "[gen] case " << i << " prompt_len=" << prompt.size()
              << " prefill_ms=" << m.prefill_ms
              << " tok/s=" << (prompt.size() * 1000.0) / std::max(1.0e-3, m.prefill_ms)
              << " decode_ms=" << m.decode_ms << "\n";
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
  const auto b1_ar = be.bench_prefill_and_decode(seed_prompt, 64, false, 0U);
  // 2. B=1 Decode (DSpark 3L MTP ON, 64 steps)
  const auto b1_mtp = be.bench_prefill_and_decode(seed_prompt, 64, true, 0U);

  // 3. B=2 Concurrent Decode
  const auto b2 = be.bench_batched_decode(2, seed_prompt, 32, false, 0U);
  static_cast<void>(be.trim_cache(0ULL));

  // 4. B=4 Concurrent Decode
  const auto b4 = be.bench_batched_decode(4, seed_prompt, 32, false, 0U);
  static_cast<void>(be.trim_cache(0ULL));

  // 5. Cold Prefill 2K / 8K / 32K / 128K
  Json prefill_j = Json::array();
  for (std::uint32_t plen : {2048U, 8192U, 32768U, 131072U}) {
    std::vector<std::int32_t> pbuf(plen);
    for (std::uint32_t i = 0; i < plen; ++i) {
      pbuf[i] = static_cast<std::int32_t>(100 + (i % 9000));
    }
    const auto pm = be.bench_prefill_and_decode(pbuf, 1, false, 0U);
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
                   bool skip_long_prefill = false,
                   bool prefill_only = false,
                   bool no_profile = false,
                   bool only_128k = false,
                   std::uint32_t chunk_size_opt = 0U) {
  const std::uint32_t n_rep = std::max(1U, repeats);
  const std::uint32_t ar12_steps = (decode_steps > 0U) ? decode_steps : 12U;
  const std::uint32_t ar512_steps = (decode_steps > 0U) ? decode_steps : 16U;
  const std::uint32_t mtp12_steps = (decode_steps > 0U) ? std::max(decode_steps, 64U) : 24U;
  const std::uint32_t mtp512_steps = (decode_steps > 0U) ? std::max(decode_steps, 64U) : 32U;
  const std::uint32_t b_steps = (decode_steps > 0U) ? decode_steps : 16U;

  const auto vm0 = sample_vm_counters();
  LoadOptions opts;
  opts.model_dir = model_dir.string();
  opts.max_concurrency = only_128k ? 1 : 4;
  opts.max_context = only_128k ? 135168 : 40960;
  opts.sampling_contract = "position_coupled_v1";
  opts.path_overrides["kernel_directory"] = kernel_dir.string();
  if (!no_profile) {
    opts.path_overrides["profile"] = "1";
  }
  opts.speculative.backend = SpeculativeBackend::mtp;
  DeepSeekV41Backend be(opts);

  const std::size_t kNeedTokens = only_128k ? 131072U : 33280U;
  std::vector<std::int32_t> corpus;
  corpus.reserve(kNeedTokens + 1024U);
  if (!tokens_bin.empty()) {
    const auto docs = load_tokens_bin(tokens_bin);
    while (corpus.size() < kNeedTokens && !docs.empty()) {
      for (const auto &d : docs) {
        if (corpus.size() >= kNeedTokens) break;
        corpus.insert(corpus.end(), d.tokens.begin(), d.tokens.end());
      }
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
  auto run_median_prefill = [&](std::function<DeepSeekV41StepMetrics()> fn,
                                Json &runs_out) -> DeepSeekV41StepMetrics {
    std::vector<std::pair<double, std::size_t>> order;
    std::vector<DeepSeekV41StepMetrics> all;
    all.reserve(n_rep);
    runs_out = Json::array();
    for (std::uint32_t r = 0; r < n_rep; ++r) {
      auto m = fn();
      runs_out.push_back({
          {"prefill_ms", m.prefill_ms},
          {"decode_ms", m.decode_ms},
          {"tokens_emitted", m.tokens_emitted},
          {"output_tokens", m.output_tokens},
      });
      order.emplace_back(m.prefill_ms, all.size());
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
    const double d_rounds = static_cast<double>(std::max<std::uint64_t>(1ULL, m.spec_rounds));
    const double dspark_rounds = static_cast<double>(std::max<std::uint64_t>(
        1ULL, m.spec_rounds > m.context_copy_rounds ? (m.spec_rounds - m.context_copy_rounds) : 0ULL));
    Json k_hist_j = Json::object();
    for (int k = 1; k <= 7; ++k) k_hist_j["k" + std::to_string(k)] = m.k_hist[static_cast<std::size_t>(k)];
    Json m_hist_j = Json::object();
    for (int mv = 2; mv <= 8; ++mv) m_hist_j["m" + std::to_string(mv)] = m.m_hist[static_cast<std::size_t>(mv)];
    Json j{
        {"prompt_len", plen},
        {"prefill_ms", m.prefill_ms},
        {"prefill_tok_s", (plen * 1000.0) / std::max(1.0e-3, m.prefill_ms)},
        {"decode_ms", m.decode_ms},
        {"decode_tok_s", (emitted_dec * 1000.0) / std::max(1.0e-3, m.decode_ms)},
        {"draft_ms", m.draft_ms},
        {"draft_avg_ms", (m.spec_rounds > m.context_copy_rounds) ? (m.draft_ms / dspark_rounds) : 0.0},
        {"verify_ms", m.verify_ms},
        {"verify_avg_ms", (m.spec_rounds > 0ULL) ? (m.verify_ms / d_rounds) : 0.0},
        {"verify_gb_s", (m.verify_ms > 1.0e-3) ? ((static_cast<double>(m.verify_read_bytes_total) * 1.0e-9) / (m.verify_ms * 1.0e-3)) : 0.0},
        {"verify_routed_gb_s", (m.verify_ms > 1.0e-3) ? ((static_cast<double>(m.verify_routed_bytes_total) * 1.0e-9) / (m.verify_ms * 1.0e-3)) : 0.0},
        {"spec_rounds", m.spec_rounds},
        {"tokens_per_round", (m.spec_rounds > 0ULL) ? (static_cast<double>(m.draft_accepted + m.spec_rounds) / d_rounds) : 0.0},
        {"avg_unique_experts", (m.spec_rounds > 0ULL) ? (m.verify_unique_experts_sum / d_rounds) : 0.0},
        {"k_hist", k_hist_j},
        {"m_hist", m_hist_j},
        {"tokens_emitted", m.tokens_emitted},
        {"draft_proposed", m.draft_proposed},
        {"draft_accepted", m.draft_accepted},
        {"accept_rate", m.draft_proposed > 0
                            ? static_cast<double>(m.draft_accepted) /
                                  static_cast<double>(m.draft_proposed)
                            : 0.0},
        {"context_copy_rounds", m.context_copy_rounds},
        {"context_copy_proposed", m.context_copy_proposed},
        {"context_copy_accepted", m.context_copy_accepted},
        {"context_copy_hit_rate", (m.spec_rounds > 0ULL) ? (static_cast<double>(m.context_copy_rounds) / d_rounds) : 0.0},
        {"context_copy_avg_accept_len", (m.context_copy_rounds > 0ULL) ? (static_cast<double>(m.context_copy_accepted) / static_cast<double>(m.context_copy_rounds)) : 0.0},
        {"profile", parse_prof(m)},
    };
    if (n_rep > 1U) j["runs"] = runs;
    return j;
  };
  auto pack_batched = [&](std::uint32_t bsz, std::uint32_t plen,
                          std::uint32_t steps,
                          const DeepSeekV41StepMetrics &m,
                          const Json &runs = Json::array()) -> Json {
    const double tot_dec = (m.tokens_emitted > bsz)
                               ? static_cast<double>(m.tokens_emitted - bsz)
                               : (static_cast<double>(bsz) * static_cast<double>(steps));
    Json j{
        {"batch_size", bsz},
        {"prompt_len", plen},
        {"decode_steps", steps},
        {"prefill_ms", m.prefill_ms},
        {"decode_ms", m.decode_ms},
        {"decode_tok_s", (tot_dec * 1000.0) / std::max(1.0e-3, m.decode_ms)},
        {"tokens_emitted", m.tokens_emitted},
        {"spec_rounds", m.spec_rounds},
        {"draft_proposed", m.draft_proposed},
        {"draft_accepted", m.draft_accepted},
        {"accept_rate", m.draft_proposed > 0ULL
                            ? static_cast<double>(m.draft_accepted) /
                                  static_cast<double>(m.draft_proposed)
                            : 0.0},
        {"profile", parse_prof(m)},
    };
    if (n_rep > 1U) j["runs"] = runs;
    return j;
  };

  // Warmup from tail slice so corpus[0..512] stays COLD for ctx512_cold!
  std::cout << "[s0-profile] warmup (tail ctx=64)...\n";
  static_cast<void>(be.bench_prefill_and_decode(slice(only_128k ? 0U : 32768U, 64U), 4U, false, 64U));

  const char *cenv = std::getenv("OMLX_M5_DSV41_PREFILL_CHUNK");
  const char *wenv = std::getenv("OMLX_M5_DISABLE_DSV41_WXA8_V2");
  const char *idx_env = std::getenv("OMLX_M5_DISABLE_DSV41_NAX_INDEXER");
  const char *csa_env = std::getenv("OMLX_M5_DISABLE_DSV41_NAX_CSA2");
  const char *bkt_env = std::getenv("OMLX_M5_DISABLE_DSV41_BUCKETIZE_SPLIT");

  if (only_128k) {
    Json r_128k;
    std::cout << "[s0-profile] ctx131072_prefill_ar (chunk=" << chunk_size_opt << ", reps=" << n_rep << ")...\n";
    const auto ctx128k = run_median_prefill([&] {
      return be.bench_prefill_and_decode(slice(0U, 131072U), 8U, false, chunk_size_opt);
    }, r_128k);
    const auto vm1 = sample_vm_counters();
    const Json rep = {
        {"mode", "s0-profile-128k"},
        {"max_concurrency", 1},
        {"max_context", 135168},
        {"chunk_size_opt", chunk_size_opt},
        {"repeats", n_rep},
        {"no_profile", no_profile},
        {"prefill_chunk_env", cenv ? std::string(cenv) : "auto"},
        {"disable_wxa8_v2_env", wenv ? std::string(wenv) : "0"},
        {"disable_nax_indexer_env", idx_env ? std::string(idx_env) : "0"},
        {"disable_nax_csa2_env", csa_env ? std::string(csa_env) : "0"},
        {"disable_bucketize_split_env", bkt_env ? std::string(bkt_env) : "0"},
        {"weight_resident_bytes", be.weight_resident_bytes()},
        {"weight_resident_gb", static_cast<double>(be.weight_resident_bytes()) / 1e9},
        {"engram_metal_bytes", be.engram_metal_bytes()},
        {"kv_cache_bytes", be.kv_cache_bytes()},
        {"kv_cache_mode", be.kv_cache_mode_name()},
        {"phys_footprint_gib", static_cast<double>(vm1.phys_footprint) / kGiB},
        {"compressions_delta", vm1.compressions - vm0.compressions},
        {"swapins_delta", vm1.swapins - vm0.swapins},
        {"probes", {
            {"ctx131072_prefill_ar", pack_probe(131072U, 8U, ctx128k, r_128k)},
        }},
    };
    std::cout << rep.dump(2) << "\n";
    if (!out_json.empty()) {
      std::ofstream o(out_json);
      o << rep.dump(2);
    }
    return 0;
  }

  Json r_ar12, r_mtp12, r_ar512c, r_mtp512c, r_ar512w, r_b2, r_b4, r_b2_mtp, r_b4_mtp, r_8k, r_32k;
  DeepSeekV41StepMetrics ctx12_ar{}, ctx12_mtp{}, ctx512_cold_ar{}, ctx512_cold_mtp{};
  DeepSeekV41StepMetrics ctx512_warm_ar{}, b2_m{}, b4_m{}, b2_mtp_m{}, b4_mtp_m{};
  if (!prefill_only) {
    std::cout << "[s0-profile] ctx12_ar & ctx12_mtp (max_conc=4, tail slice, reps=" << n_rep << ")...\n";
    ctx12_ar = run_median_probe([&] { return be.bench_prefill_and_decode(slice(32832U, 12U), ar12_steps, false, 64U); }, r_ar12);
    ctx12_mtp = run_median_probe([&] { return be.bench_prefill_and_decode(slice(32832U, 12U), mtp12_steps, true, 64U); }, r_mtp12);

    std::cout << "[s0-profile] ctx512_cold_ar & ctx512_cold_mtp...\n";
    ctx512_cold_ar = run_median_probe([&] { return be.bench_prefill_and_decode(slice(0U, 512U), ar512_steps, false, 0U); }, r_ar512c);
    ctx512_cold_mtp = run_median_probe([&] { return be.bench_prefill_and_decode(slice(0U, 512U), mtp512_steps, true, 0U); }, r_mtp512c);

    std::cout << "[s0-profile] ctx512_warm_ar...\n";
    ctx512_warm_ar = run_median_probe([&] { return be.bench_prefill_and_decode(slice(0U, 512U), ar512_steps, false, 0U); }, r_ar512w);

    std::cout << "[s0-profile] b2_ctx512 & b4_ctx512 (AR + MTP)...\n";
    b2_m = run_median_probe([&] { auto m = be.bench_batched_decode(2U, slice(0U, 512U), b_steps, false, 0U); static_cast<void>(be.trim_cache(0ULL)); return m; }, r_b2);
    b4_m = run_median_probe([&] { auto m = be.bench_batched_decode(4U, slice(0U, 512U), b_steps, false, 0U); static_cast<void>(be.trim_cache(0ULL)); return m; }, r_b4);
    b2_mtp_m = run_median_probe([&] { auto m = be.bench_batched_decode(2U, slice(0U, 512U), b_steps, true, 0U); static_cast<void>(be.trim_cache(0ULL)); return m; }, r_b2_mtp);
    b4_mtp_m = run_median_probe([&] { auto m = be.bench_batched_decode(4U, slice(0U, 512U), b_steps, true, 0U); static_cast<void>(be.trim_cache(0ULL)); return m; }, r_b4_mtp);
  } else {
    std::cout << "[s0-profile] prefill-only mode: skipping ctx12/ctx512/b2/b4 decode probes\n";
  }

  DeepSeekV41StepMetrics ctx8k{}, ctx32k{};
  if (!skip_long_prefill) {
    std::cout << "[s0-profile] ctx8192_prefill_ar (cold slice 512..8704, reps=" << n_rep << ")...\n";
    ctx8k = run_median_prefill([&] { return be.bench_prefill_and_decode(slice(512U, 8192U), 8U, false, 0U); }, r_8k);

    std::cout << "[s0-profile] ctx32768_prefill_ar (slice 0..32768, reps=" << n_rep << ")...\n";
    ctx32k = run_median_prefill([&] { return be.bench_prefill_and_decode(slice(0U, 32768U), 8U, false, 0U); }, r_32k);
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
      {"prefill_only", prefill_only},
      {"prefill_chunk_env", cenv ? std::string(cenv) : "auto(2048)"},
      {"disable_wxa8_v2_env", wenv ? std::string(wenv) : "0"},
      {"disable_nax_indexer_env", idx_env ? std::string(idx_env) : "0"},
      {"disable_nax_csa2_env", csa_env ? std::string(csa_env) : "0"},
      {"disable_bucketize_split_env", bkt_env ? std::string(bkt_env) : "0"},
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
          {"b2_ctx512_mtp", pack_batched(2U, 512U, b_steps, b2_mtp_m, r_b2_mtp)},
          {"b4_ctx512_mtp", pack_batched(4U, 512U, b_steps, b4_mtp_m, r_b4_mtp)},
          {"ctx8192_prefill_ar", pack_probe(8192U, 8U, ctx8k, r_8k)},
          {"ctx32768_prefill_ar", pack_probe(32768U, 8U, ctx32k, r_32k)},
      }},
  };
  std::cout << rep.dump(2) << "\n";
  if (!out_json.empty()) {
    std::ofstream o(out_json);
    o << rep.dump(2);
  }
  return 0;
}

int run_prompt_suite(const std::filesystem::path &kernel_dir,
                     const std::filesystem::path &model_dir,
                     const std::filesystem::path &tokens_bin,
                     const std::filesystem::path &meta_json,
                     const std::filesystem::path &out_json,
                     std::uint32_t decode_steps_override = 0U,
                     std::uint32_t repeats = 1U,
                     std::uint32_t max_context_opt = 135168U,
                     bool no_profile = true) {
  if (tokens_bin.empty() || meta_json.empty()) {
    throw std::invalid_argument("--mode prompt-suite requires --tokens-bin and --meta-json");
  }
  const auto vm0 = sample_vm_counters();
  const auto docs = load_tokens_bin(tokens_bin);
  Json meta;
  {
    std::ifstream mf(meta_json);
    if (!mf) {
      throw std::runtime_error("Failed to open meta json: " + meta_json.string());
    }
    mf >> meta;
  }
  const Json prompts_j = meta.is_object() ? meta.value("prompts", Json::array()) : meta;
  const Json batch_j = meta.is_object() ? meta.value("batch_cases", Json::array()) : Json::array();
  const std::uint32_t n_rep = std::max(1U, repeats);

  std::uint32_t max_needed_ctx = 135168U;
  for (std::size_t pi = 0; pi < prompts_j.size(); ++pi) {
    const auto &pe = prompts_j[pi];
    const std::size_t doc_idx = pe.value("doc_index", pi);
    if (doc_idx < docs.size()) {
      const std::uint32_t ds = decode_steps_override > 0U
                                   ? decode_steps_override
                                   : pe.value("decode_steps", 512U);
      max_needed_ctx = std::max<std::uint32_t>(
          max_needed_ctx, static_cast<std::uint32_t>(docs[doc_idx].tokens.size() + ds + 256U));
    }
  }
  const std::uint32_t eff_max_ctx = (max_context_opt > 0U) ? max_context_opt : max_needed_ctx;
  if (eff_max_ctx < max_needed_ctx && max_context_opt > 0U) {
    throw std::invalid_argument(
        "prompt-suite --max-context=" + std::to_string(max_context_opt) +
        " is smaller than required " + std::to_string(max_needed_ctx));
  }

  LoadOptions opts;
  opts.model_dir = model_dir.string();
  opts.max_concurrency = 4;
  opts.max_context = static_cast<std::int32_t>(eff_max_ctx);
  opts.sampling_contract = "position_coupled_v1";
  opts.path_overrides["kernel_directory"] = kernel_dir.string();
  if (!no_profile) {
    opts.path_overrides["profile"] = "1";
  }
  opts.speculative.backend = SpeculativeBackend::mtp;
  DeepSeekV41Backend be(opts);

  auto fnv1a_tokens = [](const std::vector<std::int32_t> &toks) -> std::string {
    std::uint64_t h = 14695981039346656037ULL;
    for (std::int32_t t : toks) {
      std::uint32_t u = static_cast<std::uint32_t>(t);
      for (int i = 0; i < 4; ++i) {
        h ^= (u >> (i * 8)) & 0xFFU;
        h *= 1099511628211ULL;
      }
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << h;
    return oss.str();
  };

  auto first_k_tokens = [](const std::vector<std::int32_t> &toks, std::size_t k) -> Json {
    Json arr = Json::array();
    const std::size_t n = std::min(k, toks.size());
    for (std::size_t i = 0; i < n; ++i) {
      arr.push_back(toks[i]);
    }
    return arr;
  };

  auto pack_step = [&](std::size_t plen, const DeepSeekV41StepMetrics &m,
                       const Json &runs = Json::array()) -> Json {
    const double gen_dec =
        (m.tokens_emitted > 1ULL) ? static_cast<double>(m.tokens_emitted - 1ULL) : 0.0;
    const double pp_toks = static_cast<double>(
        (plen > m.cached_tokens) ? (plen - m.cached_tokens) : plen);
    const double d_rounds = static_cast<double>(std::max<std::uint64_t>(1ULL, m.spec_rounds));
    const double dspark_rounds = static_cast<double>(std::max<std::uint64_t>(
        1ULL, m.spec_rounds > m.context_copy_rounds ? (m.spec_rounds - m.context_copy_rounds) : 0ULL));
    Json k_hist_j = Json::object();
    for (int k = 1; k <= 7; ++k) k_hist_j["k" + std::to_string(k)] = m.k_hist[static_cast<std::size_t>(k)];
    Json m_hist_j = Json::object();
    for (int mv = 2; mv <= 8; ++mv) m_hist_j["m" + std::to_string(mv)] = m.m_hist[static_cast<std::size_t>(mv)];
    Json j{
        {"prompt_len", plen},
        {"cached_tokens", m.cached_tokens},
        {"prefill_ms", m.prefill_ms},
        {"ttft_ms", m.prefill_ms},
        {"pp_tok_s", (pp_toks * 1000.0) / std::max(1.0e-3, m.prefill_ms)},
        {"decode_ms", m.decode_ms},
        {"tg_tok_s", (gen_dec * 1000.0) / std::max(1.0e-3, m.decode_ms)},
        {"draft_ms", m.draft_ms},
        {"draft_avg_ms", (m.spec_rounds > m.context_copy_rounds) ? (m.draft_ms / dspark_rounds) : 0.0},
        {"verify_ms", m.verify_ms},
        {"verify_avg_ms", (m.spec_rounds > 0ULL) ? (m.verify_ms / d_rounds) : 0.0},
        {"verify_gb_s", (m.verify_ms > 1.0e-3) ? ((static_cast<double>(m.verify_read_bytes_total) * 1.0e-9) / (m.verify_ms * 1.0e-3)) : 0.0},
        {"verify_routed_gb_s", (m.verify_ms > 1.0e-3) ? ((static_cast<double>(m.verify_routed_bytes_total) * 1.0e-9) / (m.verify_ms * 1.0e-3)) : 0.0},
        {"spec_rounds", m.spec_rounds},
        {"tokens_per_round", (m.spec_rounds > 0ULL) ? (static_cast<double>(m.draft_accepted + m.spec_rounds) / d_rounds) : 0.0},
        {"avg_unique_experts", (m.spec_rounds > 0ULL) ? (m.verify_unique_experts_sum / d_rounds) : 0.0},
        {"k_hist", k_hist_j},
        {"m_hist", m_hist_j},
        {"tokens_emitted", m.tokens_emitted},
        {"draft_proposed", m.draft_proposed},
        {"draft_accepted", m.draft_accepted},
        {"accept_rate", m.draft_proposed > 0ULL
                            ? static_cast<double>(m.draft_accepted) /
                                  static_cast<double>(m.draft_proposed)
                            : 0.0},
        {"context_copy_rounds", m.context_copy_rounds},
        {"context_copy_proposed", m.context_copy_proposed},
        {"context_copy_accepted", m.context_copy_accepted},
        {"context_copy_hit_rate", (m.spec_rounds > 0ULL) ? (static_cast<double>(m.context_copy_rounds) / d_rounds) : 0.0},
        {"context_copy_avg_accept_len", (m.context_copy_rounds > 0ULL) ? (static_cast<double>(m.context_copy_accepted) / static_cast<double>(m.context_copy_rounds)) : 0.0},
        {"first_16_tokens", first_k_tokens(m.output_tokens, 16U)},
        {"output_fnv1a64", fnv1a_tokens(m.output_tokens)},
    };
    if (n_rep > 1U && !runs.empty()) {
      j["runs"] = runs;
    }
    return j;
  };

  // Light warmup so Metal PSOs are resident before timed cases.
  {
    std::vector<std::int32_t> wu(64U, 128);
    if (!docs.empty() && !docs[0].tokens.empty()) {
      const std::size_t n = std::min<std::size_t>(64U, docs[0].tokens.size());
      wu.assign(docs[0].tokens.begin(), docs[0].tokens.begin() + static_cast<std::ptrdiff_t>(n));
    }
    static_cast<void>(be.bench_prefill_and_decode(wu, 4U, false, 64U));
    static_cast<void>(be.trim_cache(0ULL));
  }

  const SamplingSpec greedy{.temperature = 0.0F, .top_p = 1.0F};
  Json results_j = Json::array();

  for (std::size_t pi = 0; pi < prompts_j.size(); ++pi) {
    const auto &pe = prompts_j[pi];
    const std::size_t doc_idx = pe.value("doc_index", pi);
    if (doc_idx >= docs.size()) {
      throw std::out_of_range("prompt-suite doc_index out of range: " + std::to_string(doc_idx));
    }
    const std::string name = pe.value("name", "doc_" + std::to_string(doc_idx));
    const std::string group = pe.value("group", "general");
    const std::uint32_t dsteps =
        decode_steps_override > 0U ? decode_steps_override : pe.value("decode_steps", 512U);
    const bool run_ar = pe.value("run_ar", false);
    const bool run_mtp = pe.value("run_mtp", true);
    const bool run_warm = pe.value("run_warm", false);
    const auto &prompt = docs[doc_idx].tokens;

    Json entry{
        {"name", name},
        {"group", group},
        {"doc_index", doc_idx},
        {"prompt_len", prompt.size()},
        {"decode_steps", dsteps},
    };

    auto run_mode_probe = [&](bool use_mtp) -> Json {
      Json mode_res = Json::object();
      std::vector<std::pair<double, std::size_t>> order;
      std::vector<DeepSeekV41StepMetrics> all;
      Json runs_j = Json::array();
      for (std::uint32_t r = 0; r < n_rep; ++r) {
        const bool snap_now = (run_warm && r + 1U == n_rep);
        auto m = be.bench_prefill_and_decode(
            prompt, dsteps, use_mtp, 0U, greedy, /*reuse_prefix=*/false, snap_now);
        runs_j.push_back({
            {"prefill_ms", m.prefill_ms},
            {"decode_ms", m.decode_ms},
            {"tokens_emitted", m.tokens_emitted},
            {"draft_proposed", m.draft_proposed},
            {"draft_accepted", m.draft_accepted},
        });
        order.emplace_back(m.decode_ms, all.size());
        all.push_back(std::move(m));
      }
      std::sort(order.begin(), order.end());
      const auto &med = all[order[order.size() / 2].second];
      mode_res["cold"] = pack_step(prompt.size(), med, runs_j);
      if (run_warm) {
        auto wm = be.bench_prefill_and_decode(
            prompt, dsteps, use_mtp, 0U, greedy, /*reuse_prefix=*/true, false);
        mode_res["warm"] = pack_step(prompt.size(), wm);
      }
      static_cast<void>(be.trim_cache(0ULL));
      return mode_res;
    };

    if (run_ar) {
      std::cout << "[prompt-suite] " << name << " (len=" << prompt.size()
                << ", steps=" << dsteps << ") AR...\n" << std::flush;
      entry["ar"] = run_mode_probe(false);
    }
    if (run_mtp) {
      std::cout << "[prompt-suite] " << name << " (len=" << prompt.size()
                << ", steps=" << dsteps << ") MTP...\n" << std::flush;
      entry["mtp"] = run_mode_probe(true);
    }
    results_j.push_back(std::move(entry));
  }

  Json batch_results_j = Json::array();
  for (std::size_t bi = 0; bi < batch_j.size(); ++bi) {
    const auto &be_cfg = batch_j[bi];
    const std::string name = be_cfg.value("name", "batch_" + std::to_string(bi));
    const std::uint32_t dsteps =
        decode_steps_override > 0U ? decode_steps_override : be_cfg.value("decode_steps", 512U);
    const auto idxs = be_cfg.value("doc_indices", std::vector<std::size_t>{});
    if (idxs.empty()) continue;
    std::vector<std::vector<std::int32_t>> plist;
    plist.reserve(idxs.size());
    std::size_t total_plen = 0U;
    bool all_same = true;
    for (std::size_t k = 0; k < idxs.size(); ++k) {
      if (idxs[k] >= docs.size()) {
        throw std::out_of_range("batch doc_index out of range: " + std::to_string(idxs[k]));
      }
      plist.push_back(docs[idxs[k]].tokens);
      total_plen += docs[idxs[k]].tokens.size();
      if (k > 0U && idxs[k] != idxs[0]) all_same = false;
    }
    const bool b_use_mtp = be_cfg.value("use_mtp", false);
    std::cout << "[prompt-suite] batch " << name << " B=" << idxs.size()
              << " same=" << (all_same ? "true" : "false")
              << " mtp=" << (b_use_mtp ? "true" : "false")
              << " steps=" << dsteps << "...\n" << std::flush;
    const auto bm = all_same
                        ? be.bench_batched_decode(
                              static_cast<std::uint32_t>(idxs.size()),
                              plist[0], dsteps, b_use_mtp, 0U)
                        : be.bench_batched_decode_distinct(
                              plist, dsteps, b_use_mtp, 0U);
    static_cast<void>(be.trim_cache(0ULL));
    const double tot_dec = b_use_mtp
                               ? ((bm.tokens_emitted > idxs.size())
                                      ? static_cast<double>(bm.tokens_emitted - idxs.size())
                                      : 0.0)
                               : static_cast<double>(idxs.size()) * static_cast<double>(dsteps);
    batch_results_j.push_back({
        {"name", name},
        {"batch_size", idxs.size()},
        {"all_same_prompt", all_same},
        {"use_mtp", b_use_mtp},
        {"doc_indices", idxs},
        {"total_prompt_len", total_plen},
        {"decode_steps", dsteps},
        {"prefill_ms", bm.prefill_ms},
        {"decode_ms", bm.decode_ms},
        {"agg_tg_tok_s", (tot_dec * 1000.0) / std::max(1.0e-3, bm.decode_ms)},
        {"per_req_tg_tok_s", (tot_dec * 1000.0) / std::max(1.0e-3, bm.decode_ms * static_cast<double>(idxs.size()))},
        {"tokens_emitted", bm.tokens_emitted},
        {"spec_rounds", bm.spec_rounds},
        {"spec_proposed", bm.draft_proposed},
        {"spec_accepted", bm.draft_accepted},
    });
  }

  const auto vm1 = sample_vm_counters();
  const Json rep = {
      {"mode", "prompt-suite"},
      {"engine", "miv-mivt25e"},
      {"max_concurrency", 4},
      {"max_context", opts.max_context},
      {"repeats", n_rep},
      {"weight_resident_bytes", be.weight_resident_bytes()},
      {"weight_resident_gb", static_cast<double>(be.weight_resident_bytes()) / 1e9},
      {"engram_metal_bytes", be.engram_metal_bytes()},
      {"kv_cache_bytes", be.kv_cache_bytes()},
      {"kv_cache_mode", be.kv_cache_mode_name()},
      {"phys_footprint_gib", static_cast<double>(vm1.phys_footprint) / kGiB},
      {"compressions_delta", vm1.compressions - vm0.compressions},
      {"swapins_delta", vm1.swapins - vm0.swapins},
      {"prompts", results_j},
      {"batch_cases", batch_results_j},
  };
  std::cout << rep.dump(2) << "\n";
  if (!out_json.empty()) {
    std::ofstream o(out_json);
    o << rep.dump(2);
  }
  return 0;
}

int run_ced_parity(const std::filesystem::path &kernel_dir,
                   const std::filesystem::path &model_dir,
                   const std::filesystem::path &tokens_bin,
                   const std::filesystem::path &out_json,
                   std::uint32_t prompt_len_opt = 0U,
                   std::uint32_t decode_steps_opt = 64U,
                   std::uint32_t max_context_opt = 16384U) {
  if (tokens_bin.empty()) {
    throw std::invalid_argument("--mode ced-parity requires --tokens-bin");
  }
  const auto vm0 = sample_vm_counters();
  const auto docs = load_tokens_bin(tokens_bin);
  // Pick code_mixed_32k (index 1) if present and large enough, else doc 0.
  std::size_t pick = (docs.size() > 1U && prompt_len_opt > docs[0].tokens.size()) ? 1U : 0U;
  std::vector<std::int32_t> prompt = docs[pick].tokens;
  if (prompt_len_opt > 0U && prompt_len_opt < prompt.size()) {
    prompt.resize(prompt_len_opt);
  }
  const std::uint32_t dsteps = (decode_steps_opt > 0U) ? decode_steps_opt : 64U;
  const std::uint32_t mctx =
      std::max<std::uint32_t>(max_context_opt, static_cast<std::uint32_t>(prompt.size() + dsteps + 256U));

  LoadOptions opts;
  opts.model_dir = model_dir.string();
  opts.max_concurrency = 1;
  opts.max_context = static_cast<std::int32_t>(mctx);
  opts.sampling_contract = "position_coupled_v1";
  opts.path_overrides["kernel_directory"] = kernel_dir.string();
  opts.speculative.backend = SpeculativeBackend::mtp;
  DeepSeekV41Backend be(opts);

  auto vec_stats = [](const std::vector<float> &a, const std::vector<float> &b) -> Json {
    require(a.size() == b.size(), "ced-parity float vec size mismatch");
    bool exact = (a.size() * sizeof(float) == b.size() * sizeof(float)) &&
                 (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    float max_abs = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) {
      max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
    }
    return {
        {"count", a.size()},
        {"exact_bit_equal", exact},
        {"max_abs", max_abs},
        {"cos", cosine_sim(a, b)},
    };
  };
  auto byte_stats = [](const std::vector<std::uint8_t> &a, const std::vector<std::uint8_t> &b) -> Json {
    require(a.size() == b.size(), "ced-parity byte vec size mismatch");
    std::size_t diffs = 0U;
    for (std::size_t i = 0; i < a.size(); ++i) {
      if (a[i] != b[i]) ++diffs;
    }
    return {
        {"total_bytes", a.size()},
        {"diff_bytes", diffs},
        {"exact_bit_equal", diffs == 0U},
    };
  };
  auto first_diff = [](const std::vector<std::int32_t> &a, const std::vector<std::int32_t> &b) -> std::int64_t {
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
      if (a[i] != b[i]) return static_cast<std::int64_t>(i);
    }
    return (a.size() == b.size()) ? -1LL : static_cast<std::int64_t>(n);
  };
  auto top1_of = [](const std::vector<float> &v) -> std::int32_t {
    return static_cast<std::int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
  };

  // Warmup
  static_cast<void>(be.bench_prefill_and_decode(
      std::span<const std::int32_t>(prompt.data(), std::min<std::size_t>(64U, prompt.size())),
      4U, false, 64U));

  std::cout << "[ced-parity] running CED OFF (prompt_len=" << prompt.size()
            << ", decode_steps=" << dsteps << ")...\n" << std::flush;
  be.set_ced_prefill_enabled(false);
  const auto d_off = be.bench_prefill_and_dump_state(prompt, 0U, true);
  const auto ar_off = be.bench_prefill_and_decode(prompt, dsteps, false, 0U);
  const auto mtp_off = be.bench_prefill_and_decode(prompt, dsteps, true, 0U);

  std::cout << "[ced-parity] running CED ON (ced_tail=" << be.ced_tail_len()
            << ", prompt_len=" << prompt.size() << ")...\n" << std::flush;
  be.set_ced_prefill_enabled(true);
  const auto d_on = be.bench_prefill_and_dump_state(prompt, 0U, true);
  const auto ar_on = be.bench_prefill_and_decode(prompt, dsteps, false, 0U);
  const auto mtp_on = be.bench_prefill_and_decode(prompt, dsteps, true, 0U);

  Json logits_j = vec_stats(d_off.last_row_logits, d_on.last_row_logits);
  const std::int32_t t1_off = top1_of(d_off.last_row_logits);
  const std::int32_t t1_on = top1_of(d_on.last_row_logits);
  logits_j["top1_off"] = t1_off;
  logits_j["top1_on"] = t1_on;
  logits_j["top1_match"] = (t1_off == t1_on);

  const std::int64_t ar_diff = first_diff(ar_off.output_tokens, ar_on.output_tokens);
  const std::int64_t mtp_diff = first_diff(mtp_off.output_tokens, mtp_on.output_tokens);

  const auto vm1 = sample_vm_counters();
  const Json rep = {
      {"mode", "ced-parity"},
      {"prompt_len", prompt.size()},
      {"decode_steps", dsteps},
      {"ced_tail", d_on.ced_tail},
      {"ced_active", d_on.ced_active},
      {"prefill_ms_off", d_off.prefill_ms},
      {"prefill_ms_on", d_on.prefill_ms},
      {"prefill_pp_off_tok_s", (prompt.size() * 1000.0) / std::max(1.0e-3, d_off.prefill_ms)},
      {"prefill_pp_on_tok_s", (prompt.size() * 1000.0) / std::max(1.0e-3, d_on.prefill_ms)},
      {"prefill_speedup", d_off.prefill_ms / std::max(1.0e-3, d_on.prefill_ms)},
      {"last_row_logits", logits_j},
      {"decoder_win_kv", vec_stats(d_off.decoder_win_kv, d_on.decoder_win_kv)},
      {"compress_kv", byte_stats(d_off.compress_kv_bytes, d_on.compress_kv_bytes)},
      {"index_k", byte_stats(d_off.index_k_bytes, d_on.index_k_bytes)},
      {"ar_first_diff_idx", ar_diff},
      {"ar_exact_match", ar_diff == -1LL},
      {"mtp_first_diff_idx", mtp_diff},
      {"mtp_exact_match", mtp_diff == -1LL},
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

int run_prefill_buckets(const std::filesystem::path &kernel_dir,
                        const std::filesystem::path &model_dir,
                        const std::filesystem::path &tokens_bin,
                        const std::filesystem::path &out_json,
                        std::uint32_t chunk_size_opt = 0U) {
  const auto vm0 = sample_vm_counters();
  std::vector<std::int32_t> corpus;
  corpus.reserve(131072U);
  if (!tokens_bin.empty()) {
    const auto docs = load_tokens_bin(tokens_bin);
    // Prefer longest doc (e.g. code_mixed_128k at index 2), else concatenate
    std::size_t best_i = 0U;
    for (std::size_t i = 1U; i < docs.size(); ++i) {
      if (docs[i].tokens.size() > docs[best_i].tokens.size()) best_i = i;
    }
    if (!docs.empty() && docs[best_i].tokens.size() >= 131072U) {
      corpus.assign(docs[best_i].tokens.begin(), docs[best_i].tokens.begin() + 131072);
    } else {
      while (corpus.size() < 131072U && !docs.empty()) {
        for (const auto &d : docs) {
          if (corpus.size() >= 131072U) break;
          corpus.insert(corpus.end(), d.tokens.begin(), d.tokens.end());
        }
      }
    }
  }
  while (corpus.size() < 131072U) {
    corpus.push_back(static_cast<std::int32_t>(100 + (corpus.size() % 9000)));
  }

  LoadOptions opts;
  opts.model_dir = model_dir.string();
  opts.max_concurrency = 1;
  opts.max_context = 135168;
  opts.sampling_contract = "position_coupled_v1";
  opts.path_overrides["kernel_directory"] = kernel_dir.string();
  opts.speculative.backend = SpeculativeBackend::none;
  DeepSeekV41Backend be(opts);

  // Warmup
  static_cast<void>(be.bench_prefill_and_decode(
      std::span<const std::int32_t>(corpus.data(), 64U), 2U, false, 64U));

  static constexpr std::array<const char *, 9> kNames = {
      "mla_proj", "indexer", "csa2_attn", "hc_rmsnorm",
      "shared_expert", "routed_moe", "engram", "lm_head", "other",
  };
  auto pack_chunk = [&](const DeepSeekV41PrefillChunkBuckets &c) -> Json {
    Json b_ms = Json::object(), b_tf = Json::object(), b_gb = Json::object(), b_sz = Json::object();
    for (std::size_t i = 0; i < 9U; ++i) {
      b_ms[kNames[i]] = c.buckets_ms[i];
      b_tf[kNames[i]] = c.buckets_tflops[i];
      b_gb[kNames[i]] = c.buckets_gb_s[i];
      b_sz[kNames[i]] = c.buckets_bytes_gb[i];
    }
    return {
        {"valid", c.valid},
        {"chunk_idx", c.chunk_idx},
        {"chunk_off", c.chunk_off},
        {"chunk_rows", c.chunk_rows},
        {"layers_executed", c.layers_executed},
        {"encoder_only", c.encoder_only},
        {"wall_ms", c.wall_ms},
        {"gpu_ms", c.gpu_ms},
        {"engram_io_ms", c.engram_io_ms},
        {"buckets_ms", b_ms},
        {"buckets_tflops", b_tf},
        {"buckets_gb_s", b_gb},
        {"buckets_bytes_gb", b_sz},
    };
  };

  Json tiers = Json::array();
  for (std::uint32_t plen : {8192U, 32768U, 131072U}) {
    std::cout << "[prefill-buckets] plen=" << plen << "...\n" << std::flush;
    const auto r = be.bench_prefill_buckets(
        std::span<const std::int32_t>(corpus.data(), plen), chunk_size_opt);
    tiers.push_back({
        {"prompt_len", r.prompt_len},
        {"chunk_size", r.chunk_size},
        {"ced_active", r.ced_active},
        {"ced_tail", r.ced_tail},
        {"unprofiled_prefill_ms", r.unprofiled_prefill_ms},
        {"unprofiled_pp_tok_s", r.unprofiled_pp_tok_s},
        {"mid_chunk", pack_chunk(r.mid_chunk)},
        {"last_chunk", pack_chunk(r.last_chunk)},
    });
  }

  const auto vm1 = sample_vm_counters();
  const Json rep = {
      {"mode", "prefill-buckets"},
      {"max_context", opts.max_context},
      {"phys_footprint_gib", static_cast<double>(vm1.phys_footprint) / kGiB},
      {"compressions_delta", vm1.compressions - vm0.compressions},
      {"swapins_delta", vm1.swapins - vm0.swapins},
      {"tiers", tiers},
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
      std::cerr << "Usage: " << argv[0] << " <metal_lib_dir> --mode <unit|smoke763b|kl-eval|passkey|toolcall|perf-gate|s0-profile|prompt-suite|ced-parity|prefill-buckets> ...\n";
      return 2;
    }
    const std::filesystem::path kernel_dir = argv[1];
    std::string mode = "unit";
    std::filesystem::path model_dir, tokens_bin, meta_json, teacher_bin, out_json, dump_dir, out_dir;
    std::uint32_t chunk_size = 64U;
    bool chunk_size_set = false;
    std::uint32_t max_docs = 0U;
    std::uint32_t aya_docs = 0U;
    std::uint32_t code_docs = 0U;
    std::uint32_t decode_steps = 0U;
    std::uint32_t repeats = 1U;
    std::uint32_t max_new = 64U;
    std::uint32_t max_ctx = 4096U;
    bool max_ctx_set = false;
    std::uint32_t prompt_len_opt = 0U;
    bool use_mtp = false;
    bool skip_long_prefill = false;
    bool prefill_only = false;
    bool no_profile = false;
    bool only_128k = false;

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
      else if (a == "--chunk-size") { chunk_size = static_cast<std::uint32_t>(std::stoul(next_val())); chunk_size_set = true; }
      else if (a == "--max-docs") max_docs = static_cast<std::uint32_t>(std::stoul(next_val()));
      else if (a == "--aya-docs") aya_docs = static_cast<std::uint32_t>(std::stoul(next_val()));
      else if (a == "--code-docs") code_docs = static_cast<std::uint32_t>(std::stoul(next_val()));
      else if (a == "--decode-steps") decode_steps = static_cast<std::uint32_t>(std::stoul(next_val()));
      else if (a == "--repeats") repeats = static_cast<std::uint32_t>(std::stoul(next_val()));
      else if (a == "--max-new") max_new = static_cast<std::uint32_t>(std::stoul(next_val()));
      else if (a == "--max-context") { max_ctx = static_cast<std::uint32_t>(std::stoul(next_val())); max_ctx_set = true; }
      else if (a == "--prompt-len") prompt_len_opt = static_cast<std::uint32_t>(std::stoul(next_val()));
      else if (a == "--use-mtp") use_mtp = true;
      else if (a == "--skip-long-prefill") skip_long_prefill = true;
      else if (a == "--prefill-only") prefill_only = true;
      else if (a == "--no-profile") no_profile = true;
      else if (a == "--only-128k") only_128k = true;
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
                                     max_new, max_ctx, use_mtp, max_docs,
                                     chunk_size_set ? chunk_size : 0U);
    }
    if (mode == "perf-gate") return run_perf_gate(kernel_dir, model_dir, tokens_bin, out_json);
    if (mode == "s0-profile") return run_s0_profile(kernel_dir, model_dir, tokens_bin, out_json, decode_steps, repeats, skip_long_prefill, prefill_only, no_profile, only_128k, chunk_size_set ? chunk_size : 0U);
    if (mode == "prompt-suite") return run_prompt_suite(kernel_dir, model_dir, tokens_bin, meta_json, out_json, decode_steps, repeats, max_ctx_set ? max_ctx : 0U, no_profile);
    if (mode == "ced-parity") return run_ced_parity(kernel_dir, model_dir, tokens_bin, out_json, prompt_len_opt, decode_steps, max_ctx_set ? max_ctx : 16384U);
    if (mode == "prefill-buckets") return run_prefill_buckets(kernel_dir, model_dir, tokens_bin, out_json, chunk_size_set ? chunk_size : 0U);
    throw std::invalid_argument("Unknown mode: " + mode);
  } catch (const std::exception &ex) {
    std::cerr << "ERROR: " << ex.what() << "\n";
    return 1;
  }
}
