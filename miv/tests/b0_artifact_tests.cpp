#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "omlx_m5/artifact.h"
#include "omlx_m5/materialization.h"
#include "omlx_m5/metal.h"

namespace {

void expect(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::uint32_t reference_scalar_crc32(std::span<const std::byte> bytes,
                                     std::uint32_t initial = 0) {
  std::uint32_t crc = ~initial;
  for (const auto byte : bytes) {
    crc ^= static_cast<std::uint8_t>(byte);
    for (int bit = 0; bit < 8; ++bit) {
      const auto mask = (crc & 1U) != 0U ? 0xEDB88320U : 0U;
      crc = (crc >> 1) ^ mask;
    }
  }
  return ~crc;
}

std::string hex_crc32(std::uint32_t crc) {
  std::ostringstream out;
  out << std::hex << std::nouppercase << std::setfill('0') << std::setw(8)
      << crc;
  return out.str();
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

std::vector<std::byte> build_test_artifact(
    std::uint64_t payload_alignment,
    std::array<char, 8> magic = omlx::m5::kArtifactMagic,
    std::string_view schema = omlx::m5::kArtifactSchemaV1) {
  // Object 0: multi-plane oq_affine_q4_g64_bf16_v1 [2, 128] with 256B plane alignment
  // Object 1: single-plane direct_bf16_v1 [4]
  std::vector<std::byte> base_code(128, std::byte{0x5AU});
  std::vector<std::byte> scale(8, std::byte{0x3CU});
  std::vector<std::byte> bias(8, std::byte{0x00U});
  std::vector<std::byte> norm_data(8, std::byte{0x3FU});

  std::vector<std::byte> payload;
  const auto align_payload = [&](std::size_t alignment) {
    while (payload.size() % alignment != 0) {
      payload.push_back(std::byte{0});
    }
  };

  // Object 0 at offset 0
  const std::uint64_t obj0_offset = 0;
  const std::uint64_t p0_offset = payload.size();
  payload.insert(payload.end(), base_code.begin(), base_code.end());
  align_payload(256);
  const std::uint64_t p1_offset = payload.size();
  payload.insert(payload.end(), scale.begin(), scale.end());
  align_payload(256);
  const std::uint64_t p2_offset = payload.size();
  payload.insert(payload.end(), bias.begin(), bias.end());
  const std::uint64_t obj0_bytes = payload.size() - obj0_offset;
  const auto obj0_sha = omlx::m5::artifact_sha256_hex(
      std::span<const std::byte>(payload).subspan(obj0_offset, obj0_bytes));

  // Object 1 aligned to 256
  align_payload(256);
  const std::uint64_t obj1_offset = payload.size();
  const std::uint64_t obj1_p0_offset = payload.size();
  payload.insert(payload.end(), norm_data.begin(), norm_data.end());
  const std::uint64_t obj1_bytes = payload.size() - obj1_offset;
  const auto obj1_sha = omlx::m5::artifact_sha256_hex(
      std::span<const std::byte>(payload).subspan(obj1_offset, obj1_bytes));

  // Canonical JSON (sorted keys, no whitespace)
  std::ostringstream json;
  json << "{\"bindings\":[{\"activation_policy\":\"A16Only\","
       << "\"format\":\"oq_affine_q4_g64_bf16_v1\",\"in_features\":128,"
       << "\"leading_shape\":[],\"name\":\"linear\",\"object_id\":0,"
       << "\"out_features\":2,\"use\":\"linear\"}],"
       << "\"container_version\":1,"
       << "\"model\":{\"source_profile\":\"oq_affine\","
       << "\"source_repo\":\"test/repo\",\"source_revision\":\"rev1\"},"
       << "\"objects\":["
       << "{\"format\":\"oq_affine_q4_g64_bf16_v1\",\"id\":0,"
       << "\"layout\":\"oq_rowsplit_k128_v1\","
       << "\"name\":\"linear\",\"object_bytes\":" << obj0_bytes
       << ",\"object_offset\":" << obj0_offset
       << ",\"object_sha256\":\"" << obj0_sha << "\",\"padded_k\":128,"
       << "\"planes\":["
       << "{\"alignment\":256,\"bytes\":" << base_code.size() << ",\"crc32\":\""
       << hex_crc32(omlx::m5::artifact_crc32(base_code))
       << "\",\"kind\":\"base_code\",\"offset\":" << p0_offset
       << ",\"sha256\":\"" << omlx::m5::artifact_sha256_hex(base_code) << "\"},"
       << "{\"alignment\":256,\"bytes\":" << scale.size() << ",\"crc32\":\""
       << hex_crc32(omlx::m5::artifact_crc32(scale))
       << "\",\"kind\":\"scale\",\"offset\":" << p1_offset
       << ",\"sha256\":\"" << omlx::m5::artifact_sha256_hex(scale) << "\"},"
       << "{\"alignment\":256,\"bytes\":" << bias.size() << ",\"crc32\":\""
       << hex_crc32(omlx::m5::artifact_crc32(bias))
       << "\",\"kind\":\"bias\",\"offset\":" << p2_offset
       << ",\"sha256\":\"" << omlx::m5::artifact_sha256_hex(bias) << "\"}"
       << "],\"shape\":[2,128],\"source_tensors\":[\"linear.weight\"]},"
       << "{\"format\":\"direct_bf16_v1\",\"id\":1,"
       << "\"layout\":\"contiguous_le_v1\","
       << "\"name\":\"norm.weight\",\"object_bytes\":" << obj1_bytes
       << ",\"object_offset\":" << obj1_offset
       << ",\"object_sha256\":\"" << obj1_sha << "\","
       << "\"planes\":["
       << "{\"alignment\":256,\"bytes\":" << norm_data.size() << ",\"crc32\":\""
       << hex_crc32(omlx::m5::artifact_crc32(norm_data))
       << "\",\"kind\":\"data\",\"offset\":" << obj1_p0_offset
       << ",\"sha256\":\"" << omlx::m5::artifact_sha256_hex(norm_data) << "\"}"
       << "],\"shape\":[4],\"source_tensors\":[\"norm.weight\"]}"
       << "],\"payload_bytes\":" << payload.size()
       << ",\"schema\":\"" << schema << "\",\"views\":[]}";

  const auto manifest_str = json.str();
  const auto manifest_bytes =
      std::as_bytes(std::span(manifest_str.data(), manifest_str.size()));
  const std::uint64_t raw_end = 64ULL + manifest_bytes.size();
  const std::uint64_t payload_offset =
      (raw_end + payload_alignment - 1) & ~(payload_alignment - 1);
  const std::uint32_t manifest_crc = omlx::m5::artifact_crc32(manifest_bytes);

  std::vector<std::byte> file;
  for (char c : magic) {
    file.push_back(static_cast<std::byte>(c));
  }
  append_u32(file, 1U);
  append_u32(file, 64U);
  append_u64(file, 64ULL);
  append_u64(file, manifest_bytes.size());
  append_u64(file, payload_offset);
  append_u64(file, payload.size());
  append_u32(file, 2U);
  append_u32(file, manifest_crc);
  const std::uint32_t header_crc =
      omlx::m5::artifact_crc32(std::span<const std::byte>(file.data(), 56));
  append_u32(file, header_crc);
  append_u32(file, 0U);
  file.insert(file.end(), manifest_bytes.begin(), manifest_bytes.end());
  file.resize(static_cast<std::size_t>(payload_offset), std::byte{0});
  file.insert(file.end(), payload.begin(), payload.end());
  return file;
}

void test_crc32_contract_and_speed() {
  constexpr char input[] = "123456789";
  const auto bytes = std::as_bytes(std::span(input, sizeof(input) - 1));
  expect(omlx::m5::artifact_crc32(bytes) == 0xCBF43926U,
         "artifact CRC32 does not match the standard IEEE vector");

  const auto first = std::as_bytes(std::span(input, std::size_t{4}));
  const auto second = std::as_bytes(std::span(input + 4, std::size_t{5}));
  const auto chained =
      omlx::m5::artifact_crc32(second, omlx::m5::artifact_crc32(first));
  expect(chained == 0xCBF43926U,
         "artifact CRC32 chaining disagrees with zlib semantics");

  // Sweep alignments 0..15 and diverse lengths against scalar IEEE oracle
  std::vector<std::byte> buffer(65537 + 16);
  for (std::size_t i = 0; i < buffer.size(); ++i) {
    buffer[i] = static_cast<std::byte>((i * 131U + 17U) & 0xFFU);
  }
  constexpr std::array<std::size_t, 20> kLengths = {
      0,  1,  2,  3,  4,   5,   6,   7,   8,    9,
      15, 16, 31, 63, 64, 65, 127, 255, 4097, 65537};
  for (std::size_t align = 0; align < 16; ++align) {
    for (const auto len : kLengths) {
      const std::span<const std::byte> slice(buffer.data() + align, len);
      const auto actual = omlx::m5::artifact_crc32(slice);
      const auto expected = reference_scalar_crc32(slice);
      expect(actual == expected,
             "HW CRC32 mismatch at align=" + std::to_string(align) +
                 " len=" + std::to_string(len));
      if (len >= 9) {
        const auto split = len / 3;
        const auto c1 = omlx::m5::artifact_crc32(slice.first(split));
        const auto c2 = omlx::m5::artifact_crc32(slice.subspan(split), c1);
        expect(c2 == expected, "HW CRC32 split chaining mismatch");
      }
    }
  }

  // Throughput benchmark on 16 MiB
  std::vector<std::byte> bench_buf(16 * 1024 * 1024);
  for (std::size_t i = 0; i < bench_buf.size(); ++i) {
    bench_buf[i] = static_cast<std::byte>((i * 73U + 9U) & 0xFFU);
  }
  const auto t0 = std::chrono::steady_clock::now();
  const auto scalar_crc = reference_scalar_crc32(bench_buf);
  const auto t1 = std::chrono::steady_clock::now();
  std::uint32_t hw_crc = 0;
  for (int iter = 0; iter < 8; ++iter) {
    hw_crc = omlx::m5::artifact_crc32(bench_buf);
  }
  const auto t2 = std::chrono::steady_clock::now();
  expect(hw_crc == scalar_crc, "16 MiB benchmark CRC32 mismatch");
  const double scalar_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double hw_ms =
      std::chrono::duration<double, std::milli>(t2 - t1).count() / 8.0;
  const double hw_gbps =
      (static_cast<double>(bench_buf.size()) / 1e9) / (hw_ms / 1e3);
  std::cout << "CRC32 16MiB: scalar=" << scalar_ms << "ms, hw=" << hw_ms
            << "ms (" << hw_gbps << " GB/s, " << (scalar_ms / hw_ms)
            << "x speedup)\n";
}

void test_16kib_and_legacy_4kib_artifacts() {
  expect(omlx::m5::kPayloadAlignment == 16384 &&
             omlx::m5::kLegacyPayloadAlignment == 4096,
         "unexpected payload alignment constants");

  const auto tmp_dir = std::filesystem::temp_directory_path() /
                       ("omlx-m5-b0-c1-" + std::to_string(::getpid()));
  std::filesystem::create_directories(tmp_dir);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() { std::filesystem::remove_all(dir); }
  } cleanup{tmp_dir};

  const auto write_bytes = [](const std::filesystem::path &p,
                              const std::vector<std::byte> &data) {
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char *>(data.data()),
              static_cast<std::streamsize>(data.size()));
  };

  // 1. Newly generated 16 KiB-aligned artifact
  const auto path_16k = tmp_dir / "aligned_16k.omlxm5";
  const auto raw_16k = build_test_artifact(16384);
  write_bytes(path_16k, raw_16k);
  auto model_16k = omlx::m5::ArtifactModel::open(path_16k, false);
  expect(model_16k.summary().payload_offset == 16384 &&
             !model_16k.summary().payload_verified,
         "16 KiB artifact summary mismatch");
  model_16k.verify_payload();
  expect(model_16k.summary().payload_verified,
         "in-place verify_payload did not mark summary verified");
  const auto verified_16k = omlx::m5::ArtifactModel::open(path_16k, true);
  expect(verified_16k.summary().payload_verified &&
             verified_16k.objects().size() == 2,
         "open(..., true) failed on 16 KiB artifact");

  // 2. Existing 4 KiB-aligned v1 artifact (payload_offset == 4096)
  const auto path_4k = tmp_dir / "legacy_4k.omlxm5";
  const auto raw_4k = build_test_artifact(4096);
  write_bytes(path_4k, raw_4k);
  const auto verified_4k = omlx::m5::ArtifactModel::open(path_4k, true);
  expect(verified_4k.summary().payload_offset == 4096 &&
             verified_4k.summary().payload_verified,
         "legacy 4096-aligned v1 artifact rejected");

  // 3. Unaligned 2 KiB payload_offset must still fail
  const auto path_2k = tmp_dir / "bad_2k.omlxm5";
  write_bytes(path_2k, build_test_artifact(2048));
  bool rejected_2k = false;
  try {
    static_cast<void>(omlx::m5::ArtifactModel::open(path_2k, false));
  } catch (const std::runtime_error &) {
    rejected_2k = true;
  }
  expect(rejected_2k, "2048-aligned payload_offset was accepted");

  // 4. Payload byte corruption caught by single-pass streaming verification
  auto corrupted = raw_16k;
  corrupted.back() ^= std::byte{0x01};
  const auto path_corrupt = tmp_dir / "corrupt.omlxm5";
  write_bytes(path_corrupt, corrupted);
  auto unverified_corrupt = omlx::m5::ArtifactModel::open(path_corrupt, false);
  bool caught_corrupt = false;
  try {
    unverified_corrupt.verify_payload();
  } catch (const std::runtime_error &) {
    caught_corrupt = true;
  }
  expect(caught_corrupt, "single-pass verify_payload missed plane corruption");
}

std::uint16_t float_to_bf16_bits(float v) {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
  const std::uint32_t lsb = (bits >> 16U) & 1U;
  return static_cast<std::uint16_t>((bits + 0x7FFFU + lsb) >> 16U);
}

float bf16_bits_to_float(std::uint16_t b) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16U);
}

std::vector<std::byte> build_affine8_pretiled_artifact(
    std::uint32_t n, std::uint32_t k, std::uint32_t group_size,
    bool inject_spurious_high2 = false, bool half_size_codes = false,
    std::vector<float> *out_ref = nullptr) {
  const std::uint32_t bn = (n >= 65536U) ? 32U : 16U;
  const std::uint32_t padded_n = ((n + bn - 1U) / bn) * bn;
  const std::uint32_t padded_k = ((k + 127U) / 128U) * 128U;
  const std::uint32_t k_groups64 = k / 64U;
  const std::uint32_t sb_groups = k / group_size;

  std::vector<std::byte> nax_codes(
      half_size_codes ? (std::size_t(padded_n) * k / 2U)
                      : (std::size_t(padded_n) * k),
      std::byte{0});
  std::vector<std::byte> nax_sb(std::size_t(k_groups64) * padded_n * 4U,
                                std::byte{0});
  if (out_ref != nullptr) {
    out_ref->assign(std::size_t(n) * k, 0.0F);
  }

  for (std::uint32_t row = 0; row < n; ++row) {
    const std::uint32_t tile_n = row / bn;
    const std::uint32_t rn = row % bn;
    for (std::uint32_t sg = 0; sg < sb_groups; ++sg) {
      const float sc_raw = 0.0125F * float((sg % 7U) + 1U) + 0.001F * float(row % 5U);
      const float bi_raw = -1.25F + 0.05F * float((row + sg) % 11U);
      const std::uint16_t sc_bf = float_to_bf16_bits(sc_raw);
      const std::uint16_t bi_bf = float_to_bf16_bits(bi_raw);
      const std::uint32_t packed_sb =
          static_cast<std::uint32_t>(sc_bf) |
          (static_cast<std::uint32_t>(bi_bf) << 16U);
      if (group_size == 128U) {
        std::memcpy(nax_sb.data() + (std::size_t(2U * sg) * padded_n + row) * 4U,
                    &packed_sb, 4U);
        std::memcpy(
            nax_sb.data() + (std::size_t(2U * sg + 1U) * padded_n + row) * 4U,
            &packed_sb, 4U);
      } else {
        std::memcpy(nax_sb.data() + (std::size_t(sg) * padded_n + row) * 4U,
                    &packed_sb, 4U);
      }
    }
    if (!half_size_codes) {
      for (std::uint32_t col = 0; col < k; ++col) {
        const std::uint8_t q =
            static_cast<std::uint8_t>((row * 37U + col * 13U + 5U) & 0xFFU);
        const std::uint32_t g64 = col / 64U;
        const std::uint32_t off = col % 64U;
        const std::size_t c_idx =
            (std::size_t(tile_n) * k_groups64 + g64) * (std::size_t(bn) * 64U) +
            std::size_t(rn) * 64U + off;
        nax_codes[c_idx] = static_cast<std::byte>(q);

        if (out_ref != nullptr) {
          std::uint32_t packed_sb = 0;
          std::memcpy(&packed_sb,
                      nax_sb.data() + (std::size_t(g64) * padded_n + row) * 4U,
                      4U);
          const float sc =
              bf16_bits_to_float(static_cast<std::uint16_t>(packed_sb & 0xFFFFU));
          const float bi =
              bf16_bits_to_float(static_cast<std::uint16_t>(packed_sb >> 16U));
          (*out_ref)[std::size_t(row) * k + col] = std::fma(sc, float(q), bi);
        }
      }
    }
  }

  std::vector<std::byte> payload;
  const auto align_payload = [&](std::size_t alignment) {
    while (payload.size() % alignment != 0U) {
      payload.push_back(std::byte{0});
    }
  };

  const std::uint64_t p0_offset = payload.size();
  payload.insert(payload.end(), nax_codes.begin(), nax_codes.end());
  align_payload(256U);
  std::uint64_t p_high_offset = 0;
  std::vector<std::byte> spurious_high(std::size_t(padded_n) * (k / 4U),
                                       std::byte{0});
  if (inject_spurious_high2) {
    p_high_offset = payload.size();
    payload.insert(payload.end(), spurious_high.begin(), spurious_high.end());
    align_payload(256U);
  }
  const std::uint64_t p1_offset = payload.size();
  payload.insert(payload.end(), nax_sb.begin(), nax_sb.end());
  const std::uint64_t obj0_bytes = payload.size();
  const auto obj0_sha = omlx::m5::artifact_sha256_hex(payload);

  const std::string fmt =
      (group_size == 128U) ? "oq_affine_q8_g128_bf16_v1"
                           : "oq_affine_q8_g64_bf16_v1";
  std::ostringstream json;
  json << "{\"bindings\":[{\"activation_policy\":\"A16Only\","
       << "\"format\":\"" << fmt << "\",\"in_features\":" << k
       << ",\"leading_shape\":[],\"name\":\"linear\",\"object_id\":0,"
       << "\"out_features\":" << n << ",\"use\":\"linear\"}],"
       << "\"container_version\":1,"
       << "\"model\":{\"source_profile\":\"oq_affine\","
       << "\"source_repo\":\"test/affine8\",\"source_revision\":\"rev8\"},"
       << "\"objects\":[{\"format\":\"" << fmt << "\",\"id\":0,"
       << "\"layout\":\"oq_nax_tiled_g64_v1\",\"name\":\"linear\","
       << "\"object_bytes\":" << obj0_bytes << ",\"object_offset\":0,"
       << "\"object_sha256\":\"" << obj0_sha << "\",\"padded_k\":" << padded_k
       << ",\"planes\":["
       << "{\"alignment\":256,\"bytes\":" << nax_codes.size() << ",\"crc32\":\""
       << hex_crc32(omlx::m5::artifact_crc32(nax_codes))
       << "\",\"kind\":\"nax_codes\",\"offset\":" << p0_offset
       << ",\"sha256\":\"" << omlx::m5::artifact_sha256_hex(nax_codes) << "\"},";
  if (inject_spurious_high2) {
    json << "{\"alignment\":256,\"bytes\":" << spurious_high.size()
         << ",\"crc32\":\""
         << hex_crc32(omlx::m5::artifact_crc32(spurious_high))
         << "\",\"kind\":\"nax_high2\",\"offset\":" << p_high_offset
         << ",\"sha256\":\"" << omlx::m5::artifact_sha256_hex(spurious_high)
         << "\"},";
  }
  json << "{\"alignment\":256,\"bytes\":" << nax_sb.size() << ",\"crc32\":\""
       << hex_crc32(omlx::m5::artifact_crc32(nax_sb))
       << "\",\"kind\":\"nax_sb\",\"offset\":" << p1_offset
       << ",\"sha256\":\"" << omlx::m5::artifact_sha256_hex(nax_sb) << "\"}"
       << "],\"shape\":[" << n << "," << k
       << "],\"source_tensors\":[\"linear.weight\"]}],"
       << "\"payload_bytes\":" << payload.size()
       << ",\"schema\":\"" << omlx::m5::kArtifactSchemaV1 << "\",\"views\":[]}";

  const auto manifest_str = json.str();
  const auto manifest_bytes =
      std::as_bytes(std::span(manifest_str.data(), manifest_str.size()));
  const std::uint64_t raw_end = 64ULL + manifest_bytes.size();
  const std::uint64_t payload_offset = (raw_end + 16383ULL) & ~16383ULL;
  const std::uint32_t manifest_crc = omlx::m5::artifact_crc32(manifest_bytes);

  std::vector<std::byte> file;
  for (char c : omlx::m5::kArtifactMagic) {
    file.push_back(static_cast<std::byte>(c));
  }
  append_u32(file, 1U);
  append_u32(file, 64U);
  append_u64(file, 64ULL);
  append_u64(file, manifest_bytes.size());
  append_u64(file, payload_offset);
  append_u64(file, payload.size());
  append_u32(file, 1U);
  append_u32(file, manifest_crc);
  const std::uint32_t header_crc =
      omlx::m5::artifact_crc32(std::span<const std::byte>(file.data(), 56U));
  append_u32(file, header_crc);
  append_u32(file, 0U);
  file.insert(file.end(), manifest_bytes.begin(), manifest_bytes.end());
  file.resize(static_cast<std::size_t>(payload_offset), std::byte{0});
  file.insert(file.end(), payload.begin(), payload.end());
  return file;
}

void test_affine8_nax_pretile_contract_and_decode() {
  const auto tmp_dir = std::filesystem::temp_directory_path() /
                       ("omlx-m5-b0-aff8-" + std::to_string(::getpid()));
  std::filesystem::create_directories(tmp_dir);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() { std::filesystem::remove_all(dir); }
  } cleanup{tmp_dir};

  const auto write_bytes = [](const std::filesystem::path &p,
                              const std::vector<std::byte> &data) {
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char *>(data.data()),
              static_cast<std::streamsize>(data.size()));
  };

  // 1. q8_g64 pre-tiled (N=37 -> padded_n=48, K=512) + zero-copy materialization
  std::vector<float> ref_g64;
  const auto p_g64 = tmp_dir / "q8_g64.omlxm5";
  write_bytes(p_g64,
              build_affine8_pretiled_artifact(37U, 512U, 64U, false, false,
                                              &ref_g64));
  const auto art_g64 = omlx::m5::ArtifactModel::open(p_g64, true);
  expect(art_g64.objects().size() == 1U &&
             art_g64.objects()[0].planes.size() == 2U,
         "q8_g64 pre-tiled must have exactly 2 planes (nax_codes, nax_sb)");
  for (std::uint32_t row : {0U, 15U, 16U, 36U}) {
    const auto decoded =
        art_g64.decode_weight_row(art_g64.objects()[0], row, 0U, 512U);
    expect(decoded.size() == 512U, "q8_g64 decoded row length mismatch");
    for (std::size_t col = 0; col < 512U; ++col) {
      expect(decoded[col] == ref_g64[std::size_t(row) * 512U + col],
             "q8_g64 decode_weight_row 0-ULP mismatch");
    }
  }
  auto ctx = omlx::m5::MetalContext::create();
  auto plan = omlx::m5::plan_model_materialization(
      art_g64, ctx, {.require_verified_payload = true});
  auto mat = omlx::m5::materialize_model(art_g64, std::move(plan), ctx);
  const auto view = mat.parent_view(0U);
  expect(view.format == "oq_affine_q8_g64_bf16_v1" &&
             view.layout == "oq_nax_tiled_g64_v1" && view.planes.size() == 2U &&
             view.planes[0].kind == "nax_codes" &&
             view.planes[0].bytes == 48ULL * 512ULL &&
             view.planes[1].kind == "nax_sb" &&
             view.planes[1].bytes == 48ULL * 8ULL * 4ULL,
         "q8_g64 materialized view plane contract mismatch");

  // 2. q8_g128 pre-tiled (N=20 -> padded_n=32, K=512)
  std::vector<float> ref_g128;
  const auto p_g128 = tmp_dir / "q8_g128.omlxm5";
  write_bytes(p_g128,
              build_affine8_pretiled_artifact(20U, 512U, 128U, false, false,
                                              &ref_g128));
  const auto art_g128 = omlx::m5::ArtifactModel::open(p_g128, true);
  for (std::uint32_t row : {0U, 15U, 16U, 19U}) {
    const auto decoded =
        art_g128.decode_weight_row(art_g128.objects()[0], row, 0U, 512U);
    for (std::size_t col = 0; col < 512U; ++col) {
      expect(decoded[col] == ref_g128[std::size_t(row) * 512U + col],
             "q8_g128 decode_weight_row 0-ULP mismatch");
    }
  }

  // 3. Non-128-multiple K=576 (padded_k=640) q8_g64 pre-tiled
  std::vector<float> ref_k576;
  const auto p_k576 = tmp_dir / "q8_g64_k576.omlxm5";
  write_bytes(p_k576,
              build_affine8_pretiled_artifact(18U, 576U, 64U, false, false,
                                              &ref_k576));
  const auto art_k576 = omlx::m5::ArtifactModel::open(p_k576, true);
  for (std::uint32_t row : {0U, 15U, 16U, 17U}) {
    const auto decoded =
        art_k576.decode_weight_row(art_k576.objects()[0], row, 0U, 576U);
    expect(decoded.size() == 576U, "q8_g64 K=576 decoded length mismatch");
    for (std::size_t col = 0; col < 576U; ++col) {
      expect(decoded[col] == ref_k576[std::size_t(row) * 576U + col],
             "q8_g64 K=576 decode_weight_row 0-ULP mismatch");
    }
  }

  // 4. Negative: spurious nax_high2 plane on bits == 8 must be rejected
  const auto p_spurious = tmp_dir / "bad_high2.omlxm5";
  write_bytes(p_spurious,
              build_affine8_pretiled_artifact(16U, 512U, 64U, true, false));
  bool rejected_spurious = false;
  try {
    static_cast<void>(omlx::m5::ArtifactModel::open(p_spurious, false));
  } catch (const std::exception &) {
    rejected_spurious = true;
  }
  expect(rejected_spurious,
         "spurious nax_high2 plane on q8 oq_nax_tiled_g64_v1 was accepted");

  // 5. Negative: 4-bit half-size nax_codes on bits == 8 must be rejected
  const auto p_half = tmp_dir / "bad_half_codes.omlxm5";
  write_bytes(p_half,
              build_affine8_pretiled_artifact(16U, 512U, 64U, false, true));
  bool rejected_half = false;
  try {
    static_cast<void>(omlx::m5::ArtifactModel::open(p_half, false));
  } catch (const std::exception &) {
    rejected_half = true;
  }
  expect(rejected_half,
         "half-size nax_codes on q8 oq_nax_tiled_g64_v1 was accepted");
}

std::uint32_t pi64_ref(std::uint32_t off) {
  return ((off & 12U) << 2U) | ((off >> 2U) & 12U) | (off & 3U);
}

void fwht64_ref(std::vector<float> &v) {
  expect(v.size() % 64U == 0U, "fwht64_ref length must be multiple of 64");
  for (std::size_t base = 0; base < v.size(); base += 64U) {
    for (std::size_t h = 1; h < 64U; h <<= 1) {
      for (std::size_t i = 0; i < 64U; i += (h << 1)) {
        for (std::size_t j = 0; j < h; ++j) {
          const float a = v[base + i + j];
          const float b = v[base + i + j + h];
          v[base + i + j] = a + b;
          v[base + i + j + h] = a - b;
        }
      }
    }
    for (std::size_t i = 0; i < 64U; ++i) {
      v[base + i] *= 0.125F;
    }
  }
}

std::vector<std::byte> build_v2_affine_lane_artifact(
    std::uint32_t bits, std::uint32_t group_size, std::uint32_t n,
    std::uint32_t k, bool with_fwht64, std::uint32_t version_override,
    std::uint32_t flags_override, const std::string &layout_override,
    const std::string &transform_override,
    std::vector<float> *out_raw_stored = nullptr,
    std::vector<float> *out_logical_unrotated = nullptr,
    std::array<char, 8> magic_override = omlx::m5::kArtifactMagic,
    const std::string &schema_override = "") {
  const std::uint32_t bn = (n >= 65536U) ? 32U : 16U;
  const std::uint32_t padded_n = ((n + bn - 1U) / bn) * bn;
  const std::uint32_t padded_k = ((k + 127U) / 128U) * 128U;
  const std::uint32_t k_groups64 = k / 64U;
  const std::uint32_t sb_groups = k / group_size;

  const std::size_t codes_bytes =
      bits == 8U ? std::size_t(padded_n) * k
      : bits == 3U ? std::size_t(padded_n) * (k / 4U)
                   : std::size_t(padded_n) * (k / 2U);
  const std::size_t high_bytes =
      bits == 3U ? std::size_t(padded_n) * (k / 8U)
      : (bits == 5U || bits == 6U) ? std::size_t(padded_n) * (k / 4U)
                                   : 0U;
  std::vector<std::byte> nax_codes(codes_bytes, std::byte{0});
  std::vector<std::byte> nax_high(high_bytes, std::byte{0});
  std::vector<std::byte> nax_sb(std::size_t(k_groups64) * padded_n * 4U,
                                std::byte{0});

  if (out_raw_stored != nullptr) {
    out_raw_stored->assign(std::size_t(n) * k, 0.0F);
  }
  const std::uint32_t qmask = (1U << bits) - 1U;
  for (std::uint32_t row = 0; row < n; ++row) {
    const std::uint32_t tile_n = row / bn;
    const std::uint32_t rn = row % bn;
    for (std::uint32_t sg = 0; sg < sb_groups; ++sg) {
      const float sc_raw = 0.02F * float((sg % 5U) + 1U) + 0.002F * float(row % 7U);
      const float bi_raw = -0.75F + 0.04F * float((row + sg) % 9U);
      const std::uint32_t packed_sb =
          static_cast<std::uint32_t>(float_to_bf16_bits(sc_raw)) |
          (static_cast<std::uint32_t>(float_to_bf16_bits(bi_raw)) << 16U);
      if (group_size == 128U) {
        std::memcpy(nax_sb.data() + (std::size_t(2U * sg) * padded_n + row) * 4U,
                    &packed_sb, 4U);
        std::memcpy(
            nax_sb.data() + (std::size_t(2U * sg + 1U) * padded_n + row) * 4U,
            &packed_sb, 4U);
      } else {
        std::memcpy(nax_sb.data() + (std::size_t(sg) * padded_n + row) * 4U,
                    &packed_sb, 4U);
      }
    }
    for (std::uint32_t col = 0; col < k; ++col) {
      const std::uint32_t q = (row * 29U + col * 17U + 3U) & qmask;
      const std::uint32_t g64 = col / 64U;
      const std::uint32_t off = col % 64U;
      const std::uint32_t slot = pi64_ref(off);
      const std::size_t tile_idx = std::size_t(tile_n) * k_groups64 + g64;
      if (bits == 8U) {
        nax_codes[tile_idx * (std::size_t(bn) * 64U) + std::size_t(rn) * 64U + slot] =
            static_cast<std::byte>(q);
      } else if (bits == 3U) {
        auto &cb = nax_codes[tile_idx * (std::size_t(bn) * 16U) +
                             std::size_t(rn) * 16U + slot / 4U];
        cb = static_cast<std::byte>(
            static_cast<std::uint8_t>(cb) |
            static_cast<std::uint8_t>((q & 3U) << ((slot & 3U) * 2U)));
        auto &hb = nax_high[tile_idx * (std::size_t(bn) * 8U) +
                            std::size_t(rn) * 8U + slot / 8U];
        hb = static_cast<std::byte>(
            static_cast<std::uint8_t>(hb) |
            static_cast<std::uint8_t>(((q >> 2U) & 1U) << (slot & 7U)));
      } else {
        auto &cb = nax_codes[tile_idx * (std::size_t(bn) * 32U) +
                             std::size_t(rn) * 32U + slot / 2U];
        cb = static_cast<std::byte>(
            static_cast<std::uint8_t>(cb) |
            static_cast<std::uint8_t>((q & 0x0FU) << ((slot & 1U) * 4U)));
        if (bits == 5U || bits == 6U) {
          auto &hb = nax_high[tile_idx * (std::size_t(bn) * 16U) +
                              std::size_t(rn) * 16U + slot / 4U];
          const std::uint32_t hval =
              bits == 5U ? ((q >> 4U) & 1U) : ((q >> 4U) & 3U);
          hb = static_cast<std::byte>(
              static_cast<std::uint8_t>(hb) |
              static_cast<std::uint8_t>(hval << ((slot & 3U) * 2U)));
        }
      }
      if (out_raw_stored != nullptr) {
        std::uint32_t packed_sb = 0;
        std::memcpy(&packed_sb,
                    nax_sb.data() + (std::size_t(g64) * padded_n + row) * 4U, 4U);
        const float sc =
            bf16_bits_to_float(static_cast<std::uint16_t>(packed_sb & 0xFFFFU));
        const float bi =
            bf16_bits_to_float(static_cast<std::uint16_t>(packed_sb >> 16U));
        (*out_raw_stored)[std::size_t(row) * k + col] = std::fma(sc, float(q), bi);
      }
    }
  }
  if (out_logical_unrotated != nullptr && out_raw_stored != nullptr) {
    *out_logical_unrotated = *out_raw_stored;
    if (with_fwht64) {
      for (std::uint32_t row = 0; row < n; ++row) {
        std::vector<float> r(out_logical_unrotated->begin() + std::ptrdiff_t(row * k),
                             out_logical_unrotated->begin() +
                                 std::ptrdiff_t((row + 1U) * k));
        fwht64_ref(r);
        std::copy(r.begin(), r.end(),
                  out_logical_unrotated->begin() + std::ptrdiff_t(row * k));
      }
    }
  }

  std::vector<std::byte> payload;
  const auto align_payload = [&](std::size_t alignment) {
    while (payload.size() % alignment != 0U) {
      payload.push_back(std::byte{0});
    }
  };
  const std::uint64_t p_codes_off = payload.size();
  payload.insert(payload.end(), nax_codes.begin(), nax_codes.end());
  align_payload(256U);
  std::uint64_t p_high_off = 0;
  if (!nax_high.empty()) {
    p_high_off = payload.size();
    payload.insert(payload.end(), nax_high.begin(), nax_high.end());
    align_payload(256U);
  }
  const std::uint64_t p_sb_off = payload.size();
  payload.insert(payload.end(), nax_sb.begin(), nax_sb.end());
  const std::uint64_t obj_bytes = payload.size();
  const auto obj_sha = omlx::m5::artifact_sha256_hex(payload);

  const std::string fmt = "oq_affine_q" + std::to_string(bits) + "_g" +
                          std::to_string(group_size) + "_bf16_v1";
  const std::string layout =
      layout_override.empty()
          ? (group_size == 128U ? "oq_nax_lane_g128_v2" : "oq_nax_lane_g64_v2")
          : layout_override;
  const std::string schema =
      !schema_override.empty()
          ? schema_override
          : (version_override == 2U ? std::string(omlx::m5::kArtifactSchemaV2)
                                    : std::string(omlx::m5::kArtifactSchemaV1));
  const std::string transform =
      transform_override.empty() ? (with_fwht64 ? "fwht64" : "")
                                 : transform_override;

  std::ostringstream json;
  json << "{\"bindings\":[{\"activation_policy\":\"A16Only\","
       << "\"format\":\"" << fmt << "\",\"in_features\":" << k
       << ",\"leading_shape\":[],\"name\":\"model.layers.0.mlp.down_proj\","
       << "\"object_id\":0,\"out_features\":" << n << ",\"use\":\"mlp_down\"}],"
       << "\"container_version\":" << version_override << ",";
  if (version_override == 2U) {
    json << "\"format_features\":{\"fwht64_prerotated\":"
         << (with_fwht64 ? "true" : "false")
         << ",\"fwht64_targets\":[\"mlp_down\"],"
         << "\"nax_lane_layout\":\"pi64_quartet_v2\"},";
  }
  json << "\"model\":{\"source_profile\":\"oq_affine\","
       << "\"source_repo\":\"test/v2\",\"source_revision\":\"rev2\"},"
       << "\"objects\":[{\"format\":\"" << fmt << "\",\"id\":0,";
  if (!transform.empty()) {
    json << "\"input_transform\":\"" << transform << "\",";
  }
  json << "\"layout\":\"" << layout
       << "\",\"name\":\"model.layers.0.mlp.down_proj\","
       << "\"object_bytes\":" << obj_bytes << ",\"object_offset\":0,"
       << "\"object_sha256\":\"" << obj_sha << "\",\"padded_k\":" << padded_k
       << ",\"planes\":["
       << "{\"alignment\":256,\"bytes\":" << nax_codes.size() << ",\"crc32\":\""
       << hex_crc32(omlx::m5::artifact_crc32(nax_codes))
       << "\",\"kind\":\"nax_codes\",\"offset\":" << p_codes_off
       << ",\"sha256\":\"" << omlx::m5::artifact_sha256_hex(nax_codes) << "\"},";
  if (!nax_high.empty()) {
    const std::string hkind = (bits == 3U) ? "nax_high1" : "nax_high2";
    json << "{\"alignment\":256,\"bytes\":" << nax_high.size() << ",\"crc32\":\""
         << hex_crc32(omlx::m5::artifact_crc32(nax_high)) << "\",\"kind\":\""
         << hkind << "\",\"offset\":" << p_high_off << ",\"sha256\":\""
         << omlx::m5::artifact_sha256_hex(nax_high) << "\"},";
  }
  json << "{\"alignment\":256,\"bytes\":" << nax_sb.size() << ",\"crc32\":\""
       << hex_crc32(omlx::m5::artifact_crc32(nax_sb))
       << "\",\"kind\":\"nax_sb\",\"offset\":" << p_sb_off << ",\"sha256\":\""
       << omlx::m5::artifact_sha256_hex(nax_sb) << "\"}"
       << "],\"shape\":[" << n << "," << k
       << "],\"source_tensors\":[\"model.layers.0.mlp.down_proj.weight\"]}],"
       << "\"payload_bytes\":" << payload.size() << ",\"schema\":\"" << schema
       << "\",\"views\":[]}";

  const auto manifest_str = json.str();
  const auto manifest_bytes =
      std::as_bytes(std::span(manifest_str.data(), manifest_str.size()));
  const std::uint64_t raw_end = 64ULL + manifest_bytes.size();
  const std::uint64_t payload_offset = (raw_end + 16383ULL) & ~16383ULL;
  const std::uint32_t manifest_crc = omlx::m5::artifact_crc32(manifest_bytes);

  std::vector<std::byte> file;
  for (char c : magic_override) {
    file.push_back(static_cast<std::byte>(c));
  }
  append_u32(file, version_override);
  append_u32(file, 64U);
  append_u64(file, 64ULL);
  append_u64(file, manifest_bytes.size());
  append_u64(file, payload_offset);
  append_u64(file, payload.size());
  append_u32(file, 1U);
  append_u32(file, manifest_crc);
  const std::uint32_t header_crc =
      omlx::m5::artifact_crc32(std::span<const std::byte>(file.data(), 56U));
  append_u32(file, header_crc);
  append_u32(file, flags_override);
  file.insert(file.end(), manifest_bytes.begin(), manifest_bytes.end());
  file.resize(static_cast<std::size_t>(payload_offset), std::byte{0});
  file.insert(file.end(), payload.begin(), payload.end());
  return file;
}

void test_v2_artifact_pi64_fwht64_and_materialization() {
  // Verify pi64 involution on all 64 offsets
  for (std::uint32_t off = 0; off < 64U; ++off) {
    expect(pi64_ref(pi64_ref(off)) == off, "pi64 is not involutive");
  }

  const auto tmp_dir = std::filesystem::temp_directory_path() /
                       ("omlx-m5-b0-v2-" + std::to_string(::getpid()));
  std::filesystem::create_directories(tmp_dir);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() { std::filesystem::remove_all(dir); }
  } cleanup{tmp_dir};

  const auto write_bytes = [](const std::filesystem::path &p,
                              const std::vector<std::byte> &data) {
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char *>(data.data()),
              static_cast<std::streamsize>(data.size()));
  };

  auto ctx = omlx::m5::MetalContext::create();
  constexpr std::array<std::pair<std::uint32_t, std::uint32_t>, 6> kConfigs = {
      {{3U, 64U}, {4U, 64U}, {5U, 64U}, {6U, 64U}, {8U, 64U}, {5U, 128U}}};

  for (const auto [bits, gs] : kConfigs) {
    for (const bool with_fwht : {false, true}) {
      const std::uint32_t flags =
          omlx::m5::kArtifactFlagNaxLaneV2 |
          (with_fwht ? omlx::m5::kArtifactFlagFwht64 : 0U);
      std::vector<float> raw_ref;
      std::vector<float> logical_ref;
      const auto p = tmp_dir / ("v2_q" + std::to_string(bits) + "_g" +
                                std::to_string(gs) +
                                (with_fwht ? "_fwht.miv" : "_plain.miv"));
      write_bytes(p, build_v2_affine_lane_artifact(
                         bits, gs, 20U, 512U, with_fwht, 2U, flags, "", "",
                         &raw_ref, &logical_ref));
      const auto art = omlx::m5::ArtifactModel::open(p, true);
      expect(art.summary().container_version == 2U &&
                 art.summary().container_flags == flags,
             "v2 summary version/flags mismatch");
      const auto &obj = art.object(0U);
      expect(obj.has_fwht64() == with_fwht &&
                 obj.input_transform == (with_fwht ? "fwht64" : "none"),
             "ArtifactObject input_transform mismatch");

      for (const std::uint32_t row : {0U, 15U, 16U, 19U}) {
        const auto dec_raw =
            art.decode_weight_row(obj, row, 0U, 512U, /*logical_unrotated=*/false);
        const auto dec_log =
            art.decode_weight_row(obj, row, 0U, 512U, /*logical_unrotated=*/true);
        const auto dec_slice =
            art.decode_weight_row(obj, row, 11U, 83U, /*logical_unrotated=*/true);
        for (std::size_t col = 0; col < 512U; ++col) {
          expect(dec_raw[col] == raw_ref[std::size_t(row) * 512U + col],
                 "v2 pi64 raw decode_weight_row mismatch");
          expect(dec_log[col] == logical_ref[std::size_t(row) * 512U + col],
                 "v2 fwht64 logical decode_weight_row mismatch");
        }
        for (std::size_t i = 0; i < 83U; ++i) {
          expect(dec_slice[i] == logical_ref[std::size_t(row) * 512U + 11U + i],
                 "v2 unaligned sub-slice decode_weight_row mismatch");
        }
      }

      // Materialization propagation through parent_view and binding_view
      auto plan = omlx::m5::plan_model_materialization(
          art, ctx, {.require_verified_payload = true});
      auto mat = omlx::m5::materialize_model(art, std::move(plan), ctx);
      const auto pv = mat.parent_view(0U);
      const auto bv = mat.binding_view("model.layers.0.mlp.down_proj");
      expect(pv.has_fwht64() == with_fwht &&
                 pv.input_transform == obj.input_transform &&
                 bv.weight.has_fwht64() == with_fwht &&
                 bv.weight.input_transform == obj.input_transform,
             "MaterializedWeightView did not propagate input_transform");
    }
  }

  // Negative checks: invalid version, invalid flags, v1 + v2 features, mismatched group layout
  const auto expect_open_fail = [&](const std::filesystem::path &path,
                                    const std::string &why) {
    bool failed = false;
    try {
      static_cast<void>(omlx::m5::ArtifactModel::open(path, false));
    } catch (const std::exception &) {
      failed = true;
    }
    expect(failed, why);
  };

  const auto p_bad_flags = tmp_dir / "bad_v2_flags.miv";
  write_bytes(p_bad_flags,
              build_v2_affine_lane_artifact(4U, 64U, 16U, 512U, true, 2U, 0x10U,
                                            "", ""));
  expect_open_fail(p_bad_flags, "v2 artifact with reserved flags=0x10 accepted");

  const auto p_bad_ver = tmp_dir / "bad_v3.miv";
  write_bytes(p_bad_ver,
              build_v2_affine_lane_artifact(4U, 64U, 16U, 512U, false, 3U, 0U,
                                            "", ""));
  expect_open_fail(p_bad_ver, "unsupported version=3 artifact accepted");

  const auto p_v1_lane = tmp_dir / "bad_v1_lane_v2.miv";
  write_bytes(p_v1_lane,
              build_v2_affine_lane_artifact(4U, 64U, 16U, 512U, false, 1U, 0U,
                                            "oq_nax_lane_g64_v2", ""));
  expect_open_fail(p_v1_lane, "v1 artifact with oq_nax_lane_g64_v2 accepted");

  const auto p_v1_fwht = tmp_dir / "bad_v1_fwht.miv";
  write_bytes(p_v1_fwht,
              build_v2_affine_lane_artifact(4U, 64U, 16U, 512U, true, 1U, 0U,
                                            "oq_nax_tiled_g64_v1", "fwht64"));
  expect_open_fail(p_v1_fwht, "v1 artifact with input_transform=fwht64 accepted");

  const auto p_bad_xf = tmp_dir / "bad_transform.miv";
  write_bytes(p_bad_xf,
              build_v2_affine_lane_artifact(4U, 64U, 16U, 512U, false, 2U, 0x2U,
                                            "oq_nax_lane_g64_v2", "hadamard128"));
  expect_open_fail(p_bad_xf, "v2 artifact with unknown input_transform accepted");

  const auto p_bad_gs = tmp_dir / "bad_gs_layout.miv";
  write_bytes(p_bad_gs,
              build_v2_affine_lane_artifact(4U, 128U, 16U, 512U, false, 2U, 0x2U,
                                            "oq_nax_lane_g64_v2", ""));
  expect_open_fail(p_bad_gs, "g128 affine format with oq_nax_lane_g64_v2 accepted");
}

void test_dual_magic_and_schema_interop() {
  const auto tmp_dir = std::filesystem::temp_directory_path() /
                       ("omlx-m5-b0-brand-" + std::to_string(::getpid()));
  std::filesystem::create_directories(tmp_dir);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() { std::filesystem::remove_all(dir); }
  } cleanup{tmp_dir};

  const auto write_bytes = [](const std::filesystem::path &p,
                              const std::vector<std::byte> &data) {
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char *>(data.data()),
              static_cast<std::streamsize>(data.size()));
  };
  const auto expect_open_fail = [&](const std::filesystem::path &path,
                                    const std::string &why) {
    bool failed = false;
    try {
      static_cast<void>(omlx::m5::ArtifactModel::open(path, true));
    } catch (const std::exception &) {
      failed = true;
    }
    expect(failed, why);
  };

  auto ctx = omlx::m5::MetalContext::create();

  // 1) v1: accept both MIV00001 + miv-artifact-v1 AND legacy OMLXM5A1 + omlx-m5-artifact-v1
  const std::array<std::pair<std::array<char, 8>, std::string_view>, 2> v1_cases = {{
      {omlx::m5::kArtifactMagic, omlx::m5::kArtifactSchemaV1},
      {omlx::m5::kLegacyArtifactMagic, omlx::m5::kLegacyArtifactSchemaV1},
  }};
  for (std::size_t idx = 0; idx < v1_cases.size(); ++idx) {
    const auto &[magic, schema] = v1_cases[idx];
    const auto path = tmp_dir / ("v1_brand_" + std::to_string(idx) + ".miv");
    write_bytes(path, build_test_artifact(omlx::m5::kPayloadAlignment, magic, schema));
    const auto art = omlx::m5::ArtifactModel::open(path, true);
    expect(art.summary().container_version == 1U &&
               art.summary().container_magic == std::string(magic.data(), magic.size()) &&
               art.summary().manifest_schema == schema,
           "v1 dual-branding summary mismatch");
    auto plan = omlx::m5::plan_model_materialization(
        art, ctx, {.require_verified_payload = true});
    auto mat = omlx::m5::materialize_model(art, std::move(plan), ctx);
    expect(mat.parent_view("linear").format == "oq_affine_q4_g64_bf16_v1",
           "v1 dual-branding materialization mismatch");
  }

  // 2) v2: accept both MIV00001 + miv-artifact-v2 AND legacy OMLXM5A1 + omlx-m5-artifact-v2
  const std::array<std::pair<std::array<char, 8>, std::string>, 2> v2_cases = {{
      {omlx::m5::kArtifactMagic, std::string(omlx::m5::kArtifactSchemaV2)},
      {omlx::m5::kLegacyArtifactMagic, std::string(omlx::m5::kLegacyArtifactSchemaV2)},
  }};
  const std::uint32_t v2_flags =
      omlx::m5::kArtifactFlagFwht64 | omlx::m5::kArtifactFlagNaxLaneV2;
  for (std::size_t idx = 0; idx < v2_cases.size(); ++idx) {
    const auto &[magic, schema] = v2_cases[idx];
    std::vector<float> logical_ref;
    std::vector<float> raw_ref;
    const auto path = tmp_dir / ("v2_brand_" + std::to_string(idx) + ".miv");
    write_bytes(path, build_v2_affine_lane_artifact(
                          4U, 64U, 16U, 512U, true, 2U, v2_flags, "", "",
                          &raw_ref, &logical_ref, magic, schema));
    const auto art = omlx::m5::ArtifactModel::open(path, true);
    expect(art.summary().container_version == 2U &&
               art.summary().container_flags == v2_flags &&
               art.summary().container_magic == std::string(magic.data(), magic.size()) &&
               art.summary().manifest_schema == schema,
           "v2 dual-branding summary mismatch");
    const auto dec = art.decode_weight_row(art.object(0U), 0U, 0U, 512U, true);
    for (std::size_t col = 0; col < 512U; ++col) {
      expect(dec[col] == logical_ref[col], "v2 dual-branding decode mismatch");
    }
    auto plan = omlx::m5::plan_model_materialization(
        art, ctx, {.require_verified_payload = true});
    auto mat = omlx::m5::materialize_model(art, std::move(plan), ctx);
    expect(mat.parent_view(0U).has_fwht64(),
           "v2 dual-branding materialization lost fwht64");
  }

  // 3) Reject unknown magics (including rejected alternate magic and random magic)
  const std::array<std::array<char, 8>, 2> invalid_magics = {{
      {'M', 'I', 'V', 'A', 'R', 'T', '0', '1'},
      {'B', 'A', 'D', 'M', 'A', 'G', 'I', 'C'},
  }};
  for (std::size_t i = 0; i < invalid_magics.size(); ++i) {
    const auto p1 = tmp_dir / ("bad_magic_v1_" + std::to_string(i) + ".miv");
    write_bytes(p1, build_test_artifact(omlx::m5::kPayloadAlignment, invalid_magics[i],
                                        omlx::m5::kArtifactSchemaV1));
    expect_open_fail(p1, "invalid v1 magic accepted");

    const auto p2 = tmp_dir / ("bad_magic_v2_" + std::to_string(i) + ".miv");
    write_bytes(p2, build_v2_affine_lane_artifact(
                        4U, 64U, 16U, 512U, true, 2U, v2_flags, "", "",
                        nullptr, nullptr, invalid_magics[i],
                        std::string(omlx::m5::kArtifactSchemaV2)));
    expect_open_fail(p2, "invalid v2 magic accepted");
  }

  // 4) Strict version/schema matching: reject cross-version and unknown schemas
  const auto p_v1_with_v2_new = tmp_dir / "v1_with_v2_new_schema.miv";
  write_bytes(p_v1_with_v2_new,
              build_test_artifact(omlx::m5::kPayloadAlignment,
                                  omlx::m5::kArtifactMagic,
                                  omlx::m5::kArtifactSchemaV2));
  expect_open_fail(p_v1_with_v2_new, "v1 accepted miv-artifact-v2 schema");

  const auto p_v1_with_v2_leg = tmp_dir / "v1_with_v2_legacy_schema.miv";
  write_bytes(p_v1_with_v2_leg,
              build_test_artifact(omlx::m5::kPayloadAlignment,
                                  omlx::m5::kLegacyArtifactMagic,
                                  omlx::m5::kLegacyArtifactSchemaV2));
  expect_open_fail(p_v1_with_v2_leg, "v1 accepted omlx-m5-artifact-v2 schema");

  const auto p_v2_with_v1_new = tmp_dir / "v2_with_v1_new_schema.miv";
  write_bytes(p_v2_with_v1_new,
              build_v2_affine_lane_artifact(
                  4U, 64U, 16U, 512U, false, 2U, omlx::m5::kArtifactFlagNaxLaneV2,
                  "", "", nullptr, nullptr, omlx::m5::kArtifactMagic,
                  std::string(omlx::m5::kArtifactSchemaV1)));
  expect_open_fail(p_v2_with_v1_new, "v2 accepted miv-artifact-v1 schema");

  const auto p_v2_with_v1_leg = tmp_dir / "v2_with_v1_legacy_schema.miv";
  write_bytes(p_v2_with_v1_leg,
              build_v2_affine_lane_artifact(
                  4U, 64U, 16U, 512U, false, 2U, omlx::m5::kArtifactFlagNaxLaneV2,
                  "", "", nullptr, nullptr, omlx::m5::kLegacyArtifactMagic,
                  std::string(omlx::m5::kLegacyArtifactSchemaV1)));
  expect_open_fail(p_v2_with_v1_leg, "v2 accepted omlx-m5-artifact-v1 schema");

  const auto p_bad_schema = tmp_dir / "bad_unknown_schema.miv";
  write_bytes(p_bad_schema,
              build_test_artifact(omlx::m5::kPayloadAlignment,
                                  omlx::m5::kArtifactMagic,
                                  "unknown-artifact-v1"));
  expect_open_fail(p_bad_schema, "v1 accepted unknown schema");
}

void test_mivfp4_v21_pad64_2d_and_3d_expert_contract() {
  const auto tmp_dir = std::filesystem::temp_directory_path() /
                       ("omlx-m5-b0-mivfp4-" + std::to_string(::getpid()));
  std::filesystem::create_directories(tmp_dir);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() { std::filesystem::remove_all(dir); }
  } cleanup{tmp_dir};

  const auto write_bytes = [](const std::filesystem::path &p,
                              const std::vector<std::byte> &data) {
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char *>(data.data()),
              static_cast<std::streamsize>(data.size()));
  };

  auto ctx = omlx::m5::MetalContext::create();

  // Object 0: 2D mivfp4_gauss_g64_s16_v1 with unaligned N=19, K=96 (padded_k=128 < 512!) + fwht64
  // Object 1: 3D MoE mivfp4_e2m1_g64_s16_v1 with E=3, N=19 (padded_n=32), K=96 (padded_k=128)
  constexpr std::uint32_t kN2d = 19U;
  constexpr std::uint32_t kK = 96U;
  constexpr std::uint32_t kPaddedK = 128U;
  constexpr std::uint32_t kGroups = kPaddedK / 64U;
  constexpr std::uint32_t kBn = 16U;
  constexpr std::uint32_t kPaddedN2d = 32U;
  constexpr std::array<int, 8> kGaussMag = {0, 1, 3, 5, 7, 10, 13, 18};
  constexpr std::array<int, 8> kE2m1Mag = {0, 1, 2, 3, 4, 6, 8, 12};

  std::vector<std::byte> codes_2d(std::size_t(kPaddedN2d) * (kPaddedK / 2U),
                                  std::byte{0});
  std::vector<std::byte> ms_2d(std::size_t(kGroups) * kPaddedN2d * 4U,
                               std::byte{0});
  std::vector<float> ref_2d_raw(std::size_t(kN2d) * kPaddedK, 0.0F);
  std::vector<float> ref_2d_unrot(std::size_t(kN2d) * kK, 0.0F);

  for (std::uint32_t r = 0; r < kN2d; ++r) {
    const std::uint32_t tn = r / kBn;
    const std::uint32_t rn = r % kBn;
    for (std::uint32_t g = 0; g < kGroups; ++g) {
      const std::uint16_t sg_bf = float_to_bf16_bits(0.015625F * float(g + 1U));
      const float sg = bf16_bits_to_float(sg_bf);
      const std::uint32_t u0 = (r + g + 1U) % 7U + 1U;
      const std::uint32_t u1 = (r + g + 2U) % 7U + 1U;
      const std::uint32_t u2 = (r + g + 3U) % 7U + 1U;
      const std::uint32_t u3 = (g == 1U) ? 0U : ((r + 4U) % 7U + 1U);
      const std::uint32_t ms_u =
          static_cast<std::uint32_t>(sg_bf) | (u0 << 16U) | (u1 << 20U) |
          (u2 << 24U) | (u3 << 28U);
      std::memcpy(ms_2d.data() + (std::size_t(g) * kPaddedN2d + r) * 4U, &ms_u,
                  4U);
      const std::array<std::uint32_t, 4> us = {u0, u1, u2, u3};
      for (std::uint32_t off = 0; off < 64U; ++off) {
        const std::uint32_t nib = (r * 13U + g * 7U + off) & 0x0FU;
        const std::uint32_t slot = pi64_ref(off);
        const std::size_t tile_idx = std::size_t(tn) * kGroups + g;
        auto &cb = codes_2d[tile_idx * (std::size_t(kBn) * 32U) +
                            std::size_t(rn) * 32U + slot / 2U];
        cb = static_cast<std::byte>(
            static_cast<std::uint8_t>(cb) |
            static_cast<std::uint8_t>(nib << ((slot & 1U) * 4U)));
        const int mag = kGaussMag[nib & 7U];
        const int unit = (nib & 8U) != 0U ? -mag : mag;
        ref_2d_raw[std::size_t(r) * kPaddedK + g * 64U + off] =
            sg * float(unit * static_cast<int>(us[off / 16U]));
      }
    }
    std::vector<float> row_unrot(
        ref_2d_raw.begin() + std::ptrdiff_t(r * kPaddedK),
        ref_2d_raw.begin() + std::ptrdiff_t((r + 1U) * kPaddedK));
    fwht64_ref(row_unrot);
    std::copy(row_unrot.begin(), row_unrot.begin() + std::ptrdiff_t(kK),
              ref_2d_unrot.begin() + std::ptrdiff_t(r * kK));
  }

  constexpr std::uint32_t kE = 3U;
  constexpr std::uint32_t kNe = 19U;
  constexpr std::uint32_t kPaddedNe = 32U;
  std::vector<std::byte> codes_3d(
      std::size_t(kE) * kPaddedNe * (kPaddedK / 2U), std::byte{0});
  std::vector<std::byte> ms_3d(
      std::size_t(kE) * kGroups * kPaddedNe * 4U, std::byte{0});
  std::vector<float> ref_3d(std::size_t(kE) * kNe * kK, 0.0F);
  for (std::uint32_t e = 0; e < kE; ++e) {
    for (std::uint32_t r = 0; r < kNe; ++r) {
      const std::uint32_t tn = r / kBn;
      const std::uint32_t rn = r % kBn;
      for (std::uint32_t g = 0; g < kGroups; ++g) {
        const std::uint16_t sg_bf =
            float_to_bf16_bits(0.03125F * float(e + g + 1U));
        const float sg = bf16_bits_to_float(sg_bf);
        const std::uint32_t u0 = (e + r + 1U) % 10U + 1U;
        const std::uint32_t u1 = (e + r + 3U) % 10U + 1U;
        const std::uint32_t u2 = (g == 0U) ? ((r + 2U) % 10U + 1U) : 4U;
        const std::uint32_t u3 = (g == 0U) ? ((e + 5U) % 10U + 1U) : 0U;
        const std::uint32_t ms_u =
            static_cast<std::uint32_t>(sg_bf) | (u0 << 16U) | (u1 << 20U) |
            (u2 << 24U) | (u3 << 28U);
        std::memcpy(ms_3d.data() +
                        ((std::size_t(e) * kGroups + g) * kPaddedNe + r) * 4U,
                    &ms_u, 4U);
        const std::array<std::uint32_t, 4> us = {u0, u1, u2, u3};
        for (std::uint32_t off = 0; off < 64U; ++off) {
          const std::uint32_t col = g * 64U + off;
          const std::uint32_t nib =
              col < kK ? ((e * 11U + r * 5U + col) & 0x0FU) : 0U;
          const std::uint32_t slot = pi64_ref(off);
          const std::size_t e_base =
              std::size_t(e) * (kPaddedNe / kBn) * kGroups * (kBn * 32U);
          const std::size_t tile_idx = std::size_t(tn) * kGroups + g;
          auto &cb = codes_3d[e_base + tile_idx * (std::size_t(kBn) * 32U) +
                              std::size_t(rn) * 32U + slot / 2U];
          cb = static_cast<std::byte>(
              static_cast<std::uint8_t>(cb) |
              static_cast<std::uint8_t>(nib << ((slot & 1U) * 4U)));
          if (col < kK) {
            const int mag = kE2m1Mag[nib & 7U];
            const int unit = (nib & 8U) != 0U ? -mag : mag;
            ref_3d[(std::size_t(e) * kNe + r) * kK + col] =
                sg * float(unit * static_cast<int>(us[off / 16U]));
          }
        }
      }
    }
  }

  std::vector<std::byte> payload;
  const auto align_payload = [&](std::size_t alignment) {
    while (payload.size() % alignment != 0U) {
      payload.push_back(std::byte{0});
    }
  };
  const std::uint64_t o0_off = 0U;
  const std::uint64_t o0_p0 = payload.size();
  payload.insert(payload.end(), codes_2d.begin(), codes_2d.end());
  align_payload(256U);
  const std::uint64_t o0_p1 = payload.size();
  payload.insert(payload.end(), ms_2d.begin(), ms_2d.end());
  const std::uint64_t o0_bytes = payload.size() - o0_off;
  const auto o0_sha = omlx::m5::artifact_sha256_hex(
      std::span<const std::byte>(payload).subspan(o0_off, o0_bytes));

  align_payload(256U);
  const std::uint64_t o1_off = payload.size();
  const std::uint64_t o1_p0 = payload.size();
  payload.insert(payload.end(), codes_3d.begin(), codes_3d.end());
  align_payload(256U);
  const std::uint64_t o1_p1 = payload.size();
  payload.insert(payload.end(), ms_3d.begin(), ms_3d.end());
  const std::uint64_t o1_bytes = payload.size() - o1_off;
  const auto o1_sha = omlx::m5::artifact_sha256_hex(
      std::span<const std::byte>(payload).subspan(o1_off, o1_bytes));

  std::ostringstream json;
  json << "{\"bindings\":["
       << "{\"activation_policy\":\"A16Only\","
       << "\"format\":\"mivfp4_gauss_g64_s16_v1\",\"in_features\":" << kK
       << ",\"leading_shape\":[],\"name\":\"model.layers.0.mlp.down_proj\","
       << "\"object_id\":0,\"out_features\":" << kN2d << ",\"use\":\"mlp_down\"},"
       << "{\"activation_policy\":\"A16Only\","
       << "\"format\":\"mivfp4_e2m1_g64_s16_v1\",\"in_features\":" << kK
       << ",\"leading_shape\":[" << kE
       << "],\"name\":\"model.layers.0.mlp.switch_mlp.gate_proj\","
       << "\"object_id\":1,\"out_features\":" << kNe
       << ",\"use\":\"moe_expert_gate\"}"
       << "],\"container_version\":2,"
       << "\"format_features\":{\"canonical_pad64\":true,"
       << "\"fwht64_prerotated\":true,\"fwht64_targets\":[\"mlp_down\"],"
       << "\"mivfp4_formats\":[\"mivfp4_e2m1_g64_s16_v1\",\"mivfp4_gauss_g64_s16_v1\"],"
       << "\"nax_lane_layout\":\"pi64_quartet_v2\"},"
       << "\"model\":{\"source_profile\":\"nvfp4\","
       << "\"source_repo\":\"test/mivfp4\",\"source_revision\":\"v21\"},"
       << "\"objects\":["
       << "{\"format\":\"mivfp4_gauss_g64_s16_v1\",\"id\":0,"
       << "\"input_transform\":\"fwht64\","
       << "\"layout\":\"mivfp4_nax_lane_g64_v2\","
       << "\"name\":\"model.layers.0.mlp.down_proj\","
       << "\"object_bytes\":" << o0_bytes << ",\"object_offset\":" << o0_off
       << ",\"object_sha256\":\"" << o0_sha << "\",\"padded_k\":" << kPaddedK
       << ",\"planes\":["
       << "{\"alignment\":256,\"bytes\":" << codes_2d.size() << ",\"crc32\":\""
       << hex_crc32(omlx::m5::artifact_crc32(codes_2d))
       << "\",\"kind\":\"nax_codes\",\"offset\":" << o0_p0 << ",\"sha256\":\""
       << omlx::m5::artifact_sha256_hex(codes_2d) << "\"},"
       << "{\"alignment\":256,\"bytes\":" << ms_2d.size() << ",\"crc32\":\""
       << hex_crc32(omlx::m5::artifact_crc32(ms_2d))
       << "\",\"kind\":\"nax_ms\",\"offset\":" << o0_p1 << ",\"sha256\":\""
       << omlx::m5::artifact_sha256_hex(ms_2d) << "\"}]"
       << ",\"shape\":[" << kN2d << "," << kK
       << "],\"source_tensors\":[\"down_proj.weight\"]},"
       << "{\"format\":\"mivfp4_e2m1_g64_s16_v1\",\"id\":1,"
       << "\"layout\":\"mivfp4_expert_nax_lane_g64_v2\","
       << "\"name\":\"model.layers.0.mlp.switch_mlp.gate_proj\","
       << "\"object_bytes\":" << o1_bytes << ",\"object_offset\":" << o1_off
       << ",\"object_sha256\":\"" << o1_sha << "\",\"padded_k\":" << kPaddedK
       << ",\"planes\":["
       << "{\"alignment\":256,\"bytes\":" << codes_3d.size() << ",\"crc32\":\""
       << hex_crc32(omlx::m5::artifact_crc32(codes_3d))
       << "\",\"kind\":\"nax_codes\",\"offset\":" << o1_p0 << ",\"sha256\":\""
       << omlx::m5::artifact_sha256_hex(codes_3d) << "\"},"
       << "{\"alignment\":256,\"bytes\":" << ms_3d.size() << ",\"crc32\":\""
       << hex_crc32(omlx::m5::artifact_crc32(ms_3d))
       << "\",\"kind\":\"nax_ms\",\"offset\":" << o1_p1 << ",\"sha256\":\""
       << omlx::m5::artifact_sha256_hex(ms_3d) << "\"}]"
       << ",\"shape\":[" << kE << "," << kNe << "," << kK
       << "],\"source_tensors\":[\"gate_proj.weight\"]}"
       << "],\"payload_bytes\":" << payload.size() << ",\"schema\":\""
       << omlx::m5::kArtifactSchemaV2 << "\",\"views\":[]}";

  const auto manifest_str = json.str();
  const auto manifest_bytes =
      std::as_bytes(std::span(manifest_str.data(), manifest_str.size()));
  const std::uint64_t payload_offset =
      (64ULL + manifest_bytes.size() + 16383ULL) & ~16383ULL;
  const std::uint32_t manifest_crc = omlx::m5::artifact_crc32(manifest_bytes);
  const std::uint32_t flags =
      omlx::m5::kArtifactFlagFwht64 | omlx::m5::kArtifactFlagNaxLaneV2;

  std::vector<std::byte> file;
  for (char c : omlx::m5::kArtifactMagic) {
    file.push_back(static_cast<std::byte>(c));
  }
  append_u32(file, 2U);
  append_u32(file, 64U);
  append_u64(file, 64ULL);
  append_u64(file, manifest_bytes.size());
  append_u64(file, payload_offset);
  append_u64(file, payload.size());
  append_u32(file, 2U);
  append_u32(file, manifest_crc);
  append_u32(file,
             omlx::m5::artifact_crc32(std::span<const std::byte>(file.data(), 56U)));
  append_u32(file, flags);
  file.insert(file.end(), manifest_bytes.begin(), manifest_bytes.end());
  file.resize(static_cast<std::size_t>(payload_offset), std::byte{0});
  file.insert(file.end(), payload.begin(), payload.end());

  const auto p_miv = tmp_dir / "mivfp4_v21.miv";
  write_bytes(p_miv, file);
  const auto art = omlx::m5::ArtifactModel::open(p_miv, true);
  expect(art.objects().size() == 2U, "mivfp4 object count mismatch");

  for (const std::uint32_t r : {0U, 15U, 16U, 18U}) {
    const auto dec_u = art.decode_weight_row(art.object(0U), r, 0U, kK, true);
    const auto dec_r = art.decode_weight_row(art.object(0U), r, 0U, kK, false);
    for (std::uint32_t c = 0; c < kK; ++c) {
      expect(dec_u[c] == ref_2d_unrot[std::size_t(r) * kK + c],
             "mivfp4 2D pad64 fwht64 logical decode 0-ULP mismatch");
      expect(dec_r[c] == ref_2d_raw[std::size_t(r) * kPaddedK + c],
             "mivfp4 2D pad64 raw decode 0-ULP mismatch");
    }
  }
  for (std::uint32_t e = 0; e < kE; ++e) {
    for (const std::uint32_t r : {0U, 15U, 16U, 18U}) {
      const auto dec =
          art.decode_weight_row(art.object(1U), e * kNe + r, 0U, kK, true);
      for (std::uint32_t c = 0; c < kK; ++c) {
        expect(dec[c] == ref_3d[(std::size_t(e) * kNe + r) * kK + c],
               "mivfp4 3D expert NAX decode 0-ULP mismatch");
      }
    }
  }

  auto plan = omlx::m5::plan_model_materialization(
      art, ctx, {.require_verified_payload = true});
  auto mat = omlx::m5::materialize_model(art, std::move(plan), ctx);
  for (std::uint32_t e = 0; e < kE; ++e) {
    const auto ev = mat.expert_view(1U, e);
    expect(ev.layout == "mivfp4_expert_nax_lane_g64_v2" &&
               ev.planes.size() == 2U &&
               ev.planes[0].bytes == std::size_t(kPaddedNe) * (kPaddedK / 2U) &&
               ev.planes[1].bytes == std::size_t(kGroups) * kPaddedNe * 4U,
           "MaterializedModel::expert_view failed on non-16-aligned N=19");
  }
}

void test_mivt_and_engram_row_v2_contracts() {
  const auto tmp_dir = std::filesystem::temp_directory_path() /
                       ("omlx-m5-b0-mivt-" + std::to_string(::getpid()));
  std::filesystem::create_directories(tmp_dir);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() { std::filesystem::remove_all(dir); }
  } cleanup{tmp_dir};

  const auto write_bytes = [](const std::filesystem::path &p,
                              const std::vector<std::byte> &data) {
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char *>(data.data()),
              static_cast<std::streamsize>(data.size()));
  };
  const auto expect_open_fail = [&](const std::filesystem::path &path,
                                    const std::string &why) {
    bool failed = false;
    try {
      static_cast<void>(omlx::m5::ArtifactModel::open(path, true));
    } catch (const std::exception &) {
      failed = true;
    }
    expect(failed, why);
  };

  auto fwht_vec = [](std::vector<float> &v, std::size_t block) {
    const float inv_sqrt = 1.0F / std::sqrt(static_cast<float>(block));
    for (std::size_t base = 0; base < v.size(); base += block) {
      for (std::size_t h = 1; h < block; h <<= 1U) {
        for (std::size_t i = 0; i < block; i += (h << 1U)) {
          for (std::size_t j = 0; j < h; ++j) {
            const float a = v[base + i + j];
            const float b = v[base + i + j + h];
            v[base + i + j] = a + b;
            v[base + i + j + h] = a - b;
          }
        }
      }
      for (std::size_t i = 0; i < block; ++i) {
        v[base + i] *= inv_sqrt;
      }
    }
  };
  auto syav_ref_tile_row = [](const std::vector<std::uint32_t> &tile_words,
                              std::uint32_t ks, std::uint32_t w_words,
                              float unit, float rscale, std::uint32_t rl,
                              std::size_t tile_u32_base, float *out16) {
    static constexpr std::array<std::uint32_t, 4> kSyAv = {
        0x229C08B7U, 0x1721C301U, 0x1CBE79B1U, 0xEF93FDEDU};
    for (std::uint32_t ql = 0; ql < 4U; ++ql) {
      const std::uint32_t q = rl * 4U + ql;
      const std::uint32_t bp = q * ks;
      const std::uint32_t wi = bp >> 5U;
      const std::uint32_t bo = bp & 31U;
      const std::uint32_t w0 = tile_words[tile_u32_base + wi];
      const std::uint32_t raw_win =
          (bo == 0U)
              ? w0
              : ((w0 >> bo) |
                 (tile_words[tile_u32_base + ((wi + 1U) % w_words)]
                  << (32U - bo)));
      const std::uint32_t s16 = raw_win & 0xFFFFU;
      const std::uint32_t r1 = s16 * kSyAv[ql];
      const std::uint32_t d = ((r1 & 0x87878787U) * 0x11U) + r1;
      for (std::uint32_t j = 0; j < 4U; ++j) {
        const std::uint32_t b = (d >> (j * 8U)) & 0xFFU;
        out16[ql * 4U + j] = rscale * unit * (static_cast<float>(b) - 32347.0F / 256.0F);
      }
    }
  };
  auto f16_from_small = [](std::uint32_t idx) -> std::pair<std::uint16_t, float> {
    static constexpr std::array<std::pair<std::uint16_t, float>, 4> kF16 = {{
        {0x3C00U, 1.0F},
        {0x3800U, 0.5F},
        {0x3E00U, 1.5F},
        {0x3A00U, 0.75F},
    }};
    return kF16[idx % kF16.size()];
  };

  struct MivtSpecTest {
    std::string name;
    std::string format;
    std::string layout;
    std::string transform;
    std::uint32_t ks;
    std::uint32_t w_words;
    float unit;
    std::uint32_t e;
    std::uint32_t n;
    std::uint32_t k;
  };
  const std::array<MivtSpecTest, 3> mivt_specs = {{
      {"mivt_t2_2d", "mivt_syav_t2_v1", "mivt_tile16_q4_v1", "none", 8U, 16U,
       0.01878814958035946F, 1U, 19U, 128U},
      {"mivt_t2p5_3d", "mivt_syav_t2p5_v1", "mivt_expert_tile16_q4_v1", "rht64",
       10U, 20U, 0.020539404824376106F, 3U, 19U, 128U},
      {"mivt_t3_2d", "mivt_syav_t3_v1", "mivt_tile16_q4_v1", "rht256", 12U, 24U,
       0.02089974470436573F, 1U, 32U, 256U},
  }};

  struct ObjPlaneData {
    std::string kind;
    std::vector<std::byte> bytes;
  };
  struct BuiltMivt {
    MivtSpecTest spec;
    std::vector<ObjPlaneData> planes;
    std::vector<float> ref_weights;
  };
  std::vector<BuiltMivt> built_mivt;

  for (std::size_t si = 0; si < mivt_specs.size(); ++si) {
    const auto &s = mivt_specs[si];
    const std::uint32_t pn = ((s.n + 15U) / 16U) * 16U;
    const std::uint32_t nt = pn / 16U;
    const std::uint32_t kt = s.k / 16U;
    const std::uint32_t kt_groups = kt / 4U;
    const std::uint32_t w_groups = s.w_words / 4U;

    std::vector<std::uint32_t> logical_words(
        std::size_t(s.e) * nt * kt * s.w_words, 0U);
    for (std::size_t idx = 0; idx < logical_words.size(); ++idx) {
      logical_words[idx] =
          static_cast<std::uint32_t>((idx * 2654435761ULL + si * 97ULL + 13ULL) &
                                    0xFFFFFFFFULL);
    }
    std::vector<std::byte> tq_words(logical_words.size() * 4ULL, std::byte{0});
    for (std::uint32_t e = 0; e < s.e; ++e) {
      for (std::uint32_t tn = 0; tn < nt; ++tn) {
        for (std::uint32_t g = 0; g < kt_groups; ++g) {
          for (std::uint32_t q4 = 0; q4 < w_groups; ++q4) {
            for (std::uint32_t sub = 0; sub < 4U; ++sub) {
              for (std::uint32_t lane = 0; lane < 4U; ++lane) {
                const std::uint32_t tk = g * 4U + sub;
                const std::uint32_t w_idx = q4 * 4U + lane;
                const std::size_t src_i =
                    ((std::size_t(e) * nt + tn) * kt + tk) * s.w_words + w_idx;
                const std::size_t dst_i =
                    ((((std::size_t(e) * nt + tn) * kt_groups + g) * w_groups +
                      q4) *
                         4ULL +
                     sub) *
                        4ULL +
                    lane;
                std::memcpy(tq_words.data() + dst_i * 4ULL,
                            &logical_words[src_i], 4U);
              }
            }
          }
        }
      }
    }

    std::vector<std::byte> tq_rscale(std::size_t(s.e) * pn * 2ULL, std::byte{0});
    std::vector<float> rscale_f(std::size_t(s.e) * pn, 1.0F);
    for (std::uint32_t e = 0; e < s.e; ++e) {
      for (std::uint32_t r = 0; r < pn; ++r) {
        const auto [bits, fval] = f16_from_small(e * 3U + r + static_cast<std::uint32_t>(si));
        rscale_f[std::size_t(e) * pn + r] = fval;
        std::memcpy(tq_rscale.data() + (std::size_t(e) * pn + r) * 2ULL, &bits, 2U);
      }
    }
    std::vector<std::byte> tq_isign(std::size_t(s.e) * (s.k / 8U), std::byte{0});
    std::vector<std::byte> tq_osign(std::size_t(s.e) * (pn / 8U), std::byte{0});
    for (std::size_t i = 0; i < tq_isign.size(); ++i) {
      tq_isign[i] = static_cast<std::byte>((i * 53U + 0xA5U + si) & 0xFFU);
    }
    for (std::size_t i = 0; i < tq_osign.size(); ++i) {
      tq_osign[i] = static_cast<std::byte>((i * 29U + 0x5AU + si) & 0xFFU);
    }

    std::vector<float> ref(std::size_t(s.e) * s.n * s.k, 0.0F);
    const std::size_t rht_b =
        (s.transform == "rht256") ? 256U : ((s.transform == "rht64") ? 64U : 0U);
    for (std::uint32_t e = 0; e < s.e; ++e) {
      for (std::uint32_t tn = 0; tn < nt; ++tn) {
        std::vector<float> panel(16ULL * s.k, 0.0F);
        for (std::uint32_t rl = 0; rl < 16U; ++rl) {
          const float rsc = rscale_f[std::size_t(e) * pn + tn * 16U + rl];
          for (std::uint32_t tk = 0; tk < kt; ++tk) {
            const std::size_t tile_base =
                ((std::size_t(e) * nt + tn) * kt + tk) * s.w_words;
            syav_ref_tile_row(logical_words, s.ks, s.w_words, s.unit, rsc, rl,
                              tile_base,
                              panel.data() + std::size_t(rl) * s.k + tk * 16ULL);
          }
          if (rht_b > 0U) {
            std::vector<float> row_slice(panel.begin() + std::ptrdiff_t(rl * s.k),
                                         panel.begin() + std::ptrdiff_t((rl + 1U) * s.k));
            fwht_vec(row_slice, rht_b);
            std::copy(row_slice.begin(), row_slice.end(),
                      panel.begin() + std::ptrdiff_t(rl * s.k));
          }
        }
        if (rht_b > 0U) {
          for (std::uint32_t col = 0; col < s.k; ++col) {
            std::vector<float> col16(16U);
            for (std::uint32_t rl = 0; rl < 16U; ++rl) {
              col16[rl] = panel[std::size_t(rl) * s.k + col];
            }
            fwht_vec(col16, 16U);
            for (std::uint32_t rl = 0; rl < 16U; ++rl) {
              panel[std::size_t(rl) * s.k + col] = col16[rl];
            }
          }
          const std::size_t is_off = std::size_t(e) * (s.k / 8U);
          const std::size_t os_off = std::size_t(e) * (pn / 8U);
          for (std::uint32_t rl = 0; rl < 16U; ++rl) {
            const std::uint32_t r_e = tn * 16U + rl;
            if (r_e >= s.n) {
              continue;
            }
            const float os =
                ((static_cast<std::uint8_t>(tq_osign[os_off + (r_e >> 3U)]) >>
                  (r_e & 7U)) &
                 1U)
                    ? -1.0F
                    : 1.0F;
            for (std::uint32_t col = 0; col < s.k; ++col) {
              const float is =
                  ((static_cast<std::uint8_t>(tq_isign[is_off + (col >> 3U)]) >>
                    (col & 7U)) &
                   1U)
                      ? -1.0F
                      : 1.0F;
              ref[(std::size_t(e) * s.n + r_e) * s.k + col] =
                  panel[std::size_t(rl) * s.k + col] * os * is;
            }
          }
        } else {
          for (std::uint32_t rl = 0; rl < 16U; ++rl) {
            const std::uint32_t r_e = tn * 16U + rl;
            if (r_e < s.n) {
              std::copy(panel.begin() + std::ptrdiff_t(rl * s.k),
                        panel.begin() + std::ptrdiff_t((rl + 1U) * s.k),
                        ref.begin() +
                            std::ptrdiff_t((std::size_t(e) * s.n + r_e) * s.k));
            }
          }
        }
      }
    }

    std::vector<ObjPlaneData> planes = {
        {"tq_words", std::move(tq_words)},
        {"tq_rscale", std::move(tq_rscale)},
        {"tq_isign", std::move(tq_isign)},
        {"tq_osign", std::move(tq_osign)},
    };
    built_mivt.push_back({s, std::move(planes), std::move(ref)});
  }

  // Build Engram FP8+UE8M0 [8, 256] (264 B/row) & Engram Q6 G64 [8, 256] (208 B/row)
  constexpr std::uint32_t kEngRows = 8U;
  constexpr std::uint32_t kEngK = 256U;
  std::vector<std::byte> eng_fp8(std::size_t(kEngRows) * 264ULL, std::byte{0});
  std::vector<float> eng_fp8_ref(std::size_t(kEngRows) * kEngK, 0.0F);
  for (std::uint32_t r = 0; r < kEngRows; ++r) {
    for (std::uint32_t c = 0; c < kEngK; ++c) {
      std::uint8_t code = static_cast<std::uint8_t>((r * 31U + c * 7U + 19U) & 0xFFU);
      if ((code & 0x7FU) == 0x7FU) {
        code = static_cast<std::uint8_t>(code ^ 0x01U); // avoid FP8 NaN
      }
      eng_fp8[std::size_t(r) * 264ULL + c] = static_cast<std::byte>(code);
    }
    for (std::uint32_t b = 0; b < 8U; ++b) {
      const std::uint8_t uexp = static_cast<std::uint8_t>(125U + ((r + b) % 5U));
      eng_fp8[std::size_t(r) * 264ULL + kEngK + b] = static_cast<std::byte>(uexp);
      const float bscale = std::ldexp(1.0F, static_cast<int>(uexp) - 127);
      for (std::uint32_t i = 0; i < 32U; ++i) {
        const std::uint8_t code = static_cast<std::uint8_t>(
            eng_fp8[std::size_t(r) * 264ULL + b * 32U + i]);
        const float sign_v = (code & 0x80U) ? -1.0F : 1.0F;
        const std::uint32_t e = (code >> 3U) & 0x0FU;
        const std::uint32_t m = code & 0x07U;
        const float mag = (e == 0U)
                              ? std::ldexp(static_cast<float>(m) / 8.0F, -6)
                              : std::ldexp(1.0F + static_cast<float>(m) / 8.0F,
                                           static_cast<int>(e) - 7);
        eng_fp8_ref[std::size_t(r) * kEngK + b * 32U + i] =
            std::copysign(mag, sign_v) * bscale;
      }
    }
  }

  std::vector<std::byte> eng_q6(std::size_t(kEngRows) * 208ULL, std::byte{0});
  std::vector<float> eng_q6_ref(std::size_t(kEngRows) * kEngK, 0.0F);
  for (std::uint32_t r = 0; r < kEngRows; ++r) {
    const std::size_t rb = std::size_t(r) * 208ULL;
    for (std::uint32_t g = 0; g < 4U; ++g) {
      const float sc_f = 0.03F * float(g + 1U) + 0.002F * float(r);
      const float bi_f = -0.5F + 0.05F * float(r + g);
      const std::uint16_t sc_bf = float_to_bf16_bits(sc_f);
      const std::uint16_t bi_bf = float_to_bf16_bits(bi_f);
      const std::uint32_t sb =
          static_cast<std::uint32_t>(sc_bf) |
          (static_cast<std::uint32_t>(bi_bf) << 16U);
      std::memcpy(eng_q6.data() + rb + 192ULL + std::size_t(g) * 4ULL, &sb, 4U);
      const float sc_dec = bf16_bits_to_float(sc_bf);
      const float bi_dec = bf16_bits_to_float(bi_bf);
      for (std::uint32_t sub = 0; sub < 64U; ++sub) {
        const std::uint32_t c = g * 64U + sub;
        const std::uint8_t q6 = static_cast<std::uint8_t>((r * 23U + c * 11U) & 0x3FU);
        const std::uint8_t lo4 = q6 & 0x0FU;
        const std::uint8_t hi2 = (q6 >> 4U) & 0x03U;
        auto &b4 = eng_q6[rb + c / 2U];
        b4 = static_cast<std::byte>(
            static_cast<std::uint8_t>(b4) |
            static_cast<std::uint8_t>(lo4 << ((c & 1U) * 4U)));
        auto &h2 = eng_q6[rb + 128ULL + c / 4U];
        h2 = static_cast<std::byte>(
            static_cast<std::uint8_t>(h2) |
            static_cast<std::uint8_t>(hi2 << ((c & 3U) * 2U)));
        eng_q6_ref[std::size_t(r) * kEngK + c] =
            std::fma(sc_dec, static_cast<float>(q6), bi_dec);
      }
    }
  }

  auto emit_v2_file = [&](const std::vector<BuiltMivt> &mivts,
                          bool include_engram, bool drop_osign_on_first,
                          bool corrupt_tq_words_len, std::uint32_t ver,
                          std::uint32_t flags, std::uint32_t eng_k_override) {
    std::vector<std::byte> payload;
    const auto align_p = [&](std::size_t al) {
      while (payload.size() % al != 0U) {
        payload.push_back(std::byte{0});
      }
    };
    struct ManifestPlane {
      std::string kind;
      std::uint64_t offset;
      std::uint64_t bytes;
      std::uint32_t crc;
      std::string sha;
    };
    struct ManifestObj {
      std::uint32_t id;
      std::string name;
      std::string format;
      std::string layout;
      std::string transform;
      std::vector<std::uint64_t> shape;
      std::uint64_t padded_k;
      std::uint64_t off;
      std::uint64_t bytes;
      std::string sha;
      std::vector<ManifestPlane> planes;
    };
    std::vector<ManifestObj> objs;
    std::uint32_t next_id = 0U;

    for (std::size_t i = 0; i < mivts.size(); ++i) {
      align_p(256U);
      const std::uint64_t o_off = payload.size();
      std::vector<ManifestPlane> mp;
      for (const auto &pl : mivts[i].planes) {
        if (drop_osign_on_first && i == 0U && pl.kind == "tq_osign") {
          continue;
        }
        align_p(256U);
        const std::uint64_t p_off = payload.size();
        std::vector<std::byte> pbytes = pl.bytes;
        if (corrupt_tq_words_len && i == 0U && pl.kind == "tq_words") {
          pbytes.resize(pbytes.size() - 64U);
        }
        payload.insert(payload.end(), pbytes.begin(), pbytes.end());
        mp.push_back({pl.kind, p_off, pbytes.size(),
                      omlx::m5::artifact_crc32(pbytes),
                      omlx::m5::artifact_sha256_hex(pbytes)});
      }
      const std::uint64_t o_bytes = payload.size() - o_off;
      const auto o_span = std::span<const std::byte>(payload).subspan(
          static_cast<std::size_t>(o_off), static_cast<std::size_t>(o_bytes));
      std::vector<std::uint64_t> sh;
      if (mivts[i].spec.e > 1U) {
        sh.push_back(mivts[i].spec.e);
      }
      sh.push_back(mivts[i].spec.n);
      sh.push_back(mivts[i].spec.k);
      objs.push_back({next_id++, mivts[i].spec.name, mivts[i].spec.format,
                      mivts[i].spec.layout, mivts[i].spec.transform,
                      std::move(sh), mivts[i].spec.k, o_off, o_bytes,
                      omlx::m5::artifact_sha256_hex(o_span), std::move(mp)});
    }
    if (include_engram) {
      struct EngItem {
        std::string name;
        std::string format;
        const std::vector<std::byte> *data;
      };
      const std::array<EngItem, 2> eitems = {{
          {"layers.1.engram.embed", "engram_fp8_e4m3_ue8m0_row_v1", &eng_fp8},
          {"layers.14.engram.embed", "engram_affine_q6_g64_row_v1", &eng_q6},
      }};
      for (const auto &ei : eitems) {
        align_p(256U);
        const std::uint64_t o_off = payload.size();
        payload.insert(payload.end(), ei.data->begin(), ei.data->end());
        const auto crc = omlx::m5::artifact_crc32(*ei.data);
        const auto sha = omlx::m5::artifact_sha256_hex(*ei.data);
        objs.push_back(
            {next_id++, ei.name, ei.format, "engram_row_interleaved_v1", "",
             {kEngRows, eng_k_override}, eng_k_override, o_off, ei.data->size(),
             sha, {{"data", o_off, ei.data->size(), crc, sha}}});
      }
    }

    std::ostringstream json;
    json << "{\"bindings\":[";
    for (std::size_t i = 0; i < objs.size(); ++i) {
      const auto &o = objs[i];
      if (i > 0U) {
        json << ",";
      }
      const std::string use_str =
          o.name.find("engram") != std::string::npos
              ? "deepseek_engram_embed"
              : (o.shape.size() == 3U ? "moe_expert_gate" : "linear");
      json << "{\"activation_policy\":\"A16Only\",\"format\":\"" << o.format
           << "\",\"in_features\":" << o.shape.back() << ",\"leading_shape\":[";
      for (std::size_t ls = 0; ls + 2U < o.shape.size(); ++ls) {
        if (ls > 0U) {
          json << ",";
        }
        json << o.shape[ls];
      }
      json << "],\"name\":\"" << o.name << "\",\"object_id\":" << o.id
           << ",\"out_features\":" << o.shape[o.shape.size() - 2U]
           << ",\"use\":\"" << use_str << "\"}";
    }
    json << "],\"container_version\":" << ver
         << ",\"model\":{\"source_profile\":\"mivt\",\"source_repo\":\"test/mivt\","
         << "\"source_revision\":\"v2\"},\"objects\":[";
    for (std::size_t i = 0; i < objs.size(); ++i) {
      const auto &o = objs[i];
      if (i > 0U) {
        json << ",";
      }
      json << "{\"format\":\"" << o.format << "\",\"id\":" << o.id;
      if (!o.transform.empty()) {
        json << ",\"input_transform\":\"" << o.transform << "\"";
      }
      json << ",\"layout\":\"" << o.layout << "\",\"name\":\"" << o.name
           << "\",\"object_bytes\":" << o.bytes << ",\"object_offset\":" << o.off
           << ",\"object_sha256\":\"" << o.sha << "\",\"padded_k\":" << o.padded_k
           << ",\"planes\":[";
      for (std::size_t j = 0; j < o.planes.size(); ++j) {
        const auto &p = o.planes[j];
        if (j > 0U) {
          json << ",";
        }
        json << "{\"alignment\":256,\"bytes\":" << p.bytes << ",\"crc32\":\""
             << hex_crc32(p.crc) << "\",\"kind\":\"" << p.kind
             << "\",\"offset\":" << p.offset << ",\"sha256\":\"" << p.sha
             << "\"}";
      }
      json << "],\"shape\":[";
      for (std::size_t j = 0; j < o.shape.size(); ++j) {
        if (j > 0U) {
          json << ",";
        }
        json << o.shape[j];
      }
      json << "],\"source_tensors\":[\"" << o.name << "\"]}";
    }
    json << "],\"payload_bytes\":" << payload.size() << ",\"schema\":\""
         << (ver == 2U ? omlx::m5::kArtifactSchemaV2 : omlx::m5::kArtifactSchemaV1)
         << "\",\"views\":[]}";

    const auto mstr = json.str();
    const auto mbytes = std::as_bytes(std::span(mstr.data(), mstr.size()));
    const std::uint64_t poff = (64ULL + mbytes.size() + 16383ULL) & ~16383ULL;
    std::vector<std::byte> file;
    for (char c : omlx::m5::kArtifactMagic) {
      file.push_back(static_cast<std::byte>(c));
    }
    append_u32(file, ver);
    append_u32(file, 64U);
    append_u64(file, 64ULL);
    append_u64(file, mbytes.size());
    append_u64(file, poff);
    append_u64(file, payload.size());
    append_u32(file, static_cast<std::uint32_t>(objs.size()));
    append_u32(file, omlx::m5::artifact_crc32(mbytes));
    append_u32(file, omlx::m5::artifact_crc32(
                         std::span<const std::byte>(file.data(), 56U)));
    append_u32(file, flags);
    file.insert(file.end(), mbytes.begin(), mbytes.end());
    file.resize(static_cast<std::size_t>(poff), std::byte{0});
    file.insert(file.end(), payload.begin(), payload.end());
    return file;
  };

  // Positive: full v2 artifact with MIVT (t2/t2p5/t3, 2D/3D, none/rht64/rht256) + Engram (FP8 + Q6)
  const std::uint32_t v2_flags = omlx::m5::kArtifactFlagMivtTrellis |
                                 omlx::m5::kArtifactFlagEngramRowInterleaved;
  const auto p_ok = tmp_dir / "mivt_engram_v2.miv";
  write_bytes(p_ok, emit_v2_file(built_mivt, true, false, false, 2U, v2_flags, kEngK));
  const auto art = omlx::m5::ArtifactModel::open(p_ok, true);
  expect(art.summary().container_version == 2U &&
             art.summary().container_flags == v2_flags &&
             art.objects().size() == 5U,
         "MIVT/Engram v2 header summary mismatch");

  for (std::size_t si = 0; si < built_mivt.size(); ++si) {
    const auto &bm = built_mivt[si];
    const auto &obj = art.object(si);
    const std::uint32_t total_rows = bm.spec.e * bm.spec.n;
    const std::vector<std::uint32_t> check_rows = {
        0U, 15U, 16U, total_rows - 1U};
    for (const std::uint32_t r : check_rows) {
      const auto dec = art.decode_weight_row(obj, r, 0U, bm.spec.k, true);
      expect(dec.size() == bm.spec.k, "MIVT decode_weight_row length mismatch");
      const float tol = bm.spec.transform == "none" ? 0.0F : 1.0e-5F;
      for (std::uint32_t c = 0; c < bm.spec.k; ++c) {
        const float expected = bm.ref_weights[std::size_t(r) * bm.spec.k + c];
        expect(std::abs(dec[c] - expected) <= tol,
               "MIVT decode_weight_row mismatch on " + bm.spec.name);
      }
      // Sub-slice decode check
      const auto sub = art.decode_weight_row(obj, r, 7U, 37U, true);
      for (std::uint32_t c = 0; c < 37U; ++c) {
        const float expected = bm.ref_weights[std::size_t(r) * bm.spec.k + 7U + c];
        expect(std::abs(sub[c] - expected) <= tol,
               "MIVT sub-slice decode_weight_row mismatch on " + bm.spec.name);
      }
    }
  }

  for (const std::uint32_t r : {0U, 3U, 7U}) {
    const auto dec_fp8 =
        art.decode_weight_row(art.object("layers.1.engram.embed"), r, 0U, kEngK, true);
    const auto dec_q6 =
        art.decode_weight_row(art.object("layers.14.engram.embed"), r, 0U, kEngK, true);
    for (std::uint32_t c = 0; c < kEngK; ++c) {
      expect(dec_fp8[c] == eng_fp8_ref[std::size_t(r) * kEngK + c],
             "Engram FP8 decode_weight_row 0-ULP mismatch");
      expect(dec_q6[c] == eng_q6_ref[std::size_t(r) * kEngK + c],
             "Engram Q6 decode_weight_row 0-ULP mismatch");
    }
  }

  // Negative 1: missing tq_osign on rotated MIVT rejected
  const std::vector<BuiltMivt> one_rot = {built_mivt[1]};
  const auto p_no_osign = tmp_dir / "bad_no_osign.miv";
  write_bytes(p_no_osign,
              emit_v2_file(one_rot, false, true, false, 2U,
                           omlx::m5::kArtifactFlagMivtTrellis, kEngK));
  expect_open_fail(p_no_osign, "MIVT missing tq_osign was accepted");

  // Negative 2: wrong tq_words byte count rejected
  const auto p_bad_words = tmp_dir / "bad_tq_words.miv";
  write_bytes(p_bad_words,
              emit_v2_file(one_rot, false, false, true, 2U,
                           omlx::m5::kArtifactFlagMivtTrellis, kEngK));
  expect_open_fail(p_bad_words, "MIVT truncated tq_words was accepted");

  // Negative 3: v1 container rejecting MIVT format
  const auto p_v1_mivt = tmp_dir / "bad_v1_mivt.miv";
  write_bytes(p_v1_mivt,
              emit_v2_file(one_rot, false, false, false, 1U, 0U, kEngK));
  expect_open_fail(p_v1_mivt, "container_version=1 accepted MIVT format");

  // Negative 4: Engram with non-256 K rejected
  const auto p_bad_eng_k = tmp_dir / "bad_eng_k192.miv";
  write_bytes(p_bad_eng_k,
              emit_v2_file({}, true, false, false, 2U,
                           omlx::m5::kArtifactFlagEngramRowInterleaved, 192U));
  expect_open_fail(p_bad_eng_k, "Engram row_interleaved K=192 was accepted");
}

} // namespace

int main() {
  try {
    test_crc32_contract_and_speed();
    test_16kib_and_legacy_4kib_artifacts();
    test_affine8_nax_pretile_contract_and_decode();
    test_v2_artifact_pi64_fwht64_and_materialization();
    test_dual_magic_and_schema_interop();
    test_mivfp4_v21_pad64_2d_and_3d_expert_contract();
    test_mivt_and_engram_row_v2_contracts();
    std::cout << "b0 artifact native tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "b0 artifact native test failure: " << error.what() << '\n';
    return 1;
  }
}
