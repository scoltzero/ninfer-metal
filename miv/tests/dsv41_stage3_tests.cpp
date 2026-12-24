#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "omlx_m5/artifact.h"
#include "omlx_m5/deepseek_engram.h"
#include "omlx_m5/deepseek_v41_forward.h"
#include "omlx_m5/metal.h"

namespace {

using namespace omlx::m5;
using namespace omlx::m5::dsv41;

void expect(bool cond, const std::string &msg) {
  if (!cond) {
    throw std::runtime_error(msg);
  }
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
std::string hex_crc32(std::uint32_t crc) {
  std::ostringstream out;
  out << std::hex << std::nouppercase << std::setfill('0') << std::setw(8)
      << crc;
  return out.str();
}

struct TempFileCleanup {
  std::filesystem::path path;
  ~TempFileCleanup() {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
};

struct ArtifactObjSpec {
  std::string name;
  std::string format;
  std::string layout;
  std::uint64_t padded_k = 0;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint8_t> bytes;
};

void write_engram_miv_v2(const std::filesystem::path &path,
                         const std::vector<ArtifactObjSpec> &specs) {
  std::vector<std::byte> payload;
  auto align_payload = [&](std::size_t a) {
    while (payload.size() % a != 0U) {
      payload.push_back(std::byte{0});
    }
  };
  std::ostringstream json;
  json << "{\"bindings\":[";
  for (std::size_t i = 0; i < specs.size(); ++i) {
    if (i > 0U) {
      json << ",";
    }
    json << "{\"activation_policy\":\"A16Only\",\"format\":\""
         << specs[i].format << "\",\"in_features\":" << specs[i].shape.back()
         << ",\"leading_shape\":[],\"name\":\"" << specs[i].name
         << "\",\"object_id\":" << i
         << ",\"out_features\":" << specs[i].shape.at(0)
         << ",\"use\":\"deepseek_engram_embed\"}";
  }
  json << "],\"container_flags\":"
       << kArtifactFlagEngramRowInterleaved
       << ",\"container_version\":2,\"model\":{"
       << "\"source_profile\":\"mivt_v25e\",\"source_repo\":\"test/engram\","
       << "\"source_revision\":\"r1\"},\"objects\":[";
  for (std::size_t i = 0; i < specs.size(); ++i) {
    align_payload(256U);
    const std::uint64_t off = payload.size();
    const auto *raw = reinterpret_cast<const std::byte *>(specs[i].bytes.data());
    payload.insert(payload.end(), raw, raw + specs[i].bytes.size());
    const std::span<const std::byte> obj_span(payload.data() + off,
                                              specs[i].bytes.size());
    if (i > 0U) {
      json << ",";
    }
    json << "{\"format\":\"" << specs[i].format << "\",\"id\":" << i
         << ",\"layout\":\"" << specs[i].layout << "\",\"name\":\""
         << specs[i].name << "\",\"object_bytes\":" << specs[i].bytes.size()
         << ",\"object_offset\":" << off << ",\"object_sha256\":\""
         << artifact_sha256_hex(obj_span)
         << "\",\"padded_k\":" << specs[i].padded_k
         << ",\"planes\":[{\"alignment\":256,\"bytes\":"
         << specs[i].bytes.size() << ",\"crc32\":\""
         << hex_crc32(artifact_crc32(obj_span)) << "\",\"kind\":\"data\","
         << "\"offset\":" << off << ",\"sha256\":\""
         << artifact_sha256_hex(obj_span) << "\"}],\"shape\":[";
    for (std::size_t k = 0; k < specs[i].shape.size(); ++k) {
      if (k > 0U) {
        json << ",";
      }
      json << specs[i].shape[k];
    }
    json << "],\"source_tensors\":[\"" << specs[i].name << "\"]}";
  }
  json << "],\"payload_bytes\":" << payload.size() << ",\"schema\":\""
       << kArtifactSchemaV2 << "\",\"views\":[]}";

  const std::string manifest_str = json.str();
  const auto manifest_bytes =
      std::as_bytes(std::span(manifest_str.data(), manifest_str.size()));
  const std::uint64_t payload_offset =
      ((64ULL + manifest_bytes.size() + kPayloadAlignment - 1ULL) /
       kPayloadAlignment) *
      kPayloadAlignment;

  std::vector<std::byte> file;
  for (char ch : kArtifactMagic) {
    file.push_back(static_cast<std::byte>(ch));
  }
  append_u32(file, 2U);
  append_u32(file, 64U);
  append_u64(file, 64ULL);
  append_u64(file, manifest_bytes.size());
  append_u64(file, payload_offset);
  append_u64(file, payload.size());
  append_u32(file, static_cast<std::uint32_t>(specs.size()));
  append_u32(file, artifact_crc32(manifest_bytes));
  append_u32(file,
             artifact_crc32(std::span<const std::byte>(file.data(), 56U)));
  append_u32(file, kArtifactFlagEngramRowInterleaved);
  file.insert(file.end(), manifest_bytes.begin(), manifest_bytes.end());
  file.resize(static_cast<std::size_t>(payload_offset), std::byte{0});
  file.insert(file.end(), payload.begin(), payload.end());

  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    throw std::runtime_error("failed to create miv file: " + path.string());
  }
  ofs.write(reinterpret_cast<const char *>(file.data()),
            static_cast<std::streamsize>(file.size()));
}

std::vector<std::uint8_t> make_fp8_rows(std::uint32_t num_rows,
                                        std::uint32_t head_dim) {
  const std::uint32_t g32 = head_dim / 32U;
  const std::uint32_t rb = head_dim + g32;
  std::vector<std::uint8_t> buf(static_cast<std::size_t>(num_rows) * rb);
  for (std::uint32_t r = 0; r < num_rows; ++r) {
    for (std::uint32_t c = 0; c < head_dim; ++c) {
      std::uint8_t code =
          static_cast<std::uint8_t>((r * 29U + c * 17U + 11U) & 0xFFU);
      if ((code & 0x7FU) == 0x7FU) {
        code ^= 1U; // keep valid finite E4M3FN
      }
      buf[static_cast<std::size_t>(r) * rb + c] = code;
    }
    for (std::uint32_t g = 0; g < g32; ++g) {
      // Exercise subnormal E8M0=0 on first 16 rows and normal scales elsewhere.
      const std::uint8_t sc =
          (r < 16U && g == 0U)
              ? 0U
              : static_cast<std::uint8_t>(112U + ((r * 7U + g * 5U) % 32U));
      buf[static_cast<std::size_t>(r) * rb + head_dim + g] = sc;
    }
  }
  return buf;
}

std::vector<std::uint8_t> make_q6_rows(std::uint32_t num_rows,
                                       std::uint32_t head_dim) {
  const std::uint32_t g64 = head_dim / 64U;
  const std::uint32_t rb = head_dim / 2U + head_dim / 4U + g64 * 4U;
  std::vector<std::uint8_t> buf(static_cast<std::size_t>(num_rows) * rb, 0U);
  auto f32_to_bf16 = [](float v) -> std::uint16_t {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t lsb = (bits >> 16U) & 1U;
    return static_cast<std::uint16_t>((bits + 0x7FFFU + lsb) >> 16U);
  };
  for (std::uint32_t r = 0; r < num_rows; ++r) {
    const std::size_t base = static_cast<std::size_t>(r) * rb;
    for (std::uint32_t c = 0; c < head_dim; ++c) {
      const std::uint8_t q6 =
          static_cast<std::uint8_t>((r * 13U + c * 7U) & 0x3FU);
      buf[base + (c >> 1U)] |=
          static_cast<std::uint8_t>((q6 & 0x0FU) << ((c & 1U) * 4U));
      buf[base + head_dim / 2U + (c >> 2U)] |=
          static_cast<std::uint8_t>(((q6 >> 4U) & 0x03U) << ((c & 3U) * 2U));
    }
    const std::size_t sb_off = base + head_dim / 2U + head_dim / 4U;
    for (std::uint32_t g = 0; g < g64; ++g) {
      const float sc_f =
          0.02F + static_cast<float>((r + g * 3U) % 17U) * 0.005F;
      const float bi_f =
          -0.6F + static_cast<float>((r * 5U + g) % 19U) * 0.05F;
      const std::uint32_t packed_sb =
          static_cast<std::uint32_t>(f32_to_bf16(sc_f)) |
          (static_cast<std::uint32_t>(f32_to_bf16(bi_f)) << 16U);
      std::memcpy(buf.data() + sb_off + g * 4U, &packed_sb, 4U);
    }
  }
  return buf;
}

void test_fp8_10000_and_q6_0ulp(const DeepSeekV41MetalRunner &runner) {
  constexpr std::uint32_t kRows = 10000U;
  constexpr std::uint32_t kDim = 256U;
  const auto fp8_raw = make_fp8_rows(kRows, kDim);
  const auto q6_raw = make_q6_rows(kRows, kDim);

  const auto tmp_miv = std::filesystem::temp_directory_path() /
                       "omlx_m5_dsv41_stage3_10k.miv";
  TempFileCleanup cleanup{tmp_miv};
  write_engram_miv_v2(
      tmp_miv,
      {
          {.name = "layers.1.engram.embed",
           .format = "engram_fp8_e4m3_ue8m0_row_v1",
           .layout = "engram_row_interleaved_v1",
           .padded_k = kDim,
           .shape = {kRows, kDim},
           .bytes = fp8_raw},
          {.name = "layers.14.engram.embed",
           .format = "engram_affine_q6_g64_row_v1",
           .layout = "engram_row_interleaved_v1",
           .padded_k = kDim,
           .shape = {kRows, kDim},
           .bytes = q6_raw},
      });

  const auto art = ArtifactModel::open(tmp_miv, true);

  // 1. FP8 mmap_offload, auto_select, resident, pread fallback
  {
    auto t_mmap = DeepSeekEngramTable::from_artifact(
        art, "layers.1.engram.embed", EngramResidency::mmap_offload);
    expect(t_mmap->metal_resident_bytes() == 0ULL, "metal bytes must be 0");
    expect(t_mmap->host_resident_bytes() == 0ULL,
           "mmap mode must hold 0 B host copy");
    expect(t_mmap->row_bytes() == 264ULL, "FP8 row_bytes == 264");
    expect(t_mmap->is_mmap_active(), "expected active mmap on valid artifact");

    auto t_res = DeepSeekEngramTable::from_artifact(
        art, "layers.1.engram.embed", EngramResidency::resident);
    expect(t_res->metal_resident_bytes() == 0ULL, "metal bytes must be 0");
    expect(t_res->host_resident_bytes() == kRows * 264ULL,
           "resident byte size mismatch");

    auto t_auto_res = DeepSeekEngramTable::from_artifact(
        art, "layers.1.engram.embed", EngramResidency::auto_select,
        16ULL << 20);
    expect(t_auto_res->effective_residency() == EngramResidency::resident,
           "auto_select under threshold should pick resident");
    auto t_auto_mmap = DeepSeekEngramTable::from_artifact(
        art, "layers.1.engram.embed", EngramResidency::auto_select, 1024ULL);
    expect(t_auto_mmap->effective_residency() == EngramResidency::mmap_offload,
           "auto_select above threshold should pick mmap_offload");

    ::setenv("OMLX_M5_ENGRAM_DISABLE_MMAP", "1", 1);
    auto t_pread = DeepSeekEngramTable::from_artifact(
        art, "layers.1.engram.embed", EngramResidency::mmap_offload);
    ::unsetenv("OMLX_M5_ENGRAM_DISABLE_MMAP");
    expect(!t_pread->is_mmap_active(), "expected pread fallback");
    expect(t_pread->metal_resident_bytes() == 0ULL, "metal bytes must be 0");

    // Probe ALL 10,000 rows in permuted order & verify 0-ULP across CPU/Artifact/Metal!
    std::vector<std::int64_t> row_ids(kRows);
    for (std::uint32_t i = 0; i < kRows; ++i) {
      row_ids[i] = static_cast<std::int64_t>((i * 7919U) % kRows);
    }
    const auto p_mmap = t_mmap->read_rows_packed(row_ids);
    const auto p_res = t_res->read_rows_packed(row_ids);
    const auto p_pread = t_pread->read_rows_packed(row_ids);
    expect(p_mmap == p_res && p_mmap == p_pread,
           "packed byte mismatch across mmap/resident/pread");
    expect(t_pread->pread_calls() >= kRows, "expected pread syscalls");

    std::vector<float> cpu_f32(std::size_t(kRows) * kDim);
    std::vector<std::uint16_t> cpu_bf16(std::size_t(kRows) * kDim);
    t_mmap->dequant_packed_rows_f32(p_mmap, kRows, cpu_f32);
    t_mmap->dequant_packed_rows_bf16(p_mmap, kRows, cpu_bf16);

    const auto gpu_f32 = runner.engram_dequant_fp8_row(p_mmap, kRows);
    const auto gpu_bf16 =
        runner.engram_dequant_fp8_row_bf16(p_mmap, kRows, kDim);
    for (std::size_t i = 0; i < cpu_f32.size(); ++i) {
      expect(std::bit_cast<std::uint32_t>(gpu_f32[i]) ==
                 std::bit_cast<std::uint32_t>(cpu_f32[i]),
             "FP8 Metal f32 0-ULP mismatch across 10,000 rows");
      expect(gpu_bf16[i] == cpu_bf16[i],
             "FP8 Metal bf16 0-ULP mismatch across 10,000 rows");
    }

    // Cross-check spot rows against ArtifactModel::decode_weight_row()
    const auto &fp8_obj = art.object("layers.1.engram.embed");
    for (std::size_t s = 0; s < 32U; ++s) {
      const auto ref = art.decode_weight_row(
          fp8_obj, static_cast<std::uint64_t>(row_ids[s]), 0ULL, kDim, false);
      for (std::uint32_t c = 0; c < kDim; ++c) {
        expect(std::bit_cast<std::uint32_t>(ref[c]) ==
                   std::bit_cast<std::uint32_t>(cpu_f32[s * kDim + c]),
               "FP8 ArtifactModel::decode_weight_row 0-ULP mismatch");
      }
    }
  }

  // 2. Q6 (208 B/row) across 10,000 rows
  {
    auto t_q6 = DeepSeekEngramTable::from_artifact(
        art, "layers.14.engram.embed", EngramResidency::mmap_offload);
    expect(t_q6->metal_resident_bytes() == 0ULL, "metal bytes must be 0");
    expect(t_q6->row_bytes() == 208ULL, "Q6 row_bytes == 208");

    std::vector<std::int64_t> row_ids(kRows);
    std::iota(row_ids.begin(), row_ids.end(), 0);
    const auto packed_q6 = t_q6->read_rows_packed(row_ids);
    std::vector<float> cpu_f32(std::size_t(kRows) * kDim);
    std::vector<std::uint16_t> cpu_bf16(std::size_t(kRows) * kDim);
    t_q6->dequant_packed_rows_f32(packed_q6, kRows, cpu_f32);
    t_q6->dequant_packed_rows_bf16(packed_q6, kRows, cpu_bf16);

    const auto gpu_f32 = runner.engram_dequant_q6_row_f32(packed_q6, kRows, kDim);
    const auto gpu_bf16 =
        runner.engram_dequant_q6_row_bf16(packed_q6, kRows, kDim);
    for (std::size_t i = 0; i < cpu_f32.size(); ++i) {
      expect(std::bit_cast<std::uint32_t>(gpu_f32[i]) ==
                 std::bit_cast<std::uint32_t>(cpu_f32[i]),
             "Q6 Metal f32 0-ULP mismatch across 10,000 rows");
      expect(gpu_bf16[i] == cpu_bf16[i],
             "Q6 Metal bf16 0-ULP mismatch across 10,000 rows");
    }
    const auto &q6_obj = art.object("layers.14.engram.embed");
    for (std::uint64_t r : {0ULL, 1ULL, 511ULL, 9999ULL}) {
      const auto ref = art.decode_weight_row(q6_obj, r, 0ULL, kDim, false);
      for (std::uint32_t c = 0; c < kDim; ++c) {
        expect(std::bit_cast<std::uint32_t>(ref[c]) ==
                   std::bit_cast<std::uint32_t>(cpu_f32[r * kDim + c]),
               "Q6 ArtifactModel::decode_weight_row 0-ULP mismatch");
      }
    }
  }
}

void test_prefill_dedup_and_decode_prefetcher() {
  constexpr std::uint32_t kRows = 2048U;
  constexpr std::uint32_t kDim = 256U;
  const auto l1_raw = make_fp8_rows(kRows, kDim);
  const auto l14_raw = make_fp8_rows(kRows, kDim);

  const auto tmp_miv = std::filesystem::temp_directory_path() /
                       "omlx_m5_dsv41_stage3_prefetch.miv";
  TempFileCleanup cleanup{tmp_miv};
  write_engram_miv_v2(tmp_miv,
                      {{.name = "layers.1.engram.embed",
                        .format = "engram_fp8_e4m3_ue8m0_row_v1",
                        .layout = "engram_row_interleaved_v1",
                        .padded_k = kDim,
                        .shape = {kRows, kDim},
                        .bytes = l1_raw},
                       {.name = "layers.14.engram.embed",
                        .format = "engram_fp8_e4m3_ue8m0_row_v1",
                        .layout = "engram_row_interleaved_v1",
                        .padded_k = kDim,
                        .shape = {kRows, kDim},
                        .bytes = l14_raw}});

  const auto art = ArtifactModel::open(tmp_miv, true);
  auto t1 = DeepSeekEngramTable::from_artifact(
      art, "layers.1.engram.embed", EngramResidency::mmap_offload);
  auto t14 = DeepSeekEngramTable::from_artifact(
      art, "layers.14.engram.embed", EngramResidency::mmap_offload);

  // 1. Prefill batch deduplication + 8-thread concurrent pread (3072 lookups, 512 unique)
  std::vector<std::int64_t> batch(3072);
  for (std::size_t i = 0; i < batch.size(); ++i) {
    batch[i] = static_cast<std::int64_t>((i * 13U) % 512U);
  }
  const auto serial = t1->read_rows_packed(batch);
  const auto prefill = t1->read_rows_packed_prefill(batch, 8);
  expect(prefill == serial,
         "read_rows_packed_prefill mismatch vs serial read_rows_packed");
  expect(t1->unique_rows_read() == 512ULL,
         "expected exact deduplication count == 512");
  expect(t1->madvise_calls() >= 1ULL, "expected MADV_WILLNEED batching call");
  expect(t1->pread_calls() == 512ULL,
         "expected 512 concurrent preads for 512 unique rows");

  // 2. Two-level async Decode prefetcher (L1 + L14) over 32 sequential steps
  DeepSeekEngramPrefetcher prefetcher({t1, t14});
  for (std::uint32_t step = 0; step < 32U; ++step) {
    std::vector<std::int64_t> r1(24), r14(24);
    for (std::size_t j = 0; j < 24U; ++j) {
      r1[j] = static_cast<std::int64_t>((step * 37U + j * 11U) % kRows);
      r14[j] = static_cast<std::int64_t>((step * 53U + j * 19U) % kRows);
    }
    const auto sid = prefetcher.schedule_decode_step({r1, r14});
    const auto got1 = prefetcher.take_layer_rows(sid, 0);
    const auto exp1 = t1->read_rows_packed(r1);
    expect(got1 == exp1, "prefetcher L1 mismatch");
    const auto got14 = prefetcher.take_layer_rows(sid, 1);
    const auto exp14 = t14->read_rows_packed(r14);
    expect(got14 == exp14, "prefetcher L14 mismatch");

    const auto sid_bf16 = prefetcher.schedule_decode_step_bf16({r1, r14});
    const auto got1_bf16 = prefetcher.take_layer_rows_bf16(sid_bf16, 0);
    std::vector<std::uint16_t> exp1_bf16(24U * t1->head_dim());
    t1->dequant_packed_rows_bf16(exp1, 24U, exp1_bf16);
    expect(got1_bf16 == exp1_bf16, "prefetcher L1 BF16 0-ULP mismatch");

    const auto got14_bf16 = prefetcher.take_layer_rows_bf16(sid_bf16, 1);
    std::vector<std::uint16_t> exp14_bf16(24U * t14->head_dim());
    t14->dequant_packed_rows_bf16(exp14, 24U, exp14_bf16);
    expect(got14_bf16 == exp14_bf16, "prefetcher L14 BF16 0-ULP mismatch");
  }
}

void test_end_to_end_forward_with_ssd_offload() {
  constexpr std::int32_t kEmbRows = 128;
  constexpr std::uint32_t kEmbDim = 64U;
  const auto fp8_raw = make_fp8_rows(kEmbRows, kEmbDim);

  const auto tmp_miv = std::filesystem::temp_directory_path() /
                       "omlx_m5_dsv41_stage3_e2e.miv";
  TempFileCleanup cleanup{tmp_miv};
  write_engram_miv_v2(tmp_miv, {{.name = "layers.0.engram.embed",
                                 .format = "engram_fp8_e4m3_ue8m0_row_v1",
                                 .layout = "engram_row_interleaved_v1",
                                 .padded_k = kEmbDim,
                                 .shape = {kEmbRows, kEmbDim},
                                 .bytes = fp8_raw}});

  const auto art = ArtifactModel::open(tmp_miv, true);
  auto offload_tbl = DeepSeekEngramTable::from_artifact(
      art, "layers.0.engram.embed", EngramResidency::mmap_offload);
  expect(offload_tbl->metal_resident_bytes() == 0ULL,
         "e2e metal bytes must be 0");

  DeepSeekV41Config c;
  c.vocab_size = 32;
  c.hidden_size = 16;
  c.moe_intermediate_size = 24;
  c.num_hidden_layers = 1;
  c.num_attention_heads = 2;
  c.head_dim = 16;
  c.qk_rope_head_dim = 4;
  c.q_lora_rank = 8;
  c.o_lora_rank = 6;
  c.o_groups = 1;
  c.n_routed_experts = 4;
  c.num_experts_per_tok = 2;
  c.compress_ratios = {0};
  c.hc_mult = 4;
  c.sliding_window = 4;
  c.engram_layer_ids = {0};
  c.engram_num_embeddings = {kEmbRows};
  c.engram_max_ngram_size = 3;
  c.engram_n_heads = 2;
  c.engram_head_dim = static_cast<std::int32_t>(kEmbDim);
  c.engram_pad_token_id = 2;
  c.engram_compressed_vocab_size = 24;
  c.max_batch_size = 1;
  c.max_seq_len = 32;

  auto make_v = [](std::size_t n, float sc, std::size_t salt) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
      const float x = static_cast<float>((i * 19U + salt * 7U) % 89U) - 44.0F;
      v[i] = x * (sc / 44.0F);
    }
    return v;
  };
  auto make_l = [&](std::int32_t o, std::int32_t in, float sc, std::size_t s) {
    return LinearWeight{o, in, make_v(std::size_t(o) * in, sc, s)};
  };

  DeepSeekV41Weights w_inmem;
  w_inmem.embed = make_l(c.vocab_size, c.hidden_size, 0.3F, 1);
  w_inmem.norm = make_v(c.hidden_size, 0.5F, 2);
  w_inmem.head = make_l(c.vocab_size, c.hidden_size, 0.3F, 3);
  w_inmem.engram_hash_table = build_engram_hash_table(c);
  w_inmem.layers.resize(1);
  auto &lw = w_inmem.layers[0];
  lw.attn_norm = make_v(c.hidden_size, 0.4F, 4);
  lw.ffn_norm = make_v(c.hidden_size, 0.4F, 5);
  lw.hc_attn_fn = make_v(24 * 64, 0.1F, 6);
  lw.hc_attn_base = make_v(24, 0.1F, 7);
  lw.hc_attn_scale = {0.2F, 0.25F, 0.15F};
  lw.hc_ffn_fn = make_v(24 * 64, 0.1F, 8);
  lw.hc_ffn_base = make_v(24, 0.1F, 9);
  lw.hc_ffn_scale = {0.2F, 0.25F, 0.15F};
  lw.wq_a = make_l(c.q_lora_rank, c.hidden_size, 0.2F, 10);
  lw.q_norm = make_v(c.q_lora_rank, 0.4F, 11);
  lw.wq_b = make_l(c.num_attention_heads * c.head_dim, c.q_lora_rank, 0.2F, 12);
  lw.wkv = make_l(c.head_dim, c.hidden_size, 0.2F, 13);
  lw.kv_norm = make_v(c.head_dim, 0.4F, 14);
  lw.wo_a = make_l(c.o_lora_rank, c.num_attention_heads * c.head_dim, 0.2F, 15);
  lw.wo_b = make_l(c.hidden_size, c.o_lora_rank, 0.2F, 16);
  lw.attn_sink = make_v(c.num_attention_heads, 0.3F, 17);
  lw.gate.weight = make_l(c.n_routed_experts, c.hidden_size, 0.25F, 18);
  lw.gate.bias = make_v(c.n_routed_experts, 0.1F, 19);
  lw.experts.resize(c.n_routed_experts);
  for (std::int32_t e = 0; e < c.n_routed_experts; ++e) {
    lw.experts[e].w1 = make_l(c.moe_intermediate_size, c.hidden_size, 0.25F, 20 + e * 3);
    lw.experts[e].w2 = make_l(c.hidden_size, c.moe_intermediate_size, 0.25F, 21 + e * 3);
    lw.experts[e].w3 = make_l(c.moe_intermediate_size, c.hidden_size, 0.25F, 22 + e * 3);
  }
  lw.shared_experts.w1 = make_l(c.moe_intermediate_size, c.hidden_size, 0.25F, 50);
  lw.shared_experts.w2 = make_l(c.hidden_size, c.moe_intermediate_size, 0.25F, 51);
  lw.shared_experts.w3 = make_l(c.moe_intermediate_size, c.hidden_size, 0.25F, 52);

  EngramWeights ew;
  ew.num_embeddings = kEmbRows;
  ew.embed_fp8_rows = fp8_raw;
  ew.wkv = make_l(c.hidden_size * (c.hc_mult + 1), 4 * static_cast<std::int32_t>(kEmbDim), 0.2F, 60);
  ew.q_weight = make_v(c.hc_mult * c.hidden_size, 0.4F, 61);
  ew.k_weight = make_v(c.hc_mult * c.hidden_size, 0.4F, 62);
  lw.engram = ew;

  DeepSeekV41Weights w_off = w_inmem;
  w_off.layers[0].engram->embed_fp8_rows.clear();
  w_off.layers[0].engram->offload_table = offload_tbl;

  const std::vector<std::int32_t> tokens = {3, 5, 7, 9, 11, 13, 15, 17};
  const std::span<const std::int32_t> prefill_tokens(tokens.data(), 6);
  auto s_ref = DeepSeekV41State::allocate(c, 1, KvCacheMode::fp32);
  auto s_off = DeepSeekV41State::allocate(c, 1, KvCacheMode::fp32);
  const auto r_prefill = forward_backbone(c, w_inmem, s_ref, prefill_tokens, 1,
                                          6, 0, PrecisionMode::fp32_reference,
                                          true);
  const auto o_prefill = forward_backbone(c, w_off, s_off, prefill_tokens, 1,
                                          6, 0, PrecisionMode::fp32_reference,
                                          true);
  expect(r_prefill.logits == o_prefill.logits,
         "SSD offload prefill must be bit-identical to in-memory FP8");

  const auto r_dec = forward_backbone(
      c, w_inmem, s_ref, std::span<const std::int32_t>(&tokens[6], 1), 1, 1, 6,
      PrecisionMode::fp32_reference, false);
  const auto o_dec = forward_backbone(
      c, w_off, s_off, std::span<const std::int32_t>(&tokens[6], 1), 1, 1, 6,
      PrecisionMode::fp32_reference, false);
  expect(r_dec.logits == o_dec.logits,
         "SSD offload decode must be bit-identical to in-memory FP8");
}

int cmd_verify_artifact(int argc, char **argv) {
  if (argc != 7) {
    std::cerr << "usage: --verify-artifact <miv_path> <object_name> "
                 "<metal_dir> <out_bf16_bin> <out_f32_bin>\n";
    return 2;
  }
  const std::filesystem::path miv_path = argv[2];
  const std::string obj_name = argv[3];
  const std::filesystem::path metal_dir = argv[4];
  const std::filesystem::path out_bf16_path = argv[5];
  const std::filesystem::path out_f32_path = argv[6];

  const auto art = ArtifactModel::open(miv_path, true);
  auto tbl = DeepSeekEngramTable::from_artifact(
      art, obj_name, EngramResidency::mmap_offload);
  expect(tbl->metal_resident_bytes() == 0ULL, "metal bytes must be 0");

  auto ctx = MetalContext::create();
  DeepSeekV41MetalRunner runner(ctx, metal_dir);

  const std::uint32_t total_rows = static_cast<std::uint32_t>(tbl->num_rows());
  const std::uint32_t hd = tbl->head_dim();
  std::vector<std::int64_t> row_ids(total_rows);
  std::iota(row_ids.begin(), row_ids.end(), 0);
  const auto packed = tbl->read_rows_packed(row_ids);

  std::vector<float> cpu_f32(std::size_t(total_rows) * hd);
  std::vector<std::uint16_t> cpu_bf16(std::size_t(total_rows) * hd);
  tbl->dequant_packed_rows_f32(packed, total_rows, cpu_f32);
  tbl->dequant_packed_rows_bf16(packed, total_rows, cpu_bf16);

  std::vector<float> gpu_f32;
  std::vector<std::uint16_t> gpu_bf16;
  if (tbl->format() == EngramRowFormat::fp8_e4m3_ue8m0_row_v1) {
    gpu_f32 = runner.engram_dequant_fp8_row(packed, total_rows);
    gpu_bf16 = runner.engram_dequant_fp8_row_bf16(packed, total_rows, hd);
  } else {
    gpu_f32 = runner.engram_dequant_q6_row_f32(packed, total_rows, hd);
    gpu_bf16 = runner.engram_dequant_q6_row_bf16(packed, total_rows, hd);
  }
  for (std::size_t i = 0; i < cpu_f32.size(); ++i) {
    expect(std::bit_cast<std::uint32_t>(gpu_f32[i]) ==
               std::bit_cast<std::uint32_t>(cpu_f32[i]),
           "verify-artifact Metal f32 vs CPU 0-ULP mismatch");
    expect(gpu_bf16[i] == cpu_bf16[i],
           "verify-artifact Metal bf16 vs CPU 0-ULP mismatch");
  }
  {
    std::ofstream f_b(out_bf16_path, std::ios::binary | std::ios::trunc);
    f_b.write(reinterpret_cast<const char *>(gpu_bf16.data()),
              static_cast<std::streamsize>(gpu_bf16.size() * 2U));
  }
  {
    std::ofstream f_f(out_f32_path, std::ios::binary | std::ios::trunc);
    f_f.write(reinterpret_cast<const char *>(gpu_f32.data()),
              static_cast<std::streamsize>(gpu_f32.size() * 4U));
  }
  return 0;
}

struct BenchStats {
  double mean = 0.0;
  double p50 = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;
};

BenchStats summarize_ms(std::vector<double> samples) {
  BenchStats st{};
  if (samples.empty()) {
    return st;
  }
  const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
  st.mean = sum / static_cast<double>(samples.size());
  std::ranges::sort(samples);
  const auto pct = [&](double q) {
    const std::size_t idx = static_cast<std::size_t>(
        std::min<double>(static_cast<double>(samples.size() - 1U),
                         std::floor(q * static_cast<double>(samples.size() - 1U))));
    return samples[idx];
  };
  st.p50 = pct(0.50);
  st.p95 = pct(0.95);
  st.p99 = pct(0.99);
  return st;
}

int cmd_bench_189gib_sparse(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "usage: --bench-189gib-sparse <metal_dir>\n";
    return 2;
  }
  const std::filesystem::path metal_dir = argv[2];
  constexpr std::uint32_t kDim = 256U;
  constexpr std::uint64_t kRowBytes = 264ULL;
  constexpr std::uint64_t kTargetBytes = 189ULL << 30;
  constexpr std::uint64_t kNumRows = kTargetBytes / kRowBytes;
  constexpr std::uint64_t kFileBytes = kNumRows * kRowBytes;
  constexpr std::uint64_t kHalfRows = kNumRows / 2ULL;
  constexpr int kSteps = 100;
  constexpr std::uint64_t kRowsPerStep = 24ULL;
  constexpr std::uint64_t kPassSlots =
      static_cast<std::uint64_t>(kSteps) * kRowsPerStep;
  // Two disjoint cold pools (0..2399 and 2400..4799) -> 4,800 rows/layer (9,600 total).
  constexpr std::uint64_t kTotalPerLayer = 2ULL * kPassSlots;
  constexpr std::uint64_t kStride = kHalfRows / kTotalPerLayer;

  const auto sparse_path = std::filesystem::temp_directory_path() /
                           "omlx_m5_dsv41_stage3_189gib_sparse.bin";
  TempFileCleanup cleanup{sparse_path};
  {
    const int fd =
        ::open(sparse_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
      throw std::runtime_error("failed to create 189 GiB sparse file");
    }
    if (::ftruncate(fd, static_cast<off_t>(kFileBytes)) != 0) {
      ::close(fd);
      throw std::runtime_error("ftruncate 189 GiB sparse file failed");
    }
#ifdef F_NOCACHE
    if (::fcntl(fd, F_NOCACHE, 1) != 0) {
      ::close(fd);
      throw std::runtime_error("fcntl F_NOCACHE failed on 189 GiB sparse file");
    }
#endif
    // Materialize 9,600 page-disjoint non-zero rows (4,800 L1 + 4,800 L14).
    std::vector<std::uint8_t> seed_row(kRowBytes, 0x3CU); // FP8 E4M3FN = 1.5
    std::fill(seed_row.begin() + kDim, seed_row.end(), 127U); // UE8M0 = 1.0
    for (std::uint64_t idx = 0; idx < kTotalPerLayer; ++idx) {
      const std::uint64_t r_l1 = idx * kStride;
      const std::uint64_t r_l14 = kHalfRows + r_l1;
      if (::pwrite(fd, seed_row.data(), kRowBytes,
                   static_cast<off_t>(r_l1 * kRowBytes)) !=
              static_cast<ssize_t>(kRowBytes) ||
          ::pwrite(fd, seed_row.data(), kRowBytes,
                   static_cast<off_t>(r_l14 * kRowBytes)) !=
              static_cast<ssize_t>(kRowBytes)) {
        ::close(fd);
        throw std::runtime_error("pwrite failed while materializing 189 GiB rows");
      }
    }
    if (::fsync(fd) != 0) {
      ::close(fd);
      throw std::runtime_error("fsync failed on 189 GiB sparse file");
    }
    ::close(fd);
  }

  auto t_l1 = DeepSeekEngramTable::from_raw_file(
      sparse_path, 0ULL, kHalfRows, kDim,
      EngramRowFormat::fp8_e4m3_ue8m0_row_v1, EngramResidency::mmap_offload);
  auto t_l14 = DeepSeekEngramTable::from_raw_file(
      sparse_path, kHalfRows * kRowBytes, kNumRows - kHalfRows, kDim,
      EngramRowFormat::fp8_e4m3_ue8m0_row_v1, EngramResidency::mmap_offload);
  expect(t_l1->metal_resident_bytes() == 0ULL &&
             t_l14->metal_resident_bytes() == 0ULL,
         "189 GiB sparse Metal resident must be 0 B");

  auto ctx = MetalContext::create();
  DeepSeekV41MetalRunner runner(ctx, metal_dir);
  auto staging_l1 =
      ctx.make_buffer(kRowsPerStep * kDim * sizeof(std::uint16_t));
  auto staging_l14 =
      ctx.make_buffer(kRowsPerStep * kDim * sizeof(std::uint16_t));
  {
    std::vector<std::uint8_t> warmup_buf(kRowsPerStep * kRowBytes, 0x3CU);
    for (std::uint64_t r = 0; r < kRowsPerStep; ++r) {
      std::fill(warmup_buf.begin() + static_cast<std::ptrdiff_t>(r * kRowBytes + kDim),
                warmup_buf.begin() + static_cast<std::ptrdiff_t>((r + 1ULL) * kRowBytes),
                127U);
    }
    const auto d_warm =
        runner.engram_dequant_fp8_row_bf16(warmup_buf, static_cast<std::uint32_t>(kRowsPerStep), kDim);
    expect(d_warm.size() == kRowsPerStep * kDim && d_warm[0] == 0x3FC0U,
           "Metal warmup decode mismatch");
  }

  DeepSeekEngramPrefetcher prefetcher({t_l1, t_l14}, 24U);

  auto run_decode_pass = [&](const char *label, std::uint64_t pass_base,
                             int l0_overlap_ms) -> double {
    std::vector<double> total_ms_v;
    std::vector<double> l1_wait_ms_v;
    std::vector<double> l14_wait_ms_v;
    std::vector<double> staging_ms_v;
    total_ms_v.reserve(kSteps);
    l1_wait_ms_v.reserve(kSteps);
    l14_wait_ms_v.reserve(kSteps);
    staging_ms_v.reserve(kSteps);

    for (int s = 0; s < kSteps; ++s) {
      std::vector<std::int64_t> r1(kRowsPerStep), r14(kRowsPerStep);
      for (std::uint64_t j = 0; j < kRowsPerStep; ++j) {
        const std::uint64_t raw_idx =
            static_cast<std::uint64_t>(s) * kRowsPerStep + j;
        const std::uint64_t perm = (raw_idx * 1009ULL + 17ULL) % kPassSlots;
        r1[j] = static_cast<std::int64_t>((pass_base + perm) * kStride);
        r14[j] = static_cast<std::int64_t>((pass_base + perm) * kStride);
      }
      const auto sid = prefetcher.schedule_decode_step_bf16({r1, r14});
      if (l0_overlap_ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(l0_overlap_ms));
      }
      const auto t_l1_wait_start = std::chrono::steady_clock::now();
      const auto d1 = prefetcher.take_layer_rows_bf16(sid, 0);
      const auto t_l1_fetch = std::chrono::steady_clock::now();
      staging_l1.write(std::as_bytes(std::span<const std::uint16_t>(d1)));
      const auto t_l1_done = std::chrono::steady_clock::now();
      std::uint16_t v1 = 0;
      std::memcpy(&v1, staging_l1.view(0, sizeof(v1)).data(), sizeof(v1));
      expect(d1.size() == kRowsPerStep * kDim && v1 == 0x3FC0U,
             "decode L1 BF16 staging data mismatch");

      // Simulate L2..L13 GPU window (~5 ms in full 40L MoE; L14 read overlaps).
      std::this_thread::sleep_for(std::chrono::milliseconds(5));

      const auto w0 = std::chrono::steady_clock::now();
      const auto d14 = prefetcher.take_layer_rows_bf16(sid, 1);
      const auto w_l14_fetch = std::chrono::steady_clock::now();
      staging_l14.write(std::as_bytes(std::span<const std::uint16_t>(d14)));
      const auto w1 = std::chrono::steady_clock::now();
      std::uint16_t v14 = 0;
      std::memcpy(&v14, staging_l14.view(0, sizeof(v14)).data(), sizeof(v14));
      expect(d14.size() == kRowsPerStep * kDim && v14 == 0x3FC0U,
             "decode L14 BF16 staging data mismatch");

      const double l1_wait =
          std::chrono::duration<double, std::milli>(t_l1_fetch - t_l1_wait_start)
              .count();
      const double l1_stage =
          std::chrono::duration<double, std::milli>(t_l1_done - t_l1_fetch).count();
      const double l14_wait =
          std::chrono::duration<double, std::milli>(w_l14_fetch - w0).count();
      const double l14_stage =
          std::chrono::duration<double, std::milli>(w1 - w_l14_fetch).count();
      const double total_added =
          std::chrono::duration<double, std::milli>(t_l1_done - t_l1_wait_start)
              .count() +
          std::chrono::duration<double, std::milli>(w1 - w0).count();

      total_ms_v.push_back(total_added);
      l1_wait_ms_v.push_back(l1_wait);
      l14_wait_ms_v.push_back(l14_wait);
      staging_ms_v.push_back(l1_stage + l14_stage);
    }

    const BenchStats st_tot = summarize_ms(total_ms_v);
    const BenchStats st_l1 = summarize_ms(l1_wait_ms_v);
    const BenchStats st_l14 = summarize_ms(l14_wait_ms_v);
    const BenchStats st_stg = summarize_ms(staging_ms_v);
    std::cout << std::fixed << std::setprecision(4)
              << "bench_189gib_sparse pass=" << label
              << " avg_added_ms_per_tok=" << st_tot.mean
              << " total_p50_ms=" << st_tot.p50
              << " total_p95_ms=" << st_tot.p95
              << " total_p99_ms=" << st_tot.p99
              << " l1_wait_mean_ms=" << st_l1.mean
              << " l1_wait_p95_ms=" << st_l1.p95
              << " l14_wait_mean_ms=" << st_l14.mean
              << " l14_wait_p95_ms=" << st_l14.p95
              << " staging_uma_mean_ms=" << st_stg.mean
              << " metal_resident_bytes=" << t_l1->metal_resident_bytes()
              << "\n";
    return st_tot.mean;
  };

  (void)run_decode_pass("cold_ssd_no_l0_overlap", 0ULL, 0);
  (void)run_decode_pass("cold_ssd_l0_overlapped", kPassSlots, 1);
  (void)run_decode_pass("warm_ubc_no_l0_overlap", 0ULL, 0);

  // Pass 4: Prefill 1,024-token 8-thread dedup benchmark + Metal GPU BF16 dequant
  constexpr std::size_t kPrefillProbes = 1024U * kRowsPerStep;
  std::vector<std::int64_t> probes(kPrefillProbes);
  for (std::size_t k = 0; k < kPrefillProbes; ++k) {
    const std::uint64_t slot =
        (static_cast<std::uint64_t>(k) * 73ULL + 5ULL) % kPassSlots;
    probes[k] = static_cast<std::int64_t>(slot * kStride);
  }
  const std::uint64_t uniq_before = t_l1->unique_rows_read();
  const auto p0 = std::chrono::steady_clock::now();
  const auto packed_prefill = t_l1->read_rows_packed_prefill(probes, 8U);
  const auto p1 = std::chrono::steady_clock::now();
  expect(packed_prefill.size() == kPrefillProbes * kRowBytes &&
             packed_prefill[0] == 0x3CU,
         "prefill dedup output verification failed");
  const auto g0 = std::chrono::steady_clock::now();
  const auto prefill_bf16 = runner.engram_dequant_fp8_row_bf16(
      packed_prefill, static_cast<std::uint32_t>(kPrefillProbes), kDim);
  const auto g1 = std::chrono::steady_clock::now();
  expect(prefill_bf16.size() == kPrefillProbes * kDim && prefill_bf16[0] == 0x3FC0U,
         "prefill Metal BF16 dequant verification failed");
  const double prefill_ms =
      std::chrono::duration<double, std::milli>(p1 - p0).count();
  const double prefill_gpu_ms =
      std::chrono::duration<double, std::milli>(g1 - g0).count();
  const std::uint64_t unique_rows = t_l1->unique_rows_read() - uniq_before;
  const double rows_per_sec =
      (prefill_ms > 0.0) ? (static_cast<double>(kPrefillProbes) * 1000.0 / prefill_ms)
                         : 0.0;
  std::cout << std::fixed << std::setprecision(4)
            << "bench_189gib_prefill prefill_1024tok_probes=" << kPrefillProbes
            << " unique_rows=" << unique_rows
            << " prefill_io_ms=" << prefill_ms
            << " prefill_gpu_dequant_ms=" << prefill_gpu_ms
            << " rows_per_sec=" << rows_per_sec
            << " metal_resident_bytes=" << t_l1->metal_resident_bytes() << "\n";
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  if (argc >= 2 && std::string_view(argv[1]) == "--verify-artifact") {
    return cmd_verify_artifact(argc, argv);
  }
  if (argc >= 2 && std::string_view(argv[1]) == "--bench-189gib-sparse") {
    return cmd_bench_189gib_sparse(argc, argv);
  }
  const std::filesystem::path metal_dir =
      (argc > 1) ? std::filesystem::path(argv[1])
                 : std::filesystem::current_path();
  auto ctx = MetalContext::create();
  DeepSeekV41MetalRunner runner(ctx, metal_dir);

  test_fp8_10000_and_q6_0ulp(runner);
  test_prefill_dedup_and_decode_prefetcher();
  test_end_to_end_forward_with_ssd_offload();

  std::cout << "dsv41_stage3_tests: PASS (10,000-row FP8 & Q6 0-ULP Metal+CPU, "
               "0 B Metal resident, prefill dedup 8T, 2-level L1+L14 decode "
               "prefetcher, e2e offload parity)\n";
  return 0;
}
