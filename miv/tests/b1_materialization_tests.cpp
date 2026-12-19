#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "omlx_m5/materialization.h"

namespace {

void expect(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <class Exception, class Function>
void expect_throws(Function &&function, const std::string &message) {
  try {
    function();
  } catch (const Exception &) {
    return;
  }
  throw std::runtime_error(message);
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

void test_component_classification() {
  using omlx::m5::classify_model_component;
  using omlx::m5::ModelComponent;
  expect(classify_model_component("language_model.model.layers.0.weight") ==
             ModelComponent::text,
         "text component classification failed");
  expect(classify_model_component("vision_model.encoder.weight") ==
             ModelComponent::vision,
         "vision component classification failed");
  expect(classify_model_component("vision_tower.blocks.0.weight") ==
             ModelComponent::vision,
         "vision tower component classification failed");
  expect(classify_model_component("language_model.mtp.layers.0.weight") ==
             ModelComponent::mtp,
         "MTP component classification failed");
  expect(classify_model_component("language_model.draft_model.weight") ==
             ModelComponent::speculative,
         "speculative component classification failed");
  // [MODEL:DeepSeek-V4.1-Flash] Engram embed -> ple_ngram, wkv -> text, vision & image_* -> vision.
  expect(classify_model_component("layers.1.engram.embed") ==
             ModelComponent::ple_ngram,
         "Engram embed classification failed");
  expect(classify_model_component("layers.1.engram.wkv") ==
             ModelComponent::text,
         "Engram wkv projection classification failed");
  expect(classify_model_component("vision.blocks.0.attn.wqkv.weight") ==
             ModelComponent::vision,
         "DeepSeek vision block classification failed");
  expect(classify_model_component("aligner.w1.weight") ==
             ModelComponent::vision,
         "DeepSeek vision aligner classification failed");
  expect(classify_model_component("image_start") == ModelComponent::vision &&
             classify_model_component("image_end") == ModelComponent::vision &&
             classify_model_component("image_newline") == ModelComponent::vision,
         "DeepSeek image token embedding classification failed");
  expect(classify_model_component("mtp.0.attn.wq_a.weight") ==
             ModelComponent::mtp &&
             classify_model_component("mtp.2.confidence_head.proj.weight") ==
                 ModelComponent::mtp,
         "DeepSeek MTP classification failed");
}

void test_mutable_arenas() {
  auto context = omlx::m5::MetalContext::create();
  const auto before = context.registry_stats();
  {
    omlx::m5::WorkspaceArena workspace(context, 4096);
    omlx::m5::StateArena state(context, 8192);
    const auto after_create = context.registry_stats();
    expect(after_create.current_buffer_count == before.current_buffer_count + 2,
           "workspace/state buffers are missing from the resource ledger");
    expect(after_create.current_buffer_bytes ==
               before.current_buffer_bytes + 4096 + 8192,
           "workspace/state bytes disagree with the resource ledger");

    auto first = workspace.allocate(3, 1);
    auto second = workspace.allocate(512);
    expect(first.offset == 0 && first.bytes == 3,
           "workspace first allocation is wrong");
    expect(second.offset == 256 && second.bytes == 512,
           "workspace alignment is wrong");
    const std::array<std::byte, 3> marker = {std::byte{0x12}, std::byte{0x34},
                                             std::byte{0x56}};
    first.buffer->write(marker, first.offset);
    expect(first.buffer->read(first.offset, marker.size()) ==
               std::vector<std::byte>(marker.begin(), marker.end()),
           "workspace allocation does not reference its backing buffer");
    expect(workspace.stats().used_bytes == 768 &&
               workspace.stats().peak_bytes == 768 &&
               workspace.stats().allocation_count == 2,
           "workspace accounting is wrong");

    workspace.reset();
    expect(workspace.stats().used_bytes == 0 &&
               workspace.stats().peak_bytes == 768 &&
               workspace.stats().generation == 1,
           "workspace reset accounting is wrong");
    auto reused = workspace.allocate(256);
    expect(reused.offset == 0,
           "workspace reset did not make scratch storage reusable");

    const auto state_slice = state.allocate(1024, 512);
    expect(state_slice.offset == 0 && state.stats().used_bytes == 1024,
           "state arena allocation is wrong");
    expect_throws<std::bad_alloc>(
        [&] { static_cast<void>(state.allocate(8192)); },
        "state arena accepted an allocation beyond capacity");
    expect_throws<std::invalid_argument>(
        [&] { static_cast<void>(workspace.allocate(1, 3)); },
        "workspace accepted a non-power-of-two alignment");

    omlx::m5::WorkspaceArena moved(std::move(workspace));
    expect(moved.allocate(128).offset == 256,
           "moved workspace lost its bump position");
  }
  const auto after_destroy = context.registry_stats();
  expect(after_destroy.current_buffer_count == before.current_buffer_count &&
             after_destroy.current_buffer_bytes == before.current_buffer_bytes,
         "workspace/state buffers leaked after destruction");
}

void test_16kib_mmap_direct_materialization() {
  const auto tmp_dir = std::filesystem::temp_directory_path() /
                       ("omlx-m5-b1-c1-" + std::to_string(::getpid()));
  std::filesystem::create_directories(tmp_dir);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() { std::filesystem::remove_all(dir); }
  } cleanup{tmp_dir};

  std::vector<std::byte> payload(512);
  for (std::size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<std::byte>((i * 37U + 5U) & 0xFFU);
  }
  const auto sha = omlx::m5::artifact_sha256_hex(payload);
  const auto crc = hex_crc32(omlx::m5::artifact_crc32(payload));
  const std::uint64_t payload_offset = omlx::m5::kPayloadAlignment;

  struct BrandingCase {
    std::array<char, 8> magic;
    std::string_view schema;
    const char *filename;
  };
  const std::array<BrandingCase, 2> cases = {{
      {omlx::m5::kArtifactMagic, omlx::m5::kArtifactSchemaV1, "direct_16k.miv"},
      {omlx::m5::kLegacyArtifactMagic, omlx::m5::kLegacyArtifactSchemaV1,
       "direct_16k_legacy.omlxm5"},
  }};

  auto context = omlx::m5::MetalContext::create();
  for (const auto &item : cases) {
    std::ostringstream json;
    json << "{\"bindings\":[],\"container_version\":1,"
         << "\"model\":{\"source_profile\":\"dflash2_bf16\","
         << "\"source_repo\":\"test/b1\",\"source_revision\":\"r1\"},"
         << "\"objects\":[{\"format\":\"direct_bf16_v1\",\"id\":0,"
         << "\"layout\":\"contiguous_le_v1\","
         << "\"name\":\"language_model.model.norm.weight\","
         << "\"object_bytes\":512,\"object_offset\":0,"
         << "\"object_sha256\":\"" << sha << "\","
         << "\"planes\":[{\"alignment\":256,\"bytes\":512,\"crc32\":\"" << crc
         << "\",\"kind\":\"data\",\"offset\":0,\"sha256\":\"" << sha << "\"}],"
         << "\"shape\":[256],\"source_tensors\":[\"norm.weight\"]}],"
         << "\"payload_bytes\":512,\"schema\":\"" << item.schema
         << "\",\"views\":[]}";
    const auto manifest_str = json.str();
    const auto manifest_span =
        std::as_bytes(std::span(manifest_str.data(), manifest_str.size()));

    std::vector<std::byte> file;
    for (char c : item.magic) {
      file.push_back(static_cast<std::byte>(c));
    }
    append_u32(file, 1U);
    append_u32(file, 64U);
    append_u64(file, 64ULL);
    append_u64(file, manifest_span.size());
    append_u64(file, payload_offset);
    append_u64(file, payload.size());
    append_u32(file, 1U);
    append_u32(file, omlx::m5::artifact_crc32(manifest_span));
    append_u32(file, omlx::m5::artifact_crc32(
                         std::span<const std::byte>(file.data(), 56)));
    append_u32(file, 0U);
    file.insert(file.end(), manifest_span.begin(), manifest_span.end());
    file.resize(static_cast<std::size_t>(payload_offset), std::byte{0});
    file.insert(file.end(), payload.begin(), payload.end());

    const auto artifact_path = tmp_dir / item.filename;
    {
      std::ofstream out(artifact_path, std::ios::binary);
      out.write(reinterpret_cast<const char *>(file.data()),
                static_cast<std::streamsize>(file.size()));
    }

    const auto before = context.registry_stats();
    {
      auto artifact = omlx::m5::ArtifactModel::open(artifact_path, false);
      expect(artifact.summary().container_magic ==
                     std::string(item.magic.data(), item.magic.size()) &&
                 artifact.summary().manifest_schema == item.schema,
             "artifact summary magic/schema mismatch");
      expect(artifact.summary().payload_offset == 16384,
             "16 KiB payload alignment missing");
      const auto &obj = artifact.object(0U);
      const auto mmap_ptr = reinterpret_cast<std::uintptr_t>(
          artifact.plane_bytes(obj, artifact.plane(obj, "data")).data());
      expect(mmap_ptr % 16384 == 0,
             "mapped payload start is not 16 KiB page-aligned");
      artifact.verify_payload();
      auto plan = omlx::m5::plan_model_materialization(artifact, context);
      auto materialized =
          omlx::m5::materialize_model(artifact, std::move(plan), context);
      const auto mid = context.registry_stats();
      expect(mid.current_buffer_count == before.current_buffer_count + 1 &&
                 mid.upload_count == before.upload_count + 1 &&
                 mid.uploaded_bytes == before.uploaded_bytes + 512,
             "direct mmap materialization created unexpected buffers/uploads");
      const auto view =
          materialized.parent_view("language_model.model.norm.weight");
      expect(view.planes.front().buffer->read(0, 512) == payload,
             "materialized GPU segment bytes differ from mmap payload");
    }
  }
}

void test_icb_expert_sub_slicing_and_engram_zero_resident() {
  const auto tmp_dir = std::filesystem::temp_directory_path() /
                       ("omlx-m5-b1-icb-" + std::to_string(::getpid()));
  std::filesystem::create_directories(tmp_dir);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() { std::filesystem::remove_all(dir); }
  } cleanup{tmp_dir};

  constexpr std::uint32_t kE = 8U;
  constexpr std::uint32_t kN = 16U;
  constexpr std::uint32_t kK = 256U;
  // mivt_syav_t2p5_v1 (W=20): per-expert tq_words = 1 * (256/16) * 20 * 4 = 1280 B
  constexpr std::uint64_t kWordsPerExpert = 1280ULL;
  std::vector<std::byte> tq_words(kE * kWordsPerExpert, std::byte{0});
  for (std::uint32_t e = 0; e < kE; ++e) {
    for (std::uint64_t i = 0; i < kWordsPerExpert; ++i) {
      tq_words[e * kWordsPerExpert + i] =
          static_cast<std::byte>(((e + 1U) * 31U + i * 3U) & 0xFFU);
    }
  }
  const std::vector<std::byte> tq_rscale(kE * kN * 2ULL, std::byte{0x3CU});
  const std::vector<std::byte> tq_isign(kE * (kK / 8U), std::byte{0x55});
  const std::vector<std::byte> tq_osign(kE * (kN / 8U), std::byte{0xAA});
  const std::vector<std::byte> eng_data(16ULL * 264ULL, std::byte{0x42});

  std::vector<std::byte> payload;
  const auto align_p = [&](std::size_t al) {
    while (payload.size() % al != 0U) {
      payload.push_back(std::byte{0});
    }
  };
  struct PlaneMeta {
    std::string kind;
    std::uint64_t off;
    std::uint64_t bytes;
    std::string crc;
    std::string sha;
  };
  auto push_plane = [&](std::vector<PlaneMeta> &out, const std::string &kind,
                        const std::vector<std::byte> &src) {
    align_p(256U);
    const std::uint64_t off = payload.size();
    payload.insert(payload.end(), src.begin(), src.end());
    out.push_back({kind, off, src.size(),
                   hex_crc32(omlx::m5::artifact_crc32(src)),
                   omlx::m5::artifact_sha256_hex(src)});
  };

  const std::uint64_t o0_off = payload.size();
  std::vector<PlaneMeta> o0_planes;
  push_plane(o0_planes, "tq_words", tq_words);
  push_plane(o0_planes, "tq_rscale", tq_rscale);
  push_plane(o0_planes, "tq_isign", tq_isign);
  push_plane(o0_planes, "tq_osign", tq_osign);
  const std::uint64_t o0_bytes = payload.size() - o0_off;
  const auto o0_sha = omlx::m5::artifact_sha256_hex(
      std::span<const std::byte>(payload).subspan(o0_off, o0_bytes));

  align_p(256U);
  const std::uint64_t o1_off = payload.size();
  std::vector<PlaneMeta> o1_planes;
  push_plane(o1_planes, "data", eng_data);
  const std::uint64_t o1_bytes = payload.size() - o1_off;
  const auto o1_sha = omlx::m5::artifact_sha256_hex(
      std::span<const std::byte>(payload).subspan(o1_off, o1_bytes));

  std::ostringstream json;
  json << "{\"bindings\":["
       << "{\"activation_policy\":\"A16Only\",\"format\":\"mivt_syav_t2p5_v1\","
       << "\"in_features\":" << kK << ",\"leading_shape\":[" << kE << "],"
       << "\"name\":\"layers.0.ffn.experts.w1\",\"object_id\":0,"
       << "\"out_features\":" << kN << ",\"use\":\"moe_expert_gate\"},"
       << "{\"activation_policy\":\"A16Only\","
       << "\"format\":\"engram_fp8_e4m3_ue8m0_row_v1\","
       << "\"in_features\":256,\"leading_shape\":[],"
       << "\"name\":\"layers.1.engram.embed\",\"object_id\":1,"
       << "\"out_features\":16,\"use\":\"deepseek_engram_embed\"}"
       << "],\"container_version\":2,"
       << "\"model\":{\"source_profile\":\"mivt\",\"source_repo\":\"test/b1-icb\","
       << "\"source_revision\":\"r1\"},\"objects\":["
       << "{\"format\":\"mivt_syav_t2p5_v1\",\"id\":0,"
       << "\"input_transform\":\"rht64\","
       << "\"layout\":\"mivt_expert_tile16_q4_v1\","
       << "\"name\":\"layers.0.ffn.experts.w1\","
       << "\"object_bytes\":" << o0_bytes << ",\"object_offset\":" << o0_off
       << ",\"object_sha256\":\"" << o0_sha << "\",\"padded_k\":" << kK
       << ",\"planes\":[";
  for (std::size_t i = 0; i < o0_planes.size(); ++i) {
    if (i > 0U) {
      json << ",";
    }
    json << "{\"alignment\":256,\"bytes\":" << o0_planes[i].bytes
         << ",\"crc32\":\"" << o0_planes[i].crc << "\",\"kind\":\""
         << o0_planes[i].kind << "\",\"offset\":" << o0_planes[i].off
         << ",\"sha256\":\"" << o0_planes[i].sha << "\"}";
  }
  json << "],\"shape\":[" << kE << "," << kN << "," << kK
       << "],\"source_tensors\":[\"w1\"]},"
       << "{\"format\":\"engram_fp8_e4m3_ue8m0_row_v1\",\"id\":1,"
       << "\"layout\":\"engram_row_interleaved_v1\","
       << "\"name\":\"layers.1.engram.embed\","
       << "\"object_bytes\":" << o1_bytes << ",\"object_offset\":" << o1_off
       << ",\"object_sha256\":\"" << o1_sha << "\",\"padded_k\":256,"
       << "\"planes\":[{\"alignment\":256,\"bytes\":" << eng_data.size()
       << ",\"crc32\":\"" << o1_planes[0].crc << "\",\"kind\":\"data\","
       << "\"offset\":" << o1_planes[0].off << ",\"sha256\":\""
       << o1_planes[0].sha << "\"}],\"shape\":[16,256],"
       << "\"source_tensors\":[\"layers.1.engram.embed.weight\"]}"
       << "],\"payload_bytes\":" << payload.size() << ",\"schema\":\""
       << omlx::m5::kArtifactSchemaV2 << "\",\"views\":[]}";

  const auto mstr = json.str();
  const auto mbytes = std::as_bytes(std::span(mstr.data(), mstr.size()));
  const std::uint64_t poff = (64ULL + mbytes.size() + 16383ULL) & ~16383ULL;
  std::vector<std::byte> file;
  for (char c : omlx::m5::kArtifactMagic) {
    file.push_back(static_cast<std::byte>(c));
  }
  append_u32(file, 2U);
  append_u32(file, 64U);
  append_u64(file, 64ULL);
  append_u64(file, mbytes.size());
  append_u64(file, poff);
  append_u64(file, payload.size());
  append_u32(file, 2U);
  append_u32(file, omlx::m5::artifact_crc32(mbytes));
  append_u32(file, omlx::m5::artifact_crc32(
                       std::span<const std::byte>(file.data(), 56U)));
  append_u32(file, omlx::m5::kArtifactFlagMivtTrellis |
                       omlx::m5::kArtifactFlagEngramRowInterleaved);
  file.insert(file.end(), mbytes.begin(), mbytes.end());
  file.resize(static_cast<std::size_t>(poff), std::byte{0});
  file.insert(file.end(), payload.begin(), payload.end());

  const auto p_art = tmp_dir / "icb_slicing.miv";
  {
    std::ofstream out(p_art, std::ios::binary);
    out.write(reinterpret_cast<const char *>(file.data()),
              static_cast<std::streamsize>(file.size()));
  }

  auto artifact = omlx::m5::ArtifactModel::open(p_art, true);
  auto context = omlx::m5::MetalContext::create();
  auto plan = omlx::m5::plan_model_materialization(
      artifact, context,
      {.max_segment_bytes = 3584ULL,
       .expert_slice_threshold_bytes = 2560ULL,
       .require_verified_payload = true,
       .ple_residency = "mmap"});
  expect(plan.object_ids.size() == 1U && plan.object_ids[0] == 0U,
         "mmap ple_residency must leave layers.1.engram.embed at 0 B resident");

  auto mat = omlx::m5::materialize_model(artifact, std::move(plan), context);
  expect(!mat.has_object(1U), "Engram must not be GPU materialized in mmap mode");
  expect(mat.expert_slice_count(0U) == 4U,
         "expected 4 balanced expert slices of 2 experts each");
  for (std::uint64_t s = 0; s < 4U; ++s) {
    const auto sv = mat.expert_slice_view(0U, s);
    expect(sv.expert_begin == s * 2U && sv.expert_count == 2U &&
               sv.weight.planes[0].bytes == 2560ULL &&
               sv.weight.planes[0].buffer->size() <= 3584ULL,
           "expert slice metadata/bytes mismatch");
  }
  for (std::uint64_t e = 0; e < kE; ++e) {
    const auto ev = mat.expert_view(0U, e);
    expect(ev.planes.size() == 4U && ev.planes[0].kind == "tq_words" &&
               ev.planes[0].offset < 2560ULL &&
               ev.planes[0].bytes == kWordsPerExpert,
           "expert_view offset/size out of bounds on sub-sliced expert tensor");
    const auto got = ev.planes[0].buffer->read(ev.planes[0].offset, kWordsPerExpert);
    for (std::size_t i = 0; i < kWordsPerExpert; ++i) {
      expect(got[i] == tq_words[e * kWordsPerExpert + i],
             "expert_view GPU readback mismatch on sub-sliced expert " +
                 std::to_string(e));
    }
  }
  expect_throws<std::logic_error>(
      [&] { static_cast<void>(mat.parent_view(0U)); },
      "parent_view must reject multi-sliced expert tensor");
}

} // namespace

int main() {
  try {
    test_component_classification();
    test_mutable_arenas();
    test_16kib_mmap_direct_materialization();
    test_icb_expert_sub_slicing_and_engram_zero_resident();
    std::cout << "B1.2 materialization arena tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "B1.2 materialization test failure: " << error.what() << '\n';
    return 1;
  }
}
