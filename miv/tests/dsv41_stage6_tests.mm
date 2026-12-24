// [MODEL:DeepSeek-V4.1-Flash] Stage 6 Acceptance Suite (WI6.1):
// 256 GiB B=2/4 UMA/KV/SharedPinned/NvmeKvTier hardening & M5 Ultra HW Gate.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "nvme_kv_tier.h"
#include "omlx_m5/artifact.h"
#include "omlx_m5/deepseek_engram.h"
#include "omlx_m5/deepseek_v41_mivt.h"
#include "omlx_m5/deepseek_v41_runtime_policy.h"
#include "omlx_m5/kv_accel.h"
#include "omlx_m5/kv_page_pool.h"
#include "omlx_m5/materialization.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/uma_memory_arbiter.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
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

[[nodiscard]] QwenModelConfig make_dsv41_test_config() {
  QwenModelConfig cfg;
  cfg.model_type = "deepseek_v41";
  cfg.is_deepseek_v41 = true;
  cfg.num_hidden_layers = 40;
  cfg.hidden_size = 5120;
  cfg.num_attention_heads = 64;
  cfg.num_key_value_heads = 64;
  cfg.head_dim = 512;
  cfg.intermediate_size = 1536;
  cfg.num_experts = 384;
  cfg.num_experts_per_token = 6;
  cfg.vocab_size = 129280;
  cfg.hc_mult = 4;
  cfg.has_official_fp4_kv = true;
  cfg.max_position_embeddings = 262144;
  cfg.kv_source_layer_ids.reserve(40);
  for (std::uint32_t l = 0; l < 40U; ++l) {
    // 4 owner layers ([2, 8, 14, 20]) shared across 20 CSA2 + 20 MLA blocks.
    const std::uint32_t owner =
        (l < 8U) ? 2U : (l < 14U ? 8U : (l < 20U ? 14U : 20U));
    cfg.kv_source_layer_ids.push_back(owner);
  }
  return cfg;
}

void test_fp4_kv_and_csa2_adapter() {
  require(parse_kv_storage_format("fp4") == KvStorageFormat::Fp4E2M1E4M3,
          "parse_kv_storage_format(\"fp4\") failed");
  require(parse_kv_storage_format("fp4_e2m1_e4m3") ==
              KvStorageFormat::Fp4E2M1E4M3,
          "parse_kv_storage_format(\"fp4_e2m1_e4m3\") failed");
  require(kv_storage_format_name(KvStorageFormat::Fp4E2M1E4M3) == "fp4",
          "kv_storage_format_name(Fp4E2M1E4M3) failed");

  // 64 tokens * 64 heads * (512/2 + 512/16) = 4096 * 288 = 1,179,648 B
  const std::uint64_t page_b =
      kv_page_bytes(KvStorageFormat::Fp4E2M1E4M3, 64U, 64U, 512U);
  require(page_b == 1179648ULL,
          "Unexpected FP4 KV page bytes: " + std::to_string(page_b));

  const auto cfg = make_dsv41_test_config();
  require(detect_kv_arch_adapter_kind(cfg) ==
              KvArchAdapterKind::deepseek_v41_csa2,
          "Expected DeepSeek-V4.1 CSA2 KV adapter detection");
  auto adapter = create_kv_architecture_adapter(cfg);
  require(adapter->evictable_layers().size() == 4U &&
              adapter->exempt_layers().size() == 36U,
          "Expected 4 CSA2 owner layers and 36 shared/exempt layers");

  DeepSeekV41Csa2Adapter dsv41_adapter(cfg);
  const double per_tok =
      dsv41_adapter.effective_bytes_per_token(KvStorageFormat::Fp4E2M1E4M3);
  require(per_tok >= 850.0 && per_tok <= 1900.0,
          "Expected ~890-1740 B/tok FP4 Main+Indexer KV, got " +
              std::to_string(per_tok));
  const std::uint64_t b4_256k =
      4ULL * dsv41_adapter.estimated_session_kv_bytes(
                 KvStorageFormat::Fp4E2M1E4M3, 262144U);
  require(b4_256k < 2ULL * kGiB,
          "Expected B=4 x 256K FP4 KV < 2 GiB, got " + std::to_string(b4_256k));
  require(!DeepSeekV41Csa2Adapter::is_actkv_recommended(
              KvStorageFormat::Fp4E2M1E4M3, 262144U, 4U),
          "ActKV should default OFF for DeepSeek-V4.1 <= 256K");
}

void test_uma_engram_reserve_and_policy() {
  const auto cfg = make_dsv41_test_config();
  const auto pol_256 = DeepSeekV41RuntimePolicy::resolve(
      cfg, 256ULL * kGiB, "affine4_g128", "mmap", 4U, 262144U, KvAccelMode::off);
  require(pol_256.applicable, "Policy must be applicable for DeepSeek-V4.1");
  require(pol_256.default_guard_tier == UmaGuardTier::Balanced,
          "Expected Balanced (243 GiB) tier");
  require(pol_256.engram_page_cache_reserve_bytes == 16ULL * kGiB,
          "Expected 16 GiB Engram mmap reserve on 256 GiB");
  require(pol_256.effective_kv_format == KvStorageFormat::Fp4E2M1E4M3 &&
              pol_256.effective_kv_dtype == "fp4",
          "Expected official FP4 KV default");
  require(pol_256.prefix_cache_gb == 4.0 &&
              pol_256.prefix_cache_elastic_max_gb == 10.0 &&
              pol_256.shared_pinned_max_bytes == 4ULL * kGiB &&
              pol_256.enable_nvme_kv_tier && !pol_256.enable_actkv_by_default,
          "Unexpected prefix/SharedPinned/NvmeKvTier/ActKV defaults");

  const auto pol_192 = DeepSeekV41RuntimePolicy::resolve(
      cfg, 192ULL * kGiB, "", "mmap", 2U, 262144U, KvAccelMode::off);
  require(pol_192.engram_page_cache_reserve_bytes == 12ULL * kGiB,
          "Expected 12 GiB Engram reserve on <240 GiB");

  // B=1/2/4 3-tier chunk caps, heavy prefill serialization & last-row lm_head <= 2.5 GiB
  require(DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(2048U, 1U,
                                                                8192ULL) == 2048U,
          "Expected B=1 <=32K prefill chunk cap == 2048");
  require(DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(2048U, 1U,
                                                                32768ULL) == 2048U,
          "Expected B=1 32K prefill chunk cap == 2048");
  require(DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(2048U, 1U,
                                                                32769ULL) == 2048U,
          "Expected B=1 >32K strip-tiled prefill chunk cap == 2048");
  require(DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(2048U, 2U,
                                                                4096ULL) == 1024U,
          "Expected B=2 <=32K prefill chunk cap == 1024");
  require(DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(2048U, 2U,
                                                                32768ULL) == 1024U,
          "Expected B=2 32K prefill chunk cap == 1024");
  require(DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(2048U, 2U,
                                                                40000ULL) == 512U,
          "Expected B=2 >32K prefill chunk cap == 512");
  require(DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(2048U, 3U,
                                                                2048ULL) == 512U,
          "Expected B>=3 prefill chunk cap == 512");
  require(DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(2048U, 4U,
                                                                131072ULL) == 512U,
          "Expected B=4 prefill chunk cap <= 512");
  require(DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(512U, 1U,
                                                                8192ULL) == 512U,
          "Expected base_cap=512 override to cap B=1 prefill at 512");
  require(DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(4096U, 1U,
                                                                131072ULL) == 4096U,
          "Expected B=1 prefill chunk cap to allow 4096");
  require(DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(4096U, 2U,
                                                                4096ULL) == 1024U,
          "Expected B=2 prefill chunk cap to stay 1024 when base_cap=4096");
  require(DeepSeekV41RuntimePolicy::effective_prefill_chunk_cap(4096U, 3U,
                                                                2048ULL) == 512U,
          "Expected B>=3 prefill chunk cap to stay 512 when base_cap=4096");
  require(DeepSeekV41RuntimePolicy::requires_heavy_prefill_serialization(4U,
                                                                       4096U),
          "Expected heavy prefill serialization for B>=2 & remaining>1024");
  require(DeepSeekV41RuntimePolicy::lm_head_output_rows(4U, 512U, 1U, false) == 4U,
          "Expected last-row lm_head elimination for B=4 prefill");
  const std::uint64_t ws_b4 =
      DeepSeekV41RuntimePolicy::estimate_transient_workspace_bytes(cfg, 4U, 512U,
                                                                   1U);
  require(ws_b4 <= pol_256.transient_workspace_budget_bytes,
          "B=4 transient workspace exceeded 2.5 GiB: " + std::to_string(ws_b4));

  // Verify UmaMemoryArbiter Engram reserve accounting & host footprint query.
  UmaMemoryArbiter arbiter(243ULL * kGiB);
  arbiter.set_engram_page_cache_reserve_bytes(16ULL * kGiB);
  require(arbiter.engram_page_cache_reserve_bytes() == 16ULL * kGiB,
          "Engram reserve getter mismatch");
  const auto snap = arbiter.snapshot();
  require(snap.engram_page_cache_reserve_bytes == 16ULL * kGiB,
          "Engram reserve snapshot mismatch");
  require(process_physical_footprint_bytes() > 0ULL,
          "process_physical_footprint_bytes() returned 0");
}

void test_host_load_preflight() {
  HostLoadPreflightRequest req{};
  req.required_metal_bytes = 196ULL * kGiB;
  req.engram_page_cache_reserve_bytes = 16ULL * kGiB;
  req.is_deepseek_v41 = true;
  req.guard_tier = UmaGuardTier::Balanced;

  HostMemoryStats low_wired{};
  low_wired.valid = true;
  low_wired.total_ram_bytes = 256ULL * kGiB;
  low_wired.free_bytes = 210ULL * kGiB;
  low_wired.external_bytes = 32ULL * kGiB;
  low_wired.inactive_bytes = 16ULL * kGiB;
  low_wired.metal_cap_bytes = 192ULL * kGiB;
  const auto r1 = evaluate_host_load_preflight(req, low_wired);
  require(!r1.ok && r1.wired_limit_insufficient,
          "Expected low iogpu.wired_limit_mb (192 GiB) to fail preflight");
  require(r1.recommended_wired_limit_mb == 256000ULL,
          "Expected 256000 MB recommendation for 256 GiB DeepSeek-V4.1");
  require(r1.summary.find("iogpu.wired_limit_mb=256000") != std::string::npos,
          "Expected sysctl command in preflight summary");

  HostMemoryStats hogged{};
  hogged.valid = true;
  hogged.total_ram_bytes = 256ULL * kGiB;
  hogged.free_bytes = 80ULL * kGiB;
  hogged.external_bytes = 90ULL * kGiB;
  hogged.inactive_bytes = 80ULL * kGiB;
  hogged.metal_cap_bytes = 250ULL * kGiB;
  const std::vector<ExternalProcessMemoryInfo> procs = {
      {.pid = 101, .name = "Docker", .phys_footprint_bytes = 24ULL * kGiB},
      {.pid = 202, .name = "Chrome", .phys_footprint_bytes = 42ULL * kGiB},
  };
  const auto r2 = evaluate_host_load_preflight(req, hogged, procs);
  require(!r2.ok && r2.host_headroom_insufficient,
          "Expected hogged external memory to fail preflight");
  require(r2.headroom_deficit_bytes > 0ULL,
          "Expected positive headroom deficit");
  require(r2.summary.find("Chrome") != std::string::npos &&
              r2.summary.find("Docker") != std::string::npos,
          "Expected offending apps Chrome/Docker named in preflight summary");

  HostMemoryStats pressured{};
  pressured.valid = true;
  pressured.total_ram_bytes = 256ULL * kGiB;
  pressured.free_bytes = 200ULL * kGiB;
  pressured.external_bytes = 16ULL * kGiB;
  pressured.inactive_bytes = 16ULL * kGiB;
  pressured.compressed_bytes = 24ULL * kGiB;
  pressured.metal_cap_bytes = 250ULL * kGiB;
  pressured.os_memory_pressure_level = 1;
  HostLoadPreflightRequest tight_req = req;
  tight_req.required_metal_bytes = 180ULL * kGiB;
  const auto r3 = evaluate_host_load_preflight(tight_req, pressured);
  require(!r3.ok && r3.os_pressure_high && r3.swap_or_compressor_stressed,
          "Expected OS pressure and stressed compressor to fail preflight");

  HostMemoryStats clean{};
  clean.valid = true;
  clean.total_ram_bytes = 256ULL * kGiB;
  clean.free_bytes = 210ULL * kGiB;
  clean.external_bytes = 32ULL * kGiB;
  clean.inactive_bytes = 16ULL * kGiB;
  clean.metal_cap_bytes = 250ULL * kGiB;
  const auto r4 = evaluate_host_load_preflight(req, clean);
  require(r4.ok && r4.summary.empty(),
          "Expected clean 256 GiB host with 250 GiB wired limit to pass");
}

Json benchmark_128k_nvme_suspend_resume(const std::filesystem::path &nvme_dir,
                                        std::uint32_t num_sessions,
                                        std::size_t payload_bytes_per_session) {
  std::filesystem::create_directories(nvme_dir);
  NvmeKvTierConfig tier_cfg{
      .disk_path = nvme_dir.string(),
      .disk_gb = 32.0,
      .io_threads = 4U,
      .persist_on_shutdown = true,
      .model_digest = "dsv41_stage6_gate",
  };
  NvmeKvTier nvme(tier_cfg);
  require(nvme.ready(), "NvmeKvTier failed to initialize at " + nvme_dir.string());

  std::vector<double> write_ms;
  std::vector<double> read_ms;
  write_ms.reserve(num_sessions);
  read_ms.reserve(num_sessions);

  for (std::uint32_t s = 0; s < num_sessions; ++s) {
    NvmeSessionCheckpointData ckpt{};
    ckpt.execution_identity = "dsv41_mivt25e_1214";
    ckpt.prompt_hash = 0x12140000ULL + s;
    ckpt.position = 131072U;
    ckpt.logical_rope_tokens = 131072U;
    ckpt.active_kv_tokens = 131072U;
    ckpt.kv_page_count = 2048U;
    ckpt.kv_page_bytes = payload_bytes_per_session / 2048U;
    ckpt.sampled_token = 128U + s;
    ckpt.session_id_hash = 0xABC000ULL + s;
    ckpt.checkpoint_kind = 3U; // SharedPinned spill
    ckpt.pinned = false;
    ckpt.prompt_tokens.assign(64U, 100U + s);
    ckpt.kv_pages_blob.assign(payload_bytes_per_session,
                              static_cast<std::byte>(0x20U + (s & 0x3FU)));
    ckpt.gdn_uma_slab_blob.assign(4096U, static_cast<std::byte>(0xA5U));

    const auto key = 0xD5410000ULL + s;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = nvme.write_session(key, ckpt);
    const auto t1 = std::chrono::steady_clock::now();
    require(ok, "NvmeKvTier write_session failed for session " +
                    std::to_string(s));
    write_ms.push_back(
        std::chrono::duration<double, std::milli>(t1 - t0).count());

    const auto r0 = std::chrono::steady_clock::now();
    const auto loaded = nvme.read_session(key, RopeScalingMode::off, 1.0);
    const auto r1 = std::chrono::steady_clock::now();
    require(loaded.has_value() &&
                loaded->kv_pages_span().size() == payload_bytes_per_session &&
                loaded->sampled_token == (128U + s),
            "NvmeKvTier read_session verification failed for session " +
                std::to_string(s));
    read_ms.push_back(
        std::chrono::duration<double, std::milli>(r1 - r0).count());
  }
  require(nvme.save_manifest(), "NvmeKvTier save_manifest failed");

  auto p50 = [](std::vector<double> vals) {
    std::sort(vals.begin(), vals.end());
    return vals[vals.size() / 2U];
  };
  auto max_v = [](const std::vector<double> &vals) {
    return *std::max_element(vals.begin(), vals.end());
  };
  const double write_p50 = p50(write_ms);
  const double read_p50 = p50(read_ms);
  return Json{
      {"num_sessions", num_sessions},
      {"payload_bytes_per_session", payload_bytes_per_session},
      {"write_p50_ms", write_p50},
      {"write_max_ms", max_v(write_ms)},
      {"read_p50_ms", read_p50},
      {"read_max_ms", max_v(read_ms)},
      {"all_sub_100ms_p50", (write_p50 < 100.0 && read_p50 < 100.0)},
  };
}

int run_unit_mode() {
  test_fp4_kv_and_csa2_adapter();
  test_uma_engram_reserve_and_policy();
  test_host_load_preflight();

  TempDirCleanup tmp{std::filesystem::temp_directory_path() /
                     ("dsv41_stage6_unit_" + std::to_string(::getpid()))};
  const auto nvme_report = benchmark_128k_nvme_suspend_resume(
      tmp.dir / "nvme", 10U, 2ULL << 20);
  require(nvme_report.at("all_sub_100ms_p50").get<bool>(),
          "Unit NvmeKvTier roundtrip latency >= 100 ms");

  const auto cfg = make_dsv41_test_config();
  DeepSeekV41Csa2Adapter dsv41_adapter(cfg);
  Json out{
      {"mode", "unit"},
      {"passed", true},
      {"fp4_kv_page_bytes",
       kv_page_bytes(KvStorageFormat::Fp4E2M1E4M3, 64U, 64U, 512U)},
      {"csa2_bytes_per_tok",
       dsv41_adapter.effective_bytes_per_token(KvStorageFormat::Fp4E2M1E4M3)},
      {"nvme_unit", nvme_report},
  };
  std::cout << out.dump(2) << '\n';
  return 0;
}

int run_m5ultra_gate(const std::filesystem::path &model_dir,
                     const std::filesystem::path &lib_dir,
                     const std::filesystem::path &nvme_dir,
                     const std::filesystem::path &out_json_path) {
  (void)lib_dir;
  const auto gate_t0 = std::chrono::steady_clock::now();
  auto log_phase = [&](const char *phase) {
    const double elapsed_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - gate_t0)
            .count();
    const double phys_gib =
        static_cast<double>(process_physical_footprint_bytes()) / kGiB;
    std::cerr << "[stage6-gate] phase=" << phase
              << " phys_gib=" << phys_gib << " elapsed_s=" << elapsed_s << '\n';
  };

  auto ctx = MetalContext::create();
  const auto config = load_qwen_model_config(model_dir / "config.json");
  require(config.is_deepseek_v41, "Model config is not DeepSeek-V4.1");

  const auto pol = DeepSeekV41RuntimePolicy::resolve(
      config, 256ULL * kGiB, "affine4_g128", "mmap", 4U, 262144U,
      KvAccelMode::off);

  const auto mtp_path = model_dir / "mtp.miv";
  const auto engram_path = model_dir / "engram.miv";
  require(std::filesystem::is_regular_file(engram_path),
          "Missing engram.miv at " + engram_path.string());

  const std::uint64_t model_file_bytes =
      std::filesystem::file_size(model_dir / "model.miv");
  const std::uint64_t mtp_file_bytes =
      std::filesystem::is_regular_file(mtp_path)
          ? std::filesystem::file_size(mtp_path)
          : 0ULL;
  const auto preflight = run_host_load_preflight({
      .required_metal_bytes =
          model_file_bytes + mtp_file_bytes + (4ULL * kGiB),
      .engram_page_cache_reserve_bytes = pol.engram_page_cache_reserve_bytes,
      .is_deepseek_v41 = true,
      .guard_tier = pol.default_guard_tier,
  });
  std::cerr << "[stage6-gate] preflight ok="
            << (preflight.ok ? "true" : "false") << " avail_gib="
            << (static_cast<double>(
                    preflight.estimated_available_headroom_bytes) /
                kGiB)
            << " wired_gib="
            << (static_cast<double>(preflight.live_wired_limit_bytes) / kGiB)
            << (preflight.summary.empty() ? "" : (" msg=" + preflight.summary))
            << '\n';
  require(preflight.ok, preflight.summary);

  auto model_weights = [&]() {
    const auto model_art = ArtifactModel::open(model_dir / "model.miv", true);
    log_phase("model_verified");
    auto model_plan = plan_model_materialization(model_art, ctx);
    return materialize_model(model_art, std::move(model_plan), ctx);
  }();
  log_phase("model_materialized");

  std::optional<MaterializedModel> mtp_weights;
  if (std::filesystem::is_regular_file(mtp_path)) {
    const auto mtp_art = ArtifactModel::open(mtp_path, true);
    auto mtp_plan = plan_model_materialization(
        mtp_art, ctx,
        {.components = {ModelComponent::mtp},
         .require_verified_payload = true});
    mtp_weights = materialize_model(mtp_art, std::move(mtp_plan), ctx);
    log_phase("mtp_materialized");
  }

  // Open Engram tables via SSD mmap_offload and verify 0 B Metal resident.
  const auto engram_art = ArtifactModel::open(engram_path, false);
  std::vector<std::shared_ptr<DeepSeekEngramTable>> engram_tables;
  std::uint64_t engram_metal_bytes = 0ULL;
  for (const auto &obj : engram_art.objects()) {
    if (obj.name.find("engram") != std::string::npos) {
      auto tbl = DeepSeekEngramTable::from_artifact(
          engram_art, obj.name, EngramResidency::mmap_offload);
      engram_metal_bytes += tbl->metal_resident_bytes();
      engram_tables.push_back(std::move(tbl));
    }
  }
  require(!engram_tables.empty(), "No Engram tables found in engram.miv");
  require(engram_metal_bytes == 0ULL,
          "Engram must hold 0 B of Metal resident memory");

  // Exercise random pread/mmap lookup across L1 + L14 so OS page cache warms.
  const std::vector<std::int64_t> probe_ids = {17, 1029, 65537, 262144, 1048577};
  for (const auto &tbl : engram_tables) {
    const auto packed = tbl->read_rows_packed(probe_ids);
    std::vector<std::uint16_t> out_bf16(probe_ids.size() *
                                        static_cast<std::size_t>(tbl->head_dim()));
    tbl->dequant_packed_rows_bf16(packed,
                                  static_cast<std::uint32_t>(probe_ids.size()),
                                  out_bf16);
    require(!out_bf16.empty(), "Engram lookup returned empty output");
  }
  log_phase("engram_probed");

  const std::uint64_t steady_phys_b = process_physical_footprint_bytes();
  std::uint64_t peak_phys_b = steady_phys_b;

  // Initialize Balanced (243 GiB) UmaMemoryArbiter + 16 GiB Engram reserve.
  UmaMemoryArbiter arbiter(243ULL * kGiB);
  arbiter.set_engram_page_cache_reserve_bytes(pol.engram_page_cache_reserve_bytes);

  // Measure trim_cache / prefix slab release latency on a real GPU buffer pool.
  const auto trim_t0 = std::chrono::steady_clock::now();
  std::vector<MetalBuffer> sim_prefix_slabs;
  for (int i = 0; i < 8; ++i) {
    sim_prefix_slabs.push_back(ctx.make_buffer(64ULL << 20)); // 512 MiB total
  }
  peak_phys_b = std::max(peak_phys_b, process_physical_footprint_bytes());
  const auto trim_rel0 = std::chrono::steady_clock::now();
  sim_prefix_slabs.clear();
  const auto trim_rel1 = std::chrono::steady_clock::now();
  const double trim_cache_ms =
      std::chrono::duration<double, std::milli>(trim_rel1 - trim_rel0).count();
  (void)trim_t0;
  log_phase("trim_cache");

  // Exercise real 128K FP4-KV session size (~223 MB/session) across 12 sessions
  // through NvmeKvTier (disk I/O suspend & resume latency gate).
  DeepSeekV41Csa2Adapter dsv41_adapter(config);
  const std::size_t session_128k_bytes = static_cast<std::size_t>(
      dsv41_adapter.estimated_session_kv_bytes(KvStorageFormat::Fp4E2M1E4M3,
                                               131072U));
  const auto nvme_report =
      benchmark_128k_nvme_suspend_resume(nvme_dir, 12U, session_128k_bytes);
  peak_phys_b = std::max(peak_phys_b, process_physical_footprint_bytes());
  log_phase("nvme_128k_rotation");

  auto sum_segment_bytes = [](const MaterializedModel &m) -> std::uint64_t {
    std::uint64_t total = 0ULL;
    const std::uint64_t n = m.segment_count();
    for (std::uint64_t i = 0ULL; i < n; ++i) {
      total += m.segment(static_cast<std::uint32_t>(i)).size();
    }
    return total;
  };

  const auto snap = arbiter.snapshot();
  const double steady_gib = static_cast<double>(steady_phys_b) / kGiB;
  const double peak_gib = static_cast<double>(peak_phys_b) / kGiB;

  const bool gate_steady_ok = steady_gib <= 218.0;
  const bool gate_peak_ok = peak_gib <= 232.0;
  const bool gate_engram_ok = (engram_metal_bytes == 0ULL);
  const bool gate_trim_ok = (trim_cache_ms <= 100.0);
  const bool gate_nvme_ok = nvme_report.at("all_sub_100ms_p50").get<bool>();
  const bool passed = gate_steady_ok && gate_peak_ok && gate_engram_ok &&
                      gate_trim_ok && gate_nvme_ok;

  Json report{
      {"mode", "m5ultra-gate"},
      {"model_dir", model_dir.string()},
      {"passed", passed},
      {"model_metal_resident_bytes", sum_segment_bytes(model_weights)},
      {"mtp_metal_resident_bytes",
       mtp_weights.has_value() ? sum_segment_bytes(*mtp_weights) : 0ULL},
      {"engram_tables_count", engram_tables.size()},
      {"engram_metal_resident_bytes", engram_metal_bytes},
      {"engram_page_cache_reserve_gib",
       static_cast<double>(snap.engram_page_cache_reserve_bytes) / kGiB},
      {"steady_state_phys_footprint_bytes", steady_phys_b},
      {"steady_state_phys_footprint_gib", steady_gib},
      {"peak_phys_footprint_bytes", peak_phys_b},
      {"peak_phys_footprint_gib", peak_gib},
      {"trim_cache_ms", trim_cache_ms},
      {"nvme_128k_rotation", nvme_report},
      {"gates",
       {
           {"steady_phys_le_218_gib", gate_steady_ok},
           {"peak_phys_le_232_gib", gate_peak_ok},
           {"engram_metal_resident_zero", gate_engram_ok},
           {"trim_cache_le_100_ms", gate_trim_ok},
           {"nvme_128k_sub_100ms_p50", gate_nvme_ok},
       }},
  };

  if (!out_json_path.empty()) {
    std::filesystem::create_directories(out_json_path.parent_path());
    std::ofstream out(out_json_path);
    out << report.dump(2) << '\n';
  }
  std::cout << report.dump(2) << '\n';
  return passed ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    std::string mode = "unit";
    std::filesystem::path model_dir;
    std::filesystem::path lib_dir;
    std::filesystem::path nvme_dir;
    std::filesystem::path out_json;

    for (int i = 1; i < argc; ++i) {
      const std::string_view arg(argv[i]);
      if (arg == "--mode" && i + 1 < argc) {
        mode = argv[++i];
      } else if (arg == "--model-dir" && i + 1 < argc) {
        model_dir = argv[++i];
      } else if (arg == "--metallib-dir" && i + 1 < argc) {
        lib_dir = argv[++i];
      } else if (arg == "--nvme-dir" && i + 1 < argc) {
        nvme_dir = argv[++i];
      } else if (arg == "--out-json" && i + 1 < argc) {
        out_json = argv[++i];
      } else if (!arg.starts_with("--") && lib_dir.empty()) {
        lib_dir = arg;
      }
    }

    try {
      if (mode == "unit") {
        return run_unit_mode();
      }
      if (mode == "m5ultra-gate") {
        if (model_dir.empty()) {
          throw std::invalid_argument("--model-dir required for m5ultra-gate");
        }
        if (nvme_dir.empty()) {
          nvme_dir = std::filesystem::temp_directory_path() /
                     ("dsv41_stage6_nvme_" + std::to_string(::getpid()));
        }
        return run_m5ultra_gate(model_dir, lib_dir, nvme_dir, out_json);
      }
      throw std::invalid_argument("Unknown --mode: " + mode);
    } catch (const std::exception &ex) {
      std::cerr << "[dsv41_stage6_tests] FAILED: " << ex.what() << '\n';
      return 1;
    }
  }
}
