#include "affine_nax_cache.h"
#include "mxfp4_nax_cache.h"
#include "omlx_m5/artifact.h"
#include "omlx_m5/engine.h"
#include "omlx_m5/execution_contract.h"
#include "omlx_m5/kv_page_pool.h"
#include "omlx_m5/layer_schedule.h"
#include "omlx_m5/materialization.h"
#include "omlx_m5/metal.h"
#include "omlx_m5/model_config.h"
#include "omlx_m5/qwen_forward.h"
#include "silicon_tuning.h"
#include "spec_controller.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omlx::m5;
using Json = nlohmann::json;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

namespace {

void require(bool ok, std::string_view message) {
  if (!ok) {
    throw std::runtime_error("W2-TEST FAIL: " + std::string(message));
  }
}

struct ScopedEnv {
  std::string name;
  std::optional<std::string> previous;
  ScopedEnv(std::string key, const char *value) : name(std::move(key)) {
    if (const char *old = std::getenv(name.c_str())) {
      previous = std::string(old);
    }
    if (value != nullptr) {
      setenv(name.c_str(), value, 1);
    } else {
      unsetenv(name.c_str());
    }
  }
  ~ScopedEnv() {
    if (previous.has_value()) {
      setenv(name.c_str(), previous->c_str(), 1);
    } else {
      unsetenv(name.c_str());
    }
  }
};

std::string shell_quote(const std::filesystem::path &p) {
  std::string s = p.string();
  std::string out = "'";
  for (char c : s) {
    if (c == '\'') {
      out += "'\\''";
    } else {
      out.push_back(c);
    }
  }
  out.push_back('\'');
  return out;
}

void run_cmd(const std::string &cmd) {
  const int rc = std::system(cmd.c_str());
  if (rc != 0) {
    throw std::runtime_error("Subcommand failed (" + std::to_string(rc) +
                             "): " + cmd);
  }
}

std::vector<U32> make_tokens(U32 count, U32 seed_offset, U32 vocab) {
  std::vector<U32> out(count);
  for (U32 i = 0; i < count; ++i) {
    out[i] = (73U * (i + seed_offset) + 19U) % vocab;
  }
  return out;
}

Json test_silicon_tuning(const MetalContext &ctx,
                         const std::filesystem::path &repo_root,
                         const std::filesystem::path &tmp_dir) {
  const auto live = detail::resolve_silicon_tuning(ctx);
  require(live.gpu_cores >= 8U && !live.profile_id.empty(),
          "live SiliconTuningConfig invalid");

  // Verify all 8 official Apple M5 SKUs (Base 8/10, Pro 16/20, Max 32/40, Ultra 64/80).
  struct ExpectedSku {
    const char *cores_env;
    U32 cores;
    const char *profile_id;
    double nominal_bw;
    double bw_scale;
    double compute_scale;
    U32 split_kv_min_ctx;
    U32 split_kv_parts;
    U32 gdn_tb8;
    U32 split_k;
    U32 moe_nax;
    U32 dflash_k;
    U32 ane_chunk;
    double ane_bf16;
    double ane_w4a8;
    double ane_max_alpha;
  };
  const std::array<ExpectedSku, 8> expected_skus{{
      {"80", 80U, "apple-m5-ultra-80gpu", 1200.0, 1.0, 1.0, 2048U, 16U, 8U, 8U, 1U, 7U, 2048U, 0.10, 0.08, 0.30},
      {"64", 64U, "apple-m5-ultra-64gpu", 1200.0, 1.0, 0.80, 2048U, 12U, 8U, 8U, 1U, 7U, 2048U, 0.12, 0.10, 0.30},
      {"40", 40U, "apple-m5-max-40gpu", 614.0, 0.5117, 0.50, 2048U, 10U, 16U, 4U, 1U, 7U, 1024U, 0.10, 0.08, 0.30},
      {"32", 32U, "apple-m5-max-32gpu", 460.0, 0.3833, 0.40, 2048U, 8U, 16U, 4U, 1U, 7U, 1024U, 0.14, 0.11, 0.30},
      {"20", 20U, "apple-m5-pro-20gpu", 307.0, 0.2558, 0.25, 2048U, 5U, 32U, 2U, 1U, 7U, 1024U, 0.22, 0.16, 0.35},
      {"16", 16U, "apple-m5-pro-16gpu", 307.0, 0.2558, 0.20, 2048U, 4U, 32U, 2U, 1U, 7U, 1024U, 0.26, 0.20, 0.35},
      {"10", 10U, "apple-m5-10gpu", 153.0, 0.1275, 0.125, 4096U, 3U, 64U, 1U, 8U, 3U, 1024U, 0.28, 0.22, 0.35},
      {"8", 8U, "apple-m5-8gpu", 153.0, 0.1275, 0.10, 4096U, 2U, 64U, 1U, 8U, 3U, 1024U, 0.30, 0.24, 0.35},
  }};
  for (const auto &sku : expected_skus) {
    ScopedEnv env_cores("OMLX_M5_GPU_CORES", sku.cores_env);
    const auto cfg = detail::resolve_silicon_tuning(ctx);
    require(cfg.gpu_cores == sku.cores &&
                cfg.profile_id == sku.profile_id &&
                std::abs(cfg.nominal_bandwidth_gbs - sku.nominal_bw) < 1e-6 &&
                std::abs(cfg.bandwidth_scale_vs_ultra - sku.bw_scale) < 1e-4 &&
                std::abs(cfg.compute_scale_vs_ultra - sku.compute_scale) < 1e-4 &&
                cfg.split_kv_min_context == sku.split_kv_min_ctx &&
                cfg.split_kv_partitions == sku.split_kv_parts &&
                cfg.gdn_tb8_min_tokens == sku.gdn_tb8 &&
                cfg.linear_split_k_target_slices == sku.split_k &&
                cfg.moe_nax_min_tokens == sku.moe_nax &&
                cfg.dflash_draft_tokens == sku.dflash_k &&
                cfg.ane_default_chunk_tokens == sku.ane_chunk &&
                std::abs(cfg.ane_default_alpha_bf16 - sku.ane_bf16) < 1e-6 &&
                std::abs(cfg.ane_default_alpha_w4a8 - sku.ane_w4a8) < 1e-6 &&
                std::abs(cfg.ane_max_alpha - sku.ane_max_alpha) < 1e-6,
            std::string("SiliconTuningConfig mismatch for ") + sku.profile_id);
  }

  // Verify PrefillWorkspaceMode parsing & resolve_qwen_primary_workspace_rows across all 3 modes.
  {
    ScopedEnv env_chunk("OMLX_M5_PREFILL_CHUNK_SIZE", nullptr);
    require(std::string_view(to_string(PrefillWorkspaceMode::Performance)) == "performance" &&
                std::string_view(to_string(PrefillWorkspaceMode::Balanced)) == "balanced" &&
                std::string_view(to_string(PrefillWorkspaceMode::Memory)) == "memory",
            "PrefillWorkspaceMode to_string mismatch");
    require(try_parse_prefill_workspace_mode("PERFORMANCE") == PrefillWorkspaceMode::Performance &&
                try_parse_prefill_workspace_mode("balanced") == PrefillWorkspaceMode::Balanced &&
                try_parse_prefill_workspace_mode("Memory") == PrefillWorkspaceMode::Memory &&
                !try_parse_prefill_workspace_mode("invalid_ws").has_value(),
            "try_parse_prefill_workspace_mode mismatch");
    require(parse_prefill_workspace_mode("balanced") == PrefillWorkspaceMode::Balanced,
            "parse_prefill_workspace_mode failed");
    bool threw_ws = false;
    try {
      (void)parse_prefill_workspace_mode("bogus_ws_mode");
    } catch (const std::invalid_argument &) {
      threw_ws = true;
    }
    require(threw_ws, "parse_prefill_workspace_mode must throw on invalid value");

    // Dense (sparse_moe=false): Performance=2048, Balanced=1024, Memory=512
    require(resolve_qwen_primary_workspace_rows(8192U, false, false, PrefillWorkspaceMode::Performance) == 2048U &&
                resolve_qwen_primary_workspace_rows(8192U, false, false, PrefillWorkspaceMode::Balanced) == 1024U &&
                resolve_qwen_primary_workspace_rows(8192U, false, false, PrefillWorkspaceMode::Memory) == 512U,
            "resolve_qwen_primary_workspace_rows Dense mode mismatch");
    // Sparse MoE (sparse_moe=true): Performance=4096, Balanced=2048, Memory=1024
    require(resolve_qwen_primary_workspace_rows(8192U, false, true, PrefillWorkspaceMode::Performance) == 4096U &&
                resolve_qwen_primary_workspace_rows(8192U, false, true, PrefillWorkspaceMode::Balanced) == 2048U &&
                resolve_qwen_primary_workspace_rows(8192U, false, true, PrefillWorkspaceMode::Memory) == 1024U,
            "resolve_qwen_primary_workspace_rows MoE mode mismatch");
    // inspect_tensors caps at 1024U without inflating Memory mode; max_context clamps cleanly
    require(resolve_qwen_primary_workspace_rows(8192U, true, false, PrefillWorkspaceMode::Performance) == 1024U &&
                resolve_qwen_primary_workspace_rows(8192U, true, false, PrefillWorkspaceMode::Memory) == 512U &&
                resolve_qwen_primary_workspace_rows(256U, false, false, PrefillWorkspaceMode::Performance) == 256U,
            "resolve_qwen_primary_workspace_rows inspect/context clamp mismatch");
    require(resolve_qwen_primary_workspace_rows(16384U, false, true, PrefillWorkspaceMode::Performance, true) == 8192U &&
                resolve_qwen_primary_workspace_rows(16384U, false, true, PrefillWorkspaceMode::Balanced, true) == 2048U,
            "resolve_qwen_primary_workspace_rows 8K Flash-Next mode mismatch");
    {
      ScopedEnv env_no_8k("OMLX_M5_DISABLE_PREFILL_CHUNK_8K", nullptr);
      QwenModelConfig fn_cfg{};
      fn_cfg.is_qwen4_exp = true;
      fn_cfg.hidden_size = 2560;
      fn_cfg.num_experts = 512;
      require(qwen_allow_8k_prefill_workspace(fn_cfg, 256ULL << 30),
              "qwen_allow_8k_prefill_workspace must be true for Flash-Next at 256 GiB");
      require(!qwen_allow_8k_prefill_workspace(fn_cfg, 128ULL << 30),
              "qwen_allow_8k_prefill_workspace must be false at 128 GiB");
      QwenModelConfig q35b_cfg = fn_cfg;
      q35b_cfg.hidden_size = 2048;
      q35b_cfg.num_experts = 256;
      require(!qwen_allow_8k_prefill_workspace(q35b_cfg, 256ULL << 30),
              "qwen_allow_8k_prefill_workspace must exclude Qwen4-35B-A3B");
    }
  }

  const auto custom_json = tmp_dir / "custom_dispatch_table.json";
  {
    std::ofstream out(custom_json);
    out << Json({{"profile_id", "apple-m5-ultra-64gpu"},
                 {"dispatch_policies",
                  {{"attention", {{"split_kv_min_context", 1792}}},
                   {"gdn_prefill", {{"tb8_min_tokens", 8}}},
                   {"moe_routing", {{"prefill_nax_min_tokens", 1}}}}}})
               .dump(2);
  }
  {
    ScopedEnv env_cores("OMLX_M5_GPU_CORES", "64");
    ScopedEnv env_tbl("OMLX_M5_STATIC_DISPATCH_TABLE",
                      custom_json.string().c_str());
    const auto loaded = detail::resolve_silicon_tuning(ctx);
    require(loaded.profile_id == "apple-m5-ultra-64gpu" &&
                loaded.split_kv_min_context == 1792U &&
                loaded.loaded_from_json,
            "JSON static dispatch table override failed");
  }

  auto repo_table =
      repo_root / "tests/fixtures/m5-static-dispatch-table-apple-m5-ultra-64gpu-v1.json";
  if (!std::filesystem::is_regular_file(repo_table)) {
    repo_table =
        repo_root / "docs/backend/m5-static-dispatch-table-apple-m5-ultra-64gpu-v1.json";
  }
  bool repo_table_checked = false;
  if (std::filesystem::is_regular_file(repo_table)) {
    ScopedEnv env_cores("OMLX_M5_GPU_CORES", "64");
    const auto loaded = detail::resolve_silicon_tuning(ctx, repo_table);
    require(loaded.loaded_from_json,
            "repo static dispatch table JSON failed to parse");
    repo_table_checked = true;
  }
  require(repo_table_checked, "repo static dispatch table JSON missing");

  // Verify omlx-m5-silicon-calibration-v1 loading, SKU isolation, and split-K scaling.
  const auto custom_cal = tmp_dir / "apple-m5-max-40gpu.json";
  {
    std::ofstream out(custom_cal);
    out << Json({{"schema", "omlx-m5-silicon-calibration-v1"},
                 {"profile_id", "apple-m5-max-40gpu"},
                 {"measured_hardware_constants",
                  {{"icb_safe_weight_segment_bytes", 1073741824ULL}}},
                 {"measured_dispatch_overrides",
                  {{"attention_split_kv_min_context", 4096},
                   {"attention_split_kv_partitions", 8},
                   {"gdn_prefill_tb8_min_tokens", 16},
                   {"linear_nax_min_tokens", 1},
                   {"linear_split_k_target_slices", 4},
                   {"moe_prefill_nax_min_tokens", 8},
                   {"dflash2_draft_tokens", 5}}}})
               .dump(2);
  }
  {
    ScopedEnv env_cores("OMLX_M5_GPU_CORES", "40");
    ScopedEnv env_cal("OMLX_M5_SILICON_CALIBRATION_FILE",
                      custom_cal.string().c_str());
    const auto loaded = detail::resolve_silicon_tuning(ctx);
    require(loaded.loaded_from_json &&
                loaded.profile_id == "apple-m5-max-40gpu" &&
                loaded.linear_split_k_target_slices == 4U &&
                loaded.split_kv_min_context == 4096U &&
                loaded.split_kv_partitions == 8U &&
                loaded.dflash_draft_tokens == 5U &&
                loaded.max_weight_segment_bytes == 1073741824ULL,
            "omlx-m5-silicon-calibration-v1 load failed");
    require(detail::forward::mxfp4_nax_split_k(
                5120U, 5120U, loaded.linear_split_k_target_slices) == 4U &&
                detail::forward::mxfp4_nax_split_k(
                    248320U, 5120U, loaded.linear_split_k_target_slices) == 2U &&
                detail::forward::affine_nax_split_k(
                    5120U, 5120U, loaded.linear_split_k_target_slices) == 4U,
            "split_k scaling from linear_split_k_target_slices failed");
  }
  {
    // Strict SKU isolation: 40-GPU calibration file must NOT apply to 80-GPU profile.
    ScopedEnv env_cores("OMLX_M5_GPU_CORES", "80");
    ScopedEnv env_cal("OMLX_M5_SILICON_CALIBRATION_FILE",
                      custom_cal.string().c_str());
    const auto isolated = detail::resolve_silicon_tuning(ctx);
    require(!isolated.loaded_from_json &&
                isolated.profile_id == "apple-m5-ultra-80gpu" &&
                isolated.linear_split_k_target_slices == 8U,
            "calibration SKU isolation failed");
  }
  {
    const auto cal_64 =
        repo_root / "docs/backend/silicon-calibrations/apple-m5-ultra-64gpu.json";
    const auto cal_80 =
        repo_root / "docs/backend/silicon-calibrations/apple-m5-ultra-80gpu.json";
    if (std::filesystem::is_regular_file(cal_64)) {
      ScopedEnv env_cores("OMLX_M5_GPU_CORES", "64");
      const auto t64 = detail::resolve_silicon_tuning(ctx, cal_64);
      require(t64.loaded_from_json && t64.moe_nax_min_tokens == 1U,
              "apple-m5-ultra-64gpu.json must keep moe_nax_min_tokens == 1");
    }
    if (std::filesystem::is_regular_file(cal_80)) {
      ScopedEnv env_cores("OMLX_M5_GPU_CORES", "80");
      const auto t80 = detail::resolve_silicon_tuning(ctx, cal_80);
      require(t80.loaded_from_json && t80.moe_nax_min_tokens == 1U,
              "apple-m5-ultra-80gpu.json must keep moe_nax_min_tokens == 1");
    }
  }

  // Verify Q3 affine quantization is accepted in model_config.cpp.
  {
    const auto q3_cfg_path = tmp_dir / "q3_model_config.json";
    {
      std::ofstream out(q3_cfg_path);
      out << Json({{"text_config",
                    {{"hidden_size", 512},
                     {"intermediate_size", 1024},
                     {"num_hidden_layers", 2},
                     {"num_attention_heads", 4},
                     {"num_key_value_heads", 2},
                     {"head_dim", 128},
                     {"vocab_size", 1024},
                     {"max_position_embeddings", 4096},
                     {"rms_norm_eps", 1e-6},
                     {"rope_theta", 10000.0},
                     {"linear_num_key_heads", 2},
                     {"linear_num_value_heads", 4},
                     {"linear_key_head_dim", 128},
                     {"linear_value_head_dim", 128},
                     {"linear_conv_kernel_dim", 4},
                     {"layer_types",
                      {"linear_attention", "full_attention"}}}},
                   {"quantization",
                    {{"bits", 3}, {"group_size", 128}, {"mode", "affine"}}}})
                 .dump(2);
    }
    const auto parsed_q3 = load_qwen_model_config(q3_cfg_path);
    require(parsed_q3.default_quantization.bits == 3 &&
                parsed_q3.default_quantization.group_size == 128 &&
                parsed_q3.default_quantization.mode == "affine",
            "model_config.cpp failed to accept affine bits=3");
  }

  return {{"live_profile", live.profile_id},
          {"live_gpu_cores", live.gpu_cores},
          {"repo_table_checked", repo_table_checked},
          {"passed", true}};
}

Json test_qda_q3_g128_and_pretile(const std::filesystem::path &qwen_fixtures,
                                  const std::filesystem::path &libs,
                                  const std::filesystem::path &python_exe,
                                  const std::filesystem::path &repo_root,
                                  const std::filesystem::path &tmp_dir) {
  const auto affine_src = qwen_fixtures / "affine/source";
  const auto mxfp4_src = qwen_fixtures / "mxfp4/source";
  const auto tool = repo_root / "tools/m5_artifact.py";

  const auto qda_recipe = tmp_dir / "qda_recipe_3_6bpw.json";
  const auto qda_art_untiled = tmp_dir / "qda_q3_untiled.omlxm5";
  const auto qda_art_pretiled = tmp_dir / "qda_q3_pretiled.omlxm5";
  const auto mx_art_untiled = qwen_fixtures / "mxfp4/model.omlxm5";
  const auto mx_art_pretiled = tmp_dir / "mxfp4_pretiled.omlxm5";

  // 1. Dequantize the small Qwen fixture into a clean BF16 checkpoint in tmp_dir,
  // run `qda-search` CLI, ensure both q3_g64 and q3_g128 are present, and emit
  // both untiled and `--nax-pretile` oQe artifacts + pretiled MXFP4!
  const auto bf16_src = tmp_dir / "bf16_src";
  const auto py_driver = tmp_dir / "run_qda_prep.py";
  {
    std::ofstream py(py_driver);
    py << R"PY(
import json, pathlib, struct, sys
import numpy as np

repo = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(repo / "tools"))
import m5_artifact as ma

aff_art = pathlib.Path(sys.argv[2])
aff_cfg_path = pathlib.Path(sys.argv[3])
bf16_dir = pathlib.Path(sys.argv[4])
bf16_dir.mkdir(parents=True, exist_ok=True)

cfg = json.loads(aff_cfg_path.read_text())
cfg.pop("quantization", None)
(bf16_dir / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True))

_, manifest = ma.read_artifact(aff_art, False)
obj_by_name = {item["name"]: item for item in manifest["objects"]}
src = ma.SafeTensorSource(aff_cfg_path.parent, None)
tensors = {}
try:
    for name, info in sorted(src.tensors.items()):
        if name.endswith((".scales", ".biases")):
            continue
        if info.dtype == "BF16":
            v = src.view(name)
            tensors[name] = ("BF16", info.shape, bytes(v))
            v.release()
            continue
        mname = name[:-len(".weight")] if name.endswith(".weight") else name
        item = obj_by_name[mname]
        shape = tuple(int(x) for x in item["shape"])
        rows_n = int(np.prod(shape[:-1]))
        cols_n = shape[-1]
        rows = [ma.decode_artifact_row(aff_art, manifest, mname, r, 0, cols_n) for r in range(rows_n)]
        arr = np.asarray(rows, dtype=np.float32).reshape(shape)
        tensors[name] = ("BF16", shape, ma._float32_to_bf16_u16(arr).tobytes())
finally:
    src.close()

hdr = {}
chunks = []
off = 0
for k_name, (dt, shp, raw) in tensors.items():
    hdr[k_name] = {"dtype": dt, "shape": list(shp), "data_offsets": [off, off + len(raw)]}
    chunks.append(raw)
    off += len(raw)
hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
pad = (-len(hb)) % 8
if pad:
    hb += b" " * pad
with (bf16_dir / "model.safetensors").open("wb") as f:
    f.write(struct.pack("<Q", len(hb)))
    f.write(hb)
    for c in chunks:
        f.write(c)
)PY";
  }
  run_cmd(shell_quote(python_exe) + " " + shell_quote(py_driver) + " " +
          shell_quote(repo_root) + " " +
          shell_quote(qwen_fixtures / "affine/model.omlxm5") + " " +
          shell_quote(affine_src / "config.json") + " " +
          shell_quote(bf16_src));

  run_cmd(shell_quote(python_exe) + " " + shell_quote(tool) +
          " qda-search --source " + shell_quote(bf16_src) +
          " --output-recipe " + shell_quote(qda_recipe) +
          " --target-bpw 3.55 --head-max-bits 4 --min-bits 3 >/dev/null");
  require(std::filesystem::is_regular_file(qda_recipe),
          "qda-search did not emit recipe JSON");

  Json recipe_doc;
  {
    std::ifstream in(qda_recipe);
    in >> recipe_doc;
  }
  require(recipe_doc.at("schema") == "omlx-qda-recipe-v1" &&
              recipe_doc.at("effective_bpw").get<double>() <= 4.0,
          "qda recipe schema check");

  // Ensure both q3_g64 and q3_g128 are explicitly exercised in the oQe artifacts.
  bool saw_q3_g128 = false;
  for (auto &[mname, spec] : recipe_doc.at("quantization").items()) {
    if (!spec.is_object())
      continue;
    if (spec.value("bits", 0) == 3 && spec.value("group_size", 0) == 128) {
      saw_q3_g128 = true;
    }
    if (mname.find("self_attn.v_proj") != std::string::npos) {
      spec["bits"] = 3;
      spec["group_size"] = 64;
    }
  }
  require(saw_q3_g128, "qda-search at 3.55 bpw did not assign any q3_g128 layer");
  const auto patched_recipe = tmp_dir / "qda_recipe_q3_mixed.json";
  {
    std::ofstream out(patched_recipe);
    out << recipe_doc.dump(2);
  }

  const auto py_emit = tmp_dir / "run_oqe_emit.py";
  {
    std::ofstream py(py_emit);
    py << R"PY(
import json, pathlib, sys
repo = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(repo / "tools"))
import m5_artifact as ma

bf16_dir = pathlib.Path(sys.argv[2])
recipe = json.loads(pathlib.Path(sys.argv[3]).read_text())
ma.quantize_source_with_recipe_to_artifact(bf16_dir, recipe, pathlib.Path(sys.argv[4]), "test/qda-q3", nax_pretile=False)
ma.quantize_source_with_recipe_to_artifact(bf16_dir, recipe, pathlib.Path(sys.argv[5]), "test/qda-q3", nax_pretile=True)
)PY";
  }
  run_cmd(shell_quote(python_exe) + " " + shell_quote(py_emit) + " " +
          shell_quote(repo_root) + " " + shell_quote(bf16_src) + " " +
          shell_quote(patched_recipe) + " " + shell_quote(qda_art_untiled) +
          " " + shell_quote(qda_art_pretiled));
  run_cmd(shell_quote(python_exe) + " " + shell_quote(tool) +
          " pretile --artifact-version 1 --input " + shell_quote(mx_art_untiled) +
          " --output " + shell_quote(mx_art_pretiled) + " >/dev/null");

  // 3. Open with parallel SHA-256 verification and verify decode_weight_row 0-ULP match!
  const auto art_u = ArtifactModel::open(qda_art_untiled, true);
  const auto art_p = ArtifactModel::open(qda_art_pretiled, true);
  require(art_u.objects().size() == art_p.objects().size(),
          "untiled vs pretiled object count mismatch");
  U32 pretiled_q3_objects = 0;
  for (std::size_t idx = 0; idx < art_u.objects().size(); ++idx) {
    const auto &ou = art_u.objects()[idx];
    const auto &op = art_p.objects()[idx];
    if (op.layout == "oq_nax_tiled_g64_v1") {
      if (op.format.starts_with("oq_affine_q3_")) {
        ++pretiled_q3_objects;
      }
      const auto row_u = art_u.decode_weight_row(ou, 0, 0, ou.shape.back());
      const auto row_p = art_p.decode_weight_row(op, 0, 0, op.shape.back());
      require(row_u == row_p,
              "decode_weight_row mismatch between untiled and pretiled " +
                  op.name);
    }
  }
  require(pretiled_q3_objects > 0, "no pre-tiled q3 objects produced");

  // 4. Forward parity + Bug #1 test (Legacy + OMLX_M5_T_DOMAIN_DISPATCH=1 on pre-tiled artifacts!).
  const auto cfg_aff = load_qwen_model_config(affine_src / "config.json");
  auto ctx = MetalContext::create();
  const auto w_u =
      materialize_model(art_u, plan_model_materialization(art_u, ctx), ctx);
  const auto w_p =
      materialize_model(art_p, plan_model_materialization(art_p, ctx), ctx);
  const auto cat_u = build_qwen_layer_catalog(art_u, cfg_aff, 512, 64);
  const auto cat_p = build_qwen_layer_catalog(art_p, cfg_aff, 512, 64);

  {
    ScopedEnv env_td("OMLX_M5_T_DOMAIN_DISPATCH", "1");
    // Bug #1 check on pre-tiled affine (q3_g64 + q3_g128 + q4_g128) under Legacy policy!
    QwenForward fwd_legacy_u(ctx, w_u, cat_u, cfg_aff, 512, libs, {}, false,
                             false, std::nullopt, false, false,
                             std::nullopt, LinearNumericPolicy::Legacy);
    QwenForward fwd_legacy_p(ctx, w_p, cat_p, cfg_aff, 512, libs, {}, false,
                             false, std::nullopt, false, false,
                             std::nullopt, LinearNumericPolicy::Legacy);
    for (U32 width : {1U, 8U, 12U, 24U}) {
      fwd_legacy_u.reset();
      fwd_legacy_p.reset();
      const auto toks = make_tokens(width, width * 5U, U32(cfg_aff.vocab_size));
      const auto ru = fwd_legacy_u.run(toks, {}, true);
      const auto rp = fwd_legacy_p.run(toks, {}, true);
      require(ru.logits == rp.logits && ru.hidden == rp.hidden &&
                  ru.token == rp.token,
              "untiled vs pretiled q3/g128 Legacy forward mismatch at T=" +
                  std::to_string(width));
    }

    // Also check RowExactPortableV1 + PositionCoupledV1!
    GpuSamplingOptions coupled_samp{.temperature = 0.7f,
                                    .top_k = 16,
                                    .top_p = 0.9f,
                                    .seed = 42,
                                    .contract = SamplingContract::PositionCoupledV1};
    QwenForward fwd_exact_u(ctx, w_u, cat_u, cfg_aff, 512, libs, {}, false,
                            false, std::nullopt, false, false,
                            std::nullopt,
                            LinearNumericPolicy::RowExactPortableV1,
                            SamplingContract::PositionCoupledV1,
                            AttentionNumericPolicy::RowExactV1);
    QwenForward fwd_exact_p(ctx, w_p, cat_p, cfg_aff, 512, libs, {}, false,
                            false, std::nullopt, false, false,
                            std::nullopt,
                            LinearNumericPolicy::RowExactPortableV1,
                            SamplingContract::PositionCoupledV1,
                            AttentionNumericPolicy::RowExactV1);
    const auto prompt12 = make_tokens(12U, 3U, U32(cfg_aff.vocab_size));
    const auto eu = fwd_exact_u.run(prompt12, coupled_samp, true);
    const auto ep = fwd_exact_p.run(prompt12, coupled_samp, true);
    require(eu.logits == ep.logits && eu.token == ep.token,
            "untiled vs pretiled q3/g128 RowExact T=12 mismatch");

    // Bug #1 check on pre-tiled MXFP4 under Legacy + T_DOMAIN_DISPATCH=1!
    const auto cfg_mx = load_qwen_model_config(mxfp4_src / "config.json");
    const auto art_mx_u = ArtifactModel::open(mx_art_untiled, true);
    const auto art_mx_p = ArtifactModel::open(mx_art_pretiled, true);
    const auto w_mx_u = materialize_model(
        art_mx_u, plan_model_materialization(art_mx_u, ctx), ctx);
    const auto w_mx_p = materialize_model(
        art_mx_p, plan_model_materialization(art_mx_p, ctx), ctx);
    const auto cat_mx_u = build_qwen_layer_catalog(art_mx_u, cfg_mx, 512, 64);
    const auto cat_mx_p = build_qwen_layer_catalog(art_mx_p, cfg_mx, 512, 64);
    QwenForward mx_leg_u(ctx, w_mx_u, cat_mx_u, cfg_mx, 512, libs, {}, false,
                         false, std::nullopt, false, false, std::nullopt,
                         LinearNumericPolicy::Legacy);
    QwenForward mx_leg_p(ctx, w_mx_p, cat_mx_p, cfg_mx, 512, libs, {}, false,
                         false, std::nullopt, false, false, std::nullopt,
                         LinearNumericPolicy::Legacy);
    for (U32 width : {1U, 8U, 12U}) {
      mx_leg_u.reset();
      mx_leg_p.reset();
      const auto toks = make_tokens(width, 91U + width, U32(cfg_mx.vocab_size));
      const auto rmu = mx_leg_u.run(toks, {}, true);
      const auto rmp = mx_leg_p.run(toks, {}, true);
      require(rmu.logits == rmp.logits && rmu.token == rmp.token,
              "MXFP4 pretiled Legacy Bug #1 check mismatch at T=" +
                  std::to_string(width));
    }
  }

  return {{"pretiled_q3_objects", pretiled_q3_objects},
          {"effective_bpw", recipe_doc.at("effective_bpw")},
          {"passed", true}};
}

Json test_memory_squeeze_and_packed_batch(
    const std::filesystem::path &qwen_fixtures,
    const std::filesystem::path &libs) {
  const auto root = qwen_fixtures / "affine";
  const auto cfg = load_qwen_model_config(root / "source/config.json");
  const auto artifact = ArtifactModel::open(root / "model.omlxm5", true);
  auto ctx = MetalContext::create();
  const auto weights =
      materialize_model(artifact, plan_model_materialization(artifact, ctx), ctx);
  const auto layers = build_qwen_layer_catalog(artifact, cfg, 1024, 64);
  const std::array<U32, 2> taps{0, 1};

  // 1. Memory squeeze invariants: zero `.scratch`, capped 4096-row feature_history, 16-row secondary slot!
  const auto plan_64k_primary = plan_qwen_forward_memory(
      cfg, 65536U, 2U, false, true, false, true, true, false, 0U, 1024U, false);
  const auto plan_64k_secondary = plan_qwen_forward_memory(
      cfg, 65536U, 2U, false, true, false, true, true, false, 0U, 16U, true);
  for (const auto &b : plan_64k_primary.buffers) {
    require(b.name.find(".scratch") == std::string::npos,
            "dead GDN .scratch buffer still allocated: " + b.name);
  }
  require(plan_64k_primary.feature_ring_rows == 4096U,
          "64K context feature_ring_rows did not cap at 4096");
  require(plan_64k_secondary.workspace_bytes * 5ULL <
              plan_64k_primary.workspace_bytes,
          "16-row secondary slot workspace did not shrink as expected");
  require(plan_64k_secondary.state_bytes * 2ULL <
              plan_64k_primary.state_bytes,
          "affine4_g128 KV did not shrink state_bytes by >2x");

  // 2. Construct B=3 slots (slot0 primary + slot1, slot2 secondary sharing slot0's 1024-row workspace)
  // and 3 standalone 1024-row oracle programs!
  GpuSamplingOptions samp{.temperature = 0.6f,
                          .top_k = 16,
                          .top_p = 0.95f,
                          .seed = 1234,
                          .contract = SamplingContract::PositionCoupledV1};

  QwenForward slot0(ctx, weights, layers, cfg, 1024, libs, taps, false, true, std::nullopt, false, true, std::nullopt,
                    LinearNumericPolicy::RowExactPortableV1,
                    SamplingContract::PositionCoupledV1,
                    AttentionNumericPolicy::RowExactV1, false, "bf16", nullptr);
  QwenForward slot1(ctx, weights, layers, cfg, 1024, libs, taps, false, true, std::nullopt, false, true, std::nullopt,
                    LinearNumericPolicy::RowExactPortableV1,
                    SamplingContract::PositionCoupledV1,
                    AttentionNumericPolicy::RowExactV1, false, "bf16", &slot0);
  QwenForward slot2(ctx, weights, layers, cfg, 1024, libs, taps, false, true, std::nullopt, false, true, std::nullopt,
                    LinearNumericPolicy::RowExactPortableV1,
                    SamplingContract::PositionCoupledV1,
                    AttentionNumericPolicy::RowExactV1, false, "bf16", &slot0);
  require(slot1.memory_plan().workspace_rows == 16U &&
              slot0.memory_plan().workspace_rows == 1024U,
          "secondary slot workspace_rows mismatch");

  QwenForward solo0(ctx, weights, layers, cfg, 1024, libs, taps, false, true, std::nullopt, false, true, std::nullopt,
                    LinearNumericPolicy::RowExactPortableV1,
                    SamplingContract::PositionCoupledV1,
                    AttentionNumericPolicy::RowExactV1);
  QwenForward solo1(ctx, weights, layers, cfg, 1024, libs, taps, false, true, std::nullopt, false, true, std::nullopt,
                    LinearNumericPolicy::RowExactPortableV1,
                    SamplingContract::PositionCoupledV1,
                    AttentionNumericPolicy::RowExactV1);
  QwenForward solo2(ctx, weights, layers, cfg, 1024, libs, taps, false, true, std::nullopt, false, true, std::nullopt,
                    LinearNumericPolicy::RowExactPortableV1,
                    SamplingContract::PositionCoupledV1,
                    AttentionNumericPolicy::RowExactV1);

  // Prefill heterogeneous lengths: 19, 73 (>16 rows on secondary slot1!), 131 (>16 rows on secondary slot2!)
  const auto p0 = make_tokens(19U, 1U, U32(cfg.vocab_size));
  const auto p1 = make_tokens(73U, 200U, U32(cfg.vocab_size));
  const auto p2 = make_tokens(131U, 400U, U32(cfg.vocab_size));

  const auto r_s0 = slot0.run(p0, samp);
  const auto r_s1 = slot1.run(p1, samp); // delegates 73-tok prefill via slot0!
  const auto r_s2 = slot2.run(p2, samp); // delegates 131-tok prefill via slot0!
  const auto r_o0 = solo0.run(p0, samp);
  const auto r_o1 = solo1.run(p1, samp);
  const auto r_o2 = solo2.run(p2, samp);
  require(r_s0.token == r_o0.token && r_s1.token == r_o1.token &&
              r_s2.token == r_o2.token,
          "secondary 16-row delegated prefill token mismatch");
  require(slot1.read_last_logits_bf16() == solo1.read_last_logits_bf16() &&
              slot2.read_last_logits_bf16() == solo2.read_last_logits_bf16(),
          "secondary 16-row delegated prefill last_logits mismatch");
  require(slot1.inspect_recurrent_state() == solo1.inspect_recurrent_state() &&
              slot2.inspect_recurrent_state() == solo2.inspect_recurrent_state(),
          "secondary 16-row delegated prefill recurrent state mismatch");

  // 3. Cross-slot `run_packed_batch` AR parity (heterogeneous widths {1, 3, 2})!
  const auto ar0 = make_tokens(1U, 700U, U32(cfg.vocab_size));
  const auto ar1 = make_tokens(3U, 710U, U32(cfg.vocab_size));
  const auto ar2 = make_tokens(2U, 720U, U32(cfg.vocab_size));
  const std::array<PackedSlotSlice, 3> ar_slices{{
      {&slot0, 0U, ar0, samp, false},
      {&slot1, 1U, ar1, samp, false},
      {&slot2, 2U, ar2, samp, false},
  }};
  const auto packed_ar = slot0.run_packed_batch(ar_slices, true);
  require(packed_ar.slot_results.size() == 3U, "packed AR slot count");
  (void)solo0.run(ar0, samp);
  (void)solo1.run(ar1, samp);
  (void)solo2.run(ar2, samp);
  require(slot0.batch_logits_buffer().read() ==
                  solo0.read_last_logits_bf16() &&
              slot1.batch_logits_buffer().read() ==
                  solo1.read_last_logits_bf16() &&
              slot2.batch_logits_buffer().read() ==
                  solo2.read_last_logits_bf16(),
          "run_packed_batch AR batch_logits 0-ULP mismatch");
  require(slot0.read_last_logits_bf16() == solo0.read_last_logits_bf16() &&
              slot1.read_last_logits_bf16() == solo1.read_last_logits_bf16() &&
              slot2.read_last_logits_bf16() == solo2.read_last_logits_bf16(),
          "run_packed_batch AR read_last_logits_bf16 0-ULP mismatch");
  require(slot0.inspect_recurrent_state() == solo0.inspect_recurrent_state() &&
              slot1.inspect_recurrent_state() == solo1.inspect_recurrent_state() &&
              slot2.inspect_recurrent_state() == solo2.inspect_recurrent_state(),
          "run_packed_batch AR recurrent state mismatch");

  // 4. Cross-slot `run_packed_batch` speculative `verify` parity ({4, 8, 5}) + `commit_prefix` ({2, 5, 0})!
  const auto vf0 = make_tokens(4U, 800U, U32(cfg.vocab_size));
  const auto vf1 = make_tokens(8U, 810U, U32(cfg.vocab_size));
  const auto vf2 = make_tokens(5U, 820U, U32(cfg.vocab_size));
  const std::array<PackedSlotSlice, 3> vf_slices{{
      {&slot0, 0U, vf0, samp, true},
      {&slot1, 1U, vf1, samp, true},
      {&slot2, 2U, vf2, samp, true},
  }};
  (void)slot0.run_packed_batch(vf_slices, true);
  (void)solo0.verify(vf0, samp);
  (void)solo1.verify(vf1, samp);
  (void)solo2.verify(vf2, samp);
  require(slot0.read_logits(4U) == solo0.read_logits(4U) &&
              slot1.read_logits(8U) == solo1.read_logits(8U) &&
              slot2.read_logits(5U) == solo2.read_logits(5U),
          "run_packed_batch verify logits 0-ULP mismatch");

  (void)slot0.commit_prefix(2U);
  (void)slot1.commit_prefix(5U);
  (void)slot2.commit_prefix(0U);
  (void)solo0.commit_prefix(2U);
  (void)solo1.commit_prefix(5U);
  (void)solo2.commit_prefix(0U);

  const auto next_tok = make_tokens(1U, 950U, U32(cfg.vocab_size));
  require(slot0.run(next_tok, samp, true).logits ==
                  solo0.run(next_tok, samp, true).logits &&
              slot1.run(next_tok, samp, true).logits ==
                  solo1.run(next_tok, samp, true).logits &&
              slot2.run(next_tok, samp, true).logits ==
                  solo2.run(next_tok, samp, true).logits,
          "post-packed-verify commit continuation logits mismatch");

  // 5. Cross-slot `restore_shared` parity: checkpoint on slot0 -> restore_shared into slot2!
  const U64 prev_epoch = slot2.feature_epoch();
  auto ckpt = slot0.checkpoint();
  slot2.reset();
  slot2.restore_shared(ckpt, &slot0);
  require(slot2.feature_epoch() > prev_epoch &&
              slot2.position() == slot0.position(),
          "restore_shared did not advance feature_epoch or restore position");
  const auto cont_tok = make_tokens(3U, 999U, U32(cfg.vocab_size));
  const auto out0 = slot0.run(cont_tok, samp, true);
  const auto out2 = slot2.run(cont_tok, samp, true);
  require(out0.logits == out2.logits && out0.token == out2.token &&
              slot0.inspect_recurrent_state() == slot2.inspect_recurrent_state(),
          "restore_shared cross-slot continuation diverged from source slot");
  slot0.release(ckpt);

  return {{"primary_ws_bytes", plan_64k_primary.workspace_bytes},
          {"secondary_ws_bytes", plan_64k_secondary.workspace_bytes},
          {"passed", true}};
}

Json test_spec_controller_and_native_e2e(
    const std::filesystem::path &qwen_fixtures,
    const std::filesystem::path &dflash_fixtures,
    const std::filesystem::path &libs) {
  // 1. Unit test AdaptiveSpecController (MoE unique-expert coupon-collector + SpecSearch gating).
  const double u1 = detail::AdaptiveSpecController::expected_unique_experts(256, 8, 1);
  const double u8 = detail::AdaptiveSpecController::expected_unique_experts(256, 8, 8);
  const double u32 = detail::AdaptiveSpecController::expected_unique_experts(256, 8, 32);
  require(std::abs(u1 - 8.0) < 1e-6 && u8 > 40.0 && u8 < 50.0 &&
              u32 > 125.0 && u32 < 145.0,
          "MoE unique-expert formula out of calibrated H1-M range");

  detail::AdaptiveSpecController moe_ctrl(detail::SpecControllerConfig{
      .mode = detail::SpecSearchMode::On,
      .max_draft_tokens = 7,
      .max_slots = 4,
      .hidden_size = 2048,
      .num_layers = 40,
      .full_attn_layers = 10,
      .num_experts = 256,
      .experts_per_token = 8,
      .warmup_rounds = 2,
  });
  // Feed low-acceptance rounds on slot 0 -> should gate to K=0 and then emit periodic K=1 probe.
  for (U32 r = 0; r < 6; ++r) {
    moe_ctrl.observe_round(0, 7, 0, true, 5.5, 9.0, 0.8, 8);
  }
  const auto gated_dec = moe_ctrl.select_single_depth({0, 7, 512});
  require(gated_dec.k == 0 && gated_dec.gated,
          "AdaptiveSpecController failed to gate 0%-acceptance MoE stream");

  // Dense 27B DFlash2 B=4 reasoning (~38% acceptance) must stay full K=7 in
  // Auto mode (no false adaptive_gate cliff), and On mode joint lookahead must
  // not get trapped below the M=16->32 NAX band cliff.
  detail::AdaptiveSpecController dense_b4_auto(detail::SpecControllerConfig{
      .mode = detail::SpecSearchMode::Auto,
      .max_draft_tokens = 7,
      .max_slots = 4,
      .hidden_size = 5120,
      .num_layers = 64,
      .full_attn_layers = 16,
      .warmup_rounds = 2,
  });
  for (U32 r = 0; r < 8; ++r) {
    for (U32 s = 0; s < 4; ++s) {
      dense_b4_auto.observe_round(s, 7, 2, true, 6.5, 32.0, 0.8, 32);
    }
  }
  const std::array<detail::SpecSlotQuery, 4> b4_queries{{
      {0, 7, 512},
      {1, 7, 512},
      {2, 7, 512},
      {3, 7, 512},
  }};
  const auto b4_auto_decs = dense_b4_auto.select_batch_depths(b4_queries);
  require(b4_auto_decs.size() == 4 &&
              std::all_of(b4_auto_decs.begin(), b4_auto_decs.end(),
                          [](const auto &d) { return d.k == 7 && !d.gated; }),
          "Dense B=4 DFlash2 Auto mode falsely gated reasoning streams");

  const std::array<detail::SpecSlotQuery, 4> b4_long_queries{{
      {0, 7, 49152},
      {1, 7, 49152},
      {2, 7, 49152},
      {3, 7, 49152},
  }};
  for (U32 r = 0; r < 6; ++r) {
    for (U32 s = 0; s < 4; ++s) {
      dense_b4_auto.observe_round(s, 7, 1, true, 4.3, 47.0, 0.8, 32);
    }
  }
  const auto b4_long_trim = dense_b4_auto.select_batch_depths(b4_long_queries);
  require(b4_long_trim.size() == 4 &&
              std::all_of(b4_long_trim.begin(), b4_long_trim.end(),
                          [](const auto &d) { return d.k == 3 && !d.gated; }),
          "Dense B=4 48K low-survival Auto mode did not trim K to 3");
  for (U32 r = 0; r < 4; ++r) {
    for (U32 s = 0; s < 4; ++s) {
      dense_b4_auto.observe_round(s, 3, 3, true, 4.1, 38.0, 0.8, 16);
    }
  }
  const auto b4_long_rec = dense_b4_auto.select_batch_depths(b4_long_queries);
  require(b4_long_rec.size() == 4 &&
              std::all_of(b4_long_rec.begin(), b4_long_rec.end(),
                          [](const auto &d) { return d.k == 7 && !d.gated; }),
          "Dense B=4 48K Auto mode did not recover K=7 after full-accept streak");

  detail::AdaptiveSpecController dense_b4_on(detail::SpecControllerConfig{
      .mode = detail::SpecSearchMode::On,
      .max_draft_tokens = 7,
      .max_slots = 4,
      .hidden_size = 5120,
      .num_layers = 64,
      .full_attn_layers = 16,
      .warmup_rounds = 2,
  });
  for (U32 r = 0; r < 8; ++r) {
    for (U32 s = 0; s < 4; ++s) {
      dense_b4_on.observe_round(s, 7, 5, true, 6.5, 24.0, 0.8, 32);
    }
  }
  const auto b4_on_decs = dense_b4_on.select_batch_depths(b4_queries);
  require(b4_on_decs.size() == 4 &&
              std::all_of(b4_on_decs.begin(), b4_on_decs.end(),
                          [](const auto &d) { return d.k >= 6 && !d.gated; }),
          "Dense B=4 On mode joint lookahead got trapped below M=16->32 cliff");

  // Verify AdaptiveSpecController bandwidth scaling & Pro (gpu_cores=20)
  // auto_dense_bounded tightening at B=3.
  {
    detail::AdaptiveSpecController ultra_ctrl(detail::SpecControllerConfig{
        .mode = detail::SpecSearchMode::Auto,
        .max_draft_tokens = 7,
        .max_slots = 4,
        .hidden_size = 5120,
        .num_layers = 64,
        .full_attn_layers = 16,
        .warmup_rounds = 2,
        .gpu_cores = 80,
        .bandwidth_scale_vs_ultra = 1.0,
    });
    detail::AdaptiveSpecController pro20_ctrl(detail::SpecControllerConfig{
        .mode = detail::SpecSearchMode::Auto,
        .max_draft_tokens = 4,
        .max_slots = 4,
        .hidden_size = 5120,
        .num_layers = 64,
        .full_attn_layers = 16,
        .warmup_rounds = 2,
        .gpu_cores = 20,
        .bandwidth_scale_vs_ultra = 0.2558,
    });
    const double inv_scale = 1.0 / 0.2558;
    require(std::abs(ultra_ctrl.kv_unit_base_ms() - 0.085) < 1e-6 &&
                std::abs(pro20_ctrl.kv_unit_base_ms() - 0.085 * inv_scale) < 1e-4 &&
                std::abs(pro20_ctrl.ema_ar_base_ms() -
                         ultra_ctrl.ema_ar_base_ms() * inv_scale) < 1e-3,
            "AdaptiveSpecController bandwidth_scale_vs_ultra scaling mismatch");

    // Feed 0% acceptance rounds across 3 slots: on Pro 20c (max_bounded_slots=2),
    // B=2 stays bounded fixed max_k=4, whereas B=3 exits auto_dense_bounded and gates!
    for (U32 r = 0; r < 6; ++r) {
      for (U32 s = 0; s < 3; ++s) {
        pro20_ctrl.observe_round(s, 4, 0, true, 24.0, 95.0, 0.8, 15);
      }
    }
    const std::array<detail::SpecSlotQuery, 2> b2_queries{{{0, 4, 512}, {1, 4, 512}}};
    const auto b2_decs = pro20_ctrl.select_batch_depths(b2_queries);
    require(b2_decs.size() == 2 &&
                std::all_of(b2_decs.begin(), b2_decs.end(),
                            [](const auto &d) { return d.k == 4 && !d.gated; }),
            "Pro 20c B=2 Auto dense should stay bounded at max_k=4");

    const std::array<detail::SpecSlotQuery, 3> b3_queries{
        {{0, 4, 512}, {1, 4, 512}, {2, 4, 512}}};
    const auto b3_decs = pro20_ctrl.select_batch_depths(b3_queries);
    require(b3_decs.size() == 3 &&
                std::all_of(b3_decs.begin(), b3_decs.end(),
                            [](const auto &d) { return d.k == 0 && d.gated; }),
            "Pro 20c B=3 Auto dense failed to exit auto_dense_bounded and gate 0%-acc streams");
  }

  // Verify Qwen4-35B-A3B Ultra parallel DFlash2 priors and B=1/B=2/B=3 Auto policy.
  {
    detail::AdaptiveSpecController q4_ultra(detail::SpecControllerConfig{
        .mode = detail::SpecSearchMode::Auto,
        .max_draft_tokens = 7,
        .max_slots = 4,
        .hidden_size = 2048,
        .num_layers = 40,
        .full_attn_layers = 10,
        .num_experts = 256,
        .experts_per_token = 8,
        .warmup_rounds = 2,
        .gpu_cores = 80,
        .is_qwen4_exp = true,
        .qsa_kv_budget = 2048,
    });
    require(std::abs(q4_ultra.ema_ar_base_ms() - 5.15) < 1e-6 &&
                std::abs(q4_ultra.ema_draft_base_ms() - 1.74) < 1e-6,
            "Qwen4-35B-A3B DFlash2 priors mismatch");
    for (U32 r = 0; r < 6; ++r) {
      q4_ultra.observe_round(0, 7, 6, true, 1.95, 10.20, 0.08, 8);
    }
    const auto b1_ok = q4_ultra.select_single_depth({0, 7, 512});
    require(b1_ok.k == 7 && !b1_ok.gated,
            "Qwen4 Ultra B=1 healthy DFlash2 did not keep full K=7");
    const std::array<detail::SpecSlotQuery, 2> q4_b2{{{0, 7, 512}, {1, 7, 512}}};
    const auto b2_ok = q4_ultra.select_batch_depths(q4_b2);
    require(b2_ok.size() == 2 && b2_ok[0].k == 7 && b2_ok[1].k == 7,
            "Qwen4 Ultra B=2 healthy DFlash2 did not keep K=7");
    const std::array<detail::SpecSlotQuery, 4> q4_b4{
        {{0, 7, 512}, {1, 7, 512}, {2, 7, 512}, {3, 7, 512}}};
    const auto b4_ok = q4_ultra.select_batch_depths(q4_b4);
    require(b4_ok.size() == 4 &&
                std::all_of(b4_ok.begin(), b4_ok.end(),
                            [](const auto &d) { return d.k == 7 && !d.gated; }),
            "Qwen4 Ultra B=4 healthy DFlash2 did not keep K=7");
    for (U32 r = 0; r < 8; ++r) {
      q4_ultra.observe_round(0, 7, 1, true, 2.5, 22.0, 0.2, 16);
      q4_ultra.observe_round(1, 7, 1, true, 2.5, 22.0, 0.2, 16);
    }
    const std::array<detail::SpecSlotQuery, 2> q4_b2_long{
        {{0, 7, 16384}, {1, 7, 16384}}};
    const auto b2_trim = q4_ultra.select_batch_depths(q4_b2_long);
    require(b2_trim.size() == 2 && b2_trim[0].k == 3 && b2_trim[1].k == 3,
            "Qwen4 Ultra B=2 long-ctx low-survival did not trim K to 3");
    q4_ultra.reset_slot(0);
    q4_ultra.reset_slot(1);
    q4_ultra.reset_slot(2);
    for (U32 r = 0; r < 10; ++r) {
      for (U32 s = 0; s < 3; ++s) {
        q4_ultra.observe_round(s, 7, 0, true, 1.8, 12.0, 0.2, 8);
      }
    }
    const auto b1_adv = q4_ultra.select_single_depth({0, 7, 512});
    require(b1_adv.k == 0 && b1_adv.gated,
            "Qwen4 Ultra B=1 adversarial 0%-acc stream failed to gate");
    const std::array<detail::SpecSlotQuery, 3> q4_b3{
        {{0, 7, 512}, {1, 7, 512}, {2, 7, 512}}};
    const auto b3_adv = q4_ultra.select_batch_depths(q4_b3);
    require(b3_adv.size() == 3 &&
                std::all_of(b3_adv.begin(), b3_adv.end(),
                            [](const auto &d) { return d.k == 0 && d.gated; }),
            "Qwen4 Ultra B=3 adversarial 0%-acc streams failed to gate");
  }

  // 2. NativeBackend end-to-end test:
  //    (a) affine4_g128 KV cache AR == DFlash2 exact token parity!
  //    (b) B=3 concurrent batch + cross-slot SharedPrefixCache (`prefix_shared_hits >= 1`, `packed_batch_calls >= 1`)!
  const auto model_dir = qwen_fixtures / "affine/source";
  const auto model_art = qwen_fixtures / "affine/model.omlxm5";
  const auto draft_dir = dflash_fixtures / "source";
  const auto draft_art = dflash_fixtures / "model.omlxm5";
  const auto cfg = load_qwen_model_config(model_dir / "config.json");

  auto run_single_engine = [&](SpeculativeBackend spec_mode,
                               const std::string &kv_dtype,
                               const std::vector<std::int32_t> &prompt) {
    LoadOptions opts;
    opts.model_dir = model_dir.string();
    opts.draft_dir =
        (spec_mode == SpeculativeBackend::none) ? "" : draft_dir.string();
    opts.max_context = 1024;
    opts.max_concurrency = 1;
    opts.kv_dtype = kv_dtype;
    opts.sampling_contract = "position_coupled_v1";
    opts.speculative.backend = spec_mode;
    opts.speculative.draft_tokens =
        (spec_mode == SpeculativeBackend::none) ? 0 : 5;
    opts.path_overrides["artifact"] = model_art.string();
    if (spec_mode != SpeculativeBackend::none) {
      opts.path_overrides["draft_artifact"] = draft_art.string();
    }
    opts.path_overrides["kernel_directory"] = libs.string();
    auto eng = Engine::create(opts);
    SubmitRequest req;
    req.prompt_tokens = prompt;
    req.max_new_tokens = 18;
    req.sampling.temperature = 0.6f;
    req.sampling.top_k = 16;
    req.sampling.top_p = 0.9f;
    req.sampling.seed = 777;
    std::vector<std::int32_t> generated;
    const auto id = eng->submit(req);
    bool finished = false;
    while (!finished) {
      const auto evs = eng->poll_events(std::chrono::milliseconds(500));
      for (const auto &ev : evs) {
        if (ev.request_id != id)
          continue;
        if (ev.kind == EventKind::tokens) {
          generated.insert(generated.end(), ev.tokens.begin(), ev.tokens.end());
        } else if (ev.kind == EventKind::finished) {
          finished = true;
          break;
        } else if (ev.kind == EventKind::failed) {
          throw std::runtime_error("Engine request failed: " + ev.error);
        }
      }
    }
    eng->shutdown();
    return generated;
  };

  std::vector<std::int32_t> prompt70(70);
  for (std::size_t i = 0; i < prompt70.size(); ++i) {
    prompt70[i] = std::int32_t((37 * i + 11) % cfg.vocab_size);
  }
  const auto af4_ar =
      run_single_engine(SpeculativeBackend::none, "affine4_g128", prompt70);
  const auto af4_df =
      run_single_engine(SpeculativeBackend::dflash2, "affine4_g128", prompt70);
  require(af4_ar.size() == 18 && af4_ar == af4_df,
          "affine4_g128 KV cache AR != DFlash2 under position_coupled_v1");

  // 3. Multi-slot B=3 batch + cross-slot SharedPrefixCache + DFlash2 exact parity!
  const auto bf16_ar_ref =
      run_single_engine(SpeculativeBackend::none, "bf16", prompt70);

  LoadOptions b_opts;
  b_opts.model_dir = model_dir.string();
  b_opts.draft_dir = draft_dir.string();
  b_opts.max_context = 1024;
  b_opts.max_concurrency = 3;
  b_opts.kv_dtype = "bf16";
  b_opts.sampling_contract = "position_coupled_v1";
  b_opts.speculative.backend = SpeculativeBackend::dflash2;
  b_opts.speculative.draft_tokens = 5;
  b_opts.path_overrides["artifact"] = model_art.string();
  b_opts.path_overrides["draft_artifact"] = draft_art.string();
  b_opts.path_overrides["kernel_directory"] = libs.string();
  b_opts.path_overrides["batch_mode"] = "on";
  b_opts.path_overrides["prefix_cache_bytes"] = std::to_string(64ULL << 20);
  std::unique_ptr<Engine> batch_eng;
  {
    ScopedEnv no_lazy("OMLX_M5_DISABLE_Q4_S10_6D_LAZY_SLOTS", "1");
    batch_eng = Engine::create(b_opts);
  }

  // Warm prefix cache on slot 0 with prompt70 (pinned!).
  {
    SubmitRequest warm_req;
    warm_req.prompt_tokens = prompt70;
    warm_req.max_new_tokens = 2;
    warm_req.pin_prefix = true;
    warm_req.sampling.temperature = 0.0f;
    warm_req.sampling.top_k = 1;
    warm_req.sampling.seed = 1;
    const auto wid = batch_eng->submit(warm_req);
    bool warm_done = false;
    while (!warm_done) {
      const auto evs = batch_eng->poll_events(std::chrono::milliseconds(500));
      for (const auto &ev : evs) {
        if (ev.request_id == wid &&
            (ev.kind == EventKind::finished || ev.kind == EventKind::failed)) {
          require(ev.kind == EventKind::finished,
                  "warm request failed: " + ev.error);
          warm_done = true;
          break;
        }
      }
    }
  }

  // Submit 3 concurrent requests sharing prompt70 across slots 0, 1, 2 (distinct seeds on 1, 2)!
  std::array<std::uint64_t, 3> rids{};
  std::array<std::vector<std::int32_t>, 3> outs{};
  for (std::size_t s = 0; s < 3; ++s) {
    SubmitRequest req;
    req.prompt_tokens = prompt70;
    req.max_new_tokens = 18;
    req.sampling.temperature = 0.6f;
    req.sampling.top_k = 16;
    req.sampling.top_p = 0.9f;
    req.sampling.seed = 777 + s * 111;
    req.sampling.auto_generated_seed = true;
    rids[s] = batch_eng->submit(req);
  }
  std::size_t done = 0;
  while (done < 3) {
    const auto evs = batch_eng->poll_events(std::chrono::milliseconds(500));
    for (const auto &ev : evs) {
      for (std::size_t s = 0; s < 3; ++s) {
        if (ev.request_id != rids[s])
          continue;
        if (ev.kind == EventKind::tokens) {
          outs[s].insert(outs[s].end(), ev.tokens.begin(), ev.tokens.end());
        } else if (ev.kind == EventKind::finished) {
          ++done;
        } else if (ev.kind == EventKind::failed) {
          throw std::runtime_error("concurrent request failed: " + ev.error);
        }
      }
    }
  }
  require(outs[0] == bf16_ar_ref,
          "concurrent B=3 cross-slot COW + packed batch DFlash2 diverged from AR oracle!");
  const auto st = batch_eng->stats();
  batch_eng->shutdown();
  require(st.prefix_hits >= 3 && st.prefix_shared_hits >= 2,
          "cross-slot SharedPrefixCache did not record prefix_shared_hits");
  require(st.packed_batch_calls >= 1,
          "NativeBackend did not execute packed_batch_calls on B=3");

  // 4. Stage 7 PhaseTemperatureState + SpecController::on_thinking_phase_exit(updated_temp)
  //    + DFlash2 companion pre-indexed Auto PLD during <think>(0.65) -> Answer(0.4) -> <tool_call>(0.2)!
  {
    detail::AdaptiveSpecController q4_phase_ctrl(detail::SpecControllerConfig{
        .mode = detail::SpecSearchMode::Auto,
        .max_draft_tokens = 7,
        .max_slots = 1,
        .hidden_size = 2048,
        .num_layers = 40,
        .full_attn_layers = 10,
        .num_experts = 256,
        .experts_per_token = 8,
        .warmup_rounds = 2,
        .gpu_cores = 80,
        .is_qwen4_exp = true,
        .qsa_kv_budget = 2048,
    });
    SamplingSpec p_spec{};
    p_spec.phase_temp_enabled = true;
    p_spec.start_in_thinking = true;
    p_spec.temperature = 0.65F;
    p_spec.temp_phase_thinking = 0.65F;
    p_spec.temp_phase_answer = 0.4F;
    p_spec.temp_phase_tool_call = 0.2F;

    PhaseTemperatureState p_state{};
    p_state.init(p_spec, /*verify_parity_t1=*/false);
    q4_phase_ctrl.reset_slot(0, p_spec.temperature);
    for (U32 r = 0; r < 10; ++r) {
      q4_phase_ctrl.observe_round(0, 7, 0, true, 1.8, 12.0, 0.2, 8);
    }
    require(q4_phase_ctrl.select_single_depth({0, 7, 512}).gated,
            "Qwen4 SpecController should gate after 10 zero-accept rounds in <think>");

    const std::optional<std::pair<U32, U32>> th_ids = std::make_pair(10U, 11U);
    const std::optional<std::pair<U32, U32>> tc_ids = std::make_pair(12U, 13U);
    const bool changed = p_state.on_token(11, th_ids, tc_ids, false, p_spec);
    require(changed && std::abs(p_spec.temperature - 0.4F) < 1e-6F,
            "</think> must update temperature to 0.4 before on_thinking_phase_exit");
    q4_phase_ctrl.on_thinking_phase_exit(0, p_spec.temperature);
    const auto post_exit_dec = q4_phase_ctrl.select_single_depth({0, 7, 512});
    require(!post_exit_dec.gated && post_exit_dec.k == 7,
            "on_thinking_phase_exit(0.4) failed to immediately restore full K=7");

    // End-to-end DFlash2 + PromptLookupMode::Auto with phase_temp_enabled=true:
    // First discover the deterministic sequence at auto_generated_seed=true so we can map
    // emitted token[0] -> </think> and emitted token[1] -> <tool_call> and place a repeated
    // long n-gram span in the prompt matching token[1..]!
    LoadOptions probe_opts;
    probe_opts.model_dir = model_dir.string();
    probe_opts.draft_dir = draft_dir.string();
    probe_opts.max_context = 1024;
    probe_opts.max_concurrency = 1;
    probe_opts.kv_dtype = "bf16";
    probe_opts.sampling_contract = "position_coupled_v1";
    probe_opts.speculative.backend = SpeculativeBackend::dflash2;
    probe_opts.speculative.draft_tokens = 5;
    probe_opts.speculative.prompt_lookup = PromptLookupMode::Auto;
    probe_opts.path_overrides["artifact"] = model_art.string();
    probe_opts.path_overrides["draft_artifact"] = draft_art.string();
    probe_opts.path_overrides["kernel_directory"] = libs.string();

    // Build a prompt with a repeated 24-token block so pre-indexed PLD has strong n-grams available.
    std::vector<std::int32_t> pld_prompt = prompt70;
    for (int rep = 0; rep < 2; ++rep) {
      for (std::size_t i = 0; i < 24; ++i) {
        pld_prompt.push_back(std::int32_t((i * 5 + 3) % cfg.vocab_size));
      }
    }

    // Probe first 2 tokens at T=0.65 so we map real emitted tokens to </think> and <tool_call>!
    std::vector<std::int32_t> probe_out;
    {
      auto probe_eng = Engine::create(probe_opts);
      SubmitRequest preq;
      preq.prompt_tokens = pld_prompt;
      preq.max_new_tokens = 4;
      preq.sampling.temperature = 0.65F;
      preq.sampling.top_k = 16;
      preq.sampling.top_p = 0.95F;
      preq.sampling.seed = 9091ULL;
      preq.sampling.auto_generated_seed = true;
      const auto id = probe_eng->submit(preq);
      bool done_p = false;
      while (!done_p) {
        for (const auto &ev :
             probe_eng->poll_events(std::chrono::milliseconds(500))) {
          if (ev.request_id != id)
            continue;
          if (ev.kind == EventKind::tokens) {
            probe_out.insert(probe_out.end(), ev.tokens.begin(),
                             ev.tokens.end());
          } else if (ev.kind == EventKind::finished) {
            done_p = true;
            break;
          } else if (ev.kind == EventKind::failed) {
            throw std::runtime_error("probe failed: " + ev.error);
          }
        }
      }
      probe_eng->shutdown();
    }
    require(probe_out.size() == 4U, "probe output size mismatch");
    const U32 th_close_tok = U32(probe_out[0]);
    const U32 th_open_tok = (th_close_tok + 1U) % U32(cfg.vocab_size);
    U32 tc_open_tok = U32(probe_out[1]);
    if (tc_open_tok == th_close_tok || tc_open_tok == th_open_tok) {
      tc_open_tok = (th_close_tok + 2U) % U32(cfg.vocab_size);
    }
    U32 tc_close_tok = (tc_open_tok + 1U) % U32(cfg.vocab_size);
    if (tc_close_tok == th_close_tok || tc_close_tok == th_open_tok) {
      tc_close_tok = (tc_open_tok + 3U) % U32(cfg.vocab_size);
    }

    probe_opts.path_overrides["think_open_token_id"] =
        std::to_string(th_open_tok);
    probe_opts.path_overrides["think_close_token_id"] =
        std::to_string(th_close_tok);
    probe_opts.path_overrides["tool_call_open_token_id"] =
        std::to_string(tc_open_tok);
    probe_opts.path_overrides["tool_call_close_token_id"] =
        std::to_string(tc_close_tok);

    auto phase_df_eng = Engine::create(probe_opts);
    SubmitRequest phase_req;
    phase_req.prompt_tokens = pld_prompt;
    phase_req.max_new_tokens = 20;
    phase_req.sampling.temperature = 0.65F;
    phase_req.sampling.top_k = 16;
    phase_req.sampling.top_p = 0.95F;
    phase_req.sampling.seed = 9091ULL;
    phase_req.sampling.auto_generated_seed = true;
    phase_req.sampling.phase_temp_enabled = true;
    phase_req.sampling.start_in_thinking = true;
    phase_req.sampling.temp_phase_thinking = 0.65F;
    phase_req.sampling.temp_phase_answer = 0.4F;
    phase_req.sampling.temp_phase_tool_call = 0.2F;

    std::vector<std::int32_t> phase_out;
    const auto pid = phase_df_eng->submit(phase_req);
    bool pdone = false;
    while (!pdone) {
      for (const auto &ev :
           phase_df_eng->poll_events(std::chrono::milliseconds(500))) {
        if (ev.request_id != pid)
          continue;
        if (ev.kind == EventKind::tokens) {
          phase_out.insert(phase_out.end(), ev.tokens.begin(), ev.tokens.end());
        } else if (ev.kind == EventKind::finished) {
          pdone = true;
          break;
        } else if (ev.kind == EventKind::failed) {
          throw std::runtime_error("DFlash2 phase temp request failed: " +
                                   ev.error);
        }
      }
    }
    phase_df_eng->shutdown();
    require(phase_out.size() == 20U,
            "DFlash2 + Auto PLD phase-temperature request did not finish 20 tokens");
  }

  return {{"moe_u8", u8},
          {"moe_u32", u32},
          {"prefix_hits", st.prefix_hits},
          {"prefix_shared_hits", st.prefix_shared_hits},
          {"packed_batch_calls", st.packed_batch_calls},
          {"packed_batch_tokens", st.packed_batch_tokens},
          {"passed", true}};
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 6) {
      throw std::invalid_argument(
          "usage: omlx_m5_w2_ninfer_features_tests <qwen_fixtures> "
          "<dflash_fixtures> <metallib_dir> <python_exe> <repo_root>");
    }
    const std::filesystem::path qwen_fixtures = argv[1];
    const std::filesystem::path dflash_fixtures = argv[2];
    const std::filesystem::path libs = argv[3];
    const std::filesystem::path python_exe = argv[4];
    const std::filesystem::path repo_root = argv[5];

    const auto tmp_dir =
        std::filesystem::temp_directory_path() /
        ("omlx_m5_w2_features_" + std::to_string(::getpid()));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    struct Cleanup {
      std::filesystem::path dir;
      ~Cleanup() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
      }
    } cleanup{tmp_dir};

    auto ctx = MetalContext::create();
    const auto r_tuning = test_silicon_tuning(ctx, repo_root, tmp_dir);
    const auto r_qda = test_qda_q3_g128_and_pretile(qwen_fixtures, libs,
                                                    python_exe, repo_root,
                                                    tmp_dir);
    const auto r_packed =
        test_memory_squeeze_and_packed_batch(qwen_fixtures, libs);
    const auto r_e2e =
        test_spec_controller_and_native_e2e(qwen_fixtures, dflash_fixtures, libs);

    std::cout << Json({{"schema", "omlx-m5-w2-ninfer-features-v1"},
                       {"silicon_tuning", r_tuning},
                       {"qda_q3_g128_pretile", r_qda},
                       {"memory_squeeze_and_packed_batch", r_packed},
                       {"spec_controller_and_native_e2e", r_e2e},
                       {"passed", true}})
                     .dump(2)
              << '\n';
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
