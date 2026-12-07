**English** | [简体中文](i18n/zh-CN/getting-started.md) | [繁體中文](i18n/zh-TW/getting-started.md) | [日本語](i18n/ja/getting-started.md) | [한국어](i18n/ko/getting-started.md) | [Español](i18n/es/getting-started.md) | [Français](i18n/fr/getting-started.md) | [Deutsch](i18n/de/getting-started.md)

# Getting Started & Configuration

This guide covers building the zero-MLX `miv/` core and standalone `serve/` server, inspecting and packing weights with `packer/`, encoding `mivfp4`/`mivfp4e` checkpoints with `encoder/`, building the standalone macOS `MIV.app` (`miv-app/`), integrating **`miv Core Backend`** with `oMLX-extend`, customizing `serve/config/ninfer-metal.toml`, and calling the low-level CLI and daemon binaries. If you use the `oMLX` macOS app, see the **[`oMLX-extend` Visual Guide](omlx-extend-guide.md)** for a 5-step screenshot walkthrough.

---

## Prerequisites

| Mode | Hardware | OS & Toolchain |
|---|---|---|
| **Runtime (prebuilt bundle / `MIV.app`)** | Apple M5 / M5 Pro / M5 Max / M5 Ultra (`MTLGPUFamilyApple10+`) | `macOS 27+` (zero Xcode, Python, MLX, or Homebrew runtime dependencies for `miv/` & `serve/`) |
| **Build from source** | Apple Silicon (`arm64`) | `macOS 27+`, `Xcode 27+` (macOS 27 SDK), `CMake 3.27+`, `Ninja` (`uv` additionally for `miv-app/`) |

---

## 1. Build `miv/` Core & `serve/` Server (Zero MLX / Zero Python)

Root [`CMakeLists.txt`](../CMakeLists.txt) compiles `miv/` (runtime library, precompiled Metal 4 `.metallib` shaders, `mseries_backendd`, `m5rt_runner`, probes) and `serve/` (`ninfer-metal-serve` with embedded web UI at `/`) cleanly into separate build subdirectories:

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer

cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOMLX_M5_BUILD_NAX_METALLIB=ON \
  -DOMLX_M5_BUILD_MLX_LEGACY_SMOKE=OFF \
  -DOMLX_M5_BUILD_PROBES=ON \
  -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release

# Verify both standalone server and sidecar daemon
./build/release/serve/ninfer-metal-serve --version
./build/release/miv/mseries_backendd --version

# Run CTest verification suite
ctest --test-dir build/release --output-on-failure
```

To build the optional `omlx_m5_native` Python binding, pass `-DOMLX_M5_BUILD_PYTHON=ON -DPython_EXECUTABLE=<path-to-python-with-nanobind>`. Development presets live in [`CMakePresets.json`](../CMakePresets.json).

---

## 2. Inspect, Pack (`packer/`), and Encode (`encoder/`) Weights

### 2.1 Compatibility Detector (`packer/m5_artifact.py inspect-source`)

Run a `< 5 ms` header-only check before converting any checkpoint:

```bash
python3 packer/m5_artifact.py inspect-source --source /path/to/model --json
```

The detector runs Layer 1 (graph topology & geometry check) and Layer 2 (per-tensor quantization planner + non-text VLM stripping) and returns `"eligible": true` or an exact `blocker_code`.

### 2.2 Pack & Pre-Tile Existing Checkpoints (`packer/m5_artifact.py convert`)

Packs `oQ` Affine (`q3–q8`, `g64/g128`), `MXFP4` (`E2M1 × UE8M0`), `BF16`/`FP16`, `DFlash2`, and embedded `MTP` into single-copy `.miv` v2 containers (`--nax-pretile`):

```bash
python3 packer/m5_artifact.py convert \
  --source <model_dir> \
  --output <model_dir>/model.miv \
  --source-repo <repo_id> \
  --nax-pretile
```

### 2.3 Transcode `MXFP4` / `NVFP4` or Quantize `BF16` / `FP16` / `FP8` (`encoder/`)

- **`MXFP4` / `NVFP4` → `mivfp4_e2m1` (`4.50 bpw`, fast lossless/high-fidelity transcode)**:
  ```bash
  python3 packer/m5_artifact.py transcode-mivfp4 \
    --source <mxfp4_or_nvfp4_dir> \
    --output <output_dir>/model.miv \
    --source-repo <repo_id>
  ```
- **`BF16` / `FP16` / `FP8` → `mivfp4e` (`~4.7 bpw`, recommended) or `mivfp4` (`4.50 bpw`)**:
  ```bash
  python3 encoder/m5_mivfp4_quantize.py \
    --source <bf16_fp16_or_fp8_dir> \
    --output-dir <output_dir> \
    --tier mivfp4e \
    --preset balanced
  ```
- **`oQ` Series (`oQ3–oQ8` / `oQ4e`)**: Secondary lossy conversion to `mivfp4` is blocked (`[oq_requant_forbidden]`); pack directly with `packer/m5_artifact.py convert --nax-pretile` to run natively on `oq_nax_lane_g64_v2` at `161–167 TF`.

> Thin compatibility forwarding shims remain at `miv/tools/m5_artifact.py` and `miv/tools/m5_mivfp4_quantize.py`.

### 2.4 DFlash2 Companion Quantization & SpinQuant $R_1$ Pairing Rule

> [!IMPORTANT]
> **DFlash2 Draft Pairing Rule (SpinQuant $R_1$)**
>
> When **SpinQuant** is enabled (`--closed-loop` on, the default for `MIVFP4e` / `MIVFP4`), the DFlash2 draft **must** be converted with the exact rotation matrix $R_1$ generated when that specific target model was quantized. Target and draft can be built separately, as long as the target model's $R_1$ is created first and then used to convert the draft. This rule applies equally to **BF16**, **Q8**, and **MIVFP4** drafts:
>
> 1. **Quantizing target and draft together**: In `MIV.app`, pick the matching raw draft under **Companion DFlash2 Draft** (or pass `--dflash2-dir` on the CLI):
>    ```bash
>    python3 encoder/m5_mivfp4_quantize.py \
>      --source /path/to/bf16-or-fp8 \
>      --output-dir /path/to/out-mivfp4e \
>      --tier mivfp4e \
>      --dflash2-dir /path/to/raw-dflash2 \
>      --dflash2-quant mivfp4   # bf16 | q8 | mivfp4
>    ```
>    The encoder directly applies the same $R_1$ just computed for the target model — no manual pairing needed.
> 2. **Target already quantized, adding a draft later**: Keep `miv_rotation_basis.safetensors` inside the target model directory, then convert the **original raw DFlash2 weights** with `--rotation-basis <target-model-dir>` (only the draft needs to be converted):
>    ```bash
>    python3 encoder/m5_mivfp4_quantize.py \
>      --source /path/to/raw-dflash2 \
>      --output-dir /path/to/out-dflash2-q8 \
>      --dflash2-quant q8 \
>      --rotation-basis /path/to/out-mivfp4e
>    ```
>    *(Set `--dflash2-quant` to `bf16`, `q8`, or `mivfp4`; `--rotation-basis` accepts either the target model directory or the `miv_rotation_basis.safetensors` file path directly.)*
> 3. **Draft packaged standalone in `MIV.app` first**: Standalone DFlash2 packing in the App skips $R_1$ by default (it targets unrotated `oQ4e` / `MXFP4` models). Quantizing a SpinQuant target model later will **not** automatically update that already-packaged draft — to pair it with your SpinQuant target, re-convert from the **original raw draft weights** using that target's $R_1$ as shown in step 2.
> 4. **Verifying prebuilt third-party pairs**: Matching base model name and tier is **not** enough to prove $R_1$ matches. Verify that the draft `model.miv`'s SHA-256 (`shasum -a 256 model.miv`) matches `companion_dflash2.artifact_sha256` inside the target's `model.miv.conversion.json`.
> 5. **Note for Heretic users**: Modifying an existing `MIVFP4e` package in place preserves its original $R_1$, so the originally paired draft can still be reused. If you run Heretic on BF16 weights and re-quantize a fresh `MIVFP4e` package, always re-convert your draft using the **new** target directory's `miv_rotation_basis.safetensors`.
> 6. **Qwen4 `Flash-Next` vs `Qwen4-35B-A3B` DFlash2 note**: Enabling `--spec-backend dflash2` automatically skips loading the embedded `ModelComponent::mtp` and shared MTP KV pool (saving `15.7 GiB` UMA on `Qwen3.8-Flash-Next` and `37–49.6 GiB` on `Qwen4-35B-A3B`), and automatically routes feature taps to each draft's upstream training contract (`incoai` 4-stream HC mean vs `RadixArk`/SpecForge `L_i+1` post-PLE norm).

---

## 3. Clean-Mac Release Bundle

```bash
python3 miv/tools/build_m5_release.py \
  --build-dir build/release \
  --version miv-v0.05 \
  --output-dir dist \
  --allow-no-python
```

Produces `dist/ninfer-metal-miv-v0.05-macos27-arm64.tar.gz` (plus `.sha256`, `provider.json`, and `latest.json`), audits every Mach-O binary via `otool -L` to ensure Apple system frameworks only, and installs into:

```text
~/Library/Application Support/oMLX/Providers/io.ninfer.metal/
├── current -> versions/miv-v0.05/     # Atomic symlink for hot-update & rollback
└── versions/
    └── miv-v0.05/
        ├── provider.json
        ├── RELEASE-MANIFEST.json
        ├── bin/                       # ninfer-metal-serve, mseries_backendd, m5rt_runner, probes
        ├── config/ninfer-metal.toml   # Ready-to-run shared M5+ defaults
        ├── scripts/start_ninfer_serve.sh
        ├── metallib/                  # Precompiled Metal 4 .metallib files
        ├── calibrations/              # SKU-isolated JSON profiles (64-GPU, 80-GPU)
        └── tools/                     # m5_artifact.py, m5_mivfp4_quantize.py, silicon probes
```

---

## 4. Run Standalone with `serve/` (`ninfer-metal-serve`)

`ninfer-metal-serve` links `libomlx_m5_core_runtime.a` directly and embeds the Rust **Shepherd Model Gateway (`smg`, formerly SGLang Model Gateway)** for production HTTP/SSE serving, OpenAI & Anthropic protocol translation, 9-harness agent compatibility (Claude Code, Codex, OpenCode, etc.), unified L3 canonical tool-turn `PostDecode` caching, an embedded offline web console at `/`, and simultaneous hosting of in-process `miv` and external Path B SPI v2 microkernels on one port. *(The legacy pure C++ `cpp-httplib` server is archived unlinked under `serve/legacy/` for reference.)*

### 1-Click Launch

```bash
# Default port 8080 (separate from oMLX's 8000), auto-loads serve/config/ninfer-metal.toml
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# Auto-pick the first .miv model in ./models or oMLX's models folder
./serve/scripts/start_ninfer_serve.sh

# Override any prefill, KV, speculative, or LoRA switch on the command line
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B \
  --port 8080 \
  --max-context 262144 \
  --kv-dtype affine4_g128 \
  --prefill-linear-mode auto \
  --prefill-attention-mode sage2 \
  --prefill-sparse-minference on \
  --prefill-ane-mode auto \
  --lora /path/to/adapter --lora-mode merge

# 1M Ultra-Long Context with Dynamic YaRN + ActKV-Lite + KVMem NVMe 2-tier recall
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B-MIVFP4e \
  --port 8080 \
  --max-context 1048576 \
  --kv-dtype affine4_g128 \
  --kv-accel-mode kvmem_actkv \
  --actkv-budget-tokens 16384 \
  --actkv-reserve-tokens 2048 \
  --actkv-sink-pages 2 \
  --kvmem-disk-gb 32 \
  --kvmem-recall-top-pages 16 \
  --rope-scaling-mode dynamic_yarn
```

### Multi-Microkernel Hosting (`--providers-dir` / `[[models]]`)

```bash
./build/release/serve/ninfer-metal-serve \
  --providers-dir "$HOME/Library/Application Support/oMLX/Providers" \
  --model-dir /path/to/Qwen3.8-27B \
  --model-dir /path/to/Llama-3.3-70B-Instruct \
  --memory-budget-gb 128
```

### HTTP Endpoints & Runtime Telemetry

| Endpoint | Behavior |
|---|---|
| `GET /` | Embedded offline MIV web console |
| `GET /health` | Readiness JSON (`status`, `model`, `models[]`, `gpu_contended`, `memory_budget_bytes`, `version`) plus per-model KV acceleration & YaRN runtime telemetry |
| `GET /metrics` | Prometheus metrics (aggregate + per-`model`/`provider`/`backend_mode`, UMA, prefix cache, KV acceleration, NVMe tier, Dynamic YaRN & decoupled pool capacity) |
| `GET /v1/models`, `GET /v1/models/:id` | OpenAI model catalog with `max_model_len`, `provider_id`, `backend_mode`, LoRA, prefill, KV acceleration & Dynamic YaRN telemetry |
| `POST /v1/chat/completions` | Sync JSON + SSE streaming, `<think>` `reasoning_content` split, Qwen XML & JSON `<tool_call>` parsing, `stop`, `usage` |
| `POST /v1/completions` | Raw text completion (sync JSON & SSE streaming) |

#### KV Acceleration & Dynamic YaRN Runtime Fields (`/v1/models`, `/health`)

Each loaded model object in `/v1/models`, `/v1/models/:id`, and `/health` reports:
- `kv_arch_adapter` (`"full_attention"` | `"hybrid_gdn_full_attn"` | `"mla_latent"`)
- `kv_accel_mode` (requested mode) · `kv_accel_mode_effective` (active runtime mode) · `kv_accel_active` (`bool`) · `kv_accel_inactive_reason` (canonical fallback/idle code when inactive, e.g. `mla_paged_latent_unavailable`, `nvme_disk_disabled`)
- `kv_active_pages` · `kv_evicted_pages_total` · `kvmem_offloaded_bytes` · `kvmem_recalled_pages_total` · `kvmem_session_restores_total`
- `rope_scaling_mode` (`"off"` | `"dynamic_yarn"` | `"static_yarn"`) · `rope_yarn_factor_effective` (`1.0`, `2.0`, `4.0`, …) · `rope_yarn_active` (`bool`)
- `kv_physical_pool_pages` (allocated physical UMA pool pages) · `kv_logical_max_pages` (configured logical context pages; `logical > physical` indicates decoupled streaming mode)

#### KV Acceleration & YaRN Prometheus Metrics (`/metrics`)

- **Aggregate server gauges/counters**: `ninfer_metal_kv_active_pages`, `ninfer_metal_kv_evicted_pages_total`, `ninfer_metal_kvmem_offloaded_bytes`, `ninfer_metal_kvmem_recalled_pages_total`, `ninfer_metal_kvmem_session_restores_total`, `ninfer_metal_kv_physical_pool_pages`, `ninfer_metal_kv_logical_max_pages`.
- **Per-model labeled metrics** (`model`, `provider`, `backend_mode`, plus adapter/mode labels on state gauges): `ninfer_metal_model_kv_accel_active`, `ninfer_metal_model_kv_active_pages`, `ninfer_metal_model_kv_evicted_pages_total`, `ninfer_metal_model_kvmem_offloaded_bytes`, `ninfer_metal_model_kvmem_recalled_pages_total`, `ninfer_metal_model_kvmem_session_restores_total`, `ninfer_metal_model_rope_yarn_active`, `ninfer_metal_model_rope_yarn_factor_effective`, `ninfer_metal_model_kv_physical_pool_pages`, `ninfer_metal_model_kv_logical_max_pages`.

---

## 5. Build & Run Standalone `MIV.app` (`miv-app/`)

`miv-app/` builds a self-contained macOS SwiftUI desktop app bundling `ninfer-metal-serve`, compiled `.metallib` shaders, model downloader, oQ + `MIVFP4`/`MIVFP4e` quantization studio, and sandboxed accuracy/context benchmarks:

```bash
./miv-app/build-app.sh
open dist/MIV.app
```

- In **Server Settings**, select your model directory or shared `ninfer-metal.toml` to launch the bundled core, or connect to an existing `ninfer-metal-serve` instance. Use the one-click **Full Speed (GPU + ANE)** preset in model settings to enable `W4A8` (`auto`) + `Sage2` + `MInference` + Dual-ANE `auto`.
- In each model's **"KV 加速" (`KV Acceleration`)** subpage, choose from one-click **Context Extension Quick Presets (`256K / 512K / 1M`)** — **256K 原生无损** (`max_context=262,144`, `off`), **512K 动态扩展** (`max_context=524,288`, `dynamic_yarn` + `actkv_lite`, `B=16K`), and **1M 动态扩展 + KVMem** (`max_context=1,048,576`, `dynamic_yarn` + `kvmem_actkv`, `B=16K`, `32 GiB` NVMe) — or fine-tune `ActKV-Lite`, `KVMem`, and `Dynamic YaRN` with built-in cross-field validation (`R < B`, `beta_fast > beta_slow`, `static_yarn factor > 1.0`). When the model is loaded, **`KvAccelRuntimeSection`** displays live architecture adapter, active/effective mode, inactive reason, active YaRN multiplier, decoupled physical/logical pool capacity, and live evicted/offloaded/recalled counters.

---

## 6. Run Alongside `oMLX-extend` (`omlx-extend/` + `omlx/`)

```bash
# Verify Provider SPI v2 patch cleanly against pinned upstream jundot/omlx v0.8.4
./omlx-extend/scripts/apply_spi_patch.sh --omlx-dir ./omlx --check-only

# Sync vendored ./omlx with upstream releases via 3-way merge
./omlx-extend/scripts/sync_omlx.sh

# Build drag-to-install oMLX-extend macOS DMG
./omlx-extend/scripts/build_omlx_extend_dmg.sh
```

Once `io.ninfer.metal/current/` is installed, `oMLX-extend` auto-discovers **`miv Core Backend`** (`mseries_backendd`), routes adapted `.miv` models automatically in O(1), leaves unadapted models on Stock MLX untouched, and exposes the 4-tier `prefill_ane_mode`, `W4A8`/`Sage2`/`MInference`/`CacheBlend`, `MIVFP4` quantizer tab, and one-click **Full Speed (GPU + ANE)** preset.

---

## 7. Shared Configuration (`serve/config/ninfer-metal.toml`)

Both standalone `ninfer-metal-serve` and `oMLX-extend` share [`serve/config/ninfer-metal.toml`](../serve/config/ninfer-metal.toml) (symlinked from `omlx-extend/config/ninfer-metal.toml` for zero duplication). Auto-discovery precedence:

1. `$NINFER_METAL_CONFIG`
2. `./ninfer-metal.toml`
3. `~/.config/ninfer-metal/ninfer-metal.toml`
4. `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/current/config/ninfer-metal.toml`
5. `<exe_dir>/../config/ninfer-metal.toml`
6. `<repo_root>/serve/config/ninfer-metal.toml`

### Key Configuration Options

| Key | Section | Values | Description |
|---|---|---|---|
| `host` / `port` / `api_key` | `[server]` | `"127.0.0.1"`, `8080`, `""` | Standalone HTTP/SSE server settings (ignored in AF_UNIX sidecar mode) |
| `providers_dir` / `memory_budget_gb` | `[server]` | path(s), float (GiB) | Path B SPI v2 provider root(s) and total UMA cap (default `81%` RAM) |
| `max_concurrency` | `[engine]` | `1..8` (template `4`) | Multi-user concurrent batch slots (`B`/`C`) |
| `max_context` | `[engine]` | `1024..1048576` (template `262144`) | Context window length (`L`, supports `256K+`) |
| `kv_dtype` | `[engine]` | `"bf16"` \| `"affine4_g128"` | KV cache storage (`affine4_g128` = `0.5625 B/val`, `0-ULP` verified) |
| `prefill_linear_mode` | `[engine]` | `"auto"` \| `"bf16"` \| `"w4a8"` | Prefill linear route (`auto` enables `W4A8` on `mivfp4`/`mivfp4e`, `BF16` on `oQ`/`MXFP4`; decode always stays exact `W4A16`) |
| `prefill_attention_mode` | `[engine]` | `"exact_nax"` \| `"sage2"` | Prefill attention (`sage2` = `INT8` QK + `FP16` PV) |
| `prefill_sparse_minference` | `[engine]` | `true` \| `false` | Dynamic vertical-slash block sparsity on top of `sage2` |
| `prefill_cache_blend` | `[engine]` | `true` \| `false` | Selective non-prefix RAG KV recomputation (`CacheBlend`) |
| `prefill_ane_mode` | `[engine]` | `"off"` \| `"auto"` \| `"compact_int8"` \| `"ultra_fp16_swiglu"` | Dual-ANE 2.0 co-execution (`auto` enables 80-core wave trimming + async `gdn_z` on Dense, `shared_expert` offload on MoE, with canary bypass guard) |
| `rolling_prefix_cache` / `prefix_cache_gb` | `[engine]` | `bool`, `0..128` | Multi-turn rolling UMA prefix reuse + `<think>` anchor recovery |
| `lora_adapter` / `lora_mode` | `[engine]` | path, `"merge"` \| `"bypass"` | Native PEFT / `mlx-lm` LoRA (`merge` = load-time UMA fusion, `bypass` = runtime `BF16` hot-swap) |
| `backend` / `draft_tokens` | `[speculative]` | `"auto"` \| `"none"` \| `"mtp"` \| `"dflash2"`, `0..7` | Speculative backend (`auto` prefers `dflash2`, then `mtp`, else `none`) |
| `sampling_contract` | `[engine]` | `"position_coupled_v1"` \| `"legacy_rejection_v1"` | GPU zero-readback verification (`position_coupled_v1` default) |

### KV Acceleration & 512K / 1M Dynamic YaRN Options (`ninfer-metal-serve` & `MIV.app`)

All 15 options below are supported in `[engine]`, per-model `[models."<id>"]` / `[[models]]` TOML blocks, CLI flags, environment variables, and `MIV.app` (**KV 加速** subpage). Precedence: CLI flags > per-model `[models."<id>"]` / `[[models]]` > environment variables > `[engine]` > compiled defaults. *(Scope: standalone `miv/` core + `serve/` + `MIV.app`.)*

| TOML Key | CLI Flag | Environment Variable | Values / Default | Description |
|---|---|---|---|---|
| `kv_accel_mode` | `--kv-accel-mode` | `NINFER_KV_ACCEL_MODE` | `"off"` \| `"actkv_lite"` \| `"kvmem"` \| `"kvmem_actkv"` (`"off"`) | KV acceleration mode (`off` = strict `0-ULP` lossless default) |
| `actkv_budget_tokens` | `--actkv-budget-tokens` | `NINFER_ACTKV_BUDGET_TOKENS` | `uint32` (`0` = auto) | Active UMA KV token budget $B$ (`0` auto-selects by architecture & memory budget) |
| `actkv_reserve_tokens` | `--actkv-reserve-tokens` | `NINFER_ACTKV_RESERVE_TOKENS` | `uint32` (`2048`) | Protected recent tail window $R$ (must satisfy $R < B$ when $B > 0$ and ActKV enabled) |
| `actkv_sink_pages` | `--actkv-sink-pages` | `NINFER_ACTKV_SINK_PAGES` | `uint32` (`2`) | Protected attention sink pages at sequence start (`64` tok/page; `2` = `128` tokens) |
| `actkv_adaptive_budget` | `--[no-]actkv-adaptive-budget` | `NINFER_ACTKV_ADAPTIVE_BUDGET` | `bool` (`true`) | Dynamically scale active budget in `[min_budget, B]` via decode confidence |
| `actkv_lrfu_decay` | `--actkv-lrfu-decay` | `NINFER_ACTKV_LRFU_DECAY` | `float` in `(0, 1]` (`0.95`) | Decaying-peak Action-Oriented LRFU exponential decay $\lambda$ |
| `kvmem_disk_path` | `--kvmem-disk-path` | `NINFER_KVMEM_DISK_PATH` | path (`""` = default cache dir) | NVMe SSD archive directory for `KVMem` (supports `~/` expansion) |
| `kvmem_disk_gb` | `--kvmem-disk-gb` | `NINFER_KVMEM_DISK_GB` | `float >= 0` (`32.0`) | Maximum NVMe SSD quota in GiB (LRU-evicted when full) |
| `kvmem_recall_top_pages` | `--kvmem-recall-top-pages` | `NINFER_KVMEM_RECALL_TOP_PAGES` | `uint32` (`16`) | Max cold KV pages screened via NEON SDOT Quest and recalled per safe boundary |
| `rope_scaling_mode` | `--rope-scaling-mode` | `NINFER_ROPE_SCALING_MODE` | `"off"` \| `"dynamic_yarn"` \| `"static_yarn"` (`"off"`) | RoPE extension (`dynamic_yarn` keeps `<= orig_max` at `1.0×` lossless, `2.0×` @ 512K, `4.0×` @ 1M) |
| `rope_yarn_factor` | `--rope-yarn-factor` | `NINFER_ROPE_YARN_FACTOR` | `float >= 0` (`0.0` = auto) | YaRN scale factor (`0.0` = auto; explicit `static_yarn` must be `> 1.0`) |
| `rope_yarn_original_max_position_embeddings` | `--rope-yarn-original-max-position-embeddings` | `NINFER_ROPE_YARN_ORIGINAL_MAX_POSITION_EMBEDDINGS` | `uint32` (`0` = auto) | Original training context $L_0$ (`0` reads model `config.json`, e.g. `262144`) |
| `rope_yarn_beta_fast` | `--rope-yarn-beta-fast` | `NINFER_ROPE_YARN_BETA_FAST` | `float > beta_slow` (`32.0`) | YaRN NTK-by-parts high-frequency correction bound |
| `rope_yarn_beta_slow` | `--rope-yarn-beta-slow` | `NINFER_ROPE_YARN_BETA_SLOW` | `float > 0` (`1.0`) | YaRN NTK-by-parts low-frequency correction bound |
| `rope_yarn_mscale` | `--rope-yarn-mscale` | `NINFER_ROPE_YARN_MSCALE` | `float >= 0` (`0.0` = auto) | Attention temperature multiplier (`0.0` = auto `0.1 * ln(factor) + 1.0`, applied uniformly as `mscale^2`) |

Full commented reference: [`serve/config/ninfer-metal.toml.example`](../serve/config/ninfer-metal.toml.example). Verified 64K / 128K / 512K / 1M hardware results: [KV Acceleration & 512K / 1M Benchmarks](benchmarks/kv_accel_512k_1m_benchmarks.md).

---

## 8. Low-Level CLI, Daemon & C++ Library (`miv/`)

1. **`m5rt_runner`** — Direct token-ID CLI runner (single-stream, `B=1..8` batch, `DFlash2`/`MTP`, NDJSON output):
   ```bash
   ./build/release/miv/m5rt_runner \
     --artifact /path/to/model.miv \
     --config /path/to/config.json \
     --prompt 151644,8948,198,2610,525,264 \
     --max-context 8192 --max-new-tokens 128
   ```
2. **`mseries_backendd`** — AF_UNIX NDJSON RPC v2 sidecar daemon (`--describe`, `hello`, `load`, `submit`, `cancel`, `reload_lora`, `trim_cache`, `set_scheduler_hint`, `shutdown`):
   ```bash
   ./build/release/miv/mseries_backendd --socket /tmp/ninfer-metal.sock --exit-on-disconnect
   ```
3. **`libomlx_m5_core_runtime.a`** — Embed `omlx::m5::Engine` directly via [`miv/include/omlx_m5/engine.h`](../miv/include/omlx_m5/engine.h).
4. **`omlx_m5_native`** — Optional Nanobind Python module (`-DOMLX_M5_BUILD_PYTHON=ON`).
