<p align="center"><img src="docs/assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>Native Metal 4 NAX, Compute ICB &amp; Dual-ANE LLM inference suite for Apple M5+ (core codename <code>miv</code>)</strong>
</p>

<p align="center">
  <a href="https://github.com/scoltzero/ninfer-metal/stargazers"><img src="https://img.shields.io/github/stars/scoltzero/ninfer-metal?style=flat-square&logo=github" alt="GitHub Stars" /></a>
  <a href="https://github.com/scoltzero/ninfer-metal/releases"><img src="https://img.shields.io/github/downloads/scoltzero/ninfer-metal/total?style=flat-square" alt="GitHub Downloads" /></a>
  <a href="docs/releases/miv-v0.05-changelog.md"><img src="https://img.shields.io/badge/release-miv--v0.05-264742?style=flat-square" alt="Latest Release miv-v0.05" /></a>
  <img src="https://img.shields.io/badge/platform-Apple%20M5%2B%20%C2%B7%20macOS%2027%2B-18181b?style=flat-square" alt="Platform Apple M5+ macOS 27+" />
  <img src="https://img.shields.io/badge/backend-Metal%204%20NAX%20%2B%20Dual--ANE-4b6268?style=flat-square" alt="Backend Metal 4 NAX + Dual-ANE" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-52525b.svg?style=flat-square" alt="License GPL-3.0" /></a>
</p>

<div align="center">

**English** | [简体中文](docs/i18n/zh-CN/README.md) | [繁體中文](docs/i18n/zh-TW/README.md) | [日本語](docs/i18n/ja/README.md) | [한국어](docs/i18n/ko/README.md) | [Español](docs/i18n/es/README.md) | [Français](docs/i18n/fr/README.md) | [Deutsch](docs/i18n/de/README.md)

</div>

---

**`ninfer-metal`** is a pure C++20 / Objective-C++ / Metal 4 LLM inference suite built for Apple Silicon with hardware **Neural Accelerators (NAX)**, **Compute ICB**, and **Dual-ANE** (`M5 / M5 Pro / M5 Max / M5 Ultra`, `MTLGPUFamilyApple10+`, `macOS 27+`).

- **Zero Python, zero MLX runtime (`miv/` + `serve/`)**: Ships clean-Mac Mach-O binaries (`ninfer-metal-serve`, `mseries_backendd`, `m5rt_runner`, and hardware probes) and precompiled Metal 4 `.metallib` shaders linked solely against Apple system frameworks — zero Xcode, Python, or Homebrew runtime dependencies.
- **Standalone macOS desktop app (`miv-app/`, shipped)**: Native SwiftUI **`MIV.app`** bundling `ninfer-metal-serve`, an offline web console at `/`, model downloader, oQ and `MIVFP4`/`MIVFP4e` quantization studio, sandboxed accuracy/context benchmarks, and one-click client connection profiles — ready to build and launch independently without installing oMLX or Python.
- **Standalone OpenAI server (`serve/`)**: Single C++20 binary (`ninfer-metal-serve`) hosting in-process `miv` and parallel Path B SPI v2 microkernels on one HTTP/SSE port (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`), with C++ BPE tokenizer, Jinja chat templates, `<think>` `reasoning_content` splitting, and Qwen XML/JSON `<tool_call>` parsing.
- **Single-copy tri-state NAX engine & `256K` prefill stack**: Offline `.miv` v2/v2.1 pre-tiling feeds `M=1..2` coalesced `SIMD QMV` (`1,037 GB/s` on `mivfp4`), `M=4..16` `0-ULP` `W4A16` speculative verify (`928 GB/s`, `Native MTP` / `DFlash2`), and `M>=32` `INT8×INT8` `W4A8` NAX prefill (`150–174.9 TF`, `0 B` spills) + `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0 from one resident weight copy (`1.0×`), with `affine4_g128` KV cache, `<think>`-aware rolling UMA prefix reuse, and dual-mode LoRA (`merge`/`bypass`).
- **Drop-in `oMLX-extend` coexistence (`omlx-extend/` + `omlx/`)**: Extends upstream `jundot/omlx` (`v0.8.4`) with **`miv Core Backend`** over an `AF_UNIX` Provider SPI v2 sidecar — adapted `.miv` models route automatically in O(1), unadapted models stay on Stock MLX untouched, and sidecar + MLX models share UMA under one memory budget.

### Repository Layout (6 Separated Deliverables)

| Directory | Deliverable | Responsibility |
|---|---|---|
| [`miv/`](miv/) | **MIV Core** | Pure C++20 / ObjC++ / Metal 4 NAX & Dual-ANE runtime (`libomlx_m5_core_runtime.a`), `.metallib` kernels, `mseries_backendd` SPI v2 daemon, `m5rt_runner` |
| [`serve/`](serve/) | **Standalone Server** | Native C++20 OpenAI HTTP/SSE server (`ninfer-metal-serve`), embedded web UI (`/`), shared `ninfer-metal.toml`, 1-click `start_ninfer_serve.sh` |
| [`packer/`](packer/) | **Artifact Packer & Detector** | `.miv` v2/v2.1 container packer, offline NAX lane/tile repacker, and `< 5 ms` two-layer source compatibility detector (`m5_artifact.py`) |
| [`encoder/`](encoder/) | **MIVFP4 / MIVFP4e Encoder** | Hardware-co-designed 5-stage offline quantizer (SpinQuant + AWQ + FWHT-64 + GPTQ/LDLQ + Simulated-A8 MACaQ) & lossless `MXFP4`/`NVFP4` transcoder (`m5_mivfp4_quantize.py`) |
| [`miv-app/`](miv-app/) | **MIV Desktop App** | Standalone SwiftUI macOS application (`MIV.app`) bundling `ninfer-metal-serve`, model tools, quantization studio, and evaluation benchmarks |
| [`omlx-extend/`](omlx-extend/) | **oMLX-extend App Layer** | Thin Provider SPI v2 overlay, upstream `jundot/omlx` (`omlx/`) 3-way sync scripts, DMG packager, and microkernel registry |

---

## Performance at a Glance

![Single-stream decode and 0-ULP speculative speedup](docs/assets/charts/decode-speedup.svg)

![1K to 256K cold prefill throughput and 256K TTFT acceleration](docs/assets/charts/prefill-scaling.svg)

![Multi-user concurrency scaling aggregate throughput](docs/assets/charts/concurrency-scaling.svg)

Measured on physical Apple M5 Ultra (`80-GPU / 256 GiB` and `64-GPU / 96 GiB`) in clean isolated subprocesses:
- **Decode & `0-ULP` Speculative**: Native **`Qwen3.8-27B-MIVFP4e`** (`SpinQuant + Q8 NAX R1`, `~4.52 bpw / 14.3 GiB`) leads all 27B formats on speculative throughput — **`61.01 tok/s`** AR (`15.66 GiB` UMA, `+12.9%` vs `oQ4e`), **`154.26 tok/s`** Native MTP (`+9.8%` vs `oQ4e 140.48`, `+49.4%` vs stock oMLX), **`196.75 tok/s`** DFlash2 (`3.22×` AR, beating `MXFP4 186.74` & `oQ4e 185.23`), **`182.91 / 457.92 / 505.57 tok/s`** at `B=4` (`AR / MTP / DFlash2`, `3.41×` oMLX, `100%` `0-ULP` parity across `AR/MTP/DF2` & `B=1/2/4`), and **`55.27 tok/s`** `64K` AR at **`16.45 GiB` UMA** (`-2.68 GiB` vs stock oMLX aff4); **`NVFP4→MIVFP4e`** (`17.7 GiB`, `34.63 dB` SQNR) hits **`46.90 tok/s`** AR, **`121.33 tok/s`** MTP, **`171.18 tok/s`** DFlash2, and **`418.51 tok/s`** at `B=4` DFlash2 (`362.63` MTP `B=4`, `MTP == DFlash2` & `B=1/2/4` spec `0-ULP` verified); `Qwen3.8-27B` `MXFP4` / `oQ4e` reach **`186.74 / 185.23 tok/s`** (`DFlash2`) and **`496.60 / 500.57 tok/s`** (`B=4`); `Qwen3.6-35B-A3B` reaches **`216.44 tok/s`** AR (`+23.7%`) and **`846.29 tok/s`** at `B=8` (`+52.6%`).
- **`1K–256K` Cold Prefill & `mivfp4` Tri-State Microkernels**: On Apple10 M5 Ultra, `mivfp4` kernels reach **`174.9 TFLOPS`** Linear / **`167.6 TFLOPS`** SwiGLU+FWHT64+A8 (`+5.9 / +6.1 TF` vs `oQ4`, `0 B` spills across all `3,088` PSOs / `15` `.metallib`s), **`878 / 928 GB/s`** `T=8` Verify, and **`1,037 GB/s`** (`104.5%` DMA) `T=1` QMV. End-to-end under `W4A8 + Sage2 + MInference`, **`Qwen3.8-27B-MIVFP4e`** leads `oQ4e` across `1K–128K` (peaking at **`2,882.4 tok/s`** at `16K`, `+27.3%` at `1K`) and completes **`256K` cold prefill in `107.1 s` (`2,447.1 tok/s`, `3.24×` vs `v0.03 BF16`)** at **`20.18 GiB` UMA** (`-3.1 GiB` vs `oQ4e`); `NVFP4→MIVFP4e` hits **`2,657.2 tok/s`** (`16K`) and **`113.3 s` (`2,312.8 tok/s`, `3.06×`)** at `256K` (`23.84 GiB` UMA), alongside `oQ4e` (`106.7 s`) and `MXFP4` (`110.5 s`) — **`240/240` (`100%`) Multi-Needle NIAH PASS**.
- All five charts (including `64K` stability and multi-turn rolling UMA memory flatness) and full hardware tables are in **[`miv-v0.05` Release Notes](docs/releases/miv-v0.05-changelog.md)** and **[Phase 3.1 `1K–256K` Acceptance Matrix](docs/benchmarks/m5ultra_phase3_1_256k_acceptance.md)**.

---

## Supported Models, Packer, Encoder & Microkernels

### 1. Packer & Compatibility Detector ([`packer/m5_artifact.py`](packer/README.md))

Before packing or loading any checkpoint, the built-in **O(1) Two-Layer Compatibility Detector** (`inspect-source`, `< 5 ms`, header-only with zero weight reads) directly reports whether a model is supported and why:
- **Layer 1 (Graph Capability Gate)**: Validates topology, `head_dim`, GDN / GQA parameters, MoE geometry, optional `q_norm`/`k_norm`, optional attention output gate, and tied `lm_head`.
- **Layer 2 (Per-Tensor Repack Planner)**: Inspects every weight tensor's quantization format, auto-strips non-text VLM towers (`visual.*`, `vision_tower.*`, `audio_tower.*`, etc.), and emits exact `blocker_code` diagnostics for unsupported schemes (e.g., AWQ/GPTQ `.qweight` or MLA).

| Source Weight Family | Supported Formats | Packed `.miv` v2/v2.1 NAX Layout | Notes |
|---|---|---|---|
| **`oQ` Affine Series** | `q3`, `q4`, `q5`, `q6`, `q8` (`g64` / `g128`, incl. mixed `oQ4e` & `affine8`) | `oq_nax_lane_g64_v2` / `oq_nax_lane_g128_v2` (`oq_nax_tiled_g64_v1` compat) | Zero-copy NAX lane layout; native `161–167 TF` `W4A8` prefill + exact `W4A16` decode |
| **`MXFP4` Series** | MLX `MXFP4` & `compressed-tensors` `mxfp4-pack-quantized` (`E2M1 × UE8M0`, `g32`) | `mx_nax_tiled_bk128_v1` (or lossless transcode to `mivfp4_e2m1`) | Native `150–155 TF` `W4A8` prefill + `0-ULP` decode; supports per-layer `MXFP4 + affine8` mixed models |
| **Full Precision** | `BF16`, `FP16` (and per-tensor mixed `BF16`/`FP16` + quantized) | `direct_bf16_v1` / `direct_f16_v1` | Direct lossless packing for unquantized checkpoints or `DFlash2` draft weights |
| **Native `MIVFP4` / `MIVFP4e`** | `mivfp4_e2m1_g64_s16_v1`, `mivfp4_gauss_g64_s16_v1` (`+ q8_lane_v2`) | `mivfp4_nax_lane_g64_v2` / `mivfp4_expert_nax_lane_g64_v2` | Single-copy `4.50 bpw` / `~4.52 bpw`, Canonical Pad-on-Pack (`K % 64 == 0`), `0` zero-point `ra` overhead |
| **Companion Speculative** | `DFlash2DraftModel` (`BF16`), embedded `MTP` heads | Native `.miv` (`extract-mtp` / `bundle-mtp`) | Co-repacked alongside target checkpoints |

### 2. Encoder & Source Format Routing ([`encoder/m5_mivfp4_quantize.py`](encoder/README.md))

The offline encoder includes a header-only source classifier (`classify_mivfp4_source`) that enforces optimal routing across mainstream weight formats:

| Source Format | Encoder Policy | Output Artifact | Why |
|---|---|---|---|
| **`MXFP4` / `NVFP4`** | **Lossless / High-Fidelity Transcode** (`transcode-mivfp4`) | `mivfp4_e2m1_g64_s16_v1` (`4.50 bpw`) | Folds `G=16` sub-scales directly in integer space (`>99.8%` `0-ULP` blocks on `MXFP4`, high-fidelity `g16 E4M3` transfer on `NVFP4`) in seconds |
| **`oQ` Series (`oQ3–oQ8` / `oQ4e`)** | **Secondary Conversion Forbidden** (`[oq_requant_forbidden]`) | **Recommended: `packer/` native `miv` repack** (`oq_nax_lane_g64_v2`) | `oQ` weights already run natively at `161–167 TF` INT8×INT8 in `miv/`; lossy 4-bit re-quantization is blocked in UI & default CLI (allowed only as a 4×-lower-memory auxiliary sensitivity model) |
| **`BF16` / `FP16` / `FP8`** | **Full 5-Stage Quantize & Repack** (or lossless `BF16`/`FP16` repack via `packer/`) | `mivfp4` (`4.50 bpw`, `MIV_GAUSS_I8`) or `mivfp4e` (`~4.52 bpw`, mixed `+ q8_lane_v2`) | Runs offline SpinQuant $R_1/R_2$ (sync-absorbing `DFlash2.fc` / `MTP.fc`) → AWQ/DuQuant smoothing → Pad-on-Pack + `FWHT-64` → GPTQ/LDLQ → Simulated-A8 `MACaQ` |

### 3. `miv` Core Supported Model Families & Microkernel Roster

`miv/` no longer relies on a rigid `model_type` whitelist; any checkpoint passing `packer/m5_artifact.py inspect-source` and `QwenForward::supports_config` runs natively on Metal 4 NAX:

| Model Family / Topology | Supported Variants & Geometry | Formats | Mode | Credit / Source |
|---|---|---|---|---|
| **Qwen3.5 / 3.6 / 3.8 Hybrid Dense** (`gdn_hybrid_gqa`) | `0.8B – 27B`, 3:1 GDN + GQA, optional `Native MTP` & `DFlash2`, VLM text stripping | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | Path A (Mainline) | `ninfer-metal` core |
| **Qwen3.5 / 3.6 / 3.8 Hybrid MoE** (`gdn_hybrid_gqa` + MoE) | `35B-A3B`, `122B-A10B` (`256×8` + shared expert), `DFlash2` / `MTP` | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | Path A (Mainline) | `ninfer-metal` core |
| **Universal Pure-Attention GQA + SwiGLU** (`pure_gqa_swiglu`) | Dense & MoE (`2..256` experts, `top-1..8`, optional shared expert); e.g. **Qwen2.5 / Qwen3, Llama 3/3.1/3.2/3.3, Mistral / Mixtral** (`head_dim` `64/128/256`, optional `q_norm`/`k_norm`, optional `attn_output_gate`, tied `lm_head`) | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | Path A (Mainline) | `ninfer-metal` core |
| **Speculative Draft Models** (`dflash2_draft`, `MTP`) | `DFlash2DraftModel` (0.8B–122B Qwen3.5–3.8 ecosystem) & embedded `MTP` | `BF16`, `oQ`, `MXFP4`, `MIVFP4` | Path A (Mainline) | `ninfer-metal` core |
| *DeepSeek MLA, Gemma (GeGLU/Softcap), GLM, MiniMax, custom routers* | *Architecture-specific operators* | *Open* | Path A / Path B | **[Join Microkernel Foundry →](docs/microkernel-foundry.md)** |

Contributors and coding agents can extend this roster via **[Microkernel Foundry](docs/microkernel-foundry.md)** (Path A mainline PR with contributor credit, or Path B parallel SPI v2 sidecar registered in [`omlx-extend/registry/microkernels.json`](omlx-extend/registry/microkernels.json)).

---

## Quick Start

### 1. Build `miv/` Core & `serve/` Standalone Server (Zero MLX / Zero Python)

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOMLX_M5_BUILD_NAX_METALLIB=ON \
  -DOMLX_M5_BUILD_MLX_LEGACY_SMOKE=OFF \
  -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release
```

### 2. Inspect, Pack, or Encode a Model

```bash
# Check compatibility in < 5 ms
python3 packer/m5_artifact.py inspect-source --source /path/to/model --json

# Repack oQ / MXFP4 / BF16 / FP16 to .miv v2
python3 packer/m5_artifact.py convert --source /path/to/model --output /path/to/model/model.miv --source-repo org/model --nax-pretile

# Or quantize BF16 / FP16 / FP8 to mivfp4e (or transcode MXFP4 / NVFP4)
python3 encoder/m5_mivfp4_quantize.py --source /path/to/bf16-or-fp8 --output-dir /path/to/out-mivfp4e --tier mivfp4e
```

### 3. Launch `serve/`, `MIV.app`, or `oMLX-extend`

```bash
# 1-click standalone OpenAI server (auto-loads serve/config/ninfer-metal.toml, default port 8080)
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# Standalone SwiftUI MIV.app for macOS
./miv-app/build-app.sh
open dist/MIV.app

# Verify oMLX-extend SPI v2 coexistence layer
./omlx-extend/scripts/apply_spi_patch.sh --omlx-dir ./omlx --check-only
```

---

## Explore Further

| Guide | What You Will Find |
|---|---|
| **[`oMLX-extend` Visual Guide](docs/omlx-extend-guide.md)** | 5-step screenshot walkthrough of `oMLX` on macOS: microkernel cards, active engine badges, auto-routing / Stock MLX toggle, MTP / DFlash2 & 4-bit KVQuant, and 1-click shared config |
| **[Getting Started & Config](docs/getting-started.md)** | Prerequisites, zero-MLX CMake build (`miv/` + `serve/`), `packer/` & `encoder/` usage, `MIV.app` build, 1-click `serve/scripts/start_ninfer_serve.sh`, `oMLX-extend` sidecar setup, `serve/config/ninfer-metal.toml` (incl. prefill/ANE/LoRA switches), and low-level CLI/daemon usage |
| **[Architecture & Coexistence](docs/architecture.md)** | 6-product root architecture, tri-state Metal 4 NAX + Dual-ANE 2.0 core (`miv/`), standalone `serve/` + `miv-app/`, Provider SPI v2, O(1) auto-routing, UMA memory coordination, and atomic symlink hot-update |
| **[Microkernel Foundry](docs/microkernel-foundry.md)** | Contributor & coding-agent guide for adding new M5+ model-family microkernels (DeepSeek MLA, Gemma, GLM, MiniMax) on top of the shared Metal 4 NAX substrate and Silicon-Squeeze Skill |
| **[Release Notes (`miv-v0.05`)](docs/releases/miv-v0.05-changelog.md)** | Phase 3.1 `1K–256K` prefill charts & matrix (`3.26×` 256K, `150–167 TF`), `mivfp4`/`mivfp4e` + Dual-ANE 2.0, `MIV.app`, 6-product split, `otool -L` / zero-spill audits, plus [`miv-v0.02`](docs/releases/miv-v0.02-changelog.md) & [`miv-v0.01`](docs/releases/miv-v0.01-changelog.md) baselines |
| **[Roadmap](docs/roadmap/README.md)** | Planned milestones and design specifications |
| **[Documentation Index](docs/README.md)** | Full 8-language doc mirror, hardware guides, SKU calibrations (`64-GPU` / `80-GPU`), backend specs, and certification standards |

---

## Acknowledgments

### Ecosystem, Serving & Speculative Foundations
- **[`jundot/omlx`](https://github.com/jundot/omlx)** — Upstream oMLX inference server and macOS app extended via `oMLX-extend`.
- **[`Neroued/ninfer`](https://github.com/Neroued/ninfer)** — Reference native inference engine inspiring explicit memory ownership, deterministic scheduling, and C++ text utilities.
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — Upstream `common/jinja` (`llama-jinja`) enabling zero-Python C++ chat template rendering in `serve/`.
- **[`z-lab/dflash`](https://github.com/z-lab/dflash)** & **[`bstnxbt/dflash-mlx`](https://github.com/bstnxbt/dflash-mlx)** — DFlash / DFlash2 block-diffusion speculative decoding architecture and Apple Silicon draft model ecosystem.
- **[`p-e-w/heretic`](https://github.com/p-e-w/heretic)** & **[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)** — Upstream Heretic training-free model modification framework, Apple Silicon MLX port, and community quantized weights.

### Decode Optimization Techniques
- **[`KVQuant`](https://github.com/SqueezeAILab/KVQuant)** & **[`FOSCAR`](https://github.com/FutureMLS-Lab/FOSCAR)** — Low-bit KV cache quantization and affine-folding decode attention behind `miv`'s `0-ULP` `affine4_g128` Metal 4 NAX kernels.
- **[`FlashDecoding`](https://github.com/Dao-AILab/flash-attention)** — Split-KV parallel online-softmax reduction sustaining flat decode throughput from `2K` to `64K+` context.
- **Multi-Token Prediction (`MTP`)** & **Position-Coupled Speculative Verification** — Embedded draft heads with zero-readback GPU verification (`position_coupled_v1`) and `<think>`-aware rolling UMA prefix reuse.
- **[`LoRA`](https://arxiv.org/abs/2106.09685)** (HF PEFT & `mlx-lm`) — Dual-mode load-time NAX tile fusion (`merge`) and runtime `BF16` low-rank hot-swap (`bypass`).

### Prefill, Quantization & Hardware Co-Design Techniques
- **OCP Microscaling (`MXFP4`)** & **NVIDIA `NVFP4`** — 4-bit `E2M1` microscaling weight formats natively accelerated on Apple10 NAX and losslessly transcoded to `mivfp4_e2m1`.
- **[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)** & **[`QuIP#` / Fast Walsh-Hadamard Transform (`FWHT`)](https://github.com/Cornell-RelaxML/quip-sharp)** — Offline Cayley-SGD orthogonal rotations ($R_1 / R_2$) and register-level `FWHT-64` incoherence transforms suppressing activation outliers for `INT8×INT8` `W4A8` prefill.
- **[`AWQ`](https://github.com/mit-han-lab/llm-awq)** & **[`DuQuant`](https://github.com/Hsu1023/DuQuant)** — Activation-aware channel smoothing migrated offline into coupled projections and normalization weights.
- **[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** & **`MACaQ`** — Rotated-domain Hessian error propagation and simulated-`INT8` discrete coordinate polishing behind `encoder/`'s `mivfp4` / `mivfp4e` pipeline.
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**, **[`SageAttention2` (`Sage2`)](https://github.com/thu-ml/SageAttention)**, **[`MInference`](https://github.com/microsoft/MInference)** & **[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** — Tiled NAX paged prefill attention, `INT8` QK + `FP16` PV quantization, dynamic vertical-slash block sparsity (`3.26×` 256K speedup at `100%` NIAH), and selective RAG KV recomputation.
- **[`Gated DeltaNet` (`GDN`)](https://arxiv.org/abs/2412.06464)** & **[`Flash Linear Attention` (`FLA`)](https://github.com/fla-org/flash-linear-attention)** — Chunkwise WY-form linear-attention prefill kernels (`gdn_chunk_nax`) and single-CB GPU UMA state continuation.
