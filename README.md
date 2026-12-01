<p align="center"><img src="docs/assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>Native Metal 4 NAX, Compute ICB &amp; Dual-ANE LLM inference suite for Apple M5+ (core codename <code>miv</code>)</strong>
</p>

<p align="center">
  <a href="https://github.com/scoltzero/ninfer-metal/stargazers"><img src="https://img.shields.io/github/stars/scoltzero/ninfer-metal?style=flat-square&logo=github" alt="GitHub Stars" /></a>
  <a href="https://github.com/scoltzero/ninfer-metal/releases"><img src="https://img.shields.io/github/downloads/scoltzero/ninfer-metal/total?style=flat-square" alt="GitHub Downloads" /></a>
  <a href="https://github.com/scoltzero/ninfer-metal/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/release-v0.1.0-264742?style=flat-square" alt="Latest Release v0.1.0" /></a>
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
- **Standalone macOS desktop app (`miv-app/`, shipped)**: Native SwiftUI **`MIV.app`** bundling `ninfer-metal-serve`, an offline web console at `/`, model downloader, oQ and `MIVFP4`/`MIVFP4e` quantization studio, per-model **"KV 加速" (`KV Acceleration`)** UI with `256K / 512K / 1M` quick presets & live `KvAccelRuntimeSection` telemetry, sandboxed accuracy/context benchmarks, and one-click client connection profiles — ready to build and launch independently without installing oMLX or Python.
- **Standalone OpenAI server (`serve/`)**: Single C++20 binary (`ninfer-metal-serve`) hosting in-process `miv` and parallel Path B SPI v2 microkernels on one HTTP/SSE port (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`), with C++ BPE tokenizer, Jinja chat templates, `<think>` `reasoning_content` splitting, Qwen XML/JSON `<tool_call>` parsing, and full KV acceleration + Dynamic YaRN observability.
- **Single-copy tri-state NAX engine & `256K` prefill stack**: Offline `.miv` v2/v2.1 pre-tiling feeds `M=1..2` coalesced `SIMD QMV` (`1,037 GB/s` on `mivfp4`), `M=4..16` `0-ULP` `W4A16` speculative verify (`928 GB/s`, `Native MTP` / `DFlash2`), and `M>=32` `INT8×INT8` `W4A8` NAX prefill (`150–174.9 TF`, `0 B` spills) + `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0 from one resident weight copy (`1.0×`), with `affine4_g128` KV cache, `<think>`-aware rolling UMA prefix reuse, and dual-mode LoRA (`merge`/`bypass`).
- **UMA 2-tier KV acceleration (`ActKV-Lite` + `KVMem`) & `512K / 1M` ultra-long context (`miv/` + `serve/` + `miv-app/`)**: Architecture-aware 2-tier UMA `<->` NVMe SSD KV engine (`full_attention`, `hybrid_gdn_full_attn`, `mla_latent`) decoupling `logical_rope_tokens` from `active_kv_tokens` and physical/logical `KvPagePool` capacity — combining GPU observation-window page scoring + decaying-peak LRFU (`ActKV-Lite`), session-level NVMe offload/restore & multi-threaded NEON SDOT Quest page recall (`KVMem`), Chunked Prefill streaming eviction, tiered `Dynamic YaRN` (`<= orig_max` `1.0×` lossless / `2.0×` 512K / `4.0×` 1M with fast-math-immune 48-bit `2π` RoPE & cross-tier cache isolation), native `MTP` YaRN inheritance (`< 2 GiB` ICB safe), and `DFlash2` `> 256K` sliding-window local position re-anchoring.
- **Legacy `oMLX-extend` coexistence (archived in `archive/omlx-extend-final`)**: Previously shipped as a thin Provider SPI v2 overlay over `jundot/omlx` (`v0.8.4`); standalone `miv/` + `serve/` + `miv-app/` is now the primary release line (historical walkthrough preserved in [`docs/omlx-extend-guide.md`](docs/omlx-extend-guide.md)).

### Repository Layout (Standalone Deliverables)

| Directory | Deliverable | Responsibility |
|---|---|---|
| [`miv/`](miv/) | **MIV Core** | Pure C++20 / ObjC++ / Metal 4 NAX & Dual-ANE runtime (`libomlx_m5_core_runtime.a`), `ActKV-Lite` / `KVMem` / `Dynamic YaRN` 1M stack, `.metallib` kernels, `mseries_backendd` SPI v2 daemon, `m5rt_runner` |
| [`serve/`](serve/) | **Standalone Server** | Native C++20 OpenAI HTTP/SSE server (`ninfer-metal-serve`), embedded web UI (`/`), `/v1/models`·`/health`·`/metrics` KV/YaRN telemetry, default `ninfer-metal.toml`, 1-click `start_ninfer_serve.sh` |
| [`packer/`](packer/) | **Artifact Packer & Detector** | `.miv` v2/v2.1 container packer, offline NAX lane/tile repacker, and `< 5 ms` two-layer source compatibility detector (`m5_artifact.py`) |
| [`encoder/`](encoder/) | **MIVFP4 / MIVFP4e Encoder** | Hardware-co-designed 5-stage offline quantizer (SpinQuant + AWQ + FWHT-64 + GPTQ/LDLQ + Simulated-A8 MACaQ) & lossless `MXFP4`/`NVFP4` transcoder (`m5_mivfp4_quantize.py`) |
| [`miv-app/`](miv-app/) | **MIV Desktop App** | Standalone SwiftUI macOS application (`MIV.app`) bundling `ninfer-metal-serve`, KV Acceleration (`256K/512K/1M`) UI, model tools, quantization studio, and evaluation benchmarks |
| `omlx-extend/` *(archived)* | **Legacy oMLX-extend Layer** | Retired into `archive/omlx-extend-final` (see legacy visual guide [`docs/omlx-extend-guide.md`](docs/omlx-extend-guide.md)) |

---

## Performance at a Glance

> **Interactive Explorer**: Open the standalone zero-dependency **[Interactive Benchmark Dashboard](docs/benchmarks/dashboard.html)** (EN / 中文 + Light / Dark mode, or [preview online via HTMLPreview](https://htmlpreview.github.io/?https://github.com/scoltzero/ninfer-metal/blob/main/docs/benchmarks/dashboard.html)) to filter all 6 hardware benchmark pillars measured on physical **Apple M5 Ultra** (`80-GPU / 256 GiB` & `64-GPU / 96 GiB`) and **Apple M4** (`16 GiB`).

| Pillar | Headline Result | Verification |
|---|---|---|
| **Decode & `0-ULP` Speculative** | `Qwen3.8-27B-MIVFP4e`: **`61.01`** AR / **`154.26`** MTP / **`196.75 tok/s`** DFlash2 (`3.22×` AR, `15.66 GiB` UMA) | `100%` `0-ULP` (`AR == MTP == DF2`) |
| **Multi-User Concurrency** | `B=4` **`182.91 / 457.92 / 505.57 tok/s`** (`3.41×` oMLX); `Qwen3.6-35B-A3B` **`216.44`** (`B=1`) / **`846.29 tok/s`** (`B=8`, `+52.6%`) | `100%` `0-ULP` (`B=1/2/4`) |
| **`1K–256K` Cold Prefill & Microkernels** | `174.9 TF` Linear / `167.6 TF` SwiGLU+FWHT64+A8 / `1,037 GB/s` QMV; `16K` **`2,882.4 tok/s`**; `256K` **`107.1 s`** (`2,447.1 tok/s`, `3.24×`, `20.18 GiB`) | `0 B` spills (`3,088` PSOs), `240/240` NIAH |
| **`512K / 1M` Ultra-Long Context** | Linear `O(N)` prefill (`2,258→2,260 tok/s`), `O(1)` UMA (`+0.03–0.32 GiB`, `13.4×` pool), `1M` T2 **`160.6–171.3 tok/s`** DF2 / **`138.3 tok/s`** MTP (`<450 ms` TTFT) | **`36/36` (`100%`)** NIAH; `<=256K` `1.0×` lossless |
| **Quantized `DFlash2` Companions** | `DFlash2-MIVFP4` (`1.268 GiB`, **`-64.6%`**) / `Q8` (`2.074 GiB`, `-42.1%`): **`+7.9%`** greedy (`119.71`, peak `127.62`) / **`+12.7%`** A/B (`151.72 tok/s`), **`-2.61 GiB`** UMA | `100%` `0-ULP` Verify; `96K` `3/3` NIAH |
| **UMA 2-Tier KV & `16 GiB` M4** | M5U `64K/128K` **`+24.1% / +22.0%`** decode & **`8.98×`** NVMe switchback; M4 `524K` **`78.8×`** pool decoupling (`0.70 GiB` UMA) & **`48.9×`** NVMe TTFT | `21/21` + `3/3` NIAH; `100%` bit-exact restore |

### 1. Decode, `0-ULP` Speculative & Multi-User Concurrency

![Single-stream decode and 0-ULP speculative speedup](docs/assets/charts/decode-speedup.svg)

![Multi-user concurrency scaling aggregate throughput](docs/assets/charts/concurrency-scaling.svg)

- Native **`Qwen3.8-27B-MIVFP4e`** (`SpinQuant + Q8 NAX R1`, `~4.52 bpw / 14.3 GiB`) leads all 27B formats on single-stream and batched speculative decode (`61.01` AR / `154.26` MTP / `196.75` DF2 at `B=1`; `55.27 tok/s` 64K AR at `16.45 GiB` UMA, `-2.68 GiB` vs stock oMLX; `182.91 / 457.92 / 505.57 tok/s` at `B=4`), alongside **`NVFP4→MIVFP4e`** (`17.7 GiB`, `34.63 dB` SQNR: `46.90 / 121.33 / 171.18` at `B=1`, `362.63 / 418.51` at `B=4`), `MXFP4` (`186.74` / `496.60`), `oQ4e` (`185.23` / `500.57`), and MoE `Qwen3.6-35B-A3B` (`216.44` `B=1`, `846.29` `B=8`).

### 2. `1K–256K` Cold Prefill & `mivfp4` Tri-State Microkernels

![1K to 256K cold prefill throughput and 256K TTFT acceleration](docs/assets/charts/prefill-scaling.svg)

- On Apple10 M5 Ultra, `mivfp4` microkernels reach **`174.9 TFLOPS`** Linear / **`167.6 TFLOPS`** SwiGLU+FWHT64+A8 (`+5.9 / +6.1 TF` vs `oQ4`, `0 B` spills across `3,088` PSOs / `15` `.metallib`s), **`878 / 928 GB/s`** `T=8` Verify, and **`1,037 GB/s`** (`104.5%` DMA) `T=1` QMV. Under `W4A8 + Sage2 + MInference`, `Qwen3.8-27B-MIVFP4e` leads `oQ4e` across `1K–128K` (`+27.3%` at `1K`, peaking at **`2,882.4 tok/s`** at `16K`) and finishes `256K` cold prefill in **`107.1 s`** (`20.18 GiB` UMA, `-3.1 GiB` vs `oQ4e`), alongside `NVFP4→MIVFP4e` (`113.3 s`, `23.84 GiB`), `oQ4e` (`106.7 s`), and `MXFP4` (`110.5 s`) — **`240/240` (`100%`) Multi-Needle NIAH PASS**.

### 3. `512K / 1M` Ultra-Long Context (`Dynamic YaRN` + `ActKV-Lite` / `KVMem`)

![512K and 1M ultra-long context linear prefill, bounded UMA, and 1M speculative decode](docs/assets/charts/kv-512k-1m-scaling.svg)

### 4. Quantized SpinQuant-$R_1$ `DFlash2` Companions (`BF16` → `Q8` → `MIVFP4`)

![Quantized SpinQuant-R1 DFlash2 companion size, UMA, and speed comparison](docs/assets/charts/dflash2-quantized-companions.svg)

### 5. `64K / 128K` Decode Uplift, Multi-Session NVMe & Local `16 GiB` Apple M4

![UMA 2-tier KV ActKV-Lite and KVMem NVMe acceleration on M5 Ultra and 16 GiB Apple M4](docs/assets/charts/kv-nvme-m5-m4-accel.svg)

- Full measured tables & methodology: **[Interactive Benchmark Dashboard](docs/benchmarks/dashboard.html)**, **[KV Acceleration & `512K / 1M` Benchmarks](docs/benchmarks/kv_accel_512k_1m_benchmarks.md)**, **[`miv-v0.05` Release Notes](docs/releases/miv-v0.05-changelog.md)**, and **[Phase 3.1 `1K–256K` Acceptance Matrix](docs/benchmarks/m5ultra_phase3_1_256k_acceptance.md)**.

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

Contributors and coding agents can extend this roster via **[Microkernel Foundry](docs/microkernel-foundry.md)** (Path A mainline PR with contributor credit, or Path B parallel SPI v2 sidecar).

---

## Verified Models

The table below lists every real Hugging Face checkpoint empirically tested in this repository (all download URLs verified live), explicitly stating per-model verification coverage for **`KVMem` / `ActKV-Lite`** and **tiered `Dynamic YaRN`**:

| Model Name | Support Method | Download URL | Notes |
|---|---|---|---|
| **`scoltzero/Qwen3.8-27B-MIVFP4e`** | Ready-to-run `MIVFP4e` `.miv` v2.1 (`15.236 GiB`, `~4.52 bpw`, lossless BF16 VLM vision tower `0.858 GiB` under `ModelComponent::vision` at `0 B` text-mode UMA overhead, embedded MTP + SpinQuant $R_1$ basis); 5-stage offline quantized from upstream BF16 via `encoder/m5_mivfp4_quantize.py` / `MIV.app` | [huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e) *(base: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B))* | **KVMem / ActKV-Lite**: Individually verified (M5 Ultra 64K / 128K / 512K / 1M + multi-session NVMe archive/restore, AR / MTP / DFlash2, 100% NIAH). **Tiered Dynamic YaRN**: Verified (`<= 256K` `1.0×` lossless / `512K` `2.0×` / `1M` `4.0×`, incl. DFlash2 re-anchoring & decoupled MTP; `36/36` NIAH). |
| **`scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2`** | Ready-to-run `BF16` (`direct_bf16_v1`, `3.585 GiB`) DFlash2 draft `.miv` with SpinQuant $R_1$ orthogonally absorbed for `scoltzero/Qwen3.8-27B-MIVFP4e` | [huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2) *(base: [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2))* | **KVMem / ActKV-Lite**: Individually verified (M5 Ultra paired with `Qwen3.8-27B-MIVFP4e` at 64K / 128K / 512K / 1M; `2,048`-tok sliding-window ring KV isolated from target pool). **Tiered Dynamic YaRN**: Verified (`512K` `2.0×` / `1M` `4.0×` with `> 256K` sliding-window local position re-anchoring; `160.6–171.3 tok/s` at 1M Turn 2, `36/36` NIAH). |
| **`scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-Q8`** | Ready-to-run `Q8` (`oq_affine_q8_g64_bf16_v1`, `2.074 GiB`, `-42.1%` vs BF16, `8.5 bpw`, `45.43 dB` SQNR) DFlash2 draft `.miv` with SpinQuant $R_1$ synced to `scoltzero/Qwen3.8-27B-MIVFP4e` | [huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-Q8](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-Q8) *(base: [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2))* | **KVMem / ActKV-Lite**: Individually verified (M5 Ultra `96K` `kvmem_actkv` `3/3` NIAH, `119.4 tok/s`, `19.87 GiB` UMA; 3-prompt greedy `116.38 tok/s` `+4.9%` vs BF16, `-1.70 GiB` UMA, `3/3` `0-ULP` Verify). **Tiered Dynamic YaRN**: Verified (`96K` `4.0×` dynamic scaling `3/3` NIAH; 512K/1M not separately run). |
| **`scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4`** | Ready-to-run `MIVFP4` (`mivfp4_gauss_g64_s16_v1`, `1.268 GiB`, `-64.6%` vs BF16, `4.5 bpw`, `21.69 dB` SQNR, AWQ + local `FWHT-64` + SpinQuant $R_1$) DFlash2 draft `.miv` for `scoltzero/Qwen3.8-27B-MIVFP4e` | [huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4) *(base: [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2))* | **KVMem / ActKV-Lite**: Individually verified (M5 Ultra `96K` `kvmem_actkv` `3/3` NIAH, `127.1 tok/s` `+6.4%` vs Q8, `18.97 GiB` UMA; 3-prompt greedy `119.71 tok/s` `+7.9%` vs BF16, `-2.61 GiB` UMA, `3/3` `0-ULP` Verify). **Tiered Dynamic YaRN**: Verified (`96K` `4.0×` dynamic scaling `3/3` NIAH; 512K/1M not separately run). |
| **`scoltzero/Qwen3.6-35B-A3B-MIVFP4e`** | Ready-to-run Hybrid MoE (`256×8` + shared expert) `MIVFP4e` `.miv` v2.1 (`19.514 GiB`, `4.52 bpw`, `22.01 dB` SQNR, lossless BF16 VLM vision tower `0.832 GiB` under `ModelComponent::vision` at `0 B` text-mode UMA overhead, embedded MTP + SpinQuant $R_1$ basis); 5-stage offline quantized from upstream BF16 via `encoder/m5_mivfp4_quantize.py` / `MIV.app` | [huggingface.co/scoltzero/Qwen3.6-35B-A3B-MIVFP4e](https://huggingface.co/scoltzero/Qwen3.6-35B-A3B-MIVFP4e) *(base: [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B))* | **KVMem / ActKV-Lite**: Not individually tested. **Tiered Dynamic YaRN**: Not individually tested. *(M5 Ultra verified: `1,086` objects payload-verified via `omlx_m5_inspect_artifact --verify-payload`, `ninfer-metal-serve` Native MTP **`208.88 tok/s`**.)* |
| **`z-lab/Qwen3.8-27B-DFlash2`** | Upstream unrotated BF16 DFlash2 draft repacked to `.miv` (`packer/m5_artifact.py convert`, `direct_bf16_v1`) for non-SpinQuant targets (`oQ4e` / `MXFP4`) | [huggingface.co/z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) | **KVMem / ActKV-Lite**: Not individually tested in unrotated form *(verified via its $R_1$-synced `scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2*` companions above)*. **Tiered Dynamic YaRN**: Not individually tested in unrotated form *(M5 Ultra verified on `oQ4e`/`MXFP4` 1K–64K & `B=1/4` `0-ULP` decode)*. |
| **`Jundot/Qwen3.8-27B-oQ4e-mtp`** | `oQ4e` mixed-precision affine (`q4`/`q5`/`q8`, `g64` + embedded MTP) repacked to `.miv` v2 (`packer/m5_artifact.py convert --nax-pretile`, `oq_nax_lane_g64_v2`) | [huggingface.co/Jundot/Qwen3.8-27B-oQ4e-mtp](https://huggingface.co/Jundot/Qwen3.8-27B-oQ4e-mtp) | **KVMem / ActKV-Lite**: Not individually tested. **Tiered Dynamic YaRN**: Not individually tested. *(M5 Ultra verified: 1K–256K prefill `106.7 s`, 64K decode, `B=1/4` AR/MTP/DFlash2 `0-ULP`.)* |
| **`mlx-community/Qwen3.8-27B-mxfp4`** | Native MLX `MXFP4` (`E2M1 × UE8M0`, `g32`) repacked to `.miv` v2 (`packer/m5_artifact.py convert --nax-pretile`), or fast lossless `transcode-mivfp4` | [huggingface.co/mlx-community/Qwen3.8-27B-mxfp4](https://huggingface.co/mlx-community/Qwen3.8-27B-mxfp4) | **KVMem / ActKV-Lite**: Not individually tested. **Tiered Dynamic YaRN**: Not individually tested. *(M5 Ultra verified: 1K–256K prefill `110.5 s`, 64K decode, `B=1/4` AR/DFlash2 `0-ULP`.)* |
| **`RedHatAI/Qwen3.8-27B-MXFP4`** | `compressed-tensors` `MXFP4` (incl. `model_mtp.safetensors`) repacked to `.miv` v2 (`packer/m5_artifact.py convert --nax-pretile`) | [huggingface.co/RedHatAI/Qwen3.8-27B-MXFP4](https://huggingface.co/RedHatAI/Qwen3.8-27B-MXFP4) | **KVMem / ActKV-Lite**: Not individually tested. **Tiered Dynamic YaRN**: Not individually tested. *(Verified `.miv` packing & B0–B3 weight materialization/forward checks.)* |
| **`nvidia/Qwen3.8-27B-NVFP4`** (`→ MIVFP4e`) | Mixed `NVFP4 + FP8` locally transcoded to `MIVFP4e` `.miv` v2.1 (`packer/m5_artifact.py transcode-mivfp4` / `encoder/` / `MIV.app`, `17.7 GiB`, `34.63 dB` SQNR; FP8 layers promoted to `q8_lane_v2`) | [huggingface.co/nvidia/Qwen3.8-27B-NVFP4](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) *(upstream `NVFP4+FP8`, locally transcoded to `MIVFP4e`)* | **KVMem / ActKV-Lite**: Not individually tested. **Tiered Dynamic YaRN**: Not individually tested. *(M5 Ultra verified: 1K–256K prefill `113.3 s`, `B=1/4` AR/MTP/DFlash2 `0-ULP`.)* |
| **`mlx-community/Qwen3.8-27B-4bit`** | Uniform MLX 4-bit affine (`g64`) repacked to `.miv` v2 (`packer/m5_artifact.py convert --nax-pretile`) | [huggingface.co/mlx-community/Qwen3.8-27B-4bit](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) | **KVMem / ActKV-Lite**: Not individually tested. **Tiered Dynamic YaRN**: Not individually tested. *(Uniform 4-bit reference checkpoint verified for packing & format compatibility.)* |
| **`Jundot/Qwen3.6-35B-A3B-oQ4e-mtp`** | Hybrid MoE (`256×8` + shared expert) `oQ4e` + embedded MTP repacked to `.miv` v2 (`packer/m5_artifact.py convert --nax-pretile`) | [huggingface.co/Jundot/Qwen3.6-35B-A3B-oQ4e-mtp](https://huggingface.co/Jundot/Qwen3.6-35B-A3B-oQ4e-mtp) | **KVMem / ActKV-Lite**: Not individually tested. **Tiered Dynamic YaRN**: Not individually tested. *(Verified `.miv` MoE packing & M5 Ultra bringup inference.)* |
| **`OsaurusAI/Qwen3.6-35B-A3B-mxfp4`** | Hybrid MoE (`256×8` experts) native `MXFP4` + `affine8` gate repacked to `.miv` v2 (`packer/m5_artifact.py convert --nax-pretile`) | [huggingface.co/OsaurusAI/Qwen3.6-35B-A3B-mxfp4](https://huggingface.co/OsaurusAI/Qwen3.6-35B-A3B-mxfp4) | **KVMem / ActKV-Lite**: Not individually tested. **Tiered Dynamic YaRN**: Not individually tested. *(M5 Ultra verified: `216.44 tok/s` AR, `846.29 tok/s` `B=8`.)* |
| **`Qwen/Qwen3.6-27B`** | Upstream BF16 base model (locally quantizable to `MIVFP4e` via `encoder/` or repacked via `packer/`; early B0–B3 checks ran on community `oQ4e`/`MXFP4` derivatives since retired on HF) | [huggingface.co/Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | **KVMem / ActKV-Lite**: Not individually tested. **Tiered Dynamic YaRN**: Not individually tested. *(Historical B0–B3 dense hybrid `.miv` packing & materialization verified.)* |
| **`mlx-community/Qwen3.5-0.8B-MLX-4bit`** | MLX 4-bit affine (`g64`, 24L = 18 GDN + 6 Full-Attn) repacked to `.miv` v2 (`packer/m5_artifact.py convert --nax-pretile`) | [huggingface.co/mlx-community/Qwen3.5-0.8B-MLX-4bit](https://huggingface.co/mlx-community/Qwen3.5-0.8B-MLX-4bit) | **KVMem / ActKV-Lite**: Individually verified (M4 16 GiB 64K / 128K `actkv_lite` & `kvmem_actkv` + multi-session NVMe `48.9×` TTFT + `524K` `78.8×` decoupled streaming, `3/3` NIAH). **Tiered Dynamic YaRN**: Verified (`524K` `4.0×` dynamic scaling on M4 16 GiB, `3/3` NIAH). |
| **`mlx-community/Qwen3.5-4B-MLX-4bit`** | MLX 4-bit affine (`g64`) repacked to `.miv` v2 (`packer/m5_artifact.py convert --nax-pretile`) | [huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit) | **KVMem / ActKV-Lite**: Not individually tested. **Tiered Dynamic YaRN**: Not individually tested. *(Local M4 full-model `.miv` repack & forward correctness verified.)* |

> *Note on adapter coverage*: Beyond the real checkpoints above, `PureFullAttentionAdapter` (`full_attention`) and `MlaLatentAdapter` (`mla_latent`) are verified on GPU runtime suites (`omlx_m5_kv_arch_adapter`, `omlx_m5_kv_accel_runtime`, `omlx_m5_deepseek_mla`). Any model passing `packer/m5_artifact.py inspect-source` runs on the generalized `miv/` core.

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

# Quantize BF16 / FP16 / FP8 to mivfp4e (and optionally convert a companion DFlash2 draft together)
python3 encoder/m5_mivfp4_quantize.py \
  --source /path/to/bf16-or-fp8 \
  --output-dir /path/to/out-mivfp4e \
  --tier mivfp4e \
  --dflash2-dir /path/to/raw-dflash2 \
  --dflash2-quant q8   # bf16 | q8 | mivfp4
```

> [!IMPORTANT]
> **DFlash2 Draft Pairing Rule (SpinQuant `R₁`)**
>
> When **SpinQuant** is enabled (`--closed-loop` on, the default for `MIVFP4e` / `MIVFP4`), the DFlash2 draft **must** be converted with the exact rotation matrix `R₁` generated when that specific target model was quantized. Target and draft can be built separately, as long as the target model's `R₁` is created first and then used to convert the draft. This rule applies equally to **BF16**, **Q8**, and **MIVFP4** drafts:
>
> 1. **Quantizing target and draft together**: In `MIV.app`, pick the matching raw draft under **Companion DFlash2 Draft** (or pass `--dflash2-dir` on the CLI). The encoder directly applies the same `R₁` just computed for the target model — no manual pairing needed.
> 2. **Target already quantized, adding a draft later**: Keep `miv_rotation_basis.safetensors` inside the target model directory, then convert the **original raw DFlash2 weights** with `--rotation-basis <target-model-dir>` (only the draft needs to be converted):
>    ```bash
>    python3 encoder/m5_mivfp4_quantize.py \
>      --source /path/to/raw-dflash2 \
>      --output-dir /path/to/out-dflash2-q8 \
>      --dflash2-quant q8 \
>      --rotation-basis /path/to/out-mivfp4e
>    ```
>    *(Set `--dflash2-quant` to `bf16`, `q8`, or `mivfp4`; `--rotation-basis` accepts either the target model directory or the `miv_rotation_basis.safetensors` file path directly.)*
> 3. **Draft packaged standalone in `MIV.app` first**: Standalone DFlash2 packing in the App skips `R₁` by default (it targets unrotated `oQ4e` / `MXFP4` models). Quantizing a SpinQuant target model later will **not** automatically update that already-packaged draft — to pair it with your SpinQuant target, re-convert from the **original raw draft weights** using that target's `R₁` as shown in step 2.
>
> **Downloading third-party prebuilt models**: Having the same base model name, the same quantization tier, and loading without error is **not** enough to prove the rotation matrix `R₁` matches — the current runtime loader does not check an `R₁` fingerprint between target and draft. If both were quantized together, verify that the draft `model.miv`'s SHA-256 (`shasum -a 256 model.miv`) matches `companion_dflash2.artifact_sha256` inside the target's `model.miv.conversion.json`.
>
> **Note for Heretic users**: Modifying an existing `MIVFP4e` package in place preserves its original `R₁`, so the originally paired draft can still be reused. If you run Heretic on BF16 weights and re-quantize a fresh `MIVFP4e` package, always use the `miv_rotation_basis.safetensors` from the **new** target model directory to convert your draft.

### 3. Launch `serve/` or `MIV.app`

```bash
# 1-click standalone OpenAI server (auto-loads serve/config/ninfer-metal.toml, default port 8080)
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# 1M Ultra-Long Context with Dynamic YaRN + ActKV-Lite + KVMem NVMe 2-tier recall
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B-MIVFP4e \
  --max-context 1048576 --kv-dtype affine4_g128 \
  --kv-accel-mode kvmem_actkv --actkv-budget-tokens 16384 --actkv-reserve-tokens 2048 \
  --kvmem-disk-gb 32 --kvmem-recall-top-pages 16 --rope-scaling-mode dynamic_yarn

# Standalone SwiftUI MIV.app for macOS (includes per-model "KV 加速" 256K/512K/1M presets)
./miv-app/build-app.sh
open dist/MIV.app
```

---

## Explore Further

| Guide | What You Will Find |
|---|---|
| **[KV Acceleration & `512K / 1M` Benchmarks](docs/benchmarks/kv_accel_512k_1m_benchmarks.md)** | Verified M5 Ultra (`Qwen3.8-27B-MIVFP4e`, 64K / 128K / 512K / 1M + multi-session NVMe) and 16 GiB M4 (`Qwen3.5-0.8B`, 524K `78.8×` decoupled streaming) benchmark tables, Apple10 `<= 16 KiB` SRAM / `0 B` spill audit, and adapter matrix |
| **[Getting Started & Config](docs/getting-started.md)** | Prerequisites, zero-MLX CMake build (`miv/` + `serve/`), `packer/` & `encoder/` usage, `MIV.app` build & KV Acceleration presets, complete 15-key `kv_accel_*` / `rope_scaling_*` TOML/CLI/Env table, `/v1/models`·`/health`·`/metrics` observability, and low-level CLI/daemon usage |
| **[Architecture & Coexistence](docs/architecture.md)** | Standalone `miv/` + `serve/` + `miv-app/` architecture, UMA 2-tier `ActKV-Lite` + `KVMem` + decoupled streaming pool, tiered `Dynamic YaRN` & 48-bit `2π` RoPE, tri-state Metal 4 NAX + Dual-ANE 2.0 core, and Provider SPI v2 |
| **[Microkernel Foundry](docs/microkernel-foundry.md)** | Contributor & coding-agent guide for adding new M5+ model-family microkernels (DeepSeek MLA, Gemma, GLM, MiniMax) on top of the shared Metal 4 NAX substrate and Silicon-Squeeze Skill |
| **[Release Notes (`miv-v0.05`)](docs/releases/miv-v0.05-changelog.md)** | Phase 3.1 `1K–256K` prefill charts & matrix (`3.26×` 256K, `150–167 TF`), `mivfp4`/`mivfp4e` + Dual-ANE 2.0, `MIV.app`, `otool -L` / zero-spill audits, plus [`miv-v0.02`](docs/releases/miv-v0.02-changelog.md) & [`miv-v0.01`](docs/releases/miv-v0.01-changelog.md) baselines |
| **[Legacy `oMLX-extend` Visual Guide](docs/omlx-extend-guide.md)** | Historical 5-step screenshot walkthrough of the archived `oMLX-extend` host layer |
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
- **`ActKV-Lite` / `KVMem` / `Quest` & `YaRN` (`Dynamic YaRN`)** — Action-oriented LRFU eviction, 2-tier UMA `<->` NVMe session/page tiering with per-dimension `int8` NEON SDOT bounding-box recall, and NTK-by-parts RoPE scaling behind `miv`'s `512K / 1M` ultra-long context stack.
- **Multi-Token Prediction (`MTP`)** & **Position-Coupled Speculative Verification** — Embedded draft heads with zero-readback GPU verification (`position_coupled_v1`) and `<think>`-aware rolling UMA prefix reuse.
- **[`LoRA`](https://arxiv.org/abs/2106.09685)** (HF PEFT & `mlx-lm`) — Dual-mode load-time NAX tile fusion (`merge`) and runtime `BF16` low-rank hot-swap (`bypass`).

### Prefill, Quantization & Hardware Co-Design Techniques
- **OCP Microscaling (`MXFP4`)** & **NVIDIA `NVFP4`** — 4-bit `E2M1` microscaling weight formats natively accelerated on Apple10 NAX and losslessly transcoded to `mivfp4_e2m1`.
- **[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)** & **[`QuIP#` / Fast Walsh-Hadamard Transform (`FWHT`)](https://github.com/Cornell-RelaxML/quip-sharp)** — Offline Cayley-SGD orthogonal rotations ($R_1 / R_2$) and register-level `FWHT-64` incoherence transforms suppressing activation outliers for `INT8×INT8` `W4A8` prefill.
- **[`AWQ`](https://github.com/mit-han-lab/llm-awq)** & **[`DuQuant`](https://github.com/Hsu1023/DuQuant)** — Activation-aware channel smoothing migrated offline into coupled projections and normalization weights.
- **[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** & **`MACaQ`** — Rotated-domain Hessian error propagation and simulated-`INT8` discrete coordinate polishing behind `encoder/`'s `mivfp4` / `mivfp4e` pipeline.
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**, **[`SageAttention2` (`Sage2`)](https://github.com/thu-ml/SageAttention)**, **[`MInference`](https://github.com/microsoft/MInference)** & **[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** — Tiled NAX paged prefill attention, `INT8` QK + `FP16` PV quantization, dynamic vertical-slash block sparsity (`3.26×` 256K speedup at `100%` NIAH), and selective RAG KV recomputation.
- **[`Gated DeltaNet` (`GDN`)](https://arxiv.org/abs/2412.06464)** & **[`Flash Linear Attention` (`FLA`)](https://github.com/fla-org/flash-linear-attention)** — Chunkwise WY-form linear-attention prefill kernels (`gdn_chunk_nax`) and single-CB GPU UMA state continuation.
