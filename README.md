<p align="center"><img src="docs/assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>A Pure Metal 4 / NAX inference engine for the Apple M5 series, tailored to each model architecture.</strong>
</p>

<p align="center">
  <a href="https://github.com/scoltzero/ninfer-metal/stargazers"><img src="https://img.shields.io/github/stars/scoltzero/ninfer-metal?style=flat-square&logo=github" alt="GitHub Stars" /></a>
  <a href="https://github.com/scoltzero/ninfer-metal/releases"><img src="https://img.shields.io/github/downloads/scoltzero/ninfer-metal/total?style=flat-square" alt="GitHub Downloads" /></a>
  <a href="https://github.com/scoltzero/ninfer-metal/releases/tag/v0.2.4"><img src="https://img.shields.io/badge/release-v0.2.4-264742?style=flat-square" alt="Latest Release v0.2.4" /></a>
  <img src="https://img.shields.io/badge/platform-Apple%20M5%20Series%20%C2%B7%20macOS%2027%2B-18181b?style=flat-square" alt="Platform Apple M5 Series macOS 27+" />
  <img src="https://img.shields.io/badge/backend-Pure%20Metal%204%20%2F%20NAX%20%2B%20Dual--ANE-4b6268?style=flat-square" alt="Backend Pure Metal 4 / NAX + Dual-ANE" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-52525b.svg?style=flat-square" alt="License GPL-3.0" /></a>
</p>

<div align="center">

**English** | [简体中文](docs/i18n/zh-CN/README.md) | [繁體中文](docs/i18n/zh-TW/README.md) | [日本語](docs/i18n/ja/README.md) | [한국어](docs/i18n/ko/README.md) | [Español](docs/i18n/es/README.md) | [Français](docs/i18n/fr/README.md) | [Deutsch](docs/i18n/de/README.md)

</div>

---

**`ninfer-metal`** (core codename **`miv`**) is a zero-Python, zero-MLX local LLM inference engine written in pure C++20, Objective-C++, and **Metal 4 / NAX** exclusively for **Apple10 (`MTLGPUFamilyApple10+`, Apple M5 series and newer)** on `macOS 27+`. Pre-Apple10 Macs (`M1–M4`) are supported **as remote clients only** (via `MIV.app` External mode or HTTP/client scripts); the inference engine fails fast at startup on Apple9 and older GPUs. Instead of forcing disparate models through one generic kernel path, `miv` pairs custom **`MIVFP4e`** weight encoding with architecture- and geometry-tailored Metal 4 microkernels to push Apple Silicon close to its physical bandwidth and compute rooflines.

- **Zero-dependency bare Metal (`miv/`)**: Native Mach-O binaries and precompiled Metal 4 `.metallib` shaders linked solely against Apple system frameworks — zero Python, MLX, Xcode, or Homebrew runtime dependencies.
- **Architecture- & geometry-tailored microkernels**: Physically isolated Metal 4 NAX, Compute ICB, and Dual-ANE kernels (`SIMD QMV`, `0-ULP` Verify, `INT8×INT8 W4A8`, `GDN`, `QSA`, `4-Stream HC`, `PLE`) enforcing `0 B` AGX register spills across all `.metallib`s.
- **Custom `MIVFP4e` format (`encoder/` + `packer/`)**: Hardware-co-designed 5-stage offline quantization (SpinQuant + AWQ + FWHT-64 + GPTQ + Simulated-A8 MACaQ) feeding decode, speculative verify, and prefill from a single `1.0×` weight copy.
- **Embedded Rust SMG gateway (`serve/`)**: Production OpenAI & Anthropic HTTP/SSE server powered by Shepherd Model Gateway (`smg`), with 9-harness compatibility (Claude Code, Codex, etc.) and unified L3 canonical tool-turn `PostDecode` caching.
- **Ultra-long context & tiered UMA memory**: Supports `affine4_g128` KV, rolling prefix caching, on-demand SSD `mmap` PLE offloading, and `ActKV-Lite + KVMem + Dynamic YaRN` 2-tier UMA/NVMe context extension up to `1M` tokens.
- **Standalone macOS desktop app (`miv-app/`)**: Native SwiftUI **`MIV.app`** bundling `ninfer-metal-serve`, offline web UI, one-click `MIVFP4e` quantization studio, `256K/512K/1M` KV presets, and client harness config generators.

| Directory | Deliverable | Responsibility |
|---|---|---|
| [`miv/`](miv/) | **MIV Core** | Pure C++20 / ObjC++ / Metal 4 NAX & Dual-ANE runtime (`libomlx_m5_core_runtime.a`), `.metallib` microkernels, `mseries_backendd`, `m5rt_runner` |
| [`serve/`](serve/) | **Standalone Server** | `ninfer-metal-serve` with embedded Rust `smg` gateway, 9-harness compatibility, L3 tool-turn cache, `/metrics`, and `start_ninfer_serve.sh` *(legacy `cpp-httplib` archived unlinked in `serve/legacy/`)* |
| [`encoder/`](encoder/) | **MIVFP4 / MIVFP4e / MIVT2.5e Encoder** | 5-stage offline quantizer & `MXFP4`/`NVFP4` transcoder (`m5_mivfp4_quantize.py`) + local trellis encoder for `DeepSeek-V4.1-Flash-1214` (`m5_mivt_quantize.py`) |
| [`packer/`](packer/) | **Artifact Packer & Detector** | `< 5 ms` two-layer compatibility detector (`inspect-source`) & single-copy `.miv` v2/v2.1 NAX pre-tiler (`m5_artifact.py`) |
| [`miv-app/`](miv-app/) | **MIV Desktop App** | Standalone SwiftUI **`MIV.app`** for macOS |

---

## Quick Start

### 1. Launch `MIV.app` (Fastest)

```bash
./miv-app/build-app.sh
open dist/MIV.app
```

### 2. Build Core & Server from Source (Zero Python / Zero MLX)

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release -DOMLX_M5_BUILD_NAX_METALLIB=ON -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release
```

### 3. Quantize to `MIVFP4e` and Start Serving

```bash
# Quantize BF16 / FP16 / FP8 to MIVFP4e (add --dflash2-dir /path/to/raw-dflash2 --dflash2-quant mivfp4 to pair a draft)
python3 encoder/m5_mivfp4_quantize.py --source /path/to/bf16-or-fp8 --output-dir /path/to/model-mivfp4e --tier mivfp4e

# Start standalone OpenAI / Anthropic server (default port 8080, auto-loads serve/config/ninfer-metal.toml)
./serve/scripts/start_ninfer_serve.sh /path/to/model-mivfp4e
```

> **Full Setup & Advanced Configuration**:
> - **[Getting Started & Configuration](docs/getting-started.md)** — Full build flags, `packer/` compatibility checks & format routing, **`512K / 1M` `Dynamic YaRN + ActKV-Lite + KVMem` switches**, `ninfer-metal.toml` reference, Path B `--providers-dir`, and Clean-Mac release packaging.
> - **[DFlash2 Companion & SpinQuant $R_1$ Pairing Rule](docs/getting-started.md#24-dflash2-companion-quantization--spinquant-r_1-pairing-rule)** — Exact $R_1$ pairing workflow for BF16/Q8/MIVFP4 drafts, SHA-256 verification, Heretic compatibility, and Qwen4 DFlash2 notes.

---

## Supported Models

`ninfer-metal` focuses its deepest silicon squeezing on five flagship models in our custom **`MIVFP4e`** / **`MIVT2.5e`** formats (`4.5–4.7 bpw` single-copy mixed Gauss-FP4 + targeted Q8 protection + `FWHT-64` + NAX lane pre-tiling for `27B–180B` models, and `~2.55 bpw` mixed 2.5/3-bit trellis quantization for `763B` on 256 GiB M5 Ultra).

| Model | Architecture & Geometry | Recommended Format | Model Acquisition | Notes & Recommended Concurrency |
|---|---|---|---|---|
| **Qwen3.8-27B** | 3:1 GDN + GQA Dense (`27B`, 64L = 48 GDN + 16 GQA, `H=5120`) | **`MIVFP4e`**<br>*(optional `DFlash2-MIVFP4` or embedded `MTP`)* | • **Official HF Mirror**: [`scoltzero/Qwen3.8-27B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e) *(+ [`DFlash2-MIVFP4`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4))*<br>• **Local Encode**: One-click quantize from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) via `encoder/` (+ draft from [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)) | **Recommended concurrency: `B = 1–4`** *(256 GiB M5 Ultra; `B = 1–2` on 96 GiB)*. `15.24 GiB` artifact incl. lossless VLM vision tower (`0 B` text-mode overhead); verified `512K / 1M` `Dynamic YaRN` + `ActKV-Lite` / `KVMem`. Pre-encoder sources: base [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) & DFlash2 BF16 [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2). |
| **Muse-Glimmer-1.5-30B** | 3:1 SWA-2048 + Global NoPE Dense (`30.5B`, 52L = 39 SWA + 13 Global, `H=6656, hd=128, GQA=16`, Sandwich CenteredRMSNorm, ATEM) | **`MIVFP4e`**<br>*(recommended `DFlash2-MIVFP4`, native `block_size=16`)* | • **Official HF Mirror**: [`scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e`](https://huggingface.co/scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e) *(+ [`DFlash2-MIVFP4`](https://huggingface.co/scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-MIVFP4))*<br>• **Local Encode**: Quantize from [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) via `encoder/` (+ official draft [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)) | **Recommended concurrency: `B = 1–4` (up to `B = 8` batch)** *(256 GiB M5 Ultra; `B = 1–2` on 96 GiB)*. `18.99 GiB` artifact (`4.75 bpw` incl. lossless VLM vision tower / `4.56 bpw` text trunk, `30.47 dB` SQNR; `15.40 GiB` text-only); native `1M` context (`32K–128K` Passkey `9/9`, `256K` `3/3`) with official hybrid KV (`39L SWA BF16 + 13L Global Affine4_g128`), native `block_size=16` Tree16 + `M=16` `B=4 × 4-node` micro-tree (`Prefill 32K 2,501 tok/s`, `W3 459.9 ms p50`, `Conc B=4 8K 267.5–319.3 agg tok/s`). Uses `reasoning_effort` (`low`/`medium`/`high`/`xhigh`, default `xhigh`) — do not send Anthropic `thinking={"type":"disabled"}`. |
| **Qwen3.8-Flash-Next** | GDN + QSA + 4-Stream HC + N-gram PLE MoE (`180B-A6.04B`, 48L = 36 GDN + 12 QSA, `512×10`, `H=2560, R=320`) | **`MIVFP4e` (`P3v2` 3-File)**<br>*(recommended `incoai` `DFlash2-Q8` / `MIVFP4`, or companion `mtp.miv`)* | • **Official HF Mirror**: *Not yet published (coming soon)*<br>• **Local Encode (`P3v2`)**: Compile BF16 → 3-file decoupled **`P3v2`** (`model.miv` `66.85 GiB` + `mtp.miv` `1.38 GiB` + `engram.miv` `q6` `41.72 GiB`) via `encoder/m5_mivfp4_quantize.py` (`--tier mivfp4e --closed-loop --expert-closed-loop --target-bpw 4.5066 --hc-snr-fallback-db 18.5 --mtp-output-mode separate --ple-output-mode separate --ple-layout row_interleaved --ple-format q6 --resume`)<br>• **Standalone `q6`/`q4` Engram Export**: Export `q6` (`41.72 GiB`) or compact `q4` (`29.80 GiB`) row-interleaved `engram*.miv` directly from BF16 without re-encoding the 180B trunk via `--engram-only --ple-layout row_interleaved --ple-format {q6\|q4} --engram-output <path>` | **Recommended concurrency: `B = 1–2`** *(256 GiB M5 Ultra; `B = 2` has dedicated `MAX_ROWS=8` Verify & 2-slot packed PLE staging)*. Decoupled `q6` (`41.72 GiB`) or `q4` (`29.80 GiB`) row-interleaved PLE (`--engram-artifact` / `MIV.app` selector) supports zero-slowdown SSD `mmap` offload (`--ple-residency mmap` or `MIV.app` **SSD Offload**, saving `41.8 / 29.9 GiB` UMA with `0 B` GPU PLE); `DFlash2` auto-skips companion `mtp.miv` (`-15.72 GiB` disk/UMA decoupling). |
| **Qwen4-35B-A3B** | GDN + QSA + 4-Stream HC + N-gram PLE MoE (`35B-A3B`, 40L = 30 GDN + 10 QSA, `256×8`, `H=2048, R=256`) | **`MIVFP4e` (3-File)**<br>*(workload-selective: `Q8-v2` for `B=1` Thinking, `Q8-v1` for code / no-think / `T=0` / `B≥2`; or companion `mtp.miv`)* | • **Official HF Mirrors** *(recommended: download **`Q8 v1 / v2`**)*:<br>  - Target: [`scoltzero/Qwen4-35B-A3B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e)<br>  - Draft **`v1 Q8`** (`incoai` src): [`DFlash2-Q8-v1`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1) · BF16 src: [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)<br>  - Draft **`v2 Q8`** (`ThinkDistill`): [`DFlash2-Q8-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2) · BF16 master: [`DFlash2-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2)<br>  - Upstream base of `incoai`: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)<br>• **Local Encode & `q6`/`q4` Engram**: Quantize from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) via `encoder/`; regenerate or switch `q6` (`16.69 GiB`) / `q4` (`11.92 GiB`) row-interleaved Engram via `encoder/m5_mivfp4_quantize.py --engram-only --ple-layout row_interleaved --ple-format {q6\|q4} --engram-output <path>` | **Recommended concurrency: `B = 1–4` (up to `B = 8` batch)** *(256 GiB M5 Ultra; `B = 1–2` on 96 GiB)*. 3-file decoupled layout (`model.miv` `19.36 GiB` + `mtp.miv` `0.46 GiB` + default `engram.miv` `q6` `16.69 GiB` / optional `engram_q4.miv` `11.92 GiB`); Stage 6D dynamic KV slab (`41.1–47.2 GiB` single-stream / `52.04 GiB` `B=4` peak UMA); `--ple-residency mmap` / **SSD Offload** frees `16.8 / 12.0 GiB` UMA (`0 B` GPU PLE). **`v1` vs `v2` trade-off** *(by seeded AL)*: **`v2`** for `B=1` Thinking (`W2_SEEDED AL +4.4%`); **`v1`** for coding / no-think / `T=0` / `B≥2` concurrency (`W1_SEEDED AL +4.8%`, `W4 AL +37.3%`, `Conc B=4 +4.7%`); `W3` tied (`11.30s` vs `11.35s`, both `11/11`). |
| **Qwen4-35B-A3B**<br>*(heretic-mlx Trial 33 · Decensored)* | GDN + QSA + 4-Stream HC + N-gram PLE MoE (`35B-A3B`, 40L = 30 GDN + 10 QSA, `256×8`, `H=2048, R=256`) · `heretic-mlx` ARA (`L19–28`, Refusals `85→7/100`, KL `0.0526`) | **`MIVFP4e` (3-File)**<br>*(same `DFlash2-Q8-v1 / v2` or companion `mtp.miv`)* | • **Official HF Mirror**: [`scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33) *(3-file `model.miv` + `mtp.miv` + `engram.miv` `q6` / `engram_q4.miv` `q4` + `reproduce/` ARA deltas)*<br>• **Compatible Drafts**: [`DFlash2-Q8-v1`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1) / [`DFlash2-Q8-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2) *(shared SpinQuant $R_1$ basis)*<br>• **Export Tool**: [`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx) *(ARA in-place export from `Qwen4-35B-A3B-MIVFP4e`)* | **Recommended concurrency: `B = 1–4` (up to `B = 8` batch)** *(256 GiB M5 Ultra; `B = 1–2` on 96 GiB)*. Decensored (`heretic-mlx` ARA `selected_trial=33`, `Refusals 85/100 → 7/100`, `KL = 0.0526`) derivative of `Qwen4-35B-A3B-MIVFP4e` preserving full 3-file decoupled layout (`4.71 bpw`, `q6`/`q4` Engram + SSD `mmap` offload), lossless VLM vision tower, and `DFlash2-Q8 v1/v2` compatibility. |
| **DeepSeek-V4.1-Flash-1214** | MLA/CSA2 + 4-Stream Sinkhorn HC + 16M-Vocab Engram MoE (`763B`, 40L, `384×6 + 1 shared`, `H=5120, win=128, topk=512`, native `1M` context, embedded 3L `DSpark` MTP) | **`MIVT2.5e` (3-File, 256 GiB tier)**<br>*(embedded 3L `DSpark` MTP `mtp.miv` + SSD-offloaded `engram.miv` `fp8`/`q6`)* | • **Official HF Mirror**: *Local encode only (no pre-quantized HF mirror — compile locally via `encoder/` or `MIV.app` Quantization Studio)*<br>• **Local Encode (`MIVT2.5e`)**: Encode official [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) via `encoder/m5_mivt_quantize.py --source <dir> --output-dir <out> --tier A --engram-format fp8 --resume --metal-dir <encoder-tools>` *(build Metal trellis helper first via `sh encoder/metal/build.sh <encoder-tools>`; optional `--engram-format q6` saves ~40 GB SSD)* | **Recommended concurrency: `B = 1–4`** *(256 GiB M5 Ultra with `iogpu.wired_limit_mb=256000`; `MIVFP4e` tier available for 512 GiB hosts)*. 3-file decoupled Tier-A layout (`model.miv` `198.94 GB` + `mtp.miv` `5.57 GB` = `204.51 GB` resident + `engram.miv` `202.76 GB` FP8 0-ULP / `~162 GB` Q6 SSD offload, `0 B` GPU Engram); native `FP4` CSA2 KV, CED Prefill (`32K 3,556 / 128K 3,669 / 256K 3,524 tok/s`), `B=1 AR 65–68 / MTP 98–155 tok/s`, batched `DSpark` MTP (`B=2 131–146 / B=4 154–173 tok/s`), `Passkey 32K–256K 4/4` & `W3 11/11`. |

<details>
<summary><strong>Other Supported Models</strong> (generalized kernel paths — Qwen3.6 / Qwen3.5 / Qwen3 / Llama 3 / Mistral &amp; community oQ4e / MXFP4 / NVFP4)</summary>

<br />

Any model passing `python3 packer/m5_artifact.py inspect-source --source <dir> --json` runs natively on `miv/` without hardcoded model-name whitelists. The checkpoints below run via generalized paths (without dedicated flagship squeezing):

| Model / Family | Architecture & Format | Acquisition / Support Method | Verification Notes |
|---|---|---|---|
| **[`scoltzero/Qwen3.6-35B-A3B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.6-35B-A3B-MIVFP4e)** | 3:1 GDN + GQA Hybrid MoE (`256×8`) · `MIVFP4e` (`19.51 GiB`, lossless VLM tower) | Official HF mirror or `encoder/` from [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | M5 Ultra verified (`1,086` payload objects, Native MTP `208.9 tok/s`); KVMem/YaRN not separately swept |
| **[`OsaurusAI/Qwen3.6-35B-A3B-mxfp4`](https://huggingface.co/OsaurusAI/Qwen3.6-35B-A3B-mxfp4)** · **[`Jundot/Qwen3.6-35B-A3B-oQ4e-mtp`](https://huggingface.co/Jundot/Qwen3.6-35B-A3B-oQ4e-mtp)** | 3:1 GDN + GQA Hybrid MoE (`256×8`) · `MXFP4` / `oQ4e` | `packer/m5_artifact.py convert --nax-pretile` | M5 Ultra verified (`216.4 tok/s` B=1, `846.3 tok/s` B=8 AR on MXFP4) |
| **[`Qwen/Qwen3.6-27B`](https://huggingface.co/Qwen/Qwen3.6-27B)** | 3:1 GDN + GQA Dense (`27B`) · `BF16` → `MIVFP4e` | `encoder/` or `packer/` | Historical B0–B3 dense hybrid verification |
| **[`mlx-community/Qwen3.5-0.8B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-0.8B-MLX-4bit)** · **[`Qwen3.5-4B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit)** | 3:1 GDN + GQA Dense · `oQ` 4-bit affine (`g64`) | `packer/m5_artifact.py convert --nax-pretile` | *Historical pre-Apple10-only verification:* `0.8B` tested on 16 GiB M4 (`524K` `4.0×` Dynamic YaRN + `kvmem_actkv`, `78.8×` pool decoupling, `48.9×` NVMe TTFT, `3/3` NIAH). Current engine requires Apple10 (M5+) |
| **Qwen3 / Qwen2.5, Llama 3 / 3.1 / 3.2 / 3.3, Mistral / Mixtral** | Universal Pure-Attention GQA + SwiGLU (Dense & MoE `2..256` experts, `head_dim` `64/128/256`) | `encoder/` (`BF16/FP16/FP8 → MIVFP4e`) or `packer/` (`oQ3–q8`, `MXFP4`, `BF16/FP16`) | Generalized Path A substrate (`PureFullAttentionAdapter` GPU-verified) |
| **Community `oQ4e` / `MXFP4` / `NVFP4` of Flagship Models** | e.g. `Jundot/Qwen3.8-27B-oQ4e-mtp`, `mlx-community/Qwen3.8-27B-mxfp4`, `RedHatAI/Qwen3.8-27B-MXFP4`, `nvidia/Qwen3.8-27B-NVFP4` | `oQ`: direct `packer/ convert` (`[oq_requant_forbidden]`); `MXFP4/NVFP4`: fast lossless/high-fidelity `packer/ transcode-mivfp4` | All M5 Ultra verified on `1K–256K` prefill, `B=1/4` `0-ULP` AR/MTP/DFlash2 |

</details>

---

## Performance at a Glance

> **Interactive Benchmark Explorer**: Open the standalone zero-dependency **[Interactive Benchmark Dashboard](docs/benchmarks/dashboard.html)** (EN / 中文 + Light / Dark mode, or [preview online via HTMLPreview](https://htmlpreview.github.io/?https://github.com/scoltzero/ninfer-metal/blob/main/docs/benchmarks/dashboard.html)) — populated with verified **Apple M5 Ultra (80-GPU · 256 GiB)** 3-Engine × 3-Model × 4-Workload original-weight results *(with the historical `v0.1.0` 6-pillar measured results preserved inside the dashboard's archive view)*.

### 1. Three-Engine Comparison Protocol

Every flagship model is benchmarked cleanly on the same physical **Apple M5 Ultra (80-GPU / 256 GiB)** across **three latest-version engines**:
1. **`oMLX` (`oQ4e`)** — Latest [`jundot/omlx`](https://github.com/jundot/omlx) running `oQ4e`.
2. **`Splash` (`MLX` · `GGUF` Prefill `+8%` est.)** — Latest [`incoai/splash`](https://github.com/incoai/splash) measured on MLX weights (`MXFP4` for `27B`, `oQ4e` for `Flash-Next`, **`MLX 4-bit affine g64` `mlx-community/Qwen4-35B-A3B-4bit` on Splash 1.8.2 lossless `INT8KV` for `Qwen4-35B-A3B`**), with a transparent `+8%` cold-prefill reference note reflecting Splash 1.7.7's typical `5–7%` GGUF prefill uplift.
3. **`ninfer-metal (miv)` (`MIVFP4e`)** — Latest `main` with embedded SMG Rust gateway and each model's default speculative backend (`DFlash2` / `MTP`).

### 2. Headline Comparison Matrix *(Apple M5 Ultra Verified · Original Weights)*

| Model | Engine & Format | Prefill `4K / 32K / 70K / 256K` (tok/s) | Coding & Math (tok/s) | Thinking Chain `temp=0.6` (`<think>` / Answer tok/s) | Claude Code Tool-Call + Thinking (Turn TTFT · L2/L3 Hit · Wall Time) | `temp=0` No-Think Baseline (AR / Spec tok/s) | Peak UMA & Rec. Concurrency Decode |
|---|---|---|---|---|---|---|---|
| **Qwen3.8-27B** *(512K verified · 1M YaRN)* | `oMLX (oQ4e)` | `2,606 / 2,373 / 1,952 / 1,042` | `169.1` | `97.2 / 120.8` *(101.8 ov · 202.9ms gap)* | `695.8ms · 90.9% · 40.2s (11/11)` | `43.2 / 123.3` | `86.58 GiB · 55.5 (37.2/s)` |
| | `Splash (MXFP4 + DF2)` | `2,145 / 1,967 / 1,702 / 1,006` | `238.8` | `145.2 / `**`194.8`** *(160.1 ov · 48.8ms gap)* | `560.5ms · 90.9% · 38.9s (11/11)` | `— / 291.4†` | `98.23 GiB · 56.8 (73.0/s)` |
| | **`miv (MIVFP4e + DF2)`** | **`2,868 / 2,907 / 2,839 / 2,600`** *(512K: 2,575)* | **`255.6`** | **`156.7`** / `192.9` (**`171.0` ov** · **`42.6ms` gap**) | **`462.8ms` · 90.9% · `38.5s` (11/11)** | **`60.0`** / `202.3†` | **`66.31 GiB` · `292.5` (`78.8/s`)** |
| **Qwen3.8-Flash-Next** | `oMLX (oQ4e)` | `5,861 / `**`6,360`**` / `**`6,209`**` / 5,668` | `165.8` | `137.1 / 151.9` *(144.0 ov · 349.9ms gap)* | `356.4ms · 90.9% · 26.9s (11/11)` | `105.4 / 150.6` | `141.97 GiB · 79.4 (32.8/s)` |
| | `Splash (oQ4e + DF2)` | `5,417 / 4,794 / 4,567 / 4,222` | **`252.8`** | `150.1 / 182.3` *(161.7 ov · **`36.3ms`** gap)* | **`261.4ms` · 90.9%** · `26.5s (11/11)` | `— / `**`181.9`** | **`135.85 GiB`** · `112.9 (69.3/s)` |
| | **`miv (MIVFP4e + DF2)`** | **`6,102`**` / 6,236 / 6,068 / `**`5,740`** | `245.5` | **`160.6 / 192.4` (`171.2` ov** · `38.2ms` gap) | `277.9ms · 90.9% · `**`22.3s`**` (11/11)` | **`125.7`** / `174.6` | `141.63 GiB · `**`272.2` (`70.7/s`)** |
| **Qwen4-35B-A3B** | `oMLX (oQ4e)` | `10,871 / 11,250 / 10,886 / 9,624` | `231.1` | `202.1 / 207.1` *(204.0 ov · 361.3ms gap)* | `214.4ms · 90.9% · 19.8s (10/11)` | `181.8 / 222.3` | `69.97 GiB · 92.6 (41.9/s)` |
| | `Splash 1.8.2 (af4g64 + DF2, INT8KV)` | `10,261 / 9,506 / — / 8,142` | `403.9` | `298.3 / 299.0` *(294.2 ov · 22.0ms gap)* | `161.7ms · 90.9% · 19.0s (8/11)` | `— / 356.2` | `49.96 GiB · 218.0 (128.9/s)` |
| | **`miv (MIVFP4e + DF2-Q8 v1/v2)`** | **`12,251 / 11,527 / 10,903 / 10,151`** | **`418.4` (`v1`)** | **`289.5 / 292.7` (`291.8` ov · `14.8ms` gap, `v2`)** | **`169.6ms` · `90.9%` · `11.4s` (`11/11`, `v2`)** | **`204.4 / 587.5` (`v1`)** | **`52.04 GiB` · `572.6` (`149.5/s`, `v1`)** |

> `†` **W4 Open-Ended Continuation Bimodal Note (`Qwen3.8-27B`)**: Across random `uuid4` prefixes in `bench_3way_showcase.py`, the 4-sample W4 prompt forks between verbatim copy (`~374–409 tok/s`) and novel generation (`~180–215 tok/s`) (`miv` Stage 9 WI9.6 landed 1-copy/3-novel = `202.3 tok/s`, vs Splash 2-copy/2-novel = `291.4 tok/s`). Under controlled non-forking `W4_SPLIT` prompts, original `Qwen3.8-27B` `miv` reaches **`215.7 tok/s`** at 16K novel (beating Splash `215.1`), **`233.7 tok/s`** at 4K novel, and **`351.4–385.3 tok/s`** on copy (`Qwen3.8-27B` cold prefill uses `W4A8 + Sage2 + MInference` reaching `2,575 tok/s` at 512K; `Qwen4-35B-A3B` Stage 9C runs lossless `ExactNax + u4_nax4sg` + `qwen4_up_mix_a8` + `DFlash2-Q8 v1/v2` with auto-resident PLE).

> **Peak UMA & PLE Residency Note (`Qwen3.8-Flash-Next` & `Qwen4-35B-A3B`)**: All three engines (`miv`, `oMLX`, `Splash`) were benchmarked in **full PLE/Engram `resident` mode** (no SSD offload) under identical XNU `proc_pid_rusage` (`ri_phys_footprint`) process-tree sampling:
> - **Dynamic KV slab (`Qwen4-35B-A3B`) vs. upfront pre-allocation (`Flash-Next`)**: On `Qwen4-35B-A3B`, Stage 6D dynamic KV slab + lazy slot allocation keeps resident single-stream UMA at **`41.1–47.2 GiB`** and `B=4` concurrency peak at **`52.04 GiB`** — lower than both `oMLX` (`69.97 GiB`) and `Splash` (`49.96 GiB` lossless `INT8KV` / `ex 56.38 GiB`) even with full resident PLE. On `Qwen3.8-Flash-Next`, `miv` still pre-allocates its fixed KV page pool, rolling prefix cache (`16 GiB`), and multi-concurrency slot workspaces at startup (`122.43` vs. `101.87 / 102.87 GiB` at `≤512`), while growth from `≤512` to `256K` stays flat (`+12.6 GiB` vs. `oMLX`'s `+39.1 GiB`).
> - **Optional SSD PLE Offload & `P3v2` `q6` note**: The `141.63 GiB` `miv` figure for `Qwen3.8-Flash-Next` reflects Stage 5c `MIVFP4e-P3` (`29.80 GiB` `q4` resident PLE); the latest 3-file `P3v2` default `q6` Engram (`41.72 GiB`) adds `~12 GiB` when kept resident, whereas enabling `--ple-residency mmap` (**SSD Offload**) drops GPU PLE residency to `0 B` and cuts peak UMA by `~29.9 / 41.8 GiB` on `Flash-Next` (`~91.8 GiB` peak in `mmap` spot-check) or `~12.0 / 16.8 GiB` on `Qwen4-35B-A3B` at near-zero warm-decode slowdown.

### 3. `Qwen4-35B-A3B`: Lossless `miv` Stage 9C vs. `Splash 1.8.2` (Lossless KV & Lossy Full-Speed)

> **Workload-selective by seeded AL (100% lossless `Passkey 9/9`)**: **`B=1` Thinking ON → `v2` (`ThinkDistill-Q8`)**; **Thinking OFF (`W1/W4`) & `B≥2` concurrency → `v1` (`incoai-Q8`)**. Note: `2× Cold T=0` identical SHA-256 holds **within the same draft**; cross-draft verify width differences cause BF16 reduction tie-breaks so cross-draft SHA is not guaranteed identical.

| Dimension | MIV · `v1` (`incoai-Q8`) | MIV · `v2` (`ThinkDistill-Q8`) | Splash 1.8.2 Lossless KV<br>(`af4g64 + INT8KV`) | Splash 1.8.2 Full-Speed<br>(`nvfp4 + ResPLE + A8`, lossy) | Verdict |
| --- | --- | --- | --- | --- | --- |
| Precision / Passkey | `Passkey 9/9` (`KL==0`; same-draft `2×T=0` same SHA) | `Passkey 9/9` (`KL==0`; same-draft `2×T=0` same SHA) | `Passkey 9/9` | `Passkey 8/9` (misses 1) | 100% lossless; cross-draft SHA may diverge |
| **`W1_SEEDED AL` (Primary)** | **`4.5823` (`+4.8%`, rec.)** | `4.3718` | `—` | `—` | **`v1` wins (`+4.8% AL`)** |
| `W1` Coding & Math (tok/s) | `418.4` (ABAB) / `441.3` (seeded) | `428.4` (`med 442.5`) | `403.9` (`767.3ms`) | `427.0` (`679.9ms`) | Both beat lossless Splash; pick `v1` by AL |
| **`W2_SEEDED AL` (Primary)** | `2.9008` | **`3.0274` (`+4.4%`, rec.)** | `—` | `—` | **`v2` wins (`+4.4% AL`)** |
| `W2` Thinking / `w2_extra` | `ovr 297.4 / ex 281.7` | `ovr 285.7–297.9 / ex 290.9 (th 288.3)` | `th 298.3 / ex 288.1` | `th 288.9 / ex 325.6` | `v2` matches lossless Splash (`288.3 vs 288.1`) |
| `W3` Claude Code Tool Flow | `11.30 s` (`11/11`) | `11.35 s` (`11/11`, `p50 169.6ms`) | `19.0 s` (`8/11`) | `15.8 s` (`10/11`) | `v1/v2` tied; `1.39×–1.67×` faster, only `11/11` |
| **`W4 (T=0) AL` (Primary)** | **`6.1021` (`+37.3%`, rec.)** | `4.4435` | `—` | `—` | **`v1` wins (3-rnd zero-noise `+37.3%`)** |
| `W4` `T=0` Deterministic / Copy | **`587.5 tok/s`** (3-rnd med) | `466.6 tok/s` (3-rnd med) | `356.2` (`16K 792`) | `307.4` (`16K 754`) | `v1` leads Splash by `+65% ~ +91%` |
| **`Conc B=4` Agg & AL** | **`572.6 tok/s` (`AL 2.6357`, `+4.7%`, rec.)** | `547.2 tok/s` (`AL 2.5436`) | `218.0*` (`e2e 186.8`) | `249.3*` (`e2e 213.5`) | **`v1` wins (`+4.7%`); `2.30×–2.63×` vs Splash** |
| `Prefill 4K / 64K / 256K` | `12,251 / 11,105 / 10,151` | `12,251 / 11,105 / 10,151` | `10,261 / 9,124 / 8,142` | `11,804 / 10,127 / 8,910` | Leads all lengths; only `>10K` at `256K` |
| Resident / Peak `UMA` | `41.1–47.2 / B=4 52.04 GiB` | `41.1–47.2 / B=4 52.04 GiB` | `49.96 GiB` (`ex 56.38`) | `51.05 GiB` (`ex 55.88`) | Lighter single-stream (`-3~-9 GiB`) |

![3-Way Cold Prefill Context Ladder](docs/assets/charts/3way-prefill-ladder.svg)

![3-Way Real-World Decode Workloads](docs/assets/charts/3way-harness-decode.svg)

![Claude Code Multi-Turn TTFT & Recommended Concurrency Pure Decode](docs/assets/charts/3way-claudecode-concurrency.svg)

### 4. Standardized Measurement Dimensions

- **Prefill Context Ladder**: `≤512`, `4K`, `16K`, `32K`, `64K`, **`70K`** *(post-64K boundary probe)*, `128K`, `256K` *(plus `512K / 1M` for `Qwen3.8-27B`, whose base config is 1M)* — measuring `TTFT (ms)`, `Prefill (tok/s)`, and `Peak UMA (GiB)`.
- **4 Direct Workloads (Claude Code Harness)**: (W1) Coding & Math formulas, (W2) Long Thinking Chain (`Thinking ON, temp=0.6`), (W3) Claude Code Multi-Turn Tool Calling + Thinking (`tool_call`/`tool_result`/`cache_control`), and (W4) Deterministic Baseline (`Thinking OFF, temp=0.0`, AR & Spec).
- **At-a-Glance Metrics**: Cold & multi-turn **TTFT** (turn spacing), **L2/L3 prefix hit rate**, **`<think>` vs Answer `tok/s`**, **`max_gap_ms`**, **Peak UMA (`GiB`)**, **session wall-clock time**, **recommended-concurrency pure decode** (decoupled from prefill), and **quality gates** (Passkey / Tool-JSON).
- **Historical `v0.1.0` & Deep Reports**: [`docs/benchmarks/dashboard.html`](docs/benchmarks/dashboard.html) · [`kv_accel_512k_1m_benchmarks.md`](docs/benchmarks/kv_accel_512k_1m_benchmarks.md) · [`m5ultra_phase3_1_256k_acceptance.md`](docs/benchmarks/m5ultra_phase3_1_256k_acceptance.md).

---

## Microkernel Architecture

`ninfer-metal` organizes its runtime and shaders **by compute architecture and silicon geometry — not by marketing model family names**. Models within the same naming family can diverge fundamentally in compute graph (e.g., `Qwen3.6-35B` is `GDN + GQA + 256×8 MoE`, whereas `Qwen4-35B-A3B` introduces `QSA` sparse attention, `4-Stream Hyper-Connections`, and `N-gram PLE`), and even models sharing the same graph require physically isolated Metal kernels when hidden dimension, HC rank, or expert geometry changes Apple10 GPU CU wave occupancy (e.g., `Qwen3.8-Flash-Next` at `H=2560, R=320, 512×10` vs `Qwen4-35B-A3B` at `H=2048, R=256, 256×8`).

### 1. Compute-Architecture to Code & Kernel Map

| Architecture Layer | Representative Models | Core `miv/src/` Host Files | Core `miv/kernels/` Shaders | Key Hardware Specialization |
|---|---|---|---|---|
| **Shared Metal 4 Substrate** | All supported models | `metal.mm`, `qwen_forward.cpp`, `qwen_program.cpp`, `qmv.cpp`, `w4a8_nax.h`, `actkv_manager.cpp`, `nvme_kv_tier.cpp`, `ane/` | `row_exact.metal`, `qmv_t1.metal`, `w4a8_nax.metal`, `mxfp4_nax.metal`, `affine_nax.metal`, `bf16_nax.metal`, `ane_pack_unpack.metal`, `cache_blend.metal`, `lora.metal` | `< 2 GiB` Compute ICB, tri-state QMV/W4A16/W4A8 (`1.0×` weight copy), `<= 16 KiB` / `<= 10 KiB` SRAM & `0 B` spill, Dual-ANE 2.0, `ActKV-Lite / KVMem / Dynamic YaRN` |
| **Arch-1: Pure GQA + SwiGLU** *(Dense & MoE)* | Qwen2.5/3, Llama 3.x, Mistral / Mixtral | `attention.cpp`, `attention_sage2.h`, `mlp.cpp`, `moe.cpp`, `model_config.cpp` | `attention_{nax_prefill,sage2,minference,affine4,split_kv}.metal`, `mlp.metal`, `moe.metal`, `w4a8_moe_nax.metal` | `head_dim` 64/128/256, `WN=4 FP16-PV Sage2` + `MInference`, `2-SG affine4_g128` Split-KV |
| **Arch-2: 3:1 GDN + GQA Hybrid** *(Dense & `256×8` MoE)* | **Qwen3.8-27B**, Qwen3.6, Qwen3.5 | `gdn.cpp`, `gdn_prefill.h`, `kv_arch_adapter.cpp` (`HybridGdnFullAttnAdapter`) | `gdn_layer.metal`, `gdn_chunk_nax.metal`, `gdn_replay.metal` | `9.0 KiB` `dv16_flex_c64` zero tail-wave across all M5 SKUs; FP32/FP16 GDN state (BF16 forbidden); `uma_slab` snapshots |
| **Arch-2b: 3:1 SWA-2048 + Global NoPE Dense (`H=6656, hd=128, GQA=16`)** | **Muse-Glimmer-1.5-30B** (`30.5B`) | `qwen_forward.cpp`, `dflash_forward.cpp`, `miv_muse_reasoning_parser.rs` | `attention_nax_prefill.metal` (`hd128 wm4`), `attention_affine4.metal` (`hd128`), `attention_split_kv.metal` (`r16_batched_mt4_hd128`), `rmsnorm_projection.metal` (Sandwich CenteredRMSNorm + `FWHT-64`), `target_verify_gpu.metal` (`microtree4`) | Hybrid KV (`39L SWA BF16 + 13L Global Affine4_g128`), native `b=16` Tree16, and `M=16` single-tile `B=4 × 4-node` lossless micro-tree |
| **Arch-3a: GDN + QSA + 4-Stream HC + PLE (`H=2560, R=320, 512×10`)** | **Qwen3.8-Flash-Next** (`180B-A6.04B`) | `qwen4_forward_ops.h`, `qwen4_index.h`, `qwen4_ple.cpp`, `moe_nax.h` | **`qwen4_hc_projection.metal`** *(dedicated)*, `qwen4_{hc_ple,qsa,moe11}.metal`, `moe_nax.metal` (`down_v2_r4`) | Physically isolated `<2560, 320>` HC kernels (`MAX_ROWS=8`, `(p.flags & 2u)` `inj_nax_v2`), 2-pass QSA indexer with `a8` reuse, `down_v2_r4` (640-TG), 2-slot parallel `mmap` PLE |
| **Arch-3b: GDN + QSA + 4-Stream HC + PLE (`H=2048, R=256, 256×8`)** | **Qwen4-35B-A3B** (`35B-A3B`) | `qwen4_forward_ops.h`, `qwen4_mtp_ops.h`, `qwen4_index.h`, `moe_nax.h` | **`qwen4_hc_projection_h2048.metal`** *(isolated)*, `moe_nax.metal` (`down_v2_r2_bt`, `M=9..64`), `qwen4_qsa.metal` | Physically isolated `_h2048` 80-TG HC kernels, exact `(E==256 && h==2048)` gate for `M<=8` vs `M=9..64` bucketed `moe_nax` + `0-ULP` inline route scaling + `RowExactPortableV1` fallback |
| **Arch-4: MLA / CSA2 + Sinkhorn HC + Engram + MIVT2.5e** | **DeepSeek-V4.1-Flash-1214** (`763B`), DeepSeek V3 / R1 *(MLA substrate)* | `deepseek_v41_backend.mm`, `deepseek_v41_mivt.mm`, `deepseek_v41_forward.cpp`, `deepseek_engram.cpp`, `kv_arch_adapter.cpp` (`MlaLatentAdapter`) | `deepseek_v41_{backend,mla_csa2,hc,engram,moe_gate}.metal`, `mivt_{moe_decode,verify_nax,wxa8_nax}.metal`, `mla_attention.metal` | `MIVT SyAv 2.5/3-bit` trellis NAX, CED prefill (`tail=2,541`), `FP4` CSA2 + `FP8` Radix-256/2048 Indexer, async `MTLSharedEvent` SSD Engram, batched 3L `DSpark` MTP + `ContextCopy` |
| **Arch-S: Speculative Draft (`MTP` / `DFlash2`)** | `z-lab`, `RadixArk`, `incoai` `DFlash2` & Native `MTP` | `mtp_forward.cpp`, `dflash2*.cpp`, `target_verify_gpu.cpp`, `spec_controller.h` | `mtp_forward.metal`, `dflash2_program.metal`, `dflash_forward.metal`, `target_verify_gpu.metal` | Zero-readback GPU verify, 8-SG `DFlash2` (`BF16` draft KV, auto-skips embedded MTP), upstream-aligned Qwen4 taps (`L_i+1` post-PLE vs 4-stream HC mean) |

*(Complete file-by-file inventory of all 57 `.metal` shaders and `miv/src/` modules: [`docs/architecture.md`](docs/architecture.md).)*

### 2. Version Evolution (`v0.0.1` → `v0.1.0` → `v0.2.0` → `v0.2.1` → `v0.2.2` → `v0.2.3` → `v0.2.4`)

| Version | Architectural Evolution |
|---|---|
| **`v0.0.1`** | Initial bare-metal Metal 4 / NAX core supporting **Arch-2 (3:1 GDN + GQA Dense & 256×8 MoE)** with `MXFP4`/`oQ` QMV, `0-ULP` `W4A16` Verify, `< 2 GiB` Compute ICB, `affine4_g128` Split-KV, `MTP`/`DFlash2`, and Provider SPI v2 daemon support. |
| **`v0.1.0`** | Full standalone product line (`MIV.app` + `ninfer-metal-serve`); generalized **Arch-1 (Pure GQA Dense/MoE)** & **Arch-4 (MLA substrate)**; custom **`MIVFP4/MIVFP4e`** 5-stage encoder; `174.9 TF` `W4A8` + `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0; `512K/1M` `ActKV-Lite + KVMem + Dynamic YaRN`; 4-layer `<= 16 KiB` SRAM / `0 B` spill CI audit. |
| **`v0.2.0`** | Added **Arch-3 (GDN + QSA + 4-Stream HC + N-gram PLE)** with **strict physical geometry isolation** between **`Arch-3a` (`Qwen3.8-Flash-Next`)** and **`Arch-3b` (`Qwen4-35B-A3B`)**; dual upstream-aligned `DFlash2` taps; parallel `mmap` PLE staging; embedded Rust **Shepherd Model Gateway (`smg`)** with 9-harness compatibility & L3 canonical tool-turn `PostDecode` caching. |
| **`v0.2.1`** | **Qwen4-35B-A3B Stage 1–9**: `16-row` hybrid speculative tree with isotonic upper-concave-envelope priority, `DraftAhead` GPU tail pipeline (`99.83%` duty cycle), `80-TG 62-GPR hc_read _r6`, and Stage 6D dynamic KV slab (`41.1–47.2 GiB` single-stream UMA). **Stage 9C** self-distilled `DFlash2-Q8-v2` + workload-selective dual-draft **`--draft-policy {v1,v2,auto}`** (`v2` for `B=1` Thinking, `v1` for coding/no-think/`T=0`/`B≥2`). **`MIV.app`** Qwen4 3-way draft selector + flagship 3-model Downloads catalog. |
| **`v0.2.2`** | **Streaming slot expansion & UMA headroom brake**: zero cold `B=4`/`B=8` TTFT barrier, off-worker progressive slot allocation, guarded Stage 6D-D KV slab growth, `libproc` Top-3 diagnostics, idle slot shrinking, and `POST /v1/models/{id}/slots` telemetry/controls. **`MIV.app`**: missing startup model warning-skip resilience, 3-tier Downloads identity matching (engram `q6`/`q4` & header SHA-16), and real-time **Network Activity (`NET`)** menubar monitor. |
| **`v0.2.3`** | **Apple10+ (`M5` series) engine focus, Qwen4-35B-A3B P4 prefill & SSD offload, and Multi-SKU M5 adaptation**: fail-fast Apple10+ gate (Apple9/M4 removed); P4 prefill beats Splash 1.9.1 across `≤512 → 256K`, `PleRowCache` Q4/Q6 SSD offload (`auto` default), Tree16 `mmap` PLE overlap, lazy parallel `B=4` slots (`659–685 tok/s`), BF16 tiered `index_scores`, Stage 4–7 KV/prefix optimizations; Multi-SKU adaptation for `64c Ultra / 40c Max / 20c Pro`; and **`Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`** release. |
| **`v0.2.4`** *(current release)* | **DeepSeek-V4.1-Flash-1214 (`763B`, local `encoder/` `MIVT2.5e`) & Muse-Glimmer-1.5-30B (`30.5B`, `MIVFP4e` + `DFlash2-MIVFP4`)**: added isolated **Arch-4** MLA/CSA2/Sinkhorn HC/Engram/DSpark kernels & `S0–S6-D` squeeze (`204.51 GB` resident + SSD Engram, CED prefill `32K–256K 3.5K–3.7K tok/s`, `PR #6574 MTP 98.14`, batched `B=2/4` MTP; local `encoder/` build only); added **Arch-2b** `hd=128 GQA=16`, official Hybrid KV (`39L SWA BF16 + 13L Global Affine4_g128`), `M=16` `B=4 × 4-node` micro-tree, SMG ATEM `reasoning_effort` parser, and `MIV.app` Downloads / Models / Quantization Studio updates. |

### 3. Two Microkernel Extension Paths, Authoring Rules & Cross-Agent Skill

`ninfer-metal` supports two structured ways to add or evolve microkernels:
- **Path A — Mainline Core Integration (`miv/`, GPL-3.0)**: Merge architecture graphs, `packer/`/`encoder/` rules, and geometry-isolated `.metal` kernels directly onto `libomlx_m5_core_runtime` (inheriting `serve/`, `MIV.app`, KV tiering, and CI audits automatically).
- **Path B — Parallel Sidecar Microkernel (Provider SPI v2, Any License)**: Ship an isolated sidecar bundle under `~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/` hosted alongside `miv` via `ninfer-metal-serve --providers-dir` over `AF_UNIX` under unified UMA arbitration.

All kernel authoring standards, Apple10 silicon rules, and the end-to-end model squeezing loop are unified and packaged as a **platform-agnostic Agent Skill** usable directly in **Antigravity, Claude Code, Codex, and any standard Agent-Skills runner** (mounted in parallel via relative symlinks at `.agents/skills/m5-silicon-squeeze`, `.claude/skills/m5-silicon-squeeze`, and `.codex/skills/m5-silicon-squeeze`):

- **[Cross-Agent Squeezing Skill (`skills/m5-silicon-squeeze`)](skills/m5-silicon-squeeze/SKILL.md)** — End-to-end Phase 0 → Stage 5 bring-up, one-shot `MIVFP4e` encoding, microkernel authoring contracts, and roofline squeezing workflow.
- **[Microkernel Foundry & Authoring Guidelines](docs/microkernel-foundry.md)** — Path A/B rules, explicit architecture+geometry gating, physical isolation, `// [MODEL:<Name>]` tagging, and `RowExactPortableV1` fallback.
- **[Apple M5 Series Optimization Playbook (v3.0)](docs/silicon-guides/m5-series-optimization-playbook.md)** — The single authoritative reference for all 18 Apple10 hardware laws, 8-SKU tuning matrix, UMA admission math, and real-silicon troubleshooting.
- **[Core Certification Standard (v3.0)](docs/standards/core-certification-standard.md)** — Mandatory Gate 1–4 criteria, 4-layer `0 B` spill audit, and machine-readable evidence pack.

---

## Acknowledgments

### Serving, Gateway & Model Ecosystem
- **[Shepherd Model Gateway (`smg-project/smg`)](https://github.com/smg-project/smg)** *(formerly SGLang Model Gateway)* — High-performance Rust model-routing gateway embedded into `serve/` for OpenAI/Anthropic APIs, multi-harness compatibility, and streaming observability.
- **[Qwen Team (`Qwen3.5 / 3.6 / 3.8 / Qwen4`)](https://github.com/QwenLM/Qwen3)** — Open hybrid linear/sparse model architectures (`GDN`, `QSA`, `4-Stream Hyper-Connections`, `N-gram PLE`) and base weights driving our flagship M5 kernels.
- **[Meta (`Muse-Glimmer-1.5-30B` & `-assistant`)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** — Dense 3:1 SWA-2048 + Global NoPE architecture, native `1M` context, ATEM channelized reasoning, and native `block_size=16` companion speculative assistant draft.
- **[DeepSeek (`DeepSeek-V4.1-Flash-1214`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** — Hybrid MLA/CSA2 sparse attention, 4-stream Sinkhorn Hyper-Connections, 16M-vocab Engram memory, and embedded 3-layer DSpark MTP architecture.
- **[`jundot/omlx`](https://github.com/jundot/omlx)** — Apple Silicon inference ecosystem and `oQ` quantization baselines.
- **[`Neroued/ninfer`](https://github.com/Neroued/ninfer)** — Reference native inference engine inspiring explicit memory ownership, deterministic scheduling, and C++ text utilities.
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — Upstream `common/jinja` (`llama-jinja`) powering zero-Python C++ chat template rendering in `serve/`.
- **[`p-e-w/heretic`](https://github.com/p-e-w/heretic)** & **[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)** — Training-free model modification framework and Apple Silicon MLX ecosystem.
- **[`incoai/splash`](https://github.com/incoai/splash)** — Apple Silicon local inference community inspiration (including end-of-reply L3 caching and Hyper-Connection kernel benchmarking).

### Speculative Decoding & Draft Ecosystem
- **[`z-lab/dflash`](https://github.com/z-lab/dflash)** & **[`bstnxbt/dflash-mlx`](https://github.com/bstnxbt/dflash-mlx)** — DFlash / DFlash2 block-diffusion speculative decoding architecture and Apple Silicon draft ecosystem.
- **[RadixArk / SpecForge](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — `Qwen4-35B-A3B-Dflash2` companion draft weights and SGLang PR `#55681` post-PLE `L_i+1` feature-tap specification.
- **[`incoai`](https://huggingface.co/incoai)** — `Qwen3.8-Flash-Next-DFlash2` and `Qwen4-35B-A3B-DFlash2` companion draft weights (upstream base for our Stage 9C self-distilled [`DFlash2-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2)) and 4-stream HC mean feature-capture design.
- **Multi-Token Prediction (`MTP`)** & **Position-Coupled Speculative Verification** — Embedded draft heads with zero-readback GPU verification (`position_coupled_v1`).

### Architecture, Quantization & Hardware Co-Design
- **Hyper-Connections (`HC`)**, **Qwen Sparse Attention (`QSA`)** & **Engram / Per-Layer Embeddings (`PLE`)** — Multi-stream residual mixing, sparse top-k attention indexing, and token-indexed per-layer embeddings.
- **[`Gated DeltaNet` (`GDN`)](https://arxiv.org/abs/2412.06464)** & **[`Flash Linear Attention` (`FLA`)](https://github.com/fla-org/flash-linear-attention)** — Chunkwise WY-form linear-attention prefill kernels (`gdn_chunk_nax`) and single-CB GPU UMA state continuation.
- **[`KVQuant`](https://github.com/SqueezeAILab/KVQuant)**, **[`FOSCAR`](https://github.com/FutureMLS-Lab/FOSCAR)** & **[`FlashDecoding`](https://github.com/Dao-AILab/flash-attention)** — Low-bit `affine4_g128` KV quantization and Split-KV parallel online-softmax decode.
- **`ActKV-Lite` / `KVMem` / `Quest` & `YaRN` (`Dynamic YaRN`)** — LRFU eviction, 2-tier UMA ↔ NVMe archiving with NEON SDOT Quest recall, and NTK-by-parts RoPE extension for `512K / 1M` context.
- **OCP Microscaling (`MXFP4`)**, **NVIDIA `NVFP4`**, **[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)**, **[`QuIP#` / `FWHT`](https://github.com/Cornell-RelaxML/quip-sharp)**, **[`AWQ`](https://github.com/mit-han-lab/llm-awq)**, **[`DuQuant`](https://github.com/Hsu1023/DuQuant)**, **[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** & **`MACaQ`** — Quantization and orthogonal-rotation foundations behind `encoder/`'s `MIVFP4` / `MIVFP4e` pipeline.
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**, **[`SageAttention2`](https://github.com/thu-ml/SageAttention)**, **[`MInference`](https://github.com/microsoft/MInference)**, **[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** & **[`LoRA`](https://arxiv.org/abs/2106.09685)** — Tiled NAX prefill attention, `INT8` QK + `FP16` PV, vertical-slash sparsity, selective RAG recomputation, and dual-mode LoRA (`merge`/`bypass`).
