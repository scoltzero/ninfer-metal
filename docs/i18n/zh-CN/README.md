<p align="center"><img src="../../../docs/assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>专为 Apple M5 系列打造的纯 Metal 4 / NAX 推理引擎，因模型架构制宜。</strong><br />
  <sub>A Pure Metal 4 / NAX inference engine for the Apple M5 series, tailored to each model architecture.</sub>
</p>

<p align="center">
  <a href="https://github.com/scoltzero/ninfer-metal/stargazers"><img src="https://img.shields.io/github/stars/scoltzero/ninfer-metal?style=flat-square&logo=github" alt="GitHub Stars" /></a>
  <a href="https://github.com/scoltzero/ninfer-metal/releases"><img src="https://img.shields.io/github/downloads/scoltzero/ninfer-metal/total?style=flat-square" alt="GitHub Downloads" /></a>
  <a href="https://github.com/scoltzero/ninfer-metal/releases/tag/v0.2.4"><img src="https://img.shields.io/badge/release-v0.2.4-264742?style=flat-square" alt="Latest Release v0.2.4" /></a>
  <img src="https://img.shields.io/badge/platform-Apple%20M5%20Series%20%C2%B7%20macOS%2027%2B-18181b?style=flat-square" alt="Platform Apple M5 Series macOS 27+" />
  <img src="https://img.shields.io/badge/backend-Pure%20Metal%204%20%2F%20NAX%20%2B%20Dual--ANE-4b6268?style=flat-square" alt="Backend Pure Metal 4 / NAX + Dual-ANE" />
  <a href="../../../LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-52525b.svg?style=flat-square" alt="License GPL-3.0" /></a>
</p>

<div align="center">

[English](../../../README.md) | **简体中文** | [繁體中文](../zh-TW/README.md) | [日本語](../ja/README.md) | [한국어](../ko/README.md) | [Español](../es/README.md) | [Français](../fr/README.md) | [Deutsch](../de/README.md)

</div>

---

**`ninfer-metal`**（核心代号 **`miv`**）是一款**仅支持 Apple10（`MTLGPUFamilyApple10+`，Apple M5 系列及更新设备、`macOS 27+`）**的零 Python、零 MLX 纯 C++20 / Objective-C++ / **Metal 4 / NAX** 本地大模型推理引擎。M4 及更早机型（Apple9 及以下）**仅作为远程客户端使用**（如通过 `MIV.app` External 模式或 HTTP 客户端脚本连接远端服务），推理引擎在旧设备上启动时会立即报错退出。不同于“一刀切”通用算子路线，`miv` 将自研 **`MIVFP4e`** 量化格式与按计算架构和几何形态量身定制的 Metal 4 微内核深度协同，全面逼近 Apple Silicon 的带宽与算力物理天花板。

- **零依赖裸金属核心（`miv/`）**：原生 Mach-O 可执行文件与预编译 Metal 4 `.metallib` 着色器仅链接 Apple 系统框架，运行时零 Python、零 MLX、零 Xcode、零 Homebrew 依赖。
- **因模型架构与几何制宜的微内核**：按架构与几何物理隔离的 Metal 4 NAX、Compute ICB 与 Dual-ANE 算子（`SIMD QMV`、`0-ULP` Verify、`INT8×INT8 W4A8`、`GDN`、`QSA`、`4-Stream HC`、`PLE`），全库实现 `0 B` AGX 寄存器溢出。
- **自研 `MIVFP4e` 格式（`encoder/` + `packer/`）**：软硬协同 5 阶段离线量化（SpinQuant + AWQ + FWHT-64 + GPTQ + Simulated-A8 MACaQ），单份 `1.0×` 常驻权重直通解码、投机校验与高算力预填。
- **内嵌 Rust SMG 生产网关（`serve/`）**：集成 Shepherd Model Gateway（`smg`）的原生 OpenAI / Anthropic HTTP/SSE 服务端，原生适配 Claude Code、Codex 等 9 大 Agent Harness 与多轮 L3 工具流 `PostDecode` 零重算缓存。
- **超长上下文与分级统一内存**：支持 `affine4_g128` 压缩 KV、滚动前缀复用、PLE 按需 SSD `mmap` 卸载，以及 `ActKV-Lite + KVMem + Dynamic YaRN` 两级 UMA/NVMe 上下文扩展（最高 `1M`）。
- **独立 macOS 桌面应用（`miv-app/`）**：原生 SwiftUI **`MIV.app`**，一站式集成 `ninfer-metal-serve`、离线网页控制台、一键 `MIVFP4e` 量化工作台、`256K/512K/1M` KV 预设与客户端配置生成。

| 目录 | 交付物 | 职责 |
|---|---|---|
| [`miv/`](../../../miv/) | **MIV 核心运行时** | 纯 C++20 / ObjC++ / Metal 4 NAX & Dual-ANE 核心（`libomlx_m5_core_runtime.a`）、`.metallib` 微内核、`mseries_backendd`、`m5rt_runner` |
| [`serve/`](../../../serve/) | **独立推理服务端** | 内嵌 Rust `smg` 网关的 `ninfer-metal-serve`、9-Harness 兼容、L3 工具流缓存、`/metrics` 与 `start_ninfer_serve.sh` *（原版 `cpp-httplib` 留存于 `serve/legacy/` 不接入）* |
| [`encoder/`](../../../encoder/) | **MIVFP4 / MIVFP4e / MIVT2.5e 编码器** | 5 阶段离线闭环量化器与 `MXFP4`/`NVFP4` 无损转码器（`m5_mivfp4_quantize.py`）及 `DeepSeek-V4.1-Flash-1214` 本地 Trellis 编码器（`m5_mivt_quantize.py`） |
| [`packer/`](../../../packer/) | **打包器与兼容检测器** | `< 5 ms` 双层兼容检测器（`inspect-source`）与单副本 `.miv` v2/v2.1 NAX 预重排器（`m5_artifact.py`） |
| [`miv-app/`](../../../miv-app/) | **MIV 桌面应用** | 独立原生 SwiftUI macOS 应用 **`MIV.app`** |

---

## 快速开始（Quick Start）

### 1. 启动桌面端 `MIV.app`（最快上手）

```bash
./miv-app/build-app.sh
open dist/MIV.app
```

### 2. 源码编译核心与服务端（零 Python / 零 MLX）

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release -DOMLX_M5_BUILD_NAX_METALLIB=ON -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release
```

### 3. 一键量化为 `MIVFP4e` 并启动服务

```bash
# 从 BF16 / FP16 / FP8 闭环量化为 MIVFP4e（附加 --dflash2-dir /path/to/raw-dflash2 --dflash2-quant mivfp4 可同步配对草稿）
python3 encoder/m5_mivfp4_quantize.py --source /path/to/bf16-or-fp8 --output-dir /path/to/model-mivfp4e --tier mivfp4e

# 启动独立 OpenAI / Anthropic 兼容服务端（默认端口 8080，自动加载 serve/config/ninfer-metal.toml）
./serve/scripts/start_ninfer_serve.sh /path/to/model-mivfp4e
```

> **完整部署与进阶细节已拆分为独立章节**：
> - **[快速入门与全量配置手册](getting-started.md)** — 完整编译开关、`packer/` 兼容检测与格式路由、**`512K / 1M` `Dynamic YaRN + ActKV-Lite + KVMem` 全部参数**、`ninfer-metal.toml` 配置项、Path B `--providers-dir` 与净室 Mac 打包。
> - **[DFlash2 伴生草稿与 SpinQuant $R_1$ 配对铁律](getting-started.md#24-dflash2-伴生草稿量化与-spinquant-r_1-配对铁律)** — BF16/Q8/MIVFP4 草稿配对三场景、SHA-256 核验法、Heretic 兼容说明及 Qwen4 抽头分流说明。

---

## 支持模型（Supported Models）

`ninfer-metal` 目前对以下 **5 个主力模型**完成了全链路裸硅深度压榨，主推自研 **`MIVFP4e`** / **`MIVT2.5e`** 格式（`27B–180B` 模型用单份 `4.5–4.7 bpw` 混合 Gauss-FP4 + 关键敏感层 Q8 保护 + `FWHT-64` + NAX 预切瓦，`763B` 模型在 256 GiB M5 Ultra 上用 `~2.55 bpw` 混合 2.5/3-bit Trellis 量化）。

| 模型（Model） | 底层架构与几何规格 | 推荐格式 | 模型获取（Acquisition） | 备注（含推荐并发数） |
|---|---|---|---|---|
| **Qwen3.8-27B** | 3:1 GDN + GQA 稠密混合（`27B`, 64L = 48 GDN + 16 GQA, `H=5120`） | **`MIVFP4e`**<br>*（可选配 `DFlash2-MIVFP4` 或内置 `MTP`）* | • **官方 HF 镜像**：[`scoltzero/Qwen3.8-27B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e)（含配套 [`DFlash2-MIVFP4`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4)）<br>• **本地编码**：基于 [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) 使用 `encoder/` 一键量化打包（草稿从 [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) 转码） | **推荐并发：`B = 1–4`** *（256 GiB M5 Ultra；96 GiB 机型建议 `B = 1–2`）*。制品 `15.24 GiB`（含无损 VLM 视觉塔，文本模式 `0 B` 开销）；完整通过 `512K / 1M` `Dynamic YaRN` 与 `ActKV-Lite` / `KVMem` 验证。encoder 编译前来源：原版权重 [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B)、DFlash2 BF16 权重 [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)。 |
| **Muse-Glimmer-1.5-30B** | 3:1 SWA-2048 + Global NoPE 稠密（`30.5B`, 52L = 39 SWA + 13 Global, `H=6656, hd=128, GQA=16`, Sandwich CenteredRMSNorm, ATEM） | **`MIVFP4e`**<br>*（推荐 `DFlash2-MIVFP4`，原生 `block_size=16`）* | • **官方 HF 镜像**：[`scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e`](https://huggingface.co/scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e)（含配套 [`DFlash2-MIVFP4`](https://huggingface.co/scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-MIVFP4)）<br>• **本地编码**：基于 [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) 使用 `encoder/` 量化打包（草稿来自官方 [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)） | **推荐并发：`B = 1–4`（批处理最高可达 `B = 8`）** *（256 GiB M5 Ultra；96 GiB 机型建议 `B = 1–2`）*。制品 `18.99 GiB`（含无损 VLM 视觉塔 `4.75 bpw` / 纯文本主干 `4.56 bpw`，`30.47 dB` SQNR；纯文本版 `15.40 GiB`）；原生 `1M` 上下文（`32K–128K` Passkey `9/9`、`256K` `3/3`），默认开启官方混合 KV（`39L SWA BF16 + 13L Global Affine4_g128`）、原生 `block_size=16` Tree16 与 `M=16` `B=4 × 4-node` 微树（`Prefill 32K 2,501 tok/s`、`W3 459.9 ms p50`、`Conc B=4 8K 267.5–319.3 agg tok/s`）。调用仅支持 `reasoning_effort`（`low`/`medium`/`high`/`xhigh`，默认 `xhigh`），请勿传入 Anthropic `thinking={"type":"disabled"}`。 |
| **Qwen3.8-Flash-Next** | GDN + QSA + 4-Stream HC + N-gram PLE MoE（`180B-A6.04B`, 48L = 36 GDN + 12 QSA, `512×10`, `H=2560, R=320`） | **`MIVFP4e`（`P3v2` 三文件解耦）**<br>*（推荐配 `incoai` `DFlash2-Q8` / `MIVFP4`，或伴生 `mtp.miv`）* | • **官方 HF 镜像**：*暂未发布*<br>• **本地编码（`P3v2` 完整编译）**：基于 `Qwen/Qwen3.8-Flash-Next` 运行 `encoder/m5_mivfp4_quantize.py` 编译生成 **`P3v2`** 三文件解耦权重（`model.miv` `66.85 GiB` + `mtp.miv` `1.38 GiB` + `engram.miv` `q6` `41.72 GiB`，参数：`--tier mivfp4e --closed-loop --expert-closed-loop --target-bpw 4.5066 --hc-snr-fallback-db 18.5 --mtp-output-mode separate --ple-output-mode separate --ple-layout row_interleaved --ple-format q6 --resume`）<br>• **单独导出 `q6`/`q4` Engram**：无需重编 180B 主干，直接由 BF16 原权重跑 `--engram-only --ple-layout row_interleaved --ple-format {q6\|q4} --engram-output <path>` 单独导出 `q6`（`41.72 GiB`）或 `q4`（`29.80 GiB`）行交错 `engram*.miv` | **推荐并发：`B = 1–2`** *（256 GiB M5 Ultra；`B = 2` 具备 `MAX_ROWS=8` Verify 与双槽 packed PLE 专属优化）*。支持通过 `--engram-artifact` 或 `MIV.app` 在默认 `q6`（`41.72 GiB`）与紧凑 `q4`（`29.80 GiB`）行交错 Engram 间免重编切换；开启 `--ple-residency mmap` 或 `MIV.app` **SSD Offload** 开关可实现 `0 B` GPU PLE 常驻与零掉速卸载（立省 `41.8 / 29.9 GiB` UMA），且 `DFlash2` 自动跳过伴生 `mtp.miv`（`15.72 GiB` 解耦）。 |
| **Qwen4-35B-A3B** | GDN + QSA + 4-Stream HC + N-gram PLE MoE（`35B-A3B`, 40L = 30 GDN + 10 QSA, `256×8`, `H=2048, R=256`） | **`MIVFP4e`（三文件解耦）**<br>*（按负载择优：`B=1` Thinking 用 `Q8-v2`，代码 / 无思考 / `T=0` / `B≥2` 并发用 `Q8-v1`；亦支持伴生 `mtp.miv`）* | • **官方 HF 镜像***（推荐直接下载 **`Q8 v1 / v2`**）*：<br>  - 主模型：[`scoltzero/Qwen4-35B-A3B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e)<br>  - 草稿 **`v1 Q8`**（`incoai` 源）：[`DFlash2-Q8-v1`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1) · BF16 源：[`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)<br>  - 草稿 **`v2 Q8`**（`ThinkDistill`）：[`DFlash2-Q8-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2) · BF16 母本：[`DFlash2-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2)<br>  - `incoai` 上游原版：[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)<br>• **本地编码与 `q6`/`q4` Engram**：基于 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) 走 `encoder/` 编译；`q6`（`16.69 GiB`）/ `q4`（`11.92 GiB`）行交错 Engram 可通过 `encoder/m5_mivfp4_quantize.py --engram-only --ple-layout row_interleaved --ple-format {q6\|q4} --engram-output <path>` 独立导出 | **推荐并发：`B = 1–4`（批处理最高可达 `B = 8`）** *（256 GiB M5 Ultra；96 GiB 机型建议 `B = 1–2`）*。三文件解耦布局（`model.miv` `19.36 GiB` + `mtp.miv` `0.46 GiB` + 默认 `engram.miv` `q6` `16.69 GiB` / 可选 `engram_q4.miv` `11.92 GiB`）；Stage 6D 动态 KV Slab（单流 `41.1–47.2 GiB`、`B=4` 峰值 `52.04 GiB`）；`--ple-residency mmap` / **SSD Offload** 立省 `16.8 / 12.0 GiB` UMA（`0 B` GPU PLE）。**`v1 / v2` 优劣***（以 seeded AL 为准）*：**`v2`** 用于 `B=1` Thinking（`W2_SEEDED AL +4.4%`）；**`v1`** 用于代码 / 无思考 / `T=0` / `B≥2` 并发（`W1_SEEDED AL +4.8%`、`W4 AL +37.3%`、`Conc B=4 +4.7%`）；`W3` 持平（`11.30s` vs `11.35s`，均 `11/11`）。 |
| **Qwen4-35B-A3B**<br>*（`heretic-mlx` Trial 33 破解版）* | GDN + QSA + 4-Stream HC + N-gram PLE MoE（`35B-A3B`, 40L = 30 GDN + 10 QSA, `256×8`, `H=2048, R=256`）· `heretic-mlx` ARA（`L19–28`，拒答率 `85→7/100`，KL `0.0526`） | **`MIVFP4e`（三文件解耦）**<br>*（共用 `DFlash2-Q8-v1 / v2` 或伴生 `mtp.miv`）* | • **官方 HF 镜像**：[`scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33) *（三文件 `model.miv` + `mtp.miv` + `engram.miv` `q6` / `engram_q4.miv` `q4` + `reproduce/` ARA 参数与增量）*<br>• **兼容草稿**：[`DFlash2-Q8-v1`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1) / [`DFlash2-Q8-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2) *（共享 SpinQuant $R_1$ 正交基）*<br>• **导出工具**：[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx) *（基于 `Qwen4-35B-A3B-MIVFP4e` 原位 ARA 导出）* | **推荐并发：`B = 1–4`（批处理最高可达 `B = 8`）** *（256 GiB M5 Ultra；96 GiB 机型建议 `B = 1–2`）*。基于 `Qwen4-35B-A3B-MIVFP4e` 的 **`heretic-mlx` 解除审查版**（`selected_trial=33`，`Refusals 85/100 → 7/100`，`KL = 0.0526`），完整保留三文件解耦布局（`4.71 bpw`，`q6`/`q4` Engram + SSD `mmap` 卸载）、无损 VLM 视觉塔及 `DFlash2-Q8 v1/v2` 兼容性。 |
| **DeepSeek-V4.1-Flash-1214** | MLA/CSA2 + 4-Stream Sinkhorn HC + 16M 词表 Engram MoE（`763B`, 40L, `384×6 + 1 shared`, `H=5120, win=128, topk=512`，原生 `1M` 上下文，内置 3L `DSpark` MTP） | **`MIVT2.5e`（三文件解耦，256 GiB 档）**<br>*（内置 3L `DSpark` MTP `mtp.miv` + SSD 卸载 `engram.miv` `fp8`/`q6`）* | • **官方 HF 镜像**：*仅限本地编码（不提供预量化 HF 镜像，请通过 `encoder/` 或 `MIV.app` 量化工作台本地编译）*<br>• **本地编码（`MIVT2.5e`）**：基于官方 [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) 运行 `encoder/m5_mivt_quantize.py --source <dir> --output-dir <out> --tier A --engram-format fp8 --resume --metal-dir <encoder-tools>` *（先运行 `sh encoder/metal/build.sh <encoder-tools>` 构建 Metal Trellis 辅助工具；可选 `--engram-format q6` 省约 40 GB SSD）* | **推荐并发：`B = 1–4`** *（256 GiB M5 Ultra，需 `iogpu.wired_limit_mb=256000`；512 GiB 机型可选 `MIVFP4e` 档）*。Tier-A 三文件解耦布局（`model.miv` `198.94 GB` + `mtp.miv` `5.57 GB` = `204.51 GB` 常驻 + `engram.miv` `202.76 GB` FP8 0-ULP / `~162 GB` Q6 SSD 卸载，`0 B` GPU Engram）；原生 `FP4` CSA2 KV，CED Prefill（`32K 3,556 / 128K 3,669 / 256K 3,524 tok/s`），`B=1 AR 65–68 / MTP 98–155 tok/s`，批量 `DSpark` MTP（`B=2 131–146 / B=4 154–173 tok/s`），`Passkey 32K–256K 4/4` 与 `W3 11/11`。 |

<details>
<summary><strong>其他已支持模型（Other Models）</strong>（通用微内核路径，未做专项极限压榨：Qwen3.6 / Qwen3.5 / Qwen3 / Llama 3 / Mistral 及社区 oQ4e / MXFP4 / NVFP4）</summary>

<br />

凡通过 `python3 packer/m5_artifact.py inspect-source --source <dir> --json` 兼容性检查的模型均可在 `miv/` 原生运行，无需硬编码白名单：

| 模型 / 系列 | 架构与格式 | 获取 / 接入方式 | 验证说明 |
|---|---|---|---|
| **[`scoltzero/Qwen3.6-35B-A3B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.6-35B-A3B-MIVFP4e)** | 3:1 GDN + GQA 混合 MoE（`256×8`）· `MIVFP4e`（`19.51 GiB`，含无损 VLM 塔） | 官方 HF 镜像或通过 `encoder/` 从 [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) 编码 | M5 Ultra 实测通过（`1,086` 张量载荷校验、Native MTP `208.9 tok/s`） |
| **[`OsaurusAI/Qwen3.6-35B-A3B-mxfp4`](https://huggingface.co/OsaurusAI/Qwen3.6-35B-A3B-mxfp4)** · **[`Jundot/Qwen3.6-35B-A3B-oQ4e-mtp`](https://huggingface.co/Jundot/Qwen3.6-35B-A3B-oQ4e-mtp)** | 3:1 GDN + GQA 混合 MoE（`256×8`）· `MXFP4` / `oQ4e` | `packer/m5_artifact.py convert --nax-pretile` | M5 Ultra 实测通过（MXFP4 `B=1` `216.4 tok/s`、`B=8` `846.3 tok/s` 纯 AR） |
| **[`Qwen/Qwen3.6-27B`](https://huggingface.co/Qwen/Qwen3.6-27B)** | 3:1 GDN + GQA 稠密（`27B`）· `BF16` → `MIVFP4e` | `encoder/` 或 `packer/` | 历史 B0–B3 稠密混合验证 |
| **[`mlx-community/Qwen3.5-0.8B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-0.8B-MLX-4bit)** · **[`Qwen3.5-4B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit)** | 3:1 GDN + GQA 稠密 · `oQ` 4-bit 仿射（`g64`） | `packer/m5_artifact.py convert --nax-pretile` | *历史验证（Apple10+ 限定之前）：*`0.8B` 曾在 16 GiB M4 上验证 `524K` `4.0×` Dynamic YaRN + `kvmem_actkv`（`78.8×` 页池解耦、`48.9×` NVMe TTFT、`3/3` NIAH）；现行推理引擎仅支持 Apple10（M5+） |
| **Qwen3 / Qwen2.5、Llama 3 / 3.1 / 3.2 / 3.3、Mistral / Mixtral** | 通用纯注意力 GQA + SwiGLU（Dense 与 `2..256` 专家 MoE，`head_dim` `64/128/256`） | `encoder/`（`BF16/FP16/FP8 → MIVFP4e`）或 `packer/`（`oQ3–q8`、`MXFP4`、`BF16/FP16`） | 通用 Path A 主线底座支持（`PureFullAttentionAdapter` 已过 GPU 套件） |
| **主力模型的社区第三方量化包（`oQ4e` / `MXFP4` / `NVFP4`）** | 如 `Jundot/Qwen3.8-27B-oQ4e-mtp`、`mlx-community/Qwen3.8-27B-mxfp4`、`RedHatAI/Qwen3.8-27B-MXFP4`、`nvidia/Qwen3.8-27B-NVFP4` | `oQ` 走 `packer/ convert`（受 `[oq_requant_forbidden]` 保护）；`MXFP4/NVFP4` 走 `packer/ transcode-mivfp4` 秒级无损/高保真转码 | 均在 M5 Ultra 完成 `1K–256K` 预填与 `B=1/4` `0-ULP` 实测 |

</details>

---

## 性能一览（Performance at a Glance）

> **交互式全景性能看板**：打开零依赖单文件 **[交互式性能看板](../../benchmarks/dashboard.html)**（支持 EN / 中文与浅/深色切换，或通过 [HTMLPreview 在线预览](https://htmlpreview.github.io/?https://github.com/scoltzero/ninfer-metal/blob/main/docs/benchmarks/dashboard.html)）——已填入同一台 **Apple M5 Ultra（80 核 · 256 GiB）** 原版权重的 **3 引擎 × 3 主力模型 × 4 真实 Harness 工况**实测数据与图表*（历史 `v0.1.0` 六大支柱实测数据完整保留在看板归档视图中）*。

### 1. 三组严格对照口径

针对每个主力模型，在同一台物理 **Apple M5 Ultra（80 核 GPU / 256 GiB）** 上均采用最新版内核对比 **3 组引擎**：
1. **`oMLX` (`oQ4e`)** — 最新版 [`jundot/omlx`](https://github.com/jundot/omlx) 跑 `oQ4e`。
2. **`Splash` (`MLX` · 冷预填附 `GGUF +8%` 参考估算)** — 最新版 [`incoai/splash`](https://github.com/incoai/splash) 实测 MLX 权重（`27B` 用 `MXFP4`，`Flash-Next` 用 `oQ4e`，**`Qwen4-35B-A3B` 为 Splash 1.8.2 无损 `INT8KV` 加载 `MLX 4-bit affine g64` `mlx-community/Qwen4-35B-A3B-4bit`**），并在 Splash 1.7.7 冷预填维度透明附注 GGUF `+8%` 参考值。
3. **`ninfer-metal (miv)` (`MIVFP4e`)** — 最新本地 `main` 主线 + 内嵌 SMG 网关与各模型默认投机后端（`DFlash2` / `MTP`）。

### 2. 三组核心对比总表 *（Apple M5 Ultra 原版权重实测）*

| 模型 | 引擎与格式 | Prefill `4K / 32K / 70K / 256K` (tok/s) | 写代码 / 数学公式 (tok/s) | 思考链路 `temp=0.6`（`<think>` / 正文 tok/s） | Claude Code 工具调用带思考（多轮间距 TTFT · L2/L3 命中 · 总耗时） | `temp=0` 不开思考基线（AR / Spec tok/s） | 峰值 UMA 与推荐并发纯解码 |
|---|---|---|---|---|---|---|---|
| **Qwen3.8-27B** *（512K 实测 · 1M YaRN）* | `oMLX (oQ4e)` | `2,606 / 2,373 / 1,952 / 1,042` | `169.1` | `97.2 / 120.8` *(综合 101.8 · 202.9ms 卡顿)* | `695.8ms · 90.9% · 40.2s (11/11)` | `43.2 / 123.3` | `86.58 GiB · 55.5 (37.2/s)` |
| | `Splash (MXFP4 + DF2)` | `2,145 / 1,967 / 1,702 / 1,006` | `238.8` | `145.2 / `**`194.8`** *(综合 160.1 · 48.8ms 卡顿)* | `560.5ms · 90.9% · 38.9s (11/11)` | `— / 291.4†` | `98.23 GiB · 56.8 (73.0/s)` |
| | **`miv (MIVFP4e + DF2)`** | **`2,868 / 2,907 / 2,839 / 2,600`** *(512K: 2,575)* | **`255.6`** | **`156.7`** / `192.9` (**`171.0` 综合** · **`42.6ms` 卡顿**) | **`462.8ms` · 90.9% · `38.5s` (11/11)** | **`60.0`** / `202.3†` | **`66.31 GiB` · `292.5` (`78.8/s`)** |
| **Qwen3.8-Flash-Next** | `oMLX (oQ4e)` | `5,861 / `**`6,360`**` / `**`6,209`**` / 5,668` | `165.8` | `137.1 / 151.9` *(综合 144.0 · 349.9ms 卡顿)* | `356.4ms · 90.9% · 26.9s (11/11)` | `105.4 / 150.6` | `141.97 GiB · 79.4 (32.8/s)` |
| | `Splash (oQ4e + DF2)` | `5,417 / 4,794 / 4,567 / 4,222` | **`252.8`** | `150.1 / 182.3` *(综合 161.7 · **`36.3ms`** 卡顿)* | **`261.4ms` · 90.9%** · `26.5s (11/11)` | `— / `**`181.9`** | **`135.85 GiB`** · `112.9 (69.3/s)` |
| | **`miv (MIVFP4e + DF2)`** | **`6,102`**` / 6,236 / 6,068 / `**`5,740`** | `245.5` | **`160.6 / 192.4` (`171.2` 综合** · `38.2ms` 卡顿) | `277.9ms · 90.9% · `**`22.3s`**` (11/11)` | **`125.7`** / `174.6` | `141.63 GiB · `**`272.2` (`70.7/s`)** |
| **Qwen4-35B-A3B** | `oMLX (oQ4e)` | `10,871 / 11,250 / 10,886 / 9,624` | `231.1` | `202.1 / 207.1` *(综合 204.0 · 361.3ms 卡顿)* | `214.4ms · 90.9% · 19.8s (10/11)` | `181.8 / 222.3` | `69.97 GiB · 92.6 (41.9/s)` |
| | `Splash 1.8.2 (af4g64 + DF2, INT8KV)` | `10,261 / 9,506 / — / 8,142` | `403.9` | `298.3 / 299.0` *(综合 294.2 · 22.0ms 卡顿)* | `161.7ms · 90.9% · 19.0s (8/11)` | `— / 356.2` | `49.96 GiB · 218.0 (128.9/s)` |
| | **`miv (MIVFP4e + DF2-Q8 v1/v2)`** | **`12,251 / 11,527 / 10,903 / 10,151`** | **`418.4` (`v1`)** | **`289.5 / 292.7` (`291.8` 综合 · `14.8ms` 卡顿, `v2`)** | **`169.6ms` · `90.9%` · `11.4s` (`11/11`, `v2`)** | **`204.4 / 587.5` (`v1`)** | **`52.04 GiB` · `572.6` (`149.5/s`, `v1`)** |

> `†` **W4 开放式续写双峰说明（`Qwen3.8-27B`）**：`bench_3way_showcase.py` 的 4 样本开放指令带随机 `uuid4` 前缀，在不同量化权重上会在“复述抄写上文（`~374–409 tok/s`）”与“新写内容（`~180–215 tok/s`）”间分叉（原版 `miv` Stage 9 WI9.6 恰落 1 抄 3 新 = `202.3 tok/s`，Splash 2 抄 2 新 = `291.4 tok/s`）。在不可分叉的受控 `W4_SPLIT` 下，原版 `Qwen3.8-27B` `miv` 达 `16K 新写 215.7 tok/s`（反超 Splash `215.1`）、`4K 新写 233.7 tok/s`、`4K 复述 351.4–385.3 tok/s`（另注：`Qwen3.8-27B` 预填充采用 `W4A8 + Sage2 + MInference`，512K 达 `2,575 tok/s`；`Qwen4-35B-A3B` Stage 9C 采用零损 `ExactNax + u4_nax4sg` + `qwen4_up_mix_a8` + `DFlash2-Q8 v1/v2` 且自动全常驻 PLE）。

> **Peak UMA 与 PLE 常驻口径说明（`Qwen3.8-Flash-Next` & `Qwen4-35B-A3B`）**：三家引擎（`miv`、`oMLX`、`Splash`）均在 **PLE / Engram 全表常驻（`resident`）模式**下（未启用 SSD Offload）、以同一套 XNU `proc_pid_rusage`（`ri_phys_footprint`）进程树采样测得：
> - **动态 KV Slab（`Qwen4-35B-A3B`）vs 启动预分配（`Flash-Next`）**：`Qwen4-35B-A3B` 引入 Stage 6D 动态 KV Slab 与按需槽位后，全常驻 PLE 下单流 UMA 仅 **`41.1–47.2 GiB`**，`B=4` 并发峰值仅 **`52.04 GiB`**（同时低于 `oMLX` 的 `69.97 GiB` 与 `Splash 1.8.2 INT8KV` 的 `49.96 GiB`（`ex 56.38 GiB`））；`Qwen3.8-Flash-Next` 仍采用启动时固定预分配（`≤512` 基线 `122.43` vs `101.87 / 102.87 GiB`），但从 `≤512` 拉升至 `256K` 增幅仅 `+12.6 GiB`（`oMLX` 为 `+39.1 GiB`）。
> - **按需 SSD 卸载与 `P3v2` `q6` 说明**：表内 `Qwen3.8-Flash-Next` 的 `miv` `141.63 GiB` 为 Stage 5c `MIVFP4e-P3`（含 `29.80 GiB` `q4` PLE）全常驻实测；最新三文件解耦 `P3v2` 默认 `q6` Engram（`41.72 GiB`）全常驻时峰值高约 `+12 GiB`，但在实际部署中一键开启 `--ple-residency mmap`（**SSD Offload**）可将 GPU PLE 常驻降至 `0 B`，在热解码近零掉速下直接省去 `~29.9 / 41.8 GiB`（`Flash-Next`，`mmap` 抽测峰值约 `~91.8 GiB`）或 `~12.0 / 16.8 GiB`（`Qwen4-35B-A3B`）UMA。

### 3. `Qwen4-35B-A3B`：MIV 100% 无损模式 vs `Splash 1.8.2` 无损 KV / 全速有损模式

> **按 seeded AL 统一择优（严格 100% 无损 `Passkey 9/9`）**：**开 Thinking (`B=1`) 用 `v2` (`ThinkDistill-Q8`)**；**不开 Thinking (`W1/W4`) 与 `B≥2` 并发用 `v1` (`incoai-Q8`)**。注：`2× Cold T=0` 同 SHA-256 指**同一草稿**；跨草稿因验证宽度不同导致 BF16 规约平局分叉，SHA 不保证一致。

| 维度 | MIV · `v1` (`incoai-Q8`) | MIV · `v2` (`ThinkDistill-Q8`) | Splash 1.8.2 无损 KV<br>(`af4g64 + INT8KV`) | Splash 1.8.2 全速有损<br>(`nvfp4 + ResPLE + A8`) | 对比结论 |
| --- | --- | --- | --- | --- | --- |
| 精度 / 大海捞针 | `Passkey 9/9` (`KL==0`；同草稿 `2×T=0` 同哈希) | `Passkey 9/9` (`KL==0`；同草稿 `2×T=0` 同哈希) | `Passkey 9/9` | `Passkey 8/9`（丢 1 针） | 100% 无损；跨草稿 SHA 可能分叉 |
| **`W1_SEEDED AL`（主指标）** | **`4.5823`（`+4.8%`，推荐）** | `4.3718` | `—` | `—` | **`v1` 胜（`+4.8% AL`）** |
| `W1` 代码与数学 (tok/s) | `418.4` (ABAB) / `441.3` (seeded) | `428.4` (`med 442.5`) | `403.9` (`767.3ms`) | `427.0` (`679.9ms`) | 均赢无损 Splash；按 AL 选 `v1` |
| **`W2_SEEDED AL`（主指标）** | `2.9008` | **`3.0274`（`+4.4%`，推荐）** | `—` | `—` | **`v2` 胜（`+4.4% AL`）** |
| `W2` Thinking / `w2_extra` | `ovr 297.4 / ex 281.7` | `ovr 285.7–297.9 / ex 290.9 (th 288.3)` | `th 298.3 / ex 288.1` | `th 288.9 / ex 325.6` | `v2` 追平无损 Splash (`288.3 vs 288.1`) |
| `W3` Claude Code 工具流 | `11.30 s` (`11/11`) | `11.35 s` (`11/11`, `p50 169.6ms`) | `19.0 s` (`8/11`) | `15.8 s` (`10/11`) | `v1/v2` 持平；快 `1.39×–1.67×`，唯一 `11/11` |
| **`W4 (T=0) AL`（主指标）** | **`6.1021`（`+37.3%`，推荐）** | `4.4435` | `—` | `—` | **`v1` 胜（3 轮零噪声 `+37.3%`）** |
| `W4` `T=0` 确定性 / 复述 | **`587.5 tok/s`**（3 轮中位） | `466.6 tok/s`（3 轮中位） | `356.2` (`16K 792`) | `307.4` (`16K 754`) | `v1` 领先 Splash `+65% ~ +91%` |
| **`Conc B=4` 聚合与 AL** | **`572.6 tok/s`（`AL 2.6357`, `+4.7%`，推荐）** | `547.2 tok/s`（`AL 2.5436`） | `218.0*` (`e2e 186.8`) | `249.3*` (`e2e 213.5`) | **`v1` 胜（`+4.7%`）；碾压 Splash `2.30×–2.63×`** |
| `Prefill 4K / 64K / 256K` | `12,251 / 11,105 / 10,151` | `12,251 / 11,105 / 10,151` | `10,261 / 9,124 / 8,142` | `11,804 / 10,127 / 8,910` | 全长度领先，`256K` 唯一破万 |
| 常驻 / 峰值 `UMA` | `41.1–47.2 / B=4 52.04 GiB` | `41.1–47.2 / B=4 52.04 GiB` | `49.96 GiB` (`ex 56.38`) | `51.05 GiB` (`ex 55.88`) | 单流更省 (`-3~-9 GiB`) |

![3-Way Cold Prefill Context Ladder](../../assets/charts/3way-prefill-ladder.svg)

![3-Way Real-World Decode Workloads](../../assets/charts/3way-harness-decode.svg)

![Claude Code Multi-Turn TTFT & Recommended Concurrency Pure Decode](../../assets/charts/3way-claudecode-concurrency.svg)

### 4. 标准化测试维度

- **Prefill 上下文梯度**：`≤512`、`4K`、`16K`、`32K`、`64K`、**`70K`** *（64K 越界探测点）*、`128K`、`256K` *（`Qwen3.8-27B` 基础配置已统一为 1M，附带 `512K / 1M` 点位）*，统一对比 `TTFT (ms)`、`Prefill (tok/s)` 与 `Peak UMA (GiB)`。
- **4 类直观工况（Claude Code Harness）**：(W1) 写代码与数学公式、(W2) 深度思考链路（`Thinking ON, temp=0.6`）、(W3) Claude Code 多轮工具调用带思考（`tool_call`/`tool_result`/`cache_control`）、(W4) 理论无思考基线（`Thinking OFF, temp=0.0`，纯 AR 与 Spec）。
- **核心一眼对比指标**：冷/热跟进 **TTFT（多轮间距）**、**L2/L3 前缀命中率**、**`<think>` 与正文分段 `tok/s`**、流式卡顿 **`max_gap_ms`**、**峰值 UMA（`GiB`）**、**多轮墙钟总耗时**、**推荐并发纯解码合计吞吐**（剔除预填）及 **质量护栏**（Passkey / Tool-JSON）。
- **历史 `v0.1.0` 完整实测归档**：[`dashboard.html`](../../benchmarks/dashboard.html) · [`kv_accel_512k_1m_benchmarks.md`](../../benchmarks/kv_accel_512k_1m_benchmarks.md) · [`m5ultra_phase3_1_256k_acceptance.md`](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md)。

---

## 微内核架构（Microkernel Architecture）

`ninfer-metal` **按底层计算架构与芯片几何形态划分微内核，而非按模型命名家族归类**。同一命名家族跨代间往往发生根本性架构跃迁（如 `Qwen3.6-35B` 是 `GDN + GQA + 256×8 MoE`，而 `Qwen4-35B-A3B` 引入了 `QSA` 稀疏注意力、`4-Stream Hyper-Connections` 与 `N-gram PLE`）；即便架构同源，当 `H`、秩 `R` 或专家几何变化影响 Apple10 GPU CU 波次划分与寄存器预算时（如 `Qwen3.8-Flash-Next` 的 `H=2560, R=320, 512×10` vs `Qwen4-35B-A3B` 的 `H=2048, R=256, 256×8`），也会以独立微内核实现物理隔离。

### 1. 计算架构 ↔ `.cpp` / `.h` / `.metal` 核心文件映射

| 架构分层 | 代表模型 | 核心 `miv/src/` 宿主文件 | 核心 `miv/kernels/` 微内核文件 | 硬件特化与几何隔离要点 |
|---|---|---|---|---|
| **共享 Metal 4 底座** | 全部支持模型 | `metal.mm`, `qwen_forward.cpp`, `qwen_program.cpp`, `qmv.cpp`, `w4a8_nax.h`, `actkv_manager.cpp`, `nvme_kv_tier.cpp`, `ane/` | `row_exact.metal`, `qmv_t1.metal`, `w4a8_nax.metal`, `mxfp4_nax.metal`, `affine_nax.metal`, `bf16_nax.metal`, `ane_pack_unpack.metal`, `cache_blend.metal`, `lora.metal` | `< 2 GiB` Compute ICB、三态 QMV/W4A16/W4A8（`1.0×` 单副本权重）、`<= 16 KiB` / `<= 10 KiB` SRAM & `0 B` 溢出、Dual-ANE 2.0、`ActKV-Lite / KVMem / Dynamic YaRN` |
| **Arch-1：纯注意力 GQA + SwiGLU** *（Dense & MoE）* | Qwen2.5/3、Llama 3.x、Mistral / Mixtral | `attention.cpp`, `attention_sage2.h`, `mlp.cpp`, `moe.cpp`, `model_config.cpp` | `attention_{nax_prefill,sage2,minference,affine4,split_kv}.metal`, `mlp.metal`, `moe.metal`, `w4a8_moe_nax.metal` | 通用 `head_dim` 64/128/256、`WN=4 FP16-PV Sage2` + `MInference`、`2-SG affine4_g128` Split-KV |
| **Arch-2：3:1 GDN + GQA 混合架构** *（Dense & `256×8` MoE）* | **Qwen3.8-27B**、Qwen3.6、Qwen3.5 | `gdn.cpp`, `gdn_prefill.h`, `kv_arch_adapter.cpp`（`HybridGdnFullAttnAdapter`） | `gdn_layer.metal`, `gdn_chunk_nax.metal`, `gdn_replay.metal` | `9.0 KiB` `dv16_flex_c64` 全 M5 核数零尾波；GDN 状态仅 FP32/FP16（禁 BF16）；`uma_slab` 状态快照 |
| **Arch-2b：3:1 SWA-2048 + Global NoPE 稠密（`H=6656, hd=128, GQA=16`）** | **Muse-Glimmer-1.5-30B**（`30.5B`） | `qwen_forward.cpp`, `dflash_forward.cpp`, `miv_muse_reasoning_parser.rs` | `attention_nax_prefill.metal`（`hd128 wm4`）, `attention_affine4.metal`（`hd128`）, `attention_split_kv.metal`（`r16_batched_mt4_hd128`）, `rmsnorm_projection.metal`（Sandwich CenteredRMSNorm + `FWHT-64`）, `target_verify_gpu.metal`（`microtree4`） | 混合 KV（`39L SWA BF16 + 13L Global Affine4_g128`）、原生 `b=16` Tree16 与 `M=16` 单瓦 `B=4 × 4-node` 无损微树 |
| **Arch-3a：GDN + QSA + 4-Stream HC + PLE（`H=2560, R=320, 512×10`）** | **Qwen3.8-Flash-Next**（`180B-A6.04B`） | `qwen4_forward_ops.h`, `qwen4_index.h`, `qwen4_ple.cpp`, `moe_nax.h` | **`qwen4_hc_projection.metal`** *（独占）*, `qwen4_{hc_ple,qsa,moe11}.metal`, `moe_nax.metal`（`down_v2_r4`） | 物理隔离 `<2560, 320>` HC 核（`MAX_ROWS=8`、`(p.flags & 2u)` `inj_nax_v2`）、2-pass QSA 索引器复用 `a8`、`down_v2_r4`（640-TG）、双槽并行 `mmap` PLE |
| **Arch-3b：GDN + QSA + 4-Stream HC + PLE（`H=2048, R=256, 256×8`）** | **Qwen4-35B-A3B**（`35B-A3B`） | `qwen4_forward_ops.h`, `qwen4_mtp_ops.h`, `qwen4_index.h`, `moe_nax.h` | **`qwen4_hc_projection_h2048.metal`** *（隔离）*, `moe_nax.metal`（`down_v2_r2_bt`, `M=9..64`）, `qwen4_qsa.metal` | 物理隔离 `_h2048` 80-TG HC 核、精确 `(E==256 && h==2048)` 门控分流 `M<=8` vs `M=9..64` 分桶 `moe_nax` + `0-ULP` 内联路由缩放 + `RowExactPortableV1` 回退 |
| **Arch-4：MLA / CSA2 + Sinkhorn HC + Engram + MIVT2.5e** | **DeepSeek-V4.1-Flash-1214**（`763B`）、DeepSeek V3 / R1 *（MLA 底座）* | `deepseek_v41_backend.mm`, `deepseek_v41_mivt.mm`, `deepseek_v41_forward.cpp`, `deepseek_engram.cpp`, `kv_arch_adapter.cpp`（`MlaLatentAdapter`） | `deepseek_v41_{backend,mla_csa2,hc,engram,moe_gate}.metal`, `mivt_{moe_decode,verify_nax,wxa8_nax}.metal`, `mla_attention.metal` | `MIVT SyAv 2.5/3-bit` Trellis NAX、CED Prefill（`tail=2,541`）、`FP4` CSA2 + `FP8` Radix-256/2048 索引器、异步 `MTLSharedEvent` SSD Engram、批量 3L `DSpark` MTP + `ContextCopy` |
| **Arch-S：投机草稿架构（`MTP` / `DFlash2`）** | `z-lab`、`RadixArk`、`incoai` `DFlash2` 与原生 `MTP` | `mtp_forward.cpp`, `dflash2*.cpp`, `target_verify_gpu.cpp`, `spec_controller.h` | `mtp_forward.metal`, `dflash2_program.metal`, `dflash_forward.metal`, `target_verify_gpu.metal` | 零回读 GPU 验算、8-SG `DFlash2`（强制 `BF16` 草稿 KV，自动跳过内嵌 MTP）、按上游训练规范分流 Qwen4 抽头（`L_i+1` post-PLE vs 4-Stream HC 均值） |

*（全部 57 个 `.metal` 着色器与 `miv/src/` 逐文件明细表见 [`architecture.md`](architecture.md)。）*

### 2. 架构版本演进史（`v0.0.1` → `v0.1.0` → `v0.2.0` → `v0.2.1` → `v0.2.2` → `v0.2.3` → `v0.2.4`）

| 版本 | 架构演进要点 |
|---|---|
| **`v0.0.1`** | 初代纯 Metal 4 / NAX 裸金属核心，面向 **Arch-2（3:1 GDN + GQA 稠密与 256×8 MoE）**，奠定 `MXFP4`/`oQ` QMV、`0-ULP` `W4A16` Verify、`< 2 GiB` Compute ICB、`affine4_g128` Split-KV、`MTP`/`DFlash2` 及 Provider SPI v2 守护进程能力。 |
| **`v0.1.0`** | 完整独立交付产品线（独立 `MIV.app` 与 `ninfer-metal-serve`）；泛化 **Arch-1（通用纯 GQA Dense/MoE）** 与 **Arch-4（MLA 底座）**；落地自研 **`MIVFP4/MIVFP4e`** 5 阶段编码器、`174.9 TF` `W4A8` + `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0；上线 `512K/1M` `ActKV-Lite + KVMem + Dynamic YaRN` 及全库四层 `<= 16 KiB` SRAM / `0 B` 溢出 CI 审计。 |
| **`v0.2.0`** | 全面支持 **Arch-3（GDN + QSA + 4-Stream HC + N-gram PLE）** 并确立**按几何物理隔离**规范（**`Arch-3a` `Qwen3.8-Flash-Next`** 与 **`Arch-3b` `Qwen4-35B-A3B`** 零回归并存）；双路线 `DFlash2` 抽头；并行 `mmap` PLE 预取；内嵌 Rust **Shepherd Model Gateway (`smg`)**，补齐 9-Harness 协议兼容与 L3 工具流 `PostDecode` 零重算缓存。 |
| **`v0.2.1`** | **Qwen4-35B-A3B Stage 1–9**：`16-row` 混合推测树与等调上凹包络优先级、`DraftAhead` GPU 尾流水（`99.83%` 占空比）、`80-TG 62-GPR hc_read _r6` 与 Stage 6D 动态 KV Slab（单流 `41.1–47.2 GiB` UMA）。**Stage 9C** 自蒸馏 `DFlash2-Q8-v2` 与按负载择优双草稿 **`--draft-policy {v1,v2,auto}`**（`B=1` Thinking 用 `v2`，代码/非思考/`T=0`/`B≥2` 用 `v1`）。**`MIV.app`** 新增 Qwen4 三档草稿选择器与旗舰三模型下载中心。 |
| **`v0.2.2`** | **流式并发槽位扩展与 UMA 余量制动**：消除冷启动 `B=4`/`B=8` TTFT 屏障，工作线程外渐进扩容，保护 Stage 6D-D KV Slab 并发增长，新增 `libproc` Top-3 进程诊断、空闲槽位收缩与 `POST /v1/models/{id}/slots` 控制。**`MIV.app`**：缺失启动模型改为告警跳过，下载中心升级为三级模型身份识别，新增菜单栏实时 **Network Activity (`NET`)** 网速监控。 |
| **`v0.2.3`** | **Apple10+（M5 系列）专用引擎、Qwen4-35B-A3B P4 Prefill 与 SSD Offload、多 SKU 适配**：启用 Apple10+ 快速失败校验（移除 Apple9/M4 推理回退）；P4 Prefill 全长度（`≤512 → 256K`）超越 Splash 1.9.1，`PleRowCache` Q4/Q6 SSD Offload（`auto` 默认），Tree16 `mmap` PLE 重叠，懒并行 `B=4` 槽位（`659–685 tok/s`），BF16 分档 `index_scores`，Stage 4–7 KV/前缀优化；适配 `64c Ultra / 40c Max / 20c Pro`；发布 **`Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`**。 |
| **`v0.2.4`** *（当前版本）* | **DeepSeek-V4.1-Flash-1214（`763B`，本地 `encoder/` `MIVT2.5e`）与 Muse-Glimmer-1.5-30B（`30.5B`，`MIVFP4e` + `DFlash2-MIVFP4`）**：新增独立隔离 **Arch-4** MLA/CSA2/Sinkhorn HC/Engram/DSpark 微内核与 `S0–S6-D` 压榨（`204.51 GB` 常驻 + SSD Engram，CED Prefill `32K–256K 3.5K–3.7K tok/s`，`PR #6574 MTP 98.14`，批量 `B=2/4` MTP；仅本地 `encoder/` 编译）；新增 **Arch-2b** `hd=128 GQA=16`、官方混合 KV（`39L SWA BF16 + 13L Global Affine4_g128`）、`M=16` `B=4 × 4-node` 微树、SMG ATEM `reasoning_effort` 解析器及 `MIV.app` 下载/模型/量化工作台适配。 |

### 3. 双通道微内核更新、编写规范与跨 Agent 通用压榨 Skill

`ninfer-metal` 支持两种微内核更新与扩展路径：
- **Path A — 合入主线内核（`miv/`, GPL-3.0）**：基于共享 `libomlx_m5_core_runtime` 提交架构图、`packer/`/`encoder/` 规则与几何隔离 `.metal` 核，自动继承 `serve/`、`MIV.app`、KV 分级与四层 CI 审计。
- **Path B — 并行独立 Sidecar 微内核（Provider SPI v2，协议自由）**：将独立微内核打包放于 `~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/`，经 `ninfer-metal-serve --providers-dir` 通过 `AF_UNIX` 与内置 `miv` 同端口并行托管并受统一 UMA 仲裁。

我们已将全部内核编写规范、Apple10 硬件法则与端到端极限压榨流程融合封装为**跨 Agent 通用 Skill**，在 **Antigravity、Claude Code、Codex 及任意标准 Agent-Skills 工具**下均通过相对符号链接平行挂载（`.agents/skills/m5-silicon-squeeze`、`.claude/skills/m5-silicon-squeeze`、`.codex/skills/m5-silicon-squeeze`），开箱即用：

- **[跨 Agent 通用压榨 Skill (`skills/m5-silicon-squeeze`)](../../../skills/m5-silicon-squeeze/SKILL.md)** — 端到端 Phase 0 → Stage 5 模型接入、一次性 `MIVFP4e` 编码、微内核编写红线与全维度压榨流水线。
- **[Microkernel Foundry 与内核编写规范](microkernel-foundry.md)** — Path A/B 扩展路径、显式架构+几何双门控、物理隔离、`// [MODEL:<Name>]` 标注与 `RowExactPortableV1` 回退规范。
- **[Apple M5 全系硅片优化手册 v3.0](../../silicon-guides/m5-series-optimization-playbook.md)** — 统一整理的 18 条 Apple10 物理铁律、8 档 M5 SKU 调优矩阵、UMA 准入方程与真机踩坑排雷录。
- **[核认证与准入标准 v3.0](../../standards/core-certification-standard.md)** — Gate 1–4 强门禁、四层 `0 B` 溢出审计与机读证据包规范。

---

## 鸣谢（Acknowledgments）

### 网关、服务端与模型生态
- **[Shepherd Model Gateway (`smg-project/smg`)](https://github.com/smg-project/smg)** *（原 SGLang Model Gateway）* — 驱动 `serve/` 内嵌高性能 Rust 模型网关，提供 OpenAI/Anthropic 协议、9-Harness 兼容与流式观测能力。
- **[Qwen 团队（`Qwen3.5 / 3.6 / 3.8 / Qwen4`）](https://github.com/QwenLM/Qwen3)** — 开源前沿混合线性/稀疏架构（`GDN`、`QSA`、`4-Stream Hyper-Connections`、`N-gram PLE`）与基础模型权重。
- **[Meta（`Muse-Glimmer-1.5-30B` 与 `-assistant`）](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** — 3:1 SWA-2048 + Global NoPE 稠密架构、原生 `1M` 上下文、ATEM 通道化推理与原生 `block_size=16` 投机草稿模型。
- **[DeepSeek（`DeepSeek-V4.1-Flash-1214`）](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** — 混合 MLA/CSA2 稀疏注意力、4-Stream Sinkhorn Hyper-Connections、16M 词表 Engram 记忆与内置 3 层 DSpark MTP 架构。
- **[`jundot/omlx`](https://github.com/jundot/omlx)** — Apple Silicon 推理服务生态与 `oQ` 量化基准。
- **[`Neroued/ninfer`](https://github.com/Neroued/ninfer)** — 原生推理引擎参考，启发了显式内存所有权、确定性调度与 C++ 文本工具设计。
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — 上游 `common/jinja`（`llama-jinja`）支撑 `serve/` 零 Python C++ 聊天模板渲染。
- **[`p-e-w/heretic`](https://github.com/p-e-w/heretic)** 与 **[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)** — 免训练模型修改框架与 Apple Silicon MLX 生态。
- **[`incoai/splash`](https://github.com/incoai/splash)** — Apple Silicon 本地推理社区实践启发（含多轮工具流回复末尾状态缓存与 Hyper-Connection 融合核对标交流）。

### 投机解码与草稿生态
- **[`z-lab/dflash`](https://github.com/z-lab/dflash)** 与 **[`bstnxbt/dflash-mlx`](https://github.com/bstnxbt/dflash-mlx)** — DFlash / DFlash2 块扩散投机解码架构与 Apple Silicon 草稿生态。
- **[RadixArk / SpecForge](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — `Qwen4-35B-A3B-Dflash2` 伴生草稿权重与 SGLang PR `#55681` post-PLE `L_i+1` 特征抽头规范。
- **[`incoai`](https://huggingface.co/incoai)** — `Qwen3.8-Flash-Next-DFlash2` 与 `Qwen4-35B-A3B-DFlash2` 伴生草稿权重（Stage 9C 自蒸馏 [`DFlash2-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2) 的上游基座）以及 4-Stream HC 均值特征捕获方案。
- **Multi-Token Prediction（`MTP`）** 与 **位置耦合投机校验（`position_coupled_v1`）** — 内嵌草稿头与零回读 GPU 校验机制。

### 模型架构、量化与软硬协同技术
- **Hyper-Connections（`HC`）**、**Qwen Sparse Attention（`QSA`）** 与 **Engram / Per-Layer Embeddings（`PLE`）** — 多流残差混合、稀疏 Top-K 注意力索引与逐层词元嵌入架构。
- **[`Gated DeltaNet`（`GDN`）](https://arxiv.org/abs/2412.06464)** 与 **[`Flash Linear Attention`（`FLA`）](https://github.com/fla-org/flash-linear-attention)** — 分块 WY 形式线性注意力预填核（`gdn_chunk_nax`）与单 CB UMA 状态续写。
- **[`KVQuant`](https://github.com/SqueezeAILab/KVQuant)**、**[`FOSCAR`](https://github.com/FutureMLS-Lab/FOSCAR)** 与 **[`FlashDecoding`](https://github.com/Dao-AILab/flash-attention)** — `affine4_g128` 低比特 KV 量化与 Split-KV 并行在线 Softmax 解码。
- **`ActKV-Lite` / `KVMem` / `Quest` 与 `YaRN`（`Dynamic YaRN`）** — 衰减峰值 LRFU 淘汰、UMA ↔ NVMe 两级归档与 NEON SDOT Quest 冷页召回，以及支撑 `512K / 1M` 的分段 RoPE 扩展。
- **OCP `MXFP4`**、**NVIDIA `NVFP4`**、**[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)**、**[`QuIP#` / `FWHT`](https://github.com/Cornell-RelaxML/quip-sharp)**、**[`AWQ`](https://github.com/mit-han-lab/llm-awq)**、**[`DuQuant`](https://github.com/Hsu1023/DuQuant)**、**[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** 与 **`MACaQ`** — 支撑 `encoder/` `MIVFP4` / `MIVFP4e` 五阶段量化管线的核心算法基础。
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**、**[`SageAttention2`](https://github.com/thu-ml/SageAttention)**、**[`MInference`](https://github.com/microsoft/MInference)**、**[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** 与 **[`LoRA`](https://arxiv.org/abs/2106.09685)** — 分块 NAX 预填注意力、`INT8` QK + `FP16` PV、动态稀疏、RAG 选区重算与双模 LoRA（`merge`/`bypass`）。
