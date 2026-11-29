<p align="center"><img src="../../assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>面向 Apple M5+ 的原生 Metal 4 NAX、Compute ICB 与 Dual-ANE 大模型推理套件（核心代号 <code>miv</code>）</strong>
</p>

<p align="center">
  <a href="https://github.com/scoltzero/ninfer-metal/stargazers"><img src="https://img.shields.io/github/stars/scoltzero/ninfer-metal?style=flat-square&logo=github" alt="GitHub Stars" /></a>
  <a href="https://github.com/scoltzero/ninfer-metal/releases"><img src="https://img.shields.io/github/downloads/scoltzero/ninfer-metal/total?style=flat-square" alt="GitHub Downloads" /></a>
  <a href="miv-v0.05-changelog.md"><img src="https://img.shields.io/badge/release-miv--v0.05-264742?style=flat-square" alt="Latest Release miv-v0.05" /></a>
  <img src="https://img.shields.io/badge/platform-Apple%20M5%2B%20%C2%B7%20macOS%2027%2B-18181b?style=flat-square" alt="Platform Apple M5+ macOS 27+" />
  <img src="https://img.shields.io/badge/backend-Metal%204%20NAX%20%2B%20Dual--ANE-4b6268?style=flat-square" alt="Backend Metal 4 NAX + Dual-ANE" />
  <a href="../../../LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-52525b.svg?style=flat-square" alt="License GPL-3.0" /></a>
</p>

<div align="center">

[English](../../../README.md) | **简体中文** | [繁體中文](../zh-TW/README.md) | [日本語](../ja/README.md) | [한국어](../ko/README.md) | [Español](../es/README.md) | [Français](../fr/README.md) | [Deutsch](../de/README.md)

</div>

---

**`ninfer-metal`** 是纯 C++20 / Objective-C++ / Metal 4 大模型推理套件，面向配备硬件 **Neural Accelerators (NAX)**、**Compute ICB** 与 **Dual-ANE** 的 Apple Silicon 芯片（`M5 / M5 Pro / M5 Max / M5 Ultra`，`MTLGPUFamilyApple10+`，`macOS 27+`）。

- **零 Python，零 MLX 运行时（`miv/` + `serve/`）**：输出干净的 Mach-O 二进制（`ninfer-metal-serve`、`mseries_backendd`、`m5rt_runner` 与硬件标定探针）及预编译 Metal 4 `.metallib` 着色器，仅链接 Apple 系统框架——在干净的 Mac 上无需 Xcode、Python 或 Homebrew 动态库即可直接运行。
- **独立 macOS 桌面应用（`miv-app/`，已实现）**：原生 SwiftUI **`MIV.app`** 现已完整落地，内置随包 `ninfer-metal-serve` 引擎与根路径 `/` 网页控制台，集成模型下载、`oQ` 与 `MIVFP4`/`MIVFP4e` 量化工作台、16 项沙箱准确率/上下文基准评测及一键客户端接入，无需安装 oMLX 或系统 Python 即可独立构建和运行。
- **独立 OpenAI 服务（`serve/`）**：单二进制 C++20 服务（`ninfer-metal-serve`），在同一 HTTP/SSE 端口并行托管进程内 `miv` 与路径 B SPI v2 微内核（`/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/health`、`/metrics`），内置 C++ BPE 分词器、Jinja 聊天模板、`<think>` `reasoning_content` 拆分与 Qwen XML/JSON `<tool_call>` 解析。
- **单副本三态 NAX 引擎与 `256K` 预填栈**：离线 `.miv` v2/v2.1 权重一次驻留（体积 `1.0×`），自适应直通 `M=1..2` 合并 `SIMD QMV` 解码（`mivfp4` 实测 `1,037 GB/s`）、`M=4..16` `0-ULP` `W4A16` 投机校验（`928 GB/s`，`Native MTP` / `DFlash2`）与 `M>=32` `INT8×INT8` `W4A8` NAX 预填（`150–174.9 TF`，`0 B` 寄存器溢出）+ `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0，配套 `affine4_g128` KV 缓存、`<think>` 跨轮滚动 UMA 前缀复用及双模 LoRA（`merge`/`bypass`）。
- **`oMLX-extend` 即插即用共存（`omlx-extend/` + `omlx/`）**：基于上游 `jundot/omlx`（`v0.8.4`）通过 AF_UNIX Provider SPI v2 Sidecar 接入 **`miv 核心后端`**——已适配 `.miv` 模型按 O(1) 自动路由，未适配模型原样留在 Stock MLX，Sidecar 与 MLX 在同一内存上限下共享 UMA。

### 仓库产物目录划分（根目录 6 大独立产物）

| 目录 | 产物 | 职责 |
|---|---|---|
| [`miv/`](../../../miv/) | **MIV 核心** | 纯 C++20 / ObjC++ / Metal 4 NAX 与 Dual-ANE 推理核心库（`libomlx_m5_core_runtime.a`）、`.metallib` 着色器、`mseries_backendd` SPI v2 守护进程与 `m5rt_runner` |
| [`serve/`](../../../serve/) | **独立服务** | 原生 C++20 OpenAI HTTP/SSE 服务（`ninfer-metal-serve`）、内嵌网页控制台（`/`）、共享配置 `ninfer-metal.toml` 与一键脚本 `start_ninfer_serve.sh` |
| [`packer/`](../../../packer/) | **打包器与检测器** | `.miv` v2/v2.1 容器打包、离线 NAX 预重排与 `< 5 ms` 双层模型兼容性检测器（`m5_artifact.py`） |
| [`encoder/`](../../../encoder/) | **编码器（`MIVFP4/e`）** | 软硬协同五级离线量化校准器（SpinQuant + AWQ + FWHT-64 + GPTQ/LDLQ + Simulated-A8 MACaQ）与 `MXFP4`/`NVFP4` 无损转码器（`m5_mivfp4_quantize.py`） |
| [`miv-app/`](../../../miv-app/) | **MIV 独立 App** | 原生 SwiftUI macOS 桌面应用（`MIV.app`），内嵌引擎、模型工具、量化工作台与评测套件 |
| [`omlx-extend/`](../../../omlx-extend/) | **`oMLX-extend` 扩展层** | 轻量 Provider SPI v2 扩展层、上游 `jundot/omlx`（`omlx/`）三方同步脚本、DMG 打包与微内核注册表 |

---

## 性能一览

![单流解码与 0-ULP 投机加速](../../assets/charts/decode-speedup.svg)

![1K 至 256K 冷预填吞吐与 256K 首字延迟加速](../../assets/charts/prefill-scaling.svg)

![多用户并发扩展聚合吞吐](../../assets/charts/concurrency-scaling.svg)

以上数据全部实测于物理 Apple M5 Ultra（`80-GPU / 256 GiB` 与 `64-GPU / 96 GiB`）独立干净子进程：
- **解码与 `0-ULP` 投机加速**：原生 **`Qwen3.8-27B-MIVFP4e`**（SpinQuant + Q8 NAX $R_1$，`~4.52 bpw / 14.3 GiB`）在全格式 27B 投机吞吐中位居第一——单流 AR 达 **`61.01 tok/s`**（UMA `15.66 GiB`，较 `oQ4e` `+12.9%`）、Native MTP **`154.26 tok/s`**（较 `oQ4e 140.48` `+9.8%`、较原生 oMLX `+49.4%`）、DFlash2 **`196.75 tok/s`**（`3.22×` AR，超越 `MXFP4 186.74` 与 `oQ4e 185.23`）、`B=4` 并发达 **`AR 182.91 / MTP 457.92 / DFlash2 505.57 tok/s`**（`3.41×` oMLX，`AR/MTP/DF2` 与 `B=1/2/4` 全项 `100%` `0-ULP` 一致），`64K` AR 保持 **`55.27 tok/s`** 且 UMA 仅 **`16.45 GiB`**（较原生 oMLX aff4 少 `2.68 GiB`）；**`NVFP4→MIVFP4e`**（`17.7 GiB`、`34.63 dB` SQNR）达 AR **`46.90 tok/s`**、MTP **`121.33 tok/s`**、DFlash2 **`171.18 tok/s`**、`B=4` DFlash2 **`418.51 tok/s`**（MTP `B=4` `362.63`，`MTP == DFlash2` 及 `B=1/2/4` 投机批 `0-ULP` 一致）；`Qwen3.8-27B` `MXFP4` / `oQ4e` 达 **`186.74 / 185.23 tok/s`**（`DFlash2`）与 **`496.60 / 500.57 tok/s`**（`B=4`）；`Qwen3.6-35B-A3B` 纯 AR 达 **`216.44 tok/s`**（`+23.7%`）、`B=8` 达 **`846.29 tok/s`**（`+52.6%`）。
- **`1K–256K` 冷预填与 `mivfp4` 三态微内核实测**：`mivfp4` 单核实测达到 **`174.9 TFLOPS`** Linear / **`167.6 TFLOPS`** SwiGLU+FWHT64+A8（较 `oQ4` 高 `+5.9 / +6.1 TF`，15 个 `.metallib` 全量 `3,088` PSO 保持 **`0 B` 寄存器溢出**）、`T=8` 投机校验 **`878 / 928 GB/s`**、`T=1` QMV **`1,037 GB/s`**（`104.5%` 实测 DMA）。端到端 `W4A8 + Sage2 + MInference` 下 **`Qwen3.8-27B-MIVFP4e`** 在 `1K–128K` 全面领先 `oQ4e`（`16K` 峰值 **`2,882.4 tok/s`**、`1K` `+27.3%`），`256K` 冷预填仅 **`107.1 秒`（`2,447.1 tok/s`，`3.24×` vs `v0.03 BF16`）** 且 256K UMA 压至 **`20.18 GiB`**（较 `oQ4e` 少 `3.1 GiB`）；`NVFP4→MIVFP4e` 达 `16K` **`2,657.2 tok/s`**、`256K` **`113.3 秒`（`2,312.8 tok/s`，`3.06×`，`23.84 GiB` UMA）**，与 `oQ4e`（`106.7 s`）、`MXFP4`（`110.5 s`）共同实现 **`240/240`（`100%`）多针 NIAH** 全通过。
- 全部五张图表（含 `64K` 稳定性与多轮滚动 UMA 内存曲线）及完整实测表见 **[`miv-v0.05` 发布说明](miv-v0.05-changelog.md)** 与 **[Phase 3.1 `1K–256K` 验收矩阵](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md)**。

---

## 支持的模型、打包器、编码器与微内核

### 1. 打包器与自动检测器（[`packer/m5_artifact.py`](../../../packer/README.md)）

对任意模型目录，内置 **O(1) 双层兼容性检测器**（`inspect-source`，`< 5 ms` 仅读 `config.json` 与 `.safetensors` 头部元数据，不加载权重本体）可直接判定**能不能用**并输出精准原因：
- **Layer 1（计算图拓扑门控）**：自动校验模型架构、`head_dim`、GDN / GQA 几何、MoE 专家数与 top-k、是否存在 `q_norm`/`k_norm` 与注意力输出门控、是否共享词表（tied `lm_head`）。
- **Layer 2（逐张量量化重排规划）**：核验每个权重张量的量化格式，自动剥离 VLM 非文本分支（`visual.*`、`vision_tower.*`、`audio_tower.*` 等），对暂不支持的方案（如 MLA 或 AWQ/GPTQ `.qweight`）返回精确 `blocker_code`。

| 源权重家族 | 支持打包与重排的格式 | 输出 `.miv` v2/v2.1 NAX 排布 | 说明 |
|---|---|---|---|
| **`oQ` Affine 系列** | `q3`、`q4`、`q5`、`q6`、`q8`（`g64` / `g128`，含混合精度 `oQ4e` 与 `affine8`） | `oq_nax_lane_g64_v2` / `oq_nax_lane_g128_v2`（兼容 `oq_nax_tiled_g64_v1`） | 零运行时重排；原生支持 `161–167 TF` `W4A8` 预填与精确 `W4A16` 解码 |
| **`MXFP4` 系列** | MLX `MXFP4` 与 `compressed-tensors` `mxfp4-pack-quantized`（`E2M1 × UE8M0`，`g32`） | `mx_nax_tiled_bk128_v1`（亦支持秒级无损转码为 `mivfp4_e2m1`） | 原生 `150–155 TF` `W4A8` 预填与 `0-ULP` 解码；支持按层 `MXFP4 + affine8` 混排 |
| **原生全精度系列** | `BF16`、`FP16`（及按层混排的 `BF16`/`FP16` + 量化权重） | `direct_bf16_v1` / `direct_f16_v1` | 原样无损打包，适用于全精度模型与 `DFlash2` 草稿模型 |
| **原生 `MIVFP4` / `MIVFP4e`** | `mivfp4_e2m1_g64_s16_v1`、`mivfp4_gauss_g64_s16_v1`（`+ q8_lane_v2`） | `mivfp4_nax_lane_g64_v2` / `mivfp4_expert_nax_lane_g64_v2` | 单副本 `4.50 bpw` / `~4.52 bpw`，64 对齐 Pad-on-Pack，零激活和 `ra` 开销 |
| **配套投机模型** | `DFlash2DraftModel`（`BF16`）、嵌入式 `MTP` 头 | 原生 `.miv`（`extract-mtp` / `bundle-mtp`） | 与主模型联动打包重排 |

### 2. 编码器与源权重转换策略（[`encoder/m5_mivfp4_quantize.py`](../../../encoder/README.md)）

编码器内置源格式防呆分类器（`classify_mivfp4_source`），对市面上常见权重执行分流转换与保护：

| 源权重格式 | 编码器策略 | 目标产物 | 说明 |
|---|---|---|---|
| **`MXFP4` / `NVFP4`** | **秒级无损 / 高保真转换**（`transcode-mivfp4`） | `mivfp4_e2m1_g64_s16_v1`（`4.50 bpw`） | `G=16` 子缩放整数折叠：`MXFP4` `>99.8%` 块 `0-ULP` 无损直转，`NVFP4`（`g16 E4M3`）高保真直转 |
| **`oQ` 系列（`oQ3–oQ8` / `oQ4e`）** | **严禁二次转换**（`[oq_requant_forbidden]`） | **建议直接走 `packer/` 原生 `miv` 重排**（`oq_nax_lane_g64_v2`） | 现成 `oQ` 权重已在 `miv/` 原生跑出 `161–167 TF` `INT8×INT8`；UI 与默认 CLI 强制拦截二次有损转 4-bit（仅允许作为量化全精度模型时省 4 倍内存的辅助敏感度参考） |
| **`BF16` / `FP16` / `FP8`** | **五级硬件协同量化重排**（`BF16`/`FP16` 亦可经 `packer/` 无损重排） | `mivfp4`（`4.50 bpw` 高斯格点）或 `mivfp4e`（`~4.52 bpw`，敏感层同构 `q8_lane_v2`） | 离线 SpinQuant $R_1/R_2$（同步正交吸收 `DFlash2.fc` / `MTP.fc`）→ AWQ/DuQuant 通道平滑 → Pad-on-Pack 64 对齐 + `FWHT-64` → 旋转域 GPTQ/LDLQ → Simulated-A8 `MACaQ` 闭环微调 |

### 3. `miv` 核心目前支持的模型种类与家族

`miv/` 核心已取消固定 `model_type` 白名单，凡通过 `packer/m5_artifact.py inspect-source` 与 `QwenForward::supports_config` 校验的模型均可原生运行：

| 模型家族 / 拓扑 | 支持规格与几何特性 | 支持权重格式 | 接入模式 | 署名 / 来源 |
|---|---|---|---|---|
| **Qwen3.5 / 3.6 / 3.8 混合架构 Dense**（`gdn_hybrid_gqa`） | `0.8B – 27B`，3:1 GDN + GQA，支持 `Native MTP` / `DFlash2` 与 VLM 文本自动剥离 | `MIVFP4/e`、`MXFP4`、`oQ3–q8`、`BF16/FP16` | 路径 A（主线） | `ninfer-metal` 核心 |
| **Qwen3.5 / 3.6 / 3.8 混合架构 MoE**（`gdn_hybrid_gqa` + MoE） | `35B-A3B`、`122B-A10B`（`256×8` + 共享专家），支持 `DFlash2` / `MTP` | `MIVFP4/e`、`MXFP4`、`oQ3–q8`、`BF16/FP16` | 路径 A（主线） | `ninfer-metal` 核心 |
| **通用纯注意力 GQA + SwiGLU 家族**（`pure_gqa_swiglu`） | Dense 与 MoE（`2..256` 专家、`top-1..8`、可选共享专家），覆盖 **Qwen2.5 / Qwen3、Llama 3/3.1/3.2/3.3、Mistral / Mixtral** 等标准结构（`head_dim` `64/128/256`，自动兼容可选 `q_norm`/`k_norm`、可选输出门控 `attn_output_gate`、共享 `lm_head`） | `MIVFP4/e`、`MXFP4`、`oQ3–q8`、`BF16/FP16` | 路径 A（主线） | `ninfer-metal` 核心 |
| **投机解码草稿家族**（`dflash2_draft`、`MTP`） | `DFlash2DraftModel`（覆盖 Qwen3.5–3.8 全尺寸）与嵌入式 `MTP` | `BF16`、`oQ`、`MXFP4`、`MIVFP4` | 路径 A（主线） | `ninfer-metal` 核心 |
| *DeepSeek MLA、Gemma（GeGLU/Softcap）、GLM、MiniMax 等* | *含专属非标准算子架构* | *开放* | 路径 A / 路径 B | **[加入微内核工坊 →](microkernel-foundry.md)** |

开发者与编程 Agent 可通过 **[微内核工坊](microkernel-foundry.md)** 扩充更多模型家族（路径 A 主线 PR 署名，或路径 B 并行 SPI v2 Sidecar 登记至 [`omlx-extend/registry/microkernels.json`](../../../omlx-extend/registry/microkernels.json)）。

---

## 快速开始

### 1. 编译 `miv/` 核心与 `serve/` 独立服务（零 MLX / 零 Python）

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOMLX_M5_BUILD_NAX_METALLIB=ON \
  -DOMLX_M5_BUILD_MLX_LEGACY_SMOKE=OFF \
  -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release
```

### 2. 检测、打包或编码权重

```bash
# < 5 ms 自动检测模型是否支持打包与运行
python3 packer/m5_artifact.py inspect-source --source /path/to/model --json

# 重排已有 oQ / MXFP4 / BF16 / FP16 模型为 .miv v2
python3 packer/m5_artifact.py convert --source /path/to/model --output /path/to/model/model.miv --source-repo org/model --nax-pretile

# 将 BF16 / FP16 / FP8 编码量化为 mivfp4e（或无损转码 MXFP4 / NVFP4）
python3 encoder/m5_mivfp4_quantize.py --source /path/to/bf16-or-fp8 --output-dir /path/to/out-mivfp4e --tier mivfp4e
```

### 3. 启动 `serve/`、`MIV.app` 或 `oMLX-extend`

```bash
# 一键启动独立 C++ OpenAI 服务（默认端口 8080，自动加载 serve/config/ninfer-metal.toml）
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# 构建并打开独立 SwiftUI MIV.app 桌面应用
./miv-app/build-app.sh
open dist/MIV.app

# 检查 oMLX-extend SPI v2 扩展补丁状态
./omlx-extend/scripts/apply_spi_patch.sh --omlx-dir ./omlx --check-only
```

---

## 深入阅读

| 文档 | 内容 |
|---|---|
| **[`oMLX-extend` 可视化上手指南](omlx-extend-guide.md)** | 5 步看懂 `oMLX` macOS 界面：微内核卡片、模型引擎徽章、自动路由与切回原生 MLX、MTP / DFlash2 与 4-bit KV 量化，以及零手写共享配置 |
| **[快速入门与配置](getting-started.md)** | 环境要求、零 MLX CMake 编译（`miv/` + `serve/`）、`packer/` 打包检测与 `encoder/` 量化、`MIV.app` 构建、一键 `serve/scripts/start_ninfer_serve.sh`、`oMLX-extend` Sidecar 配置、`serve/config/ninfer-metal.toml`（含预填/ANE/LoRA 开关）以及底层 CLI/守护进程用法 |
| **[架构与多模型共存](architecture.md)** | 根目录 6 大产物架构、三态 Metal 4 NAX + Dual-ANE 2.0 核心（`miv/`）、独立 `serve/` 与 `MIV.app`、Provider SPI v2、O(1) 自动路由、UMA 内存协调与原子符号链接热更新 |
| **[微内核工坊](microkernel-foundry.md)** | 面向开发者与编程 Agent 的 M5+ 新模型家族微内核征集指南（DeepSeek MLA、Gemma、GLM、MiniMax）及 Silicon-Squeeze Skill |
| **[发布说明（`miv-v0.05`）](miv-v0.05-changelog.md)** | Phase 3.1 `1K–256K` 预填图表与验收矩阵（256K 提速 `3.26×`、`150–167 TF`）、`mivfp4`/`mivfp4e` 与 Dual-ANE 2.0、`MIV.app`、6 产物拆仓、零溢出与 `otool -L` 审计，附 [`miv-v0.02`](miv-v0.02-changelog.md) 与 [`miv-v0.01`](miv-v0.01-changelog.md) 基线 |
| **[路线图](roadmap.md)** | `miv-v0.01` 之后的计划里程碑 |
| **[文档索引](../../README.md)** | 8 语种文档镜像、硬件指南、SKU 校准档案（`64-GPU` / `80-GPU`）、后端规范与认证标准 |

---

## 鸣谢

### 生态、服务框架与投机解码基石
- **[`jundot/omlx`](https://github.com/jundot/omlx)** — 上游 oMLX 推理服务与 macOS 应用，`oMLX-extend` 在此基础上扩展。
- **[`Neroued/ninfer`](https://github.com/Neroued/ninfer)** — 参考原生推理引擎，为显式内存所有权、确定性调度与 C++ 文本/分词基础设施提供重要启发。
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — 上游 `common/jinja`（`llama-jinja`），支撑 `serve/` 零 Python C++ 聊天模板渲染。
- **[`z-lab/dflash`](https://github.com/z-lab/dflash)** 与 **[`bstnxbt/dflash-mlx`](https://github.com/bstnxbt/dflash-mlx)** — DFlash / DFlash2 块扩散投机解码框架与 Apple Silicon 草稿模型生态。
- **[`p-e-w/heretic`](https://github.com/p-e-w/heretic)** 与 **[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)** — 上游 Heretic 免训练模型编辑框架，及其 Apple Silicon 原生 MLX 移植与社区量化衍生权重。

### Decode 解码阶段优化技术
- **[`KVQuant`](https://github.com/SqueezeAILab/KVQuant)** 与 **[`FOSCAR`](https://github.com/FutureMLS-Lab/FOSCAR)** — 低比特 KV Cache 量化与仿射折叠（Affine Folding）解码注意力思想，支撑 `miv` 的 `0-ULP` `affine4_g128` Metal 4 NAX 内核。
- **[`FlashDecoding`](https://github.com/Dao-AILab/flash-attention)** — Split-KV 并行在线 Softmax 归约思想，保障 `2K–64K+` 长上下文解码速度平直不掉速。
- **Multi-Token Prediction (`MTP`)** 与 **位置耦合投机校验（`position_coupled_v1`）** — 嵌入式多步草稿头结合零 CPU 回读 GPU 校验，以及 `<think>` 感知的跨轮滚动 UMA 前缀复用。
- **[`LoRA`](https://arxiv.org/abs/2106.09685)**（HF PEFT 与 `mlx-lm`）— 双模推理适配：加载期 UMA NAX 瓦片融合（`merge`）与运行期低秩 `BF16` 热切换（`bypass`）。

### Prefill 预填与软硬协同量化技术
- **OCP Microscaling (`MXFP4`)** 与 **NVIDIA `NVFP4`** — 4-bit `E2M1` 微缩放权重标准，在 Apple10 NAX 上原生加速并支持无损转码至 `mivfp4_e2m1`。
- **[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)** 与 **[`QuIP#` / 快速沃尔什-阿达玛变换（`FWHT`）](https://github.com/Cornell-RelaxML/quip-sharp)** — 离线 Cayley-SGD 正交旋转（$R_1 / R_2$）与寄存器级 `FWHT-64` 去相关变换，彻底抑制激活离群值以支撑 `INT8×INT8` `W4A8` 高保真预填。
- **[`AWQ`](https://github.com/mit-han-lab/llm-awq)** 与 **[`DuQuant`](https://github.com/Hsu1023/DuQuant)** — 激活感知通道平滑思想，离线迁移至耦合投影与归一化权重（零运行时开销）。
- **[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** 与 **`MACaQ`** — 旋转域 Hessian 误差补偿与模拟 `INT8` 激活的离散坐标闭环微调，构成 `encoder/` `mivfp4`/`mivfp4e` 核心管线。
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**、**[`SageAttention2`（`Sage2`）](https://github.com/thu-ml/SageAttention)**、**[`MInference`](https://github.com/microsoft/MInference)** 与 **[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** — 分块 NAX 分页预填注意力、`INT8` QK + `FP16` PV 量化、垂直斜线动态块稀疏（256K 预填提速 `3.26×` 且保持 `100%` NIAH）以及非前缀 RAG 选区重算。
- **[`Gated DeltaNet`（`GDN`）](https://arxiv.org/abs/2412.06464)** 与 **[`Flash Linear Attention`（`FLA`）](https://github.com/fla-org/flash-linear-attention)** — 分块 WY 形式线性注意力 NAX 预填核（`gdn_chunk_nax`）与单命令缓冲区 GPU UMA 状态续算。
