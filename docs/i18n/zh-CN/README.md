<p align="center"><img src="../../assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>面向 Apple M5+ 的原生 Metal 4 NAX、Compute ICB 与 Dual-ANE 大模型推理套件（核心代号 <code>miv</code>）</strong>
</p>

<p align="center">
  <a href="https://github.com/scoltzero/ninfer-metal/stargazers"><img src="https://img.shields.io/github/stars/scoltzero/ninfer-metal?style=flat-square&logo=github" alt="GitHub Stars" /></a>
  <a href="https://github.com/scoltzero/ninfer-metal/releases"><img src="https://img.shields.io/github/downloads/scoltzero/ninfer-metal/total?style=flat-square" alt="GitHub Downloads" /></a>
  <a href="https://github.com/scoltzero/ninfer-metal/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/release-v0.1.0-264742?style=flat-square" alt="Latest Release v0.1.0" /></a>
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
- **独立 macOS 桌面应用（`miv-app/`，已实现）**：原生 SwiftUI **`MIV.app`** 现已完整落地，内置随包 `ninfer-metal-serve` 引擎与根路径 `/` 网页控制台，集成模型下载、`oQ` 与 `MIVFP4`/`MIVFP4e` 量化工作台、单模型 **「KV 加速」** 子页（`256K / 512K / 1M` 一键预设与 `KvAccelRuntimeSection` 实时遥测）、16 项沙箱准确率/上下文基准评测及一键客户端接入，无需安装 oMLX 或系统 Python 即可独立构建和运行。
- **独立 OpenAI 服务（`serve/`）**：单二进制 C++20 服务（`ninfer-metal-serve`），在同一 HTTP/SSE 端口并行托管进程内 `miv` 与路径 B SPI v2 微内核（`/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/health`、`/metrics`），内置 C++ BPE 分词器、Jinja 聊天模板、`<think>` `reasoning_content` 拆分、Qwen XML/JSON `<tool_call>` 解析以及完整的 KV 加速与 Dynamic YaRN 观测指标。
- **单副本三态 NAX 引擎与 `256K` 预填栈**：离线 `.miv` v2/v2.1 权重一次驻留（体积 `1.0×`），自适应直通 `M=1..2` 合并 `SIMD QMV` 解码（`mivfp4` 实测 `1,037 GB/s`）、`M=4..16` `0-ULP` `W4A16` 投机校验（`928 GB/s`，`Native MTP` / `DFlash2`）与 `M>=32` `INT8×INT8` `W4A8` NAX 预填（`150–174.9 TF`，`0 B` 寄存器溢出）+ `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0，配套 `affine4_g128` KV 缓存、`<think>` 跨轮滚动 UMA 前缀复用及双模 LoRA（`merge`/`bypass`）。
- **UMA 两级 KV 加速（`ActKV-Lite` + `KVMem`）与 `512K / 1M` 超长上下文（`miv/` + `serve/` + `miv-app/`）**：面向统一内存的严格两级 `UMA <-> NVMe SSD` KV 引擎（自动识别 `full_attention`、`hybrid_gdn_full_attn`、`mla_latent` 三类架构适配器），彻底解耦 `logical_rope_tokens` 与 `active_kv_tokens` 及物理/逻辑 `KvPagePool` 容量——融合 GPU 观测窗口页评分与衰减峰值 LRFU（`ActKV-Lite`）、整会话 NVMe 冷归档恢复与多线程 NEON SDOT Quest 页级语义召回（`KVMem`）、Chunked Prefill 流式淘汰、分段 `Dynamic YaRN`（`<= orig_max` 保持 `1.0×` 严格无损 / `512K` `2.0×` / `1M` `4.0×`，含免疫 `-ffast-math` 的 48-bit `2π` RoPE 与跨档位缓存隔离）、`Native MTP` 继承（`< 2 GiB` ICB 安全）及 `DFlash2` `> 256K` 滑窗局部重锚定。
- **历史 `oMLX-extend` 共存层（已归档至 `archive/omlx-extend-final`）**：此前基于上游 `jundot/omlx`（`v0.8.4`）提供 Provider SPI v2 Sidecar 扩展；当前主线聚焦独立栈 `miv/` + `serve/` + `miv-app/`（历史界面指南保留于 [`omlx-extend-guide.md`](omlx-extend-guide.md)）。

### 仓库产物目录划分（独立主线产物）

| 目录 | 产物 | 职责 |
|---|---|---|
| [`miv/`](../../../miv/) | **MIV 核心** | 纯 C++20 / ObjC++ / Metal 4 NAX 与 Dual-ANE 推理核心库（`libomlx_m5_core_runtime.a`）、`ActKV-Lite` / `KVMem` / `Dynamic YaRN` 1M 栈、`.metallib` 着色器、`mseries_backendd` SPI v2 守护进程与 `m5rt_runner` |
| [`serve/`](../../../serve/) | **独立服务** | 原生 C++20 OpenAI HTTP/SSE 服务（`ninfer-metal-serve`）、内嵌网页控制台（`/`）、`/v1/models`·`/health`·`/metrics` KV/YaRN 遥测、默认配置 `ninfer-metal.toml` 与一键脚本 `start_ninfer_serve.sh` |
| [`packer/`](../../../packer/) | **打包器与检测器** | `.miv` v2/v2.1 容器打包、离线 NAX 预重排与 `< 5 ms` 双层模型兼容性检测器（`m5_artifact.py`） |
| [`encoder/`](../../../encoder/) | **编码器（`MIVFP4/e`）** | 软硬协同五级离线量化校准器（SpinQuant + AWQ + FWHT-64 + GPTQ/LDLQ + Simulated-A8 MACaQ）与 `MXFP4`/`NVFP4` 无损转码器（`m5_mivfp4_quantize.py`） |
| [`miv-app/`](../../../miv-app/) | **MIV 独立 App** | 原生 SwiftUI macOS 桌面应用（`MIV.app`），内嵌引擎、KV 加速（`256K/512K/1M`）预设界面、模型工具、量化工作台与评测套件 |
| `omlx-extend/` *（已归档）* | **历史 `oMLX-extend` 扩展层** | 已归档至 `archive/omlx-extend-final`（历史说明见 [`omlx-extend-guide.md`](omlx-extend-guide.md)） |

---

## 性能一览

> **交互式全景看板**：打开零依赖单页 **[交互式全景性能看板](../../benchmarks/dashboard.html)**（支持中/英切换与浅色/深色主题，亦可 [在线预览](https://htmlpreview.github.io/?https://github.com/scoltzero/ninfer-metal/blob/main/docs/benchmarks/dashboard.html)），交互浏览物理 **Apple M5 Ultra**（`80-GPU / 256 GiB` 与 `64-GPU / 96 GiB`）及 **Apple M4**（`16 GiB`）的全部 6 组核心实测数据。

| 维度 | 核心实测指标 | 校验门禁 |
|---|---|---|
| **单流解码与 `0-ULP` 投机** | `Qwen3.8-27B-MIVFP4e`：**`61.01`** AR / **`154.26`** MTP / **`196.75 tok/s`** DFlash2（`3.22×` AR，`15.66 GiB` UMA） | `100%` `0-ULP`（`AR == MTP == DF2`） |
| **多用户并发扩展** | `B=4` **`182.91 / 457.92 / 505.57 tok/s`**（`3.41×` oMLX）；`Qwen3.6-35B-A3B` **`216.44`**（`B=1`）/ **`846.29 tok/s`**（`B=8`，`+52.6%`） | `100%` `0-ULP`（`B=1/2/4`） |
| **`1K–256K` 冷预填与微内核** | `174.9 TF` Linear / `167.6 TF` SwiGLU+FWHT64+A8 / `1,037 GB/s` QMV；`16K` **`2,882.4 tok/s`**；`256K` **`107.1 s`**（`2,447.1 tok/s`，`3.24×`，`20.18 GiB`） | `0 B` 溢出（`3,088` PSO），`240/240` NIAH |
| **`512K / 1M` 超长上下文** | 纯线性 `O(N)` 预填（`2,258→2,260 tok/s`）、`O(1)` UMA（`+0.03–0.32 GiB`，`13.4×` 池解耦）、`1M` T2 **`160.6–171.3 tok/s`** DF2 / **`138.3 tok/s`** MTP（`<450 ms` TTFT） | **`36/36`（`100%`）** NIAH；`<=256K` `1.0×` 无损 |
| **量化 `DFlash2` 草稿配套** | `DFlash2-MIVFP4`（`1.268 GiB`，**`-64.6%`**）/ `Q8`（`2.074 GiB`，`-42.1%`）：**`+7.9%`** 贪心（`119.71`，峰值 `127.62`）/ **`+12.7%`** A/B（`151.72 tok/s`），**`-2.61 GiB`** UMA | `100%` `0-ULP` 校验；`96K` `3/3` NIAH |
| **UMA 两级 KV 与 `16 GiB` M4** | M5U `64K/128K` 解码 **`+24.1% / +22.0%`**、`8.98×` NVMe 切回；M4 `524K` **`78.8×`** 池解耦（`0.70 GiB` UMA）与 **`48.9×`** NVMe 恢复 | `21/21` + `3/3` NIAH；`100%` 逐 bit 一致 |

### 1. 单流解码、`0-ULP` 投机加速与多用户并发

![单流解码与 0-ULP 投机加速](../../assets/charts/decode-speedup.svg)

![多用户并发扩展聚合吞吐](../../assets/charts/concurrency-scaling.svg)

- 原生 **`Qwen3.8-27B-MIVFP4e`**（SpinQuant + Q8 NAX $R_1$，`~4.52 bpw / 14.3 GiB`）在全格式 27B 单流与批量投机吞吐中位居第一（`B=1` 达 `61.01` AR / `154.26` MTP / `196.75` DF2，`64K` AR 保持 `55.27 tok/s` 且 UMA 仅 `16.45 GiB`，较原生 oMLX 省 `2.68 GiB`；`B=4` 达 `182.91 / 457.92 / 505.57 tok/s`），并与 **`NVFP4→MIVFP4e`**（`17.7 GiB`、`34.63 dB` SQNR：`B=1` `46.90 / 121.33 / 171.18`，`B=4` `362.63 / 418.51`）、`MXFP4`（`186.74` / `496.60`）、`oQ4e`（`185.23` / `500.57`）及 MoE `Qwen3.6-35B-A3B`（`216.44` / `846.29`）共同通过全项 `0-ULP` 一致性核验。

### 2. `1K–256K` 冷预填与 `mivfp4` 三态微内核

![1K 至 256K 冷预填吞吐与 256K 首字延迟加速](../../assets/charts/prefill-scaling.svg)

- Apple10 M5 Ultra 上 `mivfp4` 微内核达 **`174.9 TFLOPS`** Linear / **`167.6 TFLOPS`** SwiGLU+FWHT64+A8（较 `oQ4` 高 `+5.9 / +6.1 TF`，15 个 `.metallib` 全量 `3,088` PSO 保持 **`0 B` 寄存器溢出**）、`T=8` 校验 **`878 / 928 GB/s`**、`T=1` QMV **`1,037 GB/s`**（`104.5%` DMA）。端到端 `W4A8 + Sage2 + MInference` 下 `Qwen3.8-27B-MIVFP4e` 在 `1K–128K` 全面领先 `oQ4e`（`1K` `+27.3%`，`16K` 峰值 **`2,882.4 tok/s`**），`256K` 冷预填仅 **`107.1 秒`**（`20.18 GiB` UMA，较 `oQ4e` 少 `3.1 GiB`），与 `NVFP4→MIVFP4e`（`113.3 s`、`23.84 GiB`）、`oQ4e`（`106.7 s`）、`MXFP4`（`110.5 s`）共同实现 **`240/240`（`100%`）多针 NIAH** 全通过。

### 3. `512K / 1M` 超长上下文（`Dynamic YaRN` + `ActKV-Lite` / `KVMem`）

![512K 与 1M 超长上下文线性预填、恒定 UMA 与 1M 投机解码](../../assets/charts/kv-512k-1m-scaling.svg)

### 4. SpinQuant-$R_1$ 量化版 `DFlash2` 草稿配套模型（`BF16` → `Q8` → `MIVFP4`）

![SpinQuant-R1 量化 DFlash2 草稿体积、UMA 与多场景提速对比](../../assets/charts/dflash2-quantized-companions.svg)

### 5. `64K / 128K` 解码加速、多会话 NVMe 与本地 `16 GiB` Apple M4

![M5 Ultra 与本地 16 GiB Apple M4 的 UMA 两级 KV 加速对比](../../assets/charts/kv-nvme-m5-m4-accel.svg)

- 完整实测矩阵与复现方式见 **[交互式全景性能看板](../../benchmarks/dashboard.html)**、**[KV 加速与 `512K / 1M` 基准报告](../../benchmarks/kv_accel_512k_1m_benchmarks.md)**、**[`miv-v0.05` 发布说明](miv-v0.05-changelog.md)** 与 **[Phase 3.1 `1K–256K` 验收矩阵](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md)**。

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

开发者与编程 Agent 可通过 **[微内核工坊](microkernel-foundry.md)** 扩充更多模型家族（路径 A 主线 PR 署名，或路径 B 并行 SPI v2 Sidecar）。

---

## 已实测验证模型

下表汇总本仓库实际完成测试验证的全部模型权重（所有 Hugging Face 链接均经实测可访问），并逐行明确标注 **`KVMem` / `ActKV-Lite`** 与 **分段 `Dynamic YaRN`** 的单独实测状态：

| 模型名称 | 支持方式 | 下载地址 | 备注 |
|---|---|---|---|
| **`scoltzero/Qwen3.8-27B-MIVFP4e`** | 开箱即用 `MIVFP4e` `.miv` v2.1（`15.236 GiB`，`~4.52 bpw`，无损保留 BF16 VLM 视觉头 `0.858 GiB` 于 `ModelComponent::vision`，纯文本模式 `0 B` UMA 额外开销，含嵌入式 MTP 与 SpinQuant $R_1$ 旋转基）；由上游 BF16 经 `encoder/m5_mivfp4_quantize.py` / `MIV.app` 五级离线量化生成 | [huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e) *（上游底座：[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)）* | KVMem / ActKV-Lite：已单独实测（M5 Ultra 64K / 128K / 512K / 1M + 多会话 NVMe 归档恢复，含 AR / MTP / DFlash2，全量 NIAH 100%）；分段 Dynamic YaRN：已实测（≤256K 1.0× 无损 / 512K 2.0× / 1M 4.0×，含 DFlash2 重锚定与解耦 MTP，36/36 NIAH） |
| **`scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2`** | 开箱即用 `BF16`（`direct_bf16_v1`，`3.585 GiB`）DFlash2 草稿 `.miv`，已完成 SpinQuant $R_1$ 正交同步吸收，专配 `scoltzero/Qwen3.8-27B-MIVFP4e` | [huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2) *（上游底座：[z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)）* | KVMem / ActKV-Lite：已单独实测（M5 Ultra 搭配 `Qwen3.8-27B-MIVFP4e` 实测 64K / 128K / 512K / 1M，草稿 2048 滑窗环形 KV 与主模型页池完全隔离）；分段 Dynamic YaRN：已实测（512K 2.0× / 1M 4.0× 实测 >256K 滑窗局部重锚定，1M Turn 2 达 160.6–171.3 tok/s，36/36 NIAH） |
| **`scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-Q8`** | 开箱即用 `Q8`（`oq_affine_q8_g64_bf16_v1`，`2.074 GiB`，较 BF16 `-42.1%`，`8.5 bpw`，`45.43 dB` SQNR）DFlash2 草稿 `.miv`，已完成 SpinQuant $R_1$ 同步，专配 `scoltzero/Qwen3.8-27B-MIVFP4e` | [huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-Q8](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-Q8) *（上游底座：[z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)）* | KVMem / ActKV-Lite：已单独实测（M5 Ultra 96K `kvmem_actkv` 3/3 NIAH，119.4 tok/s，19.87 GiB UMA；3 题贪心 116.38 tok/s `+4.9%` vs BF16，`-1.70 GiB` UMA，3/3 0-ULP 校验一致）；分段 Dynamic YaRN：已实测（M5 Ultra 96K 4.0× 动态分档 3/3 NIAH；512K/1M 未单独实测） |
| **`scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4`** | 开箱即用 `MIVFP4`（`mivfp4_gauss_g64_s16_v1`，`1.268 GiB`，较 BF16 `-64.6%`，`4.5 bpw`，`21.69 dB` SQNR，AWQ + 局部 `FWHT-64` + SpinQuant $R_1$）DFlash2 草稿 `.miv`，专配 `scoltzero/Qwen3.8-27B-MIVFP4e` | [huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4) *（上游底座：[z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)）* | KVMem / ActKV-Lite：已单独实测（M5 Ultra 96K `kvmem_actkv` 3/3 NIAH，127.1 tok/s `+6.4%` vs Q8，18.97 GiB UMA；3 题贪心 119.71 tok/s `+7.9%` vs BF16，`-2.61 GiB` UMA，3/3 0-ULP 校验一致）；分段 Dynamic YaRN：已实测（M5 Ultra 96K 4.0× 动态分档 3/3 NIAH；512K/1M 未单独实测） |
| **`scoltzero/Qwen3.6-35B-A3B-MIVFP4e`** | 开箱即用 Hybrid MoE（`256×8` + 共享专家）`MIVFP4e` `.miv` v2.1（`19.514 GiB`，`4.52 bpw`，`22.01 dB` SQNR，无损保留 BF16 VLM 视觉头 `0.832 GiB` 于 `ModelComponent::vision`，纯文本模式 `0 B` UMA 额外开销，含嵌入式 MTP 与 SpinQuant $R_1$ 旋转基）；由上游 BF16 经 `encoder/m5_mivfp4_quantize.py` / `MIV.app` 五级离线量化生成 | [huggingface.co/scoltzero/Qwen3.6-35B-A3B-MIVFP4e](https://huggingface.co/scoltzero/Qwen3.6-35B-A3B-MIVFP4e) *（上游底座：[Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)）* | KVMem / ActKV-Lite：未单独实测；分段 Dynamic YaRN：未单独实测*（已于 M5 Ultra 实测：`1,086` 个对象通过 `omlx_m5_inspect_artifact --verify-payload` 校验，`ninfer-metal-serve` 原生 MTP 实测 **`208.88 tok/s`**）* |
| **`z-lab/Qwen3.8-27B-DFlash2`** | 上游未旋转 BF16 DFlash2 草稿权重经 `packer/m5_artifact.py convert` 重排转 `.miv`（`direct_bf16_v1`），适配非 SpinQuant 目标模型（`oQ4e` / `MXFP4`） | [huggingface.co/z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) | KVMem / ActKV-Lite：未旋转版未单独实测*（其 $R_1$ 同步衍生版 `scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2*` 已于上表单独实测）*；分段 Dynamic YaRN：未旋转版未单独实测*（已于 M5 Ultra 实测搭配 `oQ4e`/`MXFP4` 的 1K–64K 与 B=1/4 0-ULP 投机解码）* |
| **`Jundot/Qwen3.8-27B-oQ4e-mtp`** | `oQ4e` 混合精度（`q4`/`q5`/`q8`、`g64` + 嵌入式 MTP）权重重排转 `.miv` v2（`packer/m5_artifact.py convert --nax-pretile`，`oq_nax_lane_g64_v2`） | [huggingface.co/Jundot/Qwen3.8-27B-oQ4e-mtp](https://huggingface.co/Jundot/Qwen3.8-27B-oQ4e-mtp) | KVMem / ActKV-Lite：未单独实测；分段 Dynamic YaRN：未单独实测（已于 M5 Ultra 实测 1K–256K 预填 106.7 s、64K 解码、B=1/4 AR/MTP/DFlash2 0-ULP） |
| **`mlx-community/Qwen3.8-27B-mxfp4`** | 原生 MLX `MXFP4`（`E2M1 × UE8M0`、`g32`）权重重排转 `.miv` v2（`packer/m5_artifact.py convert --nax-pretile`），亦支持 `transcode-mivfp4` 秒级无损转码 | [huggingface.co/mlx-community/Qwen3.8-27B-mxfp4](https://huggingface.co/mlx-community/Qwen3.8-27B-mxfp4) | KVMem / ActKV-Lite：未单独实测；分段 Dynamic YaRN：未单独实测（已于 M5 Ultra 实测 1K–256K 预填 110.5 s、64K 解码、B=1/4 AR/DFlash2 0-ULP） |
| **`RedHatAI/Qwen3.8-27B-MXFP4`** | `compressed-tensors` `MXFP4`（含 `model_mtp.safetensors`）权重重排转 `.miv` v2（`packer/m5_artifact.py convert --nax-pretile`） | [huggingface.co/RedHatAI/Qwen3.8-27B-MXFP4](https://huggingface.co/RedHatAI/Qwen3.8-27B-MXFP4) | KVMem / ActKV-Lite：未单独实测；分段 Dynamic YaRN：未单独实测（已完成 `.miv` 打包重排与 B0–B3 数值物化/前向校验） |
| **`nvidia/Qwen3.8-27B-NVFP4`**（`→ MIVFP4e`） | 混合 `NVFP4 + FP8` 权重通过 `packer/m5_artifact.py transcode-mivfp4` / `encoder/` 或 `MIV.app` 量化工具本地高保真转码为 `MIVFP4e` `.miv` v2.1（`17.7 GiB`，`34.63 dB` SQNR，FP8 层自动提升为 `q8_lane_v2`） | [huggingface.co/nvidia/Qwen3.8-27B-NVFP4](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) *（上游 `NVFP4+FP8`，本地转码为 `MIVFP4e`）* | KVMem / ActKV-Lite：未单独实测；分段 Dynamic YaRN：未单独实测（已于 M5 Ultra 实测 1K–256K 预填 113.3 s、B=1/4 AR/MTP/DFlash2 0-ULP） |
| **`mlx-community/Qwen3.8-27B-4bit`** | MLX 统一 4-bit Affine（`g64`）权重重排转 `.miv` v2（`packer/m5_artifact.py convert --nax-pretile`） | [huggingface.co/mlx-community/Qwen3.8-27B-4bit](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) | KVMem / ActKV-Lite：未单独实测；分段 Dynamic YaRN：未单独实测（统一 4-bit 对照权重，已完成打包与格式兼容校验） |
| **`Jundot/Qwen3.6-35B-A3B-oQ4e-mtp`** | Hybrid MoE（`256×8` + 共享专家）`oQ4e` + 嵌入式 MTP 权重重排转 `.miv` v2（`packer/m5_artifact.py convert --nax-pretile`） | [huggingface.co/Jundot/Qwen3.6-35B-A3B-oQ4e-mtp](https://huggingface.co/Jundot/Qwen3.6-35B-A3B-oQ4e-mtp) | KVMem / ActKV-Lite：未单独实测；分段 Dynamic YaRN：未单独实测（已完成 `.miv` MoE 打包与 M5 Ultra 推理验证） |
| **`OsaurusAI/Qwen3.6-35B-A3B-mxfp4`** | Hybrid MoE（`256×8` 专家）原生 `MXFP4` + `affine8` 门控权重重排转 `.miv` v2（`packer/m5_artifact.py convert --nax-pretile`） | [huggingface.co/OsaurusAI/Qwen3.6-35B-A3B-mxfp4](https://huggingface.co/OsaurusAI/Qwen3.6-35B-A3B-mxfp4) | KVMem / ActKV-Lite：未单独实测；分段 Dynamic YaRN：未单独实测（已于 M5 Ultra 实测 AR 216.44 tok/s、B=8 846.29 tok/s） |
| **`Qwen/Qwen3.6-27B`** | 原版 BF16 底座（可经 `encoder/` 本地量化为 `MIVFP4e` 或经 `packer/` 重排；早期 B0–B3 验证基于现已下线的社区 `oQ4e`/`MXFP4` 衍生权重） | [huggingface.co/Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | KVMem / ActKV-Lite：未单独实测；分段 Dynamic YaRN：未单独实测（历史完成 B0–B3 稠密混合架构 `.miv` 打包与物化校验） |
| **`mlx-community/Qwen3.5-0.8B-MLX-4bit`** | MLX 4-bit Affine（`g64`，24L = 18 GDN + 6 Full-Attn）权重重排转 `.miv` v2（`packer/m5_artifact.py convert --nax-pretile`） | [huggingface.co/mlx-community/Qwen3.5-0.8B-MLX-4bit](https://huggingface.co/mlx-community/Qwen3.5-0.8B-MLX-4bit) | KVMem / ActKV-Lite：已单独实测（M4 16 GiB 64K / 128K `actkv_lite` & `kvmem_actkv` + 多会话 NVMe 48.9× 首字提速 + 524K 78.8× 解耦流式，3/3 NIAH）；分段 Dynamic YaRN：已实测（M4 16 GiB 524K 4.0× 动态分档，3/3 NIAH） |
| **`mlx-community/Qwen3.5-4B-MLX-4bit`** | MLX 4-bit Affine（`g64`）权重重排转 `.miv` v2（`packer/m5_artifact.py convert --nax-pretile`） | [huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit) | KVMem / ActKV-Lite：未单独实测；分段 Dynamic YaRN：未单独实测（已完成本地 M4 全模型 `.miv` 重排与前向正确性验证） |

> *适配器覆盖补充*：除上述真实模型权重外，`PureFullAttentionAdapter`（`full_attention`）与 `MlaLatentAdapter`（`mla_latent`）均已在 GPU 运行时测试集（`omlx_m5_kv_arch_adapter`、`omlx_m5_kv_accel_runtime`、`omlx_m5_deepseek_mla`）通过验证；任意通过 `packer/m5_artifact.py inspect-source` 校验的模型均可由通用 `miv/` 核心原生运行。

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

# 将 BF16 / FP16 / FP8 编码量化为 mivfp4e（可同步转换伴随 DFlash2 草稿模型）
python3 encoder/m5_mivfp4_quantize.py \
  --source /path/to/bf16-or-fp8 \
  --output-dir /path/to/out-mivfp4e \
  --tier mivfp4e \
  --dflash2-dir /path/to/raw-dflash2 \
  --dflash2-quant q8   # 可选 bf16 | q8 | mivfp4
```

> [!IMPORTANT]
> **MIVFP4e 选择 DFlash2 草稿模型必读：SpinQuant `R₁` 配对说明**
>
> **开启 SpinQuant 后（`MIVFP4e` / `MIVFP4` 闭环校准默认开启），DFlash2 草稿必须使用这份主模型量化时实际生成的旋转矩阵 `R₁`。主模型和草稿可以分开制作，顺序上的要求是先有主模型的 `R₁`，再用它转换草稿。** 无论草稿选择 **BF16**、**Q8** 还是 **MIVFP4**，都必须遵循这条规则：
>
> 1. **主模型和草稿一起量化（最省心）**：在 `MIV.app` 量化页开启闭环校准后，于 **「伴随 DFlash2 草稿模型」** 处选择对应的原始草稿目录（或在命令行传 `--dflash2-dir`），编码器会把主模型刚算出的同一份 `R₁` 直接用于草稿，无需手工配对。
> 2. **主模型已经量好，后来才补草稿**：保留主模型目录里的 `miv_rotation_basis.safetensors` 文件；转换**原始 DFlash2 权重**时，只需传入 `--rotation-basis <主模型目录>` 即可，不需要重跑主模型：
>    ```bash
>    python3 encoder/m5_mivfp4_quantize.py \
>      --source /path/to/raw-dflash2 \
>      --output-dir /path/to/out-dflash2-q8 \
>      --dflash2-quant q8 \
>      --rotation-basis /path/to/out-mivfp4e
>    ```
>    *（`--dflash2-quant` 可按需填 `bf16`、`q8` 或 `mivfp4`；`--rotation-basis` 既可传主模型目录，也可直接传 `miv_rotation_basis.safetensors` 文件路径。）*
> 3. **先在 App 里单独打包了草稿**：App 里的独立草稿打包入口（面向 `oQ4e` / `MXFP4` 等未旋转主模型）**默认跳过 `R₁`**。后来再量化主模型时，此前已经打包好的草稿**不会自动更新**。如果要配这份开启 SpinQuant 的主模型，需要从**原始草稿权重**出发，按上面第 2 条用该主模型的 `R₁` 重新转换。
>
> **下载第三方成品时的提醒**：**底模名称相同、量化档位相同、能够成功加载，都不足以证明旋转矩阵 `R₁` 匹配。** 当前加载器在加载草稿时还没有核对主模型与草稿之间的 `R₁` 指纹。如果两者是一起量化的，可以将手里草稿 `model.miv` 的 SHA-256（`shasum -a 256 model.miv`）与主模型目录中转换报告 `model.miv.conversion.json` 里的 `companion_dflash2.artifact_sha256` 进行对照确认。
>
> **关于 Heretic**：直接修改已有 `MIVFP4e` 包会保留原 `R₁`，原配草稿可以直接沿用；如果是从 BF16 经 Heretic 处理后再重新量化出新的 `MIVFP4e`，则应以新主模型目录里的 `miv_rotation_basis.safetensors` 为准来重新转换草稿。

### 3. 启动 `serve/` 或 `MIV.app`

```bash
# 一键启动独立 C++ OpenAI 服务（默认端口 8080，自动加载 serve/config/ninfer-metal.toml）
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# 1M 超长上下文：Dynamic YaRN + ActKV-Lite + KVMem NVMe 两级冷召回
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B-MIVFP4e \
  --max-context 1048576 --kv-dtype affine4_g128 \
  --kv-accel-mode kvmem_actkv --actkv-budget-tokens 16384 --actkv-reserve-tokens 2048 \
  --kvmem-disk-gb 32 --kvmem-recall-top-pages 16 --rope-scaling-mode dynamic_yarn

# 构建并打开独立 SwiftUI MIV.app 桌面应用（内置单模型「KV 加速」256K/512K/1M 快捷预设）
./miv-app/build-app.sh
open dist/MIV.app
```

---

## 深入阅读

| 文档 | 内容 |
|---|---|
| **[KV 加速与 `512K / 1M` 基准报告](../../benchmarks/kv_accel_512k_1m_benchmarks.md)** | M5 Ultra（`Qwen3.8-27B-MIVFP4e` 64K / 128K / 512K / 1M + 多会话 NVMe）与 16 GiB M4（`Qwen3.5-0.8B` 524K `78.8×` 解耦流式）完整实测表、Apple10 `<= 16 KiB` SRAM / `0 B` 溢出审计与架构适配器矩阵 |
| **[快速入门与配置](getting-started.md)** | 环境要求、零 MLX CMake 编译（`miv/` + `serve/`）、`packer/` 打包检测与 `encoder/` 量化、`MIV.app` 构建与 KV 加速预设、完整 15 项 `kv_accel_*` / `rope_scaling_*` TOML/CLI/环境变量对照表、`/v1/models`·`/health`·`/metrics` 遥测以及底层 CLI/守护进程用法 |
| **[架构与多模型共存](architecture.md)** | 独立 `miv/` + `serve/` + `miv-app/` 架构、UMA 两级 `ActKV-Lite` + `KVMem` 与解耦流式预填、分段 `Dynamic YaRN` 与 48-bit `2π` RoPE、三态 Metal 4 NAX + Dual-ANE 2.0 核心及 Provider SPI v2 |
| **[微内核工坊](microkernel-foundry.md)** | 面向开发者与编程 Agent 的 M5+ 新模型家族微内核征集指南（DeepSeek MLA、Gemma、GLM、MiniMax）及 Silicon-Squeeze Skill |
| **[发布说明（`miv-v0.05`）](miv-v0.05-changelog.md)** | Phase 3.1 `1K–256K` 预填图表与验收矩阵（256K 提速 `3.26×`、`150–167 TF`）、`mivfp4`/`mivfp4e` 与 Dual-ANE 2.0、`MIV.app`、零溢出与 `otool -L` 审计，附 [`miv-v0.02`](miv-v0.02-changelog.md) 与 [`miv-v0.01`](miv-v0.01-changelog.md) 基线 |
| **[历史 `oMLX-extend` 可视化指南](omlx-extend-guide.md)** | 已归档 `oMLX-extend` 宿主层的 5 步历史界面说明 |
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
- **`ActKV-Lite` / `KVMem` / `Quest` 与 `YaRN`（`Dynamic YaRN`）** — 动作感知 LRFU 页级淘汰、UMA `<->` NVMe 两级冷归档与逐维 `int8` NEON SDOT 包围盒语义召回，以及 NTK-by-parts 分段 RoPE 扩展，共同支撑 `miv` 的 `512K / 1M` 超长上下文栈。
- **Multi-Token Prediction (`MTP`)** 与 **位置耦合投机校验（`position_coupled_v1`）** — 嵌入式多步草稿头结合零 CPU 回读 GPU 校验，以及 `<think>` 感知的跨轮滚动 UMA 前缀复用。
- **[`LoRA`](https://arxiv.org/abs/2106.09685)**（HF PEFT 与 `mlx-lm`）— 双模推理适配：加载期 UMA NAX 瓦片融合（`merge`）与运行期低秩 `BF16` 热切换（`bypass`）。

### Prefill 预填与软硬协同量化技术
- **OCP Microscaling (`MXFP4`)** 与 **NVIDIA `NVFP4`** — 4-bit `E2M1` 微缩放权重标准，在 Apple10 NAX 上原生加速并支持无损转码至 `mivfp4_e2m1`。
- **[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)** 与 **[`QuIP#` / 快速沃尔什-阿达玛变换（`FWHT`）](https://github.com/Cornell-RelaxML/quip-sharp)** — 离线 Cayley-SGD 正交旋转（$R_1 / R_2$）与寄存器级 `FWHT-64` 去相关变换，彻底抑制激活离群值以支撑 `INT8×INT8` `W4A8` 高保真预填。
- **[`AWQ`](https://github.com/mit-han-lab/llm-awq)** 与 **[`DuQuant`](https://github.com/Hsu1023/DuQuant)** — 激活感知通道平滑思想，离线迁移至耦合投影与归一化权重（零运行时开销）。
- **[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** 与 **`MACaQ`** — 旋转域 Hessian 误差补偿与模拟 `INT8` 激活的离散坐标闭环微调，构成 `encoder/` `mivfp4`/`mivfp4e` 核心管线。
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**、**[`SageAttention2`（`Sage2`）](https://github.com/thu-ml/SageAttention)**、**[`MInference`](https://github.com/microsoft/MInference)** 与 **[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** — 分块 NAX 分页预填注意力、`INT8` QK + `FP16` PV 量化、垂直斜线动态块稀疏（256K 预填提速 `3.26×` 且保持 `100%` NIAH）以及非前缀 RAG 选区重算。
- **[`Gated DeltaNet`（`GDN`）](https://arxiv.org/abs/2412.06464)** 与 **[`Flash Linear Attention`（`FLA`）](https://github.com/fla-org/flash-linear-attention)** — 分块 WY 形式线性注意力 NAX 预填核（`gdn_chunk_nax`）与单命令缓冲区 GPU UMA 状态续算。
