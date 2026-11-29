[English](../../microkernel-foundry.md) | **简体中文** | [繁體中文](../zh-TW/microkernel-foundry.md) | [日本語](../ja/microkernel-foundry.md) | [한국어](../ko/microkernel-foundry.md) | [Español](../es/microkernel-foundry.md) | [Français](../fr/microkernel-foundry.md) | [Deutsch](../de/microkernel-foundry.md)

# 微内核工坊（Microkernel Foundry）

`ninfer-metal`（`miv/`）已在 Apple M5+ 芯片上原生支持 **Qwen3.5 / Qwen3.6 / Qwen3.8 混合架构（3:1 GDN + GQA）** 以及 **通用纯注意力 GQA + SwiGLU Dense / MoE** 家族（Qwen2.5/Qwen3、Llama 3/3.1/3.2/3.3、Mistral/Mixtral）。**微内核工坊**向社区开发者与编程 Agent 开放同一套 Metal 4 NAX 底座、`packer/`/`encoder/` 工具链、`serve/` 前端、硬件标定工具与四层零溢出认证流水线，用于快速接入具备专属算子的新模型家族。

当前重点征集家族包括 **DeepSeek（MLA）**、**Gemma（GeGLU + Softcap）**、**GLM**、**MiniMax**，以及社区量化衍生权重（如 [`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)）。

---

## 两种贡献路径

### 路径 A：主线 PR → 贡献者署名（推荐）

在共享运行时 **`libomlx_m5_core_runtime`** 之上，将新架构微内核直接合入 `miv/`。

**共享底座已提供（`miv/` + `serve/` + `packer/` + `encoder/`）：**
- Metal 4 执行运行时（`MetalContext`、`MTL4CommandQueue`、双缓冲 `ar_pipe_[2]`、`< 2 GiB` Compute ICB、`read_write` 屏障反射、`Dual-ANE 2.0` 协同引擎）。
- 共享分页 KV 与前缀内存管理（`KvPagePool`、`SharedKvArenaPool`、CoW 引用计数、`SharedPrefixCache`、`<think>` 锚点、`UmaCheckpointPool`、`CacheBlend`）。
- 三态 NAX 与解码原语（`mivfp4_nax`、`mxfp4_nax`、`affine_nax`、`bf16_nax`、`moe_nax`、Zero-LUT/Zero-DRAM `w4a8_nax`、合并 `SIMD QMV`、`Split-KV` / `Flash-NAX`、`Sage2 + MInference`、`gdn_chunk_nax`、双模 `LoRA`）。
- `.miv` v2/v2.1 容器加载器、双层检测与打包器（[`packer/m5_artifact.py`](../../../packer/README.md)）、五级 `mivfp4`/`mivfp4e` 编码器（[`encoder/m5_mivfp4_quantize.py`](../../../encoder/README.md)）、`24 MHz` 硬件计数器、独立 OpenAI 服务（[`serve/`](../../../serve/README.md)）、独立桌面端 [`miv-app/`](../../../miv-app/README.md) 以及 SPI v2 守护进程（`mseries_backendd`）。

**你的 PR 补充内容：** 目标架构计算图与配置解析、`packer/m5_artifact.py` 权重重排规则，以及在冷 DRAM 微探针上较通用原语净增益 **`>= +10%–12%`** 的专属内核（如 MLA 潜空间压缩/解压、GeGLU、Softcap 或自定义 MoE 路由）。合入后自动同步生效于 `serve/`、`MIV.app` 与 `oMLX-extend`，并在[支持清单](README.md)中标注贡献者署名。

### 路径 B：并行 Sidecar → PR 或 Issue → 原项目仓库署名

对于实验性架构、自定义量化布局或独立发版节奏，可打包独立 Sidecar SPI v2 至：

```text
~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/
```

通过原子 `current` 软链暴露，并在 `provider.json` 声明 `supported_topologies`、`supported_model_types`、`artifact_extensions` 与 `converter` 入口。就绪后提交 PR 或 Issue 登记至 [`omlx-extend/registry/microkernels.json`](../../../omlx-extend/registry/microkernels.json)（`sync_microkernels.sh`），`oMLX-extend` 与 `serve/ninfer-metal-serve --providers-dir` 均可与 `miv` 并行托管。

**开源许可：** **路径 A** 主线 PR 按 **[GPL-3.0](../../../LICENSE)** 分发（接受 GPL-3.0、Apache-2.0 或 MIT 代码）；**路径 B** 并行 Sidecar 通过 `AF_UNIX` SPI v2 通信，可使用任意许可证。

---

## 模型家族清单

| 架构家族 | 代表模型 | 状态 | 推荐路径 |
|---|---|---|---|
| **Qwen 混合架构（3:1 GDN + GQA）** | Qwen3.5 / 3.6 / 3.8 Dense（`0.8B–27B`）与 MoE（`35B-A3B`、`122B-A10B`）+ `DFlash2` / `MTP` | **已发布（`miv/`）** | 路径 A（主线） |
| **通用纯注意力 GQA + SwiGLU（Dense & MoE）** | Qwen2.5 / Qwen3、Llama 3/3.1/3.2/3.3、Mistral / Mixtral（`head_dim` 64/128/256，可选 QK-norm 与输出门控，`2..256` 专家） | **已发布（`miv/`，由 `packer/ inspect-source` 自动校验）** | 路径 A（主线） |
| **多头潜在注意力（MLA）** | DeepSeek V3 / R1 / V3.2 系列 | 开放 PR | 路径 A / 路径 B |
| **GeGLU / Softcap / 滑窗注意力** | Gemma 2 / 3 / 4 系列 | 开放 PR | 路径 A |
| **自定义 MoE / 混合架构** | GLM-4/5、MiniMax、Mamba-2、`heretic-mlx` 社区衍生权重 | 开放 PR | 路径 A / 路径 B |

---

## 四步编写与认证流程

1. **标定目标 Mac（`Stage B: H0 + H1`）**：通过 `omlx_m5_probe` / `H0` 硬件 DMA 扫描与 `H1` 算子扫描实测 $B_{\text{DRAM}}$、$C_{\text{SLC}}$、$P_{\text{NAX}}$ 与 $I_{\text{ridge}}$。
2. **先写冷 DRAM 微探针（`~50–100` 行）**：工作集 `>= 3–4 × C_SLC`、`>= 30` 次中位数对比基线，仅保留净收益 **`>= +10%–12%`** 的内核。
3. **子层剖析与 Apple10 四层零溢出审计**：用 `omlx_m5_hw_counter_probe` 定位子层占比，执行 `python3 scripts/verify_apple10_sram_spills.py --all`（全局 TG SRAM `<= 16 KiB`、W4A8 `<= 10 KiB`、**`0 B` AGX 寄存器溢出**、`MTL_SHADER_VALIDATION=1` 通过）。
4. **提交 5 文件机读证据包**：随 PR 附上 `certification-evidence/<core-id>-<version>-<sku>/`（`h0-capability.json`、`h1-calibration-<sku>.json`、`dim-a-f-bench.json`、`parity-report.json`、`otool-audit.txt`）。

---

## 贡献者与 Agent 必读文档

- **[Silicon-Squeeze 核心编写 Skill](../../dim-guides/qwen-mxfp4-oq4e-silicon-squeeze-skill.md)** — Apple M5+（`MTLGPUFamilyApple10+`）裸硅调优完整方法论。
- **[核心认证标准](../../standards/core-certification-standard.md)** — Gate 1–4 门槛、Provider SPI v2 契约与 Roofline 验收标准。
- **[Apple M5 系列优化手册](../../silicon-guides/m5-series-optimization-playbook.md)** — `32 KiB` 线程组驻留率推导、UMA 准入公式与 Base / Pro / Max / Ultra 扩展规律。
