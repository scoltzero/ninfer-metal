[English](../../microkernel-foundry.md) | [简体中文](../zh-CN/microkernel-foundry.md) | **繁體中文** | [日本語](../ja/microkernel-foundry.md) | [한국어](../ko/microkernel-foundry.md) | [Español](../es/microkernel-foundry.md) | [Français](../fr/microkernel-foundry.md) | [Deutsch](../de/microkernel-foundry.md)

# 微核心工坊（Microkernel Foundry）

`ninfer-metal`（`miv/`）已在 Apple M5+ 晶片上原生支援 **Qwen3.5 / Qwen3.6 / Qwen3.8 混合架構（3:1 GDN + GQA）** 以及 **通用純注意力 GQA + SwiGLU Dense / MoE** 家族（Qwen2.5/Qwen3、Llama 3/3.1/3.2/3.3、Mistral/Mixtral）。**微核心工坊**向社群開發者與程式開發 Agent 開放同一套 Metal 4 NAX 基底、`packer/`/`encoder/` 工具鏈、`serve/` 前端、硬體校準工具與四層零溢位認證管線，用於快速接入具備專屬算子的新模型家族。

目前重點徵集家族包含 **DeepSeek（MLA）**、**Gemma（GeGLU + Softcap）**、**GLM**、**MiniMax**，以及社群量化衍生權重（如 [`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)）。

---

## 兩種貢獻路徑

### 路徑 A：主線 PR → 貢獻者署名（推薦）

在共享執行期 **`libomlx_m5_core_runtime`** 之上，將新架構微核心直接併入 `miv/`。

**共享基底已提供（`miv/` + `serve/` + `packer/` + `encoder/`）：**
- Metal 4 執行期（`MetalContext`、`MTL4CommandQueue`、雙緩衝 `ar_pipe_[2]`、`< 2 GiB` Compute ICB、`read_write` 屏障反射、`Dual-ANE 2.0` 協同引擎）。
- 共享分頁 KV 與前綴記憶體管理（`KvPagePool`、`SharedKvArenaPool`、CoW 參考計數、`SharedPrefixCache`、`<think>` 錨點、`UmaCheckpointPool`、`CacheBlend`）。
- 三態 NAX 與解碼原語（`mivfp4_nax`、`mxfp4_nax`、`affine_nax`、`bf16_nax`、`moe_nax`、Zero-LUT/Zero-DRAM `w4a8_nax`、合併 `SIMD QMV`、`Split-KV` / `Flash-NAX`、`Sage2 + MInference`、`gdn_chunk_nax`、雙模 `LoRA`）。
- `.miv` v2/v2.1 容器載入器、雙層檢測與打包器（[`packer/m5_artifact.py`](../../../packer/README.md)）、五級 `mivfp4`/`mivfp4e` 編碼器（[`encoder/m5_mivfp4_quantize.py`](../../../encoder/README.md)）、`24 MHz` 硬體計數器、獨立 OpenAI 伺服器（[`serve/`](../../../serve/README.md)）、獨立桌面端 [`miv-app/`](../../../miv-app/README.md) 以及 SPI v2 常駐程式（`mseries_backendd`）。

**你的 PR 補充內容：** 目標架構計算圖與組態解析、`packer/m5_artifact.py` 權重重排規則，以及在冷 DRAM 微探針上較通用原語淨增益 **`>= +10%–12%`** 的專屬核心（如 MLA 潛空間壓縮／解壓、GeGLU、Softcap 或自訂 MoE 路由）。併入後自動同步生效於 `serve/`、`MIV.app` 與 `oMLX-extend`，並於[支援清單](README.md)中標註貢獻者署名。

### 路徑 B：平行 Sidecar → PR 或 Issue → 原始專案儲存庫署名

對於實驗性架構、自訂量化排布或獨立發版節奏，可打包獨立 Sidecar SPI v2 至：

```text
~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/
```

透過原子 `current` 符號連結暴露，並在 `provider.json` 宣告 `supported_topologies`、`supported_model_types`、`artifact_extensions` 與 `converter` 入口。就緒後提交 PR 或 Issue 登錄至 [`omlx-extend/registry/microkernels.json`](../../../omlx-extend/registry/microkernels.json)（`sync_microkernels.sh`），`oMLX-extend` 與 `serve/ninfer-metal-serve --providers-dir` 皆可與 `miv` 平行託管。

**開源授權：** **路徑 A** 主線 PR 依 **[GPL-3.0](../../../LICENSE)** 散佈（接受 GPL-3.0、Apache-2.0 或 MIT 程式碼）；**路徑 B** 平行 Sidecar 透過 `AF_UNIX` SPI v2 通訊，可使用任意授權條款。

---

## 模型家族清單

| 架構家族 | 代表模型 | 狀態 | 建議路徑 |
|---|---|---|---|
| **Qwen 混合架構（3:1 GDN + GQA）** | Qwen3.5 / 3.6 / 3.8 Dense（`0.8B–27B`）與 MoE（`35B-A3B`、`122B-A10B`）+ `DFlash2` / `MTP` | **已發行（`miv/`）** | 路徑 A（主線） |
| **通用純注意力 GQA + SwiGLU（Dense & MoE）** | Qwen2.5 / Qwen3、Llama 3/3.1/3.2/3.3、Mistral / Mixtral（`head_dim` 64/128/256，選用 QK-norm 與輸出閘控，`2..256` 專家） | **已發行（`miv/`，由 `packer/ inspect-source` 自動校驗）** | 路徑 A（主線） |
| **多頭潛在注意力（MLA）** | DeepSeek V3 / R1 / V3.2 系列 | 開放 PR | 路徑 A / 路徑 B |
| **GeGLU / Softcap / 滑窗注意力** | Gemma 2 / 3 / 4 系列 | 開放 PR | 路徑 A |
| **自訂 MoE / 混合架構** | GLM-4/5、MiniMax、Mamba-2、`heretic-mlx` 社群衍生權重 | 開放 PR | 路徑 A / 路徑 B |

---

## 四步開發與認證流程

1. **校準目標 Mac（`Stage B: H0 + H1`）**：透過 `omlx_m5_probe` / `H0` 硬體 DMA 掃描與 `H1` 算子掃描實測 $B_{\text{DRAM}}$、$C_{\text{SLC}}$、$P_{\text{NAX}}$ 與 $I_{\text{ridge}}$。
2. **先寫冷 DRAM 微探針（`~50–100` 行）**：工作集 `>= 3–4 × C_SLC`、`>= 30` 次中位數對標基線，僅保留淨增益 **`>= +10%–12%`** 的核心。
3. **子層剖析與 Apple10 四層零溢位稽核**：使用 `omlx_m5_hw_counter_probe` 定位子層佔比，執行 `python3 scripts/verify_apple10_sram_spills.py --all`（全域 TG SRAM `<= 16 KiB`、W4A8 `<= 10 KiB`、**`0 B` AGX 暫存器溢位**、`MTL_SHADER_VALIDATION=1` 通過）。
4. **提交 5 檔案機器可讀證據包**：隨 PR 附上 `certification-evidence/<core-id>-<version>-<sku>/`（`h0-capability.json`、`h1-calibration-<sku>.json`、`dim-a-f-bench.json`、`parity-report.json`、`otool-audit.txt`）。

---

## 貢獻者與 Agent 必讀文件

- **[Silicon-Squeeze 核心開發 Skill](../../dim-guides/qwen-mxfp4-oq4e-silicon-squeeze-skill.md)** — Apple M5+（`MTLGPUFamilyApple10+`）裸晶片調校完整方法論。
- **[核心認證標準](../../standards/core-certification-standard.md)** — Gate 1–4 門檻、Provider SPI v2 契約與 Roofline 驗收標準。
- **[Apple M5 系列最佳化手冊](../../silicon-guides/m5-series-optimization-playbook.md)** — `32 KiB` 執行緒群組佔用率推導、UMA 准入公式與 Base / Pro / Max / Ultra 擴展規律。
