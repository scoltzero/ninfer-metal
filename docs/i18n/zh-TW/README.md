<p align="center"><img src="../../assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>專為 Apple M5 系列打造的純 Metal 4 / NAX 推論引擎，依模型架構量身訂製。</strong>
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

[English](../../../README.md) | [简体中文](../zh-CN/README.md) | **繁體中文** | [日本語](../ja/README.md) | [한국어](../ko/README.md) | [Español](../es/README.md) | [Français](../fr/README.md) | [Deutsch](../de/README.md)

</div>

---

**`ninfer-metal`**（核心代號 **`miv`**）是一款**僅支援 Apple10（`MTLGPUFamilyApple10+`，Apple M5 系列及更新裝置、`macOS 27+`）**的零 Python、零 MLX 本地端大型語言模型推論引擎，以純 C++20、Objective-C++ 與 **Metal 4 / NAX** 撰寫。M4 及更早的舊裝置（Apple9 以下）**僅可作為遠端用戶端使用**（透過 `MIV.app` External 模式或 HTTP 用戶端腳本），推論引擎於舊裝置啟動時會立即報錯退出。不同於把所有模型強行塞進單一通用算子路徑的做法，`miv` 將自研 **`MIVFP4e`** 權重編碼與按計算架構及幾何規格專屬設計的 Metal 4 微核心深度整合，將 Apple Silicon 推向其物理頻寬與算力天花板。

- **零依賴裸金屬核心（`miv/`）**：原生 Mach-O 執行檔與預編譯 Metal 4 `.metallib` 著色器僅連結 Apple 系統框架——執行期零 Python、零 MLX、零 Xcode、零 Homebrew 依賴。
- **依架構與幾何量身打造的微核心**：按計算架構與幾何物理隔離的 Metal 4 NAX、Compute ICB 與 Dual-ANE 微核心（`SIMD QMV`、`0-ULP` Verify、`INT8×INT8 W4A8`、`GDN`、`QSA`、`4-Stream HC`、`PLE`），全面維持所有 `.metallib` `0 B` AGX 暫存器溢出（register spill）。
- **自研 `MIVFP4e` 格式（`encoder/` + `packer/`）**：軟硬協同 5 階段離線量化（SpinQuant + AWQ + FWHT-64 + GPTQ + Simulated-A8 MACaQ），以單一 `1.0×` 常駐權重副本同時供應解碼、推測驗證與預填（prefill）。
- **內嵌 Rust SMG 閘道器（`serve/`）**：由 Shepherd Model Gateway（`smg`）驅動的生產級 OpenAI 與 Anthropic HTTP/SSE 伺服器，支援 9 大 Agent Harness 相容性（Claude Code、Codex 等）以及統一 L3 標準工具輪次 `PostDecode` 快取。
- **超長上下文與分層統一記憶體**：支援 `affine4_g128` KV、滾動式前綴快取、按需 SSD `mmap` PLE 卸載，以及最高延伸至 `1M` tokens 的 `ActKV-Lite + KVMem + Dynamic YaRN` 兩層 UMA/NVMe 上下文擴展。
- **獨立 macOS 桌面應用程式（`miv-app/`）**：原生 SwiftUI **`MIV.app`**，整合 `ninfer-metal-serve`、離線網頁控制台、一鍵 `MIVFP4e` 量化工作室、`256K/512K/1M` KV 預設檔與用戶端 Harness 設定產生器。

| 目錄 | 交付物 | 職責 |
|---|---|---|
| [`miv/`](../../../miv/) | **MIV 核心** | 純 C++20 / ObjC++ / Metal 4 NAX & Dual-ANE 執行期（`libomlx_m5_core_runtime.a`）、`.metallib` 微核心、`mseries_backendd`、`m5rt_runner` |
| [`serve/`](../../../serve/) | **獨立伺服器** | 內嵌 Rust `smg` 閘道器的 `ninfer-metal-serve`、9-Harness 相容、L3 工具輪次快取、`/metrics` 與 `start_ninfer_serve.sh` *（舊版 `cpp-httplib` 封存於 `serve/legacy/` 未連結）* |
| [`encoder/`](../../../encoder/) | **MIVFP4 / MIVFP4e / MIVT2.5e 編碼器** | 5 階段離線量化器與 `MXFP4`/`NVFP4` 轉碼器（`m5_mivfp4_quantize.py`）及 `DeepSeek-V4.1-Flash-1214` 本地端 Trellis 編碼器（`m5_mivt_quantize.py`） |
| [`packer/`](../../../packer/) | **打包器與相容性檢測器** | `< 5 ms` 雙層相容性檢測器（`inspect-source`）與單副本 `.miv` v2/v2.1 NAX 預先切塊器（`m5_artifact.py`） |
| [`miv-app/`](../../../miv-app/) | **MIV 桌面應用** | 專為 macOS 打造的獨立 SwiftUI **`MIV.app`** |

---

## 快速開始

### 1. 啟動 `MIV.app`（最快上手）

```bash
./miv-app/build-app.sh
open dist/MIV.app
```

### 2. 從原始碼建置核心與伺服器（零 Python / 零 MLX）

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release -DOMLX_M5_BUILD_NAX_METALLIB=ON -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release
```

### 3. 量化為 `MIVFP4e` 並啟動服務

```bash
# 將 BF16 / FP16 / FP8 量化為 MIVFP4e（加上 --dflash2-dir /path/to/raw-dflash2 --dflash2-quant mivfp4 可配對草稿模型）
python3 encoder/m5_mivfp4_quantize.py --source /path/to/bf16-or-fp8 --output-dir /path/to/model-mivfp4e --tier mivfp4e

# 啟動獨立 OpenAI / Anthropic 伺服器（預設連接埠 8080，自動載入 serve/config/ninfer-metal.toml）
./serve/scripts/start_ninfer_serve.sh /path/to/model-mivfp4e
```

> **完整安裝與進階設定**：
> - **[快速入門與設定手冊](../../getting-started.md)** — 完整建置旗標、`packer/` 相容性檢查與格式路由、**`512K / 1M` `Dynamic YaRN + ActKV-Lite + KVMem` 開關**、`ninfer-metal.toml` 參考、Path B `--providers-dir` 與淨室 Mac 發行打包。
> - **[DFlash2 伴生草稿與 SpinQuant $R_1$ 配對規則](../../getting-started.md#24-dflash2-companion-quantization--spinquant-r_1-pairing-rule)** — BF16/Q8/MIVFP4 草稿的精確 $R_1$ 配對流程、SHA-256 驗證、Heretic 相容性與 Qwen4 DFlash2 說明。

---

## 支援模型

`ninfer-metal` 將最深度的晶片壓榨聚焦於五款旗艦模型，採用自研 **`MIVFP4e`** / **`MIVT2.5e`** 格式（`27B–180B` 模型採單副本 `4.5–4.7 bpw` 混合 Gauss-FP4 + 關鍵敏感層 Q8 保護 + `FWHT-64` + NAX 通道預先切塊；`763B` 模型於 256 GiB M5 Ultra 採 `~2.55 bpw` 混合 2.5/3-bit Trellis 量化）。

| 模型 | 架構與幾何規格 | 推薦格式 | 模型取得方式 | 備註與推薦並行數 |
|---|---|---|---|---|
| **Qwen3.8-27B** | 3:1 GDN + GQA Dense（`27B`, 64L = 48 GDN + 16 GQA, `H=5120`） | **`MIVFP4e`**<br>*（可選 `DFlash2-MIVFP4` 或內建 `MTP`）* | • **官方 HF 鏡像**：[`scoltzero/Qwen3.8-27B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e) *（+ [`DFlash2-MIVFP4`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4)）*<br>• **本地端編碼**：透過 `encoder/` 自 [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) 一鍵量化（+ 草稿來自 [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)） | **推薦並行：`B = 1–4`** *（256 GiB M5 Ultra；96 GiB 機型建議 `B = 1–2`）*。`15.24 GiB` 產物含無損 VLM 視覺塔（純文字模式 `0 B` 額外開銷）；通過 `512K / 1M` `Dynamic YaRN` + `ActKV-Lite` / `KVMem` 驗證。編碼前來源：基礎權重 [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) 與 DFlash2 BF16 [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)。 |
| **Muse-Glimmer-1.5-30B** | 3:1 SWA-2048 + Global NoPE Dense（`30.5B`, 52L = 39 SWA + 13 Global, `H=6656, hd=128, GQA=16`, Sandwich CenteredRMSNorm, ATEM） | **`MIVFP4e`**<br>*（推薦 `DFlash2-MIVFP4`，原生 `block_size=16`）* | • **官方 HF 鏡像**：[`scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e`](https://huggingface.co/scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e) *（+ [`DFlash2-MIVFP4`](https://huggingface.co/scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-MIVFP4)）*<br>• **本地端編碼**：透過 `encoder/` 自 [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) 量化（+ 官方草稿 [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)） | **推薦並行：`B = 1–4`（最高 `B = 8`）** *（256 GiB M5 Ultra；96 GiB 機型建議 `B = 1–2`）*。`18.99 GiB` 產物（含無損 VLM 視覺塔 `4.75 bpw` / 純文字主幹 `4.56 bpw`，`30.47 dB` SQNR；純文字版 `15.40 GiB`）；原生 `1M` 上下文（`32K–128K` Passkey `9/9`、`256K` `3/3`），預設開啟官方混合 KV（`39L SWA BF16 + 13L Global Affine4_g128`）、原生 `block_size=16` Tree16 與 `M=16` `B=4 × 4-node` 微樹（`Prefill 32K 2,501 tok/s`、`W3 459.9 ms p50`、`Conc B=4 8K 267.5–319.3 agg tok/s`）。僅支援 `reasoning_effort`（`low`/`medium`/`high`/`xhigh`，預設 `xhigh`），請勿傳入 Anthropic `thinking={"type":"disabled"}`。 |
| **Qwen3.8-Flash-Next** | GDN + QSA + 4-Stream HC + N-gram PLE MoE（`180B-A6.04B`, 48L = 36 GDN + 12 QSA, `512×10`, `H=2560, R=320`） | **`MIVFP4e`（`P3v2` 三檔解耦）**<br>*（推薦 `incoai` `DFlash2-Q8` / `MIVFP4`，或伴生 `mtp.miv`）* | • **官方 HF 鏡像**：*尚未發布（即將推出）*<br>• **本地端編碼（`P3v2`）**：透過 `encoder/m5_mivfp4_quantize.py` 將 BF16 編譯為三檔解耦 **`P3v2`**（`model.miv` `66.85 GiB` + `mtp.miv` `1.38 GiB` + `engram.miv` `q6` `41.72 GiB`，參數：`--tier mivfp4e --closed-loop --expert-closed-loop --target-bpw 4.5066 --hc-snr-fallback-db 18.5 --mtp-output-mode separate --ple-output-mode separate --ple-layout row_interleaved --ple-format q6 --resume`）<br>• **獨立匯出 `q6`/`q4` Engram**：無須重編 180B 主幹，直接從 BF16 透過 `--engram-only --ple-layout row_interleaved --ple-format {q6\|q4} --engram-output <path>` 匯出 `q6`（`41.72 GiB`）或緊湊 `q4`（`29.80 GiB`）列交錯 `engram*.miv` | **推薦並行：`B = 1–2`** *（256 GiB M5 Ultra；`B = 2` 具備專屬 `MAX_ROWS=8` Verify 與雙槽 packed PLE 暫存）*。解耦的 `q6`（`41.72 GiB`）或 `q4`（`29.80 GiB`）列交錯 PLE（`--engram-artifact` / `MIV.app` 選擇器）支援零降速 SSD `mmap` 卸載（`--ple-residency mmap` 或 `MIV.app` **SSD Offload**，節省 `41.8 / 29.9 GiB` UMA 且 `0 B` GPU PLE）；`DFlash2` 自動略過伴生 `mtp.miv`（減少 `15.72 GiB` 磁碟/UMA 解耦開銷）。 |
| **Qwen4-35B-A3B** | GDN + QSA + 4-Stream HC + N-gram PLE MoE（`35B-A3B`, 40L = 30 GDN + 10 QSA, `256×8`, `H=2048, R=256`） | **`MIVFP4e`（三檔解耦）**<br>*（依負載擇優：`B=1` Thinking 用 `Q8-v2`，程式 / 無思考 / `T=0` / `B≥2` 並行用 `Q8-v1`；或伴生 `mtp.miv`）* | • **官方 HF 鏡像***（建議直接下載 **`Q8 v1 / v2`**）*：<br>  - 主模型：[`scoltzero/Qwen4-35B-A3B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e)<br>  - 草稿 **`v1 Q8`**（`incoai` 源）：[`DFlash2-Q8-v1`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1) · BF16 源：[`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)<br>  - 草稿 **`v2 Q8`**（`ThinkDistill`）：[`DFlash2-Q8-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2) · BF16 母本：[`DFlash2-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2)<br>  - `incoai` 上游原版：[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)<br>• **本地編碼與 `q6`/`q4` Engram**：透過 `encoder/` 自 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) 量化；可透過 `--engram-only --ple-layout row_interleaved --ple-format {q6\|q4}` 獨立匯出 | **推薦並行：`B = 1–4`（最高 `B = 8`）** *（256 GiB M5 Ultra）*。Stage 6D 動態 KV Slab（單流 `41.1–47.2 GiB`、`B=4` 峰值 `52.04 GiB`）；`--ple-residency mmap` 可釋放 `16.8 / 12.0 GiB` UMA。**`v1 / v2` 優劣**：**`v2`** 用於 Thinking（`W2_SEEDED AL +4.4%`）；**`v1`** 用於程式 / 無思考 / `T=0` / `B≥2` 並行（`W1 AL +4.8%`、`W4 AL +37.3%`、`Conc B=4 +4.7%`）；`W3` 持平。 |
| **Qwen4-35B-A3B**<br>*（`heretic-mlx` Trial 33 破解版）* | GDN + QSA + 4-Stream HC + N-gram PLE MoE（`35B-A3B`, 40L = 30 GDN + 10 QSA, `256×8`, `H=2048, R=256`）· `heretic-mlx` ARA（`L19–28`，拒答率 `85→7/100`，KL `0.0526`） | **`MIVFP4e`（三檔解耦）**<br>*（共用 `DFlash2-Q8-v1 / v2` 或伴生 `mtp.miv`）* | • **官方 HF 鏡像**：[`scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33) *（三檔 `model.miv` + `mtp.miv` + `engram.miv` `q6` / `engram_q4.miv` `q4` + `reproduce/` ARA 增量）*<br>• **相容草稿**：[`DFlash2-Q8-v1`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1) / [`DFlash2-Q8-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2) *（共享 SpinQuant $R_1$ 基）*<br>• **匯出工具**：[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx) *（自 `Qwen4-35B-A3B-MIVFP4e` 原位 ARA 匯出）* | **推薦並行：`B = 1–4`（最高 `B = 8`）** *（256 GiB M5 Ultra）*。基於 `Qwen4-35B-A3B-MIVFP4e` 的 **`heretic-mlx` 解除審查版**（`selected_trial=33`，`Refusals 85/100 → 7/100`，`KL = 0.0526`），完整保留三檔解耦布局（`4.71 bpw`，`q6`/`q4` Engram + SSD `mmap` 卸載）、無損 VLM 視覺塔與 `DFlash2-Q8 v1/v2` 相容性。 |
| **DeepSeek-V4.1-Flash-1214** | MLA/CSA2 + 4-Stream Sinkhorn HC + 16M 詞表 Engram MoE（`763B`, 40L, `384×6 + 1 shared`, `H=5120, win=128, topk=512`，原生 `1M` 上下文，內建 3L `DSpark` MTP） | **`MIVT2.5e`（三檔解耦，256 GiB 檔）**<br>*（內建 3L `DSpark` MTP `mtp.miv` + SSD 卸載 `engram.miv` `fp8`/`q6`）* | • **官方 HF 鏡像**：*僅限本地端編碼（不提供預量化 HF 鏡像，請透過 `encoder/` 或 `MIV.app` 量化工作台本地編譯）*<br>• **本地端編碼（`MIVT2.5e`）**：自官方 [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) 執行 `encoder/m5_mivt_quantize.py --source <dir> --output-dir <out> --tier A --engram-format fp8 --resume --metal-dir <encoder-tools>` *（請先執行 `sh encoder/metal/build.sh <encoder-tools>` 建置 Metal Trellis 工具；可選 `--engram-format q6` 節省約 40 GB SSD）* | **推薦並行：`B = 1–4`** *（256 GiB M5 Ultra，需 `iogpu.wired_limit_mb=256000`；512 GiB 機型可選 `MIVFP4e` 檔）*。Tier-A 三檔解耦配置（`model.miv` `198.94 GB` + `mtp.miv` `5.57 GB` = `204.51 GB` 常駐 + `engram.miv` `202.76 GB` FP8 0-ULP / `~162 GB` Q6 SSD 卸載，`0 B` GPU Engram）；原生 `FP4` CSA2 KV，CED Prefill（`32K 3,556 / 128K 3,669 / 256K 3,524 tok/s`），`B=1 AR 65–68 / MTP 98–155 tok/s`，批次 `DSpark` MTP（`B=2 131–146 / B=4 154–173 tok/s`），`Passkey 32K–256K 4/4` 與 `W3 11/11`。 |

<details>
<summary><strong>其他支援模型（Other Supported Models）</strong>（通用微核心路徑 — Qwen3.6 / Qwen3.5 / Qwen3 / Llama 3 / Mistral 與社群 oQ4e / MXFP4 / NVFP4）</summary>

<br />

任何通過 `python3 packer/m5_artifact.py inspect-source --source <dir> --json` 檢查的模型皆可在 `miv/` 上原生執行，無需硬編碼模型名稱白名單。以下檢查點透過通用路徑運作（未套用專屬旗艦模型壓榨）：

| 模型 / 家族 | 架構與格式 | 取得 / 支援方式 | 驗證說明 |
|---|---|---|---|
| **[`scoltzero/Qwen3.6-35B-A3B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.6-35B-A3B-MIVFP4e)** | 3:1 GDN + GQA 混合 MoE（`256×8`）· `MIVFP4e`（`19.51 GiB`，無損 VLM 塔） | 官方 HF 鏡像或透過 `encoder/` 自 [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) 編碼 | M5 Ultra 實測驗證（`1,086` 載荷物件、Native MTP `208.9 tok/s`）；KVMem/YaRN 未單獨掃描 |
| **[`OsaurusAI/Qwen3.6-35B-A3B-mxfp4`](https://huggingface.co/OsaurusAI/Qwen3.6-35B-A3B-mxfp4)** · **[`Jundot/Qwen3.6-35B-A3B-oQ4e-mtp`](https://huggingface.co/Jundot/Qwen3.6-35B-A3B-oQ4e-mtp)** | 3:1 GDN + GQA 混合 MoE（`256×8`）· `MXFP4` / `oQ4e` | `packer/m5_artifact.py convert --nax-pretile` | M5 Ultra 實測驗證（MXFP4 下 B=1 `216.4 tok/s`、B=8 AR `846.3 tok/s`） |
| **[`Qwen/Qwen3.6-27B`](https://huggingface.co/Qwen/Qwen3.6-27B)** | 3:1 GDN + GQA Dense（`27B`）· `BF16` → `MIVFP4e` | `encoder/` 或 `packer/` | 歷史 B0–B3 稠密混合架構驗證 |
| **[`mlx-community/Qwen3.5-0.8B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-0.8B-MLX-4bit)** · **[`Qwen3.5-4B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit)** | 3:1 GDN + GQA Dense · `oQ` 4-bit 仿射（`g64`） | `packer/m5_artifact.py convert --nax-pretile` | *歷史驗證（改為 Apple10+ 限定前）：*`0.8B` 曾於 16 GiB M4 上驗證通過（`524K` `4.0×` Dynamic YaRN + `kvmem_actkv`、`78.8×` 頁池解耦、`48.9×` NVMe TTFT、`3/3` NIAH）；現行引擎僅支援 Apple10（M5+） |
| **Qwen3 / Qwen2.5, Llama 3 / 3.1 / 3.2 / 3.3, Mistral / Mixtral** | 通用純注意力 GQA + SwiGLU（Dense 與 MoE `2..256` 專家，`head_dim` `64/128/256`） | `encoder/`（`BF16/FP16/FP8 → MIVFP4e`）或 `packer/`（`oQ3–q8`、`MXFP4`、`BF16/FP16`） | 通用 Path A 主線基底（`PureFullAttentionAdapter` 已通過 GPU 測試） |
| **旗艦模型的社群 `oQ4e` / `MXFP4` / `NVFP4` 版本** | 例如 `Jundot/Qwen3.8-27B-oQ4e-mtp`、`mlx-community/Qwen3.8-27B-mxfp4`、`RedHatAI/Qwen3.8-27B-MXFP4`、`nvidia/Qwen3.8-27B-NVFP4` | `oQ`：直接執行 `packer/ convert`（`[oq_requant_forbidden]`）；`MXFP4/NVFP4`：透過 `packer/ transcode-mivfp4` 快速無損/高保真轉碼 | 皆於 M5 Ultra 完成 `1K–256K` 預填與 `B=1/4` `0-ULP` AR/MTP/DFlash2 驗證 |

</details>

---

## 效能一覽

> **互動式效能總覽看板**：開啟獨立零依賴的 **[互動式效能看板](../../benchmarks/dashboard.html)**（支援 EN / 中文與淺色 / 深色模式，或透過 [HTMLPreview 線上預覽](https://htmlpreview.github.io/?https://github.com/scoltzero/ninfer-metal/blob/main/docs/benchmarks/dashboard.html)）——已填入同一台 **Apple M5 Ultra（80-GPU · 256 GiB）** 上 **3 引擎 × 3 模型 × 4 工作負載** 的原始權重實測結果*（歷史 `v0.1.0` 六大支柱實測結果完整保留於看板的歷史歸檔檢視中）*。

### 1. 三引擎對照測試規範

每款旗艦模型皆在同一台實體 **Apple M5 Ultra（80-GPU / 256 GiB）** 上跨 **三個最新版引擎** 乾淨基準測試：
1. **`oMLX`（`oQ4e`）** — 最新版 [`jundot/omlx`](https://github.com/jundot/omlx) 執行 `oQ4e`。
2. **`Splash`（`MLX` · `GGUF` Prefill `+8%` 估算）** — 最新版 [`incoai/splash`](https://github.com/incoai/splash) 實測 MLX 權重（`27B` 為 `MXFP4`，`Flash-Next` 為 `oQ4e`，**`Qwen4-35B-A3B` 為 Splash 1.8.2 無損 `INT8KV` 載入 `MLX 4-bit affine g64` `mlx-community/Qwen4-35B-A3B-4bit`**），並附註 Splash 1.7.7 GGUF `+8%` 參考值。
3. **`ninfer-metal (miv)`（`MIVFP4e`）** — 最新 `main` 主線搭配內嵌 SMG Rust 閘道器與各模型預設推測解碼後端（`DFlash2` / `MTP`）。

### 2. 核心對比矩陣 *（Apple M5 Ultra 實測 · 原始權重）*

| 模型 | 引擎與格式 | Prefill `4K / 32K / 70K / 256K` (tok/s) | 程式與數學（tok/s） | 思考鏈 `temp=0.6`（`<think>` / 正文 tok/s） | Claude Code 工具呼叫 + 思考（輪次 TTFT · L2/L3 命中 · 總耗時） | `temp=0` 無思考基線（AR / Spec tok/s） | 峰值 UMA 與推薦並行解碼 |
|---|---|---|---|---|---|---|---|
| **Qwen3.8-27B** *（512K 實測 · 1M YaRN）* | `oMLX (oQ4e)` | `2,606 / 2,373 / 1,952 / 1,042` | `169.1` | `97.2 / 120.8` *(綜合 101.8 · 202.9ms 停頓)* | `695.8ms · 90.9% · 40.2s (11/11)` | `43.2 / 123.3` | `86.58 GiB · 55.5 (37.2/s)` |
| | `Splash (MXFP4 + DF2)` | `2,145 / 1,967 / 1,702 / 1,006` | `238.8` | `145.2 / `**`194.8`** *(綜合 160.1 · 48.8ms 停頓)* | `560.5ms · 90.9% · 38.9s (11/11)` | `— / 291.4†` | `98.23 GiB · 56.8 (73.0/s)` |
| | **`miv (MIVFP4e + DF2)`** | **`2,868 / 2,907 / 2,839 / 2,600`** *(512K: 2,575)* | **`255.6`** | **`156.7`** / `192.9` (**`171.0` 綜合** · **`42.6ms` 停頓**) | **`462.8ms` · 90.9% · `38.5s` (11/11)** | **`60.0`** / `202.3†` | **`66.31 GiB` · `292.5` (`78.8/s`)** |
| **Qwen3.8-Flash-Next** | `oMLX (oQ4e)` | `5,861 / `**`6,360`**` / `**`6,209`**` / 5,668` | `165.8` | `137.1 / 151.9` *(綜合 144.0 · 349.9ms 停頓)* | `356.4ms · 90.9% · 26.9s (11/11)` | `105.4 / 150.6` | `141.97 GiB · 79.4 (32.8/s)` |
| | `Splash (oQ4e + DF2)` | `5,417 / 4,794 / 4,567 / 4,222` | **`252.8`** | `150.1 / 182.3` *(綜合 161.7 · **`36.3ms`** 停頓)* | **`261.4ms` · 90.9%** · `26.5s (11/11)` | `— / `**`181.9`** | **`135.85 GiB`** · `112.9 (69.3/s)` |
| | **`miv (MIVFP4e + DF2)`** | **`6,102`**` / 6,236 / 6,068 / `**`5,740`** | `245.5` | **`160.6 / 192.4` (`171.2` 綜合** · `38.2ms` 停頓) | `277.9ms · 90.9% · `**`22.3s`**` (11/11)` | **`125.7`** / `174.6` | `141.63 GiB · `**`272.2` (`70.7/s`)** |
| **Qwen4-35B-A3B** | `oMLX (oQ4e)` | `10,871 / 11,250 / 10,886 / 9,624` | `231.1` | `202.1 / 207.1` *(綜合 204.0 · 361.3ms 停頓)* | `214.4ms · 90.9% · 19.8s (10/11)` | `181.8 / 222.3` | `69.97 GiB · 92.6 (41.9/s)` |
| | `Splash 1.8.2 (af4g64 + DF2, INT8KV)` | `10,261 / 9,506 / — / 8,142` | `403.9` | `298.3 / 299.0` *(綜合 294.2 · 22.0ms 停頓)* | `161.7ms · 90.9% · 19.0s (8/11)` | `— / 356.2` | `49.96 GiB · 218.0 (128.9/s)` |
| | **`miv (MIVFP4e + DF2-Q8 v1/v2)`** | **`12,251 / 11,527 / 10,903 / 10,151`** | **`418.4` (`v1`)** | **`289.5 / 292.7` (`291.8` 綜合 · `14.8ms` 停頓, `v2`)** | **`169.6ms` · `90.9%` · `11.4s` (`11/11`, `v2`)** | **`204.4 / 587.5` (`v1`)** | **`52.04 GiB` · `572.6` (`149.5/s`, `v1`)** |

> `†` **W4 開放式續寫雙峰說明（`Qwen3.8-27B`）**：在 `bench_3way_showcase.py` 帶隨機 `uuid4` 前綴的 4 筆 W4 提示詞中，不同量化會分岔為逐字抄寫（`~374–409 tok/s`）或全新生成（`~180–215 tok/s`）（`miv` Stage 9 WI9.6 落於 1 抄 / 3 新 = `202.3 tok/s`，相較 Splash 2 抄 / 2 新 = `291.4 tok/s`）。在受控不分岔的 `W4_SPLIT` 提示詞下，原版 `Qwen3.8-27B` `miv` 於 16K 全新生成可達 **`215.7 tok/s`**（超越 Splash 的 `215.1`）、4K 全新生成達 **`233.7 tok/s`**，抄寫達 **`351.4–385.3 tok/s`**（`Qwen3.8-27B` 冷預填採用 `W4A8 + Sage2 + MInference`，512K 達 `2,575 tok/s`；`Qwen4-35B-A3B` Stage 9C 執行無損 `ExactNax + u4_nax4sg` + `qwen4_up_mix_a8` + `DFlash2-Q8 v1/v2` 並搭配自動常駐 PLE）。

> **Peak UMA 與 PLE 常駐口徑說明（`Qwen3.8-Flash-Next` & `Qwen4-35B-A3B`）**：三家引擎（`miv`、`oMLX`、`Splash`）皆在 **PLE / Engram 全表常駐（`resident`）模式**下（未啟用 SSD Offload）、以同一套 XNU `proc_pid_rusage`（`ri_phys_footprint`）行程樹取樣測得：
> - **動態 KV Slab（`Qwen4-35B-A3B`）vs 啟動預先配置（`Flash-Next`）**：`Qwen4-35B-A3B` 引入 Stage 6D 動態 KV Slab 與按需槽位後，全常駐 PLE 下單流 UMA 僅 **`41.1–47.2 GiB`**、`B=4` 並行峰值僅 **`52.04 GiB`**（同時低於 `oMLX` 的 `69.97 GiB` 與 `Splash 1.8.2 INT8KV` 的 `49.96 GiB`（`ex 56.38 GiB`））；`Qwen3.8-Flash-Next` 仍採啟動時固定預先配置（`≤512` 基準 `122.43` vs `101.87 / 102.87 GiB`），但從 `≤512` 拉升至 `256K` 增幅僅 `+12.6 GiB`（`oMLX` 為 `+39.1 GiB`）。
> - **按需 SSD 卸載與 `P3v2` `q6` 說明**：表內 `Qwen3.8-Flash-Next` 的 `miv` `141.63 GiB` 為 Stage 5c `MIVFP4e-P3`（含 `29.80 GiB` `q4` PLE）全常駐實測；最新三檔解耦 `P3v2` 預設 `q6` Engram（`41.72 GiB`）全常駐時峰值高約 `+12 GiB`，但在實際部署中一鍵開啟 `--ple-residency mmap`（**SSD Offload**）可將 GPU PLE 常駐降至 `0 B`，在熱解碼近零降速下直接省去 `~29.9 / 41.8 GiB`（`Flash-Next`，`mmap` 抽測峰值約 `~91.8 GiB`）或 `~12.0 / 16.8 GiB`（`Qwen4-35B-A3B`）UMA。

### 3. `Qwen4-35B-A3B`：MIV 100% 無損模式 vs `Splash 1.8.2` 無損 KV / 全速有損模式

> **依 seeded AL 統一擇優（100% 無損 `Passkey 9/9`）**：**開 Thinking (`B=1`) 用 `v2` (`ThinkDistill-Q8`)**；**不開 Thinking (`W1/W4`) 與 `B≥2` 並行用 `v1` (`incoai-Q8`)**。註：`2× Cold T=0` 同 SHA-256 指**同一草稿**；跨草稿因驗證寬度不同導致 BF16 規約平局分岔，SHA 不保證一致。

| 維度 | MIV · `v1` (`incoai-Q8`) | MIV · `v2` (`ThinkDistill-Q8`) | Splash 1.8.2 無損 KV<br>(`af4g64 + INT8KV`) | Splash 1.8.2 全速有損<br>(`nvfp4 + ResPLE + A8`) | 結論 |
| --- | --- | --- | --- | --- | --- |
| 精度 / 大海撈針 | `Passkey 9/9` (`KL==0`；同草稿 `2×T=0` 同雜湊) | `Passkey 9/9` (`KL==0`；同草稿 `2×T=0` 同雜湊) | `Passkey 9/9` | `Passkey 8/9`（漏 1 針） | 100% 無損；跨草稿 SHA 可能分岔 |
| **`W1_SEEDED AL`（主指標）** | **`4.5823`（`+4.8%`，推薦）** | `4.3718` | `—` | `—` | **`v1` 勝（`+4.8% AL`）** |
| `W1` 程式與數學 (tok/s) | `418.4` (ABAB) / `441.3` (seeded) | `428.4` (`med 442.5`) | `403.9` (`767.3ms`) | `427.0` (`679.9ms`) | 均贏無損 Splash；依 AL 選 `v1` |
| **`W2_SEEDED AL`（主指標）** | `2.9008` | **`3.0274`（`+4.4%`，推薦）** | `—` | `—` | **`v2` 勝（`+4.4% AL`）** |
| `W2` Thinking / `w2_extra` | `ovr 297.4 / ex 281.7` | `ovr 285.7–297.9 / ex 290.9 (th 288.3)` | `th 298.3 / ex 288.1` | `th 288.9 / ex 325.6` | `v2` 追平無損 Splash (`288.3 vs 288.1`) |
| `W3` Claude Code 工具流 | `11.30 s` (`11/11`) | `11.35 s` (`11/11`, `p50 169.6ms`) | `19.0 s` (`8/11`) | `15.8 s` (`10/11`) | `v1/v2` 持平；快 `1.39×–1.67×`，唯一 `11/11` |
| **`W4 (T=0) AL`（主指標）** | **`6.1021`（`+37.3%`，推薦）** | `4.4435` | `—` | `—` | **`v1` 勝（3 輪零雜訊 `+37.3%`）** |
| `W4` `T=0` 確定性 / 複述 | **`587.5 tok/s`**（3 輪中位） | `466.6 tok/s`（3 輪中位） | `356.2` (`16K 792`) | `307.4` (`16K 754`) | `v1` 領先 Splash `+65% ~ +91%` |
| **`Conc B=4` 聚合與 AL** | **`572.6 tok/s`（`AL 2.6357`, `+4.7%`，推薦）** | `547.2 tok/s`（`AL 2.5436`） | `218.0*` (`e2e 186.8`) | `249.3*` (`e2e 213.5`) | **`v1` 勝（`+4.7%`）；碾壓 Splash `2.30×–2.63×`** |
| `Prefill 4K / 64K / 256K` | `12,251 / 11,105 / 10,151` | `12,251 / 11,105 / 10,151` | `10,261 / 9,124 / 8,142` | `11,804 / 10,127 / 8,910` | 全長度領先，`256K` 唯一破萬 |
| 常駐 / 峰值 `UMA` | `41.1–47.2 / B=4 52.04 GiB` | `41.1–47.2 / B=4 52.04 GiB` | `49.96 GiB` (`ex 56.38`) | `51.05 GiB` (`ex 55.88`) | 單流更省 (`-3~-9 GiB`) |

![3-Way Cold Prefill Context Ladder](../../assets/charts/3way-prefill-ladder.svg)

![3-Way Real-World Decode Workloads](../../assets/charts/3way-harness-decode.svg)

![Claude Code Multi-Turn TTFT & Recommended Concurrency Pure Decode](../../assets/charts/3way-claudecode-concurrency.svg)

### 4. 標準化量測維度

- **Prefill 上下文階梯**：`≤512`、`4K`、`16K`、`32K`、`64K`、**`70K`** *（超過 64K 邊界探測點）*、`128K`、`256K` *（外加 `Qwen3.8-27B` 的 `512K / 1M`，其基礎組態即為 1M）*——量測 `TTFT (ms)`、`Prefill (tok/s)` 與 `Peak UMA (GiB)`。
- **4 項實戰工作負載（Claude Code Harness）**：(W1) 程式與數學公式、(W2) 長思考鏈（`Thinking ON, temp=0.6`）、(W3) Claude Code 多輪工具呼叫 + 思考（`tool_call`/`tool_result`/`cache_control`）、以及 (W4) 確定性基線（`Thinking OFF, temp=0.0`，AR 與 Spec）。
- **核心對照指標**：冷啟動與多輪 **TTFT**（輪次間隔）、**L2/L3 前綴命中率**、**`<think>` 與正文 `tok/s`**、**`max_gap_ms`**、**峰值 UMA（`GiB`）**、**總牆鐘耗時**、**推薦並行純解碼吞吐**（與預填解耦）以及 **品質閘門**（Passkey / Tool-JSON）。
- **歷史 `v0.1.0` 與深度報告**：[`docs/benchmarks/dashboard.html`](../../benchmarks/dashboard.html) · [`kv_accel_512k_1m_benchmarks.md`](../../benchmarks/kv_accel_512k_1m_benchmarks.md) · [`m5ultra_phase3_1_256k_acceptance.md`](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md)。

---

## 微核心架構

`ninfer-metal` **依計算架構與晶片幾何組織其執行期與著色器——而非依行銷上的模型家族名稱**。同名家族內的模型在計算圖上可能截然不同（例如 `Qwen3.6-35B` 是 `GDN + GQA + 256×8 MoE`，而 `Qwen4-35B-A3B` 引入了 `QSA` 稀疏注意力、`4-Stream Hyper-Connections` 與 `N-gram PLE`）；即便共享計算圖，當隱藏維度、HC 秩或專家幾何改變了 Apple10 GPU CU 波次佔用率時（例如 `Qwen3.8-Flash-Next` 的 `H=2560, R=320, 512×10` 對比 `Qwen4-35B-A3B` 的 `H=2048, R=256, 256×8`），仍需物理隔離的 Metal 核心。

### 1. 計算架構對應程式碼與核心地圖

| 架構層 | 代表模型 | 核心 `miv/src/` 宿主檔 | 核心 `miv/kernels/` 著色器 | 關鍵硬體特化 |
|---|---|---|---|---|
| **共享 Metal 4 基底** | 所有支援模型 | `metal.mm`, `qwen_forward.cpp`, `qwen_program.cpp`, `qmv.cpp`, `w4a8_nax.h`, `actkv_manager.cpp`, `nvme_kv_tier.cpp`, `ane/` | `row_exact.metal`, `qmv_t1.metal`, `w4a8_nax.metal`, `mxfp4_nax.metal`, `affine_nax.metal`, `bf16_nax.metal`, `ane_pack_unpack.metal`, `cache_blend.metal`, `lora.metal` | `< 2 GiB` Compute ICB、三態 QMV/W4A16/W4A8（`1.0×` 權重副本）、`<= 16 KiB` / `<= 10 KiB` SRAM 與 `0 B` 溢出、Dual-ANE 2.0、`ActKV-Lite / KVMem / Dynamic YaRN` |
| **Arch-1：純 GQA + SwiGLU** *（Dense & MoE）* | Qwen2.5/3, Llama 3.x, Mistral / Mixtral | `attention.cpp`, `attention_sage2.h`, `mlp.cpp`, `moe.cpp`, `model_config.cpp` | `attention_{nax_prefill,sage2,minference,affine4,split_kv}.metal`, `mlp.metal`, `moe.metal`, `w4a8_moe_nax.metal` | `head_dim` 64/128/256、`WN=4 FP16-PV Sage2` + `MInference`、`2-SG affine4_g128` Split-KV |
| **Arch-2：3:1 GDN + GQA 混合** *（Dense & `256×8` MoE）* | **Qwen3.8-27B**, Qwen3.6, Qwen3.5 | `gdn.cpp`, `gdn_prefill.h`, `kv_arch_adapter.cpp` (`HybridGdnFullAttnAdapter`) | `gdn_layer.metal`, `gdn_chunk_nax.metal`, `gdn_replay.metal` | 全 M5 SKU 零尾波 `9.0 KiB` `dv16_flex_c64`；FP32/FP16 GDN 狀態（禁用 BF16）；`uma_slab` 快照 |
| **Arch-2b：3:1 SWA-2048 + Global NoPE Dense（`H=6656, hd=128, GQA=16`）** | **Muse-Glimmer-1.5-30B**（`30.5B`） | `qwen_forward.cpp`, `dflash_forward.cpp`, `miv_muse_reasoning_parser.rs` | `attention_nax_prefill.metal` (`hd128 wm4`), `attention_affine4.metal` (`hd128`), `attention_split_kv.metal` (`r16_batched_mt4_hd128`), `rmsnorm_projection.metal` (Sandwich CenteredRMSNorm + `FWHT-64`), `target_verify_gpu.metal` (`microtree4`) | 混合 KV（`39L SWA BF16 + 13L Global Affine4_g128`）、原生 `b=16` Tree16 與 `M=16` 單瓦 `B=4 × 4-node` 無損微樹 |
| **Arch-3a：GDN + QSA + 4-Stream HC + PLE（`H=2560, R=320, 512×10`）** | **Qwen3.8-Flash-Next**（`180B-A6.04B`） | `qwen4_forward_ops.h`, `qwen4_index.h`, `qwen4_ple.cpp`, `moe_nax.h` | **`qwen4_hc_projection.metal`** *（專用）*, `qwen4_{hc_ple,qsa,moe11}.metal`, `moe_nax.metal` (`down_v2_r4`) | 物理隔離 `<2560, 320>` HC 核心（`MAX_ROWS=8`、`(p.flags & 2u)` `inj_nax_v2`）、重用 `a8` 的 2-pass QSA 索引器、`down_v2_r4` (640-TG)、雙槽並行 `mmap` PLE |
| **Arch-3b：GDN + QSA + 4-Stream HC + PLE（`H=2048, R=256, 256×8`）** | **Qwen4-35B-A3B**（`35B-A3B`） | `qwen4_forward_ops.h`, `qwen4_mtp_ops.h`, `qwen4_index.h`, `moe_nax.h` | **`qwen4_hc_projection_h2048.metal`** *（隔離）*, `moe_nax.metal` (`down_v2_r2_bt`, `M=9..64`), `qwen4_qsa.metal` | 物理隔離 `_h2048` 80-TG HC 核心、精確 `(E==256 && h==2048)` 閘門區分 `M<=8` 與 `M=9..64` 分桶 `moe_nax` + `0-ULP` 內嵌路由縮放 + `RowExactPortableV1` 回退 |
| **Arch-4：MLA / CSA2 + Sinkhorn HC + Engram + MIVT2.5e** | **DeepSeek-V4.1-Flash-1214**（`763B`）、DeepSeek V3 / R1 *（MLA 基底）* | `deepseek_v41_backend.mm`, `deepseek_v41_mivt.mm`, `deepseek_v41_forward.cpp`, `deepseek_engram.cpp`, `kv_arch_adapter.cpp` (`MlaLatentAdapter`) | `deepseek_v41_{backend,mla_csa2,hc,engram,moe_gate}.metal`, `mivt_{moe_decode,verify_nax,wxa8_nax}.metal`, `mla_attention.metal` | `MIVT SyAv 2.5/3-bit` Trellis NAX、CED Prefill（`tail=2,541`）、`FP4` CSA2 + `FP8` Radix-256/2048 索引器、非同步 `MTLSharedEvent` SSD Engram、批次 3L `DSpark` MTP + `ContextCopy` |
| **Arch-S：推測草稿（`MTP` / `DFlash2`）** | `z-lab`、`RadixArk`、`incoai` `DFlash2` 與原生 `MTP` | `mtp_forward.cpp`, `dflash2*.cpp`, `target_verify_gpu.cpp`, `spec_controller.h` | `mtp_forward.metal`, `dflash2_program.metal`, `dflash_forward.metal`, `target_verify_gpu.metal` | 零回讀 GPU 驗證、8-SG `DFlash2`（`BF16` 草稿 KV，自動略過內嵌 MTP）、對齊上游的 Qwen4 特徵抽頭（`L_i+1` post-PLE 對比 4-stream HC 均值） |

*（全部 57 個 `.metal` 著色器與 `miv/src/` 模組的逐檔清單：[`docs/architecture.md`](../../architecture.md)。）*

### 2. 版本演進（`v0.0.1` → `v0.1.0` → `v0.2.0` → `v0.2.1` → `v0.2.2` → `v0.2.3` → `v0.2.4`）

| 版本 | 架構演進 |
|---|---|
| **`v0.0.1`** | 初始裸金屬 Metal 4 / NAX 核心，支援 **Arch-2（3:1 GDN + GQA Dense 與 256×8 MoE）**，具備 `MXFP4`/`oQ` QMV、`0-ULP` `W4A16` Verify、`< 2 GiB` Compute ICB、`affine4_g128` Split-KV、`MTP`/`DFlash2` 與 Provider SPI v2 背景服務支援。 |
| **`v0.1.0`** | 完整獨立產品線（`MIV.app` + `ninfer-metal-serve`）；泛化 **Arch-1（純 GQA Dense/MoE）** 與 **Arch-4（MLA 基底）**；自研 **`MIVFP4/MIVFP4e`** 5 階段編碼器；`174.9 TF` `W4A8` + `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0；`512K/1M` `ActKV-Lite + KVMem + Dynamic YaRN`；四層 `<= 16 KiB` SRAM / `0 B` 溢出 CI 審計。 |
| **`v0.2.0`** | 新增 **Arch-3（GDN + QSA + 4-Stream HC + N-gram PLE）** 並對 **`Arch-3a`（`Qwen3.8-Flash-Next`）** 與 **`Arch-3b`（`Qwen4-35B-A3B`）** 實施**嚴格物理幾何隔離**；雙重對齊上游的 `DFlash2` 抽頭；並行 `mmap` PLE 暫存；內嵌 Rust **Shepherd Model Gateway（`smg`）**，支援 9-Harness 相容性與 L3 標準工具輪次 `PostDecode` 快取。 |
| **`v0.2.1`** | **Qwen4-35B-A3B Stage 1–9**：`16-row` 混合推測樹與等調上凹包絡優先順序、`DraftAhead` GPU 尾流水（`99.83%` 佔空比）、`80-TG 62-GPR hc_read _r6` 與 Stage 6D 動態 KV Slab（單流 `41.1–47.2 GiB` UMA）。**Stage 9C** 自蒸餾 `DFlash2-Q8-v2` 與依負載擇優雙草稿 **`--draft-policy {v1,v2,auto}`**（`B=1` Thinking 用 `v2`，程式碼/非思考/`T=0`/`B≥2` 用 `v1`）。**`MIV.app`** 新增 Qwen4 三檔草稿選擇器與旗艦三模型下載中心。 |
| **`v0.2.2`** | **串流並行槽位擴展與 UMA 餘量制動**：消除冷啟動 `B=4`/`B=8` TTFT 屏障，工作執行緒外漸進擴容，保護 Stage 6D-D KV Slab 並行成長，新增 `libproc` Top-3 行程診斷、閒置槽位收縮與 `POST /v1/models/{id}/slots` 控制。**`MIV.app`**：遺失啟動模型改為告警跳過，下載中心升級為三級模型身分識別，新增選單列即時 **Network Activity (`NET`)** 網速監控。 |
| **`v0.2.3`** | **Apple10+（M5 系列）專用引擎、Qwen4-35B-A3B P4 Prefill 與 SSD Offload、多 SKU 適配**：啟用 Apple10+ 快速失敗校驗（移除 Apple9/M4 推論回退）；P4 Prefill 全長度（`≤512 → 256K`）超越 Splash 1.9.1，`PleRowCache` Q4/Q6 SSD Offload（`auto` 預設），Tree16 `mmap` PLE 重疊，懶並行 `B=4` 槽位（`659–685 tok/s`），BF16 分檔 `index_scores`，Stage 4–7 KV/前綴最佳化；適配 `64c Ultra / 40c Max / 20c Pro`；發佈 **`Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`**。 |
| **`v0.2.4`** *（目前版本）* | **DeepSeek-V4.1-Flash-1214（`763B`，本地 `encoder/` `MIVT2.5e`）與 Muse-Glimmer-1.5-30B（`30.5B`，`MIVFP4e` + `DFlash2-MIVFP4`）**：新增獨立隔離 **Arch-4** MLA/CSA2/Sinkhorn HC/Engram/DSpark 微核心與 `S0–S6-D` 壓榨（`204.51 GB` 常駐 + SSD Engram，CED Prefill `32K–256K 3.5K–3.7K tok/s`，`PR #6574 MTP 98.14`，批次 `B=2/4` MTP；僅限本地 `encoder/` 編譯）；新增 **Arch-2b** `hd=128 GQA=16`、官方混合 KV（`39L SWA BF16 + 13L Global Affine4_g128`）、`M=16` `B=4 × 4-node` 微樹、SMG ATEM `reasoning_effort` 解析器及 `MIV.app` 下載/模型/量化工作台整合。 |

### 3. 雙微核心擴展路徑、撰寫規範與跨 Agent 通用 Skill

`ninfer-metal` 支援兩種結構化的微核心新增與演進途徑：
- **Path A — 主線核心整合（`miv/`，GPL-3.0）**：直接將架構圖、`packer/`/`encoder/` 規則與幾何隔離的 `.metal` 核心合併至 `libomlx_m5_core_runtime`（自動繼承 `serve/`、`MIV.app`、KV 分層與 CI 審計）。
- **Path B — 平行 Sidecar 微核心（Provider SPI v2，任意授權）**：將獨立 sidecar 套件置於 `~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/`，透過 `ninfer-metal-serve --providers-dir` 經由 `AF_UNIX` 在統一 UMA 仲裁下與 `miv` 並行託管。

所有核心撰寫標準、Apple10 晶片規則與端到端模型壓榨迴圈均已統一封裝為**跨平台 Agent Skill**，可直接在 **Antigravity、Claude Code、Codex 及任意標準 Agent-Skills 執行器**中使用（透過相對符號連結平行掛載於 `.agents/skills/m5-silicon-squeeze`、`.claude/skills/m5-silicon-squeeze` 與 `.codex/skills/m5-silicon-squeeze`）：

- **[跨 Agent 壓榨 Skill (`skills/m5-silicon-squeeze`)](../../../skills/m5-silicon-squeeze/SKILL.md)** — 端到端 Phase 0 → Stage 5 導入、一次性 `MIVFP4e` 編碼、微核心撰寫規範與算力/頻寬天花板壓榨工作流程。
- **[Microkernel Foundry 與撰寫指南](../../microkernel-foundry.md)** — Path A/B 規範、顯式架構 + 幾何門控、物理隔離、`// [MODEL:<Name>]` 標註與 `RowExactPortableV1` 回退機制。
- **[Apple M5 系列最佳化手冊 (v3.0)](../../silicon-guides/m5-series-optimization-playbook.md)** — 統整全部 18 條 Apple10 硬體法則、8-SKU 調校矩陣、UMA 准入公式與真機疑難排解的單一權威參考。
- **[核心認證標準 (v3.0)](../../standards/core-certification-standard.md)** — 強制 Gate 1–4 標準、四層 `0 B` 溢出審計與機讀實證封包。

---

## 致謝

### 服務、閘道器與模型生態系
- **[Shepherd Model Gateway (`smg-project/smg`)](https://github.com/smg-project/smg)** *（前身為 SGLang Model Gateway）* — 驅動 `serve/` 內嵌高效能 Rust 模型路由閘道器，提供 OpenAI/Anthropic API、多 Harness 相容性與串流觀測能力。
- **[Qwen 團隊 (`Qwen3.5 / 3.6 / 3.8 / Qwen4`)](https://github.com/QwenLM/Qwen3)** — 推動我們旗艦 M5 核心的開源混合線性/稀疏模型架構（`GDN`、`QSA`、`4-Stream Hyper-Connections`、`N-gram PLE`）與基礎權重。
- **[Meta (`Muse-Glimmer-1.5-30B` 與 `-assistant`)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** — 3:1 SWA-2048 + Global NoPE 稠密架構、原生 `1M` 上下文、ATEM 通道化推理與原生 `block_size=16` 推測草稿模型。
- **[DeepSeek (`DeepSeek-V4.1-Flash-1214`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** — 混合 MLA/CSA2 稀疏注意力、4-Stream Sinkhorn Hyper-Connections、16M 詞表 Engram 記憶與內建 3 層 DSpark MTP 架構。
- **[`jundot/omlx`](https://github.com/jundot/omlx)** — Apple Silicon 推論生態系與 `oQ` 量化基準。
- **[`Neroued/ninfer`](https://github.com/Neroued/ninfer)** — 啟發顯式記憶體所有權、確定性排程與 C++ 文字工具的參考原生推論引擎。
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — 驅動 `serve/` 零 Python C++ 對話範本渲染的上游 `common/jinja`（`llama-jinja`）。
- **[`p-e-w/heretic`](https://github.com/p-e-w/heretic)** 與 **[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)** — 免訓練模型修改框架與 Apple Silicon MLX 生態系。
- **[`incoai/splash`](https://github.com/incoai/splash)** — Apple Silicon 本地推論社群靈感來源（包含回覆末尾 L3 快取與 Hyper-Connection 核心效能測試）。

### 推測解碼與草稿生態系
- **[`z-lab/dflash`](https://github.com/z-lab/dflash)** 與 **[`bstnxbt/dflash-mlx`](https://github.com/bstnxbt/dflash-mlx)** — DFlash / DFlash2 區塊擴散推測解碼架構與 Apple Silicon 草稿生態系。
- **[RadixArk / SpecForge](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — `Qwen4-35B-A3B-Dflash2` 伴生草稿權重與 SGLang PR `#55681` post-PLE `L_i+1` 特徵抽頭規格。
- **[`incoai`](https://huggingface.co/incoai)** — `Qwen3.8-Flash-Next-DFlash2` 與 `Qwen4-35B-A3B-DFlash2` 伴生草稿權重（Stage 9C 自蒸餾 [`DFlash2-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2) 的上游基座）與 4-stream HC 均值特徵擷取設計。
- **Multi-Token Prediction (`MTP`)** 與 **位置耦合推測驗證** — 具備零回讀 GPU 驗證（`position_coupled_v1`）的內建草稿頭。

### 架構、量化與軟硬體協同設計
- **Hyper-Connections (`HC`)**、**Qwen Sparse Attention (`QSA`)** 與 **Engram / Per-Layer Embeddings (`PLE`)** — 多流殘差混合、稀疏 Top-K 注意力索引與 Token 索引逐層嵌入。
- **[`Gated DeltaNet` (`GDN`)](https://arxiv.org/abs/2412.06464)** 與 **[`Flash Linear Attention` (`FLA`)](https://github.com/fla-org/flash-linear-attention)** — 分塊 WY 形式線性注意力預填核心（`gdn_chunk_nax`）與單 CB GPU UMA 狀態延續。
- **[`KVQuant`](https://github.com/SqueezeAILab/KVQuant)**、**[`FOSCAR`](https://github.com/FutureMLS-Lab/FOSCAR)** 與 **[`FlashDecoding`](https://github.com/Dao-AILab/flash-attention)** — 低位元 `affine4_g128` KV 量化與 Split-KV 平行線上 Softmax 解碼。
- **`ActKV-Lite` / `KVMem` / `Quest` 與 `YaRN` (`Dynamic YaRN`)** — LRFU 淘汰、搭配 NEON SDOT Quest 召回的雙層 UMA ↔ NVMe 歸檔，以及支援 `512K / 1M` 上下文的 NTK-by-parts RoPE 擴展。
- **OCP Microscaling (`MXFP4`)**、**NVIDIA `NVFP4`**、**[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)**、**[`QuIP#` / `FWHT`](https://github.com/Cornell-RelaxML/quip-sharp)**、**[`AWQ`](https://github.com/mit-han-lab/llm-awq)**、**[`DuQuant`](https://github.com/Hsu1023/DuQuant)**、**[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** 與 **`MACaQ`** — 支撐 `encoder/` 的 `MIVFP4` / `MIVFP4e` 管線背後的量化與正交旋轉基礎。
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**、**[`SageAttention2`](https://github.com/thu-ml/SageAttention)**、**[`MInference`](https://github.com/microsoft/MInference)**、**[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** 與 **[`LoRA`](https://arxiv.org/abs/2106.09685)** — 分塊 NAX 預填注意力、`INT8` QK + `FP16` PV、Vertical-Slash 稀疏性、選擇性 RAG 重算與雙模式 LoRA（`merge`/`bypass`）。
