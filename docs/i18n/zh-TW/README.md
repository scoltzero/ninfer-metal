<p align="center"><img src="../../assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>鎖定 Apple M5+ 的原生 Metal 4 NAX、Compute ICB 與 Dual-ANE 大型語言模型推論套件（核心代號 <code>miv</code>）</strong>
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

[English](../../../README.md) | [简体中文](../zh-CN/README.md) | **繁體中文** | [日本語](../ja/README.md) | [한국어](../ko/README.md) | [Español](../es/README.md) | [Français](../fr/README.md) | [Deutsch](../de/README.md)

</div>

---

**`ninfer-metal`** 是純 C++20 / Objective-C++ / Metal 4 大型語言模型推論套件，鎖定配備硬體 **Neural Accelerators (NAX)**、**Compute ICB** 與 **Dual-ANE** 的 Apple Silicon 晶片（`M5 / M5 Pro / M5 Max / M5 Ultra`，`MTLGPUFamilyApple10+`，`macOS 27+`）。

- **零 Python，零 MLX 執行期（`miv/` + `serve/`）**：輸出潔淨的 Mach-O 二進位檔（`ninfer-metal-serve`、`mseries_backendd`、`m5rt_runner` 與硬體校準探針）及預先編譯 Metal 4 `.metallib` 著色器，僅連結 Apple 系統框架——在未安裝 Xcode、Python 或 Homebrew 動態函式庫的潔淨 Mac 上即可直接執行。
- **獨立 macOS 桌面應用程式（`miv-app/`，已實作）**：原生 SwiftUI **`MIV.app`** 現已完整落地，內建隨附的 `ninfer-metal-serve` 引擎與根路徑 `/` 網頁主控台，整合模型下載、`oQ` 與 `MIVFP4`/`MIVFP4e` 量化工作台、16 項沙盒準確率／上下文基準評測及一鍵用戶端介接，無需安裝 oMLX 或系統 Python 即可獨立建置與執行。
- **獨立 OpenAI 伺服器（`serve/`）**：單一二進位檔 C++20 伺服器（`ninfer-metal-serve`），在同一 HTTP/SSE 連接埠平行託管程序內 `miv` 與路徑 B SPI v2 微核心（`/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/health`、`/metrics`），內建 C++ BPE 分詞器、Jinja 聊天範本、`<think>` `reasoning_content` 拆分與 Qwen XML/JSON `<tool_call>` 解析。
- **單副本三態 NAX 引擎與 `256K` 預填堆疊**：離線 `.miv` v2/v2.1 權重一次常駐（檔案體積 `1.0×`），自適應直通 `M=1..2` 合併 `SIMD QMV` 解碼、`M=4..16` `0-ULP` `W4A16` 推測驗證（`Native MTP` / `DFlash2`）與 `M>=32` `INT8×INT8` `W4A8` NAX 預填（`150–167 TF`，`0 B` 暫存器溢位）+ `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0，配套 `affine4_g128` KV 快取、`<think>` 跨輪滾動 UMA 前綴重用及雙模 LoRA（`merge`/`bypass`）。
- **`oMLX-extend` 即插即用共存（`omlx-extend/` + `omlx/`）**：基於上游 `jundot/omlx`（`v0.8.4`）透過 AF_UNIX Provider SPI v2 Sidecar 接入 **`miv 核心後端`**——已適配 `.miv` 模型以 O(1) 自動路由，未適配模型維持原版 MLX 執行不變，Sidecar 與 MLX 在同一記憶體上限下共享 UMA。

### 儲存庫產物目錄劃分（根目錄 6 大獨立產物）

| 目錄 | 產物 | 職責 |
|---|---|---|
| [`miv/`](../../../miv/) | **MIV 核心** | 純 C++20 / ObjC++ / Metal 4 NAX 與 Dual-ANE 推論核心函式庫（`libomlx_m5_core_runtime.a`）、`.metallib` 著色器、`mseries_backendd` SPI v2 常駐程式與 `m5rt_runner` |
| [`serve/`](../../../serve/) | **獨立伺服器** | 原生 C++20 OpenAI HTTP/SSE 伺服器（`ninfer-metal-serve`）、內嵌網頁主控台（`/`）、共用組態 `ninfer-metal.toml` 與一鍵腳本 `start_ninfer_serve.sh` |
| [`packer/`](../../../packer/) | **打包器與檢測器** | `.miv` v2/v2.1 容器打包、離線 NAX 預先重排與 `< 5 ms` 雙層模型相容性檢測器（`m5_artifact.py`） |
| [`encoder/`](../../../encoder/) | **編碼器（`MIVFP4/e`）** | 軟硬協同五級離線量化校準器（SpinQuant + AWQ + FWHT-64 + GPTQ/LDLQ + Simulated-A8 MACaQ）與 `MXFP4`/`NVFP4` 無損轉碼器（`m5_mivfp4_quantize.py`） |
| [`miv-app/`](../../../miv-app/) | **MIV 獨立 App** | 原生 SwiftUI macOS 桌面應用程式（`MIV.app`），內嵌引擎、模型工具、量化工作台與評測套件 |
| [`omlx-extend/`](../../../omlx-extend/) | **`oMLX-extend` 擴充層** | 輕量 Provider SPI v2 擴充層、上游 `jundot/omlx`（`omlx/`）三方同步腳本、DMG 打包與微核心註冊表 |

---

## 效能一覽

![單流解碼與 0-ULP 推測加速](../../assets/charts/decode-speedup.svg)

![1K 至 256K 冷預填吞吐量與 256K 首字延遲加速](../../assets/charts/prefill-scaling.svg)

![多使用者並發擴展聚合吞吐量](../../assets/charts/concurrency-scaling.svg)

以上數據全數實測於實體 Apple M5 Ultra（`80-GPU / 256 GiB` 與 `64-GPU / 96 GiB`）隔離潔淨子程序：
- **解碼與 `0-ULP` 推測加速**：`Qwen3.8-27B` 達 **`186.74 tok/s`**（`DFlash2`，`2.89×` AR）與 **`140.48 tok/s`**（`Native MTP`，較原版 oMLX 提升 `+36.0%`）；`Qwen3.6-35B-A3B` 純 AR 達 **`216.44 tok/s`**（`+23.7%`）、`B=8` 達 **`846.29 tok/s`**（`+52.6%`）；`27B` `B=4` `DFlash2` 達 **`500.57 tok/s`**（`3.37×–3.83×` oMLX）。
- **`1K–256K` 冷預填加速（Phase 3.1 實機驗收）**：`W4A8 + Sage2 + MInference` 在 `32K` 下持續輸出 **`2,832 tok/s`**（`oQ4e`）/ **`2,715 tok/s`**（`MXFP4`），`256K` 全量冷預填僅需 **`106.7 秒`（`2,457 tok/s`）/ `110.5 秒`（`2,371 tok/s`）**——較 `v0.03 BF16` 提速 **`3.20×–3.26×`**，全矩陣 **`192/192`（`100%`）多針 NIAH** 通過，2,656 個稽核 PSO 維持 **`0 B` 暫存器溢位**。
- 全部五張圖表（含 `64K` 穩定性與多輪滾動 UMA 記憶體曲線）及完整實測表見 **[`miv-v0.05` 發行說明](miv-v0.05-changelog.md)** 與 **[Phase 3.1 `1K–256K` 驗收矩陣](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md)**。

---

## 支援的模型、打包器、編碼器與微核心

### 1. 打包器與自動檢測器（[`packer/m5_artifact.py`](../../../packer/README.md)）

對任意模型目錄，內建 **O(1) 雙層相容性檢測器**（`inspect-source`，`< 5 ms` 僅讀取 `config.json` 與 `.safetensors` 標頭中繼資料，不載入權重本體）可直接判定**能不能用**並輸出精準原因：
- **Layer 1（計算圖拓撲閘控）**：自動校驗模型架構、`head_dim`、GDN / GQA 幾何、MoE 專家數與 top-k、是否存在 `q_norm`/`k_norm` 與注意力輸出閘控、是否共享詞表（tied `lm_head`）。
- **Layer 2（逐張量量化重排規劃）**：核驗每個權重張量的量化格式，自動剝離 VLM 非文字分支（`visual.*`、`vision_tower.*`、`audio_tower.*` 等），對暫不支援的方案（如 MLA 或 AWQ/GPTQ `.qweight`）回傳精確 `blocker_code`。

| 來源權重家族 | 支援打包與重排的格式 | 輸出 `.miv` v2/v2.1 NAX 排布 | 說明 |
|---|---|---|---|
| **`oQ` Affine 系列** | `q3`、`q4`、`q5`、`q6`、`q8`（`g64` / `g128`，含混合精度 `oQ4e` 與 `affine8`） | `oq_nax_lane_g64_v2` / `oq_nax_lane_g128_v2`（相容 `oq_nax_tiled_g64_v1`） | 零執行期重排；原生支援 `161–167 TF` `W4A8` 預填與精確 `W4A16` 解碼 |
| **`MXFP4` 系列** | MLX `MXFP4` 與 `compressed-tensors` `mxfp4-pack-quantized`（`E2M1 × UE8M0`，`g32`） | `mx_nax_tiled_bk128_v1`（亦支援秒級無損轉碼為 `mivfp4_e2m1`） | 原生 `150–155 TF` `W4A8` 預填與 `0-ULP` 解碼；支援逐層 `MXFP4 + affine8` 混排 |
| **原生全精度系列** | `BF16`、`FP16`（及逐層混排的 `BF16`/`FP16` + 量化權重） | `direct_bf16_v1` / `direct_f16_v1` | 原樣無損打包，適用於全精度模型與 `DFlash2` 草稿模型 |
| **原生 `MIVFP4` / `MIVFP4e`** | `mivfp4_e2m1_g64_s16_v1`、`mivfp4_gauss_g64_s16_v1`（`+ q8_lane_v2`） | `mivfp4_nax_lane_g64_v2` / `mivfp4_expert_nax_lane_g64_v2` | 單副本 `4.50 bpw` / `~4.7 bpw`，64 對齊 Pad-on-Pack，零活化總和 `ra` 開銷 |
| **配套推測模型** | `DFlash2DraftModel`（`BF16`）、嵌入式 `MTP` 頭 | 原生 `.miv`（`extract-mtp` / `bundle-mtp`） | 與主模型聯動打包重排 |

### 2. 編碼器與來源權重轉換策略（[`encoder/m5_mivfp4_quantize.py`](../../../encoder/README.md)）

編碼器內建來源格式防呆分類器（`classify_mivfp4_source`），對市面上常見權重執行分流轉換與保護：

| 來源權重格式 | 編碼器策略 | 目標產物 | 說明 |
|---|---|---|---|
| **`MXFP4` / `NVFP4`** | **秒級無損／高保真轉換**（`transcode-mivfp4`） | `mivfp4_e2m1_g64_s16_v1`（`4.50 bpw`） | `G=16` 子縮放整數折疊：`MXFP4` `>99.8%` 區塊 `0-ULP` 無損直轉，`NVFP4`（`g16 E4M3`）高保真直轉 |
| **`oQ` 系列（`oQ3–oQ8` / `oQ4e`）** | **嚴禁二次轉換**（`[oq_requant_forbidden]`） | **建議直接走 `packer/` 原生 `miv` 重排**（`oq_nax_lane_g64_v2`） | 現成 `oQ` 權重已在 `miv/` 原生跑出 `161–167 TF` `INT8×INT8`；UI 與預設 CLI 強制攔截二次有損轉 4-bit（僅允許作為量化全精度模型時省 4 倍記憶體的輔助敏感度參考） |
| **`BF16` / `FP16` / `FP8`** | **五級硬體協同量化重排**（`BF16`/`FP16` 亦可經 `packer/` 無損重排） | `mivfp4`（`4.50 bpw` 高斯格點）或 `mivfp4e`（`~4.7 bpw`，敏感層同構 `q8_lane_v2`） | 離線 SpinQuant $R_1/R_2$（同步正交吸收 `DFlash2.fc` / `MTP.fc`）→ AWQ/DuQuant 通道平滑 → Pad-on-Pack 64 對齊 + `FWHT-64` → 旋轉域 GPTQ/LDLQ → Simulated-A8 `MACaQ` 閉迴路微調 |

### 3. `miv` 核心目前支援的模型種類與家族

`miv/` 核心已取消固定 `model_type` 白名單，凡通過 `packer/m5_artifact.py inspect-source` 與 `QwenForward::supports_config` 校驗的模型皆可原生執行：

| 模型家族 / 拓撲 | 支援規格與幾何特性 | 支援權重格式 | 接入模式 | 署名 / 來源 |
|---|---|---|---|---|
| **Qwen3.5 / 3.6 / 3.8 混合架構 Dense**（`gdn_hybrid_gqa`） | `0.8B – 27B`，3:1 GDN + GQA，支援 `Native MTP` / `DFlash2` 與 VLM 文字自動剝離 | `MIVFP4/e`、`MXFP4`、`oQ3–q8`、`BF16/FP16` | 路徑 A（主線） | `ninfer-metal` 核心 |
| **Qwen3.5 / 3.6 / 3.8 混合架構 MoE**（`gdn_hybrid_gqa` + MoE） | `35B-A3B`、`122B-A10B`（`256×8` + 共享專家），支援 `DFlash2` / `MTP` | `MIVFP4/e`、`MXFP4`、`oQ3–q8`、`BF16/FP16` | 路徑 A（主線） | `ninfer-metal` 核心 |
| **通用純注意力 GQA + SwiGLU 家族**（`pure_gqa_swiglu`） | Dense 與 MoE（`2..256` 專家、`top-1..8`、選用共享專家），涵蓋 **Qwen2.5 / Qwen3、Llama 3/3.1/3.2/3.3、Mistral / Mixtral** 等標準結構（`head_dim` `64/128/256`，自動相容選用 `q_norm`/`k_norm`、選用輸出閘控 `attn_output_gate`、共享 `lm_head`） | `MIVFP4/e`、`MXFP4`、`oQ3–q8`、`BF16/FP16` | 路徑 A（主線） | `ninfer-metal` 核心 |
| **推測解碼草稿家族**（`dflash2_draft`、`MTP`） | `DFlash2DraftModel`（涵蓋 Qwen3.5–3.8 全尺寸）與嵌入式 `MTP` | `BF16`、`oQ`、`MXFP4`、`MIVFP4` | 路徑 A（主線） | `ninfer-metal` 核心 |
| *DeepSeek MLA、Gemma（GeGLU/Softcap）、GLM、MiniMax 等* | *含專屬非標準算子架構* | *開放* | 路徑 A / 路徑 B | **[加入微核心工坊 →](microkernel-foundry.md)** |

開發者與程式開發 Agent 可透過 **[微核心工坊](microkernel-foundry.md)** 擴充更多模型家族（路徑 A 主線 PR 署名，或路徑 B 平行 SPI v2 Sidecar 登錄至 [`omlx-extend/registry/microkernels.json`](../../../omlx-extend/registry/microkernels.json)）。

---

## 快速開始

### 1. 編譯 `miv/` 核心與 `serve/` 獨立伺服器（零 MLX / 零 Python）

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOMLX_M5_BUILD_NAX_METALLIB=ON \
  -DOMLX_M5_BUILD_MLX_LEGACY_SMOKE=OFF \
  -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release
```

### 2. 檢測、打包或編碼權重

```bash
# < 5 ms 自動檢測模型是否支援打包與執行
python3 packer/m5_artifact.py inspect-source --source /path/to/model --json

# 重排既有 oQ / MXFP4 / BF16 / FP16 模型為 .miv v2
python3 packer/m5_artifact.py convert --source /path/to/model --output /path/to/model/model.miv --source-repo org/model --nax-pretile

# 將 BF16 / FP16 / FP8 編碼量化為 mivfp4e（或無損轉碼 MXFP4 / NVFP4）
python3 encoder/m5_mivfp4_quantize.py --source /path/to/bf16-or-fp8 --output-dir /path/to/out-mivfp4e --tier mivfp4e
```

### 3. 啟動 `serve/`、`MIV.app` 或 `oMLX-extend`

```bash
# 一鍵啟動獨立 C++ OpenAI 伺服器（預設連接埠 8080，自動載入 serve/config/ninfer-metal.toml）
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# 建置並開啟獨立 SwiftUI MIV.app 桌面應用程式
./miv-app/build-app.sh
open dist/MIV.app

# 檢查 oMLX-extend SPI v2 擴充修補狀態
./omlx-extend/scripts/apply_spi_patch.sh --omlx-dir ./omlx --check-only
```

---

## 深入閱讀

| 文件 | 內容 |
|---|---|
| **[`oMLX-extend` 視覺化上手指南](omlx-extend-guide.md)** | 5 步看懂 `oMLX` macOS 介面：微核心卡片、模型引擎徽章、自動路由與切回原版 MLX、MTP / DFlash2 與 4-bit KV 量化，以及零手寫共用組態 |
| **[快速上手與組態](getting-started.md)** | 環境需求、零 MLX CMake 編譯（`miv/` + `serve/`）、`packer/` 打包檢測與 `encoder/` 量化、`MIV.app` 建置、一鍵 `serve/scripts/start_ninfer_serve.sh`、`oMLX-extend` Sidecar 組態、`serve/config/ninfer-metal.toml`（含預填／ANE／LoRA 開關）以及底層 CLI／常駐程式用法 |
| **[架構與多模型共存](architecture.md)** | 根目錄 6 大產物架構、三態 Metal 4 NAX + Dual-ANE 2.0 核心（`miv/`）、獨立 `serve/` 與 `MIV.app`、Provider SPI v2、O(1) 自動路由、UMA 記憶體協調與原子符號連結熱更新 |
| **[微核心工坊](microkernel-foundry.md)** | 面向開發者與程式開發 Agent 的 M5+ 新模型家族微核心徵集指南（DeepSeek MLA、Gemma、GLM、MiniMax）及 Silicon-Squeeze Skill |
| **[發行說明（`miv-v0.05`）](miv-v0.05-changelog.md)** | Phase 3.1 `1K–256K` 預填圖表與驗收矩陣（256K 提速 `3.26×`、`150–167 TF`）、`mivfp4`/`mivfp4e` 與 Dual-ANE 2.0、`MIV.app`、6 產物拆倉、零溢位與 `otool -L` 稽核，附 [`miv-v0.02`](../../releases/miv-v0.02-changelog.md) 與 [`miv-v0.01`](miv-v0.01-changelog.md) 基線 |
| **[路線圖](roadmap.md)** | `miv-v0.01` 之後的計畫里程碑 |
| **[文件索引](../../README.md)** | 8 語種文件鏡像、硬體指南、SKU 校準檔案（`64-GPU` / `80-GPU`）、後端規範與認證標準 |

---

## 致謝

### 生態系、服務框架與推測解碼基石
- **[`jundot/omlx`](https://github.com/jundot/omlx)** — 上游 oMLX 推論伺服器與 macOS 應用程式，`oMLX-extend` 在此基礎上擴充。
- **[`Neroued/ninfer`](https://github.com/Neroued/ninfer)** — 參考原生推論引擎，為顯式記憶體所有權、決定性排程與 C++ 文字／分詞基礎設施提供重要啟發。
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — 上游 `common/jinja`（`llama-jinja`），支撐 `serve/` 零 Python C++ 聊天範本渲染。
- **[`z-lab/dflash`](https://github.com/z-lab/dflash)** 與 **[`bstnxbt/dflash-mlx`](https://github.com/bstnxbt/dflash-mlx)** — DFlash / DFlash2 區塊擴散推測解碼框架與 Apple Silicon 草稿模型生態系。
- **[`p-e-w/heretic`](https://github.com/p-e-w/heretic)** 與 **[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)** — 上游 Heretic 免訓練模型編輯框架，及其 Apple Silicon 原生 MLX 移植與社群量化衍生權重。

### Decode 解碼階段最佳化技術
- **[`KVQuant`](https://github.com/SqueezeAILab/KVQuant)** 與 **[`FOSCAR`](https://github.com/FutureMLS-Lab/FOSCAR)** — 低位元 KV Cache 量化與仿射折疊（Affine Folding）解碼注意力思想，支撐 `miv` 的 `0-ULP` `affine4_g128` Metal 4 NAX 核心。
- **[`FlashDecoding`](https://github.com/Dao-AILab/flash-attention)** — Split-KV 平行線上 Softmax 歸約思想，保障 `2K–64K+` 長上下文解碼速度平直不掉速。
- **Multi-Token Prediction (`MTP`)** 與 **位置耦合推測驗證（`position_coupled_v1`）** — 嵌入式多步草稿頭結合零 CPU 回讀 GPU 驗證，以及 `<think>` 感知的跨輪滾動 UMA 前綴重用。
- **[`LoRA`](https://arxiv.org/abs/2106.09685)**（HF PEFT 與 `mlx-lm`）— 雙模推論適配：載入期 UMA NAX 磚塊融合（`merge`）與執行期低秩 `BF16` 熱切換（`bypass`）。

### Prefill 預填與軟硬協同量化技術
- **OCP Microscaling (`MXFP4`)** 與 **NVIDIA `NVFP4`** — 4-bit `E2M1` 微縮放權重標準，在 Apple10 NAX 上原生加速並支援無損轉碼至 `mivfp4_e2m1`。
- **[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)** 與 **[`QuIP#` / 快速沃爾什-阿達瑪變換（`FWHT`）](https://github.com/Cornell-RelaxML/quip-sharp)** — 離線 Cayley-SGD 正交旋轉（$R_1 / R_2$）與暫存器級 `FWHT-64` 去相關變換，徹底抑制活化離群值以支撐 `INT8×INT8` `W4A8` 高保真預填。
- **[`AWQ`](https://github.com/mit-han-lab/llm-awq)** 與 **[`DuQuant`](https://github.com/Hsu1023/DuQuant)** — 活化感知通道平滑思想，離線遷移至耦合投影與正規化權重（零執行期開銷）。
- **[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** 與 **`MACaQ`** — 旋轉域 Hessian 誤差補償與模擬 `INT8` 活化的離散座標閉迴路微調，構成 `encoder/` `mivfp4`/`mivfp4e` 核心管線。
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**、**[`SageAttention2`（`Sage2`）](https://github.com/thu-ml/SageAttention)**、**[`MInference`](https://github.com/microsoft/MInference)** 與 **[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** — 分塊 NAX 分頁預填注意力、`INT8` QK + `FP16` PV 量化、垂直斜線動態區塊稀疏（256K 預填提速 `3.26×` 且保持 `100%` NIAH）以及非前綴 RAG 選區重算。
- **[`Gated DeltaNet`（`GDN`）](https://arxiv.org/abs/2412.06464)** 與 **[`Flash Linear Attention`（`FLA`）](https://github.com/fla-org/flash-linear-attention)** — 分塊 WY 形式線性注意力 NAX 預填核心（`gdn_chunk_nax`）與單命令緩衝區 GPU UMA 狀態續算。
