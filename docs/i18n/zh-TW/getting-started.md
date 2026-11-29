[English](../../getting-started.md) | [简体中文](../zh-CN/getting-started.md) | **繁體中文** | [日本語](../ja/getting-started.md) | [한국어](../ko/getting-started.md) | [Español](../es/getting-started.md) | [Français](../fr/getting-started.md) | [Deutsch](../de/getting-started.md)

# 快速上手與組態

本文說明如何編譯零 MLX 的 `miv/` 核心與獨立 `serve/` 伺服器、使用 `packer/` 檢測與打包 `.miv` 權重、使用 `encoder/` 量化 `mivfp4`/`mivfp4e` 權重、建置獨立 macOS 桌面應用程式 `MIV.app`（`miv-app/`）、接入 `oMLX-extend`、設定 `serve/config/ninfer-metal.toml`，以及呼叫底層 CLI 與常駐程式。如果使用 `oMLX` macOS 應用程式，亦可先參考 **[`oMLX-extend` 視覺化上手指南](omlx-extend-guide.md)**。

---

## 環境需求

| 模式 | 硬體 | 系統與工具鏈 |
|---|---|---|
| **執行期（預編譯套件 / `MIV.app`）** | Apple M5 / M5 Pro / M5 Max / M5 Ultra（`MTLGPUFamilyApple10+`） | `macOS 27+`（`miv/` 與 `serve/` 零 Xcode、Python、MLX 或 Homebrew 相依） |
| **原始碼編譯** | Apple Silicon（`arm64`） | `macOS 27+`、`Xcode 27+`（macOS 27 SDK）、`CMake 3.27+`、`Ninja`（建置 `miv-app/` 另需 `uv`） |

---

## 1. 編譯 `miv/` 核心與 `serve/` 獨立伺服器（零 MLX / 零 Python）

根目錄 [`CMakeLists.txt`](../../../CMakeLists.txt) 分別建置 `miv/`（靜態執行期、預先編譯 Metal 4 `.metallib` 著色器、`mseries_backendd`、`m5rt_runner`、探針）與 `serve/`（含內嵌 `/` 網頁主控台的 `ninfer-metal-serve`）：

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer

cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOMLX_M5_BUILD_NAX_METALLIB=ON \
  -DOMLX_M5_BUILD_MLX_LEGACY_SMOKE=OFF \
  -DOMLX_M5_BUILD_PROBES=ON \
  -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release

# 驗證獨立伺服器與 Sidecar 常駐程式版本
./build/release/serve/ninfer-metal-serve --version
./build/release/miv/mseries_backendd --version

# 執行 CTest 測試套件
ctest --test-dir build/release --output-on-failure
```

如需同步編譯選用的 `omlx_m5_native` Python 擴充模組，附加 `-DOMLX_M5_BUILD_PYTHON=ON -DPython_EXECUTABLE=<path-to-python-with-nanobind>`。開發預設見 [`CMakePresets.json`](../../../CMakePresets.json)。

---

## 2. 權重檢測、打包（`packer/`）與編碼量化（`encoder/`）

### 2.1 雙層相容性檢測器（`packer/m5_artifact.py inspect-source`）

在轉換前執行 `< 5 ms` 僅讀取標頭的檢測器，直接確認模型能否打包執行：

```bash
python3 packer/m5_artifact.py inspect-source --source /path/to/model --json
```

檢測器依序執行 Layer 1（拓撲與幾何閘控）與 Layer 2（逐張量量化規劃及 VLM 非文字剝離），輸出 `"eligible": true` 或精確 `blocker_code`。

### 2.2 打包重排既有模型（`packer/m5_artifact.py convert`）

一次性將 `oQ` Affine（`q3–q8`、`g64/g128`）、`MXFP4`（`E2M1 × UE8M0`）、`BF16`/`FP16`、`DFlash2` 與嵌入式 `MTP` 預先重排為單副本 `.miv` v2 容器：

```bash
python3 packer/m5_artifact.py convert \
  --source <model_dir> \
  --output <model_dir>/model.miv \
  --source-repo <repo_id> \
  --nax-pretile
```

### 2.3 無損轉碼 `MXFP4` / `NVFP4` 或編碼 `BF16` / `FP16` / `FP8`（`encoder/`）

- **`MXFP4` / `NVFP4` → `mivfp4_e2m1`（`4.50 bpw`，秒級無損／高保真直轉）**：
  ```bash
  python3 packer/m5_artifact.py transcode-mivfp4 \
    --source <mxfp4_or_nvfp4_dir> \
    --output <output_dir>/model.miv \
    --source-repo <repo_id>
  ```
- **`BF16` / `FP16` / `FP8` → `mivfp4e`（`~4.7 bpw`，建議）或 `mivfp4`（`4.50 bpw`）**：
  ```bash
  python3 encoder/m5_mivfp4_quantize.py \
    --source <bf16_fp16_or_fp8_dir> \
    --output-dir <output_dir> \
    --tier mivfp4e \
    --preset balanced
  ```
- **`oQ` 系列（`oQ3–oQ8` / `oQ4e`）**：嚴禁二次有損轉 `mivfp4`（觸發 `[oq_requant_forbidden]`），請直接使用 `packer/m5_artifact.py convert --nax-pretile` 重排為原生 `oq_nax_lane_g64_v2`（實測 `161–167 TF`）。

> 舊路徑 `miv/tools/m5_artifact.py` 與 `miv/tools/m5_mivfp4_quantize.py` 均保留薄相容轉發墊片。

---

## 3. 潔淨室 Mac 發行套件

```bash
python3 miv/tools/build_m5_release.py \
  --build-dir build/release \
  --version miv-v0.05 \
  --output-dir dist \
  --allow-no-python
```

產生 `dist/ninfer-metal-miv-v0.05-macos27-arm64.tar.gz`（含 `.sha256`、`provider.json`、`latest.json`）並對所有 Mach-O 二進位檔執行 `otool -L` 稽核（僅連結 Apple 系統框架），解壓後執行 `install.sh` 即可原子切換 `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/current -> versions/miv-v0.05/`。

---

## 4. 使用 `serve/` 獨立執行（`ninfer-metal-serve`）

`ninfer-metal-serve` 直接連結 `libomlx_m5_core_runtime.a`，在同一連接埠提供 OpenAI HTTP/SSE 介面與根路徑 `/` 離線網頁主控台，並支援平行託管程序內 `miv` 與外部路徑 B SPI v2 微核心。

### 一鍵啟動

```bash
# 預設連接埠 8080（避開 oMLX 的 8000），自動載入共用組態 serve/config/ninfer-metal.toml
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# 省略目錄時自動拾取 ./models 或 oMLX 目錄下的首個 .miv 模型
./serve/scripts/start_ninfer_serve.sh

# 透過指令列覆寫任意預填 / KV / 推測 / LoRA 開關
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B \
  --port 8080 \
  --max-context 262144 \
  --kv-dtype affine4_g128 \
  --prefill-linear-mode auto \
  --prefill-attention-mode sage2 \
  --prefill-sparse-minference on \
  --prefill-ane-mode auto \
  --lora /path/to/adapter --lora-mode merge
```

### 多微核心平行託管（`--providers-dir` / `[[models]]`）

```bash
./build/release/serve/ninfer-metal-serve \
  --providers-dir "$HOME/Library/Application Support/oMLX/Providers" \
  --model-dir /path/to/Qwen3.8-27B \
  --model-dir /path/to/Llama-3.3-70B-Instruct \
  --memory-budget-gb 128
```

### HTTP 介面

| 介面 | 行為 |
|---|---|
| `GET /` | 內嵌離線 MIV 網頁主控台 |
| `GET /health` | 就緒狀態 JSON（`status`、`model`、`models[]`、`gpu_contended`、`memory_budget_bytes`、`version`） |
| `GET /metrics` | Prometheus 指標（總計 + 按 `model`/`provider`/`backend_mode` 明細與 UMA／快取統計） |
| `GET /v1/models`、`GET /v1/models/:id` | OpenAI 模型目錄（含 `max_model_len`、`provider_id`、`backend_mode`、LoRA 與預填遙測） |
| `POST /v1/chat/completions` | 同步 JSON 與串流 SSE、`<think>` 拆入 `reasoning_content`、Qwen XML/JSON `<tool_call>` 解析、`stop`、`usage` |
| `POST /v1/completions` | 原始文字補全（同步 JSON 與串流 SSE） |

---

## 5. 建置並執行獨立桌面應用程式 `MIV.app`（`miv-app/`）

`miv-app/` 建置自包含的 SwiftUI macOS 應用程式，內嵌 `ninfer-metal-serve`、預先編譯的 `.metallib` 著色器、模型下載器、`oQ` 與 `MIVFP4`/`MIVFP4e` 量化工作台及 16 項沙盒準確率／上下文評測：

```bash
./miv-app/build-app.sh
open dist/MIV.app
```

在「服務設定」中選擇模型庫目錄或外部 `ninfer-metal.toml` 即可啟動隨附核心，也可連線既有服務；在模型核心設定中點擊 **「全速預填（GPU + ANE）」** 一鍵預設即可同時開啟 `W4A8`（`auto`）+ `Sage2` + `MInference` + Dual-ANE `auto`。

---

## 6. 搭配 `oMLX-extend` 共存執行（`omlx-extend/` + `omlx/`）

```bash
# 驗證 Provider SPI v2 修補與上游 jundot/omlx v0.8.4 對齊
./omlx-extend/scripts/apply_spi_patch.sh --omlx-dir ./omlx --check-only

# 三方合併同步上游 oMLX 版本
./omlx-extend/scripts/sync_omlx.sh

# 建置可拖曳安裝的 oMLX-extend DMG
./omlx-extend/scripts/build_omlx_extend_dmg.sh
```

安裝 `io.ninfer.metal/current/` 後，`oMLX-extend` 自動探索 **`miv 核心後端`**（`mseries_backendd`），已適配 `.miv` 模型以 O(1) 自動路由，未適配模型維持原版 MLX 執行不變，介面直接提供 4 檔 `prefill_ane_mode`、`W4A8`/`Sage2`/`MInference`/`CacheBlend` 開關、`MIVFP4` 量化面板與一鍵 **「全速預填（GPU + ANE）」** 預設。

---

## 7. 共用組態（`serve/config/ninfer-metal.toml`）

獨立 `ninfer-metal-serve` 與 `oMLX-extend` 共用 [`serve/config/ninfer-metal.toml`](../../../serve/config/ninfer-metal.toml)（`omlx-extend/config/` 透過相對符號連結重用，零重複維護）。自動搜尋優先順序：

1. `$NINFER_METAL_CONFIG`
2. `./ninfer-metal.toml`
3. `~/.config/ninfer-metal/ninfer-metal.toml`
4. `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/current/config/ninfer-metal.toml`
5. `<exe_dir>/../config/ninfer-metal.toml`
6. `<repo_root>/serve/config/ninfer-metal.toml`

### 核心組態項目

| 鍵名 | 組態節 | 取值 | 說明 |
|---|---|---|---|
| `host` / `port` / `api_key` | `[server]` | `"127.0.0.1"`、`8080`、`""` | 獨立 HTTP/SSE 伺服器參數（AF_UNIX Sidecar 模式略過） |
| `providers_dir` / `memory_budget_gb` | `[server]` | 路徑陣列，浮點數（GiB） | 路徑 B SPI v2 根目錄與總 UMA 記憶體上限（預設實體記憶體 `81%`） |
| `max_concurrency` | `[engine]` | `1..8`（範本 `4`） | 多使用者並發批次槽位數（`B`/`C`） |
| `max_context` | `[engine]` | `1024..1048576`（範本 `262144`） | 上下文視窗長度（`L`，支援 `256K+`） |
| `kv_dtype` | `[engine]` | `"bf16"` \| `"affine4_g128"` | KV 快取儲存格式（`affine4_g128` 佔 `0.5625 B/val`，`0-ULP` 驗證） |
| `prefill_linear_mode` | `[engine]` | `"auto"` \| `"bf16"` \| `"w4a8"` | 預填線性層路線（`auto` 於 `mivfp4`/`mivfp4e` 自動啟用 `W4A8`，`oQ`/`MXFP4` 預設維持 `BF16`；解碼恆保精確 `W4A16`） |
| `prefill_attention_mode` | `[engine]` | `"exact_nax"` \| `"sage2"` | 預填注意力（`sage2` = `INT8` QK + `FP16` PV） |
| `prefill_sparse_minference` | `[engine]` | `true` \| `false` | 在 `sage2` 之上啟用垂直斜線動態區塊稀疏 |
| `prefill_cache_blend` | `[engine]` | `true` \| `false` | 非前綴 RAG KV 選區重算（`CacheBlend`） |
| `prefill_ane_mode` | `[engine]` | `"off"` \| `"auto"` \| `"compact_int8"` \| `"ultra_fp16_swiglu"` | Dual-ANE 2.0 協同（`auto` 於 Dense 啟用 80 核波次對齊 + 非同步 `gdn_z`、MoE 啟用共享專家卸載，並附帶金絲雀防回退閘控） |
| `rolling_prefix_cache` / `prefix_cache_gb` | `[engine]` | `bool`、`0..128` | 多輪滾動 UMA 前綴重用與 `<think>` 預解碼錨點復原 |
| `lora_adapter` / `lora_mode` | `[engine]` | 路徑、`"merge"` \| `"bypass"` | 原生 PEFT / `mlx-lm` LoRA（`merge` 載入期融合，`bypass` 執行期 `BF16` 熱切換） |
| `backend` / `draft_tokens` | `[speculative]` | `"auto"` \| `"none"` \| `"mtp"` \| `"dflash2"`、`0..7` | 推測解碼後端（`auto` 優先 `dflash2`，其次 `mtp`，否則 `none`） |
| `sampling_contract` | `[engine]` | `"position_coupled_v1"` \| `"legacy_rejection_v1"` | GPU 零回讀驗證契約（預設 `position_coupled_v1`） |

完整註解範本：[`serve/config/ninfer-metal.toml.example`](../../../serve/config/ninfer-metal.toml.example)。

---

## 8. 底層 CLI、常駐程式與 C++ 靜態函式庫（`miv/`）

1. **`m5rt_runner`** — 直接輸入 Token ID 的指令列執行器（單流、`B=1..8` 批次處理、`DFlash2`/`MTP`，輸出 NDJSON）：
   ```bash
   ./build/release/miv/m5rt_runner \
     --artifact /path/to/model.miv \
     --config /path/to/config.json \
     --prompt 151644,8948,198,2610,525,264 \
     --max-context 8192 --max-new-tokens 128
   ```
2. **`mseries_backendd`** — AF_UNIX NDJSON RPC v2 Sidecar 常駐程式（支援 `--describe`、`hello`、`load`、`submit`、`cancel`、`reload_lora`、`trim_cache`、`set_scheduler_hint`、`shutdown`）：
   ```bash
   ./build/release/miv/mseries_backendd --socket /tmp/ninfer-metal.sock --exit-on-disconnect
   ```
3. **`libomlx_m5_core_runtime.a`** — 透過 [`miv/include/omlx_m5/engine.h`](../../../miv/include/omlx_m5/engine.h) 直接嵌入 `omlx::m5::Engine`。
4. **`omlx_m5_native`** — 選用的 Nanobind Python 繫結（`-DOMLX_M5_BUILD_PYTHON=ON`）。
