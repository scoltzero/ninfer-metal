[English](../../architecture.md) | [简体中文](../zh-CN/architecture.md) | **繁體中文** | [日本語](../ja/architecture.md) | [한국어](../ko/architecture.md) | [Español](../es/architecture.md) | [Français](../fr/architecture.md) | [Deutsch](../de/architecture.md)

# 架構與多模型共存

`ninfer-metal` 在儲存庫根目錄清晰拆分為 **6 個獨立產物目錄**——**`packer/`**、**`encoder/`**、**`miv/`**、**`serve/`**、**`miv-app/`** 與 **`omlx-extend/`**（並列保留上游同步的 `omlx/`），統一收斂至單副本 `.miv` v2/v2.1 權重容器與純 C++20 / Objective-C++ / Metal 4 NAX + Dual-ANE 推論核心（`miv/`，`libomlx_m5_core_runtime.a`）。

---

## 系統拓撲（6 大產物與雙模式宿主）

```mermaid
flowchart LR
    subgraph Prep["離線權重工具鏈 (Python)"]
        Packer["packer/m5_artifact.py<br/>雙層檢測器 · NAX 預先重排<br/>MXFP4/NVFP4 無損轉碼"]
        Encoder["encoder/m5_mivfp4_quantize.py<br/>SpinQuant · AWQ · FWHT-64<br/>GPTQ/LDLQ · Sim-A8 MACaQ"]
    end

    subgraph Desktop["獨立桌面端 (miv-app/)"]
        MivApp["MIV.app (SwiftUI macOS)<br/>隨附核心 · 量化工作台 · 評測"]
    end

    subgraph ServeHost["獨立伺服器 (serve/)"]
        Serve["ninfer-metal-serve (C++20)<br/>HTTP/SSE · 網頁主控台 (/) · BPE · Jinja<br/>&lt;think&gt; &amp; &lt;tool_call&gt; 解析"]
        MultiHost["MultiModelHost + ProviderRegistry<br/>O(1) 路由 · UMA 預算 · gpu_contended"]
        InProc["LocalEngineBackend (程序內)"]
        UdsClient["UdsSidecarBackend (SPI v2)"]
    end

    subgraph Host["oMLX-extend (omlx-extend/ + omlx/ v0.8.4)"]
        Router["O(1) 自動模型路由<br/>detect_adapted()"]
        Stock["Stock oMLX MLX<br/>(未適配模型原樣執行)"]
        Enforcer["ProcessMemoryEnforcer<br/>&amp; EnginePool"]
    end

    subgraph Core["MIV 核心 (miv/ · 零 MLX · 零 Python)"]
        Daemon["mseries_backendd<br/>AF_UNIX NDJSON RPC v2"]
        Runtime["libomlx_m5_core_runtime.a<br/>三態 NAX/QMV · Dual-ANE 2.0<br/>Sage2+MInf · CacheBlend · LoRA"]
    end

    subgraph PathB["路徑 B 微核心 (Providers/*/current/provider.json)"]
        SidecarB["外部 SPI v2 常駐程式<br/>(MLA / Gemma / 自訂核心)"]
    end

    Packer -- ".miv v2/v2.1" --> Runtime
    Encoder -- "mivfp4 / mivfp4e" --> Packer
    MivApp -- "HTTP/SSE + 本機工具" --> Serve
    Serve --> MultiHost
    MultiHost --> InProc --> Runtime
    MultiHost --> UdsClient -- "AF_UNIX SPI v2" --> SidecarB
    Router -- "無 .miv" --> Stock
    Router -- "命中 .miv / 自動重排" --> Daemon --> Runtime
    Router -- "命中路徑 B 清單" --> SidecarB
    Enforcer -- "memory_budget / trim_cache / 爭用提示" --> Daemon
    Enforcer --> SidecarB
```

---

## 1. 離線權重工具鏈（`packer/` + `encoder/`）

- **`packer/m5_artifact.py`**：提供 `< 5 ms` 僅讀取標頭的**雙層相容性檢測器**（`inspect-source`）、VLM 非文字張量剝離、單副本 NAX 磚塊／通道預先重排（`oq_nax_lane_g64_v2`、`mx_nax_tiled_bk128_v1`、`mivfp4_nax_lane_g64_v2`、`direct_bf16_v1` / `direct_f16_v1`）、`DFlash2` / `MTP` 打包以及 `MXFP4` / `NVFP4` 秒級無損轉碼。
- **`encoder/m5_mivfp4_quantize.py`**：鎖定 `BF16` / `FP16` / `FP8` 來源權重的五級硬體協同離線量化管線（SpinQuant $R_1/R_2$ 同步吸收 `DFlash2.fc`/`MTP.fc` → AWQ/DuQuant 通道平滑 → Canonical Pad-on-Pack 64 對齊 + `FWHT-64` → 旋轉域 GPTQ/LDLQ → Simulated-A8 `MACaQ`），輸出 `mivfp4`（`4.50 bpw`）或 `mivfp4e`（`~4.7 bpw`，敏感層自動保留 `oq_affine_q8_g64_bf16_v1`）。對現成 `oQ` 系列執行 `[oq_requant_forbidden]` 防呆保護，引導直接走 `packer/` 原生重排。

---

## 2. 三態 Metal 4 NAX 與 Dual-ANE 2.0 引擎（`miv/`）

單份 `mmap` 常駐的 `.miv` 權重零執行期重排（`1.0×` 佔用），自適應餵滿 Apple M5 Ultra 三條實體極限鏈路，且全部預填著色器達成 **`0 B` 暫存器溢位**（W4A8 TG SRAM `<= 10 KiB`，滿 3 TGs/core 常駐）：

1. **單流／雙流純 Decode（`M = 1..2`，`992 GB/s` 頻寬受限）**：合併 `uint4` 記憶體存取的 `SIMD QMV`（`pretiled_qmv_*_t1/m2`），融合 RMSNorm 與兩階段 GPU Argmax。
2. **推測驗證與小並發（`M = 4..16`）**：`BM=8` `W4A16` NAX（`SK=8`）驅動 `Native MTP` 與 `DFlash2`（含 8-SG 協作草稿注意力與 `retain_frontier` 環形 KV 重用），與 `T=1` 達成嚴格 **`0-ULP` 一致**。
3. **預填與大批次處理（`M >= 32`，算力受限）**：
   - **Zero-LUT / Zero-DRAM `INT8×INT8` `W4A8` NAX**（M5 Ultra 實測 `150–167 TF`，`0 B` 溢位）：零均值 `mivfp4` 省去活化總和 `ra` 緩衝區（`8.50 KiB` SRAM）；`128t BM=64 SWI8` Mode B 融合 Gate+Up+SwiGLU+FWHT-64+A8，徹底消除中間活化寫回 DRAM（`-4.56 GiB/chunk`）。
   - **長上下文注意力與線性注意力堆疊**：`2-SG NAX Split-KV`（`0-ULP` `affine4_g128`）、`Sage2`（`INT8` QK + `FP16` PV）、`MInference` 動態區塊稀疏（256K 提速 `3.26×`，`100%` NIAH）、`CacheBlend` 非前綴 RAG 選區重算與 `gdn_chunk_nax` WY 形式線性注意力。
   - **Dual-ANE 2.0 協同（`ane_dual_offload.mm`）**：支援非 FWHT `mivfp4` `0-ULP` 對稱 `G=64 INT8` 直提、`skip_ra` 零均值解包、80 核整波次削尾（`17,408 -> 15,360 GPU + 2,048 Dual-ANE`）、Dense 跨階段非同步 `gdn_z` 重疊、MoE `MoeSharedExpertFfn` 共享專家卸載，以及自我校準金絲雀保護（`ane_cal_v3_p31`）。
   - **記憶體安全、滾動前綴與 LoRA**：`< 2 GiB` Compute ICB + 雙緩衝 `ar_pipe_[2]`、`QwenUmaContinuation` 單 CB 快照復原（`0.22–1.62 ms`）、`<think>` 預解碼錨點（10 輪 UMA 增量 `+0.02 MB`）、雙模 PEFT/`mlx-lm` LoRA（`merge` + `bypass` 熱切換）與嚴格依 SKU 隔離的校準檔案（`64-GPU` / `80-GPU`）。

---

## 3. 獨立伺服器（`serve/`）與桌面應用程式（`miv-app/`）

- **`serve/ninfer-metal-serve`**：單一 Mach-O C++20 二進位檔（`cpp-httplib`、`tomlplusplus`、`utf8proc` BPE 分詞、`llama-jinja` 範本、串流 `<think>` 與 Qwen XML/JSON `<tool_call>` 解析、內嵌 `/` 網頁主控台）。`ProviderRegistry` + `MultiModelHost` 在同一連接埠（預設 `8080`）平行託管程序內 `miv` 與外部路徑 B SPI v2 常駐程式，統一執行 UMA 上限與 `gpu_contended` 排程。
- **`miv-app/`（`MIV.app`）**：自包含 SwiftUI macOS 桌面應用程式，將 `ninfer-metal-serve`、`.metallib` 著色器、可重定位 Python 工具鏈（下載、`oQ` 與 `MIVFP4`/`MIVFP4e` 量化工作台、16 項沙盒評測）與監控台封裝為單一 `.app`。

---

## 4. `oMLX-extend` Provider SPI v2 與 UMA 共存（`omlx-extend/` + `omlx/`）

- **O(1) 自動路由**：`detect_adapted(model_dir)` 在 `< 1 ms` 內檢查 `.miv` / `.omlxm5`（或可自動重排權重）且不啟動子程序；未適配模型 100% 維持 Stock MLX，已適配模型隨時可透過 `external_engine: "stock"` 切回原版 MLX。
- **UMA 協調（Protocol v2）**：`ProcessMemoryEnforcer` 下發 `memory_budget_bytes` 硬上限（計入 `lora_buffer_bytes`），承壓時在 `<= 100 ms` 內觸發 `trim_cache` 回收未固定前綴，並在 MLX 與 Sidecar 並發推論時下發 `set_scheduler_hint(gpu_contended=true/false)`。各 Sidecar 隔離於獨立程序群組與私有 `AF_UNIX` 套接字中。
- **原子符號連結熱更新**：發行套件並列解壓至 `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/versions/<tag>/`，透過原子替換 `current` 符號連結即時切換與回滾，絕不修改 oMLX Python 環境。

---

## 5. Monorepo 發行軌道

| 軌道 | 對應目錄 | 標籤格式 | 工作流程 |
|---|---|---|---|
| **核心 + 伺服器 + 工具鏈** | `miv/`、`serve/`、`packer/`、`encoder/` | `miv-v0.05`（`<codename>-vX.YZ`） | [`.github/workflows/release-ninfer-metal.yml`](../../../.github/workflows/release-ninfer-metal.yml) |
| **`oMLX-extend` 宿主** | `omlx-extend/` + `omlx/` | `omlx-extend-vX.Y.Z` / `-mixN` | [`.github/workflows/sync-omlx-extend.yml`](../../../.github/workflows/sync-omlx-extend.yml) |
| **獨立桌面 App** | `miv-app/` | `./miv-app/build-app.sh` | 獨立 macOS `.app` 產物 |

---

## 深入參考文件

- [`v0.05` `mivfp4` / `mivfp4e` 與 Dual-ANE 2.0 規範](../../roadmap/v0.05-mivfp4-native-plan.md)
- [移植架構規範 v2](../../backend/ninfer-m5-porting-architecture-v2.md) · [`.miv` 容器規範 v1](../../backend/artifact-format-v1.md) · [派發契約 v1](../../backend/dispatch-contract-v1.md)
- [軟硬體邊界規範 v1](../../foundations/hardware-software-boundaries-v1.md) · [核心認證標準](../../standards/core-certification-standard.md)
