[English](../../releases/miv-v0.05-changelog.md) | [简体中文](../zh-CN/miv-v0.05-changelog.md) | **繁體中文** | [日本語](../ja/miv-v0.05-changelog.md) | [한국어](../ko/miv-v0.05-changelog.md) | [Español](../es/miv-v0.05-changelog.md) | [Français](../fr/miv-v0.05-changelog.md) | [Deutsch](../de/miv-v0.05-changelog.md)

# `ninfer-metal` `miv-v0.05` 發行說明

> **核心與伺服器**：`ninfer-metal` `miv-v0.05`（`codename: miv` · `core_abi: 1` · `protocol_version: 2`）
> **獨立桌面端**：`MIV.app`（`miv-app/`，原生 SwiftUI macOS 應用程式，內嵌 `ninfer-metal-serve`、模型工具、量化工作台與評測）
> **配套宿主**：`oMLX-extend`（`omlx-extend/` 基於 `jundot/omlx` `v0.8.4`）
> **目標硬體**：Apple M5 / M5 Pro / M5 Max / M5 Ultra（`MTLGPUFamilyApple10+` + Dual-ANE），macOS 27+

`miv-v0.05` 全面整合 **Phase 3.1 `1K–256K` 預填加速堆疊**（`256K` 首字延遲提速 **`3.26×`**，實測子層 **`150–167 TF`**，`0 B` 溢位，`100%` 多針 NIAH）、**原生 `mivfp4` / `mivfp4e` 軟硬協同 4-bit 編碼與 Dual-ANE 2.0 協同**、**獨立 SwiftUI `MIV.app` 桌面應用程式**、**通用純注意力 GQA + MoE 拓撲支援**，以及**根目錄 6 大產物獨立拆倉**（`miv/`、`serve/`、`packer/`、`encoder/`、`miv-app/`、`omlx-extend/`）。

---

## 1. Apple M5 Ultra（`80-GPU / 256 GiB`）實測成績

### 1.1 單流解碼與 `0-ULP` 推測加速

![單流解碼與 0-ULP 推測加速](../../assets/charts/decode-speedup.svg)

- 純自回歸在全格式上領先原版 `oMLX 0.8.0`：`Qwen3.8-27B MXFP4` 達 **`64.63 tok/s`**（`+14.5%`）、`27B oQ4e` 達 **`54.03 tok/s`**（`+7.3%`）、`Qwen3.6-35B-A3B MXFP4` 達 **`216.44 tok/s`**（`+23.7%`）。
- 推測解碼將 `27B` 程式設計串流推升至 **`186.74 tok/s`**（`DFlash2`，`2.89×` AR）與 **`140.48 tok/s`**（`Native MTP`，較 oMLX MTP `103.28 tok/s` 提升 `+36.0%`），嚴格通過 `128/128` `0-ULP` 驗證。

### 1.2 `1K → 256K` 冷預填加速（Phase 3.1 實機驗收）

![1K 至 256K 冷預填吞吐量與 256K 首字延遲加速](../../assets/charts/prefill-scaling.svg)

- **Zero-LUT `B1_swar` MXFP4 + Zero-DRAM `128t BM=64 SWI8` Mode B**：徹底消除主機 LUT 繫結與 SwiGLU 中間活化寫回 DRAM（`-4.56 GiB/chunk`），實測 64 層 `T=16K` 有效算力達 `oQ4e` **`166.9 TF`** QKV / **`161.5 TF`** Mode-B SwiGLU / **`155.2 TF`** Down，以及 `MXFP4` **`154.5 TF`** QKV / **`150.1 TF`** Mode-B SwiGLU（`0 B` 溢位）。
- **`Qwen3.8-27B-oQ4e-mtp`（`model.v2.miv`）**：`32K` 達 **`2,831.7 tok/s`**（`11.53 s`），`256K` 冷預填 **`106.65 s`（`2,456.8 tok/s`，`246.2 eff. TF`）**——較 `v0.03 BF16`（`347.23 s`）提速 **`3.26×`**，峰值 UMA `23.29 GiB`。
- **`Qwen3.8-27B-mxfp4`（`model.v2.miv`）**：`32K` 達 **`2,715.4 tok/s`**（`12.02 s`），`256K` 冷預填 **`110.52 s`（`2,370.9 tok/s`）**——較 `v0.03 BF16`（`353.84 s`）提速 **`3.20×`**，峰值 UMA `19.35 GiB`。
- **精度與長文召回**：全部 `1K–256K` 檔位 **`192/192`（`100.0%`）** 同步 `10%/50%/90%` 多針 NIAH 通過，`4K`/`16K` Teacher-Forced PPL 位元級一致，`CacheBlend` 多跳 RAG QA **`24/24`（`100%`）** 通過。完整數據見 [Phase 3.1 驗收矩陣](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md)。

### 1.3 多使用者並發擴展（`B/C = 1..8`）

![多使用者並發擴展聚合吞吐量](../../assets/charts/concurrency-scaling.svg)

- `B=4` 下 `27B` 聚合吞吐量達 **`500.57 tok/s`**（`oQ4e DFlash2`）、**`496.60 tok/s`**（`MXFP4 DFlash2`）與 **`434.92 tok/s`**（`oQ4e MTP`），為原版 oMLX 的 **`2.93×–3.83×`**，全部槽位維持 `0-ULP`。
- `Qwen3.6-35B-A3B` 在 `B=8` 純 AR 擴展至 **`846.29 tok/s`** 視窗吞吐量（`+52.6%` vs oMLX，TTFT 提速 `4.16×`）。

### 1.4 `64K` 長上下文穩定與多輪滾動 UMA 前綴重用

![64K 長上下文穩定性與 affine4_g128 UMA 佔用](../../assets/charts/long-context-curve.svg)

![多輪對話滾動前綴重用與 Turn 1 至 Turn 10 平直記憶體曲線](../../assets/charts/multiturn-rolling.svg)

- `affine4_g128` 將 `64K` KV 佔用壓縮 **`71.8%`**（`4.00 → 1.13 GiB`），峰值 UMA 壓至 **`15.69 GiB`**（`-3.44 GiB`），`2K → 64K` AR 速度僅降 `-4.1%`（`58.92 tok/s`），真實文本 `DFlash2` 維持 `139.70 tok/s`（`0-ULP`）。
- 滾動 UMA 前綴重用（命中率 `> 92%`）結合 `<think>` 預解碼錨點，使 10 輪對話記憶體增量低至 **`+0.02 MB`**（`0` 驅逐），20K `<think>` 追問 TTFT 由 `~9.7 s` 降至 **`~0.25–0.30 s`**。

---

## 2. `miv-v0.05` 核心工程特性

1. **`mivfp4` / `mivfp4e` 軟硬協同編碼與三態核心**：
   - 雙模 `4.50 bpw` 碼表（`mivfp4_e2m1` 支援 `MXFP4`/`NVFP4` 無損／高保真直轉；`mivfp4_gauss` 支援 `BF16`/`FP16`/`FP8` 五級 SpinQuant + AWQ + `FWHT-64` + GPTQ/LDLQ + Simulated-A8 `MACaQ`），提供 `mivfp4e`（`~4.7 bpw`，敏感層自動提升 `oq_affine_q8_g64_bf16_v1`）。
   - 零均值對稱編碼徹底省去 `ra` 活化總和緩衝區（W4A8 TG SRAM `8.50 KiB`），單份 `.miv` 自適應路由 `M=1..2` QMV / `M=4..16` `0-ULP` `W4A16` NAX / `M>=32` `W4A8` NAX，並對 `oQ` 來源嚴格執行 `[oq_requant_forbidden]` 保護。
2. **Dual-ANE 2.0 協同**：
   - 非 FWHT `mivfp4` `0-ULP` 對稱 `G=64 INT8` 直提、`skip_ra` 零均值解包、80 核整波次對齊削尾（`17,408 -> 15,360 GPU + 2,048 Dual-ANE`）、Dense 跨階段非同步 `gdn_z` 重疊、MoE `MoeSharedExpertFfn` 共享專家卸載、`ane_cal_v3_p31` 自動閘控，並在 `MIV.app` 與 `oMLX-extend` 提供一鍵 **「全速預填（GPU + ANE）」** 預設。
3. **獨立 `MIV.app`（`miv-app/`）與 6 產物根拆倉**：
   - 交付原生 SwiftUI `MIV.app` 桌面端（內建 `ninfer-metal-serve`、網頁主控台、`oQ`/`MIVFP4` 量化工作台、16 項基準評測）。
   - 根目錄清晰分離為 `miv/`、`serve/`、`packer/`、`encoder/`、`miv-app/`、`omlx-extend/`（並列保留 `omlx/`）。
4. **通用架構能力與雙模 LoRA**：
   - 通用 `pure_gqa_swiglu` Dense / MoE 執行支援（`head_dim` 64/128/256、`2..256` 專家、選用 `q_norm`/`k_norm`、`attn_output_gate`、`shared_expert`、共享 `lm_head`、VLM 文字剝離），由 `< 5 ms` `packer/m5_artifact.py inspect-source` 直接判定。
   - 原生 PEFT / `mlx-lm` 雙模 LoRA（`merge` 載入融合 + `bypass` 執行期熱切換）。

---

## 3. 稽核與歷史基線

- **Apple10 四層 SRAM 與暫存器溢位稽核**：`15/15` `.metallib`、`2,656/2,656` AGX 審查 PSO（`icb=0/1`），W4A8 最大 TG SRAM `10,000 B <= 10,240 B`，**`max_spill_bytes = 0 B`**，`MTL_SHADER_VALIDATION=1` 通過。
- **潔淨室 Mac `otool -L` 稽核**：全部二進位檔（`ninfer-metal-serve`、`mseries_backendd`、`m5rt_runner`、探針）僅連結 Apple 系統框架與系統動態函式庫，零 Homebrew/Xcode/Python/MLX 執行期相依。
- **歷史版本**：[`miv-v0.02` 發行說明](../../releases/miv-v0.02-changelog.md) · [`miv-v0.01` 發行說明](miv-v0.01-changelog.md)。
