[English](../../architecture.md) | **简体中文** | [繁體中文](../zh-TW/architecture.md) | [日本語](../ja/architecture.md) | [한국어](../ko/architecture.md) | [Español](../es/architecture.md) | [Français](../fr/architecture.md) | [Deutsch](../de/architecture.md)

# 架构与多模型共存

`ninfer-metal` 在仓库根目录清晰拆分为 **6 个独立产物目录**——**`packer/`**、**`encoder/`**、**`miv/`**、**`serve/`**、**`miv-app/`** 与 **`omlx-extend/`**（并列保留上游同步的 `omlx/`），统一收敛到单副本 `.miv` v2/v2.1 权重容器与纯 C++20 / Objective-C++ / Metal 4 NAX + Dual-ANE 推理核心（`miv/`，`libomlx_m5_core_runtime.a`）。

---

## 系统拓扑（6 大产物与双模式宿主）

```mermaid
flowchart LR
    subgraph Prep["离线权重工具链 (Python)"]
        Packer["packer/m5_artifact.py<br/>双层检测器 · NAX 预重排<br/>MXFP4/NVFP4 无损转码"]
        Encoder["encoder/m5_mivfp4_quantize.py<br/>SpinQuant · AWQ · FWHT-64<br/>GPTQ/LDLQ · Sim-A8 MACaQ"]
    end

    subgraph Desktop["独立桌面端 (miv-app/)"]
        MivApp["MIV.app (SwiftUI macOS)<br/>随包核心 · KV 加速界面<br/>量化工作台 · 评测"]
    end

    subgraph ServeHost["独立服务 (serve/)"]
        Serve["ninfer-metal-serve (C++20)<br/>HTTP/SSE · 网页控制台 (/) · BPE · Jinja<br/>&lt;think&gt; &amp; &lt;tool_call&gt; 解析"]
        MultiHost["MultiModelHost + ProviderRegistry<br/>O(1) 路由 · UMA 预算 · gpu_contended"]
        InProc["LocalEngineBackend (进程内)"]
        UdsClient["UdsSidecarBackend (SPI v2)"]
    end

    subgraph Host["oMLX-extend (历史归档宿主)"]
        Router["O(1) 自动模型路由<br/>detect_adapted()"]
        Stock["Stock oMLX MLX<br/>(未适配模型原样运行)"]
        Enforcer["ProcessMemoryEnforcer<br/>&amp; EnginePool"]
    end

    subgraph Core["MIV 核心 (miv/ · 零 MLX · 零 Python)"]
        Daemon["mseries_backendd<br/>AF_UNIX NDJSON RPC v2"]
        Runtime["libomlx_m5_core_runtime.a<br/>三态 NAX/QMV · Dual-ANE 2.0<br/>ActKV-Lite · KVMem NVMe · YaRN 1M"]
    end

    subgraph PathB["路径 B 微内核 (Providers/*/current/provider.json)"]
        SidecarB["外部 SPI v2 守护进程<br/>(MLA / Gemma / 自定义核心)"]
    end

    Packer -- ".miv v2/v2.1" --> Runtime
    Encoder -- "mivfp4 / mivfp4e" --> Packer
    MivApp -- "HTTP/SSE + 本地工具" --> Serve
    Serve --> MultiHost
    MultiHost --> InProc --> Runtime
    MultiHost --> UdsClient -- "AF_UNIX SPI v2" --> SidecarB
    Router -- "无 .miv" --> Stock
    Router -- "命中 .miv / 自动重排" --> Daemon --> Runtime
    Router -- "命中路径 B 清单" --> SidecarB
    Enforcer -- "memory_budget / trim_cache / 争用提示" --> Daemon
    Enforcer --> SidecarB
```

---

## 1. 离线权重工具链（`packer/` + `encoder/`）

- **`packer/m5_artifact.py`**：提供 `< 5 ms` 仅读头部的**双层兼容性检测器**（`inspect-source`）、VLM 非文本张量剥离、单副本 NAX 瓦片/通道预重排（`oq_nax_lane_g64_v2`、`mx_nax_tiled_bk128_v1`、`mivfp4_nax_lane_g64_v2`、`direct_bf16_v1` / `direct_f16_v1`）、`DFlash2` / `MTP` 打包以及 `MXFP4` / `NVFP4` 秒级无损转码。
- **`encoder/m5_mivfp4_quantize.py`**：面向 `BF16` / `FP16` / `FP8` 源权重的五级硬件协同离线量化管线（SpinQuant $R_1/R_2$ 同步吸收 `DFlash2.fc`/`MTP.fc` → AWQ/DuQuant 通道平滑 → Canonical Pad-on-Pack 64 对齐 + `FWHT-64` → 旋转域 GPTQ/LDLQ → Simulated-A8 `MACaQ`），输出 `mivfp4`（`4.50 bpw`）或 `mivfp4e`（`~4.7 bpw`，敏感层自动保留 `oq_affine_q8_g64_bf16_v1`）。对现成 `oQ` 系列执行 `[oq_requant_forbidden]` 防呆保护，引导直接走 `packer/` 原生重排。

---

## 2. 三态 Metal 4 NAX 与 Dual-ANE 2.0 引擎（`miv/`）

单份 `mmap` 常驻的 `.miv` 权重零运行时重排（`1.0×` 占用），自适应喂满 Apple M5 Ultra 三条物理极限链路，且全部预填着色器实现 **`0 B` 寄存器溢出**（W4A8 TG SRAM `<= 10 KiB`，满 3 TGs/core 驻留）：

1. **单流/双流纯 Decode（`M = 1..2`，`992 GB/s` 带宽受限）**：合并 `uint4` 访存的 `SIMD QMV`（`pretiled_qmv_*_t1/m2`），融合 RMSNorm 与两阶段 GPU Argmax。
2. **投机校验与小并发（`M = 4..16`）**：`BM=8` `W4A16` NAX（`SK=8`）驱动 `Native MTP` 与 `DFlash2`（含 8-SG 协作草稿注意力与 `retain_frontier` 环形 KV 复用），与 `T=1` 达成严格 **`0-ULP` 一致**。
3. **预填与大批处理（`M >= 32`，算力受限）**：
   - **Zero-LUT / Zero-DRAM `INT8×INT8` `W4A8` NAX**（M5 Ultra 实测 `150–167 TF`，`0 B` 溢出）：零均值 `mivfp4` 省去激活和 `ra` 缓冲（`8.50 KiB` SRAM）；`128t BM=64 SWI8` Mode B 融合 Gate+Up+SwiGLU+FWHT-64+A8，彻底消除中间激活写回 DRAM（`-4.56 GiB/chunk`）。
   - **长上下文注意力与线性注意力栈**：`2-SG NAX Split-KV`（`0-ULP` `affine4_g128`）、`Sage2`（`INT8` QK + `FP16` PV）、`MInference` 动态块稀疏（256K 提速 `3.26×`，`100%` NIAH）、`CacheBlend` 非前缀 RAG 选区重算与 `gdn_chunk_nax` WY 形式线性注意力。
   - **Dual-ANE 2.0 协同（`ane_dual_offload.mm`）**：支持非 FWHT `mivfp4` `0-ULP` 对称 `G=64 INT8` 直提、`skip_ra` 零均值解包、80 核整波次削尾（`17,408 -> 15,360 GPU + 2,048 Dual-ANE`）、Dense 跨阶段异步 `gdn_z` 重叠、MoE `MoeSharedExpertFfn` 共享专家卸载，以及自校准金丝雀保护（`ane_cal_v3_p31`）。
   - **内存安全、滚动前缀与 LoRA**：`< 2 GiB` Compute ICB + 双缓冲 `ar_pipe_[2]`、`QwenUmaContinuation` 单 CB 快照恢复（`0.22–1.62 ms`）、`<think>` 预解码锚点（10 轮 UMA 增量 `+0.02 MB`）、双模 PEFT/`mlx-lm` LoRA（`merge` + `bypass` 热切换）与严格按 SKU 隔离的校准档案（`64-GPU` / `80-GPU`）。

### 2.1 UMA 两级 KV 加速（`ActKV-Lite` + `KVMem`）与解耦流式预填

面向 Apple Silicon 统一内存架构，`miv/` 实现**严格两级 KV 层级（`Tier 1: MTLStorageModeShared UMA 活跃预算 B + 保留尾窗 R <-> Tier 2: NVMe SSD`）**，不引入冗余的 VRAM <-> HostRAM 搬运层（适用于 `miv/` 核心、`serve/` 与 `miv-app/`）：

- **三类模型架构适配器（`miv/include/omlx_m5/kv_accel.h`）**：基于 `config.json`（`layer_types`、`is_mla`）自动识别实例化，零硬编码模型名称分支：
  | 架构适配器（`kv_arch_adapter`） | 页级淘汰 / 召回范围 | 循环状态与特殊层处理 | 支持 KV 格式 |
  |---|---|---|---|
  | **`PureFullAttentionAdapter`**（`full_attention`） | 全层参与 P1 淘汰与 P2 页级召回 | 标准 `SharedPrefixCache`（含可选 MTP） | `bf16`、`affine4_g128` |
  | **`HybridGdnFullAttnAdapter`**（`hybrid_gdn_full_attn`） | 仅 `full_attention` 层参与页级淘汰/召回 | `linear_attention`（GDN）层 `exempt_from_eviction`，召回绝不回退 GDN 状态，P2 会话归档时作为 `uma_slab` 整体原子落盘/恢复 | `bf16`、`affine4_g128` |
  | **`MlaLatentAdapter`**（`mla_latent`） | 64-token 分页 `c_kv + k_pe` 潜变量页 | 未支持子路径安全回退 `off` 并返回规范 `kv_accel_inactive_reason` | `bf16` |
- **逻辑位置与活跃 KV 解耦**：严格拆分单调递增的 `logical_rope_tokens`（负责 RoPE 位置编码与序列计数）与物理驻留的 `active_kv_tokens`（负责物理页表紧缩），在淘汰、紧缩与冷页召回全程守恒 **Post-RoPE Key 存储不变量**。
- **P1 `ActKV-Lite`（UMA 内页级动态淘汰）**：
  - **GPU 观测窗口页评分（`omlx_m5_attention_page_score.metallib`）**：每层维护 40 行尾窗 Query 环形缓冲，通过 2-pass `simdgroup_half8x8` LSE 核在 GPU 侧完成页级重要性评分（`max_sram = 4,480 B`，`0 B` 溢出）及摘要刷新。
  - **衰减峰值 LRFU 与自适应预算**：融合衰减峰值 Action-Oriented LRFU（`actkv_lrfu_decay`，默认 `0.95`）、基于解码置信度的动态预算缩放（`actkv_adaptive_budget`）、起始 Sink 页保护（`actkv_sink_pages`，默认 `2` 页 = `128` token + Token-0 拆分）与近期尾窗保护（`actkv_reserve_tokens`，默认 `2,048`）。
  - **投机边界安全门控**：淘汰与冷召回仅在安全边界（`PrefillChunk`、`PrefillEnd`、`VerifyCommit`、`TurnBoundary`）执行，严格禁止在 `DraftVerifyInProgress` 期间触发。
- **P2 `KVMem`（NVMe 两级冷归档与语义召回）**：
  - **整会话归档（`SharedPrefixCache <-> NvmeKvTier`）**：多会话超出 `prefix_cache_gb` 时，将冷会话（Full-Attn KV + GDN `uma_slab` + MTP 检查点）经 CRC32 校验与原子写落盘至 NVMe，并按 `kvmem_disk_gb` 配额执行 LRU 淘汰。
  - **页级语义召回（`kvmem_actkv`）**：为每个落盘冷页在 UMA 中常驻极轻量的逐维 outward-rounded `int8` Key 包围盒（`ColdKvPageSummary`），在安全边界由多线程 ARM **NEON SDOT Quest** 筛选并按需召回最多 `kvmem_recall_top_pages`（默认 `16`）页冷 KV 回 UMA。
- **物理 / 逻辑 `KvPagePool` 解耦与 Chunked Prefill 流式淘汰**：将物理 UMA 页池容量（`kv_physical_pool_pages`）与逻辑上下文上限（`kv_logical_max_pages`）彻底解耦（M5 Ultra 1M 实测 `13.4×` 解耦，16 GiB M4 524K 实测 `78.8×` 解耦），在长预填的 `PrefillChunk` 边界流式淘汰/落盘，实现严格 `O(1)` 峰值内存与线性 `O(N)` 预填吞吐（M5 Ultra 512K→1M 稳定 `2,019–2,260 tok/s`）。

### 2.2 512K / 1M 超长上下文（分段 `Dynamic YaRN`、48-bit `2π` RoPE 与投机解码兼容）

- **分段 `Dynamic YaRN`（`rope_scaling_mode = "dynamic_yarn"`）**：依据当前序列长度 $L$ 与模型原生长度 `original_max_position_embeddings`（$L_0$，如 Qwen3.8 为 `262,144`）自动分档：
  - $L \le L_0$：强制 **`1.0×` 原生无损**（`rope_yarn_active = false`，与 `rope_scaling_mode = "off"` 达成 `0-ULP` 逐 token 一致）；
  - $L_0 < L \le 2 L_0$：自动切换 **`2.0×`**（`512K` 档）；
  - $2 L_0 < L \le 4 L_0$：自动切换 **`4.0×`**（`1M` 档；超出后按 `ceil(L / L_0)` 扩展）。
- **Partial-RoPE 与 48-bit `2π` 角度归约（`miv/kernels/rope_yarn_common.h`）**：
  - 严格仅对 `rotary_dim` 计算 NTK-by-parts 频段修正（Qwen3.8 上 `head_dim = 256, partial_rotary_factor = 0.25 → rotary_dim = 64`；MLA 上取 `qk_rope_head_dim`），将 YaRN 温度因子统一折入 Query / Softmax 缩放（`attn_scale_multiplier = mscale^2`，其中 $m = 0.1 \ln(\text{factor}) + 1.0$），保持 `cos`/`sin` 单位范数。
  - 将 `inv_freq / (2π)` 拆为约 48-bit 的 float-float 双份表示（`freq_over_2pi_hi` + `freq_over_2pi_lo`），并将 `uint32` 位置拆分为 10+11+11 位分段相乘，彻底免疫 Metal 4.0 `-ffast-math` 重结合，保障 `1,048,576+` 位置高频相位精度维持 `~1–2 ULP`。
- **跨档位缓存隔离**：确定性 64-bit `rope_scaling_tier_hash(mode, effective_factor)` 隔离 `SharedPrefixCache`、`NvmeKvTier` 与 `ColdKvPageSummary`，杜绝不同 YaRN 倍率下的 Post-RoPE KV 混用。
- **512K / 1M 投机解码协同（`Native MTP` 与 `DFlash2`）**：
  - **`Native MTP`**：直接继承当前 YaRN 频率表（`omlx_m5_mtp_qk_norm_rope_yarn`），支持解耦页池检查点恢复与 `< 2 GiB` Compute ICB 安全边界（M5 Ultra 1M Turn 2 实测 `138.3 tok/s`，接受率 `91.1%`）。
  - **`DFlash2`**：草稿 `2,048` 滑窗环形 KV 与主模型页池完全隔离，并在 `> 256K` 时执行**滑动窗口局部位置重锚定**（`omlx_m5_draft_cache_reanchor_rope`），将草稿 RoPE 位置始终约束在原生安全区间内（M5 Ultra 1M Turn 2 达 `160.6–171.3 tok/s`，36/36 NIAH 100%）。

---

## 3. 独立服务（`serve/`）与桌面应用（`miv-app/`）

- **`serve/ninfer-metal-serve`**：单 Mach-O C++20 二进制（`cpp-httplib`、`tomlplusplus`、`utf8proc` BPE 分词、`llama-jinja` 模板、流式 `<think>` 与 Qwen XML/JSON `<tool_call>` 解析、内嵌 `/` 网页控制台）。`ProviderRegistry` + `MultiModelHost` 在同一端口（默认 `8080`）并行托管进程内 `miv` 与外部路径 B SPI v2 守护进程，统一执行 UMA 上限与 `gpu_contended` 调度，并通过 `/v1/models`、`/health` 与 Prometheus `/metrics` 暴露完整的 KV 加速与 Dynamic YaRN 运行时遥测。
- **`miv-app/`（`MIV.app`）**：自包含 SwiftUI macOS 桌面应用，将 `ninfer-metal-serve`、`.metallib` 着色器、可重定位 Python 工具链（下载、`oQ` 与 `MIVFP4`/`MIVFP4e` 量化工作台、16 项沙箱评测）、单模型 **「KV 加速」** 子页（`256K / 512K / 1M` 一键预设与 `KvAccelRuntimeSection` 实时遥测）与监控台封装为单一 `.app`。

---

## 4. `oMLX-extend` Provider SPI v2 与 UMA 共存（`omlx-extend/` + `omlx/`）

- **O(1) 自动路由**：`detect_adapted(model_dir)` 在 `< 1 ms` 内检查 `.miv` / `.omlxm5`（或可自动重排权重）且不拉起子进程；未适配模型 100% 保持 Stock MLX，已适配模型随时可通过 `external_engine: "stock"` 切回原生 MLX。
- **UMA 协调（Protocol v2）**：`ProcessMemoryEnforcer` 下发 `memory_budget_bytes` 硬上限（计入 `lora_buffer_bytes`），承压时在 `<= 100 ms` 内触发 `trim_cache` 回收未固定前缀，并在 MLX 与 Sidecar 并发推理时下发 `set_scheduler_hint(gpu_contended=true/false)`。各 Sidecar 隔离在独立进程组与私有 `AF_UNIX` 套接字中。
- **原子符号链接热更新**：发布包并排解压至 `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/versions/<tag>/`，通过原子替换 `current` 软链即时切换与回滚，绝不修改 oMLX Python 环境。

---

## 5. Monorepo 发布轨道

| 轨道 | 对应目录 | 标签格式 | 工作流 |
|---|---|---|---|
| **核心 + 服务 + 工具链** | `miv/`、`serve/`、`packer/`、`encoder/` | `miv-v0.05`（`<codename>-vX.YZ`） | [`.github/workflows/release-ninfer-metal.yml`](../../../.github/workflows/release-ninfer-metal.yml) |
| **`oMLX-extend` 宿主** | `omlx-extend/` + `omlx/` | `omlx-extend-vX.Y.Z` / `-mixN` | [`.github/workflows/sync-omlx-extend.yml`](../../../.github/workflows/sync-omlx-extend.yml) |
| **独立桌面 App** | `miv-app/` | `./miv-app/build-app.sh` | 独立 macOS `.app` 产物 |

---

## 深入参考文档

- [KV 加速（`ActKV-Lite` / `KVMem`）与 512K / 1M 超长上下文基准报告](../../benchmarks/kv_accel_512k_1m_benchmarks.md) · [`v0.02+` KVMem-UMA 与 ActKV 工程方案](../../roadmap/v0.02-kvmem-actkv-plan.md)
- [`v0.05` `mivfp4` / `mivfp4e` 与 Dual-ANE 2.0 规范](../../roadmap/v0.05-mivfp4-native-plan.md)
- [移植架构规范 v2](../../backend/ninfer-m5-porting-architecture-v2.md) · [`.miv` 容器规范 v1](../../backend/artifact-format-v1.md) · [派发契约 v1](../../backend/dispatch-contract-v1.md)
- [软硬件边界规范 v1](../../foundations/hardware-software-boundaries-v1.md) · [核心认证标准](../../standards/core-certification-standard.md)
