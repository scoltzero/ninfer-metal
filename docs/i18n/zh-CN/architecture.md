[English](../../architecture.md) | **简体中文** | [繁體中文](../zh-TW/architecture.md) | [日本語](../ja/architecture.md) | [한국어](../ko/architecture.md) | [Español](../es/architecture.md) | [Français](../fr/architecture.md) | [Deutsch](../de/architecture.md)

# 系统架构、微内核文件映射与版本演进

`ninfer-metal` 在仓库根目录拆分为 **5 个现役独立交付产物**——**`miv/`**、**`serve/`**、**`packer/`**、**`encoder/`** 与 **`miv-app/`**（历史 `omlx-extend/` 已归档于 `archive/omlx-extend-final`），统一收敛到单副本 `.miv` v2/v2.1 权重容器与面向 Apple M5 系列、**因模型架构与几何形态制宜**的纯 C++20 / Objective-C++ / Metal 4 NAX & Dual-ANE 核心运行时（`libomlx_m5_core_runtime.a`）。

---

## 1. 系统拓扑（`miv/` + SMG `serve/` + `miv-app/` + SPI v2）

```mermaid
flowchart LR
    subgraph Prep["离线权重工具链 (Python)"]
        Packer["packer/m5_artifact.py<br/>双层检测器 · NAX 预重排<br/>MXFP4/NVFP4 无损转码"]
        Encoder["encoder/m5_mivfp4_quantize.py<br/>SpinQuant · AWQ · FWHT-64<br/>GPTQ/LDLQ · Sim-A8 MACaQ"]
    end

    subgraph Desktop["独立桌面端 (miv-app/)"]
        MivApp["MIV.app (SwiftUI macOS)<br/>随包核心 · KV 加速界面<br/>量化工作台 · 客户端配置"]
    end

    subgraph ServeHost["独立服务 (serve/)"]
        Serve["ninfer-metal-serve<br/>内嵌 Rust SMG 网关<br/>OpenAI + Anthropic · 9-Harness<br/>L3 工具流规范化缓存"]
        MultiHost["MultiModelHost + ProviderRegistry<br/>O(1) 路由 · UMA 预算 · gpu_contended"]
        InProc["LocalEngineBackend (进程内)"]
        UdsClient["UdsSidecarBackend (SPI v2)"]
    end

    subgraph Core["MIV 核心 (miv/ · 零 MLX · 零 Python)"]
        Daemon["mseries_backendd<br/>AF_UNIX NDJSON RPC v2"]
        Runtime["libomlx_m5_core_runtime.a<br/>按架构与几何隔离的 Metal 4 NAX<br/>Dual-ANE 2.0 · ActKV-Lite · KVMem · YaRN 1M"]
    end

    subgraph PathB["Path B 并行微内核 (Providers/*/current/provider.json)"]
        SidecarB["外部 SPI v2 守护进程<br/>(MLA / Gemma / 自定义核心)"]
    end

    Packer -- ".miv v2/v2.1" --> Runtime
    Encoder -- "MIVFP4 / MIVFP4e" --> Packer
    MivApp -- "HTTP/SSE + 本地工具" --> Serve
    Serve --> MultiHost
    MultiHost --> InProc --> Runtime
    MultiHost --> UdsClient -- "AF_UNIX SPI v2" --> SidecarB
    Daemon --> Runtime
```

---

## 2. 架构版本演进史（`v0.0.1` → `v0.1.0` → `v0.2.0`）

| 版本 | 架构里程碑 | 新增微内核与系统能力 |
|---|---|---|
| **`v0.0.1`**<br>*(2026-11)* | 初代 Metal 4 NAX 裸金属底座 + **Arch-2（3:1 GDN + GQA）** | 零 Python/零 MLX C++20 运行时；`MXFP4` / `oQ` 合并 `SIMD QMV`；`W4A16` `0-ULP` 投机 Verify；`< 2 GiB` Compute ICB；`affine4_g128` 2-SG Split-KV；原生 `MTP` 与 `DFlash2`；初代 `oMLX-extend` Provider SPI v2 共存 |
| **`v0.1.0`**<br>*(2026-11)* | 全面解耦独立 + **Arch-1（通用纯 GQA Dense/MoE）** + **1M 两级内存** | 自研 **`MIVFP4` / `MIVFP4e`** 5 阶段离线编码器；`INT8×INT8` `W4A8`（`174.9 TF`）+ `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0；`ActKV-Lite + KVMem + Dynamic YaRN` 512K/1M 解耦页池；`Arch-4` MLA 适配底座；独立 `MIV.app` 与 `ninfer-metal-serve`（归档 `oMLX-extend`）；全库 4 层 `<= 16 KiB` SRAM / `0 B` AGX 溢出 CI 审计 |
| **`v0.2.0`**<br>*(当前主线)* | **Arch-3（GDN + QSA + 4-Stream HC + N-gram PLE）** + **几何物理隔离** + **SMG Rust 网关** | **`Arch-3a`（`Qwen3.8-Flash-Next`, `H=2560, R=320, 512×10`）** 与 **`Arch-3b`（`Qwen4-35B-A3B`, `H=2048, R=256, 256×8`）** 物理隔离并存（`qwen4_hc_projection.metal` vs `qwen4_hc_projection_h2048.metal`、`M<=8` vs `M=9..64` 分桶 `moe_nax`、双路线 `DFlash2` 抽头、`mmap` 并行 PLE 预取）；内嵌 Rust **Shepherd Model Gateway (`smg`)** 覆盖 9-Harness 协议兼容与 L3 工具流 `PostDecode` 零重算（原版 C++ `cpp-httplib` 网关完整留存于 `serve/legacy/`，不接入编译运行） |

---

## 3. 全量 `.cpp` / `.h` / `.metal` ↔ 计算架构映射总表

`miv/` 不按营销模型名称分类，而是按**底层计算架构与硬件几何形态**组织全部 C++ 调度文件（`miv/src/`）与 **57 个 Metal 着色器（`miv/kernels/`）**：

### 3.1 共享 Metal 4 NAX、内存与运行时底座（全架构复用）

| 职责分层 | `miv/src/` 宿主调度文件 | `miv/kernels/` 着色器与头文件 |
|---|---|---|
| **Metal 4 运行时、ICB 与观测** | `metal.mm`, `engine.cpp`, `native_backend.cpp`, `qwen_forward.cpp`, `qwen_program.cpp`, `qwen_memory.cpp`, `program.cpp`, `layer_schedule.cpp`, `dispatch.cpp`, `bounded_batch.cpp`, `execution_contract.cpp`, `capability.cpp`, `hw_counters.mm`, `gpu_arbiter.cpp`, `uma_memory_arbiter.cpp`, `memory_plan.cpp`, `topology_profile.cpp`, `model_config.cpp`, `artifact.cpp`, `safetensors.cpp`, `materialization.cpp`, `p11_tensor_view.cpp`, `state.cpp`, `round_cost.h`, `silicon_tuning.h` | `common_math.h`, `fp4_codec.h`, `fwht64.h`, `rope_yarn_common.h`, `icb_canary.metal`, `smoke.metal`, `bounded_batch.metal`, `qwen_ar.metal`, `qwen_forward.metal` |
| **三态线性原语（`T=1` QMV / `T=2..16` W4A16 / `T>=32` W4A8）** | `qmv.cpp`, `qmm_small_t.cpp`, `qmm_broad.cpp`, `projection.cpp`, `affine_lane.cpp`, `mxfp4_small_t.cpp`, `quantization.cpp`, `normalization.cpp`, `activation.cpp`, `vocab.cpp`, `position_sampling.cpp`, `w4a8_nax.h`, `w4a4_nax.h`, `affine_nax_cache.h`, `mxfp4_nax_cache.h`, `bf16_nax.h`, `nax_common.h`, `spinquant_r1_cache.h`, `reference.cpp` | `row_exact.metal`, `qmv_t1.metal`, `qmm_small_t.metal`, `qmm_broad.metal`, `quantized_matrix.metal`, `affine_lane.metal`, `affine_nax.metal`, `mxfp4_small_t.metal`, `mxfp4_nax.metal`, `mxfp4_tensorops.metal`, `bf16_nax.metal`, `w4a8_nax.metal`, `w4a4_nax.metal`, `p11_fp4_native.metal`, `rmsnorm_projection.metal`, `vocab.metal`, `position_sampling.metal`, `position_sampling_shared.h`, `reference_qmm.metal`, `nax_qmm_smoke.metal` |
| **分页 KV、前缀缓存、`ActKV-Lite` / `KVMem`、`CacheBlend`、`LoRA` 与 Dual-ANE 2.0** | `kv_page_pool.cpp`, `kv_arch_adapter.cpp`, `shared_prefix_cache.h`, `actkv_manager.cpp`, `nvme_kv_tier.cpp`, `chunk_blend_cache.cpp`, `lora.cpp`, `ane/` (`ane_dual_offload.mm`) | `attention_page_score.metal`, `cache_blend.metal`, `lora.metal`, `ane_pack_unpack.metal` |

### 3.2 按计算架构与几何隔离的专属微内核

| 计算架构 | 代表模型 | `miv/src/` 调度文件 | `miv/kernels/` 微内核文件 | 架构特化与几何隔离说明 |
|---|---|---|---|---|
| **Arch-1：纯注意力 GQA + SwiGLU** *（Dense & MoE）* | Qwen2.5 / Qwen3、Llama 3.x、Mistral / Mixtral | `attention.cpp`, `attention_nax.h`, `attention_sage2.h`, `mlp.cpp`, `moe.cpp`, `moe_nax.h` | `attention_nax_prefill.metal`, `attention_sage2.metal`, `attention_minference.metal`, `attention_affine4.metal`, `attention_split_kv.metal`, `attention_exact.metal`, `attention_contiguous_control.metal`, `attention_postprocess.metal`, `mlp.metal`, `moe.metal`, `moe_nax.metal`, `w4a8_moe_nax.metal`, `w4a4_moe_nax.metal` | 通用 `head_dim` 64/128/256、可选 QK-Norm 与输出门控、`2..256` 专家；`PureFullAttentionAdapter` |
| **Arch-2：3:1 GDN + GQA 混合架构** *（Dense & `256×8` MoE）* | **Qwen3.8-27B**、Qwen3.6（27B / 35B-A3B）、Qwen3.5 | `gdn.cpp`, `gdn_prefill.h`, `kv_arch_adapter.cpp`（`HybridGdnFullAttnAdapter`）+ Arch-1 栈 | `gdn_layer.metal`, `gdn_chunk_nax.metal`, `gdn_replay.metal`, `gdn_candidate_io.metal`, `gdn_candidate_io.h`, `gdn_prefill_candidates.metal` | WY 形式 `dv16_flex_c64`（`9.0 KiB`，全 M5 核数零尾波）；GDN 状态仅允许 FP32/FP16（禁 BF16）；GDN 层免 KV 淘汰，以 `uma_slab` 整体归档 |
| **Arch-3a：GDN + QSA + 4-Stream HC + PLE（`H=2560, R=320, 512×10`）** | **Qwen3.8-Flash-Next**（`180B-A6.04B`） | `qwen4_forward_ops.h`, `qwen4_mtp_ops.h`, `qwen4_index.h`, `qwen4_ple.cpp`, `moe_nax.h` | **`qwen4_hc_projection.metal`** *（`<2560, 320>` 独占）*, `qwen4_hc_ple.metal`, `qwen4_qsa.metal`, `qwen4_moe11.metal`, `moe_nax.metal`（`down_v2_r4` 640-TG）, `gdn_chunk_nax.metal` | 零回归独占 `<2560, 320>` HC 核（`MAX_ROWS=8` Verify、`(p.flags & 2u)` `inj_nax_v2`）、2-pass QSA 索引器 + `a8` 复用、`down_v2_r4`（640-TG, 68 GPR）、双槽并行 `mmap` PLE 预取、4-Stream HC 均值 DFlash2 捕获 |
| **Arch-3b：GDN + QSA + 4-Stream HC + PLE（`H=2048, R=256, 256×8`）** | **Qwen4-35B-A3B**（`35B-A3B`） | `qwen4_forward_ops.h`, `qwen4_mtp_ops.h`, `qwen4_index.h`, `qwen4_ple.cpp`, `moe_nax.h` | **`qwen4_hc_projection_h2048.metal`** *（`<2048, 256>` 80-TG 物理隔离）*, `qwen4_hc_ple.metal`, `qwen4_qsa.metal`（BF16 1L MTP `dot_qk`）, `moe_nax.metal`（`down_v2_r2_bt`, `M=9..64` 分桶 + `0-ULP` 内联路由缩放） | 物理隔离 `_h2048` 80-TG HC 核（`t <= 64` 8 行 `bt`）、精确 `(num_experts == 256 && h == 2048)` 门控分流 `M<=8` vs `M=9..64` + `RowExactPortableV1` 回退、SpecForge `L_i+1` post-PLE DFlash2 抽头 |
| **Arch-4：MLA 潜在注意力** | DeepSeek V3 / R1 / V3.2 *（开放 PR）* | `kv_arch_adapter.cpp`（`MlaLatentAdapter`） | `mla_attention.metal` | 64-token 分页 `c_kv + k_pe` 潜变量 KV 适配器与注意力着色器底座 |
| **Arch-S：投机草稿架构（`MTP` & `DFlash2`）** | 内嵌 `MTP`；`z-lab`、`RadixArk`、`incoai` `DFlash2` | `mtp_forward.cpp`, `dflash2.cpp`, `dflash2_program.cpp`, `dflash_forward.cpp`, `target_verify_gpu.cpp`, `spec_controller.h` | `mtp_forward.metal`, `dflash2_program.metal`, `dflash_forward.metal`, `target_verify_gpu.metal` | 零回读 `position_coupled_v1` 校验、8-SG `DFlash2` 草稿注意力（强制 `BF16` 草稿 KV，自动跳过内嵌 MTP 省 UMA）、双路线 Qwen4 抽头、`> 256K` YaRN 局部重锚定 |

---

## 4. 离线权重管线（`packer/` + `encoder/`）、两级 KV 与独立服务端

- **`packer/` + `encoder/`**：`< 5 ms` 双层兼容检测、VLM 非文本无损分区、`MIVFP4` / `MIVFP4e` 五阶段闭环编码（SpinQuant + AWQ + FWHT-64 + GPTQ/LDLQ + Simulated-A8 `MACaQ`，含 Qwen4 HC `(down, up)` 成对 Q8 回退与 `[oq_requant_forbidden]` 防呆）。
- **UMA 两级 KV（`ActKV-Lite` + `KVMem`）与分段 `Dynamic YaRN`**：严格两级 `UMA <-> NVMe SSD` 层级、逻辑/物理 `KvPagePool` 解耦、GPU 40 行尾窗评分（`0 B` 溢出）、ARM NEON SDOT Quest 冷页召回，以及免疫 `-ffast-math` 的 48-bit `2π` 分段 `Dynamic YaRN`（`<= 256K` `1.0×` 严格无损 / `512K` `2.0×` / `1M` `4.0×`）。
- **`serve/`（内嵌 Rust SMG 网关）与 `miv-app/`**：`ninfer-metal-serve` 直接链接 `libomlx_m5_core_runtime.a` 并内嵌 Rust **Shepherd Model Gateway (`smg`)**，提供 OpenAI & Anthropic 协议、9-Harness 兼容、统一 L3 工具流规范化缓存与 Path B SPI v2 多核并行托管；原版 C++ `cpp-httplib` 网关完整留存于 `serve/legacy/` 备查。

---

## 延伸阅读

- **[Apple M5 全系硅片优化手册 v3.0](../../silicon-guides/m5-series-optimization-playbook.md)** · **[跨 Agent 通用压榨 Skill (`skills/m5-silicon-squeeze`)](../../../skills/m5-silicon-squeeze/SKILL.md)**
- **[Microkernel Foundry 与内核编写规范](microkernel-foundry.md)** · **[核认证与准入标准 v3.0](../../standards/core-certification-standard.md)**
- **[快速入门与配置](getting-started.md)** · **[全景性能交互看板](../../benchmarks/dashboard.html)**
