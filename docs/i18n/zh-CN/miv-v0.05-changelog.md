[English](../../releases/miv-v0.05-changelog.md) | **简体中文** | [繁體中文](../zh-TW/miv-v0.05-changelog.md) | [日本語](../ja/miv-v0.05-changelog.md) | [한국어](../ko/miv-v0.05-changelog.md) | [Español](../es/miv-v0.05-changelog.md) | [Français](../fr/miv-v0.05-changelog.md) | [Deutsch](../de/miv-v0.05-changelog.md)

# `ninfer-metal` `miv-v0.05` 发布说明

> **核心与服务**：`ninfer-metal` `miv-v0.05`（`codename: miv` · `core_abi: 1` · `protocol_version: 2`）
> **独立桌面端**：`MIV.app`（`miv-app/`，原生 SwiftUI macOS 应用，内嵌 `ninfer-metal-serve`、模型工具、量化工作台与评测）
> **配套宿主**：`oMLX-extend`（`omlx-extend/` 基于 `jundot/omlx` `v0.8.4`）
> **目标硬件**：Apple M5 / M5 Pro / M5 Max / M5 Ultra（`MTLGPUFamilyApple10+` + Dual-ANE），macOS 27+

`miv-v0.05` 全面集成 **Phase 3.1 `1K–256K` 预填加速栈**（`256K` 首字延迟提速 **`3.26×`**，实测子层 **`150–167 TF`**，`0 B` 溢出，`100%` 多针 NIAH）、**原生 `mivfp4` / `mivfp4e` 软硬协同 4-bit 编码与 Dual-ANE 2.0 协同**、**独立 SwiftUI `MIV.app` 桌面应用**、**通用纯注意力 GQA + MoE 拓扑支持**，以及**根目录 6 大产物独立拆仓**（`miv/`、`serve/`、`packer/`、`encoder/`、`miv-app/`、`omlx-extend/`）。

---

## 1. Apple M5 Ultra（`80-GPU / 256 GiB`）实测成绩

### 1.1 单流解码与 `0-ULP` 投机加速

![单流解码与 0-ULP 投机加速](../../assets/charts/decode-speedup.svg)

- 纯自回归在全格式上领先原生 `oMLX 0.8.0`：`Qwen3.8-27B MXFP4` 达 **`64.63 tok/s`**（`+14.5%`）、`27B oQ4e` 达 **`54.03 tok/s`**（`+7.3%`）、`Qwen3.6-35B-A3B MXFP4` 达 **`216.44 tok/s`**（`+23.7%`）。
- 投机解码将 `27B` 编程流推至 **`186.74 tok/s`**（`DFlash2`，`2.89×` AR）与 **`140.48 tok/s`**（`Native MTP`，较 oMLX MTP `103.28 tok/s` 提升 `+36.0%`），严格通过 `128/128` `0-ULP` 校验。

### 1.2 `1K → 256K` 冷预填加速（Phase 3.1 实机验收）

![1K 至 256K 冷预填吞吐与 256K 首字延迟加速](../../assets/charts/prefill-scaling.svg)

- **Zero-LUT `B1_swar` MXFP4 + Zero-DRAM `128t BM=64 SWI8` Mode B**：彻底消除主机 LUT 绑定与 SwiGLU 中间激活写回 DRAM（`-4.56 GiB/chunk`），实测 64 层 `T=16K` 有效算力达 `oQ4e` **`166.9 TF`** QKV / **`161.5 TF`** Mode-B SwiGLU / **`155.2 TF`** Down，以及 `MXFP4` **`154.5 TF`** QKV / **`150.1 TF`** Mode-B SwiGLU（`0 B` 溢出）。
- **`Qwen3.8-27B-oQ4e-mtp`（`model.v2.miv`）**：`32K` 达 **`2,831.7 tok/s`**（`11.53 s`），`256K` 冷预填 **`106.65 s`（`2,456.8 tok/s`，`246.2 eff. TF`）**——较 `v0.03 BF16`（`347.23 s`）提速 **`3.26×`**，峰值 UMA `23.29 GiB`。
- **`Qwen3.8-27B-mxfp4`（`model.v2.miv`）**：`32K` 达 **`2,715.4 tok/s`**（`12.02 s`），`256K` 冷预填 **`110.52 s`（`2,370.9 tok/s`）**——较 `v0.03 BF16`（`353.84 s`）提速 **`3.20×`**，峰值 UMA `19.35 GiB`。
- **精度与长文召回**：全部 `1K–256K` 档位 **`192/192`（`100.0%`）** 同步 `10%/50%/90%` 多针 NIAH 通过，`4K`/`16K` Teacher-Forced PPL 位级一致，`CacheBlend` 多跳 RAG QA **`24/24`（`100%`）** 通过。完整数据见 [Phase 3.1 验收矩阵](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md)。

### 1.3 多用户并发扩展（`B/C = 1..8`）

![多用户并发扩展聚合吞吐](../../assets/charts/concurrency-scaling.svg)

- `B=4` 下 `27B` 聚合吞吐达 **`500.57 tok/s`**（`oQ4e DFlash2`）、**`496.60 tok/s`**（`MXFP4 DFlash2`）与 **`434.92 tok/s`**（`oQ4e MTP`），为原生 oMLX 的 **`2.93×–3.83×`**，全部槽位保持 `0-ULP`。
- `Qwen3.6-35B-A3B` 在 `B=8` 纯 AR 扩展至 **`846.29 tok/s`** 窗口吞吐（`+52.6%` vs oMLX，TTFT 提速 `4.16×`）。

### 1.4 `64K` 长上下文稳定与多轮滚动 UMA 前缀复用

![64K 长上下文稳定性与 affine4_g128 UMA 占用](../../assets/charts/long-context-curve.svg)

![多轮对话滚动前缀复用与 Turn 1 至 Turn 10 平直内存曲线](../../assets/charts/multiturn-rolling.svg)

- `affine4_g128` 将 `64K` KV 占用压缩 **`71.8%`**（`4.00 → 1.13 GiB`），峰值 UMA 压至 **`15.69 GiB`**（`-3.44 GiB`），`2K → 64K` AR 速度仅降 `-4.1%`（`58.92 tok/s`），真实文本 `DFlash2` 维持 `139.70 tok/s`（`0-ULP`）。
- 滚动 UMA 前缀复用（命中率 `> 92%`）结合 `<think>` 预解码锚点，使 10 轮对话内存增量低至 **`+0.02 MB`**（`0` 驱逐），20K `<think>` 追问 TTFT 由 `~9.7 s` 降至 **`~0.25–0.30 s`**。

---

## 2. `miv-v0.05` 核心工程特性

1. **`mivfp4` / `mivfp4e` 软硬协同编码与三态内核**：
   - 双模 `4.50 bpw` 码表（`mivfp4_e2m1` 支持 `MXFP4`/`NVFP4` 无损/高保真直转；`mivfp4_gauss` 支持 `BF16`/`FP16`/`FP8` 五级 SpinQuant + AWQ + `FWHT-64` + GPTQ/LDLQ + Simulated-A8 `MACaQ`），提供 `mivfp4e`（`~4.7 bpw`，敏感层自动提升 `oq_affine_q8_g64_bf16_v1`）。
   - 零均值对称编码彻底省去 `ra` 激活和缓冲（W4A8 TG SRAM `8.50 KiB`），单份 `.miv` 自适应路由 `M=1..2` QMV / `M=4..16` `0-ULP` `W4A16` NAX / `M>=32` `W4A8` NAX，并对 `oQ` 源严格执行 `[oq_requant_forbidden]` 保护。
2. **Dual-ANE 2.0 协同**：
   - 非 FWHT `mivfp4` `0-ULP` 对称 `G=64 INT8` 直提、`skip_ra` 零均值解包、80 核整波次对齐削尾（`17,408 -> 15,360 GPU + 2,048 Dual-ANE`）、Dense 跨阶段异步 `gdn_z` 重叠、MoE `MoeSharedExpertFfn` 共享专家卸载、`ane_cal_v3_p31` 自动门控，并在 `MIV.app` 与 `oMLX-extend` 提供一键 **「全速预填（GPU + ANE）」** 预设。
3. **独立 `MIV.app`（`miv-app/`）与 6 产物根拆仓**：
   - 交付原生 SwiftUI `MIV.app` 桌面端（内置 `ninfer-metal-serve`、网页控制台、`oQ`/`MIVFP4` 量化工作台、16 项基准评测）。
   - 根目录清晰分离为 `miv/`、`serve/`、`packer/`、`encoder/`、`miv-app/`、`omlx-extend/`（并列保留 `omlx/`）。
4. **通用架构能力与双模 LoRA**：
   - 通用 `pure_gqa_swiglu` Dense / MoE 执行支持（`head_dim` 64/128/256、`2..256` 专家、可选 `q_norm`/`k_norm`、`attn_output_gate`、`shared_expert`、共享 `lm_head`、VLM 文本剥离），由 `< 5 ms` `packer/m5_artifact.py inspect-source` 直接判定。
   - 原生 PEFT / `mlx-lm` 双模 LoRA（`merge` 加载融合 + `bypass` 运行时热切换）。

---

## 3. 审计与历史基线

- **Apple10 四层 SRAM 与寄存器溢出审计**：`15/15` `.metallib`、`2,656/2,656` AGX 审查 PSO（`icb=0/1`），W4A8 最大 TG SRAM `10,000 B <= 10,240 B`，**`max_spill_bytes = 0 B`**，`MTL_SHADER_VALIDATION=1` 通过。
- **净室 Mac `otool -L` 审计**：全部二进制（`ninfer-metal-serve`、`mseries_backendd`、`m5rt_runner`、探针）仅链接 Apple 系统框架与系统动态库，零 Homebrew/Xcode/Python/MLX 运行时依赖。
- **历史版本**：[`miv-v0.02` 发布说明](miv-v0.02-changelog.md) · [`miv-v0.01` 发布说明](miv-v0.01-changelog.md)。
