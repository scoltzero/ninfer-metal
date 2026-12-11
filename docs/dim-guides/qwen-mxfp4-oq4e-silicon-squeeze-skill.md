---
name: qwen-mxfp4-oq4e-silicon-squeeze
version: "2.0"
description: >-
  面向 Apple M5 系列及后续搭载硬件 NAX 矩阵单元与 Dual-ANE 的 Apple Silicon（M5 / M5 Pro / M5 Max / M5 Ultra，
  MTLGPUFamilyApple10+，10–80+ GPU 核）的裸硅级微内核编写与极限推理压榨方法论（Phase 1–3.1 + Decode SRAM 封顶 +
  mivfp4/mivfp4e + Dual-ANE 2.0 完整工程闭环）。涵盖 Qwen3.5/3.6/3.8 混合架构（3:1 GDN + GQA）与通用纯注意力
  GQA + SwiGLU Dense/MoE（Qwen2.5/3、Llama 3、Mistral/Mixtral）在 MXFP4 / oQ4e / mivfp4 / mivfp4e 下的
  三态执行（M=1..2 SIMD QMV、M=4..16 0-ULP Verify NAX、M>=32 INT8×INT8 W4A8 + Sage2/MInference + CacheBlend +
  Dual-ANE 2.0），以及全局 <= 16.0 KiB / 高驻留 <= 10.0 KiB TG SRAM、Apple10 128t/256t GPR 驻留悬崖与
  4 层 0 B AGX 寄存器溢出 CI 审计体系。当编写、调优、重构或审计 Apple10+ Metal 4 微内核时启用本技能。
---

# Apple M5+（`MTLGPUFamilyApple10+`）微内核编写与硅片极限压榨 Skill（v2.0 · 历史细分参考）

> [!IMPORTANT]
> **已升级并由新版物理法则替代（v3.1）**：最新跨 Agent 压榨 Skill 已迁移至 **[`skills/m5-silicon-squeeze/SKILL.md`](../../skills/m5-silicon-squeeze/SKILL.md)**（并平行挂载于 `.agents/skills/`、`.claude/skills/`、`.codex/skills/`）；统一硬件法则总纲见 **[`docs/silicon-guides/m5-series-optimization-playbook.md`](../silicon-guides/m5-series-optimization-playbook.md)**。本文仅作 Phase 1–3.1 历史示例参考；其中早期硬性的 **`M=1..2 / M=2..16 / M>=32` 三态绝对切割、全局 `M<=64` 禁用 ANE、默认 `TDom=0` 跨 `M` 锁死 `0-ULP`、`--all` 覆盖全部库以及 `+10%–12%` 专核准入门槛** 均已被新版替代（现行口径：`>= 0.05 ms` 冷 DRAM 准入闸、`M=16..31` 可证伪 `SWI8`/`W4A8` 过渡、非主干 ANE 辅助卸载可证伪、`--discover-all --strict-all-psos` 全库零溢出审计，以及 `PositionCoupledV1` vs `RowExactPortableV1` 双轨契约）。

本技能严格面向搭载**硬件 NAX 矩阵张量单元**（与可选 **Dual-ANE**）的 **Apple M5 系列及后续世代 Apple Silicon（`M5 / M5 Pro / M5 Max / M5 Ultra`，`MTLGPUFamilyApple10+`）**，适用于 `ninfer-metal`（`miv/` 主线 + `packer/` + `encoder/` + `serve/` + `miv-app/` + `omlx-extend/`）的 Path A 主线微内核与 Path B 独立 Sidecar 开发。

> **核心原则（Hardware-First Bidirectional Co-Design）**：
> 1. **一切阈值由本机实测硅片物理常数驱动**：禁止硬编码单一 SKU 的绝对 `tok/s` / `ms`。所有分块几何、并行切分与融合决策必须由本机实测常数（`gpu_cores`、持续 DMA 带宽 $B_{\text{DRAM}}$、纯 `BF16` NAX 峰值 $P_{\text{NAX,BF16}}$、**`INT8×INT8` NAX 峰值 $P_{\text{NAX,I8}}$**、算术平衡点 $I_{\text{ridge}}$、片上 SLC 拐点 $C_{\text{SLC}}$、推荐工作集 $W_{\text{ws}}$）与模型拓扑（`H`, `F`, `Hv`, `kv_heads`, `head_dim`, `top_k`, `V`）共同决定。
> 2. **三态分离，单份 `.miv` 权重零拷贝复用**：Decode（带宽受限）、Verify（过渡区 + `0-ULP` 奇偶锁）、Prefill（算力受限）物理瓶颈截然不同，严禁混用核族，且常驻权重必须保持 $1.00\times M_{\text{artifact}}$。
> 3. **四层零溢出与 SRAM 封顶铁律（Prefill 与 Decode/Verify 全覆盖）**：Apple10 每核仅 **`32 KiB` TG SRAM**。全库 **15 个 `.metallib` 硬封顶 `<= 16.0 KiB`（`16,384 B`，保 `>= 2 TGs/core`）**，高吞吐 `W4A8 / out64 / dv16_flex / ANE` 核硬封顶 **`<= 10.0 KiB`（`10,240 B`，保 `3 TGs/core`）**，严守 **`0 B` AGX 寄存器溢出**（`icb=0` 与 `icb=1` 双检）与 `MTL_SHADER_VALIDATION=1` 全绿。
> 4. **全流程工程诊断闭环**：`查什么指标 -> 为什么卡住 -> 怎么改算子/内存布局 -> 用什么物理比例与 CI 门禁验收`。

---

## 0. 快速路由决策树（Agent 动手前先查此表）

在写任何一行 `.metal` 代码之前，按目标阶段、活跃行数 `M` 与权重格式定位正确路径，直接避开所有已在真实 M5 Ultra（80-GPU `applegpu_g17d` + Dual-ANE `h17g`）上踩过并证伪的死胡同：

| 活跃行数 `M` / 场景 | 主物理瓶颈 | 唯一推荐硬件路径 | TG SRAM / 线程 / GPR 红线 | 绝对禁区（实测证伪） |
|---|---|---|---|---|
| **`M = 1` 纯 AR Decode** | $B_{\text{DRAM}}$ 带宽<br>（`I ≈ 2–8 FLOP/B`） | 合并 `SIMD QMV`（`miv/kernels/row_exact.metal` `*_t1 / *_m2`）+ `0`-dispatch 原子 `add_rmsnorm` + `3`-dispatch `moe9` | `<= 4 KiB`（大多 `0–1 KiB`）；`0 uitofp`、`0 uchar`、`0 alloca` | 由本机实测 `M*` 决定切换点（避免低波段浪费 NAX 行） |
| **`M = 2..31` 投机 Verify / 中并发** | 过渡区（`W4A16` 与 `M=16..31` 可证伪 `SWI8`/`W4A8`） | `W4A16` 硬件固定功能 `cooperative_tensor`（`BM=8/16/32 SK=8` + `sb_tiled`）+ `Q5` `q5_h1` + `mivfp4` `W4A16`；`M=16..31` 树/并发验证可实测 `SWI8`/`W4A8` | **Decode/Verify 同样硬封顶 `<= 16.0 KiB`**（`union` 复用 `kloop`/`parts` + `kAOpBM` 子分块），`SK>1 => RF=1` | 禁止 `28 KiB` `BM=32 SK=8 SwiGLU`；禁止 `_rf2/_rf4`（倒退 `20–35%`）；禁止在 ANE 上 `2×` 重读主干权重 |
| **`M >= 32` Compute-Bound Prefill** | $P_{\text{NAX,I8}}$ 算力<br>（`165–173 TF` @ 80c） | **`.miv v2/v2.1` `W4A8` `INT8×INT8 -> INT32`**（`2× 32×32×32` `oQ4e` / `B1_swar` `MXFP4` / zero-bias `mivfp4`）+ **Zero-DRAM `128t BM=64 SWI8` Mode B** | **`<= 10.0 KiB` (`10,240 B`)**、**`128` 线程（`4` SGs）**、`<= 128` GPRs（`3 TGs/core = 12 SGs/core`）、`0 B` AGX spill | 禁止 `256t` Mode B（撞 Apple10 `96`-GPR 悬崖跌至 `1 TG/core`）；禁止 `W4A4` / `TgMxfp8` / `TgMxfp4` 暴露给用户；禁止 `>16 KiB` `out64` |
| **长上下文 Prefill 注意力（`8K..256K`）** | $O(L^2)$ 算力 + KV 带宽 | Exact：`BK=16, WN=4` Direct-L1 `Frag16x16` + LPT 逆序；加速：**`WN=4 (D_SLICE=64)` Zero-Spill `SageAttention2`（`FP16 P×V`）+ `MInference`** | Exact **`<= 14.0 KiB`**；`Sage2` **`<= 15.5 KiB`**；`MInference` **`<= 11.0 KiB`**；`0 B` spill；跨步复用 SRAM 必加 `if (step > 0) barrier` | 禁止 `29 KiB` GQA ping-pong（`56 TF < 64 TF`）；禁止 `26.5 KiB` `1 TG/core` `Sage2`；禁止 `MXFP8 P×V`（慢 `3.2×` 且 PPL 差 `9.2×`） |
| **长上下文 Decode 注意力（`2K..256K`）** | KV DRAM 带宽 + 窄 `kv_heads` | `affine4_g128` `2-SG` `uint4b_format` `s512` NAX Split-KV（`A5Nax2SgTgStorage`）+ `BF16 Frag48`（`T=2..8`） | `<= 15,872 B`（`union scores/p` + `acc_hi[2][32][44]` 显式卸压保 `0 B` spill）+ 纯 FP32 SIMD 零溢出回退（`<= 64 B`） | 禁止单线程串行 `exp()`；禁止 `total_tgs < gpu_cores` 时 GQA 共享；禁止 `-ffast-math` 下 `0x6400` 减法位铸造 |
| **GDN 线性注意力 Prefill** | 波次对齐 + 状态寄存器 | Stage 1：`16.0 KiB` 块准备；Stage 2：**`dv16_flex_c64`（`9.0 KiB`）** 持久化步幅任务循环（`K_dv ∈ {8, 10}`） | Stage 1 `<= 16.0 KiB`；Stage 2 `dv16_flex` **`<= 10.0 KiB`**（`9,216 B`，`3 TGs/core`），`0 B` spill | 禁止固定 `dv64`（80c 上发 `96` TGs 致第 2 波 `64` 核空转） |
| **多文档 RAG / 多轮对话** | 重预填算力 + GDN 不可回退 | **Hybrid `GDN-CacheBlend`**（HKVD top-18% + `M_c` 转移矩阵）+ **UMA 滚动前缀 + `<think>` 零回读预锚点** | `CacheBlend` `<= 9.0 KiB`、`0 B` spill；`UmaCheckpointPool` `1×` `supersede_entry_id` 原地覆盖 | 禁止 `252K` 上叠加 `MInference 92% + HKVD 18%` 而不校验多跳 QA；禁止 CPU `memcpy`/软件 SHA-256 存前缀 |
| **Dual-ANE 2.0 异构协同** | GPU 尾波残余 + ANE 编译/SRAM 墙 | 分片 Bank（`<= 24` procs, `<= 320 MiB/die`）+ 80c 波次削尾 + 异步 `gdn_z` + MoE `MoeSharedExpertFfn` + **Layer-0 Canary 自动守门（`<= 0.96`）** | `ane_pack_unpack` `<= 10.0 KiB`（`4,224 B`）；每次 GPU 核提速**必须升级校准缓存键（如 `ane_cal_v3_p31`）** | 禁止单一大 Bank（挂死编译器 `>6 min`）；禁止卸载 `K > 8K`（`down_proj K=17408` 触发 `6.4×` 悬崖 `13.8→2.16 TF`）；禁止复用过期 ANE 校准缓存 |

---

## 1. Phase 0（必选前置步）：Stage B（`H0` + `H1`）标定、冷 DRAM 探针与 4 层零溢出 CI 闭环

### 1.1 `H0` 裸硅片能力与双算力峰值探针

- **查什么**：通过 `miv/src/capability.cpp`、`miv/tools/m5_silicon_profile.py`、`omlx_m5_hw_counter_probe --mode h0`、`omlx_m5_probe`、`omlx_m5_nax_qmm_probe`、`omlx_m5_inspect_icb_canary` 采集并落盘本机不变量。
- **核心硬件常数（实测 M5 Ultra 80-GPU `applegpu_g17d` / 256 GiB 参考锚点，其他 SKU 必须实测替换）**：
  - `apple_gpu_family >= 10`（`nax_units == gpu_cores`）、`max_threadgroup_memory_length == 32,768 B`、`icb_safe_weight_segment_bytes == 2 GiB`（`2,147,483,648 B`，防 `>= 4 GiB` ICB 32-bit 静默截断）。
  - 硬件 DMA 持续带宽 $B_{\text{DRAM}}$（`MTLBlitPassDescriptor` 扫 `4..512+ MiB`，严禁用标量 Compute 拷贝代替；M5 Ultra 实测 `992.1–1,095.2 GB/s`），拐点揭示 $C_{\text{SLC}}$。
  - **双 NAX 算力峰值与双算术平衡点**：
    - `BF16/FP16 -> FP32` 峰值 $P_{\text{NAX,BF16}}$（80c 实测 **`118.4 TFLOPS`**）$\implies I_{\text{ridge,BF16}} = P_{\text{NAX,BF16}} / B_{\text{DRAM}} \approx 119\text{ FLOP/B}$；
    - **`INT8×INT8 -> INT32` 峰值 $P_{\text{NAX,I8}}$**（80c 实测 **`~165–173 TFLOPS`**，约为 `BF16` 的 **`1.44×`**）$\implies I_{\text{ridge,I8}} = P_{\text{NAX,I8}} / B_{\text{DRAM}} \approx 170\text{ FLOP/B}$。
  - `24 MHz` 硬件时间戳（`41.67 ns/tick`，关闭态 `HwCounterCollector` 开销 `~0.0004 ns/call`），同编码器屏障间隙 `~416 ns`。
  - Dual-ANE（`h17g` 2×16-core）：`27.65 TOPS` 理论 INT8 / **`13.81 TFLOPS`** 实测 `K=5120` FP16 双 Die 持续算力 / `261 GB/s` 双 Die DMA。

### 1.2 铁律一：冷 DRAM 微探针先行 + 合并前废代码清零

- **怎么执行**：在铺开模板族前，先写 **`~50–100` 行独立单算子微探针**（如 `miv/tests/mxfp4_w4a8_ab_microbench.{mm,metal}`），在 **`>= 3–4 × C_SLC`** 的 `MTLResourceStorageModePrivate` 权重池上轮转派发（取 `>= 30` 次串行屏障中位数），同时验证 **`icb=0` 与 `icb=1`**、`max_abs_diff` / `cos_sim` 与 AGX `spill_bytes == 0`。
- **真实教训（Phase 3.1 `MXFP4 W4A8` 11 候选海选）**：同样实现 `MXFP4` 解包，`simd_shuffle` 仅 `89.2 TF`、`unpack<fp4>` 仅 `67.5 TF`、`Ws[64×32]` 触发 `32 B` 溢出仅 `140.9 TF`，只有 `B1_swar + OptMode=1`（`512 B` TG SRAM LUT + SWAR 位移）跑出 **`153.15 TF` + `0 B` 溢出**。**现行准入门槛已更新为 `>= 0.05 ms/step` 冷 DRAM 净胜（`0 B` 溢出 + 独立 `DISABLE` 开关），淘汰实验 PSO 合并前物理删除。**

### 1.3 铁律二：Apple10 四层 `<= 16.0 KiB` SRAM & `0 B` AGX 溢出强制审计闭环

> [!CAUTION]
> **切勿只信 `metal-objdump` 文本搜索 `alloca`！** Phase 2 在真实 M5 Ultra 上发现，Metal `cooperative_tensor` 在 Apple10 AGX 后端（尤其是 `supportIndirectCommandBuffers = YES` 即 `icb=1` 下）会在**没有任何显式局部数组的情况下发生隐式寄存器溢出（stack spill）**，导致性能腰斩却毫无编译警告。

每次修改任意 `.metal` 核后，**必须**通过四层审计工具 `scripts/verify_apple10_sram_spills.py --discover-all --strict-all-psos`（注意 `--all` 仅审默认 15–16 个 Prefill/NAX 库，改动 Decode/Verify/Draft/GDN/QSA/HC 必须加 `--discover-all --strict-all-psos` 或 `--libs`；底层执行 `miv/tests/prefill_sram_spill_audit_tests.mm`）：

1. **Layer 1 — 公开 API 静态 TG SRAM 硬封顶（`icb=0` 与 `icb=1` 双检）**：
   - 全局硬上限（覆盖全部 **15 个 `.metallib`，含 Decode/Verify 混合库**）：`staticThreadgroupMemoryLength <= 16,384 B`（`16.0 KiB`，锁死 `>= 2 TGs/core`）；
   - 高驻留专项上限（`w4a8_nax`、`w4a8_moe_nax`、`w4a4_*`、`ane_pack_unpack`、`out64`、`dv16_flex`）：**`<= 10,240 B`（`10.0 KiB`，锁死 `3 TGs/core`）**；
   - Exact GQA Prefill（`gqa_bk16_wn4`）：**`<= 14,336 B`（`14.0 KiB`）**。
2. **Layer 2 — `@encode` 安全 AGX `RuntimeState` 内省（`total_spill_buffer_bytes == 0`）**：
   在 Apple10 真机上读取编译后 `MTLComputePipelineState` 的 `_impl`（校验 `ivar_getTypeEncoding` 含 `RuntimeState`），读取 `u32[42]`（GPR 数）与 `u32[45]`（`spill_bytes`），硬断言所有严格受审 PSO **`spill_bytes == 0`**（Phase 3.1 实测 `2,656/2,656` PSOs 零溢出）。
3. **Layer 3 — `MTLBinaryArchive` + `metal-lipo` + `metal-objdump -h` 真机切片完整性**：
   序列化全部管线至 `MTLBinaryArchive`，验证 `applegpu_g17d` Mach-O 切片包含 `__compute` 段。
4. **Layer 4 — `MTL_SHADER_VALIDATION=1` 实机最小形状冒烟**：
   在 Shader Validation 开启态下实际派发全部核心内核（`34+` 核），捕获任何越界读写与未初始化 TG 内存。

```bash
# 标准四层 Apple10 零溢出 & SRAM 封顶验证命令
python3 scripts/verify_apple10_sram_spills.py --build-dir build/release --all
# 整网 24 MHz 子层剖析（< 10 s 定位热点与 TFLOPS / GB/s 占比）
./build/release/miv/omlx_m5_prefill_matrix_bench --profile-sublayers ...
./build/release/miv/omlx_m5_hw_counter_probe --mode model ...
```

---

## 2. Apple10 微架构四大新发现：管线速率表、SRAM 封顶、`128t` GPR 悬崖与 `.miv v2/v2.1` 布局

### 2.1 `MTLGPUFamilyApple10` 硬件 NAX 矩阵管线实测吞吐层级（纠正早期认知）

在 80-GPU M5 Ultra（`applegpu_g17d`）上以 `M=2048` 冷矩阵探针（`icb=1`、`0 B` 溢出）实测确立的真实管线层级：

| 硬件矩阵指令路径 (`mpp::tensor_ops::matmul2d`) | 累加器 | 80c M5 Ultra 实测微基准 | 相对 `BF16` 倍率 | 生产架构裁定 |
|---|---|---:|---:|---|
| **`INT8 × INT8 -> INT32`** (`2× matmul2d(32,32,32)` / `16×32×32`) | **INT32** | **`164.5–170.8 TF`** (`oQ4e`)<br>**`151.7–153.2 TF`** (`MXFP4` Shift-Merge)<br>*(64 层活网 `161.5–166.9 TF`)* | **`~1.40×–1.44×`** | **Prefill 绝对算力之王**：配合 `.miv v2` `FWHT-64 + pi_64` 或 `.miv v2.1` `mivfp4`，PPL 追平甚至优于 `BF16`！ |
| **`INT8 × INT4 -> INT32`** (`int8_t × int4b_format`, `6,912 B` SRAM) | INT32 | `149.2–151.7 TF` | `~1.27×` | 与 `i8×i8` 5 位小数逐位等价，80c 上慢 `~8.8%`；保留为精确备选（`OMLX_M5_OQ4_INT4B=1`） |
| **`BF16 × BF16 -> FP32` / `FP16 × FP16 -> FP32`** (`16×32×16`) | **FP32** | **`118.4 TF`**（活网 `~100–102 TF`） | **`1.00×`** | **无损 `W4A16` 与 `M=4..16` `0-ULP` Verify 主力路径** |
| Shift-Merge `W4A4`（借道 `INT8×INT8 32×32×32`） | INT32 | `125.9 TF`（+43.7% vs `TgMxfp4`） | `1.06×` | **精度不合格**：纯 `W4A4` `16K` PPL 暴涨至 `37.73`；即使 `Hybrid QK-A8`（`5.42`）仍**既慢于又劣于 `W4A8`**，**禁止面向用户暴露** |
| 原生硬件 `TgMxfp4`（`FP4 × FP4 -> FP32`） | FP32 | `87.7 TF` | `0.74×` | **硬件管线天花板**：吞吐远低于 `INT8×INT8` |
| 原生硬件 `TgMxfp8`（`FP8 × FP8 -> FP32`） | FP32 | `81.1 TF` | `0.68×` | **硬件管线天花板**：吞吐垫底，已淘汰 |

### 2.2 Apple10 两大隐性驻留悬崖（SRAM `16 KiB / 10 KiB` + 线程数×GPR `256t@96` vs `128t@128`）

1. **SRAM 驻留阶梯（每核 `32,768 B` 硬物理池）**：
   - `> 16,384 B` $\implies$ **仅 `1 TG/core`**（无跨 TG 延迟隐藏，屏障直接暴露，性能暴跌 `10%–60%`）；
   - `10,241..16,384 B` $\implies$ **`2 TGs/core`**（Decode/Verify `BM=16/32 SK=8`、GQA Exact、`Sage2`、GDN Stage 1 的最低底线）；
   - **`<= 10,240 B` (`<= 10.0 KiB`)** $\implies$ **`3 TGs/core`**（`W4A8`、`out64`、`dv16_flex` 冲刺 `150–170 TF` 的核心甜点）。
2. **Phase 3.1 核心发现 — 线程数 × GPR 乘积驻留悬崖**：
   - **反模式（`256` 线程 / `8` SGs + `> 96` GPR）**：在 Apple10 上，`256` 线程/TG 只要寄存器越过 **`96` GPR**，每核并发直接跌至 **`1 TG/core`（仅 `8` SGs/core）**。Phase 3 的 `256t` Mode B SwiGLU 因此死锁在 `130.5 TF`（MXFP4）/ `151.5 TF`（oQ4e）。
   - **正模式（`128` 线程 / `4` SGs + `<= 128` GPR + `<= 10.0 KiB` SRAM）**：将 TG 缩为 **`128` 线程（`4` SGs）** 后，即使使用高达 **`124–126` GPR**（`0 B` 溢出），Apple10 仍可稳守 **`3 TGs/core = 12 SGs/core`**（并发 SG 暴涨 `+50%`）！这是 Phase 3.1 Mode B `128t BM=64 SWI8` 暴涨 `+16.4%` 至 `150.1 TF`（MXFP4）/ `161.5–164.5 TF`（oQ4e）的物理根源。
3. **通用的三大压 SRAM 与消溢出外科手术（Prefill & Decode 通用）**：
   - **手术 A — `union` 复用生命周期互斥的缓冲**：K-loop 阶段缓冲（`As`/`Ws`/`tg_a`/`tg_h2`）与 Epilogue 阶段缓冲（`SwiBuf[64×68]` 或 Split-K `parts[]`）**严禁并列声明**，一律封装进 `struct { union { KLoop kloop; Epilogue epi; }; }` 并附 `static_assert(sizeof(...) <= cap)`！
   - **手术 B — 显式 SRAM 卸压消除隐式 AGX Spill**：当 `cooperative_tensor` 累加器导致 `> 128` GPR 溢出时（如 2-SG `affine4` Split-KV 持有 `64` 个 live float `c_acc`），与其听任编译器隐式 spill 到慢速 DRAM 栈帧，不如在 `<= 16 KiB` 预算内显式用 `acc_hi[2][32][44]` 暂存高位累加器把 live registers 压到 `20` floats（`0 B` AGX spill），或把 head dim 切分为 `WN=4`（`D_SLICE=64/SG`）直接将累加器寄存器减半（`64 → 32` GPRs）！
   - **手术 C — `kAOpBM` 编译期子分块封顶 Decode/Verify SRAM**：见第 4.2 节。

### 2.3 `.miv v2`（`pi_64 + FWHT-64`）与 `.miv v2.1`（`mivfp4` / `mivfp4e`）软硬协同容器规范

1. **`.miv v2`（`oq_nax_lane_g{64,128}_v2`）**：
   - **`pi_64` 组内四元组对合重排**（`miv/kernels/fwht64.h`）：交换位 `[5:4]` 与 `[3:2]`，即 $\pi_{64}(16s + 4q + c) = 16q + 4s + c$，使 Apple10 NAX 每个 lane `fn = 4*q` 连续读取 `s = 0..3` 共 16 个元素。**实测效果**：直接消除 `oQ4e` 加载期 `+13.0 GiB` 运行时重排影子缓冲（Peak UMA `36.27 → 23.26 GiB`），并提速预填 `+5.9% ~ +14.4%`。
   - **离线 + 在线 `FWHT-64`（5 步 `simd_shuffle_xor`）**：打包期对权重列做 $H_{64}$ 变换，运行期在 `rmsnorm_a8_g64`、`gdn_chunk_norm_gate_inplace_a8_g64` 与 SwiGLU Mode B 尾声中以寄存器内 5 步 `simd_shuffle_xor` 零 SRAM 开销完成激活旋转，将尖峰离群激活均匀打散至 64 维，使 `W4A8` PPL **反向击败无损 `BF16` `M0`**（`mxfp4 16K PPL`: `1.4285 vs 1.4532`；`oQ4e 16K PPL`: `3.1696 vs 4.9330`）。
2. **`.miv v2.1`（`mivfp4_{e2m1,gauss}_g64_s16_v1` & `mivfp4e`）**：
   - **双模 4-bit 码表 + `G=16` 子缩放整数折叠（`4.50 bpw`）**：每 `G=64` 仅存 `32 B` `nax_codes`（`pi64` 顺序）+ `4 B` `nax_ms`（低 16 位 `BF16` 主缩放 $S_g$，高 16 位 `4 × u4` 子缩放 $u_0..u_3$）。用 64-bit 立即数移位零 LUT 访存解码：
     - `Codebook = 0`（`E2M1_X2`，`0x0C08060403020100ul`，$u_s \in 0..10$，乘积 `[-120, 120]`）：无损直转 `MXFP4`（`>99.8%` 块 `0-ULP`）与 `NVFP4`；
     - `Codebook = 1`（`MIV_GAUSS_I8`，`0x120D0A0705030100ul`，$u_s \in 0..7$，乘积 `[-126, 126]`）：从 `BF16/FP16/FP8` 经 5 级离线管线（`encoder/m5_mivfp4_quantize.py`：SpinQuant $R_1/R_2$ 含草稿 `fc` 同步吸收 + AWQ + `FWHT-64` + GPTQ/LDLQ + Simulated-A8 `MACaQ`）量化，额外白赚 `+1.1–1.4 dB` SQNR；`mivfp4e`（`~4.7 bpw`）将敏感层混排为同构 `oq_affine_q8_g64_bf16_v1`。
   - **零均值对称红利**：无零点偏置项 $\implies$ 彻底移除激活和 `ra` 缓冲、`Ra_s[64]` 与 `bw * ra` 乘加，W4A8 TG SRAM 压至 **`8,704 B`（`8.50 KiB`）**！
   - **Canonical Pad-on-Pack**：`packer/m5_artifact.py` 落盘期将任意 `K` 及耦合的 `Gate/Up ↔ Down` 中间维补零对齐至 `64`，无条件打通融合 Mode B 与 `FWHT-64`。
   - **源格式防呆铁律 `[oq_requant_forbidden]`**：严禁将社区现成 `oQ4e` 二次有损量化为 `mivfp4`（`oQ4e` 在 `oq_nax_lane_g64_v2` 下已原生跑满 `166.9 TF`），`oQ4e` 在编码器中仅允许作为省 4× 内存的辅助 Sensitivity 参考模型。

### 2.4 通用模型拓扑抽象与 `< 5 ms` 双层能力门控（超越 Qwen 单一家族）

- `miv/` 已从 Qwen 专属扩展为双主干原生运行时：
  1. **`qwen_hybrid`**：`3:1` GDN + GQA（Dense `0.8B–27B` & MoE `35B-A3B` / `122B-A10B`）+ `DFlash2`/`MTP`；
  2. **`pure_gqa_swiglu`**：通用纯注意力 GQA + SwiGLU Dense & MoE（Qwen2.5/3、Llama 3/3.1/3.2/3.3、Mistral/Mixtral，`head_dim ∈ {64, 128, 256}`，`2..256` 专家，可选 `q_norm`/`k_norm`、`attn_output_gate`、`shared_expert`、tied `lm_head`、VLM 视觉塔自动剥离）。
- **新模型家族接入准则**：必须接入 `packer/m5_artifact.py inspect-source` 的 `< 5 ms` O(1) 双层结构检测（Layer 1 查 `config.json` 拓扑特征；Layer 2 扫 `safetensors` 头部键与量化元数据并生成逐张量重排计划），未满足结构契约的模型返回清晰结构化阻断原因（blocker reasons），绝不盲加载崩溃。

---

## 3. Dim A（Phase 1–3.1 Compute-Bound `1K–256K` Prefill 压榨方法论：`150–167 TF` & `3.26×` 256K 加速）

### 3.1 Linear & SwiGLU 线性引擎：`W4A8` `2× 32×32×32` + Zero-LUT `B1_swar` + Zero-DRAM `128t SWI8` Mode B

- **查什么**：用 `--profile-sublayers` 查看 `mlp_swiglu_mode_b`、`linear_mlp_down`、`linear_gdn_qkvz_ab`、`linear_attn_qkv` 的活网 TFLOPS 与派发数，检查 `w4a8_nax.metallib` 是否维持 `<= 10,240 B` SRAM 与 `0 B` AGX spill，并确认 497/497 投影 `0` BF16 回退。
- **为什么卡住（Phase 1 → 3.1 踩过的四道墙）**：
  1. **旧 `BF16` 路径天花板（`~118 TF`）与 `out64` `27 KiB` SRAM 陷阱**：Wave-1 `out64` 因占 `27 KiB` SRAM 跌至 `1 TG/core`，导致无损 `M0` 反而倒退 `-10%`！
  2. **`MXFP4` 主机 `const_lut` 访存与 `G=32` 累加打断**：每 32 维 `UE8M0` 指数不同，朴素 `W4A8` 仅跑 `130.7 TF`；若强行用 `simd_shuffle`（`89 TF`）或 `unpack<fp4>`（`68 TF`）解码则性能腰斩。
  3. **`256t` Mode B 撞 `96`-GPR 悬崖**：传统 `256t` 融合 SwiGLU 虽消除了中间态，但在 Apple10 上触发 `1 TG/core` 悬崖，卡死在 `130.5 TF`（MXFP4）/ `151.5 TF`（oQ4e）。
  4. **独立 BF16 中间态写出流量**：非 Mode B 路径在 `Gate+Up` 后先写回 BF16 中间张量再读入做 `FWHT-64 + INT8` 量化，在 `27B` 单 `2048`-token chunk 上平白多搬运 **`4.56 GiB/chunk`** DRAM 流量。
- **怎么改算子（`miv/kernels/w4a8_nax.metal`、`w4a8_moe_nax.metal`、`mxfp4_nax.metal`）**：
  1. **`oQ4e` 默认 `2× 32×32×32 INT8×INT8`（`8,960 B` SRAM）**：将 `matmul2d_descriptor(32, 32, 32)` 沿 `BK=64` 背靠背执行两次，外提 `Sb`（`scale/bias`）解码与预计算指针，单算子直抵 **`166.0–170.8 TF`**（活网 `166.9 TF` QKV）。
  2. **Zero-LUT `B1_swar + OptMode=1` `MXFP4` Shift-Merge（`9,504 B` SRAM，`153.2 TF`）**：
     - 废除全部主机 `mxfp4_lut` 缓冲绑定，在片上用 **`512 B` TG SRAM LUT + SWAR 位移**解码 `E2M1`；
     - 对相邻两个 `G=32` 半块比较指数差 $|\Delta e| = |e_0 - e_1|$：**当 $|\Delta e| \le 3$（实测 27B 真权重覆盖 `99.999666%`！）** 直接把低指数半块右移 $|\Delta e|$ 位与高指数半块合并入单次 `K=64` 背靠背 `INT32` 累加！对全零半块加 **`0x77777777u` 零块豁免**（防剪枝/补零/LoRA 误入慢路径），并通过每 SG 无竞争 `slow_flag[4]` 安全回退极端离群块（`0.000334%`）。
  3. **Zero-DRAM `128t BM=64 OUT_N=32×2 SWI8` Mode B（`9,504–10,000 B <= 10.0 KiB`）**：
     - 保持 **`128` 线程（`4` SGs）** 避开 `256t@96`-GPR 悬崖，稳吃 **`3 TGs/core = 12 SGs/core`**（`124–126` GPRs，`0 B` spill）；
     - 两次 `OUT_N=32` 迭代中，第一次的 SwiGLU 结果暂存于 `kloop.s0_sram[128]`（`1,024 B`），随后通过 `union` 复用同一片 SRAM 作为 `SwiBuf[64×68]`（`8,704 B`），在片上单遍完成 `SiLU(gate)*up -> 寄存器 5 步 FWHT-64 -> G=64 INT8 量化`，直接写出 `(qa_out, sa_out, ra_out)` 喂给 `down_proj`——**单 chunk 削减 `4.56 GiB` DRAM 往返**！
     ```metal
     struct W4A8AffineSwi8Sram1TgStorage {
       union {
         struct {
           alignas(16) int8_t As_pi64[64u * 64u];  // 4,096 B
           alignas(16) int8_t Ws_pi64[64u * 64u];  // 4,096 B
           float Sa_s[64u];                        //   256 B
           float Ra_s[64u];                        //   256 B
           uint  Sb_s[64u];                        //   256 B
           alignas(16) bfloat4 s0_sram[128u];      // 1,024 B (Zero-DRAM 前半列暂存)
         } kloop;                                  // 9,984 B
         alignas(16) bfloat SwiBuf[64u * 68u];     // 8,704 B (1-pass FWHT-64 + A8 尾声)
       };
       uint tg_meta[4u];                           //    16 B
     };
     static_assert(sizeof(W4A8AffineSwi8Sram1TgStorage) == 10000ul &&
                   sizeof(W4A8AffineSwi8Sram1TgStorage) <= kApple10HighOccTgSramBytes);
     ```
  4. **无损 `BF16` 路径（`M0`）同步减重 + 4-way GDN Concat**：
     - 将无损 `out64` SwiGLU 重写为 `128t` 2-pass `Mxfp4Out64TgStorage`（`9,216 B` `Ws` union `8,704 B` `SwiBuf` = **`9.00 KiB`**, MoE `9,472 B`），默认开启无回归；
     - `GDN` 输入 `[qkv, z, a, b]` 合并 4-way W4A8 concat，活网达 **`153.5 TF`（MXFP4）/ `163.6 TF`（oQ4e）**；
     - 保持 `GROUP_M = 8` 网格交织（使用 `threadgroups_per_grid` 保双射防越界）与短序列波次感知回切 `32×32 SK=1`。
- **用什么物理比例验收**：`W4A8` 活网主力子层达 **`>= 88%–98%` $P_{\text{NAX,I8}}$**（80c 上 `oQ4e` `155–167 TF`、`MXFP4` `150–155 TF`），`4K/16K` PPL 追平或优于无损 `M0`，全部 `w4a8*` 核 `<= 10,240 B` SRAM 且 `0 B` spill。

### 3.2 `1K–256K` 注意力三层体系：Exact `BK=16/WN=4`、`<= 15.5 KiB` `SageAttention2` 与 `MInference`

- **查什么**：在 `16K / 64K / 128K / 256K` 下对比 `exact_nax`、Dense `sage2` 与 Sparse `sage2 + minference` 的单算子 TFLOPS、256K 端到端 TTFT、16K PPL 与 `10%/50%/90%` Multi-Needle NIAH 召回率。
- **为什么卡住（Phase 1 → Phase 2 三大真实惨痛教训）**：
  1. **Wave-1 `29 KiB` GQA Ping-Pong 负优化**：`29 KiB` 逼入 `1 TG/core` 仅跑出 `56 TF`，反而慢于 `8.4 KiB` Direct-L1 `BQ=64`（`64 TF`）。
  2. **Wave-1 Dense `Sage2` 慢 `2.1×`（`735 s` vs `347 s` @ 256K）**：`26.5 KiB` `1 TG/core` + 显式 `V` SRAM 搬移 + 误选 `MXFP8 P×V`（仅 `7.2 TF`，比 `FP16 P×V` 慢 `3.22×` 且 PPL 漂移大 `9.2×`！）。
  3. **真实 Apple10 硅片 `256K` WAR 数据竞争（`attention_sage2.metal:1581`）**：在 `SparseMInference` 中，每 16 步 `(step & 15u) == 0u` 由 `flat_tid < 16` 复用 `tg_mem.fac[0..15]` 预取块号（尾槽填充 `0xffffffffu` = float `-NaN`），漏写 `if (step > 0u) threadgroup_barrier(...)` 导致前一步 `step - 1` 的 PV 重缩放读到 `-NaN`！**黄金防御法则：凡在循环内按 `union` 或槽位复用 TG 内存，写入新周期数据前必须在 `step > 0` 加一道 `threadgroup_barrier`！**
- **怎么改算子（`attention_nax_prefill.metal`、`attention_sage2.metal`、`attention_minference.metal`）**：
  1. **Exact GQA `WP3.2`（`<= 14.0 KiB`, `0 B` spill）**：采用 `BK=16, WN=4`（`omlx_m5_paged_flash_prefill_gqa_bk16_wn4_nax_hd256_wm{2,3}`）直接从 L1 读 KV 进 `Frag16x16` + **LPT 逆序 `q_blk` 调度**（长因果行先发射，消灭尾波空转），实测 `64–70 TF`。
  2. **Zero-Spill `WN=4` `SageAttention2`（`<= 15.5 KiB = 15,872 B`, `0 B` spill）**：
     - 线性 $O(N_{\text{KV}})$ 预平滑核（`4,096 B` SRAM，严格 `r < valid_k` 防尾 NaN，16 块 `mu_K` 尾补零）将 Key 量化为 4 段 `D=64` INT8；
     - 主核按 **`WN=4`（`D_SLICE = 64/SG`）** 切分头维，将 `O_acc` 减半（`64 → 32` GPRs）、`ct_q` 减半（`16 → 8` GPRs）彻底消灭 AGX spill；
     - `Q×K^T` 直读 `device` INT8 跑 `matmul2d(16, 32, 64)`（`0 B` K SRAM、`0` 内层解包），每 `512` token 摊销一次 `matmul2d(16, 16, 64)` `Delta = Q @ mu_K^T`，**`P×V` 锁死 `FP16` Direct-L1 `Frag16x16`**，Dense 模式压扁 `(q_tok, h_sub)` 实现 GQA `6/8` 100% 行满载。**实测效果**：无稀疏 Dense `Sage2` 256K TTFT 暴降 `2.52×`（`735.8s → 260.0s`），反超 `M0`（`339s`）`1.31×`！
  3. **`MInference` 垂直-斜线动态稀疏（`<= 11.0 KiB`, `0 B` spill）**：结合 WP4 分段自适应路由，在 `8K → 256K` 跳过 `52% → 93.8%` 非显著 KV 块，将 256K TTFT 砍至 **`106.65 s`（`2,457 tok/s`，`3.26×` vs `v0.03`）**，全 8 档 `192/192`（`100%`）Multi-Needle NIAH 全绿！

### 3.3 自适应波次量化 `GDN` Stage 2（`dv16_flex_c64` `9.0 KiB`）与稀疏 MoE `compact32`

- **真实教训**：固定 `dv64` 在 `Hv=48`、80-core GPU 上发 `96` 个 TG（`1.2` 波），导致第 2 波 **`64` 颗核空转**！
- **Phase 2 解法（`WP3.3`，`miv/kernels/gdn_chunk_nax.metal`）**：
  - Stage 1（`omlx_m5_gdn_chunk_prepare_{c64,conv_c64}`，`16,384 B` SRAM，`0 B` spill）：融合 `bfloat4` 滑窗 `Conv1D + SiLU` + `16×32×16` NAX `QK^T/KK^T` + 精确 FP32 $2\times 2$ 块前向代入；
  - Stage 2（`dv16_flex_c64`，**`9,216 B <= 10.0 KiB` = `3 TGs/core`**，`0 B` spill）：持久化步幅任务循环，支持 `K_dv ∈ {8, 10}`（每任务 `<= 16` 列，如 `27B Hv=48` 配 `K_dv=8 -> 384` 任务，`35B Hv=32` 在 64c 配 `K_dv=8 -> 256`、80c 配 `K_dv=10 -> 320` = 精确满波！），配合 0 B SRAM 原位 `norm_gate`（W4A8 下直接内联 `FWHT-64 + INT8` 量化）。
- **稀疏 MoE**：GPU 端 `moe_nax_bucket_schedule` 零主机同步分桶 + `WBM=64` 片内动态 `compact32` 4-SG 切分（`valid_rows <= 32` 时 4 SG 共用单份 `Ws`）+ `w4a8_moe_nax`（`<= 9,760 B` SRAM，`0 B` spill）。

### 3.4 Hybrid `GDN-CacheBlend`（多文档乱序 RAG `4.1×–4.6×` 暖预填）

- 在混合架构（48 层 GDN + 16 层 Full Attn）上支持乱序拼接文档复用（`miv/kernels/cache_blend.metal`，`<= 9,216 B` SRAM，`0 B` spill）：
  - 提取每块 GDN 线性转移矩阵 $M_c$（`gdn_extract_transition_m_c64`）串联跨文档状态，同时按 Layer-1 隐藏态偏差选取 top-`18%` HKVD 令牌做局部重算修正；
  - **实测效果**：`16K / 32K / 64K / 128K` 乱序多文档 RAG 暖预填提速 **`4.08×–4.57×`**（最高 **`8,156 tok/s`**，`100%` 多跳 QA 通过）；
  - **诚实边界**：在 `252K` 极长场景下，若同时叠加 `92%+` `MInference` 稀疏跳过 + `18%` HKVD 稀疏重算会引发多跳 QA 精度漂移（`1/4–2/4`），需在超长 RAG 精度敏感任务中二选一或收紧重算比例。

### 3.5 Dual-ANE 2.0 协同与实机防坑铁律（Canary Auto-Guard + 缓存命名空间）

1. **Bank 分片防编译器挂死**：单 Bank 超过 `~238` Procedures（`2.48 GiB/die`）会令 `ANECompilerService` 挂死 `> 6 min`（`7.26 GiB` RSS）。硬钳定 **`kAneMaxProceduresPerBank = 24`**、`<= 320 MiB/die`（冷编译 `358 s → 6.6 s`，提速 `35×`，RSS `602 MB`）。
2. **`K = 17,408` 激活 SRAM 悬崖**：实测双 Die ANE 在 `K = 5,120` 直接 FP16 达 **`13.81 TFLOPS`**（优于 `G=64 INT8` 的 `8.10 TFLOPS`），但在 `mlp.down_proj`（`K = 17,408`）暴跌 **`6.4×` 至 `2.16 TFLOPS`**！**严禁向 ANE 卸载宽输入 `K > 8K` 投影**。
3. **Layer-0 Canary 自动守门 + 升级 GPU 核必换缓存键**：
   - 80c M5 Ultra 纯 GPU `W4A8` 已跑至 `150–167 TF`，ANE 必须在启动时执行 Layer-0 活测比对，仅当 `hybrid_ms / gpu_solo_ms <= 0.96` 时才激活，否则优雅进入 `calibration_bypassed`（`0.0%` 回归）；
   - **真实踩坑（Phase 3 `ane_cal_v1 -> v2_p3 -> v3_p31`）**：GPU `W4A8` 提速 `+17%` 后，旧磁盘缓存 `ane_cal_v1` 残留过时 `alpha=0.10`，导致 256K 倒退 **`-6.4%`**（`114.1s → 121.8s`）！**铁律：任何提升 GPU 预填核速度的提交必须同步递增 `ane_cal_v*` 缓存命名空间键。**
4. **Dual-ANE 2.0 升级点（`miv/src/ane/ane_dual_offload.mm` + `ane_pack_unpack.metal`）**：
   - **80 核波次感知削尾**（`compute_ane_wave_snapped_alpha`）：只剥离 GPU 的残波列（如 `17,408 -> 15,360` GPU 精确 `240 = 3×80` 满波块 + `2,048` Dual-ANE）；
   - **跨阶段异步 `gdn_z` 重叠**（Dense）：`input_norm` 后即异步派发 ANE 算 `z`，与 GPU `qkv+ab+conv+GDN Stage 1/2` 100% 掩盖桥接延迟；
   - **解锁 MoE `MoeSharedExpertFfn`**：单 MIL Procedure 融合 `gate+up+SwiGLU+down` 卸载共享专家，与 GPU 256 路由专家完全并行；
   - **`mivfp4` 零二次误差提取 + `skip_ra` 融合解包**：非 FWHT `mivfp4` 直出 `0-ULP` 对称 `G=64 INT8`（`cos = 1.0000000`），`ane_unpack_fp16_planar_to_fwht64_a8` 支持 `ra_out == nullptr` 零偏置直写，无缝拼接 GPU Mode B。

---

## 4. Dim B（带宽与屏障受限 `T=1..2` Decode & Decode SRAM 封顶压榨方法论）

### 4.1 根除 `1/4` 速率 `uitofp` ALU 瓶颈（`MXFP4` / `oQ4e` / `mivfp4` 预重排直读 QMV）

在 `T=1..2` 纯 AR（$I \approx 2\text{–}8\text{ FLOP/B} \ll I_{\text{ridge}}$）下，直接在 `.miv` 预重排平面上用宽向量合并读（`uint4`/`uint2`，严禁 `1 B uchar`）+ 零 `uitofp` 解码：
1. **`MXFP4`（`E2M1`）次正规安全无分支解码**：`float(as_type<half>(ushort((nib & 7u) << 9u))) * 16384.0f`（保留精确 `±0.5`）。
2. **`oQ4e`（`Q3/Q4/Q5/Q6/Q8`）零溢出位铸造范式 A**：`as_type<half>(ushort(0x6400u | q))` $= 1024.0 + q$ 升 FP32 FMA，循环外一次折入 `bi_adj = bi - 1024.0f * sc`；配合加载期 `Q5High1Cache`（SWAR `2-bit -> 1-bit` 高位流量 `-50%`，`<= 1 GiB` ICB 安全段）与 `sb_tiled [tile_n, groups, BN]`（消灭 `8×–16×` 跨页缓存行放大）。
3. **`mivfp4`（`E2M1_X2` / `MIV_GAUSS_I8`）64-bit 立即数移位零 LUT 解码**（`row_exact.metal` `pretiled_qmv_mivfp4_*_t1/m2`）：
   ```metal
   constexpr ulong kLut = (Codebook == 0u) ? 0x0C08060403020100ul : 0x120D0A0705030100ul;
   const int mag = int((kLut >> ((nib & 7u) * 8u)) & 0xFFul);
   const int8_t w_i8 = int8_t((nib & 8u) ? -mag : mag) * u_s; // G=16 子缩放整数折叠
   ```
   单次 `uint4` 128B 合并读 `pi64` 码字 + `nax_ms`，零偏置项、零 `ra`、零查表，实测吃满 `88%–99%` $B_{\text{DRAM}}$。

### 4.2 Decode & Verify 全局 `<= 16.0 KiB` TG SRAM 封顶与零溢出实战技巧（Phase 2 关键升级）

早期版本在 `BM=16 / BM=32 SK=8` Verify 与 `affine4_g128` 2-SG Split-KV 上放任 TG SRAM 涨到 `28 KiB` 并允许隐式 `c_acc` 寄存器溢出，导致多流与长上下文驻留崩盘。现行微内核必须严格执行以下三项 **Decode/Verify SRAM 封顶与零溢出规范**：

1. **技巧一：`union` 复用 + `kAOpBM` 编译期子分块（将 `BM=32 SK=8 SwiGLU` 从 `28 KiB` 压至 `<= 16.0 KiB`）**：
   在 `miv/kernels/affine_nax.metal` 中，绝不再并列声明 `tg_a`、`tg_h2` 与 `parts[]`，而是用 `union` 折叠 K-loop 与 Split-K 归约区，并在编译期按 `kApple10MaxPrefillTgSramBytes (16,384 B)` 自动选择子分块行宽 `kAOpBM ∈ {BM, 16, 8}`：
   ```metal
   template <uint BM, uint SK, uint Mode>
   struct AffineSwigluBmTgStorage {
     enum : uint {
       kH2Bytes = (Mode == 2u) ? (SK * 2u * 16u * 16u) : 0u,
       kAOpBM = (SK * BM * 128u + kH2Bytes <= 16384u) ? BM
              : ((BM >= 16u && SK * 16u * 128u + kH2Bytes <= 16384u) ? 16u : 8u),
       kSubCap = (kAOpBM * 16u) / 32u,
     };
     union {
       AffineKLoopBuf<SK * kAOpBM * 64u, kH2Bytes> kloop;
       alignas(16) float parts[(SK > 1u ? SK - 1u : 1u) * 2u * kSubCap * 32u];
     };
   };
   static_assert(sizeof(AffineSwigluBmTgStorage<BM, SK, Mode>) <= 16384ul);
   ```
   结果：**全部 `BM=8/16/32 × SK=1..8` Decode/Verify 线性与 SwiGLU 核硬封顶 `<= 16.0 KiB`**（`>= 2 TGs/core`），且每行保持完全相同的 `BK=64/128` 与 `s=1..SK-1` 顺序归约，**`100%` 保住 `0-ULP` 逐位等价**！
2. **技巧二：压缩 KV Split-KV 显式高位累加器卸压（`A5Nax2SgTgStorage`，`<= 15,872 B` + `0 B` spill）**：
   在 `miv/kernels/attention_affine4.metal` 的 2-SG 硬件 `uint4b_format` `16×64×128` NAX Split-KV 核中：
   - 用 `union` 将 `scores[R_BLK×64]`（`<= 4 KiB`）与 `p[2×16×64]`（`4 KiB`）复用到同一块 `4 KiB` 区域；
   - 开辟 `float acc_hi[2][32][44]`（`11,264 B`）显式在高速 TG SRAM 中暂存每 lane 的 `c_acc[1..3]`（44 个 float），将峰值 live register 累加器从 **`64` 压至 `20` floats**；
   - 效果：全系列 `R_BLK ∈ {6, 8, 16}` 均 `<= 15,872 B <= 16.0 KiB` 且 **`0 B` AGX 寄存器溢出**！对 `!split`（短上下文）和 `HD=128` 则采用纯 FP32 SIMD 零溢出兼容核（`<= 64 B` SRAM、`~35` GPRs、`0 B` spill）。
3. **技巧三：全网开箱即用默认项与清剿 `1-TG` 孤岛（`miv-v0.02+`）**：
   - **默认开启**：Apple10 真实模型（`hidden_size >= 1024`）开箱默认开启 `attention_split_kv`（20K–34K Verify 立快 `4.0×`：`93.45 → 23.3–24.7 ms`）、`Flash-NAX`（`position_coupled_v1` 下 20K TTFT 砍半）与纯 AR `t_domain_dispatch`。
   - **全网 `0`-dispatch `add_rmsnorm` 原子链**：Layer-0 自清零 `rms_sq_buf` / `moe_tg_done_buf` + 生产者尾声 `atomic_fetch_add` 累计平方和 + 消费者前奏即时 `rsqrt` 归一化；`Encoder` 必须对无屏障并发核（如 `gdn_commit_history` 与 `gdn_out`）反射标记 `read_write` 保 RAW 屏障。
   - **极致 3-dispatch 稀疏 MoE**（`T=1` 与 `B=2..8` `moe9_bt`）：Router+Norm+SharedGate+自清零原子尾块 Top-8（1 次）→ 合并 `swiglu`（1 次，`0–4 KiB` SRAM，显式标量 `0 alloca`）→ `sk3_r8` 加权归并+残差+`rms_sq`（1 次），全网 MoE 派发削减 `-78.6%`。
   - **两阶段多 TG 并行 `Argmax`**（`64` TGs `bfloat4` 扫词表 + `1` TG 归约，`~20×` 提速）与双槽异步乒乓 `ar_pipe_[2]`（主机间隙 `< 2%`）。
   - **物理线速下界验收**：
     $$\text{TPOT}_{\text{floor}} = \frac{W_{\text{active}} + 2 S_{\text{GDN}} + D_{\text{KV}}(L_{\text{kv}})}{B_{\text{DRAM}}}$$
     Dense `TDom=1` 单步纯 GPU 耗时须落在 **$1.00\times \sim 1.11\times \text{TPOT}_{\text{floor}}$**（`>= 90%–100%` $B_{\text{DRAM}}$）。

---

## 5. Dim C（单流投机解码 `DFlash2` / `Native MTP`）与 Dim D（多流并发 `B = 2..8`）核心法则

### 5.1 投机解码 `0-ULP` 双轨契约与 `miv-v0.02+` 新突破

1. **双轨契约（已由新版 `PositionCoupledV1` vs `RowExactPortableV1` 规范替代）**：默认生产 `PositionCoupledV1` 快路径允许跨 `M` 正常 `~1 ULP` 累加序差，验同配置双跑 `0-bit` SHA-256 + 无损 PPL/Passkey；仅在 `RowExactPortableV1` / `verify_parity_t1` 下要求跨 `M` `0-ULP` 逐位一致；真实净加速比分母严格取 `PureAR`：
   $$S_{\text{spec}}(K) = \frac{\mathbb{E}[\tau(K)] \cdot \text{TPOT}_{\text{PureAR}}}{T_{\text{draft}} + T_{\text{verify}} + T_{\text{select}} + T_{\text{commit}} + T_{\text{glue}}}$$
2. **4-bit 固定功能 vs `Q5` 1-bit 专核分野**：`Q4`/`MXFP4` 在 `BM=8..32` 坚守硬件固定功能 `cooperative_tensor + sb_tiled`（`~98%` $B_{\text{DRAM}}$）；`Q5` 走 1-bit `q5_high1 + 4 KiB XOR Ws` 专核（高位流量 `-50%`、`0` `xsum`、带宽 `+16%–25%`）。
3. **`DFlash2` 8-SG 协同草稿注意力与跨轮前沿复用（`miv-v0.02`）**：
   - 将 `omlx_m5_draft_attention`（`total_keys > 64`）从单 SG 串行升级为 **`8`-SG（`256` 线程）分块在线 Softmax 归约**（`0 B` 溢出），将 `>= 2K` 上下文草稿耗时直接砍半 **`2.1×`**（`13.5–14.2 ms → 6.54–6.63 ms`）！
   - 同槽命中滚动前缀时调用 **`retain_frontier`** 直接保留并延续草稿环形 KV，彻底省去多步 Agent `<tool_call>` 循环中每轮重投影 `2,048` 行上下文的开销；
   - `SpecSearchMode::Auto` 下对单槽 Dense 保持确定性满深度 `K = max_k`，并将 Round-1 冷上下文投影与 `ema_draft_base_ms_` 隔离（杜绝误熔断 `spec_search_gated_rounds = 0`）；
   - `selector_topk16` 合并 `bfloat4` + 纯标量 Top-4 + `128 B` 双缓冲 SRAM 归并（`0 B` `alloca`），`selector_projection` 零屏障隐藏于 `lm_head` 尾波后。
4. **`Native MTP` 两条保命法则**：
   - **零中心 `+1.0f` 修复严格白名单**：仅允许修复 `{q_norm, k_norm, post_attention_layernorm, mtp.norm}`，**绝对禁止触碰 `pre_fc_norm_embedding`、`pre_fc_norm_hidden` 与 `input_layernorm`**（否则静默砍掉 `-13+` pp 接受率！）；
   - **草稿链解耦走 Dim B `KL32`**：`d >= 1` 链式步与共享 `[1, V]` `lm_head` 无跨 `M` 奇偶约束，直接吃满 `~100%` $B_{\text{DRAM}}$，提速 `~45%`；`MtpDepthController` 跨请求持久化硬件耗时 $t_d$、按请求重置接受率 $p_j$（`0` 轮冷测速损耗）。
5. **单 CB `Verify + (64×T)-TG 采样 + Equality` + 跨轮异步 `commit_prefix`**：
   - 整轮仅回读 **`~40 B`**，采样耗时 `< 0.1%`；GDN 验证融合 `conv_silu_spec` 省去全网备份拷贝，提交融合 `commit_both_vec4` 提速 `2.0×` 并在非终结轮 `replay_icb_async` 前置隐藏（`0 ns` 主机等待）。

### 5.2 多流并发 `B = 2..8` 关键规则（Dim D）

1. **单次流过权重与四大硬禁区**：
   - `M = 2` 纯 AR 走 `KL32-BM2`（`_m2` + `m2_sq_mul` 原子链）；`M = 9..16 -> BM=16 SK=8`、`M = 17..32 -> BM=32 SK=8`（**均严格封顶 `<= 16.0 KiB` SRAM**），将多流权重读取砍至 `1/2` 与 `1/4`；
   - **边界提醒**：`M <= 64` 仅禁止在 ANE 上 `2×` 重读主干权重；非主干辅助计算/预处理利用闲置 Dual-ANE 仍属可证伪优化。严禁 `SK > 1` 叠加 `RF > 1`（`_rf2/_rf4`）或将 `1-SG SK=1` 宽块盲目下探至未测试区间。
2. **多槽全打包与单 ICB 原位采样**：
   - `grid.z = B` 多槽并发 GDN 与分页 Attention（含 `affine4_g128` 2-SG `batched`）；
   - `run_packed_batch_and_sample` 在主干同一条 ICB 末尾直接对连续 `primary.logits[0..B-1]` 并行采样（`1` CB/步，`0 B` logits 散射），**必须为每槽初始动态 `SampleParams` 注入唯一槽位标签**（如 `0x51B00000ULL | b_idx`），防止 `Encoder::dynamic` 去重折叠造成跨槽参数串扰；
   - 多流 `MTP` 解除 `batchable()` 串行锁并向次级槽散射归一化前 `[w_b, H]` 主干隐藏态，共享 `[B, V]` `lm_head`；多流 `DFlash2` 打包 `[8B, H]` 共享草稿骨干与 `[8B, V]` `lm_head`，`AdaptiveSpecController` 按 `slot_scale = B` 还原分摊计时防误熔断。
3. **跨 SKU 物理折算公式**：用同二进制双锚点 $\tau_{\text{comp}} = \text{cores}_{\text{hi}} / \text{cores}_{\text{lo}}$ 与 $\tau_{\text{bw}} = B_{\text{DRAM,hi}} / B_{\text{DRAM,lo}}$ 按子层带宽权重加权合成 $\tau_{\text{step}}(M_{\text{eff}})$，并独立解耦检查点接受率比 $\eta_{\text{ckpt}} = \mathbb{E}[\tau]_{\text{ref}} / \mathbb{E}[\tau]_{\text{meas}}$。

---

## 6. Dim E / F：长上下文 `affine4_g128` KV、UMA 零搬移滚动前缀与 `<think>` 预锚点

1. **统一内存安全准入不等式**（双上界硬钳位，严禁仅看 `recommendedMaxWorkingSetSize`）：
   $$\text{avail\_ws} = \min\!\big(W_{\text{ws}} - \text{cur\_alloc},\; \max(0,\; \text{memory\_budget\_bytes} - \text{cur\_alloc})\big)$$
   $$W_{\text{shared}}(\text{pretiled}) + B \times S_{\text{slot}}(L) + P_{\text{cache}} \le \text{avail\_ws}$$
2. **UMA 零搬移快照 + 唯一物理页边际计费 + `1×` 原地覆盖**：
   - `UmaCheckpointPool` 通过单条无内部屏障 `uint4` GPU CB 完成 `checkpoint_uma` / `restore_uma`（`~0.2–1.6 ms`，`0` CPU `memcpy`，`0` 软件 SHA-256），恢复时跳过冗余 `dst_prog.reset()`；
   - `retained_kv_pages_` 按未共享新增物理页精确边际计费（彻底消灭 $O(K^2)$ 虚假预算爆炸）；
   - `rolling_prefix_cache` 维护静止点不变量 `committed_tokens_.size() == program().position()`，解码结束存入精确前沿，并通过 `supersede_entry_id` 在分配前释放同会话非 `pinned` 祖先条目实现 **`1×` Slab 原地复用**（10 轮 AR 内存漂移实测 **`+0.02 MB`**），草稿 `feature_history` 按 `32 MiB` 量子对齐零孤儿。
3. **`<think>` 推理模型零回读预锚点（`miv-v0.02`）**：
   - 聊天模板常在后续用户轮次剥离历史 `<think>...</think>`，导致仅存解码尾的滚动前缀失效。启用 `rolling_prefix_cache` 时，对支持思考链的模型在提示词边界同步记录轻量 **`include_anchor_logits = false`** 的预解码 UMA 锚点（保住 `1`-CB 融合采样与 `0` 主机回读），后续剥离 `<think>` 时无缝恢复预解码锚点（`20K` Turn 2+ TTFT 从 `~9.7 s` 骤降至 **`~0.25–0.30 s`**），并原地双条目 supersede，零驱逐。
4. **`affine4_g128` 分组仿射 KV 与局部 `-ffast-math` 红线**：
   - 压缩比 `3.5×–4.27×`（`64K` KV 降 `-71.8%`：`4.00 → 1.13 GiB`），长上下文纯 AR 衰减 `< 5%` 且反超原生 `BF16` `> 20%`；
   - **铁律屏障**：2-SG Split-KV 分页循环结束后**必须在复用 `tg_rs` 写 `1/tg_l` 前插入 `threadgroup_barrier`**（防 `sg=0` 提前覆写破坏 `sg=1` 末页重缩放）；
   - **`-O3 -ffast-math` 白名单隔离**：仅对 `attention_affine4.metal` 与 `attention_nax_prefill.metal` 局部启用（用有限 `kNegInf` 替代 `-INFINITY`），严禁在 `-ffast-math` 下使用 `0x6400` 减法位铸造（触发 FP16 灾难抵消 `0.31` 误差），改用精确 `half4(ushort4(...))`；其余全部 `.metal` 保持 `-fno-fast-math`。
5. **双模 LoRA（`merge` + `bypass`）与 Compute ICB 防坑清单**：
   - 支持加载期 `merge` 融合至 NAX 权重与运行期 `BF16` `bypass` 热切换（`reload_lora`），纳入统一 UMA 账本；
   - Compute ICB 绑定段严格 **`< 2 GiB`**（辅助紧凑段 `< 1 GiB`），多子图拼接边界必须 **`Encoder::dynamic_parameters.clear()`**，禁止 `offset >= 4 GiB` 静默回绕。

---

## 7. 跨 `M5+` 核心规模缩放与新微内核提交检查清单

| 调优维度 | `M5 / M5 Pro` (`10–20` 核) | `M5 Max` (`32–40` 核) | `M5 Ultra` (`64–80` 核) |
|---|---|---|---|
| **Prefill 主力路径** | `W4A8` `128t BM=64`（`<= 10 KiB`, `M>=32`）；小内存流式桶 `512–1024` | `W4A8` `128t BM=64`（`M>=64`，窄块回切 `32×32`）；流式桶 `2048/4096` | `W4A8` `128t BM=64 SWI8`（`<= 10 KiB`, `150–167 TF`）+ `Sage2 + MInference`；流式桶 `2048/4096` |
| **GDN Stage 2 `dv16_flex`** | `K_dv=8`（`9.0 KiB`，多波隐藏延迟） | `K_dv=8`（`9.0 KiB`，`>= 3` 波并发） | `K_dv ∈ {8, 10}`（精确对齐 `64c` / `80c` 满波） |
| **Verify 窄块 `SK`（`N<65K` / `lm_head`）** | `SK=1..2` / `SK=1` | `SK=4` / `SK=2` | `SK=8` / `SK=2`（**全系 `<= 16.0 KiB`**, `SK>1 => RF=1`, `SK<=2 => NSG=2`） |
| **GQA `Split-KV` 起点 / 分片** | `8K–32K` / `2..4` | `2K–4K` / `8` | `2048` / `12` (`64c`) 或 `16` (`80c`) |
| **Dual-ANE 2.0** | 算力占比高，Canary 更易正收益激活 | 中高收益，Canary 自动判别 | GPU 已达 `150–167 TF`，依赖 80c 波次削尾 + 异步 `gdn_z` + MoE `SharedExpert` + `ane_cal_v3_p31` 自动守门 |

**合入前 6 项必过自检（Skill Exit Gate）**：
1. **冷 DRAM 微探针通过**：工作集 `>= 3–4 × C_SLC`，胜出基线且已物理删除全部未达标实验 PSO 与死分支。
2. **4 层 Apple10 零溢出 CI 全绿**：`python3 scripts/verify_apple10_sram_spills.py --build-dir build/release --discover-all --strict-all-psos` 返回 `passed == true`（全库 `<= 16.0 KiB`、`W4A8/out64/dv16_flex/ANE <= 10.0 KiB`、`GQA <= 14.0 KiB`、`icb=0/1` 双检 **`0 B` AGX spill**、`MTL_SHADER_VALIDATION=1` 通过）。
3. **无跨周期 SRAM 竞争**：所有循环内复用的 `union` / TG 槽位写入前均已加 `if (step > 0) threadgroup_barrier`。
4. **数值与精度门禁通过**：Decode/Verify 满足 `100%` `0-ULP`；Prefill `W4A8 / Sage2 / MInference` 满足 `4K/16K` Teacher-Forced PPL 与 `1K–256K` `10%/50%/90%` Multi-Needle NIAH `100%` 通过。
5. **ANE 缓存键同步**：若 GPU 预填核提速，已递增 `miv/src/ane/ane_dual_offload.mm` 中的 `ane_cal_v*` 命名空间防止旧缓存拖慢。
6. **6 产物目录与 Clean-Mac 卫生**：代码落点符合 `packer/`、`encoder/`、`miv/`、`serve/`、`miv-app/`、`omlx-extend/` 边界，`otool -L` 仅依赖 Apple 系统框架，`ctest` 全绿。
