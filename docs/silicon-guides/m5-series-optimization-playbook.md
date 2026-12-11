# Apple M5 全系硅片推理优化与微内核硬件法则（`m5-series-optimization-playbook` v3.0）

> **版本基线**：`v3.0`（同步 `v0.2.0` 主线 · 整合原 `v2.0` 14 条定律、`Apple10/M5 Ultra` 17 条实测铁律与 `hardware-software-boundaries` 核心边界，覆盖 **Apple M5 Base / Pro / Max / Ultra** 全系 `MTLGPUFamilyApple10+` 与 Dual-ANE `h17g`，实测验证至 `Qwen3.8-27B`、`Qwen3.8-Flash-Next` 与 `Qwen4-35B-A3B`）  
> **单一权威底座**：本手册是仓库内 Apple10 / M5 硬件物理法则的唯一权威源（Single Source of Truth）。  
> **配套体系**：跨 Agent 通用压榨 Skill [`skills/m5-silicon-squeeze/SKILL.md`](../../skills/m5-silicon-squeeze/SKILL.md) · 微内核工厂 [`docs/microkernel-foundry.md`](../microkernel-foundry.md) · 核心认证标准 [`docs/standards/core-certification-standard.md`](../standards/core-certification-standard.md) · 四层审计脚本 [`scripts/verify_apple10_sram_spills.py`](../../scripts/verify_apple10_sram_spills.py) · 硅片探针 [`miv/tools/m5_silicon_profile.py`](../../miv/tools/m5_silicon_profile.py)

---

## 1. Apple10 (M5) 核心物理不变量与实测锚点

在 M5 系列 GPU（`MTLGPUFamilyApple10+`）与 ANE（1-Die / Dual-ANE `h17g`）上编写或压榨 Metal 4、Compute ICB 与 `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`（NAX）微内核，必须以本机 `H0` 实测硬件常数为唯一基准（以下为物理 M5 Ultra 80c / 64c 参考锚点，其他 SKU 须经 `m5_silicon_profile.py` 实测替换）：

| 物理不变量 | Apple10 M5 Ultra 80c (256 GiB) 实测参考 | 硬工程约束 |
|---|---|---|
| **每核物理 TG SRAM** | `32,768 B` (`32 KiB`)，`simd_width = 32` | 全库硬封顶 **`<= 16.0 KiB`**（保 `>= 2 TGs/core`）；高驻留热核 **`<= 10.0 KiB`**（保 `3 TGs/core`） |
| **AGX 联合驻留模型** | **`0 B` Spill 为唯一全局硬底线**；驻留由 `SG 数 × ceil(GPR/8) × SRAM × MLP` 联合决定（`8-SG` 越 `96 GPR` 跌 `1 TG/core`，`4-SG W4A8` 到 `124–128 GPR` 仍满 `3 TGs/core`） | 仅在恰好超出台阶 `1–6 GPR` 且不伤 MLP/瓦片复用时缩 GPR，一切以 15 秒冷 DRAM 微探针（`>= 0.05 ms`）裁决；全库 **`0 B` AGX spill** |
| **NAX 双算力峰值** | **`INT8×INT8 -> INT32`**: `165–174.9 TF` (`1.44×` BF16)<br>**`BF16/FP16 -> FP32`**: `118.4 TF` | `M >= 32` 预填统一走 `INT8×INT8` `W4A8`；淘汰慢于 INT8 的硬件 `FP4×FP4` (`87.7 TF`) / `FP8×FP8` (`81.1 TF`) |
| **持续 DMA 带宽 $B_{\text{DRAM}}$** | `992.1–1,100 GB/s`（64c 96 GiB 实测 `1,095.2 GB/s`） | `T=1` 纯 AR 受带宽主导；`I_ridge,BF16 ≈ 119 FLOP/B`，`I_ridge,I8 ≈ 170 FLOP/B` |
| **Compute ICB 偏移硬边界** | `offset >= 4 GiB` 发生 32-bit 静默截断（Validation 不报错） | 不可变权重池单段 **`<= 2 GiB`**；辅助紧凑段 **`<= 1 GiB`**；KV 页视图偏移 **`< 2 GiB`** |
| **UltraFusion 跨 Die Barrier 税** | 2-Die 跨 Die ICB barrier 约 **`~8.5 us`/次**（同编码器片内 `~416 ns`） | 窄矩阵/小步串联优先单 dispatch 融合 + 片上归约，避免多 dispatch 反复缴跨 Die 同步税 |
| **Dual-ANE 2.0 (`h17g`)** | `13.81 TF` FP16 (`K=5120`) / `261 GB/s` DMA | 单 Bank `<= 24` procs / `<= 320 MiB/die`；**禁卸 `K > 8,192`**；强制 Layer-0 Canary (`<= 0.96`) + 缓存键递增 |

### 1.1 全库 TG SRAM 封顶与实测表（Prefill & Decode 全覆盖）

| 核类别与典型算子 | 线程数 / TG | 硬封顶 TG SRAM | 实测范围 | 每核驻留 | 关键工程策略 |
|---|---:|---:|---|---|---|
| **`W4A8` Linear / Zero-DRAM `SWI8` Mode B** (`w4a8_nax`, `mivfp4`) | **`128t` (`4` SGs)** | **`<= 10.0 KiB`** | `8,704–10,000 B` | **`3 TGs/core`** | Zero-mean `mivfp4` 去 `ra` (`8.50 KiB`)；`union SwiBuf` 省 `4.56 GiB/chunk` DRAM；`150–174.9 TF` |
| **`BF16 out64` / MoE `out64` / GDN `dv16_flex` / `ane_pack_unpack`** | `128t` (`4` SGs) | **`<= 10.0 KiB`** | `4,224–9,472 B` | **`3 TGs/core`** | GDN `dv16_flex_c64` (`K_dv ∈ {8, 10}`) 全核数零尾波；**`0 B` spill** |
| **Exact GQA Prefill (`BK=16, WN=4`)** | `256–384t` | **`<= 14.0 KiB`** | `14,336 B` | **`2 TGs/core`** | Direct-L1 `Frag16x16` + LPT 逆序（淘汰 `29 KiB` ping-pong） |
| **Zero-Spill `SageAttention2` (`WN=4`) & `MInference`** | `256t` (`WN=4`) | **`<= 16.0 KiB`** | `11,264–15,520 B` | **`2 TGs/core`** | `FP16 P×V`（比 `MXFP8 P×V` 快 `3.22×`）；跨步复用槽必加 `if (step > 0) barrier` |
| **Decode/Verify `BM=8/16/32 SK=1..8` & Qwen4 `hc_all_*_bt_t512`** | `64–256t` | **`<= 16.0 KiB`** | `<= 16,384 B` | **`>= 2 TGs/core`** | `union(kloop, parts)` + `kAOpBM` 子分块根除旧 `28 KiB`；`SK > 1 => RF = 1`；`MAX_ROWS = 8` |
| **Decode 压缩 KV 2-SG Split-KV (`affine4_g128`)** | `64t` (`2` SGs) | **`<= 16.0 KiB`** | `15,872 B` | **`>= 2 TGs/core`** | `union scores/p` + `acc_hi` 卸压消除 `c_acc` spill；`-71.8%` KV 体积 |
| **`T=1..2` 纯 AR `SIMD QMV` & 3-Dispatch `moe9`** | `64–256t` | **`<= 4.0 KiB`** | `0–4,096 B` | 带宽打满 | `0 uitofp / 0 uchar / 0 alloca`；`threadgroup half2 lut2[256]` + `simd_shuffle_xor` |

Decode/Verify 归约封顶公式：
$$\text{TG\_Bytes} = \max\!\big(\text{sizeof}(\text{kloop}(kAOpBM)),\; \text{sizeof}(\text{parts}(kAOpBM))\big) \le \mathbf{16,384\text{ B}}$$
且恒满足 `SK > 1 => RF = 1` 与 `SK <= 2 => NSG = 2` / `SK >= 4 => NSG = 1`。

---

## 2. 十八条经 Apple10 真机验证的核心工程铁律

### 第一组：硬件边界、驻留度与微架构基础（定律 1–4）

1. **定律 1 — Compute ICB `2 GiB` 分段与子图常量卫生**：
   - `MTLIndirectComputeCommand` 在 `offset >= 4 GiB` 时静默 32-bit 回绕；权重段硬限 `<= 2 GiB`，辅助紧凑段 `<= 1 GiB`。多子图切换必须清空 `Encoder::dynamic_parameters.clear()`；并发无屏障核须标记 `read_write`；多槽动态采样参数绑定唯一槽位标签防去重折叠。
2. **定律 2 — 全局 `<= 16 KiB` / 高驻留 `<= 10 KiB` SRAM 与四层 `0 B` AGX 溢出硬门禁**：
   - 严禁只信 `metal-objdump` 搜 `alloca`（Apple10 AGX 在 `icb=1` 下会对 `cooperative_tensor` 产生无警告隐式栈溢出）。注意 `scripts/verify_apple10_sram_spills.py --all` 仅审计默认 15–16 个 Prefill/NAX 库；每次改动 `.metal`（尤其是 Decode/Verify/Draft/GDN/QSA/HC 核）必须跑 **`python3 scripts/verify_apple10_sram_spills.py --build-dir build/release --discover-all --strict-all-psos`**（或 `--libs <触及库>`）过齐 4 层：**Layer 1**（`icb=0/1` 静态 SRAM）、**Layer 2**（`@encode` 安全 AGX `RuntimeState` 内省 `total_spill_buffer_bytes == 0 B`）、**Layer 3**（`MTLBinaryArchive` `applegpu_g17d` `__compute` 切片）、**Layer 4**（`MTL_SHADER_VALIDATION=1` 活体派发）。
3. **定律 3 — AGX 联合驻留模型（`0 B` Spill + `SG 数 × ceil(GPR/8) × SRAM × MLP`）与 `128 B` 去伪共享**：
   - 唯一全局 GPR 硬底线是 **`0 B` spill**。在零溢出前提下，真实驻留由 `每 TG 的 SG 数 × ceil(GPR/8) + TG SRAM + MLP` 共同决定：`8-SG (256t)` 宽块越过 **`96 GPR`** 跌至 `1 TG/core`；`4-SG (128t)` `W4A8` 核（`<= 10 KiB`）到 **`124–128 GPR`** 仍保 `3 TGs/core`；`NAX matmul2d BK=32` 留 Q 常驻（`117–123 GPR`，切 `KeepQ=false` 反慢 `+26.8 ms`）与 Dense ZRAM 并行 `uint2`（`72–78 GPR`，插屏障压 `63 GPR` 杀死 MLP 反慢 `+5.67 ms`）均靠常驻瓦片与 MLP 胜出。仅当内核刚好高出台阶 `1–6 GPR` 且不损 MLP 时缩 GPR，一切以 15 秒冷 DRAM 微基准（`>= 0.05 ms`）为准；跨核原子累加、路由位图与完成计数缓冲一律按 **`128 B` cache-line** 对齐填充。
4. **定律 4 — 双 Die Barrier 税（`~8.5 us`）、80 核波次对齐与 L1 常驻向量红线**：
   - M5 Ultra 跨 Die barrier 约 `8.5 us`/次，小步串联算子优先单 dispatch 融合；切分粒度须对齐 `gpu_cores` 整数倍防尾波空转（如 `110` TGs 在 80c 上第 2 波 `62.5%` 核空转）。
   - `5 KiB` 级别的单 token 向量（`H = 2048..5120` BF16/FP16）已自然常驻每核 L1D，严禁强行搬入 `threadgroup` 并插屏障打断访存重叠。
   - **“增加 TG 并非永远更快”**：在 `Flash-Next`（`512×10 MoE, H=2560`）上，`down_v2_r2`（`1,280 TGs`）令 10 专家中间激活加载翻倍，反慢于 `down_v2_r4`（`640 TGs`, `68 GPR`）；所有微核必须由真机 `m5rt_runner` 实测裁决。

### 第二组：Decode、Verify、AGX 微指令与多流 MoE（定律 5–9）

5. **定律 5 — 单份 `.miv v2/v2.1` 预重排与连续算术强度分流**：
   - 离线 `--nax-pretile` 消除加载期双份驻留（维持 $1.00\times$ 权重内存），单份权重同时喂给全部算力区：`M=1` 纯 AR 走零 `uitofp` `SIMD QMV`；`M=2..31` 过渡区涵盖 `<= 16 KiB` `W4A16` NAX、`bt` 融合核以及**可证伪的 `M=16..31`（16-Row 树验证 / `B=2..4` Verify）Zero-DRAM `SWI8`/`W4A8` 核**（削减 `mid_buf` 往返）；`M >= 32` 走 `W4A8` NAX。真实切换交点 $M^*$ 由冷 DRAM 微探针按 `(H, F, active_experts)` 实测标定，而非死板截断；同时 `PositionCoupledV1` 快路径允许跨 `M` 正常 `~1 ULP` 累加差异，跨 `M` 逐位一致对拍走 `RowExactPortableV1` / `verify_parity_t1`。
6. **定律 6 — AGX 查表与 Shuffle 微指令铁律**：
   - 4-bit / MIVFP4 解码在 `threadgroup` 预建 **`threadgroup half2 lut2[256]`**（一次解 2 码）比动态 `simd_shuffle` LUT16 快 **`2.84×`**；常量掩码 **`simd_shuffle_xor`** 比动态索引 `simd_shuffle` 快 **`2.55×`**。
7. **定律 7 — KV 分档（`affine4_g128` / 可证伪 `int8·fp8` / `bf16`）、滚动前缀与多轮工具流 `PostDecode`**：
   - `kv_heads <= 8` 在 Pro/Max/Ultra 于 `L >= 2048` 启用 `2-SG s512` NAX Split-KV（分片数 $\approx \text{cores}/4$，门控于 `total_tgs >= gpu_cores`）；`affine4_g128` 压减 KV `-71.8%` 且 `0 B` spill；在充裕 UMA（如 256 GiB）上若 `16K+` `affine4` 略降草稿对齐度，**`int8/fp8` 中间档 KV** 为可证伪选项。
   - 混合 GDN+Attention 必开 `--rolling-prefix-cache` + 原地 `1×` UMA Slab 替换 + `<think>` 零回读预锚点；L3 助手轮写入与查询共用 `normalize_single_message_ordered` + 递归键排序 `l3_canonical_index_` + 独立 `pregen_history_token_offset`（合成 24 轮工具流达 `24/24` 命中，同时继续压榨 `W3 Claude Code` 实测仍存的每轮 `~990–1,110` delta token 重算差距）。
8. **定律 8 — MoE vs Dense 投机选型、通用 16-Row 混合树与 `U(M)` 物理边界**：
   - 只要存在合规 `DFlash2DraftModel`（`BM=8` + 强制 `BF16` 草稿 KV），优先启用 `DFlash2` 并自动跳过加载内嵌 `ModelComponent::mtp` 与共享 MTP KV（省 `15–50 GiB` UMA）。小隐层 MoE（`~400–740 MiB`）草稿优先 `DFlash2-Q8 W8A16`（4-bit 省量被 `AL` 精度损失填平；`total_m >= 32` `Packed B>=4` 可证伪 `W8A8`）；大隐层 Dense（`H>=4096`, `1.27–3.59 GiB`）必测 `DFlash2-MIVFP4` vs `Q8` 双轨 Pareto。
   - **跨架构 16-Row 混合推测树（`[ALL]`）**：`B=1` 单流不把 MoE 锁死在线性 `K<=7`，Dense 与低熵 MoE（`W1`/`W4`/post-`</think>`）均可评测 12/16-Row 混合树 + `3..64`-gram `TreeSuffixAutomaton` + 无损 `Tree Option A` + `tree_selector_top_k >= sample_top_k`；仅在高熵 `<think>` (`T>=0.50`) 按实测 MoE `M`-Verify 斜率收窄树宽 `w=4..8` 或动态 `K`。`M >= 9` `moe_nax` 分桶加速改用硬件/对齐不变量门控而非点锁死在 `(E==256 && h==2048)`；重尾 `E>=512` Prefill 的异构分桶 `BM`（热门 `BM=64` + 冷尾 `BM=16/32`）仍可证伪。
9. **定律 9 — Qwen4 4-Stream HC `DFlash2` 特征抽头按上游训练定义严格分流**：
   - 严禁跨训练方盲套抽头，接入新草稿必先核对上游 `patches/` 与 `config.json`：
     - **SpecForge / SGLang PR `#55681` 路线（`Qwen4-35B-A3B`）**：在 `layer_id == target_layer_id + 1` 的 post-PLE `attn_hc_read` 之后无侵入采集 `norm`（末层走 `final_hc_read` 后），兼容 `is_causal: true`。
     - **`incoai` 路线（`Qwen3.8-Flash-Next`）**：用 0-SRAM `qwen4_capture_hc_stream_mean` 采集 `[5, 15, 25, 35, 45]` 完成层的 4-stream HC 输出均值（`12800` 维），并允许 `q_heads * head_dim > hidden_size`（`32×128 > 2560`）。

### 第三组：计算受限 Prefill、注意力、GDN、Dual-ANE 与编码格式（定律 10–14）

10. **定律 10 — `INT8×INT8 W4A8` + `FWHT-64` 与 Zero-DRAM `128t SWI8` Mode B**：
    - `2× 32×32×32 INT8×INT8` 配合离线/在线 5 步 `simd_shuffle_xor` `FWHT-64` 是 Apple10 预填算力与精度双冠（`150–174.9 TF`）；`MXFP4` 用 `512 B` TG SRAM `B1_swar` + Shift-Merge 消灭主机 LUT；`128t` Mode B 单遍融合 Gate+Up+SwiGLU+FWHT64+A8 砍掉 `4.56 GiB/chunk` DRAM 流量；**禁止向终端用户暴露慢且掉 PPL 的 `W4A4` / `TgMxfp4` / `TgMxfp8`**。
11. **定律 11 — 注意力三原则：`BK=16/WN=4` Exact、`WN=4 FP16-PV Sage2` 与跨步 WAR 屏障**：
    - Exact GQA 用 `<= 14.0 KiB` `BK=16, WN=4` Direct-L1 + LPT 逆序；`Sage2` 锁死 `WN=4 (<= 15.5 KiB)` + `FP16 P×V`，叠加 `MInference` 在 `256K` 实现 `3.26×` 提速与 `100%` NIAH。
    - **WAR 屏障铁律**：循环内任何跨步复用的 TG SRAM 数组或 `union`，在 `step > 0` 写入前必须插入 `threadgroup_barrier`，防尾块 `0xffffffffu`（`-NaN`）污染上一步 PV 重缩放。
12. **定律 12 — GDN `dv16_flex` 波次对齐、递推状态禁 `BF16` 与 `GDN-CacheBlend`**：
    - 持久化步幅循环 `dv16_flex_c64`（`9.0 KiB`, `K_dv ∈ {8, 10}`）让全部 8 档 M5 SKU 零尾波满载（`10c/20c/40c` 切 `K_dv=10`，`8c/16c/32c/64c` 走 `K_dv=8`，`80c` 按 `Hv` 分流）。
    - **GDN 状态严禁裸 `BF16`**：7-bit 尾数在 `decay > 0.996` 下触发增量吞没致长上下文崩坏；当前 Dense 默认 `FP32`（因无缩放纯 `IEEE FP16` 在 48L Dense GDN 漂移 `-4.10%` PPL），**带动态缩放的 16-bit 状态压缩**只要通过 `chunk=512 PPL (<0.05%)` + 32K+ Passkey 门禁仍属可证伪优化。
    - `GDN-CacheBlend`（`<= 9.0 KiB`, `0 B` spill）以 `M_c` 转移矩阵 + `18%` HKVD 实现多文档乱序 RAG `4.1×–4.6×` 提速。
13. **定律 13 — 全系 Apple10 ANE 三铁律（Bank 分片、`K > 8K` 与非重复主干读、Canary + 缓存键递增）**：
    - 单 Bank 硬限 `<= 24` procs / `<= 320 MiB/die`（Ultra `FP16 SwiGLU` `<= 22` / `<= 512 MiB/die`）；严禁卸载 `K > 8,192`（防 `6.4×` SRAM 悬崖）或令 ANE `2×` 重复读取主干权重；强制 Layer-0 Canary (`<= 0.96`)，且**每次 GPU 预填核提速必须递增 `ane_cal_v*` 命名空间（现行 `ane_cal_v4_m5all`）**防旧缓存回归。对非主干辅助子图/索引器卸载，保持可证伪。
14. **定律 14 — `MIVFP4/MIVFP4e` 软硬协同编码、`[oq_requant_forbidden]` 与局部 `-ffast-math` 白名单**：
    - `MIVFP4` 将 `G=16` 子缩放折叠入 `G=64` 超块（`4.50 bpw`），64-bit 立即数移位零 LUT，零偏置去掉 `ra` 将 W4A8 SRAM 压至 `8.50 KiB`；`oQ` 系列严格受 `[oq_requant_forbidden]` 保护，直接走 `packer/` 原生 `oq_nax_lane_g64_v2`。
    - 仅 `attention_affine4.metal` 与 `attention_nax_prefill.metal` 允许 `-ffast-math`（禁 `0x6400` 减法、用 `kNegInf` 替 `-INFINITY`）；其余所有 `.metal` 保持 `-fno-fast-math`；打包期执行 Canonical Pad-on-Pack (`K % 64 == 0`)。

### 第四组：架构隔离、数值策略、参照系与实测纪律（定律 15–18）

15. **定律 15 — 双层门控（语义走架构族+契约、通用快核走硬件/对齐不变量）与几何物理隔离**：
    - **语义 / 训练契约分支**：严禁仅凭裸形状数值（`num_experts <= 256`、`E=256, K=8`）落入特定代际分支，必须校验显式架构族 + 语义标志（如 `config.is_qwen4_exp`、`feature_tap_mode`）。
    - **通用系统与微架构快核**：绑定硬件与对齐不变量（`gpu_cores >= 64`、`h >= 1024 && h % 64 == 0`、`!RowExactPortableV1`），禁止把通用加速点锁死在单模型维度（`h==2048 && E==256`）。大几何差异核用独立 `.metal`/后缀隔离（`qwen4_hc_projection.metal` vs `_h2048.metal`），模型专属分支/先验上方标 `// [MODEL:<ModelName>] <原因>` 并隔离 `plan_key_suffix()`。
16. **定律 16 — `RowExactPortableV1` vs `PositionCoupledV1` / `ExactNax` 双重门控与 30 秒秒判法**：
    - 默认 `position_coupled_v1` 同时置位 `RowExactPortableV1` 与 `RowExactV1`，且默认 `prefill_attention_mode = "exact_nax"`。因此：（a）改变浮点累加顺序的 MoE/线性宽核（`M>=9` `moe_nax` 等）须在 `LinearNumericPolicy::RowExactPortableV1` 下退回 `RowExact` 路径；**`PositionCoupledV1` 快路径验同配置双跑 `0-bit` SHA + PPL/Passkey，跨 `M` SHA 对拍切 `RowExactPortableV1` / `verify_parity_t1`**；（b）**绝不可给 QSA/Sage2 注意力快速核加 `linear_policy != RowExactPortableV1`**，且仅将近似 INT8 锁在 `Sage2` 下，**数学精确的 FP16/BF16 QSA NAX/MMA 在默认 `ExactNax` 下同样必须放行**（保持 `used_sage2 == 0`）。单测报 `diverged from serial oracle` 时先打 `rel_l2` 与 top-2 logits 差值（`<1e-2` 且 `<= 1 ULP` 即为累加序或漏接 `RowExact` 门控）。
17. **定律 17 — “先查 Manifest、找对参照系”精度铁律与 HC 成对 Q8 回退**：
    - 优化前先直读目标 `.miv` manifest 核对真实 `format`/`layout`/`input_transform`，杜绝静默掉慢核；Qwen4 Encoder 将同层 HC `(input_mix_weight_down, input_mix_weight_up)` 绑定为**成对 `< 18.0 dB` Q8 回退单元**并在落盘前跑快核契约自检。
    - **找对参照系**：对自研 `MIVFP4e` 主模型，以 **BF16 数学语义 + 目标 `MIVFP4e` 双跑 `0-bit` SHA256 确定性 + 长文 PPL / 128K–256K Passkey** 为准，**严禁拿社区 `oQ4e` (`affine4`) + MLX 的舍入细节倒逼修改 `MIVFP4e` 主路径**。
18. **定律 18 — 实机测速与基准双口径铁律**：
    - **M4 速度 ≠ M5 Ultra 速度**：Apple9/小核机仅用于 `0-ULP` 与轻量逻辑校验；一切性能去留与 Apple10 `MTLBinaryArchive` 溢出审计须在真实 Apple10（M5 系列）洁净环境（隔离 `HOME`、显式 `--prefill-linear-mode w4a8 --prompt-lookup off`）上串行执行。
    - Stage 1 转码后必跑 5 秒 `T=1 vs T=64` 真实问答 logits 对拍；多并发基准必须分列 **`单流 Decode`**、**`合计纯 Decode`**（剔除冷预填 TTFT）与 **`含预填 E2E`**，且使用连贯代码/技术语料 + `<= 8` token 唯一前缀 nonce，严禁随机白噪声 token ID。

---

## 3. 统一内存容量准入方程（Unified Memory Admission Model）

设物理内存为 $R\text{ (GiB)}$，实测推荐工作集 $W_{\text{ws}}$（96 GiB 实测 `77.76 GiB` = `81.0%`；256 GiB 实测 **`240.0 GiB` = `93.75%`**）。在多核共存下，可用额度必须受宿主机 `memory_budget_bytes` 与 $W_{\text{ws}} - H_{\text{os}}$ 双上界硬钳位：

$$W_{\text{shared}}(\text{pretiled .miv v2/v2.1}) + B \times S_{\text{slot}}(L, \text{kv\_dtype}) + P_{\text{cache}} \le \min\!\big(W_{\text{ws}} - H_{\text{os}},\; \text{memory\_budget\_bytes}\big)$$

- **`Qwen3.8-27B-MIVFP4e`（`15.24 GiB`，含 `0.86 GiB` 文本零开销 VLM 塔）**：`affine4_g128` 64K 纯 AR Peak UMA `15.69–16.45 GiB`，256K 冷预填 `20.18 GiB`；推荐并发 `B = 1–4`（256 GiB）/ `B = 1–2`（96 GiB）。
- **`Qwen4-35B-A3B-MIVFP4e`（`31.74 GiB` + `402 MiB` DFlash2-MIVFP4）**：开启 DFlash2 自动跳过内嵌 MTP 与共享 MTP KV，峰值 UMA `55.5–67.4 GiB`（较内置 MTP 省 `37–49.6 GiB`）；推荐并发 `B = 1–4`（高吞吐批处理可达 `B = 8`）。
- **`Qwen3.8-Flash-Next-MIVFP4e`（`180B-A6.04B` + `~30 GiB` PLE）**：开启 `DFlash2-Q8`（`740 MiB`）跳过内嵌 MTP 后常驻约 `125 GiB`（PLE 支持驻留或 SSD `mmap` 按需卸载）；256 GiB 推荐并发 `B = 1–2`。

---

## 4. Apple M5 全系 8 档 SKU 分级调优矩阵

| 硅片档位 (`profile_id`) | GPU / NAX 核数 & ANE | 带宽 (实测/标称) | 常见内存档位 | Prefill & ANE (`ane_cal_v4_m5all`) | Verify `SK` (`N<65K` / `lm_head` / `BF16`) | Split-KV 起点 / 分片 (`≈cores/4`) | 推荐定位 |
|---|---:|---|---|---|---|---|---|
| **M5 Base 8c** (`apple-m5-8gpu`) | `8 / 8` + 1-Die ANE (`16c`) | `153 GB/s` | `16–32 GB` | `W4A8` + `Sage2` + `ANE(auto)` (`chunk=1024`)；GDN `K_dv=8` | `1 / 1 / 2` | `4096 / 2` | `16–24GB` 主力 `≤14B`；`32GB` 跑 `27B` `B=1`（`memory` 工作区） |
| **M5 Base 10c** (`apple-m5-10gpu`) | `10 / 10` + 1-Die ANE (`16c`) | `153 GB/s` | `16–32 GB` | `W4A8` + `Sage2` + `ANE(auto)` (`chunk=1024`)；GDN `K_dv=10` | `1 / 1 / 2` | `4096 / 3` | 同上，`K_dv=10` 零尾波 |
| **M5 Pro 16c** (`apple-m5-pro-16gpu`) | `16 / 16` + 1-Die ANE (`16c`) | `307 GB/s` | `24–64 GB` | `W4A8` + `Sage2` + `ANE(auto)` (`chunk=1024`)；GDN `K_dv=8` | `2 / 2 / 2` | `2048 / 4` | `48–64GB` 稳跑 `27B` `B=1..2` 或 `Qwen4-35B-A3B` `B=1..2` |
| **M5 Pro 20c** (`apple-m5-pro-20gpu`) | `20 / 20` + 1-Die ANE (`16c`) | `307 GB/s` | `24–64 GB` | `W4A8` + `Sage2` + `ANE(auto)` (`chunk=1024`)；GDN `K_dv=10` | `2 / 2 / 2` | `2048 / 5` | 同上，`balanced` 工作区 |
| **M5 Max 32c** (`apple-m5-max-32gpu`) | `32 / 32` + 1-Die ANE (`16c`) | `460 GB/s` | `36–128 GB` | `W4A8` + `Sage2` + `MInf` + `ANE(auto)`；GDN `K_dv=8` | `4 / 2 / 4` | `2048 / 8` | `64–128GB` 跑 `27B` `B=2..4` 与 `Qwen4-35B-A3B` `B=2..4` |
| **M5 Max 40c** (`apple-m5-max-40gpu`) | `40 / 40` + 1-Die ANE (`16c`) | `614 GB/s` | `48–128 GB` | `W4A8` + `Sage2` + `MInf` + `ANE(auto)`；GDN `K_dv=10` | `4 / 2 / 4` | `2048 / 10` | 单人工作站甜点，`128GB` 可承载 `27B` 与 `Qwen4-35B-A3B` 全速 |
| **M5 Ultra 64c（已实测）** (`apple-m5-ultra-64gpu`) | `64 / 64` + Dual-ANE (`32c`) | 实测 `1,095 GB/s` | `96 GB` (`WS=77.8 GiB`) | `W4A8` + `Sage2` + `MInf` + 2-Die `ANE(auto)` (`chunk=2048`)；GDN `K_dv=8` | `8 / 2 / 4` | `2048 / 12` | 最高单核带宽比（`18.75 GB/s/核`）；`27B` 与 `35B-A3B` 推荐 `B=1..2` |
| **M5 Ultra 80c（已全面实测）** (`apple-m5-ultra-80gpu`) | `80 / 80` + Dual-ANE (`32c`) | 实测 `992–1,100 GB/s` | `256 / 512 GB` (`WS=240 GiB`) | `W4A8` + `Sage2` + `MInf` + 2-Die `ANE(auto)`；GDN `K_dv=8/10` | `8 / 2 / 4` | `2048 / 16` | 全矩阵标杆：承载 `27B` (`B=1–4`)、`Qwen4-35B-A3B` (`B=1–8`) 与 `Flash-Next` (`B=1–2`) |

### 4.1 新硅片四步校准与审计 SOP

```bash
# 1. 自动识别目标 M5+ SKU 并加载隔离环境变量
eval "$(python3 miv/tools/m5_silicon_profile.py --shell-env)"

# 2. H0 双峰值硬件计数器标定 + H1 五大算子族扫描（Base/Pro/Max 传 --allow-m5-series）
./miv/tools/run_m5_ultra_capability.sh --allow-m5-series --iterations 50
./miv/tools/run_m5_ultra_tuning.sh --allow-m5-series --stages h1_l,h1_a,h1_g,h1_c,h1_m --iterations 30
python3 miv/tools/m5_silicon_profile.py \
  --emit-calibration-template "docs/backend/silicon-calibrations/${M5_SILICON_PROFILE_ID}.json"

# 3. 执行 Apple10 四层 <= 16 KiB / <= 10 KiB SRAM & 0 B AGX 溢出强制审计
python3 scripts/verify_apple10_sram_spills.py --build-dir build/release --all

# 4. 子层 TFLOPS 剖析与预填矩阵复核
python3 scripts/bench_m5ultra_prefill_matrix.py --help
```

---

## 5. 常见真机踩坑与排雷速查表（Troubleshooting）

| 真机症状 | 物理/工程根因 | 立即排查与根治动作 |
|---|---|---|
| **宽块预填卡在 `125–135 TF`** | TG SRAM 越 `10.0 KiB` 跌至 `2 TGs/core`，或 `256t` 越 `96` GPR 悬崖，或隐式 AGX spill | 跑 `verify_apple10_sram_spills.py --all`；改 `128t` + `union` 压回 `<= 10.0 KiB` 与 `0 B` spill |
| **超长上下文（`128K–256K`）偶发 `NaN` 但在 `4K` 正常** | 循环复用 TG SRAM 槽位漏 `if (step > 0) threadgroup_barrier`，被尾块 `0xffffffffu` 触发 WAR 竞争 | 审计跨步复用 TG 数组补屏障，并跑 `MTL_SHADER_VALIDATION=1` |
| **新模型 `T >= 25` 预填乱码，但 `T=1` 正常** | 与老架构撞局部形状（如同 `E=256, K=8`）未加架构门控误进旧融合路径 | 补显式架构族门控 + `// [MODEL:<Name>]`；Stage 1 必跑 `T=1 vs T=64` 5 秒对拍 |
| **`B=4` 并发单测报 `diverged from serial oracle`** | `M >= 9` NAX 块核未挂接 `LinearNumericPolicy::RowExactPortableV1` 门控，致 `~1 ULP` 累加顺序差异翻盘 | 先打 `rel_l2` 与 top-2 差值秒判；在 `RowExactPortableV1` 下退回 `RowExact` / `M <= 8` |
| **多轮工具流 L3 `PostDecode` 命中 `0%`** | 写入/查询对 `tool_calls[].arguments` 规范化不一致，或末尾 `cache_control` 使 `SharedPinned` 吞并 `PreGenHistory` | 共用 `normalize_single_message_ordered` + `l3_canonical_index_` + `pregen_history_token_offset` |
| **`DFlash2` `AL = 1.0` 全拒或加载报错** | 未按上游训练定义对齐特征抽头（SpecForge `L_i+1` post-PLE vs `incoai` 4-stream HC 均值），或未兼容 `is_causal: true` | 核对草稿仓库 `patches/` 与 `config.json` 后按架构/抽头类型精确分流 |
| **修精度陷入死循环、反复微调舍入** | 拿社区 `oQ4e` (`affine4`) + MLX 错当自研 `MIVFP4e` 主模型的黄金参照 | 直查目标 `.miv` manifest；对 `MIVFP4e` 以 BF16 语义 + 自身 `0-bit` SHA256 + 长文 PPL/Passkey 为准 |
| **升级 GPU 核后开 ANE 反变慢 `-5% ~ -8%`** | 复用了旧版 `ane_cal_v*` 磁盘校准缓存 | 递增 `miv/src/ane/ane_dual_offload.mm` 的 `ane_cal_v*` 命名空间重跑 Canary |
| **冷加载 `phys_footprint` 接近模型 `2×`** | 使用了未预重排制品触发了运行时影子重排 | 使用 `packer/m5_artifact.py convert --nax-pretile` 生成 `.miv v2/v2.1` |
