# Apple M5 全系硅片推理优化与校准实战手册（`m5-series-optimization-playbook` v2.0）

> **版本基线**：`v2.0`（同步 `miv-v0.05` · **Apple M5 Ultra 80 核 GPU / 256–512 GiB** + **M5 Ultra 64 核 GPU / 96 GiB** `applegpu_g17d` / Family 10 + Dual-ANE `h17g` / `macOS 27.2.1` 历经 `m5rt.1 → m5rt.16 → miv-v0.02 → Phase 1–3.1 → mivfp4` 全阶段真机实测提炼的 **14 条 Apple10 工程定律**与全系调优手册）  
> **配套工具与权威数据**：[`miv/tools/m5_silicon_profile.py`](../../miv/tools/m5_silicon_profile.py) · [`scripts/verify_apple10_sram_spills.py`](../../scripts/verify_apple10_sram_spills.py) · [`apple-m5-ultra-80gpu.json`](../backend/silicon-calibrations/apple-m5-ultra-80gpu.json) · [`apple-m5-ultra-64gpu.json`](../backend/silicon-calibrations/apple-m5-ultra-64gpu.json) · [`m5ultra_phase3_1_256k_acceptance.md`](../benchmarks/m5ultra_phase3_1_256k_acceptance.md) · [`qwen-mxfp4-oq4e-silicon-squeeze-skill.md`](../dim-guides/qwen-mxfp4-oq4e-silicon-squeeze-skill.md)

---

## 1. Apple10 (M5) 核心硬件不变量、SRAM 封顶公式与真机硬红线

在 M5 系列 GPU（`MTLGPUFamilyApple10`）与 Dual-ANE（`h17g`）上编写与调优 Metal 4、Compute ICB 与 `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`（NAX）微内核，必须严守以下四条经真机血洗确立的物理硬红线：

### 1.1 `MTLIndirectComputeCommand` `2 GiB` 权重分段红线（防 `4 GiB` 静默回绕）

- **实测陷阱**：即使 macOS 27 在 256 GiB M5 Ultra 上报告单 `MTLBuffer` 上限 `max_buffer_length = 180 GiB`（`193,273,528,320 B`），Apple Silicon 硬件在通过 **Compute ICB** 编码缓冲偏移时，对 **`offset >= 4 GiB`（`4,294,963,200 B`）会发生 32-bit 无符号静默截断回绕**，且 Metal Validation 不报错。
- **硬准则**：不可变权重池单段硬钳定 **`<= 2 GiB`**（`miv/src/materialization.cpp`）；加载期辅助段（`Q5High1Cache`、`sb_tiled`）硬钳定 **`<= 1 GiB`**；多槽 `SharedKvArenaPool` 单 slab 与绑定视图偏移严格 `< 2 GiB`。

### 1.2 `32 KiB` 物理 SRAM 池下的全局 `<= 16.0 KiB` / 高驻留 `<= 10.0 KiB` 封顶定律（Prefill & Decode 全适用）

- **硬件常数**：Apple10 每核物理 Threadgroup Memory 上限为 **`32,768 B`（`32 KiB`）**，`thread_execution_width = 32`，`max_threads_per_threadgroup = 1024`。
- **关键认知升级（为什么绝对不能用 `24–28 KiB`）**：
  - 任何静态 TG SRAM **`> 16,384 B`（`16.0 KiB`）** 的核在 Apple10 上都会被硬砍为 **`1 TG/core`**，彻底丧失跨 TG 屏障延迟隐藏能力！早期 Wave-1 中 `27 KiB` `out64`、`29 KiB` GQA ping-pong、`26.5 KiB` `Sage2` 全部因此倒退 `-10% ~ -110%`，而 `28 KiB` `BM=32 SK=8 SwiGLU` 同样压死了多流 Verify 并发。
  - **全库强制封顶**：现行 `miv/` 通过 `scripts/verify_apple10_sram_spills.py --all` 在全部 **15 个 `.metallib`（`2,656` 个 `icb=0/1` PSO，含全部 Decode/Verify 与 Prefill 核）** 上硬性执行以下三档封顶 + **`0 B` AGX 寄存器溢出**：

| 核类别与典型算子 | 线程数 / TG | 硬封顶 TG SRAM | 实测最大值 (`miv-v0.05`) | 每核并发驻留 | 80c M5 Ultra 真机实测表现 |
|---|---:|---:|---:|---|---|
| **W4A8 Linear / Mode B SWI8** (`w4a8_nax`, `mivfp4`) | **`128t` (`4` SGs)** | **`<= 10.0 KiB`** (`10,240 B`) | `8,704 B` (`mivfp4`)<br>`9,504 B` (`MXFP4`)<br>`10,000 B` (`oQ4e` SWI8) | **`3 TGs/core`** (`12` SGs, `<= 128` GPR) | `oQ4e` **`161.5–166.9 TF`** 活网（微基准 `170.8 TF`）；`MXFP4` **`150.1–154.5 TF`** 活网；**`0 B` spill** |
| **无损 `BF16` `out64` / MoE `out64` / GDN `dv16_flex`** | `128t` (`4` SGs) | **`<= 10.0 KiB`** (`10,240 B`) | `9,216–9,472 B` | **`3 TGs/core`** | 消除 Wave-1 `-10%` 回归；GDN `dv16_flex` 64c/80c 精确满波；**`0 B` spill** |
| **Exact GQA Prefill (`BK=16, WN=4`)** | `256–384t` | **`<= 14.0 KiB`** (`14,336 B`) | `14,336 B` | **`2 TGs/core`** | `64–70 TF` Direct-L1 `Frag16x16` + LPT 逆序；**`0 B` spill** |
| **Zero-Spill `SageAttention2` (`WN=4`) & `MInference`** | `256t` (`WN=4`) | **`<= 16.0 KiB`** (`16,384 B`) | `15,520 B` (`Sage2`)<br>`11,264 B` (`MInf`) | **`2 TGs/core`** | Dense `Sage2` 256K 提速 `2.52×` 反超 `Exact`；`+MInf` `256K` **`106.65 s`**（`3.26×`）；**`0 B` spill** |
| **Decode/Verify `BM=8/16/32 SK=1..8` Linear & SwiGLU** (`affine_nax`, `mxfp4_nax`, `bf16_nax`) | `64–256t` | **`<= 16.0 KiB`** (`16,384 B`) | `<= 16,384 B` *(旧版 `28 KiB` 已根除)* | **`>= 2 TGs/core`** | `union` 折叠 `kloop`/`parts` + `kAOpBM` 子分块保 **`<= 16 KiB`** 与 `100% 0-ULP`；`B=4` DFlash2 **`500.6 tok/s`** |
| **Decode 压缩 KV 2-SG Split-KV (`affine4_g128`)** | `64t` (`2` SGs) | **`<= 16.0 KiB`** (`16,384 B`) | `15,872 B` | **`>= 2 TGs/core`** | `union scores/p` + `acc_hi[2][32][44]` 显式卸压消除 `c_acc` spill；64K AR 仅衰减 `-4.1%`；**`0 B` spill** |
| **`T=1..2` 纯 AR `SIMD QMV` & 3-Dispatch `moe9`** | `64–256t` | **`<= 4.0 KiB`** | `0–4,096 B` | 带宽打满 | 27B MXFP4 **`64.63 tok/s`**、35B MoE **`216.44 tok/s`**（`B=8` **`846.29 tok/s`**）；`0 uitofp / 0 alloca` |

### 1.3 Apple10 NAX 实测双峰值与线程数 × GPR 驻留悬崖

- **实测双峰值（80 核 M5 Ultra `applegpu_g17d`）**：
  - **`INT8 × INT8 -> INT32`**（`2× matmul2d(32,32,32)`）：**`165–173 TFLOPS`**（活网 `161.5–166.9 TF`）——比 `BF16` 快 **`1.44×`**！
  - **`BF16 / FP16 -> FP32`**（`16×32×16`）：**`118.4 TFLOPS`**（活网 `~101 TF`）。
  - 原生硬件 **`FP4 × FP4`（`87.7 TF`）** 与 **`FP8 × FP8`（`81.1 TF`）** 均受制于 Apple10 硬件管线天花板，全面落后于 `INT8 × INT8`！
- **`128t @ 128 GPR` vs `256t @ 96 GPR` 悬崖（Phase 3.1 关键发现）**：
  - 在 Apple10 上，`256` 线程/TG 一旦越过 **`96` GPR** 即坠落至 `1 TG/core`（仅 `8` SGs/core）；而 **`128` 线程/TG（`4` SGs）配合 `<= 10.0 KiB` SRAM 可在高达 `124–126` GPR（`0 B` 溢出）下稳守 `3 TGs/core = 12 SGs/core`**！这正是 Zero-DRAM `128t BM=64 SWI8` Mode B 击败 `256t`（`+16.4%` MXFP4 / `+8.6%` Affine）的微架构秘密。

### 1.4 Decode/Verify `SK` 归约与 `kAOpBM` 封顶公式

传统未折叠归约公式 $\text{TG\_Bytes}_{\text{SwiGLU}} = (SK - 1) \times 2 \times \frac{BM \times BN}{32} \times 128\text{ B}$ 在 `BM=32, BN=16, SK=8` 时膨胀至 **`28 KiB`**。现行标准要求采用 **生命周期 `union` 复用 + 编译期子分块 `kAOpBM`**，确保对任意 `(BM, BN, SK, Mode)` 恒有：
$$\text{TG\_Bytes} = \max\!\big(\text{sizeof}(\text{kloop}(kAOpBM)),\; \text{sizeof}(\text{parts}(kAOpBM))\big) \le \mathbf{16,384\text{ B}}$$
同时严格保留 **`SK > 1 => RF = 1`**（防累加器与归约区同步膨胀 `RF` 倍）与 **`SK <= 2 => NSG = 2` / `SK >= 4 => NSG = 1`**（防 `512` 线程驻留断崖）。

---

## 2. 十四条经 Apple10 真机实测确立的 M5 核心性能优化定律

### 第一组：存储、ICB 与 Decode 带宽基础定律（`m5rt.1`–`m5rt.16` + `miv-v0.02`）

1. **定律 1 — 离线 `.miv v2/v2.1` 预重排与 `pi_64` 四元组单副本零拷贝**：
   - 使用 `packer/m5_artifact.py convert --nax-pretile` 离线写出 `oq_nax_lane_g{64,128}_v2`（`pi_64` 对合重排 + `FWHT-64`）、`mx_nax_tiled_bk128_v1` 或 `mivfp4_{e2m1,gauss}_g64_s16_v1`，消除运行时重排双份驻留（27B-MXFP4 `27.0 → 14.0 GiB`，27B-oQ4e 相比 `.miv v1` 省去 **`+13.0 GiB`** 影子缓冲 `36.27 → 23.26 GiB`），单份权重零拷贝直通 `M=1..2` QMV、`M=4..16` Verify 与 `M>=32` W4A8 Prefill；配合多 P 核并行校验将冷启动压至 `~1.8–4.6 s`。
2. **定律 2 — 单核高带宽比下的 GQA `Split-KV` 前移与按核数单调分片**：
   - 对 `kv_heads <= 8` 模型（如 27B `kv_heads=4`、35B `kv_heads=2`），由于 M5 全系单核带宽比恒定在 `~15–19 GB/s/核`，在 **Pro / Max / Ultra（`16c–80c`）** 上统一于 `L >= 2048` 默认启用 2-SG `s512` NAX `Split-KV`（64c 实测 `L=32K` 提速 **`44.53×`**；`miv-v0.02` 设为默认后 20K–34K `DFlash2` Verify 从 `93.45 ms` 骤降至 **`23.3–24.7 ms`（`4.0×`）**；仅 Base `8c/10c` 起步于 `4096`），而最大分片数 `split_kv_partitions` 按 `≈ cores/4` 严格单调缩放（`16/12/10/8/5/4/3/2`），且门控于 `total_tgs >= gpu_cores` 防短序列饿死核心。
3. **定律 3 — 三态分流与 `0-ULP` 双轨契约**：
   - `M=1..2` 纯 AR（`TDom=1` 默认开启）：走零 `uitofp` 预重排直读 `SIMD QMV`（`0x6400u | q` / `E2M1` 次正规安全解码 / `mivfp4` 64-bit 立即数移位）+ `Q5High1Cache`（`-50%` 高位流量）+ `sb_tiled`（消灭 `8×–16×` 跨页放大）+ `0`-dispatch 原子 `add_rmsnorm` + `3`-dispatch `moe9`，80c 跑出 27B MXFP4 **`64.63 tok/s`**、35B MoE **`216.44 tok/s`**；
   - `M=2..32` 投机 Verify / 中并发（`TDom=0`）：走 `W4A16` 硬件固定功能 `BM=8/16/32 SK=8`（`<= 16 KiB`）+ `Q5` 1-bit `q5_h1`，锁定 **`100%` `0-ULP`**；严禁 `M>=3` 多行标量 PSO（撞 `0.08×` 标量 FMA 墙）。
4. **定律 4 — 单 ICB 原位采样、多子图常量清空与 `DFlash2` 8-SG 草稿突破**：
   - 多槽打包 `run_packed_batch_and_sample` 将每步压平为 `1` 条 Compute ICB（`0 B` logits 散射），每槽动态采样参数注入唯一槽位标签防 `Encoder::dynamic` 去重折叠；多子图切换必须 `Encoder::dynamic_parameters.clear()`；
   - `DFlash2` `omlx_m5_draft_attention` 升级为 **8-SG（`256t`）协同在线 Softmax**（`0 B` 溢出，`>= 2K` 草稿提速 **`2.1×`：`13.5 → 6.5 ms`**）+ 同槽 `retain_frontier` 复用草稿环形 KV，80c `B=4` DFlash2 达 **`500.57 tok/s`**（`oQ4e`）/ **`496.60 tok/s`**（`MXFP4`），35B `B=8` 达 **`846.29 tok/s`**！
5. **定律 5 — `affine4_g128` 零溢出 2-SG KV 压缩 + UMA 滚动前缀 + `<think>` 零回读预锚点**：
   - `affine4_g128` 通过 `A5Nax2SgTgStorage`（`<= 15,872 B`，`acc_hi` 卸压实现 `0 B` spill）将 64K KV 压缩 **`-71.8%`**（`4.00 → 1.13 GiB`），80c 64K 纯 AR Peak UMA 仅 **`15.69 GiB`**，2K→64K 速度衰减仅 **`-4.1%`**（`61.42 → 58.92 tok/s`）；
   - `UmaCheckpointPool` + `retained_kv_pages_` 唯一页计费 + `1×` `supersede_entry_id` 实现 10 轮 AR 内存漂移 **`+0.02 MB`**；`<think>` 零回读预解码锚点将剥离思考链后的 20K Turn 2+ TTFT 从 `~9.7 s` 压至 **`~0.25–0.30 s`**。
6. **定律 6 — `Native MTP` 白名单零中心修复与解耦草稿链**：
   - `+1.0f` 遗留修复严格限定 `{q_norm, k_norm, post_attention_layernorm, mtp.norm}`，绝对禁碰 `pre_fc_norm_embedding`（防静默暴跌 `-13+` pp 接受率）；`d >= 1` 链式步与共享 `[1, V]` `lm_head` 解耦直走 `KL32` 提速 `~45%`，80c 27B-oQ4e MTP 单流 **`140.48 tok/s`**、`B=4` **`434.92 tok/s`**。

### 第二组：Phase 1–3.1 预填核、SRAM/溢出、注意力与 Dual-ANE 2.0 深化定律

7. **定律 7 — 全局 `<= 16.0 KiB` / 高驻留 `<= 10.0 KiB` 与四层 `0 B` AGX 溢出硬门禁**：
   - `metal-objdump` 文本搜索不可信；必须用 `scripts/verify_apple10_sram_spills.py --all` 在 `icb=0/1` 双检公开 API SRAM + AGX `RuntimeState` (`u32[42]` GPR / `u32[45]` `spill_bytes == 0`) + `MTLBinaryArchive` + `MTL_SHADER_VALIDATION=1`（`2,656/2,656` PSO 零溢出）。
8. **定律 8 — `INT8×INT8` `W4A8` + `FWHT-64` 是 Apple10 预填算力与精度双冠（淘汰 `W4A4` / `TgMxfp8` / `TgMxfp4`）**：
   - `2× 32×32×32 INT8×INT8` 在 `oQ4e` 上活网达 **`166.9 TF` QKV / `161.5 TF` Mode B**，配合离线+在线 5 步 `simd_shuffle_xor` `FWHT-64`，`16K` PPL 反向击败无损 `BF16`（`oQ4e`: `3.17 vs 4.93`；`mxfp4`: `1.4285 vs 1.4532`）；硬件 `TgMxfp4`（`87.7 TF`）与 `TgMxfp8`（`81.1 TF`）双双撞硬件管线墙，而 `W4A4`（即便 `Hybrid QK-A8`）又慢又掉 PPL，禁止暴露给终端用户。
9. **定律 9 — Zero-LUT `B1_swar` MXFP4 + Zero-DRAM `128t BM=64 SWI8` Mode B**：
   - 用 `512 B` TG SRAM LUT + SWAR 位移 + $|\Delta e| \le 3$ Shift-Merge（覆盖 `99.999666%` 真权重）+ `0x77777777u` 零块豁免消灭所有主机 LUT 访存（`153.2 TF`）；用 **`128t` (`4` SGs) + `s0_sram[128]` + `union SwiBuf[64×68]`（`9,504–10,000 B <= 10.0 KiB`）** 绕过 Apple10 `256t@96`-GPR 悬崖并在单遍内砍掉 **`-4.56 GiB/chunk`** SwiGLU DRAM 流量，Mode B 跃升至 **`150.1 TF`（MXFP4）/ `161.5–164.5 TF`（oQ4e）**。
10. **定律 10 — 注意力三原则：`BK=16/WN=4` Exact、`WN=4 (<=15.5 KiB)` `FP16-PV` `Sage2` 与跨步 WAR 屏障铁律**：
    - Exact GQA 用 `<= 14.0 KiB` `BK=16, WN=4` Direct-L1 + LPT 逆序（击败 `29 KiB` ping-pong）；
    - `Sage2` 用 `WN=4 (D_SLICE=64)` 减半 `O_acc`/`ct_q` 消灭溢出并锁死 **`FP16 P×V`**（比 `MXFP8 P×V` 快 `3.22×` 且 PPL 差小 `9.2×`），使无稀疏 Dense `Sage2` 256K 提速 `2.52×`（`735.8s → 260.0s`）反超 Exact；叠加 `MInference` 将 256K 压至 **`106.65 s`（`2,457 tok/s`, `3.26×`, `192/192` NIAH）**；
    - **WAR 屏障铁律**：任何循环内跨步复用 TG 槽位（如 `attention_sage2.metal:1581` 复用 `tg_mem.fac[0..15]`）写入前必须在 `step > 0` 加 `threadgroup_barrier`，防 `0xffffffffu`（`-NaN`）污染上一步 PV 重缩放。
11. **定律 11 — GDN 波次对齐 `dv16_flex`（`9.0 KiB`）与 Hybrid `GDN-CacheBlend`**：
    - 用持久化步幅任务循环 `dv16_flex_c64`（`K_dv ∈ {8, 10}`, `9,216 B`, `3 TGs/core`）替代固定 `dv64`，令全部 8 档 M5 SKU 均实现零尾波满载：`8c/16c/32c/64c` 走 `K_dv=8`，`10c/20c/40c` 走 **`K_dv=10`**（`Hv=48 → 480`、`Hv=32 → 320` 精确整除核数），`80c` 27B 走 `K_dv=8`（单波 `384 <= 400`）、35B 走 `K_dv=10`（`320`）；
    - `GDN-CacheBlend`（`<= 9.0 KiB`, `0 B` spill）以 `M_c` 转移矩阵 + `18%` HKVD 令 `16K–128K` 乱序多文档 RAG 暖预填提速 **`4.08×–4.57×`**（最高 `8,156 tok/s`, `100%` QA；注意 `252K` 不宜同时叠加 `92%` MInference + `18%` HKVD）。
12. **定律 12 — 全系 Apple10 ANE 三铁律（Bank 分片、`K > 8K` 禁区、Canary + 缓存键递增）与 1-Die/2-Die 自适应**：
    - 单 Bank 硬钳定 **`<= 24` procs / `<= 320 MiB/die`**（Ultra `FP16 SwiGLU` `<= 22` procs / `<= 512 MiB/die`，防 `ANECompilerService` 挂死 `>6 min`，冷编译 `358s → 6.6s`）；
    - 严禁卸载 `K > 8K` 投影（`down_proj K=17,408` 触发 `6.4×` 激活 SRAM 悬崖 `13.81 → 2.16 TF`），`Auto`（全系 Apple10 1-die/2-die 统一走 `FP16 SwiGLU + K<=8192 + Canary`）与显式 `CompactInt8` 均默认受 `max_in_features = 8192` 护栏保护；
    - 强制 Layer-0 Canary（`<= 0.96`）守门，且 **GPU 预填核或调度策略每次升级必须递增 `ane_cal_v*` 命名空间（现行 **`ane_cal_v4_m5all`**）**防旧缓存导致 `-6.4%` 倒退；1-die/2-die 均支持 NAX 波次削尾（`compute_ane_wave_snapped_alphas` 至多返回 2 个波次对齐候选）、异步 `gdn_z` 与 MoE `MoeSharedExpertFfn`。
13. **定律 13 — `mivfp4` / `mivfp4e` 软硬协同编码与 `[oq_requant_forbidden]`**：
    - 利用 `int8_t` `[-127, 127]` 余量把 `G=16` 4-bit 子缩放折叠入 `G=64` 超块（`4.50 bpw`），64-bit 立即数移位零 LUT，零偏置去掉 `ra` 将 W4A8 SRAM 压至 **`8.50 KiB` (`8,704 B`)**；`BF16/FP16/FP8` 进 `encoder/` 5 级 SpinQuant + `MACaQ`，`MXFP4/NVFP4` 进 `packer/` 无损直转 `mivfp4_e2m1`，**社区 `oQ4e` 严格保留原生 `oq_nax_lane_g64_v2` 禁止二次有损量化**。
14. **定律 14 — 局部 `-ffast-math` 白名单隔离与 Canonical Pad-on-Pack**：
    - 仅 `attention_affine4.metal` 与 `attention_nax_prefill.metal` 启用 `-O3 -ffast-math`（用 `half4(ushort4(...))` 禁 `0x6400` 减法，用 `kNegInf` 替 `-INFINITY`）；其余全部 `.metal` 保持 `-fno-fast-math`；打包期将 `K` 与耦合的 `Gate/Up ↔ Down` 对齐至 `64`，保证全模型无条件跑满融合 Mode B。

---

## 3. 统一内存容量准入方程（Unified Memory Admission Model）

设物理内存为 $R\text{ (GiB)}$，实测推荐工作集 $W_{\text{ws}}$（96 GiB 实测 `77.76 GiB` = `81.0%`；256 GiB 实测 **`240.0 GiB` = `93.75%`**，即 `257,698,037,760 B`）。在多核共存下，可用额度必须受宿主机 `memory_budget_bytes` 与 $W_{\text{ws}} - H_{\text{os}}$ 双上界硬钳位：

$$W_{\text{shared}}(\text{pretiled .miv v2/v2.1}) + B \times S_{\text{slot}}(L, \text{kv\_dtype}) + P_{\text{cache}} \le \min\!\big(W_{\text{ws}} - H_{\text{os}},\; \text{memory\_budget\_bytes}\big)$$

- **`Qwen3.8-27B`（`.miv v2` 预重排，实测 Peak UMA）**：
  - `BF16 KV`：单槽 `32K = 2.85 GiB`、`64K = 4.85 GiB`、`128K = 8.85 GiB`；
  - **`affine4_g128` KV（推荐生产默认，`-71.8%` KV）**：27B-MXFP4 `64K` 洁净 Peak UMA 仅 **`15.69 GiB`**，`256K` 冷预填 Peak UMA 仅 **`19.35 GiB`**（`oQ4e` `23.29 GiB`）！
- **`Qwen3.6-35B-A3B MoE`（`kv_heads = 2`）**：`BF16 KV` `64K = 1.94 GiB/槽`，`affine4_g128` 可轻松承载 `B = 8..16 @ 64K–128K`。

---

## 4. Apple M5 全系硅片分级调优手册（官方 8 档 Base / Pro / Max / Ultra 全覆盖）

### 4.1 全家族 8 档官方 SKU 规格、实测标定与推荐工作负载总表

| 硅片档位 (`profile_id`) | GPU / NAX 核数 & ANE | 带宽 (实测/官网) | 常见内存档位 | 预重排 `.miv v2/v2.1` | Prefill 推荐配置与 ANE (`ane_cal_v4_m5all`) | Verify `SK` (`N<65K` / `lm_head` / `BF16`) | Split-KV 起点 / 分片 (`≈cores/4`) | 主力生产定位与实测/先验标杆 |
|---|---:|---|---|:-:|---|---|---|---|
| **M5 Base 8c**<br>`apple-m5-8gpu` | `8 / 8`<br>+ 1-Die ANE (`16c`) | **`153 GB/s`** | `16–32 GB` | **强制必开** | `W4A8` + `Sage2` + `ANE(auto)`（1-die `FP16 SwiGLU`, `K<=8192`, `chunk=1024`, `α=0.30/0.24`, `Canary`）；GDN `dv16_flex` `K_dv=8` 满波 | `SK=1` / `1` / `2` | **`4096` / `2`** | `16–24GB` 主力 `≤14B`；`32GB` 跑 `27B` `B=1 @ 8K–16K`（`K=3`；小内存建议 `memory` 工作区） |
| **M5 Base 10c**<br>`apple-m5-10gpu` | `10 / 10`<br>+ 1-Die ANE (`16c`) | **`153 GB/s`** | `16–32 GB` | **强制必开** | `W4A8` + `Sage2` + `ANE(auto)`（1-die `FP16 SwiGLU`, `K<=8192`, `chunk=1024`, `α=0.28/0.22`, `Canary`）；GDN `dv16_flex` **`K_dv=10` 满波** | `SK=1` / `1` / `2` | **`4096` / `3`** | `16–24GB` 主力 `≤14B`；`32GB` 跑 `27B` `B=1 @ 8K–16K`（`K=3`；小内存建议 `memory` 工作区） |
| **M5 Pro 16c**<br>`apple-m5-pro-16gpu` | `16 / 16`<br>+ 1-Die ANE (`16c`) | **`307 GB/s`** | `24–64 GB` | **强制必开** | `W4A8` + `Sage2` + `ANE(auto)`（1-die `FP16 SwiGLU`, `K<=8192`, `chunk=1024`, `α=0.26/0.20`, `Canary`）；GDN `dv16_flex` `K_dv=8` 满波 | `SK=2` / `2` / `2` | **`2048` / `4`** | `48–64GB` 稳跑 `27B + DF2 B=1..2` 或 `35B MoE B=1..4`（`K=4`；`B>=3` 自动带宽门控） |
| **M5 Pro 20c**<br>`apple-m5-pro-20gpu` | `20 / 20`<br>+ 1-Die ANE (`16c`) | **`307 GB/s`** | `24–64 GB` | **强制必开** | `W4A8` + `Sage2` + `ANE(auto)`（1-die `FP16 SwiGLU`, `K<=8192`, `chunk=1024`, `α=0.22/0.16`, `Canary` + 双波次对齐）；GDN `dv16_flex` **`K_dv=10` 满波** | `SK=2` / `2` / `2` | **`2048` / `5`** | `48–64GB` 稳跑 `27B + DF2 B=1..2` 或 `35B MoE B=1..4`（`K=4`；多模型可选 `balanced` 工作区） |
| **M5 Max 32c**<br>`apple-m5-max-32gpu` | `32 / 32`<br>+ 1-Die ANE (`16c`) | **`460 GB/s`** | `36–128 GB` | **强制必开** | `W4A8` + `Sage2` + `MInf` + `ANE(auto)`（1-die `FP16 SwiGLU`, `K<=8192`, `chunk=1024`, `α=0.14/0.11`, `Canary`）；GDN `dv16_flex` `K_dv=8` 满波 | `SK=4` / `2` / `4` | **`2048` / `8`** | 均衡工作站：`64–128GB` 跑 `27B + DF2 B=2..4` 与 `35B MoE B=4..8`（`K=5`；`32c:1ANE` 同 `64c:2ANE`） |
| **M5 Max 40c**<br>`apple-m5-max-40gpu` | `40 / 40`<br>+ 1-Die ANE (`16c`) | **`614 GB/s`** | `48–128 GB` | **强制必开** | `W4A8` + `Sage2` + `MInf` + `ANE(auto)`（1-die `FP16 SwiGLU`, `K<=8192`, `chunk=1024`, `α=0.10/0.08`, `Canary`）；GDN `dv16_flex` **`K_dv=10` 满波** | `SK=4` / `2` / `4` | **`2048` / `10`** | 单人工作站甜点：`128GB` 跑 `27B + DF2 B=4@64K` 与 `35B MoE B=8@128K`（`K=5`；`40c:1ANE` 算力/带宽比同 `80c:2ANE`） |
| **M5 Ultra 64c（已实测）**<br>`apple-m5-ultra-64gpu` | **`64 / 64`**<br>+ Dual-ANE (`32c`) | 标称 `1.2 TB/s`<br>实测 **`1095 GB/s`** | **`96 GB`**<br>(`WS=77.8 GiB`) | **强制必开** | `W4A8` + `Sage2` + `MInf` + `ANE(auto)`（2-die `chunk=2048`, `α=0.12/0.10`, `ane_cal_v4_m5all`）；GDN `dv16_flex` `K_dv=8` 满波；`FAKE_GPU_CORES=64` 实测 `64K` **`2,606 tok/s`** | **`SK=8` / `2` / `4`**<br>(`<= 16 KiB`) | **`2048` / `12`** | 最高单核带宽比（`18.75 GB/s/核`）；`affine4_g128` 仅 **`23.8–24.5 GiB`** 跑通 `B=8@64K` 与 `B=4@128K`；`35B B=8` `463.5 tok/s` |
| **M5 Ultra 80c（已全面实测）**<br>`apple-m5-ultra-80gpu` | **`80 / 80`**<br>+ Dual-ANE `h17g` (`32c`) | 标称 `1.2 TB/s`<br>实测 **`992.1 GB/s`** | **`256 / 512 GB`**<br>(`WS=240 GiB`) | **强制推荐** | **`W4A8` (`150–167 TF`) + `Sage2` + `MInf`**；GDN `dv16_flex` `K_dv=8/10` 满波；`ANE(auto)`（2-die `chunk=2048`, `α=0.10/0.08`）经 `ane_cal_v4_m5all` 守门 | **`SK=8` / `2` / `4`**<br>(`<= 16 KiB`) | **`2048` / `16`** | **全矩阵实测标杆**：`27B AR 64.6 / DF2 186.7 / B=4 500.6 tok/s`；`35B AR 216.4 / B=8 846.3 tok/s`；**`32K 2,832 tok/s`、`256K 106.65 s` (`2,457 tok/s`, `3.26×`, `192/192` NIAH)**；`CacheBlend 8,156 tok/s` |

> **关键设计注记**：
> - **Split-KV 单调分片规律**：Pro / Max / Ultra 全系统一于 `L = 2048` 启用 Split-KV（`kv_heads=2..4` 即可激活 `8–16` 核，净提速 `3×–4×`），仅 Base `8c/10c` 起步于 `4096`；最大并发分片数 `split_kv_partitions ≈ cores/4` 严格按 `16 / 12 / 10 / 8 / 5 / 4 / 3 / 2` 单调缩放。
> - **GDN `dv16_flex` 全核数零尾波**：`10c / 20c / 40c` 自动切 `K_dv=10`（`Hv=48 → 480`、`Hv=32 → 320` 均整除核数，零尾波），`8c / 16c / 32c / 64c` 保持 `K_dv=8`，`80c` 保持 27B `K_dv=8` / 35B `K_dv=10`。
> - **全系 Apple10 `ANE(auto)`**：8 档 M5 统一使用现代 `FP16 SwiGLU + K<=8192 + Layer-0 Canary` 管线（非 Ultra 1-die 默认 `chunk=1024`，Ultra 2-die 默认 `chunk=2048`），彻底避免回退旧 `CompactInt8` 撞 `K > 8K` SRAM 悬崖。

### 4.2 新硅片标准校准与审计 SOP（四步闭环，含 M5 Base / Pro / Max `--allow-m5-series`）

```bash
# 1. 自动识别目标 M5+ SKU 并加载隔离环境变量
eval "$(./omlx/.venv/bin/python miv/tools/m5_silicon_profile.py --shell-env)"

# 2. H0 双峰值硬件计数器标定 + H1 五大算子族扫描
#    注：M5 Ultra 可直接运行；M5 Base / Pro / Max 真机校准传入 --allow-m5-series 放开全系门禁
./miv/tools/run_m5_ultra_capability.sh --allow-m5-series --iterations 50
./miv/tools/run_m5_ultra_tuning.sh --allow-m5-series --stages h1_l,h1_a,h1_g,h1_c,h1_m --iterations 30
./omlx/.venv/bin/python miv/tools/m5_silicon_profile.py \
  --emit-calibration-template "docs/backend/silicon-calibrations/${M5_SILICON_PROFILE_ID}.json"

# 3. 执行 Apple10 四层 <= 16 KiB / <= 10 KiB SRAM & 0 B AGX 溢出强制审计
python3 scripts/verify_apple10_sram_spills.py --build-dir build/release --all

# 4. 运行 1K–256K 冷预填 + Multi-Needle NIAH + 活网子层 TFLOPS 剖析
python3 scripts/bench_m5ultra_prefill_matrix.py --help
./build/release/miv/omlx_m5_prefill_matrix_bench --profile-sublayers ...
```

---

## 5. 生产开关、CLI 与环境变量速查表（`miv-v0.05`）

| 参数 / 环境变量 | 默认值 | 作用与工程约束 |
|---|---|---|
| `--prefill-linear-mode {auto,bf16,w4a8}` | `auto` | `auto` 对 `mivfp4/e` 自动走 `W4A8`；`w4a8` 开启 `2× 32×32×32` `oQ4e` / `B1_swar` `MXFP4` + Zero-DRAM `128t SWI8` Mode B（`150–167 TF`）；`bf16` 为严格 `W4A16` 无损 |
| `--prefill-attention-mode {exact_nax,sage2}` | `exact_nax` | `exact_nax` 走 `<= 14 KiB` `BK=16/WN=4`；`sage2` 走 `<= 15.5 KiB` `WN=4 FP16-PV`（无稀疏即反超 Exact `1.31×`） |
| `--prefill-sparse-minference` | `off` | 与 `sage2` 正交叠加，8K→256K 跳过 `52%–93.8%` 块，`256K` 冷 TTFT 提速 **`3.26×`**（`192/192` NIAH） |
| `--prefill-cache-blend` | `off` | 混合架构多文档乱序 RAG 暖预填（`4.1×–4.6×` 提速，`100%` QA through `128K`） |
| `--prefill-ane-mode {off,auto,compact_int8,ultra_fp16_swiglu}` | `off` | `auto` 覆盖全部 Apple10 M5（1-die `chunk=1024` / Ultra 2-die `chunk=2048`），统一走 `FP16 SwiGLU + K<=8192 + 波次削尾 + 异步 gdn_z + MoE SharedExpert`，受 **`ane_cal_v4_m5all`** Layer-0 Canary (`<=0.96`) 自动守门；显式 `compact_int8` 同样启用 `K<=8192` 与 Canary 护栏 |
| `--prefill-workspace-mode {performance,balanced,memory}`<br>*(TOML `[engine] prefill_workspace_mode` / `OMLX_M5_PREFILL_WORKSPACE_MODE` / **`MIV.app`「性能」标签页**)* | `performance` | 控制预填瞬态主工作区行数：`performance`（默认，Dense `2048` / MoE `4096` 行，满吞吐）；`balanced`（`1024` / `2048` 行，临时显存减半，适合 36–64 GB 多模型/长上下文）；`memory`（`512` / `1024` 行，极限压减瞬态工作区，适合 16–36 GB 小内存） |
| `--kv-dtype {bf16,affine4_g128}` | `bf16` *(长上下文推荐 `affine4_g128`)* | `FOSCAR` 4-bit 分组仿射分页 KV（`-71.8%` 体积、`0 B` spill 2-SG Split-KV、`0-ULP` 奇偶） |
| `--rolling-prefix-cache` | `on` | 启用 UMA 零搬移滚动前缀、`1×` `supersede_entry_id` 原地覆盖与 `<think>` 零回读预解码锚点 |
| `OMLX_M5_T_DOMAIN_DISPATCH` | `1` *(纯 AR 默认开)* | 非投机 `T=1..2` 走零 `uitofp` `SIMD QMV`；开启投机时自动关闭以锁定 `0-ULP` |
| `OMLX_M5_OQ4_INT4B` | `0` | 置 `1` 切入 `oQ4e q4` 原生 `int8_t × int4b_format`（`6,912 B` SRAM，5 位小数 PPL 等价，慢 `~8.8%`） |
| `OMLX_M5_FAKE_GPU_CORES` | 未设置 | 在 80c 上仿真 64c / 40c / 32c / 20c / 16c / 10c / 8c 等核数波次调度回归测试（如 `GDN dv16_flex` 调度与 ANE `Auto` 验证） |

---

## 6. 常见真机性能与正确性反模式排查表（Troubleshooting）

| 线上/真机症状 | 物理根因 | 立即排查与修复动作 |
|---|---|---|
| **宽块预填或 Mode B 算力卡在 `125–135 TF`（离 `150–167 TF` 差一大截）** | ① TG SRAM 越过 `10.0 KiB` 跌至 `2 TGs/core`；或 ② `256t` 核越过 Apple10 `96`-GPR 悬崖跌至 `1 TG/core`；或 ③ 发生隐式 AGX spill | 跑 `verify_apple10_sram_spills.py --all` 查 SRAM/GPR/`spill_bytes`；改 `128t` (`4` SGs) + `union` 折叠 SRAM `<= 10.0 KiB` |
| **升级 GPU 核后开启 ANE 反而变慢 `-5% ~ -8%`** | 磁盘复用旧版 `ane_cal_v*` 校准缓存，沿用了慢 GPU 时代标定的 `alpha` | 递增 `miv/src/ane/ane_dual_offload.mm` 中的 `ane_cal_v*` 键强制重跑 Layer-0 Canary |
| **超长上下文（`128K–256K`）偶发输出 `NaN` 但在短序列 `4K` 完全正常** | 循环内复用 TG SRAM 槽位或 `union` 时漏写 `if (step > 0) threadgroup_barrier`，被尾块 `0xffffffffu` 触发 WAR 竞争 | 审计所有跨步复用 TG 数组，写入前补全 `if (step > 0) threadgroup_barrier` 并跑 `MTL_SHADER_VALIDATION=1` |
| **冷加载 `phys_footprint` 接近模型体积 `2×` 或 `oQ4e` 多出 `+13 GiB`** | 使用了未预重排制品或旧 `.miv v1` 触发了加载期 `oq_nax_lane_v2` 影子重排 | 用 `packer/m5_artifact.py convert --nax-pretile` 生成 `.miv v2` / `v2.1` |
| **新增大缓冲在 `execute_batch` 正常但 `ICB` 重放静默乱码** | ICB 绑定子视图偏移 `>= 4 GiB` 发生 32-bit 静默截断 | 硬钳定每段 `< 2 GiB`（辅助段 `< 1 GiB`）并跑万步 `omlx_m5_inspect_icb_canary` |
| **多轮 `<think>` 对话第 2 轮以后 TTFT 仍需重新预填全历史** | 未开 `--rolling-prefix-cache` 或聊天模板剥离了 `<think>` 而未触发预解码锚点 | 确认开启 `rolling_prefix_cache` 与 `miv-v0.02+` 预解码锚点，验证 `prefix_hit_ratio > 90%` |
| **尝试将现成 `oQ4e` 转码为 `mivfp4` 报错 `[oq_requant_forbidden]`** | 防呆保护触发：`oQ4e` 经 `4-bit -> 4-bit` 二次量化必掉精度，且原生 `.miv v2` 已达 `166.9 TF` | 直接用 `packer/m5_artifact.py` 保持原生 `oq_nax_lane_g64_v2`；`mivfp4` 仅用于 `BF16/FP16/FP8` 或 `MXFP4/NVFP4` |
