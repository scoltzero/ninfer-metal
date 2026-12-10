# `[仅 Dense / DENSE-ONLY]` 稠密与 Dense Hybrid 模型实战压榨专册

> **[Scope: 仅 Dense / DENSE-ONLY]** — 本文件**仅适用于稠密模型（`num_experts <= 1`，如 `Qwen3.8-27B` 及 8B–32B 级稠密/混合稠密模型）**。
> - 若目标模型为 **MoE 稀疏模型（`num_experts > 1`）**，**严禁套用本文件的 `K=7`、`DFlash2-MIVFP4` 优先或 ZRAM 规则**，请转读 [moe_squeeze_playbook.md](./moe_squeeze_playbook.md)。
> - 跨架构通用硬件铁律与通用排雷见 [apple10_m5ultra_laws.md](./apple10_m5ultra_laws.md)。

---

## 一、`[仅 Dense]` 模型形态瓶颈特征（摘自总表）

| 模型形态 | 典型代表 | `T=1` AR 主瓶颈 | `T=2..8` Spec 主瓶颈 | 长上下文 / 并发主瓶颈 | 必查优化抓手 |
|---|---|---|---|---|---|
| **中大稠密（24B–32B）** | Qwen3.8-27B | 权重纯带宽墙（`~15 GB` 活跃读）+ 非切片 GDN 波饥饿 | Dense ZRAM + 在线 `FWHT-64` 重读 + `DFlash2` 草稿体积 (`1.3–3.6 GiB`) + `8-SG` Split-KV | `128K..270K` Attention KV + `8K` Prefill 混合四路融合 | 并行 `uint2` ZRAM + `M>8/N>=4096` `FWHT-64` 提升、48L GDN 80 核 `s8/mega`（保 FP32）、`8-SG r6/r16` Exact Split-KV、`8K` 工作区 + Direct-Dest `W4A8 hybrid_concat4`、`DFlash2-MIVFP4 5L-KV` + Packed `5layer_offset` + 保 `K=7` |

---

## 四、`Dense 64L Hybrid（Qwen3.8-27B）`五阶段压榨配方与实证收口（`H=5120, F=17408, 48L GDN + 16L GQA=6 hd=256, V=248320`）

Dense 27B 与稀疏 MoE 在物理瓶颈、验证斜率与草稿尺度上截然不同（整网 `15.4 GB` 权重每次前向全读，`MLP` 占 62% 流量，`M=2..8` Verify 仅 `+3.5%`），`Qwen3.8-27B-MIVFP4e` 五阶段（`99d919f2 -> b550064b`, `:18090` 实测）总结如下通用配方：

1. **Stage 1 — 零内核调度解锁与上游对齐**：解锁 `Option A`（单 CB `Draft->Bridge->Verify->Select`）、`SymCold` 并发冷启动、`tdom_t1`、`512U/16384U` 分桶、异构 Packed Batch（`<=64`），并按上游 `z-lab/Qwen3.8-27B-DFlash2` 核验 **`"is_causal": false`** 自动挂载 `DFlash2-MIVFP4`（`B=4 Agg 133.4 -> 291.1 tok/s`）。
2. **Stage 2 — Dense ZRAM 并行 `uint2` 与 `FWHT-64` 单遍提升**：在 `zram_swiglu` / `zram_linear_core` 中用无阻塞并行 `uint2` 代替强压 `63 GPR` 的串行屏障（保 `72/78 GPR, 0 B spill` + `BM=16` 两遍），并将 `M>8` 或 `N>=4096` 的 `emit_fwht64_bf16` 提至外层走单遍 `zram_bm{16,32}`（消 `320–384×` 蝴蝶冗余与 `2×–3×` DRAM 重读，`whole_trunk M=16/24 -18.7%/-20.4%`，`verify 24.57 -> 21.36 ms`）。
3. **Stage 3 — 48L Dense GDN 80 核满载与 `hybrid_concat4 BM=16/32`**：对 `hv=48 < 80` 核放行 `t1_s8_p4`（`384` TGs vs `48` TGs）、泛化 1-dispatch `verify_t8_s{4,8}_mega`（精确门控 `Qwen4L2=false, SigmoidGate=false`）+ Packed 并发巨核，并新增 `hybrid_concat4 BM=16/32` 合并 `Q8`-protected `in_proj_{qkvz,ab}` / `attn_qkv`（`-33%`, `Pure AR 59.4 -> 60.1 tok/s`, `B=4 335.5 agg`）；经 `chunk=512` 实测证伪 `FP16`（`-4.10%` PPL）后锁定 `FP32` 默认。
4. **Stage 4 — `8-SG r6/r16` Exact Split-KV + `8K` Prefill 工作区 + Direct-Dest `W4A8 concat4`**：16L `GQA=6 hd=256` 切至零 `acc_hi` 搬运的 `8-SG r6/r16`（`114–121 GPR`, `4.3 KiB` SRAM, 顶层统一屏障），在默认 `ExactNax` + `PositionCoupledV1` 下全开放（`AR 61.20 / 27K 58.67`, `27K verify -18.2%`）；在 `>=192 GiB` UMA 开 `8192U` 工作区并用 Direct-Dest `w4a8_nax_hybrid_concat4`（`9,216 B <= 10 KiB`, 兼容 `mivfp4+q8` 与 `N=48` 尾，`GDN 192->48 / Attn 48->16 disp @ 166 TFLOPS`）推送 `ExactNax 8K = 2,833 tok/s`、`Sage2+MI 61K/106K = 2,868–2,876 / 2,824 tok/s (NIAH True)`。
5. **Stage 5 — 大隐层 Dense 双轨 `DFlash2-MIVFP4` 完胜定型 & 实测 `M` 曲线标定**：补齐 `DFlash2-MIVFP4` `5L-KV`（`allow_large_mivfp4=true`）+ Packed `B>=2` 双版 `5L-KV`（`5layer_offset`: **`35 GPR / 0 B SRAM / 0 B spill`**）+ 并行 `uint2` `swiglu64_fwht`（`sel_t <= 32`）并基于实测 `M=2..8` 曲线（仅 `+3.5%`）在 `SpecController` 锁定 `K=7`：
   - **终局双轨 Pareto（`DFlash2-MIVFP4` 全胜 `Q8` 锁定默认）**：**`MIVFP4` (`17.00 GiB` UMA)** `Pure AR 61.40 (27K 58.70)` / `W4 163.50–163.93` / `W1 170.97` / **`W2 Thinking ON 171.67–172.23`**（超 Splash `160.11`, `draft = 2.33 ms` vs `Q8 2.98 ms`, `sp_select = 0.54–0.60 us`） / **`Conc B=4 90.86 / 345.59 agg / 143.47 e2e`**（`6.1×` 竞品），全面优于 `Q8`（`17.81 GiB` UMA, `W4=160.78, W2=168.25, B4=335.90`）且再省 **`0.81 GiB` UMA**；全局 **`3,642` PSO `0 B` spill**、`14/14` CTest、`6/6` `0-bit` SHA、`chunk=512 PPL 1.907194 (cos=1.0)`。

### Stage 6–8B 续篇：突破 `K=7` 天花板的 16-Row 混合推测树 + `M=16` 单步极限压榨（`a8096fd3 -> 78c7a8da`）

> **作用域精准分工**：**线性投机路径（Packed `B>=2` 与 `B=1` 非树模式）继续守死 `K=7`**；而 **`B=1` 单流极限吞吐**通过升级为 **16-Row 混合推测树（`DFlash2` 多分支 + `3..64`-gram 在线 SAM PLD 同树并枝 + `M=16` 单瓦片验证）**，彻底打破 `K=7` 在 `W1`（37%–41% 轮次）与 `W2`（17% 轮次）上的截断天花板。

1. **Stage 6（`a8096fd3` + `7dc944e4`，`WI6.6` 16-Row 混合树 + `M=16` 零调度层融合）**：
   - 再次实证 `DFlash2-MIVFP4`（`W1 210.9 / W2 150.4`）胜 `Q8`（`196.2 / 136.5`）与 `BF16`（`185.8 / 124.4`），以及 `affine4_g128` KV 胜 `BF16` KV（`-2.95 ms @ 8K`, `-5.00 ms @ 16K`）。
   - 落地全 GPU `16-Row` 混合推测树（`selector_tree_edges` `28 GPR` → 32 通道 `selector_build_hybrid_tree16` `38–39 GPR / 2,064 B SRAM / 0 B spill` → `coupled_verify_select_tree` `13 GPR`）、48L GDN 只读基准 `S` 树验证 + 仅接受路径 `fold`（`tree16_prep+fast`: `2.199 -> 1.589 ms`）、`M=16` 零调度层融合（`rmsnorm_a16_init_zero_m16`、`*_add_sq`、`swiglu64_bm16_sk2_fwht64_norm`、`hybrid_concat4_bm16_bns16_sk8_norm`，dispatches `710 -> 518`, barriers `661 -> 469`, `M=16 Verify 21.844 -> 21.075 ms`）与 `deferred_commit_` 前插消除队列气泡；实测回归默认 `r16_tree`（全面胜 `par32`）。
2. **Stage 7（`51b9c444`，单轮 15 秒微基准止损收口）**：
   - ① `a5_nax_8sg_phase2_softmax` 外提 `!tree_active` + `row_valid == 64u`（`16K 2.465 -> 2.184 ms`, `-0.281 ms`, `0-ULP`）并补齐树验证融合 `pack_q`；
   - ② `DFlash2` 双宽快轨（高温 `w=8` + 低温 `w=16`）+ 修复 Packed `B>=2` `draft_attn_splits_w8 = 15`（救回 `Conc B=4 255.2 -> 274.2+ agg`）+ 5L `M=16` 层融合；
   - ③ `compile_tree_commit` 中 48L `gdn_fold_tree_path` + 16L `kv_compact` 设 `explicit_barrier=false` 单屏障并发（`0.487 -> 0.260 ms`, `-0.227 ms`）；
   - ④ **64L `swiglu64_bm16_sk1_fwht64_norm` (`SK=1`) + `bn32_*_add_sq` 门槛下放至 `N>=4096 && K>=4096`**（覆盖 48L `gdn_out K=6144` 与 16L `attn_o K=4096`，`hw_counter_probe M=16 21.075 -> 20.273 ms`, `-0.802 ms`，其中 MLP `-0.717 ms`）。
3. **Stage 8 / 8.1 / 8.2（`32180ad0 -> b21e5919 -> 281c2f37`）**：
   - 定位并修复 `W2` 在 `</think>` 后因无 `controls_` 锁死 `max_w=8` 的 Bug（`WI8.1` 救回 `W2 answer +26.4 tok/s`），随后通过正交开关解耦剔除 `WI8.2` 逻辑斯蒂/残差扣减树打分对 `T=0` 的过度剪枝（救回 `W4 151.38 -> 277.24`）。
4. **Stage 8B（`78c7a8da`，在线 Suffix Automaton PLD + `<=62 GPR` GDN + 80-Split + `t>16 SK=1` 精分流）**：
   - ① 上线 `3..64`-gram 在线 `TreeSuffixAutomaton`（预填/恢复一次性预分配禁解码期 `rehash`、`cap64_state_`、3 槽 `end_pos` 主+次分叉、树模式停用 4-gram `reject_table`）+ 4 档 `LookupAgreement × Beta-Binomial` 后验（对齐 DFlash2 `W=2048` 滑窗与 `sigma=1.20` 树尺度），**`W4` 从 `173.82 -> 280.01 tok/s`（`w4_4k 387.31 / 394.95`, `PT=1 406.73` 反超 Splash `376.35`）**；
   - ② 16L 3-part `hybrid_concat4_bm16_bns16_sk2_norm`（`-0.119 ms`, `hw_counter_probe 20.220 -> 20.133 ms`）；
   - ③ 48L GDN `tree16_s8_fast_v2` 消除私有 `float del[16]` 压至 `<= 62 GPR` 反超（`1.571 -> 1.412 ms`, `-0.160 ms`，全程无损 `FP32` 状态）；
   - ④ `M=16` Affine4 Attention 80-split 甜点（`8K sp=128 -0.246 ms`, `16K sp=256 -0.190 ms`, `16K sp_verify_gpu 23.35 -> 22.38 ms`）；
   - ⑤ **`saw_thinking_phase_` 保纯非思考高温流走 `w=8` 快轨（`Conc B=1 163.42 -> 188.59`）** + **非 norm `linear_affine_nax_swiglu` 精准分流为 `t > 16 SK=1`（保 `Conc B=4 281.50 agg`）vs `t <= 16 SK=2`（护 `B=1 DFlash2` 免 `+0.56 ms` 退化）**。
   - **终局洁净 `PT=0` 全维实测（`78c7a8da` vs Splash 1.7.7）**：**`W1 252.40`**（胜 Splash `238.81`）、**`W2 151.12`**（`think 142.54 / ans 181.58`, `PT=1 156.30`）、**`W3 501.70 ms p50 / 36.3 s / 11/11`**（胜 Splash `560.54 ms / 38.9 s`）、**`W4 280.01`**（`w4_4k 387–395` 胜 Splash `376`）、**`Conc B=1 188.59` / `Conc B=4 281.50 agg (4.96× Splash)`**、**`Peak UMA 57.17–65.34 GiB`**（省 `~33 GiB`）、`chunk=512 PPL 1.907194004`、`Passkey 9/9`、`4,074+ PSOs 0 B spill`。

---

## 三、`[仅 Dense]` 已证伪负收益实验与 Dense 专属踩坑排雷录（原文归类）

### 已证伪的 Dense 负收益实验

| 实验方案 | 实测结果 | 根因（为何淘汰） |
|---|---|---|
| Dense 27B `q4_zram (BN=16)` 跑 `lm_head` (`N=248320`) | `+0.27 ms (B=1)` / `-8.3 agg (B=4)` | `BN=16` 使 TG 数与激活重读翻倍（vs `BN=32 oq_nax_q4`），已物理删除 |
| Dense 27B ZRAM 循环插 `simdgroup_barrier` 压 `63 GPR` & `bm32` 默认 | `+0.35/+2.54/+5.67 ms (M=8/16/24)` / `M=24 18.85 vs 18.49 ms` | 破坏内存级并行（MLP）与波驻留；改为并行 `uint2` (`72/78 GPR`) + `BM=16` 两遍 |
| Dense 48L `GDN_STATE_DTYPE=fp16` 默认化 & `8-SG r48` Split-KV | `chunk=512 PPL -4.10%` / `128–144 B spill` | 48L 长链 GDN 必保 `FP32` 默认；`8-SG` 改为零溢出 `r6/r16` + 顶层统一屏障 |
| Dense 27B 照搬 MoE `T>=0.50` 缩 `K=3/4/5` 剪枝 | `B=1: 122–150 vs 156.5`, `B=4: 119–135 vs 166.6` | Dense `M=2..8` Verify 仅 `+3.5%` 极平缓，**`B>=2` 与非树线性路径全程锁死 `K=7`**（`B=1` 单流极限改用 16-Row 混合树） |
| Dense 27B `M=16 hybrid_concat4_bm16_bn32_bns16_sk{1,2,4,8}_norm` | `20.50–24.26 vs 20.22 ms` | 达 **`100 GPR > 96-GPR` 断崖**致驻留减半，当场物理删除（16L 改为 3-part `concat4_bm16_bns16_sk2_norm` 胜出 `-0.119 ms`） |
| Dense 27B `M=16 bm16_bn32_sk{2,4}_add_sq` & `BN=32` 内联 `FWHT-64` | `23.42–30.61 vs 20.22 ms`；内联 FWHT `+0.303 ms (21.407 ms)` | 破坏 80 核 Split-K 满波度与寄存器驻留；保留 `bn32_sk8_add_sq`（`K>=4096`）+ 外提 `emit_fwht64_bf16` |
| Dense 27B 16L Attn `r16x2_tree_hd256` & `par32` 双 Q 块 | `16K: 2.374 / 2.666 vs r16_tree 2.184 ms` | 跨 `96–116 GPR` + 额外屏障抵消减半 KV 收益；保留 `r16_tree` + 80-split 甜点 |
| Dense 27B `16K` Attn `split_tokens=1024/2048` | `2.165 -> 2.715 ms` | `4` KV heads 下增大 `split_tokens` 使总 TG `< 80` 核饿死；改 `8K sp=128 / 16K sp=256`（`-0.246/-0.190 ms`） |
| Dense 27B 非 norm `linear_affine_nax_swiglu` 全局 `SK=1` 或全局关 `SK=1` | 全局 `SK=1`：`B=1 DFlash2 w=16 +0.56 ms` (`2.63 -> 3.19`)；全关 `SK=1`：`Conc B=4 -14 tok/s` (`272.34 -> 258.75`) | 仅主干融合 `swiglu64_bm16_sk1_fwht64_norm` 全局走 `SK=1`；非 norm 核按 `t > 16 SK=1`（`B=4 t=32` 544 TG）vs `t <= 16 SK=2`（`B=1`）分流 |
| Dense 27B `WI8.2` 逻辑斯蒂/残差扣减树打分（`T=0` 场景） | `W4 275.36 -> 151.38 tok/s`, `W1 246.70 -> 232.24` | 在 `T=0` 过度抑制高置信深链；降级为 opt-in OFF，改用 `TreeSuffixAutomaton` + 4 档 `LookupAgreement` |

### Dense 专属排雷实战表

| 踩坑现象 | 根因定位 | 根治方案与防复发守则 |
|---|---|---|
| **Dense ZRAM 循环插 `simdgroup_barrier` 强压 `63 GPR` 反暴慢，及 `126-GPR BM=32` 输给 `BM=16` 两遍** | `simdgroup_barrier` + `unroll(disable)` 杀死 Apple10 内存级并行（MLP：`M=8/16/24` 慢 `+0.35/+2.54/+5.67 ms`）；`126-GPR BM=32` 压低驻留低于 `78-GPR BM=16` | ZRAM 保留无阻塞并行 `uint2` 访存（`72–78 GPR / 0 B spill`）；默认走高驻留 `78-GPR BM=16` 两遍吃 SLC 复用，`BM=32` 仅留 opt-in。 |
| **`lm_head` (`N=248320`) 换 `BN=16 q4_zram` 掉速，及宽投影/`M>8` 内联 `FWHT-64` 重复蝴蝶计算** | `BN=16` 令 TG 数与激活重读翻倍（`B=1 +0.27 ms` / `B=4 -8.3 agg`）远超省掉 `0.02 ms xsum`；`M>8` 或 `N>=4096` 内联 `zram_bm8_fwht64` 造成 `320–384×` 冗余蝴蝶与 `2×–3×` DRAM 重读 | 宽词表 `lm_head` 锁定 `BN=32` (`oq.nax.q4_n32_sk4`)；`M>8` 或 `N>=4096` 将 `emit_fwht64_bf16` 提至外层走单遍 `zram_bm{16,32}`（`mlp_down M=24` 骤降 `-11.54 ms`）。 |
| **48L Dense GDN 开启 `FP16` 递推状态导致 `chunk=512 PPL` 偏移 `-4.10%`** | Dense 48 层长链 `GDN` 累加对 10-bit 尾数累积误差极敏感（`1.829 vs 1.907, cos=0.9538, KL=0.2095`） | 遵守**铁律 7**：新模型启用 `GDN_STATE_DTYPE=fp16` 前必先过 `chunk=512 PPL (<0.05%)` 门禁；Dense 48L GDN **默认锁死 `FP32`**。 |
| **`8-SG` Split-KV `r48` 溢出 `128–144 B` 及 `if (sg < 4u)` 分支内屏障导致 `cos=0.529 / NaN`** | 持有 `48` 个 float 累加器突破 Apple10 128-GPR 上限；子组分支内部调 `threadgroup_barrier` 在 Apple10 触发发散屏障死锁/错算 | 改用零溢出零 `acc_hi` 搬运的 **`8-SG r6/r16`（`114–121 GPR, 4.3–4.6 KiB SRAM, 0 B spill`）**，并将所有 `threadgroup_barrier` **提升至顶层统一 PC 执行**（`cos=1.0, max_abs=0.0`）。 |
| **对平缓 Dense 模型照搬 MoE 缩 `K`、误读 `CHAIN=1 sp_draft_gpu` 或漏对齐 `--mode ppl` 开关** | ① Dense Verify `M=2..8` 仅 `+3.5%`，MoE 缩 `K` 规则会直接掉速；② `CHAIN=1` 下 `sp_draft_gpu` 按 `ema_draft_base_ms_` 估算而非直接计核；③ `ppl` 默认与显式 `w4a8+exact_nax` 基线不同 | ① Dense `B>=2` 并发与线性路径必先实测 `M` 曲线并守住 `K=7`，`B=1` 单流极限走 16-Row 混合树；② 用 `vg+dg`（`sp_interval`）+ `OMLX_M5_DISABLE_SPEC_CHAIN=1` 核实草稿绝对耗时；③ `ppl` 对拍确保 `--prefill-linear-mode` 与 `--prefill-attention-mode` 完全同源。 |
| **非 norm `linear_affine_nax_swiglu` 在 `B=1 DFlash2 (t<=16)` 与 `Packed B=4 (t=32)` 间双边分叉** | `t=32` 发射 `2× BM=16` 行瓦片（`544 TG = 6.8` 波）吃 `SK=1` 赢 `+14 tok/s`，而 `t<=16` `DFlash2` `SK=1` 少劈核慢 `+0.56 ms` | 主干 64L 融合 `swiglu64_bm16_sk1_fwht64_norm` 全局锁定 `SK=1`（`-0.717 ms`）；非 norm `linear_affine_nax_swiglu` 严格按 `t > 16 SK=1`、`t <= 16 SK=2` 分流（保 `DFlash2 2.62 ms` + `Conc B=4 281.50 agg`）。 |
| **48L Dense GDN `tree16_s8_fast_v2` `65 GPR`（仅超 `64` 1 寄存器）落选** | 私有 `float del[16]` 顶出 `65 GPR` 跌下 64-GPR 驻留台阶（`1.610 vs v1 1.572 ms`） | 删去私有 `float del[16]` 直接读 `tg_del` 压回 `<= 62 GPR`（2× 驻留），在保持无损 `FP32` 持久态下反超至 `1.412 ms`（`-0.160 ms`）。 |
| **混合树与线性 `K=7` 混用，或 `W2 </think>` 后未区分非思考流** | 盲把 `use_w8` 改成 `T>=0.4 && in_thinking` 会误把 `Conc B=1` 推去 `w=16`（`-34 tok/s`） | 明确分域：`B>=2` Packed 守 `K=7`；`B=1` 走 16-Row 混合树（`TreeSuffixAutomaton` + `LookupAgreement`）并用 `in_thinking_phase_ + saw_thinking_phase_` 精确切换 `w=8/w=16`。 |

---

## 四、`[仅 Dense]` 铁律 5 / 7 / 12 中的 Dense 专属条文原文摘录（防漏读 MoE 专册）

- **头号热核优先压进 `<= 56 GPR`，严禁盲目展开跨档（注意 NAX `matmul2d` 与 ZRAM 并行例外）**：对占时长的主力 `T=1` / `M<=8` 带宽热核（如 MoE `SwiGLU`/`down`、HC 融合投影、主 QMV），压到 `58–62 GPR` 绝不可提前收工，必须通过剥离无关分支/冗余 buffer、收敛变量生命周期继续压进 **`<= 56 GPR`** 才会真正跨上下一档硬件驻留台阶（`Qwen4-35B-A3B` 40 层 `coloc_swiglu_v2_bt` 实测：压至 `<= 56 GPR` 单 token `T=1` 直接快 **`-0.119 ms/tok`**；而停在 `58–59 GPR` + `#pragma unroll` 不仅吃不到这档驻留红利，还会增加指令压力并拖慢 `T=8`）。**严禁**让循环展开把 `<= 56 GPR` 的内核顶回 `57–64 GPR`。**两类实测例外**：① Apple10 `NAX matmul2d BK=32` 的长上下文 Prefill 注意力热核（如 `sage2_fp16_affine4` `122 GPR`、`g4_nax_affine4_planar_hd256` `123 GPR / 14,624 B SRAM`、`g4_nax_bf16_hd256` `117 GPR`）依赖将 `Q` 瓦片常驻寄存器以维持 `2 TGs/core = 16 SGs/core` 与 **`0 B spill`**，强行切 `KeepQ=false` 虽能把寄存器压到 `112 GPR` 却会实测暴慢 **`+26.8 ms`**（Stage 8 实测证伪）；② **Dense ZRAM 核禁止以插 `simdgroup_barrier` + `unroll(disable)` 换取 `63 GPR`**——会彻底杀死内存级并行（MLP，27B Stage 2 实测 `M=8/16/24` 反慢 `+0.35/+2.54/+5.67 ms`），应保留无阻塞并行 `uint2` 访存（`72–78 GPR / 0 B spill`），且高驻留 **`78-GPR BM=16` 两遍** 胜过 `126-GPR BM=32` 单遍（`M=24: 18.49 vs 18.85 ms`）。
- 仅允许 `FP32` 或 **`IEEE FP16` 存储 + `FP32` 累加**，且启用 `FP16` 档位前**必须**通过 `chunk=512` PPL（`<0.05%` 门禁）+ 32K+ 深层 Passkey Needle——在 `Qwen3.8-27B` 48L Dense GDN 上，开启 `OMLX_M5_GDN_STATE_DTYPE=fp16` 实测 `chunk=512 PPL` 偏移 **`-4.10%`**（`1.829 vs 1.907, cos=0.954, KL=0.210`），故 Dense GDN **默认锁定 `FP32`**。
- **DFlash2 优先 + 原生 MTP 保底（Q8 `W8A16` vs 大隐层 Dense `MIVFP4` 双轨 Pareto + 单 CB GPU 衔接，禁做 `W8A8`）**：内置 1 层 `MTP`（自回归串行起草，`AL ≈ 2.0–2.5`）在 `A3B` 稀疏 MoE 上因单轮起草/验算串行开销，单流上限锁死在 `~260–313 tok/s`（`temp=0.6` 仅 `185–228 tok/s`），且额外占用大尺寸 BF16 MTP KV 工作区（`270K` 达 `~111 GiB`）。只要 `RadixArk / z-lab / Inco` 存在 `DFlash2DraftModel`（`block_size = 8`），优先启用 **`DFlash2` + 强制 `BF16` 草稿 KV**（`5 KiB/tok`；自动跳过内嵌 `MTP` 省 `15–50 GiB` UMA）。当有现成 **`DFlash2-Q8`（`oq_affine_q8_g64_bf16_v1`）** 时：先过与上游预期 `is_causal` 一致的同 seed `AL` 止损门，因 `B=1 M=8` 草稿仅 `4.1 GOPS` 纯属带宽与 dispatch 受限，**严禁写 `W8A8`**，应走 **`W8A16` 三件套融合**（`5L Context KV` `0xF0000100`、`5L Backbone QKV` `0xF0000200+L`、`q8_zram_swiglu_bm8_bns16_sk8` `60–61 GPR / 0 B spill` 省 `5× xsum`，dispatch 从 `116 -> 78`，UMA 再省 `~242 MiB`；自动晋级 Q8 时**按模型族核验上游预期 `is_causal` 布尔值**——如 SpecForge 验 `true`、incoai/z-lab 27B 验 `false`），并用 32 线程 `omlx_m5_draft_to_verify_handoff`（`17 GPR / 0 B spill / 0 B SRAM`）+ `replay_icb_batch` 把 `B=1` 稳态 `Draft -> Bridge -> Verify -> Select` 合入单 CB 消除 `~0.4–1.1 ms` 同步等待（**必须确保 `top_k == 0` 同样放行 `can_chain_spec`，且 256 GiB 主机 `ple_residency="auto"` 在 `B<=4` 85% 水位内保持常驻 PLE 防静默退回 `mmap` 关死单 CB 链与 async AR**）。**大隐层 Dense 特例（`H >= 4096`，如 `Qwen3.8-27B` 草稿 BF16 `3.59 GiB` / Q8 `2.07 GiB` / MIVFP4 `1.27 GiB`）**：当草稿权重自身占每轮带宽大头时，必须同步评估 **`DFlash2-MIVFP4`** 并为其打通 `5L-KV`（`register_concat` 显式传 `allow_large_mivfp4=true`）+ Packed `B>=2` `5layer_offset`（`35 GPR / 0 B spill`）+ 并行 `uint2` `zram_swiglu64_fwht`（`sel_t <= 32`）；权重再减半省下 **`~806 MiB/轮`（`0.81 GiB` UMA，草稿 `2.33 vs 2.98 ms`）** 的收益全面压过微弱 `AL` 损失，使 **`MIVFP4` 在 `W4`/`W1`/`W2`/`B4` 全胜 `Q8`**。
- **控制器延迟模型防冷门控悬崖与 Dense vs MoE 动态深度 `K`**：`AdaptiveSpecController` 须消除 `verify_cost_multiplier` 在 `M=8 -> 9` 的 `routed_share` 阶跃悬崖（`is_qwen4_exp && h <= 2048` 保持平滑 `0.22`），将 `auto_qwen4_ultra_bounded` 覆盖到 `B <= 8`（`B >= 5` 压 `K <= 4` 防溢出 `M=48`）；**`B=1` 稀疏 MoE 禁止硬锁 `K=7`**，仅在精确预编译 Verify ICB 桶 `{3,4,5,7}` 内按温度预热（**绝不选未预编译的 `K=6`**）、`on_thinking_phase_exit()` 切出 `</think>` 立刻反弹 `K=7`（`W2 +38.6 tok/s`），且 Q8 草稿须单独挂 `draft_is_q8` 先验；对陡峭 `E>=512` MoE，**`T>=0.50` 高熵段须改用甜点桶探针（如 `K=5`、拉长间隔）与非对称升级滞回（`1%` 升 vs `3%/8%` 降）**，避开 `K=7 (M=8)` 负收益悬崖；`B>=2` 保持并行 `draft_slot_slope = 0.12..0.15`。**反过来，Dense 模型的 Verify 权重每 `BM=8` 瓦片只读 1 遍**：`Qwen3.8-27B` 实测 `M=2..8` 仅 `+3.5%`（`19.61 -> 20.30 ms`, `1.202×..1.244× vs AR`），因此 **`K=7` 在 `B=1` 与 `B=4` 上全面胜出 `K=3/4/5`——严禁把 MoE `T>=0.50 -> K=4` 剪枝直接套到 Dense 模型上**（必先实测 `M` 曲线再校准 `draft_slot_slope ≈ 0.38` 等先验）。
