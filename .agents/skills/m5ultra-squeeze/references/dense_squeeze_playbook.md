# `[仅 Dense / DENSE-ONLY]` 稠密与 Dense Hybrid 模型实战压榨专册

> **[Scope: 仅 Dense / DENSE-ONLY]** — 本文件收录稠密模型（`num_experts <= 1`，如 `Qwen3.8-27B` 及 8B–32B 级稠密/混合稠密模型）的平缓 Verify、`DFlash2-MIVFP4` 双轨与 ZRAM 实测经验。
> - 若目标模型为 **MoE 稀疏模型（`num_experts > 1`）**，**严禁直接套用本文件的 `B>=2` 全锁 `K=7`、强制 `DFlash2-MIVFP4`（小隐层 MoE 草稿省量太小）或 Dense ZRAM 规则**，请先查 [moe_squeeze_playbook.md](./moe_squeeze_playbook.md)。
> - **跨架构共享澄清**：Stage 6–8B 沉淀的 **16-Row 混合推测树 + `3..64`-gram 在线 `TreeSuffixAutomaton` + 无损 `Tree Option A` + `tree_selector_top_k >= sample_top_k`** 已提升为 `[通用 / ALL]` 基础设施，同样可迁移至 MoE 的低熵 / post-`</think>` 场景；通用硬件铁律见 [apple10_m5ultra_laws.md](./apple10_m5ultra_laws.md)。

---

## 一、`[仅 Dense]` 模型形态瓶颈特征（摘自总表）

| 模型形态 | 典型代表 | `T=1` AR 主瓶颈 | `T=2..8` Spec 主瓶颈 | 长上下文 / 并发主瓶颈 | 必查优化抓手 |
|---|---|---|---|---|---|
| **中大稠密（24B–32B）** | Qwen3.8-27B | 权重纯带宽墙（`~15 GB` 活跃读）+ 非切片 GDN 波饥饿 | Dense ZRAM + 在线 `FWHT-64` 重读 + `DFlash2` 草稿体积 (`1.3–3.6 GiB`) + `8-SG` Split-KV | `128K..270K` Attention KV（可证伪 `int8/fp8` 中间档）+ `8K` Prefill 混合四路融合 | 并行 `uint2` ZRAM + `M>8/N>=4096` `FWHT-64` 提升、48L GDN 80 核 `s8/mega`（默认 `FP32`，缩放 16-bit 可证伪）、`8-SG r6/r16` Exact Split-KV、`8K` 工作区 + Direct-Dest `W4A8 hybrid_concat4`、`DFlash2-MIVFP4 5L-KV` + Packed `K=7` + 16-Row 混合树 + `Tree Option A` |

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

> **作用域精准分工**：**线性投机路径（Packed `B>=2` 与 `B=1` 非树模式）继续守 `K=7`**；而 **`B=1` 单流极限吞吐**通过升级为 **16-Row 混合推测树（`DFlash2` 多分支 + `3..64`-gram 在线 `TreeSuffixAutomaton` + 无损 `Tree Option A` + `tree_selector_top_k >= sample_top_k` + `M=16` 单瓦片验证）** 打破 `K=7` 截断天花板（该树机制已升格为全架构共享底座，亦适用于 MoE 低熵段）。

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

### Stage 9 实证进展（`WI9.1–WI9.6`，`Qwen3.8-27B-MIVFP4e` / `heretic-mlx` + `DFlash2-MIVFP4`）

1. **WI9.1a（默认完整 `w=16` 树草稿，KEEP）**：当 `B=1` 每轮本就验证 `16-row` 树时，思考段取消 `w=8` 截断直接发满 `w=16`（开关 `OMLX_M5_DISABLE_Q27B_S9_FULL_W16=1`）净胜截断路径（`AL 3.92 -> 4.12`、`W2 12-samp 148.09 -> 153.22`、`W1 208.25 -> 219.05`、`W3 35.8 -> 33.4s`、`Conc B=4 276.64 -> 326.95`）；同期对比证明 **WI9.1b（`T>0.25` 收紧 SAM/PLD 门控）** 在 `PT=1` 同形消融 `AL` 仅 `+0.0066` 却拉低 `W2 12-samp 153.22 -> 150.12`，已淘汰回滚。
2. **WI9.2（`M=16` 64L MLP & 62L Out/O `_v2`，`b1c3dc36`，KEEP）**：
   - 预加载 + `K32` 拆分消除循环内部尾波停顿：`64L SwiGLU64 bm16 sk2 fwht64_norm_v2`（`4160 B SRAM, 100 GPR, 0 B spill`, 冷 DRAM `7.45–7.70 -> 6.69–6.72 ms @ 955–960 GB/s`）+ `64L MLP Down bm16_bn32_bns16_sk8_add_sq_v2`（4-barrier `7168 B SRAM, 87 GPR`, `3.744 -> 3.260–3.265 ms @ 983–984 GB/s`），随后（**WI9.2b**）将 `0-ULP` `bn32_sk8_add_sq_v2` 扩展至 `62L K=6144` GDN `Out` + Attn `O`（`1.501 -> 1.315 ms @ 834 GB/s`）。
   - `hw_counter_probe` `verify_t16` `20.179 -> 19.272 ms`（`-0.907 ms`, `0-ULP` parity, `c16 PPL=7.254764`），`W1 245.14`、`W2 pt0 164.63 / 12-samp 161.84`、`W2_EXTRA sse_gap_p95 = 26.66 ms`；同轮证伪淘汰 `concat4 sk8->sk2`（`c16 PPL -> 7.304` 且真机 GDN 反慢 `+0.046 ms`）、`14.3 KiB` 2-barrier `bn32`（`3.58 -> 3.99 ms`）、`simd_shuffle` MIVFP4 解包（`13–65 ms`）与 `gdn tree16 float4->SMEM` 重排（`2.513 vs 0.833 ms`）。
3. **WI9.3（5L DFlash2 `w=16` 算子 + `M=16 lm_head sk2` + `dflash_forward.metallib` 全量 0 B spill，KEEP）**：
   - **WI9.3a（`OMLX_M5_DISABLE_Q27B_S9_DRAFT16=1`）**：① `M=16` 共享宽 `lm_head`（`N=248320 Q4 ZRAM N32`, 保 `BN=32`）由 `sk4 -> sk2`（冷 DRAM `0.8022 -> 0.6691 ms, 1068.9 GB/s`），覆盖草稿与主模型 `verify_t16`（`19.3305 -> 19.2705 ms`）；② `10× conv bf16_nax sk4->sk8`（整 80 TG，`0.2587 -> 0.1875 ms`）；③ 5L 非 norm/non-`add_sq` 变体 `swiglu64_*_v2`（`0.6731 -> 0.5031 ms @ 996.5 GB/s`）与 `bn32_*_v2`（`0.2875 -> 0.2484 ms @ 1009.3 GB/s`）；④ 在 `-std=metal4.0` 的 `attention_nax_prefill.metallib` 实现 `omlx_m5_draft_attention_gqa4_t16_nax_split`（`WN=2, 256t, 8192 B SRAM, 0 B spill, splits=20` 达成 **`0.1325 vs 0.6521 ms, 4.92×` 提速**，淘汰 `WN=1 126 GPR / 368 B spill`）并独立 `draft_attn_splits_t16_nax`。
   - **WI9.3b（`dflash_forward.metal` 全部 7 个 spill kernel / 14 PSOs 清零）**：消除 `coupled_verify_stage2(_dev)`（`1040 B`）、`selector_finish_position(_batched)`（`272 B`）与 `selector_topk_{chunks,reduce32,merge}`（`272 B`）栈溢出，`dflash_forward.metallib` `--strict-all-psos` **`0 B`**（`50 kernels / 100 PSOs`），`--discover-all` 违规 `82 -> 68`，7/7 CTest（含同步 `100B` 参数后的 `p03_selector`）全绿。
   - **WI9.3 实测**：`W2_EXTRA sse_gap_p95` 从 WI9.2 **`26.66 ms`** → WI9.3a **`25.85 ms`**（`-0.81 ms/round`）→ WI9.3b **`25.02 ms`**（再 `-0.83 ms/round`，累计 **`-1.64 ms/round`**）；`W2_EXTRA` 6 样本升至 **`161.53 med / 172.60 mean`**，`W1` **`252.73 tok/s`**，`W4_SPLIT` `4K/16K novel` **`205.24 / 193.43`**（`copy 366.35 / 253.38`），**`Conc B=4 agg 311.14 tok/s`**（`CONC_EXTRA` 稳态 `312.46`），`UMA 65.35 GiB`。
4. **WI9.4–WI9.5（`r16_g2 GridOrder=2` 8-SG Split-KV + 硬件 `uint4b_format` `u4_nax4sg` 长 Prefill，`c0f8f4ad` / `89facf49`，KEEP）**：
   - `r16_g2` 按 `kvh` 最内层 + 分段 `sp` 调度（`2K..4K: 256`, `5K..12K & >=24K: 512`, `16K..20K: 384`, `8,768 B` / `0 B` spill）全段确定性减耗 `-0.25..-0.59 ms`；`u4_nax4sg`（`13,696 B` SRAM, `0 B` spill, 复用死 MLP `gate`, `91–101 TFLOPS`）在 Heretic 达成 **`64K=30.01s (1.25×) / 128K=82.63s (-10.3s) / 256K=255.26s (-5.1s)` 与 `Passkey 9/9`**，全面胜出 Splash。
5. **WI9.6（`a823871c`，`</think> -> answer` 空窗根治 + 原版 27B 图表收口，KEEP）**：
   - `native_backend.cpp` 新增 `inject_forced_draft_tokens`（覆盖 `B=1` DFlash2/MTP 与 `B>=2`，开关 `OMLX_M5_DISABLE_Q27B_S9_FORCED_DRAFT=1`）+ `output_decorator.rs` 先发闭合前思考文本并干净剥离 `\r\n`（`cargo test --lib 23/23`），将 `t2a_gap_ms` 从 `50.2 -> 0.02 ms`、`W2 max_gap_ms` 压至 `42.33–42.97 ms`（稳压 Splash `48.81 ms`）；Heretic `pt0` 无回退（`W1=261.46`, `W2 max_gap=42.97ms`, `W3=30.4s`, `W4=387.16`, `B4=288.57`）。
   - **原版 `Qwen3.8-27B-MIVFP4e` 终局实测**：`W1 = 255.59 tok/s (TTFT 2702.84 ms)`、`W2 pt0 = 171.03`（`think 156.74 / ans 192.93`, `max_gap 42.60 ms`；`ext 153.86 / sse_p95 26.55ms`；`pt1 153.48`, `AL=3.8793`, `verify_gpu=21.167 ms`, `draft_gpu=2.931 ms`）、`W3 p50 = 462.82 ms (11/11, tpot_p95 29.01 ms)`、`W4_SPLIT 4K copy/novel = 351.37 / 233.73`、`16K copy/novel = 254.54 / 215.69`、`Conc B=4 agg = 292.54`（`per=78.81`, `ext_steady=291.13`, `B=2 ext_steady=285.73`）、`Peak UMA = 66.31 GiB`。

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
| Dense 27B `WI9.1b` `T>0.25` PLD/SAM 阈值门控 | `W2 12-samp 153.22 -> 150.12`（`PT=1 AL` 仅 `+0.0066`） | 无实质接受长度提升且伤及思考段，彻底回滚；保留 `WI9.1a` 完整 `w=16` 默认树草稿 |
| Dense 27B `M=16` `concat4 sk8->sk2`（WI9.2b v1） | `GDN +0.046 ms`、`c16 PPL 7.255 -> 7.304`、`W1 245->198` | Q8 `in_proj_a/b=48` 尾 tile 膨胀 + 破 `0-ULP`；移除该路由，仅保 `0-ULP` `bn32_sk8_add_sq_v2` |
| Dense 27B `14.3 KiB bn32_sk8` & `simd_shuffle` ZRAM & `WN=1` 草稿注意力 | `bn32 3.58->3.99 ms`; `shuffle 13–65 ms`; `WN=1 368 B spill` | SMEM 翻倍减半驻留 / 破坏 LUT2 / `126 GPR` 溢出；用 `7.2 KiB bn32_v2` + `WN=2 (8192 B, 0 B spill)` |
| Dense 27B 长 Prefill Dual-ANE FFN / `Sage2 (no-MI)` 默认 / `BF16 KV`（WI9.5） | ANE `ratio=0.9884 (>0.96)`；`Sage2 FP16/MXFP8` 8K PPL `+9.8%/+12.3%`；BF16 KV `16.20 vs 12.64s` | 全数证伪或不合格；默认 `ExactNax` 走 `u4_nax4sg` 硬件 `uint4b_format` 4-SG 2-Barrier + `kvh`-major SLC tiling（`64K/128K/256K` = `30.01s / 82.63s / 255.26s`, `Passkey 9/9`） |

### Dense 专属排雷实战表

| 踩坑现象 | 根因定位 | 根治方案与防复发守则 |
|---|---|---|
| **Dense ZRAM 循环插 `simdgroup_barrier` 强压 `63 GPR` 反暴慢，及 `126-GPR BM=32` 输给 `BM=16` 两遍** | `simdgroup_barrier` + `unroll(disable)` 杀死 Apple10 内存级并行（MLP：`M=8/16/24` 慢 `+0.35/+2.54/+5.67 ms`）；`126-GPR BM=32` 压低驻留低于 `78-GPR BM=16` | ZRAM 保留无阻塞并行 `uint2` 访存（`72–78 GPR / 0 B spill`）；默认走高驻留 `78-GPR BM=16` 两遍吃 SLC 复用，`BM=32` 仅留 opt-in。 |
| **`lm_head` (`N=248320`) 换 `BN=16 q4_zram` 掉速，及宽投影/`M>8` 内联 `FWHT-64` 重复蝴蝶计算** | `BN=16` 令 TG 数与激活重读翻倍（`B=1 +0.27 ms` / `B=4 -8.3 agg`）远超省掉 `0.02 ms xsum`；`M>8` 或 `N>=4096` 内联 `zram_bm8_fwht64` 造成 `320–384×` 冗余蝴蝶与 `2×–3×` DRAM 重读 | 宽词表 `lm_head` 锁定 `BN=32`（`BM=8` 用 `oq.nax.q4_g64.zram_bm8_n32.sk4`，**`BM=16` 用 `sk2` 达 `1068.9 GB/s` 降 `-0.133 ms`**）；`M>8` 或 `N>=4096` 将 `emit_fwht64_bf16` 提至外层走单遍 `zram_bm{16,32}`（`mlp_down M=24` 骤降 `-11.54 ms`）。 |
| **48L Dense GDN 开启 `FP16` 递推状态导致 `chunk=512 PPL` 偏移 `-4.10%`** | Dense 48 层长链 `GDN` 累加对 10-bit 尾数累积误差极敏感（`1.829 vs 1.907, cos=0.9538, KL=0.2095`） | 遵守**铁律 7**：新模型启用 `GDN_STATE_DTYPE=fp16` 前必先过 `chunk=512 PPL (<0.05%)` 门禁；Dense 48L GDN **默认锁死 `FP32`**。 |
| **`8-SG` Split-KV `r48` 溢出 `128–144 B` 及 `if (sg < 4u)` 分支内屏障导致 `cos=0.529 / NaN`** | 持有 `48` 个 float 累加器突破 Apple10 128-GPR 上限；子组分支内部调 `threadgroup_barrier` 在 Apple10 触发发散屏障死锁/错算 | 改用零溢出零 `acc_hi` 搬运的 **`8-SG r6/r16`（`114–121 GPR, 4.3–4.6 KiB SRAM, 0 B spill`；WI9.4 `r16_g2 GridOrder=2` `kvh`-minor 再降 `-0.25..-0.59 ms`）**，并将所有 `threadgroup_barrier` **提升至顶层统一 PC 执行**（`cos=1.0, max_abs=0.0`）。 |
| **对平缓 Dense 模型照搬 MoE 缩 `K`、误读 `CHAIN=1 sp_draft_gpu` 或漏对齐 `--mode ppl` 开关** | ① Dense Verify `M=2..8` 仅 `+3.5%`，MoE 缩 `K` 规则会直接掉速；② `CHAIN=1` 下 `sp_draft_gpu` 按 `ema_draft_base_ms_` 估算而非直接计核；③ `ppl` 默认与显式 `w4a8+exact_nax` 基线不同 | ① Dense `B>=2` 并发与线性路径必先实测 `M` 曲线并守住 `K=7`，`B=1` 单流极限走 16-Row 混合树；② 用 `vg+dg`（`sp_interval`）+ `OMLX_M5_DISABLE_SPEC_CHAIN=1` 核实草稿绝对耗时；③ `ppl` 对拍确保 `--prefill-linear-mode` 与 `--prefill-attention-mode` 完全同源。 |
| **非 norm `linear_affine_nax_swiglu` 在 `B=1 DFlash2 (t<=16)` 与 `Packed B=4 (t=32)` 间双边分叉** | `t=32` 发射 `2× BM=16` 行瓦片（`544 TG = 6.8` 波）吃 `SK=1` 赢 `+14 tok/s`，而 `t<=16` `DFlash2` `SK=1` 少劈核慢 `+0.56 ms` | 主干 64L 融合 `swiglu64_bm16_sk1_fwht64_norm` 全局锁定 `SK=1`（`-0.717 ms`）；非 norm `linear_affine_nax_swiglu` 严格按 `t > 16 SK=1`、`t <= 16 SK=2` 分流（保 `DFlash2 2.62 ms` + `Conc B=4 281.50 agg`）。 |
| **48L Dense GDN `tree16_s8_fast_v2` `65 GPR`（仅超 `64` 1 寄存器）落选** | 私有 `float del[16]` 顶出 `65 GPR` 跌下 64-GPR 驻留台阶（`1.610 vs v1 1.572 ms`） | 删去私有 `float del[16]` 直接读 `tg_del` 压回 `<= 62 GPR`（2× 驻留），在保持无损 `FP32` 持久态下反超至 `1.412 ms`（`-0.160 ms`）。 |
| **混合树与线性 `K=7` 混用，或 `W2 </think>` 后未区分非思考流** | 盲把 `use_w8` 改成 `T>=0.4 && in_thinking` 会误把 `Conc B=1` 推去 `w=16`（`-34 tok/s`） | 明确分域：`B>=2` Packed 守 `K=7`；`B=1` 走 16-Row 混合树（`TreeSuffixAutomaton` + `LookupAgreement`）并用 `in_thinking_phase_ + saw_thinking_phase_` 精确切换 `w=8/w=16`。 |
| **硬件 `uint4b_format` Prefill `cooperative_tensor` 缺 `row < 16u` 边界或 `half` 预乘 `scale2` 毁精度（WI9.5）** | 循环索引 `tg_mem` 缺 `if (row < 16u)` 触发 AGX `208 B` spill（2× 降速）；`sk0 = half(scale * scale2)` 破坏 `sk*sc + zk*q_sum` 抵消 | 循环内强制加 **`if (row < 16u)`** 清零 spill；`sk/zk` 存原始 `half` 仅在 FP32 `fma` 后乘 `scale2`，tail 加 `page_valid` 防 NaN；复用死 MLP `gate` 零增 UMA 实现 `91–101 TFLOPS`。 |

---

## 四、`[仅 Dense]` 与 Dense 相关的硬件边界与实测可证伪说明（同步更新自铁律 5 / 7 / 12）

- **AGX 联合驻留模型（铁律 5）**：Dense ZRAM 核禁止以插 `simdgroup_barrier` + `unroll(disable)` 强压 `63 GPR`（杀死 MLP 实测 `M=8/16/24` 慢 `+0.35/+2.54/+5.67 ms`），应保留无阻塞并行 `uint2` 访存（`72–78 GPR / 0 B spill`）与高驻留 `78-GPR BM=16` 两遍；多 SG `8-SG` 注意勿越 `96 GPR` 悬崖（如 `concat4_bm16_bn32 100 GPR`），单/低 SG 仅在恰好超出台阶 `1–6 GPR` 且不损 MLP 时才缩减（如消除 `float del[16]` `65 -> <= 62 GPR`），一切由 15 秒冷 DRAM 微探针裁决。
- **GDN 16-bit 状态压缩为可证伪项（铁律 7）**：严禁裸 `BF16` GDN 状态；48L Dense GDN 上实测否决的是**无缩放纯 `IEEE FP16`**（`chunk=512 PPL` 偏移 `-4.10%`），故当前默认锁 `FP32`。**带 per-head/tile 动态缩放的 16-bit 状态**只要能过 `chunk=512 PPL (<0.05%)` + 32K+ Passkey 门禁即可启用。
- **充裕 UMA 下的 `int8/fp8` KV 与草稿双轨 Pareto（铁律 12）**：大隐层 Dense（`H >= 4096`，草稿 BF16 `3.59 GiB` / Q8 `2.07 GiB` / MIVFP4 `1.27 GiB`）必做 `DFlash2-MIVFP4` vs `Q8` 双轨评测（省 `~806 MiB/轮` 全面压过微弱 `AL` 差；小隐层 MoE 草稿仅 `~400–740 MiB` 时则优先 `Q8`）；同时在 256 GiB 充裕 UMA 上若 `affine4_g128` KV 在 `16K+` 略微压低草稿对齐度，`int8/fp8` KV 中间档为可证伪提速选项。若进入 `Packed B=4..8 (total_m >= 32)` 或大隐层多行草稿算力区，`W8A8` 亦可经冷 DRAM 探针重测。
- **平缓 Verify 斜率**：Dense 模型 Verify 权重每 `BM=8` 瓦片只读 1 遍（`M=2..8` 仅 `+3.5%`），`B>=2` Packed 守 `K=7`，`B=1` 走 16-Row 混合树 + `Tree Option A` + `tree_selector_top_k >= sample_top_k`。

---

## 五、`[仅 Dense]` Sandwich-Norm + 独立 Attention Gate 架构 `MIVFP4e` 量化实战法则（Muse-Glimmer-1.5-30B Stage 0 沉淀）

- **禁 SpinQuant $R_1/R_2$，改用 5 处零派发 `FWHT-64` + CenteredRMSNorm Pre-Norm AWQ**：Sandwich post-norm 破坏 $R_1$ 正交吸收、独立 `sigmoid(gate_proj)` 破坏 $R_2$；关闭 `R_1/R_2` 后保持 Pass 1 闭环校准（采集**归一化后** `x_in / x_post / final_unit`），对 `(input_layernorm <-> q,k,v,gate_proj)` 与 `(pre_feedforward_layernorm <-> mlp.gate,up_proj)` 执行有界 Pre-Norm AWQ（CenteredRMSNorm 回写 **`(gamma / s) - 1.0`**，并持久化进 `miv_rotation_basis.safetensors` 与断点 `.scales.npz`），全 8 类层内投影统一 `input_transform="fwht64"`（以复用于 `hybrid_concat4`）。
- **窄 KV 强制 Q8 与共享 `lm_head` / 未归一化 `embed_tokens` 护栏**：
  - GQA=16 窄 `k_proj/v_proj`（52L 仅 `177.2M`）在 `mivfp4e` 下强制升 `oq_affine_q8_g64_bf16_v1`（`oq_nax_lane_g64_v2`, `fwht64`, 实测 **`45.50–46.68 dB`**），仅 `+88 MB` 保护稀疏 KV 精度；同时将 `attention_gate` 排除出 Stage 5a Q8 提纯以保持 `(q_proj, gate_proj)` 同构 4-bit。
  - `is_fwht64_eligible(..., fwht64_all_projections=True)` **必须显式排除 `"lm_head"`**（禁止旋转及吸收 `final_norm` 非正交 AWQ，避免破坏与伴生草稿的物理共享）。
  - `MuseGlimmerTextNormedEmbedding` 实证 `embed_tokens.weight` **严禁烘焙 `embed_norm`**（DFlash2 误喂 normed embedding 命中率 `15/15 -> 2/15` 崩溃）；`embed_tokens` 保分块 `oq_affine_q8_g64_bf16_v1`（`oq_rowsplit_k128_v1`, `45.50 dB`）或 `direct_bf16_v1`，运行时在主模型入口施加无权重 `embed_norm`。
- **Metadata 与组件分类双端 1:1 契约**：
  - Python `_NON_TEXT_TENSOR_PREFIXES` 与 C++ `classify_model_component` 须同步包含 `vision_adapter.` 与 `vision_projection.`，避免多模态适配器误判为 text 线性层。
  - 无权重张量的 `qk_norm` 须拆分为 `has_qk_norm=false` + `has_weightless_qk_norm=true`，防击穿现有按 `has_qk_norm` 加载 `q_norm.weight` 的逻辑。
  - `DFlash2` `bf16` 快速直装路径写 `source_profile="dflash2_bf16"` 而无 `manifest.model.dflash2_quant` 键；校验脚本以 `source_profile` 为准。
- **闭环编码吞吐与衍生包经验**：
  - `--closed-loop` 下 `gptq_mivfp4_quantize_2d` + `macaq_simulated_a8_refine_2d` 纯 CPU 执行，**会旁路 Metal Gaussian 拟合器**（`metal_gaussian_fit.fitted_weights == 0`，30B Dense 约 `37m / 85.8 GiB RSS / 28.3 GiB phys`；`Muse-Glimmer-1.5-30B-MIVFP4e` 实测聚合 `30.467 dB`，活跃线性 `4.5597 bpw` = `15.112 GB`，4-bit 层 `19.35–20.81 dB`）。需同时产出完整多模态版与纯文本版时，后续优先从已完成 MM `.miv` 直接剥离 `ModelComponent::vision`（`<10 s`）而非重跑 37 分钟闭环编码。
  - `DFlash2` `target_layer_ids` 在单步少样本消融上因邻层强相关差异微弱，且 `embed_norm` 等 BF16 向量校验容差应放宽至 `>= 0.1`（`norm=81.58` 舍入 `maxdiff=0.0563`）；务必在 Stage 4 C++ 运行时上线后用多块真实接受长度 `τ` 锁定最终 tap 偏移。

---

## 六、`[仅 Dense]` `Class N` 新架构最小正确 Bring-Up、Tokenizer/Jinja 兼容与分层摸底法则（Muse-Glimmer-1.5-30B Stage 1 沉淀）

- **`serve::Tokenizer` + `llama-jinja` 新模型族常见缺口（`miv-gateway` 底层直调 C++ `serve::Tokenizer`）**：
  - **`o200k` 风格正则与 `TemplateProcessing`**：`pre_tokenizer.Split` 若含 `Lu/Lt/Ll` 大小写区分及 `[\r\n/]*`，须在 `unicode.{h,cpp}` 补大小写谓词并在 `is_safe_bpe_segment_cut()` Rule 2 排除 `next == '/'` 防跨 32 KiB 切分；`post_processor` 为 `TemplateProcessing` 时放行解析但**勿**在 `Tokenizer::encode()` 自动前置 BOS（许多模板已输出 `{{- bos_token -}}`，否则会叠出双 BOS `[bos, bos, ...]`——注意与 HF `add_special_tokens=True` 夹具对拍时跳过首 BOS）。
  - **`llama-jinja` 裸参数 test 与 `unique`**：若上游 `chat_template.jinja` 使用 `is [not] sameas false` 或 `| unique(case_sensitive=true)`，需在 `parser.cpp` 支持二元 test 裸参数并在 `value.cpp` 补 `test_is_sameas`（布尔/None/Undefined 按类型+值判等，其余按指针）与保序 `array_unique`。
- **通道化推理协议（`to=self<|message|>` / `<atem:function_calls>`）接入铁律**：
  - **`scheduler.rs` 禁插合成 `</think>` 前缀**：非 `<think>` 模型（如 `reasoning_parser ∈ {"muse", "muse_glimmer"}`）在 `execute_submit()` 必须跳过 `<think>` / `</think>` 合成前缀注入，否则会在 `reasoning_content` 与非流式 `content` 开头泄露 `</think>` 并破坏 `NeedHeader` 通道识别。
  - **自动发现双端同步**：`ninfer-metal-serve` 的 `--spec-backend auto` 不仅查 `native_backend.cpp`，也走 `serve/src/serve/config.cpp` 的 `find_default_qwen4_35b_a3b_dflash2_dir()`；新增模型家族伴生草稿（如 `MIVFP4 -> Q8 -> BF16`, 校验 `is_causal=false`）须双端同步添加。
- **Stage 1 先通后优的闭环校验与 `OMLX_M5_PROFILE_SUBLAYERS=1` 100% 闭合账本**：
  - 当全局 `ninfer-metal.toml` 默认 `kv_dtype="affine4_g128"` 而新 `head_dim`（如 `hd=128`）尚未实现量化 KV 核时，Stage 1 显式回退 `BFloat16` KV；同时禁用不兼容的旧模型融合快路径并写入独立 `plan_key_suffix()`。
  - 独立 parity 校验程序须显式对齐 `GpuSamplingOptions::contract = SamplingContract::PositionCoupledV1`（默认 `LegacyRejectionV1`），链接补齐 `-framework IOKit -framework IOSurface`。
  - Stage 1 必跑一次 `OMLX_M5_PROFILE_SUBLAYERS=1` 输出 `sum(stage_timings) == submission.timing.gpu_ms` 的 100.0% 闭合账本（实测 `Muse-Glimmer-1.5-30B` Stage 1 在 `ctx~162 -> ctx~2215` 暴露标量 `muse_paged_attention` `23.9 -> 69.9 ms [45%->71%]`、未融合 Sandwich norm `9.5 ms [18%]` 与线性 `K≈7`），可直接精确排序 Stage 2–4 的优化 ROI；另注意 `CHAIN=1` 时 `phase_receipt` 的 `sp_draft_gpu` 为 EMA 拆估值，草稿双轨对比以 `sp_interval` 绝对耗时为准（`MIVFP4` 在 Stage 1 即比 `Q8` 快 `-1.29 ms/轮`、比 `BF16` 快 `-4.97 ms/轮`）。

---

## 七、`[仅 Dense]` Sandwich-Norm 单核融合、`FWHT-64` 尾声零派发与 `_v2` 几何裁决法则（Muse-Glimmer-1.5-30B Stage 2 沉淀）

- **单 Dispatch Sandwich-Norm 融合与 `mem_device` 屏障铁律**：
  - 将 `post_norm(delta) + residual_io` → `pre_norm(residual_io)` → 可选 `FWHT-64` 融进 1 个 `256`-thread `bfloat4` 内核（`32 B` SRAM，`0 B` spill），Pass 2 写回精确 `residual_io` 供 `DFlash2` `omlx_m5_forward_capture` 读取，`L=51`（非 `extract_last_row_head`）设 `apply_fwht64=0` 直产 `final_norm`。
  - **关键防坑**：当 Pass 2（`bfloat4` 跨步写 `residual_io`）与 Pass 3（`apply_fwht64 != 0`, `bfloat2` 按 64-elem 组读）的线程-元素映射不同时，**必须在 Pass 2 → Pass 3 之间使用 `threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)`**，仅用 `mem_threadgroup` 会引发 L1 脏读；在 `Muse-Glimmer-1.5-30B` 上 `rmsnorm_a8` 实测 `214 → 110 disp`、`T=1` **`9.462 → 2.033 ms`（4.65×）**、`M=16` **`7.087 → 1.828 ms`（3.88×）**。
- **零派发 `sigmoid(gate) + 2× FWHT-64` 与 `lm_head + softcap` 融合**：
  - `head_dim=128` 注意力尾声（含非 Split 与 Split-KV Merge）仅需 `256 B` SRAM `tg_out[128]` + `simdgroup_barrier` + 2× `omlx_m5_fwht64_sg32` 即可消除 52 次 `emit_fwht64_bf16` dispatch（`linear_attn_o`: `T=1 1.719 → 1.378 ms`, `M=16 1.896 → 1.523 ms`）。
  - `affine_nax_q4_zram_bm{8,16}_n32_core_ex` 模板化 `Softcap=true`（先转 `bfloat4` 再乘 `output_multiplier` 与 `tanh` 保 **0-ULP 位级一致**）消除全词表 DRAM 往返（`M=16 head_sample`: `2 → 1 disp`, `0.774 → 0.734 ms`）。
- **必须按真实形状逐核消融，禁盲目泛化 `_v2` 变体**：
  - `swiglu64_bm16_sk2_fwht64_v2` 在 `6656×19968` 上净胜（`M=16` `8.808 → 7.698 ms`, `-1.30 ms` 含省去 `emit_fwht64`），可按对齐不变量泛化；
  - 但 **`bm16_bn32_bns16_sk8_v2`** 在 `6656×19968` 上因跨 `K=64` 循环同时保活 4 组 `uint2 + ms + ss` 且缺少中段 `simdgroup_barrier(mem_none)`，较 v1 `bm16_bn32_bns16_sk8` **反慢 `+0.952 ms`**（`5.503 vs 4.551 ms`），`o_proj` 反慢 `+0.069 ms`——必须回退线性/down 路径至 v1 并保留 `BN=32`（`NO_BN32` 暴慢至 `5.919 ms`）。
  - 同理，80 核 Ultra 上 `T=1` `mlp_down` 保持内联 `FWHT-64`（hoist 反慢 `+0.078 ms`、多 `52 disp`），`concat4` 保持无屏障 `r4_t1`（`t128_t1` 反慢 `+0.076 ms`）。
- **打包批处理 `final_norm_offset` 隐蔽 Bug**：
  - `compile_packed_batch_profile` 的 `ar_head_affine_xs` 与 `ar_head_m2` 必须使用 `final_norm_offset`（而非 `normalization_weight_offset`），且对不使用 `affine_nax_xs` 的 `q4_zram_n32` 模型（如 `Muse`）跳过 `ar_head_affine_xs`。
- **实测里程碑（Stage 2, 默认 `DFlash2-MIVFP4`）**：`T=1` 非注意力 `28.774 → 18.310 ms`（`-36.4%`）、`M=16 verify` 非注意力 `27.649 → 19.230 ms`（`-30.4%`），`Pure AR` `16.58 → 18.84 tok/s`、`W1 40.48 → 54.74 (+35.2%)`、`T=0.6 25.95 → 32.24 (+24.2%)`、`Conc B=4 47.42 → 50.88 agg tok/s`。

---

## 八、`[仅 Dense]` `hd=128, GQA=16` 单遍 NAX 注意力、`W4A8` Sandwich-Norm 与 39L SWA KV 裁决法则（Muse-Glimmer-1.5-30B Stage 3 沉淀）

- **低 KV 头数（`KV_h=2`）80 核饱和与窗锚定 Split-KV**：
  - `GQA=16, hd=128` 单遍 NAX `r16_hd128`（`BK=16, WN=2, 1,024 B SRAM, 113 GPR, 0 B spill`）采用 `GridOrder=2` 并把 `max_splits` 抬升至 **`>= 64`**，确保 `2 × splits` 吃满 M5 Ultra 80 核；同时在 39L SWA 上用**窗锚定 split range**跳过窗外块，`T=1` 注意力从 `24.15 → 2.01 ms (12.0×)`、`ctx~2215` SWA 满窗从 `70.04 → 2.26 ms (31.0×)`。
  - `Affine4_g128` `hd=128` 采用 `4-SG 1-group` `r16_g2_hd128`（`82 GPR, 6,592 B SRAM, 0 B spill`），复用同一个 `split_merge_half_4sg_hd128`（`23 GPR, 3,104 B SRAM`，可选融合 `sigmoid(gate) + 2× FWHT-64`）。
- **Flash-NAX `hd=128` 零溢出尾声与比特精确 `half4` 广播**：
  - **16B 溢出消除**：`BF16 bk16_wn2_wm{2,4}` 去 `KeepQInRegs` 后仍留 `16 B` spill（`126 GPR`）；将 `tok/qh/qv` 打包进 `row0_packed` / `row1_packed`、延迟读取 `p.sliding_window` 与 `p.flags & 2u`、在 `apply_fwht64` 使用 `simd_broadcast(row*_packed, r_lane)` 后双变体全清零（**`0 B spill, 124 GPR`**）；`WM=4`（`8,192 B SRAM`）在 `32K` 胜 `WM=2` **`+8.9%`**（`2,453.5 vs 2,252.4`）、`512` 胜 **`+56.5%`**。
  - **比特精确打包坑**：`attention_affine4.metal` 中严禁写 `float4(as_type<uint2>(half4)...)`（会做整数→浮点转换损坏位模式！），必须使用 **`as_type<float4>(uint4(...))`**；`Affine4 bk32_wn2` 去掉 `KeepQInRegs` 并将 `qfirst` 移入 `!full_cf` 后降至 `0 B spill (116 GPR, 6,272 B SRAM)`。
- **`8K` `W4A8` Sandwich-Norm + 统一 `all_fwht` `hybrid_concat4 (N=8704)` + `S1A` `L51` 裁剪**：
  - `omlx_m5_sandwich_postnorm_add_prenorm_a8_g64`（`30 GPR, 16 B SRAM, 0 B spill`）同样须在 Pass 2 → Pass 3 `bfloat2` 重读间加 **`threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup)`**；`try_hybrid_concat4_w4a8_nax` 支持统一 `all_fwht` 四路融合；`extract_last_row_head` 路径跳过 `L51` 死行 MLP；`B>1` 对 `Muse hd=128` 强制启用 `slot_split`/`slot_env`。
- **39L SWA-2048 混合模型慎用均匀 4-bit KV（默认锁 `BF16`）**：
  - 当 39L SWA 锁定 `2K` 常数（仅 `78 MiB`）且仅 13L Global（`13 KiB/tok`）线性膨胀时，`BF16` 与 `Affine4_g128` 在 `B=4 128K` 的 RSS 几乎一致（`17.69 vs 17.78 GiB`），而均匀 `Affine4_g128` 导致 `tool_nonstream` 退化为 `finish=length` 且流式多出赘述，同时在 `Conc B=4`（`179.86 vs 160.29`）、`Short T=0`（`134.84 vs 104.09`）与 `API effort` 上输给 `BF16`——**保持 `kv_dtype = bf16` 默认**（`Affine4_g128` 仅留 `OMLX_M5_MUSE15_AFFINE4_KV=1` opt-in）。
- **Stage 3 实测里程碑（`BF16 + DFlash2-MIVFP4`）**：`Pure AR 18.84 → 55.01 tok/s`、`W1 54.74 → 117.19`、`W2 T=0.6 33.00 → 92.45`、`W4 4K copy 73.93 → 230.32`、`Conc B=4 50.88 → 179.86 agg`、`Prefill 32K 235.7 → 2,453.5 tok/s`、`114.6K` 长文 `1,683.9 / 126.41 tok/s`（`RSS 17.67 GiB`）。
- **Stage 4 实测里程碑（原生 `block_size=16` `Tree16 Option A + DraftAhead + twospan_softcap + o200k` 窄词表, 全核 `0 B` spill）**：
  - `Pure AR` 无回归 `55.08 tok/s`（`gap=18.4 ms`）；`W1 117.19 → 170.13 (+45.2%)`、`W2 T=0.6 92.45 → 148.09 (+60.2%, Pareto 167.98)`、`W2 T=1.0 k=64 68.76 → 135.45 (+97.0%)`、`Short T=1.0 k=64 58.76 → 108.12 (+84.0%, A/B 119.75)`、`W3 110.22 → 119.12`、`W4 novel 69.08 → 82.47`、`Conc B=4 177.62 agg (5.77s)`、`65.6K` 长文 decode `75.47 → 116.41 tok/s (+54.2%, RSS 17.78 GiB)`、`sp_interval mean=24.89 ms`。
  - **关键跨模型经验**：① `M=16 (19.80 ms)` 比 `M=8 (21.19 ms)` 快 `1.40 ms`（`M>=9` 激活 `bm16_bn32` + `swiglu64_bm16`），Dense `B=1` 严禁缩窄树/草稿宽度至 `<16`；② `Tree Option A` 与 `DraftAhead` 必须检查 `draft_width` 与 `max_depth` 硬编码（原 `8U/7U` 会腰斩 `b=16` 草稿）；③ 树校验 KV append 须拆分 `rope_pos` 与 `kv_pos`（`use_positions_buf & 2u`）；④ OpenAI 显式 `"seed"` 会强制 `use_verify_parity_t1()` 并悄悄关闭 `Option A` 与 `Tree16`；⑤ `DFlash2-MIVFP4`（`17.73 GiB`, `W1 161.39 / W2 T=0.6 167.98 / B=4 174.81`）全面优于 `Q8`（`18.94 GiB`, `140.09 / 133.68 / 163.56`）与 `BF16`（`21.18 GiB`, `136.29 / 127.39 / 167.01`）；⑥ 共享 `<|message|>` 通道的多模态/ATEM 模型须用双 token 状态机开思考，禁止将其放入 `think_token_ids`。
- **Stage 5 实测里程碑（流式零泄露 + ATEM L2/L3 + `B=1..8` `M<=16` 单瓦锁）**：
  - 流式 `" to=self<|message|>"` 彻底清除（`pending_initial_header` 状态机，`cargo test --lib 46/46`）；12 轮 ATEM 多轮工具流（含打乱 JSON key + 省略 `tool.name`）**`l2_delta=11/11, l3_turn_splice=11/11, prefix_cache_hits=11/11`（恢复 `37,730` tok），第 3–12 轮总耗时中位数 `487.8 ms`（`3.3×` 提速）**；`json_schema` `valid=True (958.2 ms)`。
  - **并发 `M<=16` 悬崖定律**：`B=4` 锁定 **`K=3 (M=16)`** 达 **`241.19 agg tok/s`**（`host_gap 33.9 us, -59%`）vs `K=7 (M=32)` `190.41 agg`（`+26.7%`，因 `M=16->20` 触发 `bm16` 双瓦重读全模型权重 `+7.7 ms/轮`）；`B=1/2/4/8` 扩展 **`106.42 / 176.27 / 237.45 / 225.27 agg tok/s`**（`B=8` + `4 GiB` rolling cache 峰值 RSS **`18.46 GiB`**）；`W1` 复测 **`195.40 tok/s`**, `W2 T=0.6 164.75`, `W3 126.82`, `W4 copy 219.51`。
- **Stage 5.5 专项对标与收口法则（`Muse-Glimmer-1.5-30B-MIVFP4e`，`0 B` spill、`SV=1 CLEAN`、`C++ 2/2`、`Rust 46/46`）**：
  - **`with_page_pressure` 扩容/驱逐前必调 `flush_in_flight_commit()`**：否则可能触发 `"Metal async ICB batch contains empty or foreign profile"` 崩溃（根治 `W2 rep=0` 崩溃，终验 `6/6 OK`）。
  - **低 KV 头（`kvh=2/4`）`hd=128` 禁止盲用 `DirectOut`，且 `split_target_tgs = gpu_cores * 12`（`960`）**：`DirectOut` 在 `T=1`（4 TG）、`M=16`（64 TG）和 `B=4`（16 TG）上饿死 80 核 Ultra（`T=1 -4.76 tok/s`, `M=16 +1.23 ms`, `B=4 short 24.49 vs 22.08 ms`）；改用细粒度 envelope `{512, 5120, 10240, 16384, 20480}` + `split_partial`（含 `eff_env >= 128U`）+ 多槽合并 `BF16 hd=128 GQA=16` packed 注意力核（`kv_append_batched_bf16` + `{split_partial,direct}_r16_batched_hd128`）后，`B=4` 3-Way 达 **`235.43 agg (2.78×)`**、`scale B=4/B=8` 达 **`259.21 / 292.41 agg (+9.2% / +29.8%)`**。
  - **多拍 `>=75%`-cold `SymCold` 对齐**：128-tok 系统提示前缀命中会使 `matched_tokens_ == 0U` 失效；放宽至 `matched_tokens_ * 4 <= prompt_.size()` 并配有限 `cold_wave_hold_count_`（`<= min(7, tasks.size()-1)`）才真正对齐 `Conc B=4 (8K)`。
  - **往 `DFlashForward` 加 `embed_norm` 前必查草稿 `layers.0.input_layernorm.weight` 尺度**：Muse 官方 `DFlash2` 的 `L0 input_layernorm` 为 `mean=+0.0292, rms=0.0446`（仅为 `L1..4` 的 `1/10`），说明其直接基于 raw 未归一化 `embed_tokens`（RMS `0.0625`）训练；强行补 `embed_norm` 导致 **11/12 负载暴跌 `-6.2%` 至 `-14.2%`**，已物理回滚。
  - **单流与 `Tree16` 精准取舍（严守单变量 A/B）**：保留 `T=1` L2 常驻 `emit_fwht64_bf16`（4 项 AR 全升 `+0.21..+0.51 tok/s`，`Pure AR short 55.97`）、`h=6656` 寄存器缓存 `bfloat4` 草稿 `rmsnorm/conv_add_rmsnorm`（`dg 3.30–3.49 -> 3.12–3.16 ms`）、`PLD_CAP15`（避免 `M=24` 双瓦悬崖）、以及 `CALIB16 + PLD_ALT`（`s55_flags=0x5U`）；坚决淘汰并删除 `SANDWICH_REG`、`sk8_muse`、`LOOKUP_AGREE`（6/7 负载回退）与 `sk=4`。
  - **终验核心里程碑（`bench_3way_showcase.py` vs Stage 5）**：`Pure AR 55.97 (+1.6%)`, `W1 155.36 (+15.1%, vg 20.27ms, dg 3.15ms)`, `W2 101.75 / think 140.84 (+18.5%, max_gap 28.04ms, 6/6 OK)`, **`W3 p50 459.87ms / tpot_p95 26.77ms (反超 Qwen3.8-27B Stage 9 462.82ms / 29.01ms!)`**, `W4 181.12 (+16.6%)`, `Conc B=4 235.43 (2.78×)`, **`Peak UMA 45.26 GiB (省 21.05 GiB vs 27B)`**；`stage1_bench` `W2 T=0.6/1.0 177.26/144.14`, `W3 136.98`, `W4 copy/novel 238.55/90.08`。剩余吞吐差距主要源于官方草稿 `AL` 天花板（`W1 3.597`, `W2 2.569`, `B=4 8K 1.793`）。
- **Stage 5.6 并发极限压榨法则（`Muse-Glimmer-1.5-30B-MIVFP4e`，`0 B` spill、`SV=1 CLEAN`、`C++ 2/2`、`Rust 46/46`）**：
  - **排查 `B>1` 链式 `pvg` 必先跑 `OMLX_M5_DISABLE_SPEC_CHAIN=1`**：`native_backend.cpp:18499` 用 `ema_draft_base_ms` 倒推拆分 `total_gpu_ms`，会把草稿 padding 膨胀伪装成 `pvg` 变慢。拆解后定位到 `DFlashForward::compile_packed_batch` 硬编码 `slot_stride=8U`（`B=4, K=3` 扩成 32 行并静默关闭 `multispan` 窄词表 + fused softcap）；缩为 `slot_stride=4U`（复用参数高 bit，0 新 PSO）直接砍掉 **`pdg -38%..-39%`（`-2.0..-2.4 ms/round`）**。
  - **按层混合 KV（`39L SWA BF16 + 13L Global Affine4_g128`）三处必对齐**：① `execution_fields["kv_dtype"]` 区分 `"bf16_swa_affine4_global"` 防 NVMe 前缀跨模式串台；② `qwen_forward.cpp` 所有 `kv_page_bytes(...)`（含扩缩容、快照、恢复、`gather_kv_pages_layer_major_into`）必须改用 `layer_kv_format(layer_index)`（Global `10 vs 32 KiB/page`），否则异步落盘越界抛 `Metal buffer range is out of bounds`；③ 混合 KV 在 `8K_T06` 净降 `v_slot 6.91 → 6.58 ms (-1.32 ms/round)`、`agg 320.0 → 347.3`、`B=4` UMA `-0.72 GiB`，但在低熵 `T=0` `W4 4K` 存在 `-35.95 tok/s`（`160.87 → 124.92`）权衡（`W4 16K` 持平 `150.47 vs 149.29`）。
  - **`M=16` 单瓦内 `B=4 × 4-node` 无损 `1-2-1` 并发微树**：保持 `total_m=16` 零额外草稿/权重读取，高熵（`T>=0.4 && q0<0.72 && rem>=0.05`）动态切 `1-2-1` 无放回抽取 `c1 ~ q(·|≠c0)`，精确两步残差拒绝 + 4-bit `anc_mask` + 强制分离 `attention_positions`（RoPE）与 `active_kv_positions`（KV）+ 非连续路径 `[0,2]/[0,1,3]` 压缩 KV 与 `feature_history`；**踩坑**：`Encoder::dynamic` 会对全零相同的 per-slot 结构体去重，必须传唯一初值（如 `.base_pos = uint32_t(b)`），否则 `slot 0..2` RoPE 被 `slot 3` 覆盖。真实散文 `short_T06` `AL 1.520 → 1.640/1.698`、`agg 243.4 → 269.6/271.3 (+11.5%)`、`short_T0` 零回退。
  - **并发终验里程碑（vs Stage 5.5）**：**`Conc B=4 (8K, T=0.6)` `235.43 → 267.52 agg (+13.6%, per 69.10)`**、**`Conc B=1` `100.96 → 123.93 (+22.8%)`**、**`scale B=8` `292.41 → 330.69 agg (+13.1%, RSS 18.32 GiB)`**、`W1 157.06 (med 157.05)`、`W2 102.63`、`W3 11/11 (hit 90.9%)`、`tool_nonstream 3/3`。另注意并发客户端给每槽传不同 `seed` 会导致 `B=4` 串行退化为 `B=1`。
- **Stage 6 预发布门禁、冻结缺陷修复与终验（`Muse-Glimmer-1.5-30B-MIVFP4e`，commit `8e544f82`）**：
  - **末层死行裁剪必须默认关闭且显式 opt-in**：`prune_last_*_mlp` 必须受 `QwenPrefillOptions::allow_*_last_layer_prune`（默认 `false`，仅 `native_backend.cpp` 推理服务设 `true`）控制并隔离 ICB 缓存后缀（`.ms3llp0`）；否则独立 `--mode ppl`（`inspect_tensors=true` 且无 `inspect_tensors_workspace`）会读到陈旧的 `L-2` 隐状态导致 8K PPL 失真（Muse 修复后 `7.27 → 1.8084` vs `BF16_ALL 1.9309`, `-6.35%, cos=0.99681, JS=9.11e-7`）。
  - **Hybrid KV 必须防御标量 BF16 注意力回退**：`layer_kv_format()` 必须检查 `!muse15_s3_nax_attn_disabled()`，防止 `NAX_ATTN=0` 时标量 BF16 核误读 4-bit Global 页产生 `non-finite logit` NaN。
  - **编码器配置解析防御 `null` JSON 字段**：用 `text_cfg.get("sliding_window") or 2048` 显式判空，严禁裸写 `int(text_cfg.get("sliding_window", 2048))`（`"sliding_window": null` 会令 CTest 抛 `TypeError: int() ... not 'NoneType'`）。
  - **`reasoning_effort` 专用模板禁传 Anthropic `thinking={"type":"disabled"}`**：无 `enable_thinking` 开关、仅认 `reasoning_effort` 且固定输出 `to=self` 通道的模型（如 Muse-Glimmer），传 Anthropic `thinking={"type":"disabled"}` 会回落默认 `xhigh` 并绕过 SMG 解析器泄露 `to=self<|message|>`；统一改用 OpenAI `reasoning_effort="low"` 或 Anthropic `thinking={"type":"adaptive"|"enabled"}`。
  - **冻结产物四表终验摘要（`dist/MIV.app` v0.2.3，56 库 `0 B` spill、`ctest 56/56`、`Rust 46/46`、`Swift 76/76`、`pytest 2/2`、Passkey `9/9 + 3/3 (256K)`、`2× 0-bit` 确定性 `64/64`、ATEM `ns 3/3 + stream 1/1 + effort 4/4`）**：`B=1` 单轮连贯语料 `8K T=0/0.6: 401.3/422.7`, `16K T=0: 516.0`, `32K PF 2501.1 / Dec 384.8`, `131K PF 1729.1 / Dec 319.6`, `261.8K PF 1217.5 (215s) / Dec 327.6 (89.51 GiB)`；`B=4` `2K T=0/0.6: 534.6/420.6 agg`, `8K T=0/0.6: 516.6/319.3 agg (38.61 GiB)`；多轮 `Thinking ON (T=0.6)` 暖续写 `16K/32K/52K/259K`: `153.4/108.4/126.0/91.5 tok/s`（`TTFT 145.7/170.1/204.8/548.9 ms`, `max_gap 26.4–40.5 ms`）；Meta 官方 `T=1.0, top_p=0.95, top_k=64`: `117.8/101.2/119.2/74.8 tok/s`（`TTFT 97.6–177.3 ms`, 零报错零泄露）。
