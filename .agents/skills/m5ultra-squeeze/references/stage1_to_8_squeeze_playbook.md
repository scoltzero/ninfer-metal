# Stage 1–8 M5 Ultra 实战压榨配方、反杀陷阱与 `Qwen3.8-Flash-Next` 定向迁移指南

本文沉淀自 `Qwen4-35B-A3B`（`main`: `e48adbbf -> f09546bc`，80 核 Apple10 / 256 GiB UMA）完整 8 个 Stage 实战：每条经验均附真实函数/核名称、真机定量收益与直接面向 **`Qwen3.8-Flash-Next`（`H=2560, 48L = 36L GDN + 12L QSA, E=512, top_k=10, F=640, gqa=12, DFlash2 q=4096`）** 的移植核查点，既保跨模型通用性又避免空泛套话。

---

## 一、Stage 1–8 端到端压榨配方（含实证数字与精确条件）

### 1. 先建服务端硬件账本再动核（Stage 2A）
- **三合一拆解**：用 `OMLX_M5_PHASE_TIMING=1` 闭合拆解请求壁钟（`ar_gpu` / `ar_gpu_idle` / `sp_draft_gpu` / `sp_verify_gpu` / `sp_sched_gap` / `sp_verify_to_draft`，闭合误差 `< 0.2%`；真实 `T=0.6` `top_k=0` 下必查 **`fc_n == spec_rounds && sp_select < 10 us`** 验证单 CB 链真正命中），叠加 `omlx_m5_prefill_matrix_bench --profile-sublayers`（按子层 `moe_mlp` / `sage2_minf_attn` / `gdn_*` 分账）与 `xctrace` 对比竞品。
- **反直觉教训**：Stage 2A 曾以为 HTTP/SSE/detokenizer 或 `sp_verify_to_draft` 拖慢吞吐，实测 `detok+SSE` 仅 `3.7 us/tok`、`sp_verify_to_draft` 仅 `8.2–22.1 us/rnd`；真正吃掉性能的是 `ar_gpu_idle = 226.4 us/tok`、40L MoE `270 GB/s` 碎 dispatch 与 `is_causal=false`。**没有账本分账，严禁凭直觉开核。**

### 2. 解锁 `ar_pipe_[0..1]` 异步 AR 与 P0 三件套（Stage 3）
- **`pld_needs_verifier` 检查（`-98.1%` 宿主空转）**：核验 `--spec-backend none` 时 `ar_async_steps > 0`。曾因 `native_backend.cpp` 无条件置 `pld_needs_verifier = enable_gpu_verify` 导致 `any_speculative=true` 永久锁死 `ar_pipe_[0..1]`（`ar_gpu_idle 226.44 -> 4.36–4.58 us/tok`）。
- **GPU 端 `PositionCoupledV1` 采样反馈 + 零稳态开销 1-step 回退**：`position_sampling.metal` 新增 `omlx_m5_position_sample_logits_feed_full` / `stage2`（`2,148 B` SRAM, `0 B spill`）直写设备 `feed_token[0]`；通过 `capture_ar_rollback_snapshot` / `rollback_in_flight_ar()` 处理 EOS / stop / `max_new_tokens` / 相变温度跳变并保护 KV/GDN/W3 L3 不被污染。
- **P0 三件套**：(1) `T<=0` 放开贪心 Auto PLD（`dflash_auto_pld_allowed()`）；(2) `cache_budget_bytes > 0` 强开 `strict_prefix_cap = true`（`8 GiB` 自动 cap 压低 Peak UMA `-27+ GiB`）；(3) `NativeTask` 把首 token 后 `end_target` `~63 MiB` GDN checkpoint 拷出 TTFT 并合并 W3 同轮重复写。

### 3. `T=1` & `M<=8` MoE / GDN / HC 压榨（Stage 1 & Stage 4）
- **`T=1` MoE 3-Dispatch 与在线 `FWHT-64` 前移**：
  - 按 `router_gemv` → `routed_only_t1` + 无 barrier 共发 `shared_only`（`u9_p9r8`）→ `down` 压缩（40L MoE `2.49 -> 1.30 ms`、`decode_t1 5.05 -> 4.50 ms`、`W4 Pure AR 182.9 -> 200.8 tok/s`）。
  - **在线 `FWHT-64` 前移只算 1 遍**：`down_v2_r2_bt` 中上千个输出 TG 对同一份中间激活重复算 `~1,024×` 在线 FWHT-64，将其前移进 `SwiGLU` 写回 `mid_buf` 尾声只算 1 遍、`down` 零变换直读（0 新增 dispatch、0 权重重转码）。
- **`M<=8` Verify NAX/L2 合并与 GDN 投影合并**：
  - `q4_nonverify_t8_mega` + `2-line L2/SLC` 跨 token 网格转置（40L MoE `M=8` 打到 `720–750 GB/s`，`verify_t8 10.72 -> 9.52 ms`）。
  - 30L/36L GDN 输入投影 `{qkv, z, a, b}` 若 `M<=8` 仍走拆碎分支，接入 `hybrid_concat4_bm8`（`qwen_forward.cpp:4430`）或共发 `concat2`，直接砍掉 `60+` 碎片 dispatch/barrier。
- **DFlash2 抽头无侵入搭车 + 热核进 `<= 56 GPR`**：SpecForge `L_i+1` 抽头并入 post-PLE `attn_hc_read` 尾声（`-5` disp/bar, `0-ULP`）；QMV 与路由主核剥离冗余分支压进 Apple10 `<= 56 GPR` 硬件驻留档位。

### 4. QSA 长上下文：Verify (`M=2..8`) 与 Prefill (`T>=16`) 分治架构（Stage 5 & Stage 8 WI2）
- **`M=2..8` Verify 索引器共享读取（`3.29×`）**：下放阈值打破 `t>=16` 限制，用 `qwen4_index_bt8_shared_scores*` 一次扫全量 `pooled` key 同时算 `t<=8` 个 query（`36..45 GPR / 0 B spill / 8,960 B SRAM`, 16K `T=8`: `0.507 -> 0.154 ms`, `0-ULP`）；`select_u32` 若 `< 0.15 ms` 则保留 1-TG 轻核避免多加 barrier。
- **`M=2..8` Verify Split-KV：冷 SLC 下 `8-SG` 精确 `[8,256]` MMA 压倒 Union 原型（`2.51×`）**：在 `M=2..8` 下，256 线程 `8-SG` 精确 MMA（`53..54 GPR / 0 B spill / 12,944 B SRAM`, 零 union dispatch、`0.889 -> 0.334 ms`）在 `128 MB` 冷 SLC 下显著胜过先建位图再计算的 union 原型，覆盖 `affine4_planar` 与 HDR-safe `bf16->f32`。
- **`T>=16` Prefill：正相反，G=4 Exact-Union 共享 KV 大胜（`2.47×`）**：
  - `ratio=4` 相邻 4 个 query 共享 `~75%` Top-K 块（实测 `U ≈ 535–555` vs `4×512=2,048`），1-token 核每 token 重复读解量化 ~3.8× 且 MMA 一半填零。
  - **两步方案**：① `qwen4_qsa_prefill_union_g4`（`128t, 20 GPR, 8,224 B`, `0 B spill`）：dense 写哨兵 `0x80000000u | complete`，sparse 编码 `(block_id << 4) | (1u << r)`（支持 `2^28` 块绝不溢出），偶数 `r` 升序 + 奇数 `r` 降序加载后若已单调则走 **21-barrier bitonic 归并快路径**（无序走 66-barrier 全排序），按位 OR 去重并精准追加 `<=2` causal tail；② `qwen4_sparse_attention_prefill_g4_nax_{affine4_planar,bf16}_hd256`（`256t / 8-SG`, `14,624 B`, `0 B spill`, `2 TGs/core = 16 SGs/core`）：Dual-Half 全 `[16, 256]` MMA（Half 0 `t0,t1`, Half 1 `t2,t3` 零死行），8 SG 协作读+反量化 1 次 KV 写入 `tg.buf.kv`，逐列按 `mask4` 与 `at <= cache_start + t_r` 掩蔽。16K `sage2_minf_attn 490.43 -> 198.83 ms`，HTTP Prefill `4K 9312 -> 11410`、`16K 9215 -> 10868`、`128K 8820 -> 10201`、`256K 8477 -> 9685 tok/s`。

### 5. `DFlash2` 四件套、Q8 止损-融合-晋级三步法与单 CB 链（Stage 2B / 6A / 6B / 6C）
- **满 2048 窗口四件套（`2.56 -> 1.51 ms`）**：`2-tok/TG GQA Split-KV`（`-0.80 ms`）→ `80-core SK=8 NAX`（`-0.18 ms`）→ `5L Context KV` 拼接 + `rope_cache_append_5layer`（`-0.055 ms`）→ `selector_finish 512t`。
- **Q8 草稿三步走（不写 `W8A8`，先止损门再融合晋级）**：
  - `B=1 M=8` 草稿仅 `4.11 GOPS`，100% 带宽+dispatch 受限，**严禁做 `W8A8`**。
  - **Stage 6A 止损门**：先按上游模型卡声明的 `is_causal`（SpecForge 为 `true`，incoai 为 `false`）跑 PyTorch 验证与同 seed ABAB 验 `AL` 损失 `<= 1.5%`。
  - **Stage 6B `W8A16` 融合（`93->73` backbone / `116->78` fused disp）**：`5L Context KV` 拼接（`concat_id = 0xF0000100`, 必须守 **`capacity * 5 <= ctx_buf_rows`** 防越界）、`5L Backbone QKV` 拼接（`0xF0000200+L`, 单流 + Packed `B>=2`）、`omlx_m5_affine_nax_q8_zram_swiglu_bm8_bns16_sk{1,2,4,8}`（`simd_shuffle_xor` 内联 `xsum` 省 5 次 dispatch，`60..61 GPR / 0 B spill`，strict `is_slice` 拦截，真机锁定 `SK=8`）。务必在 `SpecControllerConfig` 设独立 `draft_is_q8` 先验（`1.44 ms` vs BF16 `1.74 ms`）防破坏既有 BF16 单测。
  - **Stage 6C 晋级与单 CB 链（`-0.22..-0.30 ms/rnd`, `18/18` `0-bit` SHA）**：C++ 自动选 Q8 时必须用 `nlohmann::json` 按模型族核验 `config.json` 预期 `is_causal` 布尔值（否则平滑回退 BF16）；在 `B=1` 稳态用 `replay_icb_batch` + 32 线程 `omlx_m5_draft_to_verify_handoff`（`17 GPR / 0 B spill / 0 B SRAM`, 对齐 `selector_top_k=16 -> max_proposal_k=32`）把 `Draft -> Bridge -> Verify -> Select` 合进单 CB（必须放行 `top_k == 0` CPU fallback 并确保 `ple_residency="auto"` 在 `B<=4` 内保常驻 PLE，否则 `fc_n == 2*rounds` 静默关停单 CB；`selector_fallback != 0` 触发 `abort_verify()` 无损重跑），并将联合 CB 耗时按公式拆回 `spec_controller` EMA 防污染选桶。

### 6. `B=1` 动态深度 `K` + 三档动态相变温度 + `<tool_call>` 无损 Auto PLD（Stage 5 WI3 & Stage 7）
- **`B=1` 动态 `K`（专治 `W2 16K T=0.6` `+38.6 tok/s`）**：绝不硬锁 `K=7`，仅在精确预编译 Verify ICB 桶 `{3,4,5,7}` 内寻优（**跳过不在桶里的 `K=6`**）；`T>=0.50` 从 `K=4..5` 暖启动、`T<=0.25` 守 `K=7`，配非对称滞回（陡峭 `E>=512` MoE 用 **`1%` 升级滞回** vs `3%/8%` 降级滞回，且高熵 `T>=0.50` 改用 `K=5` 36 轮甜点探针避开 `K=7 (M=8)` 负收益悬崖）及 `on_thinking_phase_exit()` 切出 `</think>` 立刻反弹 `K=7`。
- **3 档动态相变温度（`0.65 / 0.4 / 0.2`）与 `<tool_call>` 无损 Auto PLD**：仅在客户端未传 `temperature` 时启用；进入 `<tool_call>` 且 `temp <= 0.25F` 放开无损 Auto PLD（**绝不降为 `T=0`**）；`should_index_prompt_lookup()` 须从 prefill/`<think>` 起持续建索引；相变跨步安全回滚在途 `in_flight_ar_`。

### 7. 多并发对称冷启动与 `single / agg / e2e` 口径防误判（Stage 8 WI1）
- **冷启动对称门控 + 最小进度公平调度**：`skip_initial_512_split` 若仅按 `active_occupied_count() == 1U` 会让第 1 条槽吃满 `4096` 而后续同批并发槽被迫拆成 `512`，叠加固定下标顺序与 `decode_debt_rounds` 导致长尾饥饿；改为多槽下首 chunk 同步完成等兄弟入队（`hold_first_chunk_for_conc`）+ 两处 `non_batchable` 按最小 `offset_` 与轮转 `prefill_round_cursor` 推进（`B=4 agg 157.24 -> 344.37`, `B=8 t_first_spread 0.1 ms`、`e2e 145.75 -> 180.7–183.0`）。
- **识破竞品 `single` 假象**：Splash 串行逐条 Prefill 使尾条请求的 `TTFT` 被拖至 `4.9–10.2 s`（MIV `5.8–5.9 s`），尾条最后等效 `B=1` 独占跑出 `231–245 tok/s` 拉高 `single` 中位数，但真实并发解码总产出 `agg` 只有 MIV 一半（`195–201` vs `344–377 tok/s`）。

---

## 二、已证伪负收益实验与高频隐藏雷区（严禁重踩！）

### 已证伪的负收益 / 无效实验
| 实验方案 | 实测结果 | 根因（为何淘汰） |
|---|---|---|
| `OMLX_M5_ENABLE_MOE_DEDUP=1` / `M<=8` bitmask dedup | `+1.37 ms/rnd` (`E=256`) / `+2.31..+5.56 ms` (`E=512`) | `M<=8` 额外位图扫与同步开销远超省下的专家带宽 |
| 重尾 `E=512` `W4A8 MoE BM=16/32` & `BN=128` | `T=256..4096` 全程慢于 `BM=64` | 缩小 `BM` 切碎热门专家重读 `2–4×`、`BN=128` 减半 `grid_x`；胜出方案是在 `BM=64` 内加 `kloop16` + `compact32` 零额外 SRAM 暂存 + SWAR |
| `OMLX_M5_Q4_MOE9_BT_MAX_T=4` | `+0.70 ms/rnd` | `M=4..8` 下分桶调度重排反不如 `coloc_miv1` 连续核 |
| `SK=4 + CONCAT4_T128` | `+0.049 ms (T=1)` / `+0.283 ms (T=8)` | `SK=4` 规约 barrier 与 `128t` 驻留反慢 |
| 内联 `affine_nax _fwht64`、`MOE9_SWIGLU_V3`、`MLP_HC+Router` | `70 GPR` / 负收益或持平 | 跨过 `64 GPR` 断崖或增重寄存器压力，均物理删除 |
| 草稿 `W8A8`、`HEAD_SK` 扫描、`InFlightDFlashDraft` | `W8A8` 更慢 / 收益 `<0.6%` | `4.11 GOPS` 非算力受限；跨轮草稿流水线侵入调度复杂度高 |
| `M<=8` QSA Verify union 原型 (`pair`/`union_block`) | 慢于 `8-SG` 精确 `[8,256]` MMA `2.51×` | 额外 union 核与多 pass 在 128 MB 冷 SLC 吃掉收益 |
| QSA NAX `matmul2d BK=32` Prefill 强压 `KeepQ=false` (`123 -> 112 GPR`) | **慢 `+26.8 ms`**（Stage 8 实测） | Apple10 NAX `matmul2d` 依赖 `Q` 常驻寄存器；`117–123 GPR` (`2 TGs/core, 0 B spill`) 本就是最优甜点 |
| `Flash-Next` `moe9_down_v2_r2` (`1280 TGs`) & `qmv_narrow_r1` | `+0.094 ms` / `+0.021 ms` | `down_v2_r2` 把 10 路 `[10, 640]` TG SRAM 加载翻倍 |
| Dense 27B `q4_zram (BN=16)` 跑 `lm_head` (`N=248320`) | `+0.27 ms (B=1)` / `-8.3 agg (B=4)` | `BN=16` 使 TG 数与激活重读翻倍（vs `BN=32 oq_nax_q4`），已物理删除 |
| Dense 27B ZRAM 循环插 `simdgroup_barrier` 压 `63 GPR` & `bm32` 默认 | `+0.35/+2.54/+5.67 ms (M=8/16/24)` / `M=24 18.85 vs 18.49 ms` | 破坏内存级并行（MLP）与波驻留；改为并行 `uint2` (`72/78 GPR`) + `BM=16` 两遍 |
| Dense 48L `GDN_STATE_DTYPE=fp16` 默认化 & `8-SG r48` Split-KV | `chunk=512 PPL -4.10%` / `128–144 B spill` | 48L 长链 GDN 必保 `FP32` 默认；`8-SG` 改为零溢出 `r6/r16` + 顶层统一屏障 |
| Dense 27B 照搬 MoE `T>=0.50` 缩 `K=3/4/5` 剪枝 | `B=1: 122–150 vs 156.5`, `B=4: 119–135 vs 166.6` | Dense `M=2..8` Verify 仅 `+3.5%` 极平缓，**`B=1` & `B=4` 全程锁死 `K=7` 完胜** |

### 4 大高频工程暗坑（必防）
1. **`PositionCoupledV1` 与 `ExactNax` 默认开关双重门控陷阱（Stage 8 & FG-4 险坑）**：`miv/src/native_backend.cpp:2689-2693` 在默认 `position_coupled_v1` 契约下同时置位 `RowExactPortableV1` 与 `RowExactV1`，且 `ninfer-metal.toml` 默认 `prefill_attention_mode = "exact_nax"`。因此**切勿给 QSA/Sage2 注意力快速核加 `linear_policy != RowExactPortableV1`**，且**仅将近似 INT8 Sage2 锁在 `Sage2` 开关后，数学精确的 FP16/BF16 QSA NAX/MMA 快核在 `ExactNax` 下也必须放行**（保持 `used_sage2 == 0`），防止 `-18%~-24%` 开箱掉速。
2. **`--tag` 嵌入 prompt 诱发伪分流 & 随机 `uuid4` Nonce 高方差遮蔽**：Stage 2A `W4 AL=2.77` 假象出自客户端把草稿名写进 `--tag`；带随机 `uuid4` nonce 的小样本 `Conc B=1` / `W4` 受“散文 vs 代码”分流可达 `±15–20 tok/s` 波动（Stage 6B/5C 实证）——验证草稿/内核收益**必须用 OpenAI 同 `seed` 头对头，或 `>= 10` 样本中位数 + `phase_receipt` `sp_interval` & `AL`**。
3. **`pld_needs_verifier` / `ple_residency="auto"` / `top_k==0` 静默锁死单 CB 与异步 AR**：改默认开关前必用 `OMLX_M5_PHASE_TIMING=1` 检查 `ar_async_steps > 0` 与 `T=0.6` 请求 `fc_n == spec_rounds && sp_select < 10 us`；`max_concurrency > 2` 强制回落 `mmap` PLE 或 `top_k == 0` 异常都会静默关停单 CB 链。开启 `<tool_call>` 低温 Auto PLD 时须从 prefill/`<think>` 起持续建 n-gram 索引。
4. **`max_tokens=1` 延迟保存、`576U/768U` 桶悬崖与 `8K` Chunk `SIGBUS`**：`should_save_prefix()` 须覆盖 `max_new_tokens >= 1` post-TTFT 延迟保存并配同队列 `execute_batch_async` 拷贝 GDN/特征状态；协议封装可把名义 `512` 推到 `515..517` 跨入 `1024` 桶，须配 `576U/768U` 中间桶；放开 `chunk=8192` 前必排查全库硬编码 `std::array<U32, 4096>` 防 `SIGBUS`。
5. **3 档跨 `M` 累加顺序正常 1-ULP 差异**：`M=1` QMV、`M=2..8` Verify 与 `M>=9` 分桶存在 BF16 `<= 1 ULP` 正常差异，禁在 `PositionCoupledV1` 快路径下硬跑 `M=8 Spec == M=1 AR` 长文本 SHA 对拍（双跑同配置 SHA 一致即可，跨 `M` SHA 对拍走 `verify_parity_t1` / OpenAI 显式 `seed`）。

---

## 三、`Qwen3.8-Flash-Next` 实证收口总结（`H=2560, 48L = 36L GDN + 12L QSA, E=512, top_k=10, F=640, gqa=12, DFlash2 q=4096`）

以上通用法则在 `Qwen3.8-Flash-Next`（Stage 1–5C）中已全部完成实机闭环验证：
- **Prefill（`≤512: 3,536 tok/s`，`4K..128K: 6,102..5,963 tok/s`，`256K: 5,740 tok/s`）**：在 `ExactNax` 与 `Sage2` 下统一放行 `GQA-12 MMA16SG` 与 `G=4` 3-Tile Exact-Union QSA NAX，叠加 `BM=64 kloop16` / `compact32` / SWAR + `576U/768U` 桶 + 大 UMA `chunk=8192` + `inline_q4_scores` + `max_tokens=1` post-TTFT 延迟保存 + 同队列异步 GDN 拷贝（`W3 p50 TTFT = 277.9 ms`, `11/11 tools`）。
- **Decode & Speculative（`Conc B=1` 10 样本中位 `185.66` / 均值 `187.03 tok/s`；`Conc B=4 = 272.16 agg`；`W1 = 245.5–254.2`；`W2 = 171.2–172.4`；Passkey `9/9`；Peak UMA `141.63 GiB`；15 库 3,606 PSO `0 B spill`）**：Apple10 NAX `BM=8` 1-dispatch HC 巨核（`T=2..8`）、`r2_1pass`（`rows<=5`）、`incoai` `is_causal=false` `DFlash2-Q8` 核验、256 GiB `ple_residency="auto"` 放宽至 `B<=4` + `top_k==0` 打通单 CB 链，以及 `E=512` `T>=0.50` 甜点探针与 `1%` 非对称升级滞回。

---

## 四、`Dense 64L Hybrid（Qwen3.8-27B）`五阶段压榨配方与实证收口（`H=5120, F=17408, 48L GDN + 16L GQA=6 hd=256, V=248320`）

Dense 27B 与稀疏 MoE 在物理瓶颈、验证斜率与草稿尺度上截然不同（整网 `15.4 GB` 权重每次前向全读，`MLP` 占 62% 流量，`M=2..8` Verify 仅 `+3.5%`），`Qwen3.8-27B-MIVFP4e` 五阶段（`99d919f2 -> b550064b`, `:18090` 实测）总结如下通用配方：

1. **Stage 1 — 零内核调度解锁与上游对齐**：解锁 `Option A`（单 CB `Draft->Bridge->Verify->Select`）、`SymCold` 并发冷启动、`tdom_t1`、`512U/16384U` 分桶、异构 Packed Batch（`<=64`），并按上游 `z-lab/Qwen3.8-27B-DFlash2` 核验 **`"is_causal": false`** 自动挂载 `DFlash2-MIVFP4`（`B=4 Agg 133.4 -> 291.1 tok/s`）。
2. **Stage 2 — Dense ZRAM 并行 `uint2` 与 `FWHT-64` 单遍提升**：在 `zram_swiglu` / `zram_linear_core` 中用无阻塞并行 `uint2` 代替强压 `63 GPR` 的串行屏障（保 `72/78 GPR, 0 B spill` + `BM=16` 两遍），并将 `M>8` 或 `N>=4096` 的 `emit_fwht64_bf16` 提至外层走单遍 `zram_bm{16,32}`（消 `320–384×` 蝴蝶冗余与 `2×–3×` DRAM 重读，`whole_trunk M=16/24 -18.7%/-20.4%`，`verify 24.57 -> 21.36 ms`）。
3. **Stage 3 — 48L Dense GDN 80 核满载与 `hybrid_concat4 BM=16/32`**：对 `hv=48 < 80` 核放行 `t1_s8_p4`（`384` TGs vs `48` TGs）、泛化 1-dispatch `verify_t8_s{4,8}_mega`（精确门控 `Qwen4L2=false, SigmoidGate=false`）+ Packed 并发巨核，并新增 `hybrid_concat4 BM=16/32` 合并 `Q8`-protected `in_proj_{qkvz,ab}` / `attn_qkv`（`-33%`, `Pure AR 59.4 -> 60.1 tok/s`, `B=4 335.5 agg`）；经 `chunk=512` 实测证伪 `FP16`（`-4.10%` PPL）后锁定 `FP32` 默认。
4. **Stage 4 — `8-SG r6/r16` Exact Split-KV + `8K` Prefill 工作区 + Direct-Dest `W4A8 concat4`**：16L `GQA=6 hd=256` 切至零 `acc_hi` 搬运的 `8-SG r6/r16`（`114–121 GPR`, `4.3 KiB` SRAM, 顶层统一屏障），在默认 `ExactNax` + `PositionCoupledV1` 下全开放（`AR 61.20 / 27K 58.67`, `27K verify -18.2%`）；在 `>=192 GiB` UMA 开 `8192U` 工作区并用 Direct-Dest `w4a8_nax_hybrid_concat4`（`9,216 B <= 10 KiB`, 兼容 `mivfp4+q8` 与 `N=48` 尾，`GDN 192->48 / Attn 48->16 disp @ 166 TFLOPS`）推送 `ExactNax 8K = 2,833 tok/s`、`Sage2+MI 61K/106K = 2,868–2,876 / 2,824 tok/s (NIAH True)`。
5. **Stage 5 — 大隐层 Dense 双轨 `DFlash2-MIVFP4` 完胜定型 & 实测 `M` 曲线标定**：补齐 `DFlash2-MIVFP4` `5L-KV`（`allow_large_mivfp4=true`）+ Packed `B>=2` 双版 `5L-KV`（`5layer_offset`: **`35 GPR / 0 B SRAM / 0 B spill`**）+ 并行 `uint2` `swiglu64_fwht`（`sel_t <= 32`）并基于实测 `M=2..8` 曲线（仅 `+3.5%`）在 `SpecController` 锁定 `K=7`：
   - **终局双轨 Pareto（`DFlash2-MIVFP4` 全胜 `Q8` 锁定默认）**：**`MIVFP4` (`17.00 GiB` UMA)** `Pure AR 61.40 (27K 58.70)` / `W4 163.50–163.93` / `W1 170.97` / **`W2 Thinking ON 171.67–172.23`**（超 Splash `160.11`, `draft = 2.33 ms` vs `Q8 2.98 ms`, `sp_select = 0.54–0.60 us`） / **`Conc B=4 90.86 / 345.59 agg / 143.47 e2e`**（`6.1×` 竞品），全面优于 `Q8`（`17.81 GiB` UMA, `W4=160.78, W2=168.25, B4=335.90`）且再省 **`0.81 GiB` UMA**；全局 **`3,642` PSO `0 B` spill**、`14/14` CTest、`6/6` `0-bit` SHA、`chunk=512 PPL 1.907194 (cos=1.0)`。
