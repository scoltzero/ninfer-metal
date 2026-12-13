# `[仅 MoE / MoE-ONLY]` 稀疏 MoE + Hybrid GDN/QSA + DFlash2 实战压榨专册

> **[Scope: 仅 MoE / MoE-ONLY]** — 本文件收录稀疏 MoE（`num_experts > 1`，如 `Qwen4-35B-A3B`、`Qwen3.8-Flash-Next`、`DeepSeek`）的专家分桶、路由调度与历史实测经验。
> - 若目标模型为 **Dense 稠密模型（`num_experts <= 1`）**，**严禁把 MoE 的高熵线性缩 `K` 规则或专家分桶策略套用到平缓 Dense 验证上**，请转读 [dense_squeeze_playbook.md](./dense_squeeze_playbook.md)。
> - **跨架构共享澄清**：`16-Row 混合推测树 + 3..64-gram 在线 TreeSuffixAutomaton + Tree Option A` 属于 `[通用 / ALL]` 分子基础设施，**不再禁止 MoE 使用**——MoE 低熵单流（`W1`/`W4`/post-`</think>` 正文）同样可评测 12/16-Row 混合树；跨架构通用硬件铁律见 [apple10_m5ultra_laws.md](./apple10_m5ultra_laws.md)。

本文沉淀自 `Qwen4-35B-A3B`（`main`: `e48adbbf -> f09546bc`，80 核 Apple10 / 256 GiB UMA）完整 8 个 Stage 实战：每条经验均附真实函数/核名称、真机定量收益与直接面向 **`Qwen3.8-Flash-Next`（`H=2560, 48L = 36L GDN + 12L QSA, E=512, top_k=10, F=640, gqa=12, DFlash2 q=4096`）** 的移植核查点，既保跨模型通用性又避免空泛套话。

---

## 一、`[仅 MoE]` Apple10 MoE 专属铁律（原文迁移自铁律 12–13）

### 铁律 12：MoE 投机解码后端选型、`M` 交点与 `U(M)` 多流带宽天花板铁律
- **DFlash2 优先 + 原生 MTP 保底（小隐层 MoE 推 `Q8 W8A16` vs 大隐层 Dense `MIVFP4` 双轨 Pareto + 单 CB GPU 衔接）**：内置 1 层 `MTP`（自回归串行起草，`AL ≈ 2.0–2.5`）在 `A3B` 稀疏 MoE 上因单轮起草/验算串行开销，单流上限锁死在 `~260–313 tok/s`（`temp=0.6` 仅 `185–228 tok/s`），且额外占用大尺寸 BF16 MTP KV 工作区（`270K` 达 `~111 GiB`）。只要 `RadixArk / z-lab / Inco` 存在 `DFlash2DraftModel`（`block_size = 8`），优先启用 **`DFlash2` + 强制 `BF16` 草稿 KV**（`5 KiB/tok`；自动跳过内嵌 `MTP` 省 `15–50 GiB` UMA）。当有现成 **`DFlash2-Q8`（`oq_affine_q8_g64_bf16_v1`）** 时：先过与上游预期 `is_causal` 一致的同 seed `AL` 止损门；因小隐层 MoE 草稿本身仅 `~400–740 MiB`，强压 `MIVFP4` 仅省 `~120–220 MiB`（`~0.1–0.2 ms/轮`），带宽收益易被 4-bit `AL` 精度损失填平，故小隐层 MoE 默认推 **`DFlash2-Q8`**；且 `B=1 M=8` 低算力（`4.1 GOPS`）下 **`W8A16` 三件套融合**（`5L Context KV` `0xF0000100`、`5L Backbone QKV` `0xF0000200+L`、`q8_zram_swiglu_bm8_bns16_sk8` `60–61 GPR / 0 B spill` 省 `5× xsum`，dispatch 从 `116 -> 78`，UMA 再省 `~242 MiB`）即可吃满（仅当进入 `total_m >= 32` 的 `Packed B=4..8` 或大隐层多行草稿区间时，**`INT8×INT8 W8A8` 仍可作为冷 DRAM 实测可证伪选项**；自动晋级 Q8 时**按模型族核验上游预期 `is_causal` 布尔值**——如 SpecForge 验 `true`、incoai/z-lab 27B 验 `false`），并用 32 线程 `omlx_m5_draft_to_verify_handoff`（`17 GPR / 0 B spill / 0 B SRAM`）+ `replay_icb_batch` 把 `B=1` 稳态 `Draft -> Bridge -> Verify -> Select` 合入单 CB 消除 `~0.4–1.1 ms` 同步等待（**确保 `top_k == 0` 放行 `can_chain_spec`，且 256 GiB 主机 `ple_residency="auto"` 在 `B<=4` 85% 水位内保持常驻 PLE 防静默退回 `mmap` 关死单 CB 链与 async AR**）。**大隐层 Dense 特例（`H >= 4096`，如 `Qwen3.8-27B` 草稿 BF16 `3.59 GiB` / Q8 `2.07 GiB` / MIVFP4 `1.27 GiB`）**：当草稿权重自身占每轮带宽大头时，必须同步评估 **`DFlash2-MIVFP4`** 并打通 `5L-KV` + Packed `5layer_offset` + 并行 `uint2` `zram_swiglu64_fwht`，权重再减半省下 **`~806 MiB/轮`（`0.81 GiB` UMA，草稿 `2.33 vs 2.98 ms`）** 的收益全面压过微弱 `AL` 损失。
- **“路由专家 + 共享专家（`top_k + 1`）”三档解耦与零栅栏并排调度铁律**：
  - **`M = 1`（纯 AR 单 token，波数少与路由串行延迟敏感）**：不把 `top_k` 路由专家与 `1` 个必跑共享专家硬塞进同一个大核，拆为纯路由核 `routed_only_t1` + 独立 `shared_only`，并让 **`shared_only` 与 `router + sgate` 共读 `norm`、写互斥输出缓冲、零新增 `barrier` 并排并发派发**（`Qwen4-35B-A3B` 实测：`0` 新增栅栏 `338 -> 338`，40 层 MoE 隔离快 `-0.20 ms`，`T=1` 纯 GPU 提至 `193.3 tok/s`）。
  - **`M = 2..8`（小批 Verify）**：按 `rows == 1` vs `rows >= 2` 外科分流——在 `M = 2..8` 下不沿用逐行标量 `shared_only`，保持单次派发 `coloc_swiglu_v2_bt` 或切 `1×` 权重复用小矩阵核（挂 `linear_policy != RowExactPortableV1` 门控）。
  - **`M >= 9..64` 硬件/对齐门控分流**：切换至按专家分桶的 `moe_nax` + **`nax_down_scatter` 内联 `0-ULP` `route_scores` 缩放**。**严禁用 `num_experts <= 256` 宽泛不等式或把通用分桶加速点锁死在 `(num_experts == 256u && h == 2048u) ? 8u : 24u`**（会连累 `E=512`、`E=128` 等其他 MoE 在 `M=9..24` 全被挡在门外）；应按**硬件与对齐不变量**（如 `gpu_cores >= 64 && h >= 1024 && h % 64 == 0 && !RowExactPortableV1`）放行并避开 `E=16, h=128` 无瓦片单测 fixture，仅对具体几何差异调优阈值 `M*`。
- **Prefill 重尾 `E>=512` MoE `BM=64` 基线（异构分桶可证伪）+ 8K Chunk & `max_tokens=1` 延迟保存**：重尾大专家 MoE 在短预填**全局一刀切**换 `BM=16/32` 或 `BN=128` 会切碎热门专家、减半 `grid_x`，故当前基线保持 `BM=64`（`kloop16` / `compact32` / Biased-SWAR LUT + `576U/768U` 桶）；**但按分桶样本数动态异构派发（热门专家桶 `count > 32` 走 `BM=64`，长尾冷专家桶 `count <= 16/32` 走 `BM=16/32`）仍属可证伪优化方向**；大 UMA（`>=192 GiB`）无活跃 Decode 抢占时放开 `chunk=8192`（先全局审计 `std::array<U32, 4096>` 防 `SIGBUS`）；`should_save_prefix()` 覆盖 `max_new_tokens >= 1` + 同队列 `execute_batch_async` 拷贝 GDN/特征状态。
- **`256 / 512` 专家多流 `U(M)` 物理天花板 vs 单流树局部性**：`B=4..8` 条独立请求并行验算 `M=32..64` 时，唯一专家数按 $U(M) = E(1 - ((E-K)/E)^M)$ 急剧膨胀（如 `E=256, K=8` 达 `165–222 / 256`）。**但单流 `B=1` 混合推测树的兄弟节点共享前缀与语义局部性，$U(M_{\text{tree}}) \ll U(M_{\text{independent}})$，且 `M >= 9` 已切入专家分桶去重的 `moe_nax`**。
- **控制器延迟模型与单流动态 `K` / 混合树策略**：`AdaptiveSpecController` 消除 `verify_cost_multiplier` 在 `M=8 -> 9` 的 `routed_share` 阶跃悬崖，将 `auto_qwen4_ultra_bounded` 覆盖到 `B <= 8`；线性路径下在精确预编译 Verify ICB 桶 `{3,4,5,7}` 内按温度预热（跳过未编译 `K=6`）、`on_thinking_phase_exit()` 切出 `</think>` 反弹 `K=7`；**不再把 MoE `B=1` 永久锁死在 `K<=7` 线性路径**——低熵段（`W1`/`W4`/post-`</think>` 正文）同样可评测 12/16-Row 混合推测树 + 在线 `3..64`-gram `TreeSuffixAutomaton` + 无损 `Tree Option A`（并设 `selector_top_k >= sample_top_k`），仅在高熵 `<think>`（`T>=0.50`）按实测 `M` 斜率 vs `AL` 收窄树宽 `w=4..8` 或动态 `K ∈ {3,4,5}`。**Dense 模型因每 `BM=8` 瓦片只读 1 遍权重**，`B>=2` 守 `K=7`、`B=1` 走 16-Row 混合树。

> 完整 Dense 对比说明另见 [dense_squeeze_playbook.md](./dense_squeeze_playbook.md)。

### 铁律 13：Qwen4 四流 Hyper-Connection DFlash2 抽头与模型卡对齐铁律
- **强制先读出处再写代码**：接入任何主模型或 `DFlash2DraftModel` 前，**必须**先去上游出处读取模型卡 `README.md`、原始 `config.json` 及 `patches/` / `modeling_*.py` 核清语义定义（例如 `Qwen4-35B-A3B-Dflash2` 模型卡明确声明 `"5 causal GQA layers"` 且 `config.json` 写明 `"is_causal": true`），**严禁**在 Packer 里把 `is_causal` 强行覆写为 `False` 或在 Loader 放行校验后不传入 Kernel：
  - **SpecForge / SGLang PR `#55681` 路线（如 `Qwen4-35B-A3B`）**：`target_layer_ids` `[L_0, ...]` 必须在层 **`L_i + 1`** 的 `attn_hc_read`（post-PLE）之后立即采集 `norm`（若 `L_i + 1 == num_layers` 则在 `final_hc_read` 之后采集），严禁在中间层调 `final_norm/final_hc`。
  - **`incoai/Qwen3.8-Flash-Next-DFlash2` 路线（见其 `patches/qwen38-dflash2-capture.patch`）**：草稿训练自完成层 `[5, 15, 25, 35, 45]` 的 **4-stream HC 输出均值** `hidden_states.unflatten(-1, (4, 2560)).mean(dim=-2)`（`12800` 维，用 0-SRAM `qwen4_capture_hc_stream_mean` 捕获，同样禁调 5 次 `final_hc_read`），且允许 `query_heads * head_dim > hidden_size`（`32 * 128 = 4096 > 2560`）。
- 启用 `SpeculativeBackend::dflash2` 时务必跳过加载内嵌 `ModelComponent::mtp` 与共享 MTP KV 页（`Flash-Next` 实测立省 `15.72 GiB` UMA：`140.68 -> 124.96 GiB`）。

---

## 二、`[仅 MoE]` Stage 1–8 MoE / GDN / QSA / HC / DFlash2 压榨配方（含实证数字与精确条件）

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
- **Q8 草稿融合与晋级（低算力 `B=1 M=8` 走 `W8A16`；`total_m >= 32` 可证伪 `W8A8`）**：
  - `B=1 M=8` 小隐层草稿仅 `4.11 GOPS`（带宽+dispatch 受限），默认走 **`W8A16` 三件套融合**（仅当 `Packed B=4..8` `total_m >= 32` 或大隐层多行草稿进入算力区时，**`INT8×INT8 W8A8` 仍为可证伪优化**）。
  - **Stage 6A 止损门**：先按上游模型卡声明的 `is_causal`（SpecForge 为 `true`，incoai 为 `false`）跑 PyTorch 验证与同 seed ABAB 验 `AL` 损失 `<= 1.5%`。
  - **Stage 6B `W8A16` 融合（`93->73` backbone / `116->78` fused disp）**：`5L Context KV` 拼接（`concat_id = 0xF0000100`, 必须守 **`capacity * 5 <= ctx_buf_rows`** 防越界）、`5L Backbone QKV` 拼接（`0xF0000200+L`, 单流 + Packed `B>=2`）、`omlx_m5_affine_nax_q8_zram_swiglu_bm8_bns16_sk{1,2,4,8}`（`simd_shuffle_xor` 内联 `xsum` 省 5 次 dispatch，`60..61 GPR / 0 B spill`，strict `is_slice` 拦截，真机锁定 `SK=8`）。务必在 `SpecControllerConfig` 设独立 `draft_is_q8` 先验（`1.44 ms` vs BF16 `1.74 ms`）防破坏既有 BF16 单测。
  - **Stage 6C 晋级与单 CB 链（`-0.22..-0.30 ms/rnd`, `18/18` `0-bit` SHA）**：C++ 自动选 Q8 时必须用 `nlohmann::json` 按模型族核验 `config.json` 预期 `is_causal` 布尔值（否则平滑回退 BF16）；在 `B=1` 稳态用 `replay_icb_batch` + 32 线程 `omlx_m5_draft_to_verify_handoff`（`17 GPR / 0 B spill / 0 B SRAM`, 对齐 `selector_top_k >= sample_top_k` 如 `top_k=20` 配 `24` -> `max_proposal_k=32`）把 `Draft -> Bridge -> Verify -> Select` 合进单 CB（放行 `top_k == 0` CPU fallback 并确保 `ple_residency="auto"` 在 `B<=4` 内保常驻 PLE）。

### 6. `B=1` 动态深度 `K` + 三档动态相变温度 + `<tool_call>` 无损 Auto PLD（Stage 5 WI3 & Stage 7）
- **`B=1` 动态 `K`（专治 `W2 16K T=0.6` `+38.6 tok/s`）**：绝不硬锁 `K=7`，仅在精确预编译 Verify ICB 桶 `{3,4,5,7}` 内寻优（**跳过不在桶里的 `K=6`**）；`T>=0.50` 从 `K=4..5` 暖启动、`T<=0.25` 守 `K=7`，配非对称滞回（陡峭 `E>=512` MoE 用 **`1%` 升级滞回** vs `3%/8%` 降级滞回，且高熵 `T>=0.50` 改用 `K=5` 36 轮甜点探针避开 `K=7 (M=8)` 负收益悬崖）及 `on_thinking_phase_exit()` 切出 `</think>` 立刻反弹 `K=7`。
- **3 档动态相变温度（`0.65 / 0.4 / 0.2`）与 `<tool_call>` 无损 Auto PLD**：仅在客户端未传 `temperature` 时启用；进入 `<tool_call>` 且 `temp <= 0.25F` 放开无损 Auto PLD（**绝不降为 `T=0`**）；`should_index_prompt_lookup()` 须从 prefill/`<think>` 起持续建索引；相变跨步安全回滚在途 `in_flight_ar_`。

---

## 三、`[仅 MoE]` 历史负收益记录与可证伪边界（标注测试前提 · 严禁绝对化）

> **边界原则**：下表仅淘汰在**当时特定实现和约束下**败出的原版方案；凡标注**“可证伪边界”**者，在条件变化后均可由 15 秒冷 DRAM 微探针重新证伪，严禁当成永久禁区。

| 历史实验方案 | 当时实测结果 | 根因与**可证伪边界（何时可重开）** |
|---|---|---|
| `OMLX_M5_ENABLE_MOE_DEDUP=1` / `M<=8` 多 pass 位图去重 | `+1.37 ms/rnd` (`E=256`) / `+2.31..+5.56 ms` (`E=512`) | `M<=8` 下额外多 pass 位图扫描与同步税超省下的带宽；**可证伪边界**：当工作集超出 `128 MB` SLC 或在 **`M=12..16` 混合树**下做零 dispatch warp/tile 级共轭去重时可重测。 |
| 重尾 `E=512` `W4A8 MoE` **全局一刀切** `BM=16/32` & `BN=128` | `T=256..4096` 全局慢于 `BM=64` | 全局缩小 `BM` 切碎热门专家重读 `2–4×`、`BN=128` 减半 `grid_x`；**可证伪边界**：**按分桶样本数动态异构派发**（热门桶 `count > 32` 走 `BM=64` + 冷尾桶 `count <= 16/32` 走 `BM=16/32` 独立网格，消除 `50%–85%` 填零浪费）未曾实测，仍可突破 Prefill 上限！ |
| `OMLX_M5_Q4_MOE9_BT_MAX_T=4` | `+0.70 ms/rnd` | 当时 `M=4..8` 分桶调度重排不如 `coloc_miv1` 连续核 |
| `SK=4 + CONCAT4_T128` | `+0.049 ms (T=1)` / `+0.283 ms (T=8)` | `SK=4` 规约 barrier 与 `128t` 驻留反慢 |
| 内联 `affine_nax _fwht64`、`MOE9_SWIGLU_V3`、`MLP_HC+Router` | 负收益或持平 | 因寄存器/指令压力失衡淘汰（物理删除，避免死代码） |
| 草稿 `W8A8`（`B=1 M=8`）、`HEAD_SK` 扫描、`InFlightDFlashDraft`（`35B-A3B` Stage 2B） | `W8A8` 更慢 / 收益 `<0.6%` | `B=1 M=8` `4.11 GOPS` 非算力受限；`InFlightDFlashDraft` 仅在早期 `1.2 ms` 小草稿（`ar_pipe` 未通前）测过 1 次——**可证伪边界**：在 `>= 2.0 ms` 大草稿、`Packed B=4..8 (total_m >= 32)` `W8A8`、重叠 commit/主机准备或利用闲置 Dual-ANE 做非主干辅助卸载时均可重测。 |
| `M<=8` QSA Verify **双 dispatch** union 原型 (`pair`/`union_block`) | `16K, M<=8` 慢于 `8-SG` 精确 MMA `2.51×` | 额外 union dispatch 在 128 MB 冷 SLC 吃掉收益；**可证伪边界**：在 **`64K–256K` 极长上下文或 `M=16` 推测树**（16 节点同源前缀 Top-K 块重合度 `>90%`）下做核内共享 KV 反量化仍可证伪。 |
| QSA NAX `matmul2d BK=32` Prefill 强压 `KeepQ=false` (`123 -> 112 GPR`) | **慢 `+26.8 ms`**（Stage 8 实测） | 说明驻留瓦片与 MLP 收益远胜教条降 GPR；以冷 DRAM 实测为准。 |
| `Flash-Next` `moe9_down_v2_r2` (`1,280 TGs`) & `qmv_narrow_r1` | `+0.094 ms` / `+0.021 ms` | `down_v2_r2` 把 10 路 `[10, 640]` TG SRAM 加载翻倍；说明增加 TG 数并非必赢，一切以 `m5rt_runner` 实测为准。 |

---

## 四、`[仅 MoE]` MoE 专属踩坑与排雷实战录（原文归类）

| 踩坑现象 | 根因定位 | 根治方案与防复发守则 |
|---|---|---|
| **`Flash-Next MIVFP4e-P3` 全部 96 层 HC 静默掉出融合快核，且 `B=2` Verify 每步多 192 次 dispatch** | ① 96 层 4 行 `block_inject_weight` 为 `oq_rowsplit_k128_v1`，被 `pure_miv_fwht`（要求 `is_hc_nax_v2`）与 `.metal` 硬编码 `inj_nax_v2=true` 全部拒之门外；② `hc_all_*_bt_t512` `MAX_ROWS=6` 盖不住 `B=2` Verify (`total_m=7..8`)；③ Encoder 单边 `< 18.0 dB` Q8 回退可产生混合 `(Q8, MIVFP4)` 破核 | ① Host 放行 `q8_eligible(*injection)`、`.metal` 从 `(p.flags & 2u)` 读 `inj_nax_v2`；② `hc_all_*_bt_t512` 扩至 `MAX_ROWS=8`（`TG SRAM <= 10,240 B`，`B=2` 并发从 `135.8 -> 194.8 tok/s`）；③ Encoder 将同层 HC `(down, up)` 绑定为成对回退单元并加落盘前快核契约自检。 |
| **`Flash-Next` 接入 `incoai/Qwen3.8-Flash-Next-DFlash2` 报错或捕获错位** | ① `dflash2_program.cpp` 拒绝 `query_heads(32) * head_dim(128) = 4096 > hidden_size(2560)`；② 旧代码对 `[5,15,25,35,45]` 错跑 5 次 `final_hc_read`，而 `incoai` 官方训练采集的是 4-stream HC 输出均值 | 查验上游 `patches/`：放开 `q_heads * head_dim > hidden_size`、新增 0-SRAM `qwen4_capture_hc_stream_mean` 采集 4-stream 均值（`12800` 维）、启用 `dflash2` 自动跳过内嵌 MTP（省 `15.72 GiB` UMA，代码单流飙至 `217–249 tok/s`）。 |
| **重尾 `E>=512` MoE `BM=16/32` 反慢、`512` 越桶、`8K` chunk `SIGBUS` 及 `max_tokens=1` TTFT 税** | ① 缩小 `BM` 把热门专家切碎重读 `2–4×`、`BN=128` 减半 `grid_x`；② 协议封装致 `actual_in=515..517` 落入 `cap=1024`；③ `chunk=8192` 触发 `std::array<U32,4096>` 栈溢出；④ `max_new_tokens==1` 首字前同步拷 `~113 MiB` GDN 状态 | ① 短预填保持 `BM=64` 注入 `kloop16`/`compact32`/Biased-SWAR + `576U/768U` 中间桶；② 放开 `chunk=8192` 前全库清理固定 `4096` 数组改为 `upload_position_ramps()`；③ `should_save_prefix()` 放开 `max_new_tokens >= 1` post-TTFT + 同队列 `execute_batch_async` 拷贝。 |
| **陡峭 `E>=512` MoE `Auto` 反慢于固定 `K=3/5`，或随机 Nonce 单次测速误导决策** | ① `T>=0.50` 下 `K=7 (M=8)` 相比 `K=5` 出现 `-17 tok/s` 悬崖，每 24 轮 `K=7` 探针 + 对称 3% 升级滞回拖累均值；② 随机 `uuid4` nonce 诱发“散文 vs 代码”分流令单流 `±15–20 tok/s` 波动 | ① 高温高熵段将探针锚定甜点桶（如 `K=5`、36 轮间隔）并将升级滞回降至 `1%`；② 单流解码评测看 **`>= 10` 样本中位数 + `phase_receipt` `sp_interval` & `AL`**。 |
| **`Flash-Next` 80 核 `T=1` 新增 `moe9_down_v2_r2` 与 `qmv_narrow_r1` 反呈负收益** | `down_v2_r2`（`1,280 TGs`）把 10 个激活专家中间激活 `[10, 640]` 的 TG SRAM 加载量翻倍，反而比 GPR 减压版 `down_v2_r4`（`640 TGs`, `68 GPR`）慢 `+0.094 ms/tok` | 坚持 `stop-that-shit` 与 M5 Ultra 实测裁决：保留正收益的 `qmv_wide_r2` + `concat4_q8_r4_t1` + GPR 减压 `down_v2_r4`（纯 GPU `T=1 AR` `8.051 ms/tok = 124.2 tok/s`），默认关闭负收益开关。 |
| **`chunk=512 W4A8` 预填在 QSA `index_qk_proj` 与无缓存首 1024 token 留有漏口** | 12 层 `index_qk_proj` 落回 BF16 重复量化；未开前缀缓存时首 1024 token 仍被强拆为 `512` 切片 | `qsa_index_proj` 零重算复用 `attn_hc_read` 的 `a8` 量化结果，加固 48L MoE `use_w4a8_down=true` 与 `prefix_cache.enabled()` 护栏，`128K` 冷预填达 `4,463 tok/s` 且 3-hop Passkey `3/3` + `0 B` 在线 KVMem 盘写。 |
| **`B=4` DFlash2 抛 `std::out_of_range`（`total_m=32 > 24`）或掉出快速 HC 核** | `packed_batch` 的 `M=24` 旧上限散落在 4 处，漏改任一处即爆越界或静默退化 | 提至 `M<=64` 必须**四点同步改齐**：① `qwen_forward.cpp` `run_packed_batch_impl` (`total_m > 64U`)；② `qwen4_forward_ops.h` `ensure_hc_normed_fwht_buf` (`64ULL`) 与 `hc_read` `fused_hc` (`t <= 64 && !use_w4a8`，放行 MIVFP4 8 行分块 `bt`)；③ `moe_nax.h`/`qwen_forward.cpp` 融合路由上限 `64`（`done_buf[0..63]=256B` 严格小于偏移 `256B` 的 `dedup_arrived`）；④ `native_backend.cpp` `max_batch_verify_tokens = (gpu_cores >= 64U) ? 64U : 48U`。 |
| **DFlash2 `AL=1.0`（全拒，草稿完全失效）** | 早期把特征抽头错接在层尾 4-stream HC 输出，与 SpecForge 训练分布错位；且 SpecForge 导出 `config.json` 携带 `is_causal: true` | ① 严格对齐 SGLang PR `#55681`：在 `layer_id == target_layer_id + 1` 的 post-PLE `attn_hc_read` 后无侵入抽头 `norm`（`target+1 == num_layers` 走 `final_hc_read` 后）；② 在 `packer/m5_artifact.py`、`encoder/m5_mivfp4_quantize.py`、`miv/src/dflash2_program.cpp` 兼容 SpecForge `is_causal: true`（同步检查 `tools/m5_artifact.py` 零漂移）。 |
| **`T>=25` Prefill 乱码 / PPL 崩坏，但 `T=1` 正常** | `Qwen4-35B-A3B` 与 `Qwen3.5` 撞形（同为 `E=256, K=8`），无架构门控误进 `fuse_router_nax` 跳过 `qwen4_router` | `qwen_forward.cpp` 所有代际特化分支强制加 `!config.is_qwen4_exp` 显式门控并标 `// [MODEL:<ModelName>]`；Stage 1 必跑 `T=1 vs T=64` 5 秒真题对拍。 |
| **`omlx_m5_qwen4_concurrency` 连环四坑与点锁死清理** | ① 早期 `q4_moe9_bt_max_rows` 误用 `num_experts <= 256u` 命中 `E=16, h=128` 单测 fixture，后改写死 `(E==256 && h==2048)` 反而挡住其他 MoE `M=9..24`；② 单测 `make_options(use_mtp=false)` 未显式写 `enable_mtp="off"`；③ `make_request` 设了 `seed` 却未置 `auto_generated_seed=true`；④ Dynamic YaRN 误判 `active` 为 `scaling_applied` | ① 用硬件与对齐不变量（`gpu_cores >= 64 && h >= 1024 && h % 64 == 0 && !RowExactPortableV1`）替代单模型点相等门控；② `path_overrides["enable_mtp"] = "off"`；③ `auto_generated_seed = true`；④ YaRN 校验 `!scaling_applied && tier_index == 0U`。 |
| **`B=4` DFlash2 自动模式被门控到 `K=0`** | `spec_controller.h` 在 `M=8->9` 存在 `routed_share` `0.22 -> 0.30` 阶跃悬崖，且 `auto_qwen4_ultra_bounded` 仅覆盖 `B<=2` | 消除 `routed_share` 悬崖（`h<=2048` 全程平滑 `0.22`），将 `auto_qwen4_ultra_bounded` 扩至 `B<=4`，`B>=5` 允许 `K<=3` 暖启动测真实存活率。 |
| **`Qwen4-35B-A3B` DFlash2 语义静默错配（`is_causal: true` 被强写成 `false` 双向注意力）** | 上游模型卡 `README.md` 写明 *"5 causal GQA layers"* 且源 `config.json` 为 `"is_causal": true`，但 `packer/m5_artifact.py:6426` 强写 `False`、`dflash2_program.cpp` 只检不存、`dflash_forward.metal` 跑双向，导致 Round 8 logits 余弦跌至 `0.9795` 且 slot 7 翻盘 | 严格遵守**铁律 8 / 13**：接入前先读出处模型卡与源 `config.json`，未实现的语义字段 Packer/Loader 必须 Fail-Fast 拒绝且禁止篡改；Loader 与 Metal Kernel 完整透传并执行 `is_causal`（`k_pos <= ctx + t`）。 |
| **`Qwen4-35B-A3B` `M=8->12` 悬崖 & `PositionCoupledV1` 锁死 `M=9..24`** | ① `hw_counter_probe`: `M=8`（`9.525 ms, 513 disp / 390 bar`）跨至 `M=12` 暴涨 `+4.343 ms` 到 `13.868 ms`（`636 disp / 593 bar, MoE 5.49->8.64 ms, Attn 3.76->4.94 ms`）；② 默认 `PositionCoupledV1` 始终置位 `RowExactPortableV1`，`q4_bt_max` 旧判定将 `M=9..24` 锁死在慢路径；③ 未解 `M>8` 悬崖前 `Tree-12/16` 与通用 `W2`（`4/6` 题 word 4-gram `<1%`）SAM/PLD 皆负收益 | ① 守住已证伪边界：`M>8` 未完全对齐前 `Tree-12/16` NO-GO，通用 `W2` 禁强推 SAM/PLD；② **WI9.1a KEEP**（`OMLX_M5_DISABLE_Q4_S9_SPEC_POLICY=1`）：`T<=0.25` 设 `Downsize=0.16 / Upgrade=0.01 / HoldPos0=0.62 / Probe=12`、`T>=0.50` 先验 `0.65`、`B=4 && ctx>=4096` 限高 `K<=3/4`（保 `ctx=512` 维持 `K=7`），实测 `W1 +16.3`（`350.5`）、`W2 ans 305.18`、`B=4 8K` `108.69`（`575.0 steady`）；③ **WI9.3b KEEP**（`OMLX_M5_DISABLE_Q4_S9_VERIFY_M16PLUS=1`）：将 `E=256,h=2048` `q4_bt_max` 放宽至 `!compiling_verify_exact_t1_` 解锁 `M=9..24` 分桶 `moe_nax`，实测 `hw M=16 16.06->15.15 ms`、`M=20 18.82->17.06 ms`、`B=4 pt0 agg 519.21`（`conc_extra` **`125.90 / 672.26 steady / 307.88 e2e`**）。 |
| **`Qwen4-35B-A3B` `DFlash2 GQA=8` 并批串行、`10 MiB` SLC 上界与 `Q8 vs BF16` 权衡** | ① `dflash_forward.cpp` packed `B>=2` 原仅认 `gqa==4`，致 `gqa=8` 退化逐槽串行（`sp_draft_gpu` 翻倍至 `2.51–2.69 ms`）；② `B=1` `5L w=2048 KV` 合计仅 `10 MiB` 驻留 SLC，限制纯 KV 带宽复用的上限；③ 叠前虽一度显现 `W1 BF16 > Q8`，须在开启 `B=1` NAX Split-KV 后全套件重测裁决 | ① **WI9.2a KEEP**（`OMLX_M5_DISABLE_Q4_S9_DFLASH_GQA8_PB=1`）：`compile_packed_batch` 对 `gqa>=2` 统一启用并行 `omlx_m5_draft_attention_gqa_split`，`B=4 pt0` **`132.19 / 498.38 agg`**（`conc_extra 120.50 / 649.26 steady`，`B=8 62.72`）；② **WI9.2b KEEP（维持 `DFlash2-Q8` 默认）**：`omlx_m5_draft_attention_gqa8_t8_nax_split`（`splits=32`, 4× KV 复用, `0 B spill`, `8,192 B TG`, `OMLX_M5_DISABLE_Q4_S9_DFLASH_B1=1`）使 `PT=1 K=7` 降 `-0.115 ms/round`、`Conc B=1 342.09`、`B4 pt0 135.62`；叠加后 `BF16` 仅略赢 `W1`（`337.9 vs 330.9`）与 `conc_extra B=4`，在 `W2`/`W4`/`B1`（`-45`）/`B8`（`-61.5 agg`）均劣于 `Q8`，故保留 `Q8` 默认。 |
| **`Qwen4-35B-A3B` `M<=8` MoE9 原子开销与 48/81 混合量化 HC 标量瓶颈** | ① `M<=8` 原用原子 SwiGLU+FWHT 核及固定 `r4` 下投影；② 81 个 `<2048,256>` HC 模块含 33 个纯 `MIVFP4+FWHT64` 与 48 个 `mixed`（`MIVFP4+FWHT64` down + `Q8 oq_nax_lane_g64_v2` no-FWHT up），`T=2..8` 全部走标量 `bt_t512`（`97x` `T=4` `2.42–2.52 ms`、`T=8` `3.12–3.19 ms`） | ① **WI9.3a-MoE KEEP**（`OMLX_M5_DISABLE_Q4_S9_VERIFY_M8=1`）：`moe_nax.metal` 移植零原子 `t256_mlp2_k8_bt` 与 `r2_mlp2_s4_bt`（`rows<=5` 走 `r2`, `rows>=6` 走 `r4`），冷探针 `M=5 8.185->8.098 ms`、`M=8 9.498->9.415 ms`（`moe_sublayer 5.764->5.643 ms`），`c5/c8 PPL 0.0 diff`；② **WI9.3a-HC KEEP**（`OMLX_M5_DISABLE_Q4_S9_HC_NAX_BM8=1`）：`affine_nax.metal` 补齐 `H=2048, R=256, T=2..8` Apple10 NAX `BM=8` 1-dispatch HC 巨核 4 变体（覆盖纯与混合及 `tap`，`64 TGs` 严格对齐 `64` blks 防 `hc_nax_grid_barrier` 空转，`affine_zram_q8_unpack4` 不重复 `-1024*sc`，`68..70 GPR, 7,168 B TG, 0 B spill`），冷探针 **`M=8 9.420->8.750 ms (-0.670 ms)`**、`M=5 -0.279 ms`、`M=4 -0.211 ms`，`PT=1 W1 sp_verify -0.753 ms / sp_interval -0.761 ms`（`W1 367.16, W4 447.14, B=4 140.28`）。 |
| **`Qwen4-35B-A3B` `64K` Prefill 输出投影低算力利用率（实测瓶颈）** | `64K` `Sage2` 下 `linear_gdn_out`（`57.9 TFLOPS`）与 `linear_attn_o`（`48.5 TFLOPS`）实测利用率仅及 `linear_gdn_qkvz_ab`（`160.8 TFLOPS`）约 1/3 | 已锁定为 Stage 9 `64K` Prefill 实测主要瓶颈（`WI9.5b` 待验证后再补结论与归因）。 |

---

## 三、`Qwen3.8-Flash-Next` 实证收口总结（`H=2560, 48L = 36L GDN + 12L QSA, E=512, top_k=10, F=640, gqa=12, DFlash2 q=4096`）

以上通用法则在 `Qwen3.8-Flash-Next`（Stage 1–5C）中已全部完成实机闭环验证：
- **Prefill（`≤512: 3,536 tok/s`，`4K..128K: 6,102..5,963 tok/s`，`256K: 5,740 tok/s`）**：在 `ExactNax` 与 `Sage2` 下统一放行 `GQA-12 MMA16SG` 与 `G=4` 3-Tile Exact-Union QSA NAX，叠加 `BM=64 kloop16` / `compact32` / SWAR + `576U/768U` 桶 + 大 UMA `chunk=8192` + `inline_q4_scores` + `max_tokens=1` post-TTFT 延迟保存 + 同队列异步 GDN 拷贝（`W3 p50 TTFT = 277.9 ms`, `11/11 tools`）。
- **Decode & Speculative（`Conc B=1` 10 样本中位 `185.66` / 均值 `187.03 tok/s`；`Conc B=4 = 272.16 agg`；`W1 = 245.5–254.2`；`W2 = 171.2–172.4`；Passkey `9/9`；Peak UMA `141.63 GiB`；15 库 3,606 PSO `0 B spill`）**：Apple10 NAX `BM=8` 1-dispatch HC 巨核（`T=2..8`）、`r2_1pass`（`rows<=5`）、`incoai` `is_causal=false` `DFlash2-Q8` 核验、256 GiB `ple_residency="auto"` 放宽至 `B<=4` + `top_k==0` 打通单 CB 链，以及 `E=512` `T>=0.50` 甜点探针与 `1%` 非对称升级滞回。
