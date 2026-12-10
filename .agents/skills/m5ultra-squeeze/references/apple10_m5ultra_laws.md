# Apple10 / M5 Ultra 实测物理铁律与工程速查

本参考沉淀自 Apple M5 Ultra（36 核 CPU + 80 核 Apple10 GPU + NAX、实测 `1,100 GB/s` 统一内存带宽、Dual-ANE、256 GiB UMA）真实硅上压测结论，所有 Stage 1–5 的算子设计、精度定位、环境隔离与去留裁决均须严格服从以下 17 条铁律。

---

## 一、17 条实测不可违背铁律

### 铁律 1：M4 速度 ≠ M5 Ultra 速度
- 本地 10 核单 Die M4 **仅用于** `0-ULP` 数值校验、编译器 `spill_bytes == 0 B` 检查与定向 `MTL_SHADER_VALIDATION=1`。
- **严禁**依据 M4 测速做内核去留裁决；生产调度必须按硬件与形状显式分流（`gpu_cores >= 64` 区分 M5 Ultra 双 Die 高并行路径，`rows == 1` 与 `rows >= 2` 区分纯 AR 访存核与 Verify/NAX 矩阵核）。

### 铁律 2：2-Die UltraFusion 跨 Die Barrier 税（`~8.5 us`）
- M5 Ultra 为双 Die UltraFusion 互连，单次跨 Die ICB barrier 固定开销约 **`8.5 us`**。
- 对于小矩阵/多步串联算子，宁可将前后阶段融合进 **单 dispatch + 轻量 `acq_rel` 自旋/片上归约**，远胜拆成多个小 dispatch 反复支付跨 Die 同步税。

### 铁律 3：80 核 Wave 驻留红线（Wave Starvation 与“dispatch 少 ≠ 并行少”）
- 80 核 GPU 上单个核驻留 **`< 16 SGs/core`** 或网格产生尴尬尾波（例如 **`110` 个 Threadgroup** 导致第 1 波满载 80 核、第 2 波仅 30 核运行、**`62.5%` 核空转**）会直接腰斩实测带宽利用率。
- **80 核双 Die GPU 上，dispatch 少 ≠ 并行少**：把有前后依赖的碎算子融成更少的大 dispatch，同时兑现三项物理收益：① 中间激活直接留在片上寄存器/SRAM，省掉全局内存写回再读；② 一次性铺满 80 核（`>= 16 SGs/core`），消除小核 Wave Starvation（如 33-TG router 致 47 核空转）；③ 同步砍掉双 Die UltraFusion 跨 Die barrier 同步税（`Qwen4-35B-A3B` 40L MoE `xctrace` 实证：每层拆 4–5 dispatch 仅 `270 GB/s` / `2.49 ms`，融成 3 dispatch 可达 `640 GB/s` / `1.088 ms`）。
- 对 **3B 级窄矩阵小模型** 或单层 MoE 路由专家矩阵，必须把切分粒度对齐 `80` 的整数倍（或用 split-K 填满 80 核），防止核吃不满与 barrier 占比爆炸。

### 铁律 4：AGX 解码与 Shuffle 铁律
- 4-bit / MIVFP4 查表解码：在 `threadgroup` 中预建 **`threadgroup half2 lut2[256]`**（一次查 2 个 4-bit 码）比动态 `simd_shuffle` LUT16 **快 `2.84x`**。
- SIMD 归约与重排：常量掩码 **`simd_shuffle_xor`** 比动态 lane 索引的 `simd_shuffle` **快 `2.55x`**。

### 铁律 5：AGX `8-GPR` 硬件分档台阶（`<= 56 GPR` 甜点 vs `64 GPR` 悬崖）与 `128 B` 去伪共享
- **`> 64 GPR` 断崖与 `8-GPR` 硬件分块真相**：Apple10 AGX 按 **8 个 GPR 为一档**分配寄存器（`<= 48`、`<= 56`、`<= 64`、`<= 72`……）。超过 **`64 GPR`** 会跌落大悬崖（性能暴跌 **`> 2x`**），因此 `<= 62 GPR`（且远端实测 **`spill_bytes == 0 B`**）只是防崩**最低底线**，绝非终点——**`57–64 GPR`（含 `58–62 GPR`）全部落在同一档硬件驻留桶内**！
- **头号热核优先压进 `<= 56 GPR`，严禁盲目展开跨档（注意 NAX `matmul2d` 与 ZRAM 并行例外）**：对占时长的主力 `T=1` / `M<=8` 带宽热核（如 MoE `SwiGLU`/`down`、HC 融合投影、主 QMV），压到 `58–62 GPR` 绝不可提前收工，必须通过剥离无关分支/冗余 buffer、收敛变量生命周期继续压进 **`<= 56 GPR`** 才会真正跨上下一档硬件驻留台阶（`Qwen4-35B-A3B` 40 层 `coloc_swiglu_v2_bt` 实测：压至 `<= 56 GPR` 单 token `T=1` 直接快 **`-0.119 ms/tok`**；而停在 `58–59 GPR` + `#pragma unroll` 不仅吃不到这档驻留红利，还会增加指令压力并拖慢 `T=8`）。**严禁**让循环展开把 `<= 56 GPR` 的内核顶回 `57–64 GPR`。**两类实测例外**：① Apple10 `NAX matmul2d BK=32` 的长上下文 Prefill 注意力热核（如 `sage2_fp16_affine4` `122 GPR`、`g4_nax_affine4_planar_hd256` `123 GPR / 14,624 B SRAM`、`g4_nax_bf16_hd256` `117 GPR`）依赖将 `Q` 瓦片常驻寄存器以维持 `2 TGs/core = 16 SGs/core` 与 **`0 B spill`**，强行切 `KeepQ=false` 虽能把寄存器压到 `112 GPR` 却会实测暴慢 **`+26.8 ms`**（Stage 8 实测证伪）；② **Dense ZRAM 核禁止以插 `simdgroup_barrier` + `unroll(disable)` 换取 `63 GPR`**——会彻底杀死内存级并行（MLP，27B Stage 2 实测 `M=8/16/24` 反慢 `+0.35/+2.54/+5.67 ms`），应保留无阻塞并行 `uint2` 访存（`72–78 GPR / 0 B spill`），且高驻留 **`78-GPR BM=16` 两遍** 胜过 `126-GPR BM=32` 单遍（`M=24: 18.49 vs 18.85 ms`）。
- 跨核原子累加、路由位图与状态计数器缓冲必须按 **`128 B` cache-line** 对齐填充，彻底消除双 Die / 多核伪共享。

### 铁律 6：L1 常驻小向量别乱搬 TG SRAM
- `5 KiB` 级别（如单 token `hidden_size = 2048..5120` 的 `bf16`/`fp16` 输入向量）已自然常驻每核 L1D Cache。
- 强行协作搬运到 `threadgroup tg_x` 并在主循环内插入 `threadgroup_barrier`，只会打断内存访存与算术重叠，产生负优化。

### 铁律 7：GDN 递推状态禁 `BF16`
- 线性注意力（Gated DeltaNet / GDN）递推状态 `S` 严禁存成 `BF16`：7-bit 尾数在 `decay > 0.996` 时发生增量吞没与状态停滞，长上下文直接崩坏。
- 仅允许 `FP32` 或 **`IEEE FP16` 存储 + `FP32` 累加**，且启用 `FP16` 档位前**必须**通过 `chunk=512` PPL（`<0.05%` 门禁）+ 32K+ 深层 Passkey Needle——在 `Qwen3.8-27B` 48L Dense GDN 上，开启 `OMLX_M5_GDN_STATE_DTYPE=fp16` 实测 `chunk=512 PPL` 偏移 **`-4.10%`**（`1.829 vs 1.907, cos=0.954, KL=0.210`），故 Dense GDN **默认锁定 `FP32`**。

### 铁律 8：Encoder / Packer 一次性转码铁律
- **强制溯源核对模型卡与上游出处（严禁静默篡改语义字段）**：接入任何新主模型或草稿模型前，**必须先读取模型/草稿出处**——包括模型卡 `README.md`、原始 `config.json`、导出元数据（如 `specforge_artifact`）及上游 `patches/` / `modeling_*.py`，逐项核清全部关键语义开关（`is_causal`、抽头定义、`sliding_window`、`mask_token_id`、`rope_scaling`、`attention_mode`）。Packer/Encoder 遇到未实现语义字段必须 **Fail-Fast 报错拒绝**，**严禁**静默覆写源 `config.json`（如强写 `is_causal=False`）或在 Loader 仅放行校验却不传入 Kernel。
- 所有模型接入统一先走零权重 `packer/m5_artifact.py:resolve_source_plan` + `< 50 ms` `encoder/m5_mivfp4_quantize.py:plan_mivfp4_encode --dry-run` 预检，0 `missing_required_slots`、0 `unclassified_tensors` 后才允许读权重。
- 无损保留 `ModelComponent::vision` / `mtp` / `ple` 分区（除非用户显式要求 `--strip-non-text` 纯文本派生包）。
- 3D 融合专家 SpinQuant 旋转 $W \cdot R_1^T$ 必须走单次 BLAS/Metal 矩阵乘，严禁逐专家 Python 循环。
- MTP Hyper-Connection（`mtp.*` HC）、router、shared_gate、MLA `q_a`/`kv_a`、PLE 投影与 QSA 索引器默认保 **Q8**（`--keep-mtp-hc-q8` + `--hc-snr-fallback-db 18.0`），护住投机接受率与长程精度。

### 铁律 9：多轮思考链长会话铁律（`Thinking ON`, `temp=0.6`, `16K..270K`）
- 混合 GDN + Attention 架构必须开启 post-decode 滚动前缀保存（`--rolling-prefix-cache on` + 原地 **`1x` UMA Slab** 替换防显存翻倍），杜绝旧路径在非块对齐边界丢弃上一轮 `<think>` + 正文导致每轮重算数百 token。
- 在 `temp=0.6` 思考链长会话下，必须实测核验：
  1. 草稿位置对齐（`miv draft_positions` 第 1/4/7 位接受分布无尾端塌陷）；
  2. `<think>` 段与正文/工具段均无低速断崖或超长卡顿（`max_gap_ms` 受控）；
  3. 连续多轮后 UMA `phys_footprint` 增量平稳、零泄漏、零异常前缀驱逐。

### 铁律 10：严禁仅凭张量形状派发老架构捷径（架构族显式门控铁律）
- 不同代际模型极易撞上相同的局部数值形状（例如 `Qwen3.5` 与 `Qwen4-35B-A3B` 同为 `num_experts == 256, top_k == 8`）。
- **严禁**仅凭 `num_exp == 256 && top_k == 8`、`head_dim == 256`、`hidden_size == 2048` 等维度数值放行特定代际的融合捷径（如 `fuse_router_nax` 跳过 `qwen4_router` 导致批量 Prefill 读未初始化缓冲）；所有代际特化分支必须同时显式校验架构族标志（如 `!config.is_qwen4_exp` / `arch_family`），并在共享核心文件改动上方标注一行 `// [MODEL:<ModelName>] <原因>` 便于跨分支合并防错与 `rg "\[MODEL:"` 审计。
- **Stage 1 必过 `T=1` vs `T=64` 真题对拍**：每次新模型转码落地后，跑吞吐基线前必须用 `>= 32` token 真实问答对比 `chunk_size=1`（逐词路径）与 `chunk_size=64`（批量 Prefill 路径）输出与首 token logits，开局 5 秒内拦截单字/批量路径分叉。

### 铁律 11：远端洁净环境隔离与 M5 Ultra 36 核卸载编译铁律
- **强制隔离宿主机配置与缓存**：M5 Ultra 宿主机 `~/.config/ninfer-metal/ninfer-metal.toml` 与 `~/.cache/` 会静默覆盖未显式传参的默认值（如把 `prefill_linear_mode` 覆写为 `bf16`、残留 NVMe 前缀索引污染 `p08_prefix_tests`），且默认 `--prompt-lookup auto` 会在合成输入上触发 n-gram PLD 污染纯 AR/MTP 统计。远端跑 `ctest`、A/B 对账与终验时，强制加 `HOME=/tmp/m5u_clean_home` 并显式传 `--prefill-linear-mode w4a8 --prompt-lookup off`。
- **重编译/审计卸载至 M5 Ultra（与跑分窗口严格串行）**：全量 C++/Metal `ninja` 编译、`omlx_m5_prefill_sram_spill_audit_tests`（本地 Apple9 M4 序列化 Apple10 NAX `MTLBinaryArchive` 易挂死，必须在 M5 Ultra Apple10 上跑，约 2 秒完成）、全量 `ctest` 与打包默认放在 M5 Ultra 隔离目录利用 36 核 CPU 执行，解放本机 CPU；若远端缺 `cargo`，仅从本机 `rsync` 预编好的 `miv-gateway` 静态库；**所有编译/测试必须与 GPU 计时跑分窗口严格串行错开**。

### 铁律 12：MoE 投机解码后端选型、`M` 交点与 `U(M)` 多流带宽天花板铁律
- **DFlash2 优先 + 原生 MTP 保底（Q8 `W8A16` vs 大隐层 Dense `MIVFP4` 双轨 Pareto + 单 CB GPU 衔接，禁做 `W8A8`）**：内置 1 层 `MTP`（自回归串行起草，`AL ≈ 2.0–2.5`）在 `A3B` 稀疏 MoE 上因单轮起草/验算串行开销，单流上限锁死在 `~260–313 tok/s`（`temp=0.6` 仅 `185–228 tok/s`），且额外占用大尺寸 BF16 MTP KV 工作区（`270K` 达 `~111 GiB`）。只要 `RadixArk / z-lab / Inco` 存在 `DFlash2DraftModel`（`block_size = 8`），优先启用 **`DFlash2` + 强制 `BF16` 草稿 KV**（`5 KiB/tok`；自动跳过内嵌 `MTP` 省 `15–50 GiB` UMA）。当有现成 **`DFlash2-Q8`（`oq_affine_q8_g64_bf16_v1`）** 时：先过与上游预期 `is_causal` 一致的同 seed `AL` 止损门，因 `B=1 M=8` 草稿仅 `4.1 GOPS` 纯属带宽与 dispatch 受限，**严禁写 `W8A8`**，应走 **`W8A16` 三件套融合**（`5L Context KV` `0xF0000100`、`5L Backbone QKV` `0xF0000200+L`、`q8_zram_swiglu_bm8_bns16_sk8` `60–61 GPR / 0 B spill` 省 `5× xsum`，dispatch 从 `116 -> 78`，UMA 再省 `~242 MiB`；自动晋级 Q8 时**按模型族核验上游预期 `is_causal` 布尔值**——如 SpecForge 验 `true`、incoai/z-lab 27B 验 `false`），并用 32 线程 `omlx_m5_draft_to_verify_handoff`（`17 GPR / 0 B spill / 0 B SRAM`）+ `replay_icb_batch` 把 `B=1` 稳态 `Draft -> Bridge -> Verify -> Select` 合入单 CB 消除 `~0.4–1.1 ms` 同步等待（**必须确保 `top_k == 0` 同样放行 `can_chain_spec`，且 256 GiB 主机 `ple_residency="auto"` 在 `B<=4` 85% 水位内保持常驻 PLE 防静默退回 `mmap` 关死单 CB 链与 async AR**）。**大隐层 Dense 特例（`H >= 4096`，如 `Qwen3.8-27B` 草稿 BF16 `3.59 GiB` / Q8 `2.07 GiB` / MIVFP4 `1.27 GiB`）**：当草稿权重自身占每轮带宽大头时，必须同步评估 **`DFlash2-MIVFP4`** 并为其打通 `5L-KV`（`register_concat` 显式传 `allow_large_mivfp4=true`）+ Packed `B>=2` `5layer_offset`（`35 GPR / 0 B spill`）+ 并行 `uint2` `zram_swiglu64_fwht`（`sel_t <= 32`）；权重再减半省下 **`~806 MiB/轮`（`0.81 GiB` UMA，草稿 `2.33 vs 2.98 ms`）** 的收益全面压过微弱 `AL` 损失，使 **`MIVFP4` 在 `W4`/`W1`/`W2`/`B4` 全胜 `Q8`**。
- **“路由专家 + 共享专家（`top_k + 1`）”三档解耦与零栅栏并排调度铁律**：
  - **`M = 1`（纯 AR 单 token，波数少、驻留与路由串行延迟敏感）**：严禁把 `top_k` 路由专家与 `1` 个必跑共享专家硬塞进同一个大核（格式/槽位分支与额外指针会把寄存器顶到 `67 GPR`，且让共享专家白等 `router`）。必须拆为纯路由核 `routed_only_t1`（砍净共享分支与指针直压至 **`53 GPR <= 56 GPR` 甜点**）+ 独立 `shared_only`，并让 **`shared_only` 与 `router + sgate` 共读 `norm`、写互斥输出缓冲、零新增 `barrier` 并排并发派发**（`Qwen4-35B-A3B` 实测：`0` 新增栅栏 `338 -> 338`，40 层 MoE 隔离快 `-0.20 ms`，`T=1` 纯 GPU 提至 `193.3 tok/s`）。
  - **`M = 2..8`（小批 Verify，`4,608` TGs = `57+` 波已吃满 80 核）**：按 `rows == 1` vs `rows >= 2` 外科分流——在 `M = 2..8` 下切勿沿用逐行标量 `shared_only`（会把共享专家权重重复读 `M` 遍且多出派发开销），应保持单次派发 `<= 59 GPR` `coloc_swiglu_v2_bt` 或切 `1×` 权重复用小矩阵核（须挂 `linear_policy != RowExactPortableV1` 门控）。
  - **`M >= 9..64` 精确几何门控分流**：切换至按专家分桶的 `moe_nax` + **`nax_down_scatter` 内联 `0-ULP` `route_scores` 缩放**。**严禁用 `num_experts <= 256` 宽泛不等式**（会误伤 `E=16, h=128` 无瓦片单测 fixture 导致 BF16 MMA vs FP32 LUT `rel_l2 = 0.0057 >= 1e-3` 失败！），必须精确门控 `(num_experts == 256u && h == 2048u) ? 8u : 24u`。
- **Prefill 重尾 `E>=512` MoE `BM=64` + 8K Chunk & `max_tokens=1` 延迟保存**：重尾大专家 MoE 在短预填切 `BM=16/32` 或 `BN=128` 反会切碎热门专家、减半 `grid_x`，应保持 `BM=64` 内注入 `kloop16` / `compact32` 零额外 SRAM 暂存 / Biased-SWAR LUT 并设 `576U/768U` 桶接住协议封装越桶；大 UMA（`>=192 GiB`）无活跃 Decode 抢占时可放开 `chunk=8192`（**必先全局审计 `std::array<U32, 4096>` 位置缓冲防 `SIGBUS`**）减半专家权重重读；同时 `should_save_prefix()` 应覆盖 `max_new_tokens >= 1`（post-TTFT 延迟保存）并配同队列 `execute_batch_async` 拷贝 GDN/特征状态。
- **`256 / 512` 专家多流 `U(M)` 带宽物理天花板**：单流 `M=8` 借语义局部性仅激活部分专家，但 `B=4..8` 条独立请求并行验算 `M=32..64` 时，唯一专家数按 $U(M) = E(1 - ((E-K)/E)^M)$ 急剧膨胀（如 `E=256, K=8` 达 **`165–222 / 256`**，`B=4: 582.5`、`B=8: 683.4 tok/s`），切勿按稠密模型误判多流线性倍增。
- **控制器延迟模型防冷门控悬崖与 Dense vs MoE 动态深度 `K`**：`AdaptiveSpecController` 须消除 `verify_cost_multiplier` 在 `M=8 -> 9` 的 `routed_share` 阶跃悬崖（`is_qwen4_exp && h <= 2048` 保持平滑 `0.22`），将 `auto_qwen4_ultra_bounded` 覆盖到 `B <= 8`（`B >= 5` 压 `K <= 4` 防溢出 `M=48`）；**`B=1` 稀疏 MoE 禁止硬锁 `K=7`**，仅在精确预编译 Verify ICB 桶 `{3,4,5,7}` 内按温度预热（**绝不选未预编译的 `K=6`**）、`on_thinking_phase_exit()` 切出 `</think>` 立刻反弹 `K=7`（`W2 +38.6 tok/s`），且 Q8 草稿须单独挂 `draft_is_q8` 先验；对陡峭 `E>=512` MoE，**`T>=0.50` 高熵段须改用甜点桶探针（如 `K=5`、拉长间隔）与非对称升级滞回（`1%` 升 vs `3%/8%` 降）**，避开 `K=7 (M=8)` 负收益悬崖；`B>=2` 保持并行 `draft_slot_slope = 0.12..0.15`。**反过来，Dense 模型的 Verify 权重每 `BM=8` 瓦片只读 1 遍**：`Qwen3.8-27B` 实测 `M=2..8` 仅 `+3.5%`（`19.61 -> 20.30 ms`, `1.202×..1.244× vs AR`），因此 **`K=7` 在 `B=1` 与 `B=4` 上全面胜出 `K=3/4/5`——严禁把 MoE `T>=0.50 -> K=4` 剪枝直接套到 Dense 模型上**（必先实测 `M` 曲线再校准 `draft_slot_slope ≈ 0.38` 等先验）。

> 完整 Stage 1–8 配方、证伪实验与 `Qwen3.8-Flash-Next` 定向移植优先级见 [stage1_to_8_squeeze_playbook.md](./stage1_to_8_squeeze_playbook.md)。

### 铁律 13：Qwen4 四流 Hyper-Connection DFlash2 抽头与模型卡对齐铁律
- **强制先读出处再写代码**：接入任何主模型或 `DFlash2DraftModel` 前，**必须**先去上游出处读取模型卡 `README.md`、原始 `config.json` 及 `patches/` / `modeling_*.py` 核清语义定义（例如 `Qwen4-35B-A3B-Dflash2` 模型卡明确声明 `"5 causal GQA layers"` 且 `config.json` 写明 `"is_causal": true`），**严禁**在 Packer 里把 `is_causal` 强行覆写为 `False` 或在 Loader 放行校验后不传入 Kernel：
  - **SpecForge / SGLang PR `#55681` 路线（如 `Qwen4-35B-A3B`）**：`target_layer_ids` `[L_0, ...]` 必须在层 **`L_i + 1`** 的 `attn_hc_read`（post-PLE）之后立即采集 `norm`（若 `L_i + 1 == num_layers` 则在 `final_hc_read` 之后采集），严禁在中间层调 `final_norm/final_hc`。
  - **`incoai/Qwen3.8-Flash-Next-DFlash2` 路线（见其 `patches/qwen38-dflash2-capture.patch`）**：草稿训练自完成层 `[5, 15, 25, 35, 45]` 的 **4-stream HC 输出均值** `hidden_states.unflatten(-1, (4, 2560)).mean(dim=-2)`（`12800` 维，用 0-SRAM `qwen4_capture_hc_stream_mean` 捕获，同样禁调 5 次 `final_hc_read`），且允许 `query_heads * head_dim > hidden_size`（`32 * 128 = 4096 > 2560`）。
- 启用 `SpeculativeBackend::dflash2` 时务必跳过加载内嵌 `ModelComponent::mtp` 与共享 MTP KV 页（`Flash-Next` 实测立省 `15.72 GiB` UMA：`140.68 -> 124.96 GiB`）。

### 铁律 14：多并发基准双口径解耦与连贯语料铁律
- **表 2 吞吐双口径解耦**：必须分列汇报 **`单流 Decode`**、**`合计纯 Decode`**（剔除冷预填 `TTFT` 的并发纯解码窗口）与 **`含预填 E2E`**（`total_out / wall`），防止长提示词冷预填 `TTFT` 掩盖多流解码扩展性。
- **严禁随机白噪声语料**：绝不可用均匀随机 token ID（`random.choices`）评测 MoE 或投机解码；必须使用连贯多领域代码/技术文本并在开头拼入极短（`<= 8` token）唯一前缀 nonce 绕过前缀缓存，在不破坏专家局部性与草稿接受率的前提下确保 0 缓存命中。

### 铁律 15：`RowExact` 确定性策略、跨 `M`（`M=1` / `M=2..8` / `M>=9`）累加边界与 `T=0` 投机验收口径铁律
- **三档 `M` 累加顺序天然差异**：不仅 `M <= 8` 与 `M >= 9`（分桶 `moe_nax`）存在累加顺序差异，**`M = 1` 纯 AR 核（标量 QMV `t1` / `routed_swiglu_v2_t1` / `down_v2_r2`）与 `M = 2..8` Verify 核（`affine_nax_bm8` / `coloc_miv1_bt` / `pretiled_down_v3`）之间同样存在 `~0.1%–0.6%`（`1 ULP` BF16 尾数级）的正常浮点归约差异**；真实模型精度完全无损，但在 512+ token 贪心长生成中，只要任意一步 top-1/top-2 出现 `<= 1 ULP` 打平手，就会翻盘并级联导致整段文本 SHA 分叉。
- **快核强制挂接策略门控（注意 `PositionCoupledV1` 对线性核与注意力核的区分！）**：
  - 对改变 MoE/线性投影累加顺序的新增宽批/NAX/融合快速路径（覆盖 `M=2..8` 与 `M>=9`），在 `linear_policy == LinearNumericPolicy::RowExactPortableV1` 下**必须退回与单流 `T=1` 累加顺序一致的 `RowExact` 路径**。
  - **高危暗坑（Stage 8 & FG-4 实测）**：默认 `ninfer-metal-serve`（`sampling_contract = "position_coupled_v1"`）在 `native_backend.cpp:2689-2693` **同时置位 `lin_policy = RowExactPortableV1` 和 `attn_policy = RowExactV1`**，且 `ninfer-metal.toml` 默认 `prefill_attention_mode = "exact_nax"`！因此：（a）**绝不可给 QSA/Sage2 注意力快速核挂 `linear_policy != RowExactPortableV1`**（否则默认服务中 **100% 静默关死**）；（b）**只有近似 INT8 注意力应锁在 `Sage2` 开关后，数学精确的 FP16/BF16 QSA NAX/MMA 快核（如 `G=4` exact-union / `GQA-12 MMA16SG` / `index_scores_nax`）在默认 `ExactNax` 下同样必须放行**（同时保持 `used_sage2 == 0` 语义），否则会导致 `-18% ~ -24%` 开箱预填掉速！
- **`T=0` 投机无损验收双口径（严禁在默认快路径下硬碰 `M=8` Spec vs `M=1` AR 的长文本 SHA）**：
  1. **生产默认快路径（`PositionCoupledV1`）**：验 **同配置双跑 `0-bit` SHA-256 确定性** + PPL / Passkey / 工具准确率；**禁止**要求快路径 `M=8` Spec 与快路径 `M=1` AR 在 512 token 上逐字 SHA 一致；
  2. **跨 `M` 逐位一致对拍（`Spec == AR` SHA）**：**必须在 `RowExactPortableV1` / `verify_parity_t1` 模式下执行**，确保两侧预填开关（如 `--prefill-sparse-minference`）完全一致，并注意 **Anthropic `/v1/messages` 协议不透传 `seed`**（须改用带显式 `seed` 的 OpenAI 接口、`m5rt_runner` 或 C++ 单测触发）。
- **分歧 30 秒秒判法**：单测或对拍报 `diverged from serial oracle` / `SHA MISMATCH` 时，前 30 秒先查两项：① 是否误在 `PositionCoupledV1` 快路径下做 `M=1` vs `M>=2` 跨档 SHA 对比（若是且未改主模型前向核，直接切 `RowExact` 验 1 条即止损）；② 打印首分歧步 `rel_l2` 与 top-1/top-2 logit 差值——若 `rel_l2 < 1e-2` 且分差 `<= 1 ULP`，100% 是累加顺序或漏了 `RowExact` 门控而非并发/草稿越界，严禁顺着无关主干核盲查数十分钟。

### 铁律 16：精度/数值修复“找对参照系”铁律（严禁拿社区 `oQ4e`/MLX 错当 `MIVFP4e` Oracle！）
- **核心踩坑（`Qwen3.8-Flash-Next` 血泪教训）**：生产主模型是我们自研的 **`MIVFP4e`（如 `MIVFP4e-P3`：Gauss FP4 + `FWHT-64` + NAX lane 预切瓦）**，根本不走社区 **`oQ4e`（`affine4` 量化）** 算子，参考端也不是官方 MLX。此前在修最后一个算子精度时错误地以 `oQ4e` + 官方 MLX 输出作为黄金参照，耗费大量精力去死抠 `affine4` 舍入细节，既偏离生产主路径又违背 `stop-that-shit`。
- **修复精度前必须强制先做“三对齐”**：
  1. **对齐目标制品**：先明确生产主模型是 `MIVFP4e`、`oQ4e` 还是 `FP8`，直接检查其 `.miv` manifest 的真实 `format` / `layout` / `input_transform`，锁定真正被执行的热算子路径；
  2. **对齐正确参照系**：
     - 排查 **确定性 / 并发竞态 / 数学逻辑 Bug**（如双 Die QSA 原子竞态、GDN 状态精度、越界/缓冲污染、错误阈值）：以 **BF16 理论数学语义 + 目标 `MIVFP4e` 制品双跑 `0-bit` SHA256 确定性 + 长文真题（PPL / 128K–256K 3-hop Passkey / Cosine）** 为准；
     - 仅当明确修复 `oQ4e` 社区兼容层本身时，才可用 `oQ4e` + MLX 作参考，且**严禁**将 `affine4` 专属舍入妥协外溢或反向约束 `MIVFP4e` 主路径；
  3. **立刻止损原则**：一旦确认差异仅来自不同量化家族（`affine4` vs `MIVFP4`）或第三方实现（MLX）的舍入细枝末节，立即停止无意义对齐，保留通用确定性/无损修复并在 **`MIVFP4e` 生产制品** 上终验收工。

### 铁律 17：Manifest 实态直查、多轮工具流 `PostDecode` L3 规范化与长 SSH Keepalive 铁律
- **先查 `.miv` Manifest 再信 Host 门控（防静默掉慢核）**：切勿臆测权重排布，直接读取目标 `model.miv` header/manifest 核对各层实际 `format`/`layout`/`input_transform` 与 Host 快核门控（如 `MIVFP4e-P3` 96 层 HC 的 `block_inject_weight [4, 10240]` 为 `oq_rowsplit_k128_v1` 而非 `oq_nax_lane_g64_v2`，导致 `pure_miv_fwht` 误拒 96 层全落泛型慢核）。同时 Encoder 须将同一 HC 模块的 `(down, up)` 绑定为**成对 `< 18.0 dB` Q8 回退单元**并在落盘前跑快核契约自检，杜绝单边回退制造混合 `(Q8, MIVFP4)` 破核。
- **多轮 Agent 工具流 `PostDecode` 100% 命中守则（对标 Splash `1.7.7` `PR #988`）**：L3 助手轮缓存写入（`maybe_record_l3_assistant_turn`）与查询（`prepare_chat_prompt`）必须共用 `normalize_single_message_ordered`（消除 `tool_calls[].function.arguments` JSON String vs Object 失配），配递归键排序二级索引 `l3_canonical_index_` 与独立 `pregen_history_token_offset`（防末尾 `cache_control: {"type": "ephemeral"}` 触发 `SharedPinned` 吞并 `PreGenHistory` 漏记 L3），并在 `k=0` / `<|im_end|>` 收尾完整折入 MTP 尾态；实测必验 24 轮 OpenAI 键重排 + Anthropic Claude Code `tool_result` + `<system-reminder>` 达 **`24/24` 命中**。
- **80 核 `T=1` 微核“直觉反杀”必须实测裁决**：增加 TG 数量并非永远更快——在 `Flash-Next`（`512×10 MoE, h=2560`）上，`moe9_down_v2_r2`（`1,280 TGs`, 2 行/TG）虽把波数翻倍，但同时使 10 路专家中间激活 `[10, 640]` TG SRAM 加载翻倍，实测比 GPR 减压版 `down_v2_r4`（`640 TGs`, `68 GPR`）慢 `+0.094 ms/tok`（`8.145 vs 8.051 ms/tok`），`qmv_narrow_r1` 亦慢 `+0.021 ms/tok`；而 `qmv_wide_r2`（`320 -> 640 TGs`）+ 全 Q8 四合一 `concat4_q8_r4_t1` 实测胜出。任何微核均须按 `m5rt_runner` 实测留优去劣。
- **远端 SSH 防半开死连接与大文件迁移**：所有指向 `m5ultra` 的 `ssh`/`scp`/`rsync` 必须显式加 **`-o ServerAliveInterval=10 -o ServerAliveCountMax=3`**，长脚本用 `scp` 传文件 + `nohup ... > log 2>&1 < /dev/null` 落盘；跨盘迁移百 GB `.miv` 时避免盲用无进度 `openrsync -a`（其拷贝后单核 `99.8% CPU` 整文件 MD4 校验会额外多花 2–3 分钟）。

---

## 二、大小模型瓶颈与压榨重点速查表

| 模型形态 | 典型代表 | `T=1` AR 主瓶颈 | `T=2..8` Spec 主瓶颈 | 长上下文 / 并发主瓶颈 | 必查优化抓手 |
|---|---|---|---|---|---|
| **窄矩阵小稠密（1B–9B）** | Qwen3-8B / 3B 级 | Barrier 占比爆炸 + 80 核吃不满（铁律 2, 3） | Draft+Verify 固定启动延迟主导 | 多并发 `B=4` KV 争抢 | Split-K 对齐 80 核、超大融合减少 ICB barrier、单 dispatch 归约 |
| **中大稠密（24B–32B）** | Qwen3.8-27B | 权重纯带宽墙（`~15 GB` 活跃读）+ 非切片 GDN 波饥饿 | Dense ZRAM + 在线 `FWHT-64` 重读 + `DFlash2` 草稿体积 (`1.3–3.6 GiB`) + `8-SG` Split-KV | `128K..270K` Attention KV + `8K` Prefill 混合四路融合 | 并行 `uint2` ZRAM + `M>8/N>=4096` `FWHT-64` 提升、48L GDN 80 核 `s8/mega`（保 FP32）、`8-SG r6/r16` Exact Split-KV、`8K` 工作区 + Direct-Dest `W4A8 hybrid_concat4`、`DFlash2-MIVFP4 5L-KV` + Packed `5layer_offset` + 保 `K=7` |
| **轻激活 MoE + Hybrid GDN（30B–180B, A3B–A8B）** | Qwen3.6-35B-A3B / Qwen3.8-Flash-Next | 极低活跃权重（1.5–4 GB）下 **Barrier + GDN 状态 + HC/PLE** 占比极高 | 共享专家只读 1 遍 + NAX `BM=8` HC + `r2_1pass` + `DFlash2` (`BM=8`) + 单 CB 链 | `BM=64` `kloop16` / `8K` chunk、GDN 异步保存、L3 `PostDecode`、PLE `resident` (`B<=4`) | `(gate, up)` 共置、`DFlash2-Q8` + `B=1` 动态 `K`、`M>=9..64` `moe_nax`、`576U/768U` 桶、`1x` 原地 Slab |
| **超大 MoE / MLA（200B–671B）** | DeepSeek-V3/V4 / Qwen4-XL | 256 GiB UMA 水位 + 活跃专家跨 Die 访存 | Verify 路由专家集合膨胀（去重收益极高） | 256K 下 KV + ActKV NVMe 分层 | MLA 吸收融合、ActKV (`actkv_lite`/`kvmem_actkv`) + NVMe spill、精准 Q8 保护 |

---

## 三、Tier 2 本地 Qwen Worker 可选挂载与跑分窗口互斥协议

当需要把大批机械外围任务（日志抽取、JSONL 聚合、重复表格生成、模板派生）从云端 Token 卸载到本地 `Qwen3.8-27B` 或 `Qwen3.8-Flash-Next` 时，按以下方式接入：

1. **方式 A：已装 MCP（如 `pal-mcp-server`）**
   - 直接将纯文本摘要/表格转换路由给配置的本地 OpenAI 兼容端点（默认指向空闲机器上的本地模型服务，或仅在非跑分窗口使用 M5 Ultra 上的 `:8080` 只读推理）。
2. **方式 B：无头 CLI（`opencode run` 等）**
   - 以单次无交互命令调用本地模型处理固定目录的日志/JSONL，并限制输出为结构化 JSON 供主控校验。
3. **硬性互斥协议（严防污染 M5 Ultra 跑分）**：
   - 在任何 M5 Ultra 计时基准（Stage 1 基线、Stage 4 单变量 A/B、Stage 5 终验）开始前，**必须暂停所有指向 M5 Ultra 的本地 Worker**；
   - 运行 `scripts/m5u_ctl.py --check-m5u-idle` 确认 `:8080` `active_requests == 0` 且 CPU `< 5%` 后，才允许启动计时。

---

## 四、`Qwen4-35B-A3B`、`Qwen3.8-Flash-Next` & `Qwen3.8-27B (Dense)` 压榨踩坑与排雷实战录（新模型防复发清单）

| 踩坑现象 | 根因定位 | 根治方案与防复发守则 |
|---|---|---|
| **修算子精度陷入死循环，反复微调舍入却偏离生产目标** | 把社区 `oQ4e`（`affine4`）+ 官方 MLX 错当黄金参照，而生产主模型是自研 `MIVFP4e-P3`（Gauss FP4 + `FWHT-64`），两者量化核与舍入链完全不同 | 严格遵守**铁律 16**：修精度前先查目标 `.miv` manifest 确认实际量化族与活跃路径；对 `MIVFP4e` 主模型以 BF16 数学语义 + `MIVFP4e` 双跑 `0-bit` 确定性 + 128K/256K Passkey/PPL 为准，绝不为 `oQ4e`/MLX 的 `affine4` 舍入细枝末节过度对齐。 |
| **`Flash-Next MIVFP4e-P3` 全部 96 层 HC 静默掉出融合快核，且 `B=2` Verify 每步多 192 次 dispatch** | ① 96 层 4 行 `block_inject_weight` 为 `oq_rowsplit_k128_v1`，被 `pure_miv_fwht`（要求 `is_hc_nax_v2`）与 `.metal` 硬编码 `inj_nax_v2=true` 全部拒之门外；② `hc_all_*_bt_t512` `MAX_ROWS=6` 盖不住 `B=2` Verify (`total_m=7..8`)；③ Encoder 单边 `< 18.0 dB` Q8 回退可产生混合 `(Q8, MIVFP4)` 破核 | ① Host 放行 `q8_eligible(*injection)`、`.metal` 从 `(p.flags & 2u)` 读 `inj_nax_v2`；② `hc_all_*_bt_t512` 扩至 `MAX_ROWS=8`（`TG SRAM <= 10,240 B`，`B=2` 并发从 `135.8 -> 194.8 tok/s`）；③ Encoder 将同层 HC `(down, up)` 绑定为成对回退单元并加落盘前快核契约自检。 |
| **多轮 Agent 工具流 `PostDecode` 失配（L3 命中率 `0%`），每轮重算整段助手回复** | ① `maybe_record_l3_assistant_turn` 把 `arguments` 当 String 哈希而 `prepare_chat_prompt` 解析成 Object 哈希；② 末尾带 `cache_control: {"type": "ephemeral"}` 时 `SharedPinned` 吞并 `PreGenHistory` 静默跳过 L3 写入；③ `k=0`/`<\|im_end\|>` 漏折 MTP 尾态 | 写入/查询共用 `normalize_single_message_ordered` + 递归键排序 `l3_canonical_index_` + `pregen_history_token_offset` + 修补 `seal_mtp_after_decode` 与跨槽 `SlotMtpFrontierSnapshot`，实测 24 轮工具流达 `24/24` 命中（`0` 回复重算，首文本 TTFT `73.8–79.1 ms`）。 |
| **`Flash-Next` 接入 `incoai/Qwen3.8-Flash-Next-DFlash2` 报错或捕获错位** | ① `dflash2_program.cpp` 拒绝 `query_heads(32) * head_dim(128) = 4096 > hidden_size(2560)`；② 旧代码对 `[5,15,25,35,45]` 错跑 5 次 `final_hc_read`，而 `incoai` 官方训练采集的是 4-stream HC 输出均值 | 查验上游 `patches/`：放开 `q_heads * head_dim > hidden_size`、新增 0-SRAM `qwen4_capture_hc_stream_mean` 采集 4-stream 均值（`12800` 维）、启用 `dflash2` 自动跳过内嵌 MTP（省 `15.72 GiB` UMA，代码单流飙至 `217–249 tok/s`）。 |
| **精确 FP16/BF16 QSA NAX 误锁在 `Sage2` 开关下，致 `ExactNax` 开箱掉速 `-18% ~ -24%`** | `ninfer-metal.toml` 默认 `prefill_attention_mode = "exact_nax"`，若把数学精确的 `G=4` exact-union / `GQA-12 MMA` / `index_scores_nax` 一并锁在 `Sage2` 后，开箱全部静默旁路 | 遵守**铁律 15**：近似 INT8 才锁在 `Sage2` 下；精确 FP16/BF16 QSA NAX/MMA 在 `ExactNax`（`!compiling_verify_exact_t1_ && !strict_two_pass_attn_`）下也放行且保持 `used_sage2 == 0`；同时检查 `plan_key_suffix()`。 |
| **`can_chain_spec` 在 `B=1 T=0.6` 全程静默失活（多烧 `~1.1 ms/轮`）** | ① `resolve_auto_ple_residency` 在 `max_concurrency > 2U` 将 256 GiB `-c 4` 强降 `mmap` 致 `qwen4_needs_cpu_ple_staging()==true` 联锁关停单 CB 与 async AR；② `top_k == 0` 旁路单 CB 链；③ 旧 `is_causal: true` 硬门槛误拦 `incoai` 非因果 Q8 草稿 | ① 放宽 `auto` 常驻 PLE 至 `B <= 4`（守住 `85% HWM`）并放行 `top_k == 0` CPU fallback；② Q8 晋级改按模型族期望的 `is_causal` 校验；③ 用 `OMLX_M5_PHASE_TIMING=1` 必查真实 `T=0.6` 请求 **`fc_n == spec_rounds && sp_select < 10 us`**。 |
| **重尾 `E>=512` MoE `BM=16/32` 反慢、`512` 越桶、`8K` chunk `SIGBUS` 及 `max_tokens=1` TTFT 税** | ① 缩小 `BM` 把热门专家切碎重读 `2–4×`、`BN=128` 减半 `grid_x`；② 协议封装致 `actual_in=515..517` 落入 `cap=1024`；③ `chunk=8192` 触发 `std::array<U32,4096>` 栈溢出；④ `max_new_tokens==1` 首字前同步拷 `~113 MiB` GDN 状态 | ① 短预填保持 `BM=64` 注入 `kloop16`/`compact32`/Biased-SWAR + `576U/768U` 中间桶；② 放开 `chunk=8192` 前全库清理固定 `4096` 数组改为 `upload_position_ramps()`；③ `should_save_prefix()` 放开 `max_new_tokens >= 1` post-TTFT + 同队列 `execute_batch_async` 拷贝。 |
| **陡峭 `E>=512` MoE `Auto` 反慢于固定 `K=3/5`，或随机 Nonce 单次测速误导决策** | ① `T>=0.50` 下 `K=7 (M=8)` 相比 `K=5` 出现 `-17 tok/s` 悬崖，每 24 轮 `K=7` 探针 + 对称 3% 升级滞回拖累均值；② 随机 `uuid4` nonce 诱发“散文 vs 代码”分流令单流 `±15–20 tok/s` 波动 | ① 高温高熵段将探针锚定甜点桶（如 `K=5`、36 轮间隔）并将升级滞回降至 `1%`；② 单流解码评测看 **`>= 10` 样本中位数 + `phase_receipt` `sp_interval` & `AL`**。 |
| **热核从 `67 GPR` 压到 `58–59 GPR` + 循环展开以为已达标，却漏掉 `<= 56 GPR` 台阶甚至拖慢 `T=8`** | Apple10 AGX 按 **8 个 GPR 为一档**分配寄存器，`57–64 GPR`（含 `58–62 GPR`）处于同一驻留档位，盲加 `#pragma unroll` 还会把 `<= 56` 顶进 `57–64` 并放大指令压力 | 严格遵守**铁律 5**：`<= 62 GPR` 仅是防 `> 64` 断崖的底线；主力 `T=1` / `M<=8` 热核（如 `Qwen4-35B-A3B` `coloc_swiglu_v2_bt`）须剥离冗余分支/buffer 压进 **`<= 56 GPR`** 跨上下一档驻留台阶（实测 `T=1` 直接快 `-0.119 ms/tok`），严禁让循环展开跨过 `56 -> 57` 边界。 |
| **`Flash-Next` 80 核 `T=1` 新增 `moe9_down_v2_r2` 与 `qmv_narrow_r1` 反呈负收益** | `down_v2_r2`（`1,280 TGs`）把 10 个激活专家中间激活 `[10, 640]` 的 TG SRAM 加载量翻倍，反而比 GPR 减压版 `down_v2_r4`（`640 TGs`, `68 GPR`）慢 `+0.094 ms/tok` | 坚持 `stop-that-shit` 与 M5 Ultra 实测裁决：保留正收益的 `qmv_wide_r2` + `concat4_q8_r4_t1` + GPR 减压 `down_v2_r4`（纯 GPU `T=1 AR` `8.051 ms/tok = 124.2 tok/s`），默认关闭负收益开关。 |
| **`chunk=512 W4A8` 预填在 QSA `index_qk_proj` 与无缓存首 1024 token 留有漏口** | 12 层 `index_qk_proj` 落回 BF16 重复量化；未开前缀缓存时首 1024 token 仍被强拆为 `512` 切片 | `qsa_index_proj` 零重算复用 `attn_hc_read` 的 `a8` 量化结果，加固 48L MoE `use_w4a8_down=true` 与 `prefix_cache.enabled()` 护栏，`128K` 冷预填达 `4,463 tok/s` 且 3-hop Passkey `3/3` + `0 B` 在线 KVMem 盘写。 |
| **长跑 SSH 任务变半开死连接卡死，或 `rsync` 拷 98 GB 权重看似无进度** | 未配置 TCP keepalive 导致空闲 SSH 断联不退出；macOS `openrsync -a` 写完 98 GB 后单核 `99.8% CPU` 整文件 MD4 校验耗时 ~2.5 分钟 | 所有 SSH/SCP/RSYNC 强制加 `-o ServerAliveInterval=10 -o ServerAliveCountMax=3`，长任务走 `nohup` 落盘日志；跨盘大文件迁移注意 `openrsync` 校验耗时或改用 `cp`/`ditto` + 字节/哈希核验。 |
| **`B=4` DFlash2 抛 `std::out_of_range`（`total_m=32 > 24`）或掉出快速 HC 核** | `packed_batch` 的 `M=24` 旧上限散落在 4 处，漏改任一处即爆越界或静默退化 | 提至 `M<=64` 必须**四点同步改齐**：① `qwen_forward.cpp` `run_packed_batch_impl` (`total_m > 64U`)；② `qwen4_forward_ops.h` `ensure_hc_normed_fwht_buf` (`64ULL`) 与 `hc_read` `fused_hc` (`t <= 64 && !use_w4a8`，放行 MIVFP4 8 行分块 `bt`)；③ `moe_nax.h`/`qwen_forward.cpp` 融合路由上限 `64`（`done_buf[0..63]=256B` 严格小于偏移 `256B` 的 `dedup_arrived`）；④ `native_backend.cpp` `max_batch_verify_tokens = (gpu_cores >= 64U) ? 64U : 48U`。 |
| **DFlash2 `AL=1.0`（全拒，草稿完全失效）** | 早期把特征抽头错接在层尾 4-stream HC 输出，与 SpecForge 训练分布错位；且 SpecForge 导出 `config.json` 携带 `is_causal: true` | ① 严格对齐 SGLang PR `#55681`：在 `layer_id == target_layer_id + 1` 的 post-PLE `attn_hc_read` 后无侵入抽头 `norm`（`target+1 == num_layers` 走 `final_hc_read` 后）；② 在 `packer/m5_artifact.py`、`encoder/m5_mivfp4_quantize.py`、`miv/src/dflash2_program.cpp` 兼容 SpecForge `is_causal: true`（同步检查 `tools/m5_artifact.py` 零漂移）。 |
| **`T>=25` Prefill 乱码 / PPL 崩坏，但 `T=1` 正常** | `Qwen4-35B-A3B` 与 `Qwen3.5` 撞形（同为 `E=256, K=8`），无架构门控误进 `fuse_router_nax` 跳过 `qwen4_router` | `qwen_forward.cpp` 所有代际特化分支强制加 `!config.is_qwen4_exp` 显式门控并标 `// [MODEL:<ModelName>]`；Stage 1 必跑 `T=1 vs T=64` 5 秒真题对拍。 |
| **`omlx_m5_qwen4_concurrency` 连环三坑失败** | ① `q4_moe9_bt_max_rows` 误用 `num_experts <= 256u` 命中 `E=16, h=128` 单测 fixture（`moe_nax` BF16 unpack vs FP32 LUT `rel_l2=0.0057`）；② 单测 `make_options(use_mtp=false)` 未显式写 `enable_mtp="off"` 导致内嵌 MTP 静默自启；③ `make_request` 设了 `seed` 却未置 `auto_generated_seed=true`，触发 `use_verify_parity_t1()` 绕过 `packed_batch`；④ Dynamic YaRN 单测误判 `active`（已武装）为 `scaling_applied`（已缩放） | ① 几何门控精确写 `num_experts == 256u && h == 2048u`；② 测无 MTP 路径必须显式 `path_overrides["enable_mtp"] = "off"`；③ 测并发打包须设 `auto_generated_seed = true`；④ YaRN 校验 `seq_len <= orig_max` 时断言 `!scaling_applied && tier_index == 0U`。 |
| **`B=4` DFlash2 自动模式被门控到 `K=0`** | `spec_controller.h` 在 `M=8->9` 存在 `routed_share` `0.22 -> 0.30` 阶跃悬崖，且 `auto_qwen4_ultra_bounded` 仅覆盖 `B<=2` | 消除 `routed_share` 悬崖（`h<=2048` 全程平滑 `0.22`），将 `auto_qwen4_ultra_bounded` 扩至 `B<=4`，`B>=5` 允许 `K<=3` 暖启动测真实存活率。 |
| **旧报告看似“`B=4` 总吞吐低于 `B=1`”** | 旧表 2 将 `含预填 E2E (total_out/wall)` 直接标成总吞吐，长上下文下冷预填占墙钟 `80%–98%`；且随机白噪声 token 压测破坏 MoE 局部性与草稿接受率 | 表 2 拆为 **`单流 Decode` / `合计纯 Decode` / `含预填 E2E`** 三列；全线切换连贯代码/技术语料 + `<=8` token 唯一前缀 nonce。 |
| **`270K` 多轮仿真报 `prompt is too long (340933 > 278528)`** | 远端 Python 缺 `tokenizers` 包时，代码密集语料实际约 `3.15 chars/tok` 而非 `4.0 chars/tok`，`270K * 4` 字符超长 26% | `run_final_report.py` 无 tokenizer 兜底系数锁定 `3.15 chars/tok`，`270K` 多轮服务端 `--max-context` 至少给 `278528`（4 轮 Thinking ON 建议 `294912`）。 |
| **本地 Mac 编译/审计卡顿或 Apple9 挂死** | 在本地 10 核 Apple9 上跑全量 C++/Metal 编译或序列化 Apple10 NAX `MTLBinaryArchive` | 重编译、Apple10 `spill_bytes == 0 B` 审计、全量 `ctest` 与打包默认卸载至远端 M5 Ultra 36 核隔离目录执行，与 `:18080` 跑分窗口严格串行错开。 |
| **`Qwen4-35B-A3B` DFlash2 语义静默错配（`is_causal: true` 被强写成 `false` 双向注意力）** | 上游模型卡 `README.md` 写明 *"5 causal GQA layers"* 且源 `config.json` 为 `"is_causal": true`，但 `packer/m5_artifact.py:6426` 强写 `False`、`dflash2_program.cpp` 只检不存、`dflash_forward.metal` 跑双向，导致 Round 8 logits 余弦跌至 `0.9795` 且 slot 7 翻盘 | 严格遵守**铁律 8 / 13**：接入前先读出处模型卡与源 `config.json`，未实现的语义字段 Packer/Loader 必须 Fail-Fast 拒绝且禁止篡改；Loader 与 Metal Kernel 完整透传并执行 `is_causal`（`k_pos <= ctx + t`）。 |
| **`QSA` 注意力快核误加 `linear_policy != RowExactPortableV1` 致生产静默关死** | `ninfer-metal-serve` 默认 `position_coupled_v1` 在 `native_backend.cpp:2689-2693` 同时置位 `RowExactPortableV1` 与 `RowExactV1` | Sage2 / QSA 注意力快核（如 Stage 5 `gqa8_mma`、Stage 8 `prefill_g4`）仅门控于 `Sage2`（非 `ExactNax`）+ `!compiling_verify_exact_t1_` + `!strict_two_pass_attn_`，并在 `position_coupled_v1` 实测确认命中。 |
| **`ar_pipe_[0..1]` 异步 AR 被 `pld_needs_verifier` 永久锁死（`ar_gpu_idle = 226.4 us/tok`）** | `native_backend.cpp` 无条件设 `pld_needs_verifier = enable_gpu_verify`，使 `--spec-backend none` 仍传 `any_speculative=true` | 仅当真正启用投机或 `PromptLookupMode::On` 时置位；任何架构开关改动后用 `OMLX_M5_PHASE_TIMING=1` 校验 `ar_async_steps > 0`。 |
| **用 `--tag` 把草稿/引擎名写进 prompt 首部，及无 `seed` `T=0.2` 方差误杀真收益** | `p2d_client` 将不同 `--tag` 写入 prompt 首 token，在 `W4` 开放续写上诱导主模型分流（Stage 2A `W4 AL=2.77` 假象）；无 seed `T=0.2` 单批波动 `±15–25 tok/s` 掩盖 Q8 `+2.5%` | A/B 对拍严禁在 prompt 中嵌入可变标签；草稿或微核对比必须用 OpenAI 接口显式传同一 `seed` 走同 `0-bit` 轨迹头对头比 `tok/s` 与 `AL`。 |
| **`conc` 冷启动 `skip_initial_512_split` 错峰饥饿 & 竞品 `single` 指标错觉** | 仅判 `active_occupied_count()==1U` 让首槽吃 `4096` 而兄弟槽被迫拆 `512` 并在固定下标队列中饥饿；Splash 串行逐条 Prefill 使尾流跑出 `231 tok/s` 拉高 `single` 却让 `agg` 腰斩、尾 `TTFT` 拖至 `10.2 s` | 多槽服务端同步跑完 chunk 0 等兄弟入队，两处 `non_batchable` 按最小 `offset_` + 轮转游标调度；并发评测必同时看 `single` / `agg` / `e2e` 与各 lane `t_first` 分布。 |
| **`<tool_call>` 低温 Auto PLD 在 `<think>` 后命中为 `0`，及 NAX `matmul2d` 过压 `KeepQ=false` 慢 `+26.8 ms`** | ① `should_index_prompt_lookup()` 在 `T=0.65` `<think>` 期拒建索引，切入 `T=0.2` `<tool_call>` 时表为空；② 对 Apple10 NAX `matmul2d BK=32` 机械套用降 GPR | ① 开启 3 档相变温度时从 prefill/`<think>` 起持续建 PLD 索引，跨相安全回滚 `in_flight_ar_`；② NAX `matmul2d` 保 Resident-Q（`117–123 GPR / 0 B spill`）勿为压 `112 GPR` 弃 `KeepQ`。 |
| **Dense ZRAM 循环插 `simdgroup_barrier` 强压 `63 GPR` 反暴慢，及 `126-GPR BM=32` 输给 `BM=16` 两遍** | `simdgroup_barrier` + `unroll(disable)` 杀死 Apple10 内存级并行（MLP：`M=8/16/24` 慢 `+0.35/+2.54/+5.67 ms`）；`126-GPR BM=32` 压低驻留低于 `78-GPR BM=16` | ZRAM 保留无阻塞并行 `uint2` 访存（`72–78 GPR / 0 B spill`）；默认走高驻留 `78-GPR BM=16` 两遍吃 SLC 复用，`BM=32` 仅留 opt-in。 |
| **`lm_head` (`N=248320`) 换 `BN=16 q4_zram` 掉速，及宽投影/`M>8` 内联 `FWHT-64` 重复蝴蝶计算** | `BN=16` 令 TG 数与激活重读翻倍（`B=1 +0.27 ms` / `B=4 -8.3 agg`）远超省掉 `0.02 ms xsum`；`M>8` 或 `N>=4096` 内联 `zram_bm8_fwht64` 造成 `320–384×` 冗余蝴蝶与 `2×–3×` DRAM 重读 | 宽词表 `lm_head` 锁定 `BN=32` (`oq.nax.q4_n32_sk4`)；`M>8` 或 `N>=4096` 将 `emit_fwht64_bf16` 提至外层走单遍 `zram_bm{16,32}`（`mlp_down M=24` 骤降 `-11.54 ms`）。 |
| **48L Dense GDN 开启 `FP16` 递推状态导致 `chunk=512 PPL` 偏移 `-4.10%`** | Dense 48 层长链 `GDN` 累加对 10-bit 尾数累积误差极敏感（`1.829 vs 1.907, cos=0.9538, KL=0.2095`） | 遵守**铁律 7**：新模型启用 `GDN_STATE_DTYPE=fp16` 前必先过 `chunk=512 PPL (<0.05%)` 门禁；Dense 48L GDN **默认锁死 `FP32`**。 |
| **`8-SG` Split-KV `r48` 溢出 `128–144 B` 及 `if (sg < 4u)` 分支内屏障导致 `cos=0.529 / NaN`** | 持有 `48` 个 float 累加器突破 Apple10 128-GPR 上限；子组分支内部调 `threadgroup_barrier` 在 Apple10 触发发散屏障死锁/错算 | 改用零溢出零 `acc_hi` 搬运的 **`8-SG r6/r16`（`114–121 GPR, 4.3–4.6 KiB SRAM, 0 B spill`）**，并将所有 `threadgroup_barrier` **提升至顶层统一 PC 执行**（`cos=1.0, max_abs=0.0`）。 |
| **对平缓 Dense 模型照搬 MoE 缩 `K`、误读 `CHAIN=1 sp_draft_gpu` 或漏对齐 `--mode ppl` 开关** | ① Dense Verify `M=2..8` 仅 `+3.5%`，MoE 缩 `K` 规则会直接掉速；② `CHAIN=1` 下 `sp_draft_gpu` 按 `ema_draft_base_ms_` 估算而非直接计核；③ `ppl` 默认与显式 `w4a8+exact_nax` 基线不同 | ① Dense 必先实测 `M` 曲线，`B=1` 与 `B=4` 守住 `K=7`；② 用 `vg+dg`（`sp_interval`）+ `OMLX_M5_DISABLE_SPEC_CHAIN=1` 核实草稿绝对耗时；③ `ppl` 对拍确保 `--prefill-linear-mode` 与 `--prefill-attention-mode` 完全同源。 |
