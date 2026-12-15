# `[通用 / ALL]` Apple10 / M5 Ultra 实测物理铁律与工程速查

> **[Scope: 通用 / ALL]** — 本文件收录全部跨架构（MoE + Dense）通用的实测硬件物理铁律、通用工程暗坑与排雷清单。
> - **`[仅 MoE / MoE-ONLY]`**（`num_experts > 1`：`top_k+1` 拆核、重尾 `E>=512 BM=64`、QSA `G=4`/`8-SG`、Qwen4 4-stream HC、MoE `DFlash2` 抽头/`Q8` 融合/动态 `K`/$U(M)$）见 [moe_squeeze_playbook.md](./moe_squeeze_playbook.md)。
> - **`[仅 Dense / DENSE-ONLY]`**（`num_experts <= 1`：Dense ZRAM 并行 `uint2` / `FWHT-64` 提升、48L GDN 80 核与 `FP32`、`8-SG r6/r16`、`8K concat4`、`DFlash2-MIVFP4` 双轨 + `K=7`）见 [dense_squeeze_playbook.md](./dense_squeeze_playbook.md)。

本参考沉淀自 Apple M5 Ultra（36 核 CPU + 80 核 Apple10 GPU + NAX、实测 `1,100 GB/s` 统一内存带宽、Dual-ANE、256 GiB UMA）真实硅上压测结论，所有 Stage 1–5 的算子设计、精度定位、环境隔离与去留裁决均须严格服从以下 17 条铁律。

---

## 一、`[通用]` 实测不可违背铁律（1–11, 14–17；`12–13` 见 MoE 专册）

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

### 铁律 5：AGX 真实驻留联合模型（`0 B Spill` + `SG 数 × ceil(GPR/8) × SRAM × MLP`）与 `128 B` 去伪共享
- **硬底线仅一条：`0 B` AGX 寄存器溢出（`total_spill_buffer_bytes == 0 B`）**。在零溢出前提下，Apple10 按 `8-GPR` 为一档分配寄存器，真实核驻留与吞吐由 **`每 TG 的 SG 数 × ceil(GPR / 8)` + TG SRAM（`<= 32 KiB/核`）+ 内存/指令级并行（MLP：在途 `uint2`/`uint4` 加载与寄存器驻留瓦片）** 共同决定，**绝不可把 `<= 56 GPR` 或 `> 64 GPR` 写成一刀切的通用铁律**：
  - **`8-SG (256t)` 宽核**：真正的驻留悬崖在 **`96 GPR`**（越过 `96 GPR` 直接跌至 `1 TG/core`，如 `concat4_bm16_bn32 @ 100 GPR` 与 `r16x2/par32 @ 96–116 GPR`）；
  - **`4-SG (128t)` `W4A8` 核（`<= 10 KiB` SRAM）**：在高达 **`124–128 GPR`** 时仍可稳吃 **`3 TGs/core = 12 SGs/core`**；
  - **寄存器驻留与 MLP 优先区**：Apple10 `NAX matmul2d BK=32`（`117–123 GPR`, `KeepQ=false` 压至 `112 GPR` 反慢 `+26.8 ms`）、`8-SG r6/r16`（`114–121 GPR`）与 Dense ZRAM 无阻塞并行 `uint2`（`72–78 GPR`, 插 `simdgroup_barrier` 强压 `63 GPR` 杀死 MLP 反慢 `+0.35/+2.54/+5.67 ms`）均证明：**高驻留瓦片复用和无阻塞 MLP 的收益远大于盲目压低 GPR**。
  - **什么时候缩减 GPR 才真正有效**：只有当核恰好卡在某个真实硬件驻留台阶上方 `1–6 GPR`（例如去除私有栈数组 `float del[16]` 或死分支从 `65 -> <= 62 GPR`，或单 SG/低 SG 窄核从 `58 -> <= 56 GPR`），且**不减少 MLP 或瓦片复用**时才是纯正收益——一切以 **15 秒冷 DRAM 微基准（`>= 0.05 ms` 净胜且 `0 B` spill）** 为唯一裁决，严禁未测先用 `#pragma unroll` 顶跨驻留边界，也严禁在微探针前放弃寄存器瓦片与预取。
- 跨核原子累加、路由位图与状态计数器缓冲必须按 **`128 B` cache-line** 对齐填充，彻底消除双 Die / 多核伪共享。

### 铁律 6：L1 常驻小向量别乱搬 TG SRAM
- `5 KiB` 级别（如单 token `hidden_size = 2048..5120` 的 `bf16`/`fp16` 输入向量）已自然常驻每核 L1D Cache。
- 强行协作搬运到 `threadgroup tg_x` 并在主循环内插入 `threadgroup_barrier`，只会打断内存访存与算术重叠，产生负优化。

### 铁律 7：GDN 递推状态禁裸 `BF16`（动态缩放 16-bit 仍可证伪）
- 线性注意力（Gated DeltaNet / GDN）递推状态 `S` 严禁存成裸 `BF16`：7-bit 尾数在 `decay > 0.996` 时发生增量吞没与状态停滞，长上下文直接崩坏。
- 目前实测默认采用 `FP32`（`48L` Dense GDN 上测试**无缩放纯 `IEEE FP16`** 实测 `chunk=512 PPL` 偏移 `-4.10%`、`1.829 vs 1.907, cos=0.954, KL=0.210`，故裸 `FP16` 未过门禁）；但**带 per-head/tile 动态缩放的 16-bit 状态压缩**仍属可证伪优化，只要通过 `chunk=512 PPL`（`<0.05%`）+ 32K+ 深层 Passkey Needle 硬门禁即可启用，不必在物理层面永久锁死为 `302 MB/step` 纯 `FP32`。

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

### 铁律 10：双层门控铁律——语义/契约绑架构族，通用快核绑硬件/对齐不变量
- 不同代际模型极易撞上相同的局部数值形状（例如 `Qwen3.5` 与 `Qwen4-35B-A3B` 同为 `num_experts == 256, top_k == 8`），同时把通用系统/微内核优化锁死在单模型维度点相等上又会造成新模型开局 80% 静默掉速。必须严格区分两层门控：
  1. **语义 / 训练契约分支**（HC 流拓扑、DFlash2 `is_causal`、抽头层定义、router/gate 语义，如 `fuse_router_nax` 跳过 `qwen4_router`）：**严禁**仅凭裸形状数值匹配，**必须**同时显式校验架构族与语义标志（如 `!config.is_qwen4_exp` / `arch_family` / `feature_tap_mode`）。
  2. **通用系统与微架构快核**（`SymCold`、`skip_initial_512_split`、单 CB `Option A`、`max_batch_verify_tokens=64`、`M>=9` 分桶 `moe_nax`、`8-SG` Split-KV、16-Row 混合推测树等）：**必须绑定硬件与几何对齐不变量**（如 `gpu_cores >= 64`、`h >= 1024 && h % 64 == 0`、`!RowExactPortableV1`），**禁止锁死在单模型点相等条件（如 `h==2048 && E==256`）上**；仅当存在实测模型专属先验或外科 `Xb` 分流时，才加模型几何谓词并在上方标注 `// [MODEL:<ModelName>] <原因>` 便于 `rg "\[MODEL:"` 审计。
- **Stage 1 必过 `T=1` vs `T=64` 真题对拍**：每次新模型转码落地后，跑吞吐基线前必须用 `>= 32` token 真实问答对比 `chunk_size=1`（逐词路径）与 `chunk_size=64`（批量 Prefill 路径）输出与首 token logits，开局 5 秒内拦截单字/批量路径分叉。

### 铁律 11：远端洁净环境隔离与 M5 Ultra 36 核卸载编译铁律
- **强制隔离宿主机配置与缓存**：M5 Ultra 宿主机 `~/.config/ninfer-metal/ninfer-metal.toml` 与 `~/.cache/` 会静默覆盖未显式传参的默认值（如把 `prefill_linear_mode` 覆写为 `bf16`、残留 NVMe 前缀索引污染 `p08_prefix_tests`），且默认 `--prompt-lookup auto` 会在合成输入上触发 n-gram PLD 污染纯 AR/MTP 统计。远端跑 `ctest`、A/B 对账与终验时，强制加 `HOME=/tmp/m5u_clean_home` 并显式传 `--prefill-linear-mode w4a8 --prompt-lookup off`。
- **重编译/审计卸载至 M5 Ultra（与跑分窗口严格串行）**：全量 C++/Metal `ninja` 编译、`scripts/verify_apple10_sram_spills.py --build-dir build/release --discover-all --strict-all-psos`（注意：默认 `--all` 仅覆盖 15–16 个 Prefill/NAX 库，**改动 Decode/Verify/Draft/GDN/QSA/HC 核时必须加 `--discover-all --strict-all-psos` 或 `--libs <触及库>`**；本地 Apple9 M4 序列化 Apple10 NAX `MTLBinaryArchive` 易挂死，必须在 M5 Ultra Apple10 上跑）、全量 `ctest` 与打包默认放在 M5 Ultra 隔离目录利用 36 核 CPU 执行，解放本机 CPU；若远端缺 `cargo`，仅从本机 `rsync` 预编好的 `miv-gateway` 静态库；**所有编译/测试必须与 GPU 计时跑分窗口严格串行错开**。

> **注（分域归属）**：原 **铁律 12**（`MoE 投机解码后端选型、M 交点与 U(M) 多流带宽天花板`）与 **铁律 13**（`Qwen4 四流 Hyper-Connection DFlash2 抽头与模型卡对齐`）已按原文无损归入 [moe_squeeze_playbook.md](./moe_squeeze_playbook.md)（其中 `DFlash2` 大隐层 Dense 双轨与 `K=7` 说明同时摘录于 [dense_squeeze_playbook.md](./dense_squeeze_playbook.md)）。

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
- **多轮 Agent 工具流 `PostDecode` 规范化与残留增量重算排查（对标 Splash `1.7.7` `PR #988`）**：L3 助手轮缓存写入（`maybe_record_l3_assistant_turn`）与查询（`prepare_chat_prompt`）必须共用 `normalize_single_message_ordered`（消除 `tool_calls[].function.arguments` JSON String vs Object 失配），配递归键排序二级索引 `l3_canonical_index_` 与独立 `pregen_history_token_offset`（防末尾 `cache_control: {"type": "ephemeral"}` 触发 `SharedPinned` 吞并 `PreGenHistory` 漏记 L3），并在 `k=0` / `<|im_end|>` 收尾完整折入 MTP 尾态；合成 24 轮 OpenAI 键重排 + Claude Code 工具流须达 `24/24` 命中，同时持续关注并压榨 `W3 Claude Code` 实测仍存在的每轮 `~990–1,110` delta token 重算差距（`l3_hit_pct = 90.9%` vs `oMLX` `recomputed_tok_turn = 0`），切勿误以为工具链缓存已达 0 重算天花板。
- **80 核 `T=1` 微核“直觉反杀”必须实测裁决**：增加 TG 数量并非永远更快——在 `Flash-Next`（`512×10 MoE, h=2560`）上，`moe9_down_v2_r2`（`1,280 TGs`, 2 行/TG）虽把波数翻倍，但同时使 10 路专家中间激活 `[10, 640]` TG SRAM 加载翻倍，实测比 GPR 减压版 `down_v2_r4`（`640 TGs`, `68 GPR`）慢 `+0.094 ms/tok`（`8.145 vs 8.051 ms/tok`），`qmv_narrow_r1` 亦慢 `+0.021 ms/tok`；而 `qmv_wide_r2`（`320 -> 640 TGs`）+ 全 Q8 四合一 `concat4_q8_r4_t1` 实测胜出。任何微核均须按 `m5rt_runner` 实测留优去劣。
- **远端 SSH 防半开死连接与大文件迁移**：所有指向 `m5ultra` 的 `ssh`/`scp`/`rsync` 必须显式加 **`-o ServerAliveInterval=10 -o ServerAliveCountMax=3`**，长脚本用 `scp` 传文件 + `nohup ... > log 2>&1 < /dev/null` 落盘；跨盘迁移百 GB `.miv` 时避免盲用无进度 `openrsync -a`（其拷贝后单核 `99.8% CPU` 整文件 MD4 校验会额外多花 2–3 分钟）。

---

## 二、`[通用]` 大小模型瓶颈与压榨重点速查表（按形态分流专册）

| 模型形态 | 典型代表 | `T=1` AR 主瓶颈 | `T=2..8` Spec 主瓶颈 | 长上下文 / 并发主瓶颈 | 必查优化抓手 |
|---|---|---|---|---|---|
| **窄矩阵小稠密（1B–9B）** | Qwen3-8B / 3B 级 | Barrier 占比爆炸 + 80 核吃不满（铁律 2, 3） | Draft+Verify 固定启动延迟主导 | 多并发 `B=4` KV 争抢 | Split-K 对齐 80 核、超大融合减少 ICB barrier、单 dispatch 归约 |
| **中大稠密（24B–32B）** | Qwen3.8-27B | 权重纯带宽墙（`~15 GB` 活跃读）+ 非切片 GDN 波饥饿 | Dense ZRAM + 在线 `FWHT-64` 重读 + `DFlash2` 草稿体积 (`1.3–3.6 GiB`) + `8-SG` Split-KV | `128K..270K` Attention KV（可证伪 `int8/fp8` 中间档）+ `8K` Prefill 混合四路融合 | 并行 `uint2` ZRAM + `M>8/N>=4096` `FWHT-64` 提升、48L GDN 80 核 `s8/mega`（默认 `FP32`，缩放 16-bit 可证伪）、`8-SG r6/r16` Exact Split-KV、`8K` 工作区 + Direct-Dest `W4A8 hybrid_concat4`、`DFlash2-MIVFP4 5L-KV` + Packed `K=7` + 16-Row 混合树 + `Tree Option A` |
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

## 四、`[通用]` 跨架构通用踩坑与排雷实战录（原文归类 · 新模型防复发清单）

> MoE 专属踩坑行见 [moe_squeeze_playbook.md](./moe_squeeze_playbook.md)；Dense 专属踩坑行见 [dense_squeeze_playbook.md](./dense_squeeze_playbook.md)。

| 踩坑现象 | 根因定位 | 根治方案与防复发守则 |
|---|---|---|
| **修算子精度陷入死循环，反复微调舍入却偏离生产目标** | 把社区 `oQ4e`（`affine4`）+ 官方 MLX 错当黄金参照，而生产主模型是自研 `MIVFP4e-P3`（Gauss FP4 + `FWHT-64`），两者量化核与舍入链完全不同 | 严格遵守**铁律 16**：修精度前先查目标 `.miv` manifest 确认实际量化族与活跃路径；对 `MIVFP4e` 主模型以 BF16 数学语义 + `MIVFP4e` 双跑 `0-bit` 确定性 + 128K/256K Passkey/PPL 为准，绝不为 `oQ4e`/MLX 的 `affine4` 舍入细枝末节过度对齐。 |
| **多轮 Agent 工具流 `PostDecode` 助手轮命中率 `0%`，每轮重算整段助手回复** | ① `maybe_record_l3_assistant_turn` 把 `arguments` 当 String 哈希而 `prepare_chat_prompt` 解析成 Object 哈希；② 末尾带 `cache_control: {"type": "ephemeral"}` 时 `SharedPinned` 吞并 `PreGenHistory` 静默跳过 L3 写入；③ `k=0`/`<\|im_end\|>` 漏折 MTP 尾态 | 写入/查询共用 `normalize_single_message_ordered` + 递归键排序 `l3_canonical_index_` + `pregen_history_token_offset` + 修补 `seal_mtp_after_decode` 与跨槽 `SlotMtpFrontierSnapshot`（先过 24 轮合成工具流 `24/24`，并继续排查压缩 `W3 Claude Code` 每轮仍存的 `~990–1,110` delta token 重算）。 |
| **精确 FP16/BF16 QSA NAX 误锁在 `Sage2` 开关下，致 `ExactNax` 开箱掉速 `-18% ~ -24%`** | `ninfer-metal.toml` 默认 `prefill_attention_mode = "exact_nax"`，若把数学精确的 `G=4` exact-union / `GQA-12 MMA` / `index_scores_nax` 一并锁在 `Sage2` 后，或误加 `linear_policy != RowExactPortableV1`（默认 `position_coupled_v1` 同时置位 `RowExactPortableV1` 与 `RowExactV1`），开箱全部静默旁路 | 遵守**铁律 15**：近似 INT8 才锁在 `Sage2` 下；精确 FP16/BF16 QSA NAX/MMA 在 `ExactNax`（`!compiling_verify_exact_t1_ && !strict_two_pass_attn_`）下也必须放行且保持 `used_sage2 == 0`；**绝不可给任何 QSA/Sage2 注意力快速核加 `linear_policy != RowExactPortableV1`**，同时更新 `plan_key_suffix()` 并在 `position_coupled_v1` 下实测命中。 |
| **`can_chain_spec` 在 `B=1 T=0.6` 全程静默失活（多烧 `~1.1 ms/轮`）** | ① `resolve_auto_ple_residency` 在 `max_concurrency > 2U` 将 256 GiB `-c 4` 强降 `mmap` 致 `qwen4_needs_cpu_ple_staging()==true` 联锁关停单 CB 与 async AR；② `top_k == 0` 旁路单 CB 链；③ 旧 `is_causal: true` 硬门槛误拦 `incoai` 非因果 Q8 草稿 | ① 放宽 `auto` 常驻 PLE 至 `B <= 4`（守住 `85% HWM`）并放行 `top_k == 0` CPU fallback；② Q8 晋级改按模型族期望的 `is_causal` 校验；③ 用 `OMLX_M5_PHASE_TIMING=1` 必查真实 `T=0.6` 请求 **`fc_n == spec_rounds && sp_select < 10 us`**。 |
| **教条式压低 GPR 反而掩盖真实驻留台阶或杀死 MLP（`KeepQ=false` `+26.8 ms` / ZRAM `63 GPR` `+5.67 ms`）** | Apple10 驻留由 `SG 数 × ceil(GPR/8) × SRAM × MLP` 共同决定；仅在恰好高出某个真实台阶 `1–6 GPR`（如 `float del[16]` 顶出 `65 GPR`）且不损 MLP/瓦片复用时缩 GPR 才有效，而硬拆瓦片或插屏障压寄存器会直接反噬 | 遵守**铁律 5**：硬底线是 `0 B spill` 与不触发当前 `SG` 档位的台阶掉落（`8-SG` 注意 `<= 96 GPR`，`4-SG W4A8` 跑到 `124–128 GPR` 仍满驻留），一切以 15 秒冷 DRAM 微基准（`>= 0.05 ms`）为准，禁靠教条决定。 |
| **长跑 SSH 任务变半开死连接卡死，或 `rsync` 拷 98 GB 权重看似无进度** | 未配置 TCP keepalive 导致空闲 SSH 断联不退出；macOS `openrsync -a` 写完 98 GB 后单核 `99.8% CPU` 整文件 MD4 校验耗时 ~2.5 分钟 | 所有 SSH/SCP/RSYNC 强制加 `-o ServerAliveInterval=10 -o ServerAliveCountMax=3`，长任务走 `nohup` 落盘日志；跨盘大文件迁移注意 `openrsync` 校验耗时或改用 `cp`/`ditto` + 字节/哈希核验。 |
| **旧报告看似“`B=4` 总吞吐低于 `B=1`”** | 旧表 2 将 `含预填 E2E (total_out/wall)` 直接标成总吞吐，长上下文下冷预填占墙钟 `80%–98%`；且随机白噪声 token 压测破坏 MoE 局部性与草稿接受率 | 表 2 拆为 **`单流 Decode` / `合计纯 Decode` / `含预填 E2E`** 三列；全线切换连贯代码/技术语料 + `<=8` token 唯一前缀 nonce。 |
| **`270K` 多轮仿真报 `prompt is too long (340933 > 278528)`** | 远端 Python 缺 `tokenizers` 包时，代码密集语料实际约 `3.15 chars/tok` 而非 `4.0 chars/tok`，`270K * 4` 字符超长 26% | `run_final_report.py` 无 tokenizer 兜底系数锁定 `3.15 chars/tok`，`270K` 多轮服务端 `--max-context` 至少给 `278528`（4 轮 Thinking ON 建议 `294912`）。 |
| **本地 Mac 编译/审计卡顿或 Apple9 挂死** | 在本地 10 核 Apple9 上跑全量 C++/Metal 编译或序列化 Apple10 NAX `MTLBinaryArchive` | 重编译、Apple10 `0 B` 溢出审计（`--discover-all --strict-all-psos`）、全量 `ctest` 与打包默认卸载至远端 M5 Ultra 36 核隔离目录执行，与 `:18080` 跑分窗口严格串行错开。 |
| **`ar_pipe_[0..1]` 异步 AR 被 `pld_needs_verifier` 永久锁死（`ar_gpu_idle = 226.4 us/tok`）** | `native_backend.cpp` 无条件设 `pld_needs_verifier = enable_gpu_verify`，使 `--spec-backend none` 仍传 `any_speculative=true` | 仅当真正启用投机或 `PromptLookupMode::On` 时置位；任何架构开关改动后用 `OMLX_M5_PHASE_TIMING=1` 校验 `ar_async_steps > 0`。 |
| **用 `--tag` 把草稿/引擎名写进 prompt 首部，及无 `seed` `T=0.2` 方差误杀真收益** | `p2d_client` 将不同 `--tag` 写入 prompt 首 token，在 `W4` 开放续写上诱导主模型分流（Stage 2A `W4 AL=2.77` 假象）；无 seed `T=0.2` 单批波动 `±15–25 tok/s` 掩盖 Q8 `+2.5%` | A/B 对拍严禁在 prompt 中嵌入可变标签；草稿或微核对比必须用 OpenAI 接口显式传同一 `seed` 走同 `0-bit` 轨迹头对头比 `tok/s` 与 `AL`。 |
| **`conc` 冷启动 `skip_initial_512_split` 错峰饥饿 & 竞品 `single` 指标错觉** | 仅判 `active_occupied_count()==1U` 让首槽吃 `4096` 而兄弟槽被迫拆 `512` 并在固定下标队列中饥饿；Splash 串行逐条 Prefill 使尾流跑出 `231 tok/s` 拉高 `single` 却让 `agg` 腰斩、尾 `TTFT` 拖至 `10.2 s` | 多槽服务端同步跑完 chunk 0 等兄弟入队，两处 `non_batchable` 按最小 `offset_` + 轮转游标调度；并发评测必同时看 `single` / `agg` / `e2e` 与各 lane `t_first` 分布。 |
| **`<tool_call>` 低温 Auto PLD 在 `<think>` 后命中为 `0`，及 NAX `matmul2d` 过压 `KeepQ=false` 慢 `+26.8 ms`** | ① `should_index_prompt_lookup()` 在 `T=0.65` `<think>` 期拒建索引，切入 `T=0.2` `<tool_call>` 时表为空；② 对 Apple10 NAX `matmul2d BK=32` 机械套用降 GPR | ① 开启 3 档相变温度时从 prefill/`<think>` 起持续建 PLD 索引，跨相安全回滚 `in_flight_ar_`；② NAX `matmul2d` 保 Resident-Q（`117–123 GPR / 0 B spill`）勿为压 `112 GPR` 弃 `KeepQ`。 |
| **16-Row 混合树中传统 `{10,6,5,4}` 哈希桶 + 4-gram `reject_table` + `branching_at_zero` 截断致 `W4` 暴跌，或未印证短阶 PLD 反噬 `tpc -13.2%`** | ① `kPositionsPerBucket=4` 桶在 `16K+` 重复语料溢出、`branching_at_zero` 直接丢弃有效分叉，且树根失配写入 `1024` 槽 4-gram `reject_table` 会误斩后续 `15..64`-gram 真长链；② 给未获 DFlash2 印证（`found_lat < 0`）的 `4..10`-gram 过高优先级会吞光 `10–14/15` 树槽拉低 `tpc` 至不如 `--prompt-lookup off`；③ DFlash2 `W=2048` 滑窗致 `>2048` 历史全报 `df_miss`，照搬残差树原始 `kPrior` 会在 `sigma=1.20` 树里饿死真长链 | 改用 `O(1)` 均摊在线 `TreeSuffixAutomaton`（`3..64`-gram、`cap64_state_` 将后缀链传播硬限 `<= 62` 步、3 槽最近 `end_pos` 支持主+次分叉、树模式停用 4-gram `reject_table`），用 4 档 `LookupAgreement (top1/top16/df_miss/no_df) × lengthBucket(3..64+) × depthBucket(0..15)` + 在线 Beta-Binomial 后验打分，并保证 `parallel_push` noisy-OR 严格挂在 `parent_reach` 条件下。 |
| **解码中途 SAM `rehash()` 触发 `30–50 ms` 卡顿（`W3 max_gap = 104.97 ms`）** | 开放寻址后缀自动机边表在 `16K–20K` 缓存前缀续写解码时动态扩容翻倍（`5× -> 10×`），导致流式生成中突然卡顿 | 预填/恢复阶段一次性按最终容量预分配 `states (2N+2048)`、`edges (3N+3072)` 与 2 的幂次哈希表（`>= 8N+4096`），彻底消除解码期 `rehash()`。 |
| **`W2` `</think>` 闭合锁死 `max_w=8` 与误伤非思考高温流（`Conc B=1` `-34 tok/s`）** | 无 `thinking_budget`/penalties/grammar 的纯 `T=0.6` 请求不构造 `controls_`（仅按 `T>=0.4` 选 `w=8` 致 `</think>` 后正文卡在 `accept=7` 天花板，`W2 answer 196.84 -> 158.25`）；而单用 `(T>=0.4) && in_thinking_phase_` 又把纯 `thinking=False, T=0.6` 的 `Conc B=1` 推去慢 `w=16`（`197.79 -> 163.42`） | 绝不篡改客户端 `sampling_.temperature`；无条件维护双布尔 `in_thinking_phase_`（构造扫描 `prompt_` 尾 8 token `<think>` + `publish_token` 跟踪 `<think>`/`</think>`）与 `saw_thinking_phase_`，仅当 `(T >= 0.4) && (in_thinking_phase_ || !saw_thinking_phase_)` 时走 `w=8`，只在真实思考请求 `</think>` 闭合后切回 `w=16`。 |
| **`B=1` 升 `max_w=16` 误把 Packed `B>=2` `draft_attn_splits` 砍半（`15 -> 8`，拖垮 `Conc B=4`）** | `draft_attn_splits` 全局按 `max_w=16 (q_groups=32)` 计算，连累仍走 `width=8` 的 Packed `B>=2` 仅发 `8` splits 吃不满 80 核 | `w=8` 与 Packed `B>=2` 必须独立按 `8U (q_groups=16)` 计算 `draft_attn_splits_w8 = 15`，与 `B=1 w=16` 物理隔离。 |
| **Apple10 `96-GPR` / `64-GPR` 悬崖 & 80 核 Split-KV 误把 `split_tokens` 调大反慢** | 多 SG 核突破 `96 GPR`（如 `concat4_bm16_bn32 100 GPR` 慢 `+0.3..+4.0 ms`、`r16x2/par32 96–116 GPR` 输给 `r16_tree`）或超过 `64 GPR` 哪怕 **1 个寄存器**（`gdn_tree16_s8_fast_v2 65 GPR` 输给 `v1`）都会砍半驻留；`16K (4 KV heads)` 把 `split_tokens` 放大到 `1024/2048` 使 TG `< 80` 核反慢 `2.165 -> 2.715 ms` | 消除私有小数组（如删 `float del[16]` 直读 TG-SRAM 压入 `<= 62 GPR` 反胜 `-0.160 ms`）；`8K/16K` 走 80-split 甜点（`8K sp=128 -0.246 ms`, `16K sp=256 -0.190 ms`，`<=4K` 与 `>32K` 守 `512`）并将 `!tree_active` 与 `row_valid==64u` 提出 `8-SG` softmax 内环（`-0.281 ms @ 16K`, `0-ULP`）。 |
| **单一开关捆绑正/负收益子项、跳过冷 DRAM 微基准或误判 `uuid4` 双峰分歧** | Stage 8 把必胜的 `WI8.1`（`</think>` `w=8->16`）与过度保守的 `WI8.2`（致 `W4 275 -> 151`）绑在同开关下掩盖 `WI8.1`；且 `T=0` 带随机 `uuid4` nonce 的 4 样本 `W4` 遇 `<= 1 ULP` 领跑打平呈双峰（`~395` vs `~193`） | 每项正交改动配独立回退开关；所有新算子/树策略先过 **15 秒冷 DRAM 微基准准入闸（净胜 `>= 0.05 ms` 且 `0 B spill`）**，未达标立刻淘汰/降级；小样本 `W4/Conc` 必核逐 rep `raw.jsonl` 与 `phase_receipt`（`tpc`, `sp_verify_gpu`, `sp_draft_gpu`）。 |
| **辅助内核栈溢出（`272–1040 B`）被孤立微测试低估，真机大流量服务下成倍放大** | `coupled_verify_stage2` 局部 `float prob[256]`（`1040 B`）、`selector_finish_position*` `uint order[32]+sub_prob[32]`（`272 B`）与 `selector_topk_*` `scores[32]/ids[32]`（`272 B`）在孤立单核微测仅 `+0.02–0.07 ms`，但在 `15+ GB/轮` 权重流 + `B=4` 缓存争抢下剧烈挤占 L1/DRAM 带宽 | 将 `tid==0` 串行数组升至 `threadgroup` 结构体（`<= 10 KiB`）或复用已失活 `tg_values`，per-thread top-k 改用 2 个标量阈值寄存器 `worst_s/worst_id` 在独占输出切片原位维护（`0 B spill, 0 B SRAM`）；`omlx_m5_dflash_forward.metallib` 全清至 `0 B` 后，`W2_EXTRA sse_gap_p95` 从 `WI9.3a 25.85 ms` 再降至 `WI9.3b 25.02 ms`（`-0.83 ms/轮`），`Conc B=4 agg` 冲至 `311.14 tok/s`。 |
| **无屏障微基准误导 `SK` 调整、SMEM 翻倍减半驻留及传统 Metal 版本与 MPP 冲突** | ① `concat4 sk8->sk2` 无屏障微测 `-0.21 ms` 但真机逐层 barrier 因 Q8 `N=48` 尾波气泡反慢 `+0.046 ms` 且破 `0-ULP`（`c16 PPL 7.255->7.304`）；② `8-SG bn32_sk8` 扩 `14.3 KiB` SMEM 省 2 次 barrier 致驻留减半（`3.26->3.99 ms`）；③ 旧 Metal 15.0 源码（如 `dflash_forward.metal`）无法编译 `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` 且 `WN=1`（`TD=8`）达 `126 GPR / 368 B spill` | ① 任何改累加序/`SK` 方案必须过带逐层 barrier 的 `hw_counter_probe` + `c16 PPL (<=0.02)`；② 保 `<= 7–8 KiB` TG SRAM（4-barrier `7168 B` 达 `984–1009 GB/s`）；③ NAX 核放入已加载的 `-std=metal4.0` 库（如 `attention_nax_prefill.metallib`），用 `WN=2 (TD=4, 256t, 8192 B)` 清零 spill 获 `4.92×` 提速（`0.652->0.133 ms`）并独立 `draft_attn_splits_t16_nax` 隔离 `B>=2`。 |
| **洁净 `HOME` 下 `DiagnosticReports` 路径陷阱、`T=0.6` 噪声掩盖与单测结构体失步** | ① `HOME=/tmp/m5u_clean_home` 时 `~` 指向空临时目录漏查宿主 `.ips`；② 无种子 `T=0.6` 单次 `pt0` 波动 `±10–25 tok/s`（`think_to_answer_gap` 为 `output_decorator.rs` 剥 `</think>`）；③ 独立单测参数结构体（`SelectorParams 68 B` vs `.metal 100 B`）失步致反射失败 | ① 崩溃日志必须查显式 `/Library/Logs/DiagnosticReports/*.ips` 与 `/Users/<user>/Library/Logs/DiagnosticReports/*.ips`（区分 `JetsamEvent bug_type=298` 与进程崩溃）；② 迭代重点看低方差 `W2_EXTRA sse_gap_p95`、`W4_SPLIT`、`CONC_EXTRA` 中位数与 `--mode all` `hw_counter_probe`；③ 更新 `.metal` 参数后同步更新 `miv/tests/` 对等结构体。 |
| **`cooperative_tensor` 遍历缺边界保护触发 `208 B` 栈溢出（2× 降速）与 `half` 预乘 `scale2` 失配（WI9.5）** | ① 在 `for (uint i = 0; i < c.get_capacity(); ++i)` 中用 `row = uint(coord[1])` 索引 `tg_mem` 时若缺显式 `if (row < 16u)`，Apple10 AGX 拒将张量留寄存器并溢出 `208 B`（慢 2×）；② 在 `half sk0` 中先做 `half(scale * scale2)` 重舍入而 `zero` 未同舍入，破坏 `sk*sc + zk*q_sum` 精确抵消（`8K PPL 5.28 -> 6.05`） | ① 所有遍历 `cooperative_tensor` 写回/缩放 `tg_mem` 的循环必须带显式 **`if (row < 16u)`（或 `< active_rows`）** 即刻归零 spill；② `tg_mem.sk/zk` 存原始未缩放 `half` metadata，先高精度 `fma(sk, sc, zk * qs)` 再统一乘 `scale2`；③ tail 页元数据加 `page_valid` 防复用页 `0*NaN`。 |
| **硬件 `uint4b_format` 4-SG 2-Barrier Flash-Prefill 压平 `Sage2`/ANE 路线，及重复模板 8K PPL 舍入分歧（WI9.5）** | ① Dual-ANE FFN 在 M5U W4A8 仅 `ratio=0.9884 (>0.96)` 自动旁路且不兼容 DFlash2；`Sage2 FP16/MXFP8` 致 Heretic 8K PPL `+9.8%/+12.3%`（MXFP8 64K 慢 3×）；`BF16 KV` 在 64K 溢出 SLC（`16.20s vs 12.64s`）；② 人工重复段 `8K` 语料经 48L GDN+16L Attn `<0.001` 浮点累加序变化在 `[4.55, 5.82]` 剧烈摆动（原默认 `gqa_bk16` `bf16` 线性达 `5.816`，`u4_nax4sg` 为 `5.562`） | ① 默认 `ExactNax` 用 **`u4_nax4sg`**（`16×32×128 half×uint4b_format` 直写 `tg_mem.sc`、`16×64×64` PV、每页 2 屏障、`kvh`-major SLC tiling + 逆序 LPT、`13,696 B` SRAM, `0 B` spill，复用死 MLP `gate` 零新增 UMA），实测 `91–101 TFLOPS`，`64K/128K/256K` 达 **`30.01s / 82.63s / 255.26s`（全胜 Splash，Passkey `9/9`）**；② 以 `c512`、`bf16` 对拍、逐元素 Q·K `T0001` 零误差审计、冷启 `0-bit` 与 `Passkey 9/9` 综合仲裁精度。 |
| **`</think> -> answer` 切换 2–3 轮 SSE 空窗（`max_gap 50–76 ms`）与 `W4` 4 样本 `uuid4` 双峰跳变（WI9.6）** | ① 思考预算闭合时把 `</think>` 拆到独立轮，且 `output_decorator.rs` 剥离 `</think>` 与 `\r\n` 形成 2–3 轮空输出（若强行在 `trim_normal_lead` 补 `'\n'` 会污染答案首字符）；② `W4` `temp=0` 但首行带随机 `uuid4` nonce 令 4 样本分裂为高复述（`~374–409`）与新生成（`~179–207`）两档，4 样本中位数落在 `3H1L (~387)` / `2H2L (~291)` / `1H3L (~202)` 三个离散台阶 | ① 在 `native_backend.cpp` 增加 `inject_forced_draft_tokens`（覆盖 `B=1` DFlash2/MTP 与 `B>=2`，开关 `OMLX_M5_DISABLE_Q27B_S9_FORCED_DRAFT=1`）把 `</think>` 注入草稿首槽单轮并行产出答案首 token，同时在 `output_decorator.rs` 的 `close_hit` 先发闭合前残余文本并保持干净 `\r\n` 剥离（不插首换行），实测 `t2a_gap_ms` `50.2 -> 0.02 ms`、`W2 max_gap_ms -> 42.33–42.97 ms`（稳压 Splash `48.81 ms`，剩余 `~43 ms` 为首 token 后一次性 gap）；② 画图与验收 `W4` 必核 `raw.jsonl` 并以受控拆分的 `W4_SPLIT`（`4K/16K copy & novel` 3-rep 中位，标注输出 token 数）为准。 |

---

## 五、`[通用]` 服务端硬件账本、异步 AR、对称冷启动与工程暗坑（迁移自 Stage 1–8 手册原文）

### 1. 先建服务端硬件账本再动核（Stage 2A）
- **三合一拆解**：用 `OMLX_M5_PHASE_TIMING=1` 闭合拆解请求壁钟（`ar_gpu` / `ar_gpu_idle` / `sp_draft_gpu` / `sp_verify_gpu` / `sp_sched_gap` / `sp_verify_to_draft`，闭合误差 `< 0.2%`；真实 `T=0.6` `top_k=0` 下必查 **`fc_n == spec_rounds && sp_select < 10 us`** 验证单 CB 链真正命中），叠加 `omlx_m5_prefill_matrix_bench --profile-sublayers`（按子层 `moe_mlp` / `sage2_minf_attn` / `gdn_*` 分账）与 `xctrace` 对比竞品。
- **反直觉教训**：Stage 2A 曾以为 HTTP/SSE/detokenizer 或 `sp_verify_to_draft` 拖慢吞吐，实测 `detok+SSE` 仅 `3.7 us/tok`、`sp_verify_to_draft` 仅 `8.2–22.1 us/rnd`；真正吃掉性能的是 `ar_gpu_idle = 226.4 us/tok`、40L MoE `270 GB/s` 碎 dispatch 与 `is_causal=false`。**没有账本分账，严禁凭直觉开核。**

### 2. 解锁 `ar_pipe_[0..1]` 异步 AR 与 P0 三件套（Stage 3）
- **`pld_needs_verifier` 检查（`-98.1%` 宿主空转）**：核验 `--spec-backend none` 时 `ar_async_steps > 0`。曾因 `native_backend.cpp` 无条件置 `pld_needs_verifier = enable_gpu_verify` 导致 `any_speculative=true` 永久锁死 `ar_pipe_[0..1]`（`ar_gpu_idle 226.44 -> 4.36–4.58 us/tok`）。
- **GPU 端 `PositionCoupledV1` 采样反馈 + 零稳态开销 1-step 回退**：`position_sampling.metal` 新增 `omlx_m5_position_sample_logits_feed_full` / `stage2`（`2,148 B` SRAM, `0 B spill`）直写设备 `feed_token[0]`；通过 `capture_ar_rollback_snapshot` / `rollback_in_flight_ar()` 处理 EOS / stop / `max_new_tokens` / 相变温度跳变并保护 KV/GDN/W3 L3 不被污染。
- **P0 三件套**：(1) `T<=0` 放开贪心 Auto PLD（`dflash_auto_pld_allowed()`）；(2) `cache_budget_bytes > 0` 强开 `strict_prefix_cap = true`（`8 GiB` 自动 cap 压低 Peak UMA `-27+ GiB`）；(3) `NativeTask` 把首 token 后 `end_target` `~63 MiB` GDN checkpoint 拷出 TTFT 并合并 W3 同轮重复写。

### 7. 多并发对称冷启动与 `single / agg / e2e` 口径防误判（Stage 8 WI1）
- **冷启动对称门控 + 最小进度公平调度**：`skip_initial_512_split` 若仅按 `active_occupied_count() == 1U` 会让第 1 条槽吃满 `4096` 而后续同批并发槽被迫拆成 `512`，叠加固定下标顺序与 `decode_debt_rounds` 导致长尾饥饿；改为多槽下首 chunk 同步完成等兄弟入队（`hold_first_chunk_for_conc`）+ 两处 `non_batchable` 按最小 `offset_` 与轮转 `prefill_round_cursor` 推进（`B=4 agg 157.24 -> 344.37`, `B=8 t_first_spread 0.1 ms`、`e2e 145.75 -> 180.7–183.0`）。
- **识破竞品 `single` 假象**：Splash 串行逐条 Prefill 使尾条请求的 `TTFT` 被拖至 `4.9–10.2 s`（MIV `5.8–5.9 s`），尾条最后等效 `B=1` 独占跑出 `231–245 tok/s` 拉高 `single` 中位数，但真实并发解码总产出 `agg` 只有 MIV 一半（`195–201` vs `344–377 tok/s`）。

### 8. `[通用]` 16-Row 混合推测树、在线 Suffix Automaton PLD、无损 `Tree Option A` 与 80-Split/GPR 收口法则（Stage 6–8B 实证，全架构可评测）
- **16-Row 混合推测树（DFlash2 多分支 + PLD 同树并枝，破 `K=7` 天花板）**：全 GPU 构造验证闭环（`selector_tree_edges` → 32 通道并行 `selector_build_hybrid_tree16` → 只读树掩码 Attention + 只读基准 `S` 的 GDN verify / 或 `M>=9` 分桶 `moe_nax` → 无损 `coupled_verify_select_tree` / `Tree Option A` 顺序残差拒绝采样 → 仅接受路径 `fold` + `kv_compact`），把 DFlash2 多分支与 PLD 续写枝嵌在同一棵 16-row 树中，彻底消除“PLD vs DFlash2 二选一赌局”与树回滚态污染。该基础设施对 **Dense 与 MoE 低熵/正文段均适用**（设置 `tree_selector_top_k >= sample_top_k`，如 `top_k=20` 配 `24`，防止截断盲区）。
- **Deferred Commit 前插 + 单屏障并发 `compile_tree_commit`**：把 Round `N` 非终局 `deferred_commit_icb_` 前插至 Round `N+1` `replay_icb_batch` 首元素，并在 `compile_tree_commit` 中对互不依赖的各层 `gdn_fold_tree_path` 与 `kv_compact` 设为 `explicit_barrier = false`、仅末尾统一屏障，实测砍半 commit 耗时（`0.487 -> 0.260 ms`）并消除队列气泡。
- **在线 `3..64`-gram `TreeSuffixAutomaton` + 4 档 `LookupAgreement` 后验校准**：树模式下停用 4-gram `reject_table`，用 `O(1)` 均摊后缀自动机（`cap64_state_` 硬限后缀链 `<= 62` 步、预填/恢复一次性预留容量禁解码期 `rehash`、3 槽最近 `end_pos` 支持主+次分叉）配合 `LookupAgreement (top1/top16/df_miss/no_df) × lengthBucket × depthBucket` + 在线 Beta-Binomial 后验对齐 DFlash2 `W=2048` 滑窗盲区与 `sigma=1.20` 树尺度（`parallel_push` noisy-OR 严格条件于 `parent_reach`）。
- **思考阶段双布尔宽度状态机 & `Packed B>=2` `splits` 隔离**：独立维护 `in_thinking_phase_` 与 `saw_thinking_phase_`（`(T>=0.4) && (in_thinking_phase_ || !saw_thinking_phase_)` 走 `w=8`，仅在真实思考请求 `</think>` 闭合后切 `w=16`），绝不篡改客户端 `sampling_.temperature`；同时为 `w=8` 与 Packed `B>=2` 独立按 `8U` 计算 `draft_attn_splits_w8 = 15`。
- **冷 DRAM 微基准准入闸（`>= 0.05 ms`）与正交开关解耦**：每项子改动配备独立回退开关，合入后先过 15 秒冷 DRAM 微基准与 `0 B spill` 门禁再进整机基准，严格留优去劣。

### 4 大高频工程暗坑（必防）
1. **`PositionCoupledV1` 与 `ExactNax` 默认开关双重门控陷阱（Stage 8 & FG-4 险坑）**：`miv/src/native_backend.cpp:2689-2693` 在默认 `position_coupled_v1` 契约下同时置位 `RowExactPortableV1` 与 `RowExactV1`，且 `ninfer-metal.toml` 默认 `prefill_attention_mode = "exact_nax"`。因此**切勿给 QSA/Sage2 注意力快速核加 `linear_policy != RowExactPortableV1`**，且**仅将近似 INT8 Sage2 锁在 `Sage2` 开关后，数学精确的 FP16/BF16 QSA NAX/MMA 快核在 `ExactNax` 下也必须放行**（保持 `used_sage2 == 0`），防止 `-18%~-24%` 开箱掉速。
2. **`--tag` 嵌入 prompt 诱发伪分流 & 随机 `uuid4` Nonce 高方差遮蔽**：Stage 2A `W4 AL=2.77` 假象出自客户端把草稿名写进 `--tag`；带随机 `uuid4` nonce 的小样本 `Conc B=1` / `W4` 受“散文 vs 代码”分流可达 `±15–20 tok/s` 波动（Stage 6B/5C 实证）——验证草稿/内核收益**必须用 OpenAI 同 `seed` 头对头，或 `>= 10` 样本中位数 + `phase_receipt` `sp_interval` & `AL`**。
3. **`pld_needs_verifier` / `ple_residency="auto"` / `top_k==0` 静默锁死单 CB 与异步 AR**：改默认开关前必用 `OMLX_M5_PHASE_TIMING=1` 检查 `ar_async_steps > 0` 与 `T=0.6` 请求 `fc_n == spec_rounds && sp_select < 10 us`；`max_concurrency > 2` 强制回落 `mmap` PLE 或 `top_k == 0` 异常都会静默关停单 CB 链。开启 `<tool_call>` 低温 Auto PLD 时须从 prefill/`<think>` 起持续建 n-gram 索引。
4. **`max_tokens=1` 延迟保存、`576U/768U` 桶悬崖与 `8K` Chunk `SIGBUS`**：`should_save_prefix()` 须覆盖 `max_new_tokens >= 1` post-TTFT 延迟保存并配同队列 `execute_batch_async` 拷贝 GDN/特征状态；协议封装可把名义 `512` 推到 `515..517` 跨入 `1024` 桶，须配 `576U/768U` 中间桶；放开 `chunk=8192` 前必排查全库硬编码 `std::array<U32, 4096>` 防 `SIGBUS`。
5. **3 档跨 `M` 累加顺序正常 1-ULP 差异**：`M=1` QMV、`M=2..8` Verify 与 `M>=9` 分桶存在 BF16 `<= 1 ULP` 正常差异，禁在 `PositionCoupledV1` 快路径下硬跑 `M=8 Spec == M=1 AR` 长文本 SHA 对拍（双跑同配置 SHA 一致即可，跨 `M` SHA 对拍走 `verify_parity_t1` / OpenAI 显式 `seed`）。
6. **16-Row 树 4-gram `reject_table` 误斩、SAM `rehash` 卡顿与 `W=2048` 盲区**：树模式须停用 `1024` 槽 4-gram `reject_table` 与 `branching_at_zero` 全丢弃；`TreeSuffixAutomaton` 须在 prefill/restore 期预分配完防解码期 `rehash()` 尖峰（`30–50 ms`）；`LookupAgreement` 须针对 DFlash2 `W=2048` 视野盲区对齐 `df_miss` 长匹配权重。
7. **`controls_` 缺失与单布尔门控误伤非思考高温流**：`T=0.6` 无预算/惩罚请求不构造 `controls_`，须用 `in_thinking_phase_` 解锁 `</think>` 后 `w=16` 并叠加 `saw_thinking_phase_` 保住纯非思考高温流走 `w=8`；同时隔离 `draft_attn_splits_w8 = 15` 护住 Packed `B>=2`。
8. **Apple10 多 SG `96-GPR` 悬崖（`concat4_bm16_bn32 100 GPR`）与紧贴台阶 `64-GPR`（`float del[16]` `65 GPR`）及 80 核 Split-KV `sp=128/256` 甜点**：多 SG 核中突破 `96 GPR`（如 `BN=32` 达 `100 GPR`、`r16x2` 达 `96–116 GPR`）或仅超 `64` 1 个寄存器且无 MLP 补偿（`float del[16]` 达 `65 GPR`）会掉档减半驻留；但不可反过来盲目压低 GPR 牺牲 MLP 或常驻瓦片。80 核 `8K–16K`（`4` KV heads）Split-KV 切忌盲调大 `split_tokens=1024/2048`，应走 `8K sp=128` / `16K sp=256` 甜点并把 `!tree_active` / `row_valid == 64u` 提出 `8-SG` softmax 内环。
9. **单开关捆绑正负子项、跳过微基准门禁与 `uuid4` 非确定性双峰**：正交功能严禁共享同一回退开关（`WI8.1` 曾被 `WI8.2` 掩盖）；未在 15 秒冷 DRAM 微基准实证净胜 `>= 0.05 ms` 且 `0 B spill` 前禁止进大跑分；`T=0` 带随机 `uuid4` nonce 的小样本 `W4` 须逐 rep 核验 `raw.jsonl` 与 `phase_receipt`。
10. **辅助内核栈溢出（`272–1040 B`）在真实服务争抢下成倍放大（WI9.3a → WI9.3b 实证）**：`coupled_verify_stage2`（`float prob[256]`, `1040 B`）、`selector_finish_position*`（`uint order[32]+float sub_prob[32]`, `272 B`）与 `selector_topk_*`（`scores[32]/ids[32]`, `272 B`）在孤立微测仅 `0.02–0.07 ms`，但在真机 `15+ GB/轮` 权重流 + `B=4` 缓存争抢下造成严重隐性开销。将其清零至 `0 B`（`tid==0` 迁至 `threadgroup` 结构体 / 复用已失活 `tg_values`，per-thread top-k 用 `worst_s/worst_id` 标量寄存器在独占全局输出原位维护）后，`W2_EXTRA` `sse_gap_p95` 从 WI9.2 `26.66 ms` → WI9.3a `25.85 ms`（`-0.81 ms/round`）再降至 WI9.3b **`25.02 ms`**（再降 `-0.83 ms/round`，累计 **`-1.64 ms/round`**），同时将 `B=4` 并发聚合解码推高至 **`311.14 tok/s`**（`CONC_EXTRA` 稳态 `312.46 tok/s`）。改动任何 `.metal` 后强制跑 `--libs <lib> --strict-all-psos` 与 `--discover-all`。
11. **无屏障微测、`14.3 KiB` SMEM 占优率陷阱与 Metal 4.0 MPP 跨库隔离**：① 改 `SK` 不保 `0-ULP` 时，`concat4 sk8->sk2` 无屏障微测虽快 `-0.21 ms`，但逐层 barrier `hw_counter_probe` 因 Q8 `N=48` 尾波反慢 `+0.046 ms` 且拉歪 `c16 PPL`（`7.255 -> 7.304`）；② `8-SG bn32_sk8` 翻倍 TG SRAM 至 `14,336 B` 减半占优率反慢 `3.26 -> 3.99 ms`，守 `7,168 B` 4-barrier 即达 `984–1009 GB/s`；③ 旧 Metal 15.0 文件不能编 `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`，NAX 核须放在已加载的 `-std=metal4.0` 库并保持独立 `splits`（`WN=2, TD=4, 256t, 8192 B -> 0 B spill, 4.92×` 胜过 `WN=1 126 GPR / 368 B spill`）。
12. **洁净 `HOME` `.ips` 漏查、弱种子 `T=0.6` 信号提取与单测结构体对齐**：跑 `HOME=/tmp/m5u_clean_home` 时须显式统计 `/Library/Logs/DiagnosticReports/*.ips` 与 `/Users/<user>/Library/Logs/DiagnosticReports/*.ips`（禁写 `~`）；无种子 `T=0.6` `pt0` 单样本波动 `±10–25 tok/s`，应重点追踪 `W2_EXTRA sse_gap_p95`（6 样本中位）、`W4_SPLIT`/`CONC_EXTRA` 3-rep 中位数及 `hw_counter_probe --mode all`（注意 `--mode model` 不填 `profiles` 段）；并保持 `p03_selector_tests.cpp` 等单测结构体与 `.metal` 完全一致。
13. **XML 标量工具参数缓冲导致百毫秒级 `W3 max_gap` 抖动（Qwen4 Stage 9 `T2` / `WI9.1b` KEEP 实证）**：
    - `QwenXmlParser` 对非字符串标量参数（`integer/number/boolean` 如 `<parameter=start_line>1</parameter>`）落入 `ActiveParam::Buffered` 等待闭合标签与后继标签前缀（约 10 tokens ≈ `106–118 ms`），表现为客户端 SSE 周期性百毫秒级 `max_gap_ms`；与前缀保存无关（`prefix_mutex <= 0.003 ms`，`T12` `1.95s` TTFT 另系 `tools=None` 缓存失配）。
    - **已验证方案（`WI9.1b` KEEP，`OMLX_M5_DISABLE_Q4_S9_STREAM_XML_TOOL=1`）**：新增 `ActiveParam::StreamingScalar`（`<parameter=key>` 即吐键、`</parameter>` 即吐标量 JSON 值不再等后继标签）、`begin_streaming_function` 立即吐 `"{"` 配合 `param_prefix()`，并将 `check_after_param_close` 缩至 `<param`/`</func`/`</tool` 后，`W3` `max_gap_ms` 与 `tpot_p95` 从 **`117.13 -> 70.61 ms`**（`w3_extra` `110.95/126.22 -> 70.15/70.42 ms`、`11/11` 工具全通，超越 `Splash 95.48 / 73.88 ms`），剩余 `58–70 ms` 为不可见 XML 分隔标签本身边界。
14. **采样 / 校验 / Router 核全库 0-Spill 收口范式（Qwen4 `WI9.4a` `KEEP` 实证）**：
    - 除预填充 NAX 核外，采样与路由器核中带运行期下标的线程局部数组（如 `target_verify_gpu` 的 `values[64]/ids[64]/distribution[64]/raw[64]/order[64]`、`position_sampling` 的 `float prob[256]`、`vocab` 的 `float probabilities[256]`、`qwen_ar_sample` 的 `ids[64]/values[64]/probabilities[64]`、`moe_route_probabilities` 与 `qwen_forward` router 的 `bool taken[]/g_keep[]`）会触发 `16–1296 B` stack spill，在 `--libs <全41库>` 审计中暴露 `38` 条违规。
    - 统一收口手法：① 独占全局输出片原地插入排序 + 标量寄存器缓存最差元素（`target_topk_*`）；② 单 simdgroup / 单行 TG 的中等暂存数组迁 `threadgroup` 并显式检查 `staticThreadgroupMemoryLength <= 16384 B`（`position_sampling`、`target_verify_select`、`router`）；③ 别名复用生命周期已结束的 `threadgroup` 缓冲区（`vocab`: `probabilities = top_values`）；④ 小上限 bool/flag 改 `uint` 位掩码；⑤ 单线程无 TG fallback 核改无局部数组多趟寄存器迭代（`qwen_ar_sample` 3-pass）。落盘后 `41 libs / 2,991 kernels / 5,982 PSOs` 严格位全清至 `0 B spill`（`11/11` CTests + `6/6 MTL_SHADER_VALIDATION=1` PASS，`4K PPL` `0` 漂移），并实测推高 `conc_extra B=1`（`273.92 -> 301.83`）与 `Conc B=8`（`59.96/436.14 -> 68.32/506.70`）。
15. **已证伪边界：`B=1` `defer_commit_chain` 5-ICB 串行合并负收益于异步 `in_flight_commit_`（`Q27B Phase 6B-1` & `Qwen4 WI9.4b ROLLBACK` 跨模型实证）**：
    - `in_flight_commit_` 通过 `replay_icb_async` 在 `B=1` 轮尾异步发射 KV 提交（`~0.10 ms`），使其与 SSE token 发布及下轮 `SpecController` 主机准备天然重叠；将其改用 `deferred_commit_icb_` 合并为下轮 `5-ICB` 同步批虽压低 `sp_commit`（`0.021 -> 0.002 ms`）与 `sp_verify_queue`（`0.178 -> 0.097 ms`），却把 `sp_commit_gpu`（`0.104 -> 0.249 ms` / `W2 0.090 -> 0.197 ms`）拖入关键路径。
    - `Qwen4-35B-A3B WI9.4b` `PT=1` 配对实测净慢于原异步基线（`W1 sp_interval 10.886 -> 10.925 ms, 350.56 -> 349.44 tok/s`；`W2 9.330 -> 9.357 ms, 321.99 -> 310.44 tok/s`），与 `Qwen3.8-27B`（`26.15 == 26.15 ms`）跨模型一致——保持 `async in_flight_commit_` 默认启用，勿强合 5-ICB。
16. **L1 `elastic=auto` UMA 膨胀与 `hw_counter_probe` 默认 `BFloat16` 线性模式暗坑（`Flash-Next Step 6-0` 实证）**：
    - `ninfer-metal-serve` 打开 L1 弹性前缀缓存（`elastic=auto`）后，连续长矩阵压测（`Prefill 512..128K + W1..W4 + Conc`）会使驻留 KV 从 `16 GiB` 扩张占用主机空闲内存（实测 Peak UMA 由 `141.63 -> 163.10 GiB` 并伴随 `W4/B=1` 噪声波动），因此做算子/控制器受控 `Gate` A/B 时**必须显式加 `--prefix-cache-elastic-max-gb 0`**（严控 16G 下回落至 `138.65 GiB`、`W1=253.79 / W4=182.97`）。
    - `omlx_m5_hw_counter_probe --mode model` 默认将 `PrefillLinearMode` 设为 `BFloat16`（W4A16，`Flash-Next 8K=1683 ms / 4864 tok/s`）而非 `--prefill-linear-mode w4a8`，因此测 W4A8 预填环境变量（如 `OMLX_M5_W4A8_MOE_FORCE_BM`、`W4A8_DOWN_PROJ`）时，在 `hw_counter_probe` 下不会触发 W4A8 路径——W4A8 Prefill 灵敏度必须直接用 `ninfer-metal-serve --prefill-linear-mode w4a8` 验证。
17. **几何通用 Metal 4 融合核禁忌残余单模型点锁死（`Flash-Next WI6.2 KEEP` 跨模型收割规律）**：
    - 凡已按 `(p.h, p.rank, p.streams, p.padded_n)` 参数化并在 `omlx_m5_*.metallib` 完成 `0 B spill` 编译的 Metal 4 融合核（如 `w4a8_nax_qwen4_up_mix_a8_bm32_bn64_bns16`，Q8 `114 GPR` / MIVFP4 `108 GPR`, `7,168 B TG`, `0 B spill`），Host 侧门控严禁残留 `h == 2048U && config.num_experts == 256` 类单模型点相等锁死——应改为校验几何整除与缓冲区不变量（`rank % 64 == 0, h % 64 == 0, streams == 4, padded_n == w, custom_hc_in.buffer != hc_up.buffer`）并配逐模型独立退避开关。在 `Qwen3.8-Flash-Next`（`H=2560, R=320, E=512`）解锁 `up_mix` 零 `.metal` 修改即收割双几何 `100/100` `0-ULP` 与 `4K..128K` `+0.98%..+1.37%`（`128K +1.07% / -222.7 ms` 越过 `6,005 tok/s`、`Passkey 9/9`、`0` 额外 UMA）。
18. **`Q4_ZRAM N32 lm_head` 的 `BM=8 (77 GPR)` vs `BM=16 (104 GPR)` `SK` 分叉定律（`Flash-Next WI6.3 ROLLBACK` 实证）**：
    - 不可把 `BM=16`（`104 GPR`, `sk4` 需 `6,144 B` SRAM）下的 `sk4 -> sk2` 减并发技巧（`Qwen3.8-27B WI9.3a`）直接平移至 `BM=8`（`77 GPR`, `sk4` 仅 `3,072 B` SRAM）：`BM=8` 在 `K=2560, V=248320` 上需靠 `sk4`（`128 thr/TG`, 4 线程束跨 `40` 组隐藏 DRAM 延迟）饱和 UMA 至 `1,070–1,082 GB/s`（`iso_p50 = 0.3306–0.3340 ms`）；切至 `sk2`（`64 thr/TG`）反慢 `+4.8..+8.2 us`（`1,051–1,061 GB/s`），切至 `sk1`（`32 thr/TG, 0 B SRAM`）更暴跌至 `964–1,011 GB/s`（`+21.2..+40.2 us`），必须保留 `BM=8 sk4`。
19. **Solo `can_chain_spec` 合成 `sp_draft_gpu` 归因法则 & `DFlash2 GQA=4 T<=8` Apple10 NAX Split-KV 定律（`Flash-Next WI6.4a KEEP` 实证）**：
    - **合成遥测陷阱**：在 solo 链式投机（`can_chain_spec == true`, `native_backend.cpp:11416-11447`）下，多个 ICB 合并为单次 `replay_icb_batch`，`sp_draft_gpu` 由合成启发式 `min(ema_draft_base_ms() + 0.030*k - 0.30, avail_gpu_ms*0.45)` 填充而非 GPU 直测，真实草稿节余会全部落入 `sp_verify_gpu` 与 `sp_interval`。评估 DFlash2 内核收益必须盯固定 `k`（`probe=0`）的 `tot_gpu` 与 `sp_interval`，并用 `OMLX_M5_DISABLE_SPEC_CHAIN=1` 拆链直测 `sp_draft_gpu`。
    - **`DFlash2 GQA=4 T<=8` NAX Split-KV**：`draft_attention_gqa_t8_nax_split_core<4u>`（`128 thr/TG`, `4 SGs`, `4,096 B` TG SRAM, `122 GPR`, **`0 B spill`**, `splits=15` -> `120 TGs = 1.5×80c`）将 `4 Q × 8 tok` 紧凑装入 2 对 `Frag16x16` 并单次读取/共享 K/V（较 `gqa4_t4_split` 再砍 `2×` KV 读取），实测 5L 冷 DRAM（`167.8 MB`）快 `-0.1993 ms`（`0.3265 -> 0.1272 ms`, `2.57×`），拆链直测 `sp_draft_gpu -237.8 us`（`-13.43%`），链式 ABBA 固定 `K=7` `tot_gpu -135.0 us` / `sp_interval -159.5 us/round`。
20. **Metal 4 `matmul2d_descriptor` `M/N % 16` 硬约束 & 小矩阵多组调度边界（`Flash-Next WI6.4b ROLLBACK` 实证）**：
    - Apple10 Metal 4 SDK（`MPPTensorOpsMatMul2dImpl.h`）静态强校验 `(descriptor.m % 16) == 0 || (descriptor.n % 16) == 0`；在 `M <= 8`（`BM=8`）场景无法通过 `BN=8` 把小 `N`（如 `640`）强拆成 80 个 TG。退一步用 `n16_sk8`（`41 GPR`, `7,168 B` TG SRAM, `0 B spill`）融合 `DFlash2` `10× conv_proj + conv_vec4` 后，10 层冷 DRAM（`163.8 MB`）实测仅从 `0.1231 -> 0.1024 ms`（`n16_sk4` 反慢至 `0.1401 ms`），合计仅省 `0.0207 ms < 0.025 ms` 门槛且增加 `32.7 MB` UMA 占用——`<= 33 MB` 小矩阵群融合应严格卡住 `0.025 ms` Phase A 准入线避免低效维护复杂度。
21. **双 Die UltraFusion 禁忌用 `coherent(device) + seq_cst` 跨 TG arrive-last 换硬件 Compute Barrier & `hw_counter_probe` 桶对照暗坑（`Flash-Next WI6.5 ROLLBACK` 实证）**：
    - 在单 ICB 内，硬件 Compute Barrier 配合两个 L2 常驻超微 dispatch（如 `route_e512_only_bt` + `shared_swiglu_fwht_from_gu_bt`）每层总代差仅 `~2.0–2.5 us`；将其并入 `112+` TG 上游巨核通过 `device coherent(device)` 存储 + `atomic_thread_fence(seq_cst, device)` + 跨 Die `atomic_fetch_add(acq_rel)` arrive-last（即便仅 `65 GPR`, `0 B spill`）强行省 `-2 disp / -1 bar`，在双 Die UltraFusion 一致性域下每层净开销高达 `~6–8 us`（`48L` 合计反亏 `+0.176..+0.302 ms`）。**凡可通过硬件 barrier 在 L2 驻留衔接的微小后继，严禁为省 1 次 ICB barrier 改用全网 coherent atomics。**
    - **工具暗坑**：`hw_counter_probe --mode model` 调用 `profiles`（仅含 `{1,2,4,8,...}` 非投机桶，导致 `--verify-tokens 5` 被装进 `cap=8` 产生表观 `+2.33 ms` `M=4->5` 悬崖），而真实线上投机 `verify_profiles`（`qwen_forward.cpp:2568`）已预编精确 `{1,2,3,4,5,6,8,12,16,24,32}`（`M=5` 已命中 `cap=5 + r2_1pass`）。审计 `M` 阶梯跳变前须先核对 `verify_profiles` 容量表。
22. **`GQA=12 QSA Split-KV` 的 `M<=4 16-SG` vs `M=5..8 4-SG + Token-First GridOrder=2` 分段调度定律（`Flash-Next WI6.6a KEEP` 实证）**：
    - `GQA=12` (`HD=256`) 的 `16-SG`（`512 thr, 50/45 GPR, 13,552 B SRAM`）与 `4-SG`（`128 thr, 108/106 GPR, 13,504 B SRAM`）在多 token 验证下存在清晰硬件交界点：`M<=4`（`240 TGs`, 每 TG 处理长 split）由 `512`-thr `16-SG go0` 占优（`M=4` 胜 `+11.5..+34.5 us/12L`）；进入 `M=5..8`（`320 TGs`）后切回 `128`-thr `4-SG` 可消除 `512`-thr 组内 barrier 与尾部排队（`M=6/8` 单换 `4-SG` 即降 `-84..-122 us`），叠加 `GridOrder=2`（`g.x = token, g.y = split * kvh`）让同一 `(split, kvh)` KV 切片的 `M` 个 token 聚拢同 Die L2 复用量化 KV，使 `Affine4 planar` 再降 `-10..-28 us`（Cold-SLC 12L `M=5/6/8` `-58 / -135 / -112 us`，`0 B spill`；`BF16` 保持 `4-SG go0` `-36 / -102 / -60 us`；`16-SG go2` 无增益已剪除）。实机 ABBA 固定 `K=7` `W1`（`n=23`, 零重叠）实测 `sp_verify_gpu -107.4 us (-0.65%) / tot_gpu -108.8 us / sp_interval -69.9 us (med -98.2 us)`。
23. **GDN `verify_t8` 在 `51 GPR / 8.8 KB TG SRAM` 下已占用率饱和，砍半 TG SRAM 零收益且 `s16` 放大 Phase 1 冗余计算（`Flash-Next WI6.6b ROLLBACK` 实证）**：
    - 当单 TG 已维持在 `51 GPR, 128 thr, 8,784 B TG SRAM` 时（如 36L GDN `verify_t8` `s8_mega`），M5 Ultra 占用率已吃满：将 TG 状态缓冲从 `f32` (`8,784 B`) 压缩至 `bf16` (`4,432 B`) 仅带来 `-1.0..-3.7 us` 波动（`M=2/4` 反而慢 `+0.4..+1.8 us`），36L 整层仅耗时 `0.345..0.618 ms`；同时若把 split 从 `s8` 翻倍至 `s16`（`768 TGs, 2 rows/SG`），Phase 1 每个 TG 都要重复执行 `Q/K conv1d`、`L2-norm` 与原子到达屏障，导致 36L 延迟随 `M` 线性恶化 `+22.5..+175.4 us`（`M=8` 从 `0.6178 ms` 退化至 `0.7932 ms`）。不要对低耗时低 GPR 的 mega-GDN 强行减半 TG SRAM 或过度切分 split。
24. **80 核 Apple10 上 `bucket_512` 单 TG 8 线程串行瓶颈与 `1tg256` / 3-Pass `par64` 无损并行分桶定律（`Flash-Next WI6.7 KEEP` 实证）**：
    - `omlx_m5_moe_bucket_512_bm64` 仅发射 1 个 TG 且仅 8 线程活跃（`if (tid < 8u)`），在 80 核 M5 Ultra 上形成严重的 `Amdahl` 串行瓶颈——48 层单分桶即耗去 `9.45 ms (T=516) / 18.12 ms (T=997) / 46.35 ms (T=4096) / 93.52 ms (T=8192)`；且切碎为 `BM=16/32` 反而撕裂重尾热点专家权重。
    - 对严格逐行独立且归约顺序固定（`int8×int8->int32`）的 `swiglu_bm64` + `down_scatter_bm64`，只需通过 **TG-local `threadgroup atomic_uint` 并行直方图/散列**（`cap<768` 用 1-TG 256 线程 `1tg256_bm64` `19 GPR, 4,176 B`；`cap>=768` 用 `par64` 64-TG × 256 线程 + `130 KiB` `bucket_scratch`，`8/12/11 GPR`, `0 B spill`），在保持 `totals/experts/valid/padding` 位精确下仅重排同一专家内行顺序，即可在实模实现 **`0-bit` SHA-256 / `0-ULP`（`max_abs_diff = 0.0`）**，并实测把 48L 分桶压至 `0.56–0.93 ms`（`T=8192 moe_mlp -24.82% / -164.62 ms`，端到端 `≤512 +5.35% / 4K +13.54% / 16K +10.35% 7,022 tok/s / 128K +7.49% / W3 p50 -6.15%`）。
    - **校验注意**：`MTL_SHADER_VALIDATION=1` 在 Apple10 上对含 `matmul2d` `compact32` 的下游 W4A8 MoE 核存在 `<0.01%` `.w=0` 注入抖动（未改动基线 `OFF_vs_OFF2` 亦会触发），故应同时在洁净下严测 `memcmp == 0` 且对孤立分桶核单独做 `MTL_SHADER_VALIDATION=1` 50× 位精确压测。
25. **`M=9..16` 四路清障与 `M=12` `v4_bt` vs `moe_nax` 锐利交界、L1 `pooled[]` `16,384 B` SRAM 对齐、及 `"seed != 0"` 静默禁打包暗坑（`Flash-Next WI6.8a KEEP / WI6.8b SKIPPED` 实证）**：
    - **`QSA bt16` `16,384 B` SRAM 红线**：`qwen4_index_bt16_shared_scores*` 若额外保留 `tg_new_pv[5*128]`（`+1,280 B`）将达到 `17,664 B > 16,384 B` 导致 `1 TG/core` 失速；应传入 `MaxNewSlots=0u` 并在 TG 0 发一次 TG-local `threadgroup_barrier(mem_threadgroup | mem_device)` 后直接从 L1 常驻 `pooled[]` 读回尾部 `<=5` 槽位，严格压进 **`16,384 B`（`41–51 GPR, 0 B spill`）**。
    - **陡峭 `E=512, k=10` MoE 的 `M=12` 锐利交界与 `Probe 6-6` `W1` 物理天花板**：联动消除 `96× HC bm16`（`84 GPR, 15,360 B`）、`36L GDN t16`（`83 GPR, 8,784 B`）与 `12L QSA bt16/go2` 覆盖 `M=9..16`（`T=9/12/16` 全呈 **0-bit SHA**），并将 `MoE v4_bt`（`shared_down_bm16`）**严格限幅于 `M=9..12`**（`M=9 -11.30% / 18.322 ms`、`M=12 -7.05% / 20.607 ms`），`M=13..16` 交还分桶 `moe_nax n32_sk4`（凭专家行汇聚在 `M=16` 跑出 `18.60 GB / 15.572 ms = 1,194.3 GB/s`，反超 `v4_bt` `+1.542 ms`，全步 `22.643 ms / -9.42%`）；因 `E=512, k=10` 活跃字节（`10.13->14.53->18.60 GB`）锁死物理下限 `20.61–22.64 ms > 18.5 ms` 门槛且 `W1` 仅 `27.5%` 轮次触顶 `K=7`，**`WI6.8b (K=11/15)` 依 `Probe 6-6` 数学上限直接 `SKIPPED`**，而 **`WI6.8a` 直接兑现并发 `Conc B=4 +8.40%` (`det_b3 +11.41%`)**。
    - **并发打包基准暗坑（`use_verify_parity_t1()`）**：OpenAI `/v1/chat/completions` 若传显式 `"seed" != 0` 会置位 `task->use_verify_parity_t1() = true`（`native_backend.cpp:6067`），静默强制 **`packed=0`** 退化为独立槽批复放（`2 × 16.6 = 33.3 ms`）；测 `T=0.0` 确定性并发 `packed=1` 须**省略 `"seed"`** 并用 `B>=3`（`B=2` 常运行于 `4+4=rows=8`）确保命中 `rows=12..16`。
26. **新隔离 worktree 卸载无 `cargo` 远端机时的 `libmiv_gateway.a` 静默旧版假失败（`Flash-Next Final Gate 6` 实证）**：
    - `serve/CMakeLists.txt:106-108` 在远端主机无 `cargo` 时静默回退链接预编译 `serve/rust/miv-gateway/target/release/libmiv_gateway.a`（`target/` 被 `.gitignore` 忽略且常规代码 `rsync` 常排除 `target`）。当并行隔离 worktree（如 `perf/flash-next`）同步到远端 `10.10.10.2` 并针对新版 `serve_e2e_tests.cpp` 编译时，若远端仍残留旧提交（如 Dec 7 `215.5 MB`）预编译 `.a` 而未先在**同一 worktree** 本地运行 `cargo build --release --offline` 同步 `.a`（勿借用主仓含未提交改动的主干 `.a`），会导致 `#107 omlx_m5_serve_e2e` 在 malformed `function_call.arguments` 上报错 `400 process_messages_failed`。在 `perf/flash-next` 本地编好匹配 `.a`（`220.2 MB`）并 `scp` + `touch` 重链后 `#107` 立即通过（`12.53s`）。
27. **异构多题套件（`W1`）扁平总中位数截断失真陷阱（`Macro-Mean` 准则）**：
    - 同题重复测试（如 `Prefill` 同长 2 次、`Conc B=1` 同题 10 次）宜取中位数过滤抖动；但 `W1` 包含 `4` 道接受率分化 `50–60 tok/s` 的异构题目（每题 `2` 次共 `8` 样本）。直接对扁平 `8` 样本取总中位数会落在慢题与快题之间的断层边缘，完全丢弃高 `AL` 题的领先优势（例如 Stage 6 Stage 1 扁平中位 `246.91` 看似低于 Splash `252.79`，但真实算术均值 `252.15` 已超过 Splash `251.25`）。`bench_3way_showcase.py` 的 `W1` 主口径统一为**先按 `prompt_id` 取中位再求均值（`macro_mean_of_prompt_medians`）**，并附带 `median_decode_tps` 兼容查阅。
