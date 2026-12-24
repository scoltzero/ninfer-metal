---
name: m5ultra-squeeze
description: >-
  Antigravity one-shot autonomous workflow for Apple M5 Ultra (80-core Apple10 NAX,
  1,100 GB/s UMA, Dual-ANE, 256 GiB) model bring-up, zero-rework optimal .miv
  transcoding, multi-variant & full-stack MIV.app/Release packaging, full-roofline
  kernel & speculative-decode squeezing (AR, MTP/DFlash2, Prefill, 2K-270K long
  context & Thinking ON temp=0.6 multi-turn), and standardized final benchmark
  reporting. Use whenever the user gives a target model (model card, HF/ModelScope
  URL, BF16/FP8 dir, community quant, or legacy .miv) to port, transcode, optimize,
  squeeze, package, or benchmark on M5 Ultra.
---

# M5 Ultra One-Shot Squeeze (`m5ultra-squeeze` · Antigravity Swarm Adapter)

> **跨 Agent 通用主源说明**：通用无平台绑定的标准 Skill 位于 [`skills/m5-silicon-squeeze/SKILL.md`](../../../skills/m5-silicon-squeeze/SKILL.md)（已通过相对符号链接平行挂载至 `.agents/skills/m5-silicon-squeeze`、`.claude/skills/m5-silicon-squeeze` 与 `.codex/skills/m5-silicon-squeeze`，适用于 Antigravity / Claude Code / Codex 及其他 Agent）。本目录为 Antigravity 原生 `swarm` 协作模式增强适配层。

> **原生 Swarm 自动解锁指令（强制首步执行）**：
> 当本 Skill 被激活时，主控 Agent **无需等待用户手动输入 `/swarm`，必须立即调用原生 `swarm` 工具**：
> 1. 先调用 `swarm(action="models")` 获取当前会话实时可用模型列表；若主控模型低于 **Tier 0**（见 §3），先调用 `swarm(action="model", model="<tier0_model>")` 原地自切；
> 2. 调用 `swarm(action="title", title="M5 Ultra Squeeze: <ModelName>")` 为本次 Swarm 命名；
> 3. 严格遵循 `swarm_pane` 规范，在拉起首批 Worker 后立即写入并维护 `<appDataDir>/brain/<conversation-id>/.system_generated/swarm/plan.json`（`goal.title` 4–8 词、`goal.line` ≤12 词、`tasks` 映射各 worker 职责、`threads` 按交付物分组而非按人分组、仅在增删 worker 或变更目标时重写、严禁把状态/阻塞写进 `plan.json`）；
> 4. **每次面向用户的回复末尾单独一行附 `open_board` 链接**（例如 `[打开 Swarm 协作面板](open_board)`），全自动闭环推进直至四大终极成果全部落地。

> 遵循 `ponytail`（full 模式）与 `stop-that-shit`：优先复用仓库现有实现，写最少的新代码，绝不添加无人要求的保护层、冗余包装或重复验证循环。硬件实测物理法则见 [apple10_m5ultra_laws.md](./references/apple10_m5ultra_laws.md)。

---

## 0、按架构分域加载路由表（防用错 & 防上下文截断）

**请先按目标模型 `num_experts` 识别作用域，再按需读取对应参考文档（严禁把 MoE 与 Dense 专属经验混套）：**

| 作用域标签 | 适用判定条件 | 必读文档 / 禁止混用说明 |
|---|---|---|
| **`[通用 / ALL]`** | **全部模型必读** | 本文件 `SKILL.md` + [references/apple10_m5ultra_laws.md](./references/apple10_m5ultra_laws.md)（含单流 `B=1` 16-Row 混合推测树、`3..64`-gram 在线 `TreeSuffixAutomaton`、`LookupAgreement`、无损 `Tree Option A`、`in_thinking_phase_/saw_thinking_phase_` 宽度控制与 `tree_selector_top_k >= sample_top_k`） |
| **`[仅 MoE / MoE-ONLY]`** | `num_experts > 1`（如 `Qwen4-35B-A3B`、`Qwen3.8-Flash-Next`、`DeepSeek`） | 加读 [references/moe_squeeze_playbook.md](./references/moe_squeeze_playbook.md)（专家分桶与路由调度；**不锁死 MoE 于线性 `K<=7`，低熵单流同样可评测 12/16-Row 混合推测树**） |
| **`[仅 Dense / DENSE-ONLY]`** | `num_experts <= 1`（如 `Qwen3.8-27B` / `8B–32B` 稠密模型） | 加读 [references/dense_squeeze_playbook.md](./references/dense_squeeze_playbook.md)；**严禁把 MoE 的高熵线性缩 `K` 规则套到平缓 Dense 验证上** |

| 真实物理差异 | `[仅 MoE / MoE-ONLY]` | `[仅 Dense / DENSE-ONLY]` |
|---|---|---|
| **投机深度与树形** | 多流 `B>=2` 独立请求唯一活跃专家按 $U(M)$ 膨胀；**单流 `B=1` 不再被锁死在线性 `K<=7`**——低熵段（`W1` / `W4` / `</think>` 后正文）同样可评测 12/16-Row 混合推测树 + `TreeSuffixAutomaton` + `Tree Option A`（利用 `M>=9` 分桶 `moe_nax` 与树内兄弟前缀局部性使 $U(M_{\text{tree}}) \ll U(M_{\text{independent}})$），仅在高熵 `<think>` (`T>=0.50`) 按实测 `M` 斜率 vs `AL` 收窄树宽 `w=4..8` 或切动态 `K ∈ {3,4,5}` | `M=2..16` 每块仅读权重 `1×`（`M=2..8` 仅 `+3.5%`）→ `B>=2` Packed 与非树线性路径守 `K=7`；**`B=1` 单流极限走 16-Row 混合推测树（`DFlash2` + `3..64`-gram `TreeSuffixAutomaton` + `in_thinking_phase_/saw_thinking_phase_` `w=8/w=16` 双宽切换 + `Tree Option A`）** |
| **草稿选型与算子** | 小隐层 MoE（`H=2048..2560`）伴生草稿体积仅 `~400–740 MiB`（`Q8 -> MIVFP4` 仅省 `~120–220 MiB ≈ 0.1–0.2 ms/轮`，易被 4-bit `AL` 精度损失填平）→ **推 `DFlash2-Q8 W8A16`**；`T=1` 拆 `routed_only_t1` + `shared_only`；重尾 `E>=512` Prefill 保 `BM=64`（**按桶样本数动态异构 `BM=64` 热桶 + `BM=16/32` 稀疏尾桶仍可证伪**） | 大隐层（`H>=4096`，草稿 `Q8 > 2 GiB` vs `MIVFP4 ~1.27 GiB`）每轮省 `~800+ MiB`（`~0.65 ms/轮`）全面压过微弱 `AL` 损失 → **必做 `DFlash2-MIVFP4` vs `Q8` 双轨 Pareto**；ZRAM 用无阻塞并行 `uint2`、48L GDN 默认 `FP32`（动态缩放 16-bit 仍可证伪）、`8-SG r6/r16` + `8K concat4`、`M=16` 层融合 |

---

## 一、默认硬件环境与安全红线（经环境变量或调用参数配置）

| 参数 | 默认值 / 环境变量 | 备注 |
|---|---|---|
| 本地开发仓库 | `<repo_root>`（当前工作区） | 本机仅做源码编辑与轻量同步（及远端缺 `cargo` 时的 `miv-gateway` 静态库构建）；核心代码尊重当前工作分支不强切覆盖；**未经用户明确要求严禁 `git push`** |
| 远端 M5 Ultra | `${M5_TARGET_HOST}`（可选；为空时默认本机执行；SSH 需免密并**强制加 `-o ServerAliveInterval=10 -o ServerAliveCountMax=3`**，长脚本走 `scp` + `nohup` 落盘） | 36 核 CPU + 80 核 Apple10 NAX + `1,100 GB/s` 带宽 + Dual-ANE + 256 GiB UMA；**重度 C++/Metal 编译、全量 `ctest` 与打包默认卸载至目标机执行（与跑分窗口严格串行）** |
| 远端隔离工作目录 | `${M5_REMOTE_WORKTREE}`（如 `~/repo/omlx-m5-<slug>`） | 独立编译与实测，与线上生产仓库物理隔离；跑测试/基准强制加 `HOME=/tmp/m5u_clean_home` 隔离宿主机缓存与全局 `ninfer-metal.toml` |
| 新转码模型落盘 | `${M5_MODELS_DIR:-./models}/<Model>-MIVFP4e*` | 严禁写入或覆盖官方原始权重目录 |
| 临时实测端口 | `127.0.0.1:${M5_TEMP_PORT:-18080}` | 测完立即 `SIGTERM -> SIGKILL` 清理退出 |

**不可逾越的安全红线**：
1. **严禁**停止、覆盖、重启或改动线上运行的 `/Applications/MIV.app`（`:8080`）、生产仓库目录及原始官方权重目录。
2. 每次在 M5 Ultra 跑分前，强制运行 `./scripts/m5u_ctl.py --check-m5u-idle` 校验 `:8080`（CPU `< 5%`、`active_requests == 0`）、整机 GPU 无后台抢占（如本地 Worker）、且临时端口空闲。
3. 严禁修改、跳过或伪造任何精度/校验门禁。

---

## 二、四大终极运行交付物（缺一不可）

每次调用本 Skill 对目标模型 **A**（模型卡 / HF 或镜像链接 / 本地或远端 BF16·FP8 目录 / 社区量化版 / 存量旧 `.miv`）必须一次性兑现：

### 交付物 1：Encoder 先验对齐与可演进最优转码（Dry-Run Gated Optimal `.miv`）
- **先规划后转码，严禁因未核清张量/布局盲编第二遍**：先通过 [inspect_and_plan.py](./scripts/inspect_and_plan.py) 在 `< 50 ms` 零权重读取模式下走通 `packer/m5_artifact.py:resolve_source_plan` + `encoder/m5_mivfp4_quantize.py:plan_mivfp4_encode --dry-run`（必须清零报错后再读权重）。
- **编码前一次性修通并锁定已知最优物理布局**：
  - 官方张量命名对齐：无 `.weight` 后缀的 3D 融合专家（如 `experts.gate_up_proj`）、FP8 `_scale_inv`、SpinQuant $R_1^T$（单次 BLAS/Metal 矩阵乘）、多模态 `ModelComponent::vision` / `mtp` / `ple` 无损分区保留；
  - 芯片最优物理布局：MoE `(gate_proj, up_proj)` 共置（`--colocate-moe-gate-up`）、`BN=16` NAX 预切瓦（`--nax-pretile`）、高异常值投影局部 `FWHT-64`（`--fwht64`）、MTP HC 与极窄敏感投影（router/shared_gate/mla_q_a/mla_kv_a/ple_proj/qsa_indexer）自动 Q8 保护（`--keep-mtp-hc-q8`、`--hc-snr-fallback-db 18.0`）；Qwen4 HC 同层 `(input_mix_weight_down, input_mix_weight_up)` 必须**成对触发 SNR 回退**并在落盘前通过快核契约自检，杜绝单边混合 `(Q8, MIVFP4)` 破坏融合快核。
- **首遍直出 + 实证驱动的定向重排**：在 M5 Ultra 用 Metal/BLAS 加速编码器（`encoder/metal/` + `encoder/m5_mivfp4_quantize.py --closed-loop`）直接生成 `model.miv`，并通过 `omlx_m5_inspect_artifact --verify-payload` 与聚合 SQNR 门禁；若 Stage 2–4 运行时剖析发现真实的布局或敏感层瓶颈，允许基于实证执行**定向流式重排或 SNR 阈值调优重编码**（如 `P3` 重排）。

### 交付物 2：多版本一次性派生重排 + 全栈一次性同步打包
- **模型多版本派生/重排**：
  - 输入为存量旧 `.miv`、官方 FP8 或 MXFP4/NVFP4 预量化版时，免重跑漫长 `imatrix` 校准，走单次流式重排（复用 `tools/repack_qwen4_p3.py` 或 `encoder/m5_mivfp4_quantize.py --tier transcode`）；
  - 需多档位对比包（如 `MIVFP4e` 极限档 vs `MIVFP4`/`Q8` 档、完整多模态 vs `--strip-non-text` 纯文本档）时，复用同一次校准统计量一次性派生写出。
- **App 与 CLI 全栈一次性打包**：
  1. 用 `./scripts/m5u_ctl.py --audit-diff` 核对 `encoder/`、`packer/`、`miv/tools/` shim 与 `tools/` 脚本一致性，消除漂移副本；
  2. 执行 `miv-app/build-app.sh`（自动调用 `miv-app/ModelTools/stage.sh` 将最新 `m5_mivfp4_quantize.py`、`m5_artifact.py`、`m5_mivfp4_metal.py`、`libmivfp4_encoder.dylib`、`mivfp4_encoder.metallib`、全部推理 `.metallib` 与内嵌 `miv-gateway` 的 `ninfer-metal-serve` 封入 `dist/MIV.app` 并执行 `codesign --verify --deep --strict`）；
  3. 执行 `tools/build_m5_release.py` 完成 Mach-O dylib 零非系统依赖审计与 SHA-256 `RELEASE-MANIFEST.json` 归档。

### 交付物 3：M5 Ultra 全维度物理极限压榨（Full-Roofline Squeezing）
以 M5 Ultra 实测物理标尺（`1,100 GB/s` + 80 核 NAX + Dual-ANE + 256 GiB UMA）逐维压榨，**严禁半途收工**：
1. **`T=1` 纯 AR Decode**：核验 `ar_async_steps > 0`（防 `pld_needs_verifier` 误锁 `ar_pipe_[0..1]`，`ar_gpu_idle <= 5 us/tok`）+ GPU 端 `PositionCoupledV1` 反馈与 1-step 回退；消除 Launch、跨 Die ICB Barrier（`~8.5 us`/次）、低驻留尾波与重复在线 `FWHT-64`（前移入 `SwiGLU` 只算 1 遍），冲击 **Dense `85%–95%+`、轻激活 MoE `70%–85%+` 真实活跃字节带宽利用率**；
2. **原生 MTP / DFlash2 投机解码全链路（`T=2..16` Verify + Draft + `SpecController`）**：扁平化 Verify 调度（GDN Verify 合一、NAX 多路混合精度直出 + 内联 `FWHT-64`/`xsum`、`2-line L2/SLC` 转置 + `M=2..8` 共享 QSA 索引器/`8-SG` Split-KV（含无 `acc_hi` 搬运的 `8-SG r6/r16` 零溢出变体，在默认 `ExactNax` 下同样放行，且注意解锁 `T=1` GQA-8 防误落 `GQA-12` 慢核 + `<=2K` Dense 步 `AffineNaxSlice` K-Only 省 80% Indexer 投影 + `>128K` 4-pass 多 TG 分片直方图选块）、HC Apple10 NAX `BM=8` `80-TG <=62 GPR` 单核并行 `down_w + inject_w`（扩展至 `M<=32`；禁拆回 3-dispatch 多付 `+162` 次跨 Die barrier）、MoE 共享专家只读 1 遍、`r2_1pass` 减半 WG 读写及有界轮询 + `kChainedGivenUp` 接管无死锁 1-Dispatch Chained NAX MoE；禁在 `M<=8` 做多 pass 位图去重；**验证路径预算必守 Stage 9 实证规律：纯 dispatch `~0.4 µs`、空屏障 `~1.7–2.2 µs`、真实波次 `~3.9–5.6 µs`，探针收益在 16K 服务端可缩水至 `16%`（`9-4c`），改内核前先做冷态缓存 + SRAM 膨胀占用率敏感度预检**）；若有 `DFlash2DraftModel`（`BM=8`，先查上游对照真实抽头与 `is_causal`，优先升级长文/工具精调版草稿权重），配齐**零拷贝双段窄词表 Draft Head**（按 `bn=32` 预切瓦边界切分 `[0, prefix_n) ∪ [special_start, V)`，英文/代码/工具流直省 `-61.3%` `lm_head` 读取与零新增 scratch）及**默认开启的 Packed 增量不相交词表切片**（`S1B / Stage 5C`，微基准 `+8.42%..+38.77%`，温热 `B=4/B=8 +3.48%/+5.56%`），BF16 满 2048 窗口四件套压至 `~1.5 ms`，有 Q8 时先过 `Stage 6A` 同 seed `AL` 止损门再启用 **`W8A16` 三件套融合**（低算力 `B=1 M=8` 小草稿走 `W8A16` 即可，`total_m >= 32` 的 `Packed B>=4` 或大隐层多行草稿仍可对 `INT8×INT8 W8A8` 做冷 DRAM 实测证伪；`60–61 GPR` 省 `5× xsum`、`116 -> 78` disp，按上游模型卡核验预期 `is_causal` 布尔值再自动晋级）；**大隐层 Dense（`H >= 4096`，伴生草稿达 `1.27–3.59 GiB`）必做 `DFlash2-MIVFP4` vs `Q8` 双轨 Pareto 评测**——打通 `MIVFP4` `5L-KV`（显式 `allow_large_mivfp4=true`）+ Packed `B>=2` `5layer_offset` 融合 + 并行 `uint2` `zram_swiglu64_fwht`（`sel_t <= 32`）后，草稿减半省 `~806 MiB/轮`（`0.81 GiB` UMA）端到端胜出 `Q8`（**小隐层 MoE 因草稿本就仅 `~400–740 MiB` 且经 `DraftAhead` 隐藏后暴露带宽极小，实测 4-bit `DFlash2-FP4e` `AL` 退化吞噬省时净亏 `-10~-12 tok/s`，故铁定锁 `DFlash2-Q8`**）；**全架构通用单流 `B=1` 16-Row 混合推测树**：`DFlash2` + `3..64`-gram 压缩反向前缀树 PLD（`S5A`，较旧 `sets10/6/5/4+SAM` 省 `6.65×–7.71×` 内存） / 在线 `TreeSuffixAutomaton` + 4 档 `LookupAgreement` + **真 BPE + Goodput 门控的确定性语法链跳过 DFlash2 打分（`S5B`，`json_schema/tool_pinned -4.8%..-9.2% wall`）** + **等调上凹包络前缀优先级（Isotonic Upper-Concave-Envelope Prefix Priority，严格保住 Option-A `ch=0..3` 前缀序且防止 `T=0.6` Gumbel 逆序把 `ch=1` 高概率子树压扁 `10×`；严禁在 `slope << 1` 并行草稿上对 `q_draft` 做 `top_p` 截断以免 `q_0>=0.95` 误杀 `ch=1` 兜底分支）** + **`DraftAhead` GPU 尾流水**（将 `[patch_icb, trunk_icb]` 紧接主验证 CB 异步排队，利用 `MTL4VisibilityOptionDevice` 设备端原地修补下轮 `anchor` 与抽头特征，消除 `92%` 轮间 Host 空泡达 `99.83%` GPU 占空比） + `in_thinking_phase_/saw_thinking_phase_` `w=8/w=16` 双宽切换（MoE 走历史提交节点在线逻辑回归拟合的零墙钟确定性 `VerifyBudget`） + `tree_selector_top_k >= sample_top_k` + 无损 `Tree Option A` 顺序残差拒绝采样 + GDN 下轮 prologue 延迟 `tape` 折叠 + 独立 `draft_attn_splits_w8`；**`B >= 2` 并批单 CB 投机链**（`PackedDraft -> packed_draft_to_verify_handoff -> PackedVerify -> PackedSelect`，消除并发中间 CPU 读回空泡）；配合 `B=1` 稳态单 CB **`Draft -> Bridge -> Verify -> Select`**（`32t handoff`、`top_k == 0` 放行；**注意 Qwen4 P2–P4 已升级为 `PleRowCache` 默认 `auto -> mmap` Q6 offload + Tree16 `mmap` 异步 PLE 重叠，不再强制常驻，opt-in 常驻开关 `OMLX_M5_PLE_AUTO_PROMOTE_RESIDENT=1`**）与 3 档动态相变温度（`0.65 / 0.4 / 0.2`，`<tool_call>` `<=0.25` 无损 Auto PLD 须从 `<think>` 预建索引）；在 256 GiB 充裕 UMA 上若 `affine4_g128` 在 `16K+` 拉低草稿对齐度，**`int8/fp8` 中间档 KV** 为可证伪优化项；
3. **Prefill 吞吐（`512..270K`）**：吃满 80 核 NAX（`W4A8` 全覆盖含 QSA `index_qk_proj`、Dense `>=192 GiB` UMA 放开 `8192U` 工作区 + Direct-Dest `W4A8 hybrid_concat4` `<=10 KiB` 兼容 `mivfp4+q8` 混编与 `N=48` 尾部、叠加末层 `L-1` 死行裁剪 [`S1A` + `last_layer_kv_only`]、`BM=64` 零 Q-SRAM NAX 索引器 [`S2A`, `gpr 76->61`]、单遍 Ballot Top-512 选块 [`S2B`, `0-bit` E 类保 `page_scores`]、浅/尾块 QSA `G=4` Split-KV [`S3B`, `c24..c128 -4.3%..-16.3%`]、`E=256/512` MoE 保 `BM=64` 基线 + 64-TG `par64` 并行分桶 [`S4`, `24.4×` 分桶加速 / `+4.03%..+9.02%` 预填；注意 `E=256` W4A8 `BM=32/16` 与双队列异构 `het32+64/het16+64` 及 P4 三项 `BM=64` 膨胀核已证伪] + 统一 `kloop32` MoE SwiGLU（`10,192 B` TG SRAM，`0 B` spill）/ `kloop16` / Biased-SWAR / `compact32` + `576U/768U` 桶 + **P4 2D `qwen4_ple_conv_prefill` + GDN Stage-2 `K_dv=8`（`Hv=32, cores>=64`）+ `t<=1024` `par16` 融合路由分桶 & `hc_inject` 并发 + `shared_expert` DAG 双波重叠 + Offload `trunk_pipe`（`num_pf_slots=1`）**、`E>=512` 上异构 `BM` 仍为可证伪点、大 UMA 无抢占时放开 `chunk=8192` + `inline_q4_scores`、GDN Chunked NAX、**精确 FP16/BF16 QSA `G=4` exact-union / `GQA-12 MMA` NAX 在默认 `ExactNax` 下同样放行而仅将近似 INT8 锁在 `Sage2`**、Dual-ANE 协同及非主干辅助子图交点验证）；`max_tokens >= 1` 统一走 post-TTFT 延迟前缀保存 + 同队列异步 UMA 状态拷贝；
4. **长上下文、滚动前缀、系统韧性与按需 UMA 收敛（`2K..270K`）**：消除长序列注意力/索引断崖，确保多轮 `rolling_prefix_cache`（含 `<1024` 与跨块边界）零前缀失配、L3 助手轮写入/查询统一规范化 + `l3_canonical_index_`（对标 Splash 1.7.7，先过 24 轮合成工具流 `24/24` 命中，再继续压榨 `W3 Claude Code` 实测仍存在的每轮 `~960–1,110` delta token 重算差距）、**`KvPagePool` 脏尾页增量 `patch_logical_range` + 原子 `O(1)` 记账**（`8×204K` Host batch-prep `<= 1 us`）、**内存墙下 `SharedPrefixCache` Active Resumed Junction 租约保活 + `~NativeTask()` 被取消长预填锚点抢救**（320 轮动态尾巴 `0` 丢锚）、**Layer-Major v3 `.kvsc` QSA `top_blocks=512` 稀疏 NVMe 恢复（`S7A`, `>= 96K`, 保持 Tree16，`256K` DF TTFT `-48.0%` / wall `-26.4%`）**、**10s 空闲白名单 Scratch 原地回收 + `mmap PLE` Layer-0 异步预取重叠（`S7B`, 空闲 `gfx -2.52..-4.77 GiB`, `mmap 16K +3.74%`）**、**仅 opt-in `--cached-states int8`（`S7C`, block-32 对称 `3.76×` 压缩、比 `copy_bytes` 快 `1.93×–2.24×`、GPU==CPU `0-bit`，默认严守 `exact`）**、原地 `1x` UMA Slab 替换无显存膨胀、ActKV/NVMe 分层无卡顿；**零吞吐损失四步按需 UMA 显存收敛**（① 副槽 `1..N-1` 热环外首次触达水位懒加载；② `index_scores` `16K->64K->256K` 分级步间扩容重绑 ICB；③ 检查点 `feature_history` 按 `min(pos, sliding_window)` 变长裁切 + `4 MiB` 小缓冲 Slab 粒度；④ 共享物理 KV Slab 低初始页水位启动 + 2 的幂次步间 GPU Blit 无损扩容与跨槽 `rebind_all_profiles`，注意预填分块节流必须按 `max_kv_pool_pages()` 而非当前 `physical_pages()` 计算空闲率）；
5. **`B=1..8` 多并发对称冷启动（按 `max_conc` 截断）+ 惰性并行 `B=4` 副槽构建（`min(4, extra_slots)`，逐 `(capacity, envelope)` 延迟编译 solo/split/tree ICB，`-250 MiB/槽`）+ 时间制成本模型竞争态预填切块（`S6A`, `decode_debt_ms`, 64-tok 对齐）+ 进行中前缀分叉挂载与 `>32 KiB` BPE 分段缓存（`S6B`, `B=4 32K 3.05×`, BPE `5.15×–5.51×`）+ `PleRowCache` Q4/Q6 默认 SSD Offload（`auto -> mmap`，Q6 默认 `hit 98.3%` 省 `~16.5 GiB` UMA + Tree16 `mmap` 异步重叠 + BF16 分级 `index_scores` `{16K..1M}` 省 `3.4–3.7 GiB` + Draft 期 `advise_rows()` 预取 + `B>=2` 异步 `stage_ple_packed` 重叠）/ ActKV SSD Offload 开关优化**：修复 `skip_initial_512_split` 单槽吃 `4096`、兄弟槽拆 `512` 并在固定下标队列中饥饿的非对称漏洞，统一同步过 chunk 0 并按最小 `offset_` + 轮转游标调度（并发评测必同查 `single` / `agg` / `e2e`，Qwen4 默认对比档位为 `Q6 auto offload`）。

### 交付物 4：标准化《M5 Ultra 性能压榨终验报告》与原始 JSONL 证据包
由 [run_final_report.py](./scripts/run_final_report.py) 驱动临时端口（`:18080`）真实 `ninfer-metal-serve` 流式服务（优先复用 `miv-app/BenchTools/benchmark.py`、`scripts/bench_m5ultra_prefill_matrix.py`、`docs/versions/stage1-stage2-sol-depth.py` 与 `docs/versions/stage1-stage2-sol-summary.py` 口径）产出 `final_report.md` + `single_turn.jsonl` + `multiturn_thinking.jsonl`，**强制包含以下四张完整成绩表**：

1. **表 1：物理 Roofline 达成率与阶段演进总表**
   - 模型总参、激活参数、活跃权重+状态字节、`effective_bpw`、聚合 SQNR；
   - 初始基线 → 各优化阶段（含外科子阶段 `Xb`）→ 终版的耗时（`ms/tok`）、吞吐（`tok/s`）与 **% of Roofline**。
2. **表 2：单轮全参数矩阵 Prefill & Decode 表**
   - 维度：输入长度（`512 / 2K / 8K / 16K / 32K / 52K / 128K / 256K–270K`，超过原生上限则测至上限并标注）× 并发度（`B=1, 2, 4, 8`，按 `max_conc` 自动截断）× 解码模式（纯 AR vs MTP/DFlash2 各 `k/d`）× 温度（`temp=0` vs `temp=0.6`）× 硬件开关（`W4A8` 开/关、PLE/ActKV **SSD Offload 开/关**、可选 `GDN FP16` 开/关）；
   - 字段：`TTFT (ms)`、`Prefill (tok/s)`、**`单流 Decode (tok/s)`**、**`合计纯 Decode (tok/s)`**（纯解码窗口，剔除冷预填 `TTFT`）、**`含预填 E2E (tok/s)`**（`total_out / wall`）、峰值 UMA 显存（`GiB`）；严禁随机白噪声 token ID 语料，须用连贯代码/技术文本 + `<= 8` token 唯一前缀 nonce（见铁律 14）。
3. **表 3：真实多轮会话仿真专项表（必测：`Thinking ON` + `temperature = 0.6`，`16K / 32K / 52K / 270K` 四大历史深度）**
   - 首轮冷建缓存 + 后续多轮携带 `<think>`/正文/工具调用增量续写；若原生最大上下文 `< 270K`，测至最大支持上限并显式标注；
   - 逐深度汇报：`restored` tokens vs `prefill_tokens`、`TTFT`（median / p95）、`max_gap_ms`、总体流式 `Decode tok/s`、**`<think>` 段 `tok/s` vs 正文/工具段 `tok/s`**、`temp=0.6` 下真实投机接受率（`accepted/proposed`）、`tok/round`、`verify ms/round`、多轮后 **UMA 显存增量与零泄漏/零异常驱逐判定**。
4. **表 4：无损精度、长上下文针寻与 A/B 去留台账**
   - 短上下文 PPL / KL / Cosine、长上下文 PPL、深层 Passkey Needle（复用 `docs/versions/stage1-stage2-sol-passkey.py`）召回率，以及每项候选优化的 A/B 实测数据与保留/外科分流/淘汰删除结论。

---

## 三、四级动态模型编排与“长程/高耦合奇点”硬分流

调用 `swarm(action="models")` 映射到实时可用模型名（严禁硬编码失效别名）：

| 级别 | 实时首选模型 | 职责与工作区模式 |
|---|---|---|
| **Tier 0（主控 + 探针/实测 + 奇点编码）** | `gemini-4-carbon-high`（或实时最高阶推理模型） | Coordinator + `planner`（M5 Ultra 实测对账、微秒预测、根因归因、终验核验）+ 跨越“奇点”的 `workspace:"share"` 硬核编码 |
| **Tier 1（窄边界内核专家 + 集成官）** | `gemini-4-neon-xhigh` | 独立 `.metal` 算子或独立 `encoder/packer` 子模块（`workspace:"share"`）；另配 1 名 `integrator`（`workspace:"inherit"`）顺序合入与激活审计 |
| **Tier 2（机械外围卸载）** | 内置 `Flash`（或经已装 MCP `pal-mcp-server` / 无头 CLI `opencode run` 卸载至本地 `Qwen3.8-27B` / `Qwen3.8-Flash-Next`） | 日志解析、Markdown 表格汇总、模板复制（**M5 Ultra 跑分窗口期强制暂停目标机上的本地 Worker**；配置见 [apple10_m5ultra_laws.md](./references/apple10_m5ultra_laws.md)） |

**“长程/高耦合奇点”硬分流规则**——满足以下**任一条**，**严禁**只交给 `Tier 1 (Neon XHigh)`，必须由主控亲自或派 `Tier 0 (Carbon High+)` worker 承接：
1. 单任务联动修改 **`> 4` 个文件**，或深入改动 `> 5,000` 行巨型核心文件（`qwen_forward.cpp`、`mtp_forward.cpp`、`native_backend.cpp`、`m5_mivfp4_quantize.py` 全流程重构）；
2. `Class N` 全新模型原语的首版端到端打通（Encoder + Runtime + Rolling Prefix / 回滚契约）；
3. 同时横跨 **Metal 新原语 + C++ Host 图调度 + 动态缓存 / `SpecController` / ActKV** 的长链路开发（预计 `> 45` 步工具调用）；
4. `Neon XHigh` 出现跨文件漏改或返工 1 轮仍未收敛。

> **何时搭配 `run_workflow`**：多文件只读审计、批量日志抽取或多组静态配置扫描（无代码写冲突）可用 `run_workflow` 并发扇出；并发代码编写、M5 Ultra 迭代压榨与多角色协作一律使用原生 `swarm`。

---

## 四、五阶段一步到位流水线 + 外科子阶段 `Xb`

### Phase 0：强制溯源核对模型卡 + 零权重快照探头 + 布局预规划（0 停顿开跑）
0. **强制前置溯源**：动手转码或写算子前，**必须**先前往目标模型及伴生草稿（`DFlash2` / `MTP`）出处读取模型卡 `README.md`、原始 `config.json`（含 `specforge_artifact` 等导出元数据）与上游 `modeling_*.py` / `patches/`，核清全部语义开关（`is_causal`、抽头层、`sliding_window`、`mask_token_id`、`rope_scaling`、`attention_mode`）；严禁 Packer 静默改写上游语义字段，未实现语义开关必须 Fail-Fast 报错。
1. 立即运行 [inspect_and_plan.py](./scripts/inspect_and_plan.py)（支持 `--snapshot` / `--model-dir` / `--miv` / `--hf-repo` / `--ssh-host --remote-dir` / `--config-only`，**0 字节权重下载**），并把状态落盘至 `<ArtifactDir>/scratch/perf_state.json`：
```bash
python3 .agents/skills/m5ultra-squeeze/scripts/inspect_and_plan.py \
  --model-dir <PATH_OR_ARGS> \
  --state-out "<ArtifactDir>/scratch/perf_state.json"
```
同步产出三份定量结果后**立即开跑，严禁停下等用户确认**：
1. **一次性转码蓝图**：`<50 ms` `resolve_source_plan` + `plan_mivfp4_encode --dry-run` 预检、缺失/未分类张量清单、最优物理布局与多版本派生命令；
2. **Runtime 兼容性分类与全维度 Roofline**：
   - `Class S`（原生直通 `model_config.cpp` 全部几何与算子）→ 直接进 Stage 1 转码与压榨；
   - `Class M`（局部变体，如新门控/新 RoPE/新专家数上限）→ Stage 1 小补丁对接；
   - `Class N`（全新原语，如新注意力/新状态空间/新 MoE 路由）→ **强制先由 `Tier 0 (Carbon High)` 写最小参考实现并通过 HF 参考数值对拍，严禁未通先优**；
3. **5 行动态模型软推荐面板**（Advisory Only）：展示本次 `Tier 0 / Tier 1 / Tier 2` 分配及奇点预判后立即启动 Stage 1。

### Stage 1：架构打通 + Encoder/Packer 预检升级 + 首遍最优转码 + 语义对拍与初始基线
- 若 Phase 0 检出未对齐张量名或 `Class M/N` 缺口，先修通 `packer/m5_artifact.py`、`encoder/m5_mivfp4_quantize.py` 与 `miv/src/model_config.cpp`（确保 `<50 ms --dry-run` 零报错、零 `unclassified_tensors`；**涉及语义/训练契约的分支必须显式校验架构族与语义标志，禁止仅凭裸形状数值落入老架构分支**）。
- 在 M5 Ultra 上执行**首遍**硬件加速转码（或存量 `.miv`/FP8/MXFP4 单次流式重排）至 `${M5_MODELS_DIR:-./models}/<Model>-MIVFP4e*`，过 `omlx_m5_inspect_artifact --verify-payload` 与 SQNR 门禁；需要派生对比档位时共享校准统计量一次写出（后续若实测暴露布局或敏感层瓶颈，可基于实证定向流式重排）。
- **强制首步语义与单/批对拍门禁（5 秒必跑）**：在测吞吐前，先用 `>= 32` token 真实问答在 M5 Ultra（`HOME=/tmp/m5u_clean_home --prefill-linear-mode w4a8 --prompt-lookup off`）对比 `chunk_size=1`（`T=1` 路径）与 `chunk_size=64`（批量 Prefill 路径）的首 token logits 与生成文本，确认语义通顺且单/批路径无分叉后，再在 `:18080` 测出 `T=1` AR、MTP/DFlash2、Prefill 与长上下文初始基线记入 `perf_state.json`。

### Stage 2：`T=1` 带宽与状态极限压榨 + `2K..270K` 长上下文/ActKV 断崖消除
- 按零文件重叠原则拆分多路 `workspace:"share"` worker（例：稠密 QMV / MoE 共置内核 / GDN 递推合一 / 长上下文注意力与 QSA 索引器 / Rolling Prefix 与 L3 工具流 `PostDecode`），开动前先直查目标 `.miv` manifest 实际张量布局防静默掉慢核，严格遵守 [apple10_m5ultra_laws.md](./references/apple10_m5ultra_laws.md) 的铁律（**引擎仅支持 Apple10 / M5+；M4 仅作代码宿主机与远程客户端**，所有编译、CTest 与 Apple10 `spill_bytes == 0 B` 审计统一放到 M5 Ultra 隔离目录执行，与跑分窗口串行错开；**严禁用 `MTL_SHADER_VALIDATION=1` 跑全量 `ctest`**，仅在新增/修改具体 `.metal` 内核时针对该核对应 1 个单测运行）。
- **契约先行零等待并发**：先在共享契约消息中锁定函数签名、buffer 布局与 `#seq` 顺序号；Host 端用 `has_optional_kernel(lib, fn)` 软探测新核，允许 `.metal` 与 Host 并发推进。

### Stage 3：`T=2..8` Verify 扁平化 + `Thinking ON (temp=0.6)` 投机解码压榨 + NAX Prefill / `B=1..8` / Offload（具体配方见 `[仅 MoE]` [moe_squeeze_playbook.md](./references/moe_squeeze_playbook.md) / `[仅 Dense]` [dense_squeeze_playbook.md](./references/dense_squeeze_playbook.md)）
- 解锁 `ar_pipe_[0..1]`（排查 `pld_needs_verifier`）与 GPU `PositionCoupledV1` 反馈回退；压平 Verify ICB 链（Hoist 在线 FWHT-64、2-line L2 转置、GDN `in_proj` 合并、`M=2..8` QSA 共享索引/`8-SG` Split-KV）；落实 BF16/Q8 `DFlash2` 融合（禁 `W8A8`、过 Stage 6A 止损门、单 CB `Draft->Bridge->Verify->Select` Handoff）、`B=1` 动态 `K` + 3 档动态相变温度。
- 压榨 `512..270K` Prefill（`W4A8`、GDN Chunked NAX、QSA `G=4` exact-union 共享 KV NAX、Dual-ANE 交点）与对称冷启动 `B=1..8` 并发及 PLE/ActKV SSD Offload。

### Stage 4：内嵌于每轮集成后的 M5 Ultra 单变量 A/B 裁决 + 外科子阶段 `Xb`
每轮 `integrator` 合入后，由 `Tier 0` 在 M5 Ultra 执行单变量 A/B 对账（严禁拿 M4 速度做去留裁决！）：
- **先算免费上限再动手（Oracle-First 止损）**：在为树宽选择、混编核、建树估值或词表裁剪写任何一行 Metal 核前，先做 1 次轻量埋点 + 离线回放/覆盖率探针算出理论上限（如 `Qwen4` 树宽 Oracle `+0.80%`、无断崖 `W=12` Oracle `+0.90%`、树形估值修正 `<=0%`、`Hot-32K` 覆盖 `86.85%–96.03%`），上限低于门禁直接结题，绝不盲写无效核；
- **KPI 物理溯源**：性能目标必须由实测逐层接受存活率 × 实测 `sp_interval`（如 `AL 2.94–3.15 × 10.0–10.5 ms -> 280–314 tok/s`）推导，禁止拍脑袋设定无物理依据的靶值；`W2` 决策统一以 **`seeded AL + sp_interval`** 为主指标。
- **全胜 → 每步独立 Commit**：凡单子步通过 `0 B spill (<=16 KiB)` + 定向单测（仅新增/修改 `.metal` 时对该核对应 1 个单测跑 `MTL_SHADER_VALIDATION=1`；严禁全量 `SV=1` `ctest`）+ M5 Ultra 单变量 A/B 确认净胜，**立即记入 `perf_state.json` 并单独提交一个干净的本地 Git Commit**（严禁把多个未验证靶点堆在工作区混测）；
- **子项喜忧参半 → 启动外科子阶段 `Xb`**：用 `git stash` / 独立开关拆离各子改动，只保留单流/并发净胜子核（如 R6 拆离保留 `hc_read _r6` 丢弃 `1-disp tree16 GDN`、R8 拆离验证 `top_p` 核截断与温度校准），按 `gpu_cores >= 64`、`rows == 1 vs rows >= 2` 或上下文深度分流，**严禁一刀切整包回滚或带病叠代码**；
- **整体证伪**：**当场 `git restore` 淘汰即删**（彻底移除死内核、死分支与冗余 env 开关，归档补丁至 `scratch/` 备查，遵守 `ponytail` 零死代码原则）；
- **未达物理预测**：`Tier 0 (Carbon High)` 深挖硬件计数器/寄存器/波驻留根因，直至逼近物理天花板。

**防丢代码与熔断铁律**：
1. 杀任何失败或卡住的 `workspace:"share"` worker 前，**强制先清理未跟踪构建目录再导出源码补丁**（如 `git -C <WORKTREE_PATH> diff HEAD -- miv/ serve/ encoder/ packer/ miv-app/ tools/ > "<ArtifactDir>/scratch/<NAME>-wip.patch"` 或先删 `build*` 再跑 `m5u_ctl.py --save-wip`），确认补丁落盘后再 `swarm(action="kill")`。
2. 遇到模型配额不足 / `404` / 限流时，**严禁 `kill` + `add`**，必须用 `swarm(action="model", name="<worker>", model="<fallback>")` 原地换模保留上下文。
3. 同一子任务连续 2 轮未收敛，按 **`Tier 2 -> Tier 1 -> Tier 0`** 自动上浮。
4. 若改动了全局默认分块阈值或默认配置契约（如 `nax_wide_prefill_min_tokens`、`ane_chunk_tokens`、`ninfer-metal.toml` 默认项），当场跑对应的 1–2 个契约单测，杜绝把契约冲突留到 Stage 5。
5. **双层门控与统一标签注释（防误锁通用快路径，防合并分支出错）**：合入任何 Worker 代码或直接修改共享核心文件（`qwen_forward.cpp`、`qwen4_forward_ops.h`、`moe_nax.h`、`mtp_forward.cpp`、`native_backend.cpp`、`spec_controller.h`、`.metal` 等）时，明确区分两层门控：
   - **(a) 语义/训练契约分支**（HC 流拓扑、DFlash2 `is_causal`、抽头层定义、router/gate 语义）：**必须**显式校验架构族与语义开关（如 `config.is_qwen4_exp`、`feature_tap_mode`），严禁裸形状隐式落入；
   - **(b) 通用系统/微架构快核**（`SymCold`、异步 AR、`max_batch_verify_tokens=64`、`M>=9` 分桶 `moe_nax`、`8-SG` Split-KV、16-Row 混合树等）：**必须绑定硬件与几何对齐不变量**（如 `gpu_cores >= 64`、`h >= 1024 && h % 64 == 0`、`!RowExactPortableV1`），**严禁把通用优化锁死在单一模型的维度点相等条件上**（如 `h==2048 && E==256`），仅对实测先验参数或外科 `Xb` 分流使用精确几何门控；
   - **(c) 统一可追溯注释**：模型专属分支或实测先验正上方加一行 `// [MODEL:<ModelName>] <原因>`，方便跨分支 `git merge` 与 `rg "\[MODEL:"` 审计。

### Stage 5：精度/真题与全量单测先行 → 代码冻结 → 唯一 1 次打包 → 四表终验报告（严禁先打包后验真题！）
1. **精度与长文真题门禁先行（M5 Ultra 洁净环境，严格遵守铁律 16 找对参照系）**：先确认生产主模型所属量化路线（如自研 **`MIVFP4e-P3`**，而非社区 `oQ4e`/`affine4` + 官方 MLX），在 `HOME=/tmp/m5u_clean_home` 下显式传 `--prefill-linear-mode w4a8 --prompt-lookup off`，对**目标生产制品**跑通双跑 `0-bit` SHA256 确定性、短/长上下文 PPL、KL/Cosine 与 **`16K..270K` 深层 Passkey Needle**（`stage1-stage2-sol-passkey.py`）。严禁拿社区 `oQ4e`/MLX 的 `affine4` 舍入细节倒逼修改 `MIVFP4e` 主路径；任何真实数学/确定性/召回问题必须在此步彻底修清，**严禁未过真题门禁提前打包**。
2. **唯一 1 次 Layer-1 `core`（`SV=0`）`ctest` 门禁 + 代码冻结**：在 M5 Ultra 隔离目录执行**唯一 1 次** `HOME=/tmp/m5u_clean_home ctest --test-dir build/release -L core --output-on-failure`（默认 Layer-1 门禁：`OMLX_M5_BUILD_EXTENDED_TESTS=OFF`，`LABELS core`，约 49 项 / `MLX_FIXTURES=OFF` 约 40 项，`SV=0`，目标 `< 30s`；Layer-2 历史/深测集按需用 `-DOMLX_M5_BUILD_EXTENDED_TESTS=ON` 与 `ctest -L extended` 触发；`m3_mivfp4_tristate` 默认仅跑快速数值校验；**严禁用 `MTL_SHADER_VALIDATION=1` 跑全量 `ctest`**）+ `swift test --package-path miv-app`；全绿后**立即冻结全部代码**。
3. **唯一 1 次全栈同步打包（零返工）**：`./scripts/m5u_ctl.py --audit-diff` 确认 `tools/` 等脚本副本零漂移 → 运行 `miv-app/build-app.sh`（产出 `dist/MIV.app` 并过 `codesign --verify --deep --strict`）及 `tools/build_m5_release.py`（Mach-O dylib 零泄漏 + SHA-256 `RELEASE-MANIFEST.json`）。
4. **全矩阵 & 多轮思考链终验报告**：校验 M5 Ultra 空闲（`--check-m5u-idle`）后，用冻结后的终版产物运行 [run_final_report.py](./scripts/run_final_report.py) 在 `:18080` 跑完单轮全矩阵 + **`Thinking ON, temp=0.6` 的 `16K / 32K / 52K / 270K` 多轮仿真**，输出 `final_report.md` 与 JSONL 证据包并 `SIGTERM -> SIGKILL` 彻底清理临时服务进程。

---

## 五、`ponytail` + `stop-that-shit` 极简门禁表

| 阶段 | 强制检查（必过） | 明确跳过（防膨胀） |
|---|---|---|
| 开发迭代（Stage 1–4） | Stage 1 必跑 1 次 `T=1 vs T=64` 真题对拍；迭代仅在 **M5 Ultra** 上跑受影响模块的 1–2 个定向单测（默认 `SV=0`）+ 新增/改动具体 `.metal` 核时**仅对该核对应的 1 个单测**跑 `MTL_SHADER_VALIDATION=1`（M4 仅作代码编辑与远程客户端）；`integrator` 必查 **双层门控（语义走架构族+契约、通用快核走硬件/对齐不变量，禁把通用优化锁死在单模型点相等）+ `[MODEL:<ModelName>]` 标签注释 + `RowExactPortableV1` 数值策略门控（铁律 15）** + **零静默回退** + **`plan_key_suffix()` ICB 缓存隔离**；Apple10 `0 B` 溢出在 M5 Ultra 远端按精确运行库列表（剔除 `ninja` 默认编出的未加载微基准/探针/金丝雀库）或 `--libs <触及库>` 全覆盖审计（含 Decode/Verify/Draft/GDN/QSA/HC，不局限于默认 15 个 Prefill 库）；serve 端 A/B 按反序交替（`OFF→ON→ON→OFF`）报告 2 轮均值与噪声 | 迭代期禁跑全量 CTest、**严禁用 `MTL_SHADER_VALIDATION=1` 跑全量 `ctest`**、禁反复跑完整长上下文评估、禁在 Apple9/M4 上运行推理引擎或任何 Metal 测试/审计 |
| 纯 `0-ULP` 算子融合（E 类） | 1 次 512-token `max_abs_diff == 0` 冒烟 + 事先固定的非重复提示词集（`P-UNIQ-16K/64K`，**禁事后换题**）**`0-bit` 同 SHA** | 跳过 PPL / Needle / 接受率重跑 |
| 精度/量化/草稿/状态改动（N 类） | **先对齐目标量化路线与参照系（铁律 16：`MIVFP4e` 主模型以 BF16 语义 + 自身 `0-bit` 确定性 + 真题为准，严禁错拿社区 `oQ4e`/MLX 舍入细节当 Oracle）**；必跑短+长上下文 PPL（若有工具）、**Passkey `9/9`**、事先固定 `P-UNIQ-16K/64K` 答案正确性（记录 SHA）、单测 FP64 cosine（`>=0.9999`）与固定种子 `seeded AL + sp_interval` 门控（`2× Cold T=0` 同哈希仅限同一草稿内部；跨草稿 `W4` 以 `AL` 裁决；发版/挂链前核对本地与 HF SHA-256） | 严禁对非目标量化族（如 `oQ4e`/`affine4`）做无意义的舍入细节过度对齐；严禁用离线 `Val150` 替代线上 `seeded AL`；严禁测后换提示词 |
| 终验交付（Stage 5） | 严格按 **① 找对参照系的 PPL+Passkey+0-bit 确定性真题门禁 → ② 唯一 1 次洁净 `HOME` 默认 `SV=0` 精简 `ctest`（`< 60s`）+ Swift 测试 → ③ 代码冻结后唯一 1 次签名打包与 Mach-O 审计 → ④ 四表终验报告（含多轮工具流 `PostDecode` 命中）** 顺序执行 | 严禁在真题/CTest 全绿前提前打包导致二次重打；**严禁用 `MTL_SHADER_VALIDATION=1` 跑全量 `ctest`** |

---

## 六、配套工具与参考文档索引

- Stage 1–8 压榨全配方、证伪负收益实验、`PositionCoupledV1` 暗坑、`DeepSeek-V4.1-Flash-1214`（763B `MIVT2.5e`）、`Qwen3.8-Flash-Next`（MoE）与 `Qwen3.8-27B`（Dense 64L）实证收口：`[仅 MoE]` [references/moe_squeeze_playbook.md](./references/moe_squeeze_playbook.md) 与 `[仅 Dense]` [references/dense_squeeze_playbook.md](./references/dense_squeeze_playbook.md)
`[通用 / ALL]` 物理铁律（第 1–47 条）、`DeepSeek-V4.1-Flash-1214`、`Qwen4-35B-A3B`、`Qwen3.8-Flash-Next` 与 `Qwen3.8-27B`（Dense）踩坑排雷录与本地 Worker 挂载：[references/apple10_m5ultra_laws.md](./references/apple10_m5ultra_laws.md)
- Phase 0 零权重探头与一次性转码蓝图：[scripts/inspect_and_plan.py](./scripts/inspect_and_plan.py)
- 远端空闲检查 / Diff 奇点与缓存隔离审计 / WIP 抢救 / 状态机更新：[scripts/m5u_ctl.py](./scripts/m5u_ctl.py)
- 终验全参数矩阵与多轮 `Thinking ON (temp=0.6)` 报告生成器：[scripts/run_final_report.py](./scripts/run_final_report.py)
