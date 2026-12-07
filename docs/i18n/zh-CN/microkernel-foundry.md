[English](../../microkernel-foundry.md) | **简体中文** | [繁體中文](../zh-TW/microkernel-foundry.md) | [日本語](../ja/microkernel-foundry.md) | [한국어](../ko/microkernel-foundry.md) | [Español](../es/microkernel-foundry.md) | [Français](../fr/microkernel-foundry.md) | [Deutsch](../de/microkernel-foundry.md)

# Microkernel Foundry（微内核扩展与编写规范）

`ninfer-metal`（核心代号 `miv/`）面向 Apple M5 全系（`M5 / M5 Pro / M5 Max / M5 Ultra`，`MTLGPUFamilyApple10+`）提供**纯 Metal 4 / NAX 与 Dual-ANE** 裸硅推理引擎，坚持**因模型架构与几何形态制宜**，而非强行套用一刀切的通用算子。

**Microkernel Foundry** 为人类开发者与各类 Coding Agent（Antigravity、Claude Code、Codex 等）提供统一的共享底座、双通道扩展路径、内核编写规范与认证闭环。

---

## 按计算架构分类（而非按模型家族名称）

同一命名家族内的模型往往存在巨大架构差异（例如 `Qwen3.6-35B-A3B` 为 `GDN + GQA + 256×8 MoE`，而 `Qwen4-35B-A3B` 新增了 `QSA` 稀疏索引注意力、`4-Stream Hyper-Connections` 与 `N-gram PLE`）；即便架构同源，当 `H`、秩 `R` 或专家数变化影响到 Apple10 80 核波次与寄存器驻留时（如 `Qwen3.8-Flash-Next` 的 `H=2560, R=320, 512×10` vs `Qwen4-35B-A3B` 的 `H=2048, R=256, 256×8`），同样需要物理隔离的专用微内核。

| 架构类别 | 底层算子拓扑 | 核心 `miv/` 调度与 `.metal` 文件 | 代表模型 | 状态 | 路径 |
|---|---|---|---|---|---|
| **Arch-1：纯注意力 GQA + SwiGLU** | 全注意力 GQA（`head_dim` 64/128/256，可选 QK-Norm 与输出门控）+ Dense/MoE SwiGLU（`2..256` 专家） | `attention.cpp`、`mlp.cpp`、`moe.cpp` ↔ `attention_{nax_prefill,sage2,minference,affine4,split_kv}.metal`、`mlp.metal`、`moe.metal` | Qwen2.5 / Qwen3、Llama 3.x、Mistral / Mixtral | **已内置** | Path A |
| **Arch-2：3:1 GDN + GQA 混合架构** | 3 层 Gated DeltaNet 线性递推 + 1 层全注意力 GQA（Dense 与 `256×8` MoE） | `gdn.cpp`、`gdn_prefill.h`、`kv_arch_adapter.cpp` ↔ `gdn_{layer,chunk_nax,replay}.metal`、`w4a8_{nax,moe_nax}.metal` | **Qwen3.8-27B**、Qwen3.6、Qwen3.5 | **已内置** | Path A |
| **Arch-3a：GDN + QSA + 4-Stream HC + PLE（`H=2560, R=320, 512×10`）** | 36L GDN + 12L QSA + 4-Stream HC + N-gram PLE + `512×10` MoE | `qwen4_forward_ops.h`、`qwen4_index.h`、`qwen4_ple.cpp`、`moe_nax.h` ↔ **`qwen4_hc_projection.metal`**、`qwen4_{hc_ple,qsa,moe11}.metal`、`moe_nax.metal`（`down_v2_r4`） | **Qwen3.8-Flash-Next**（`180B-A6.04B`） | **已内置**（几何物理隔离） | Path A |
| **Arch-3b：GDN + QSA + 4-Stream HC + PLE（`H=2048, R=256, 256×8`）** | 30L GDN + 10L QSA + 4-Stream HC + N-gram PLE + `256×8` MoE | `qwen4_forward_ops.h`、`qwen4_mtp_ops.h`、`moe_nax.h` ↔ **`qwen4_hc_projection_h2048.metal`**、`moe_nax.metal`（`down_v2_r2_bt`、`M=9..64`）、`qwen4_qsa.metal` | **Qwen4-35B-A3B**（`35B-A3B`） | **已内置**（几何物理隔离） | Path A |
| **Arch-4：MLA 潜在注意力** | 低秩压缩 KV（`c_kv + k_pe`）+ 自定义 MoE | `kv_arch_adapter.cpp`（`MlaLatentAdapter`）↔ `mla_attention.metal` | DeepSeek V3 / R1 / V3.2 | 底座就绪 · 开放 PR | Path A / Path B |
| **Arch-S：投机草稿架构（`MTP` / `DFlash2`）** | 内嵌 `MTP` 与并行块扩散 `DFlash2`（按上游训练规范分流 `L_i+1` post-PLE 与 4-Stream HC 均值抽头） | `mtp_forward.cpp`、`dflash2*.cpp`、`target_verify_gpu.cpp`、`spec_controller.h` ↔ `mtp_forward.metal`、`dflash2_program.metal`、`target_verify_gpu.metal` | `DFlash2`（`z-lab`、`RadixArk`、`incoai`）与原生 `MTP` | **已内置** | Path A |
| **开放扩展架构** | GeGLU + Logit Softcap + 滑动窗口、Mamba-2、自定义稀疏/MoE 路由 | 共享底座 + 新架构专用核 | Gemma 2/3/4、GLM-4/5、MiniMax | 开放 PR | Path A / Path B |

---

## 两种微内核更新与扩展方式

### Path A：合入主线内核（Mainline PR，推荐）

基于共享运行时底座 **`libomlx_m5_core_runtime`**，将新架构计算图、`packer/`/`encoder/` 规则及专用 Metal 4 微内核直接合入 `miv/` 主线。自动继承全部基础设施：Metal 4 Compute ICB、Dual-ANE 2.0、分页 KV 与 `ActKV-Lite`/`KVMem`/`Dynamic YaRN`、内嵌 SMG Rust 网关（`serve/`）及桌面端 `MIV.app`。

- **协议**：合入 `miv/` 遵循 **[GPL-3.0](../../../LICENSE)**（接受 GPL-3.0、Apache-2.0 或 MIT 贡献）。

### Path B：并行独立 Sidecar 微内核（Provider SPI v2）

面向实验性架构、私有权重格式或独立发布节奏，打包为独立进程 Sidecar 放置于：

```text
~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/
```

通过原子 `current` 软链暴露 `provider.json` 与转换器入口；`serve/ninfer-metal-serve --providers-dir` 可通过 `AF_UNIX` SPI v2 与内置 `miv` 同端口并行托管并接受统一 UMA 仲裁。**Path B 可自由选择开源或商业协议。**

---

## 内核编写六大核心规范（与 `m5-silicon-squeeze` Skill 统一）

无论人工编写还是由 Coding Agent 生成，凡合入 Path A 的微内核须严守以下 6 项硬契约（细则见 **[核认证标准 v3.0](../../standards/core-certification-standard.md)** 与 **[M5 全系硬件优化手册 v3.0](../../silicon-guides/m5-series-optimization-playbook.md)**）：

1. **显式架构+几何双门控与物理隔离**：
   - 严禁仅凭裸维度（如 `num_experts <= 256`、`E == 256 && K == 8`）放行特化路径，必须同时校验架构族标志与精确几何维度；
   - 同架构不同几何需要独立波次/寄存器布局时，采用独立 `.metal` 文件或后缀物理隔离（如 `qwen4_hc_projection.metal` 与 `qwen4_hc_projection_h2048.metal`），确保已验证主力模型零回归；
   - 共享核心改动须在上方标注 `// [MODEL:<ModelName>] <原因>`，涉及 ICB 结构变化须同步更新 `plan_key_suffix()`。
2. **Apple10 四层 `<= 16 KiB` SRAM & `0 B` 溢出强制审计**：
   - 真机运行 `python3 scripts/verify_apple10_sram_spills.py --build-dir build/release --all`：全局 `<= 16.0 KiB`、高驻留核 `<= 10.0 KiB`、**`0 B` AGX 寄存器溢出**（`icb=0/1` 双检）、`MTLBinaryArchive` 切片校验及 `MTL_SHADER_VALIDATION=1` 全绿。
3. **冷 DRAM 微探针先行与零死代码**：
   - 新算子先以 `50–100` 行独立微探针在 `>= 3–4 × C_SLC` 冷权重池上测出 `>= +10%–12%` 净收益（或顶部区显著胜出且 0 溢出）再展开，淘汰 PSO 合入前物理删除。
4. **`RowExactPortableV1` 数值策略门控**：
   - 凡改变 BF16 累加顺序的块/NAX 快核（如 `M >= 9` 分桶 `moe_nax`），在 `RowExactPortableV1` 下必须退回与 `T=1` 一致的 `RowExact` / `M <= 8` 核。
5. **先查 Manifest、找对参照系**：
   - 动核前直查 `.miv` manifest 核对真实 `format`/`layout`；自研 `MIVFP4e` 主模型以 BF16 语义 + 自身 `0-bit` SHA-256 确定性 + 长文 PPL/Passkey 为准，严禁拿社区 `oQ4e`/`affine4` 舍入细枝末节倒逼修改 `MIVFP4e`。
6. **物理常数归一化与真机证据闭环**：
   - 以本机 `H0/H1` 实测物理常数归一化全部指标；转码后第一时间跑 5 秒 `T=1 vs T=64` 真实文本对拍；合入附带机读认证证据包。

---

## 跨 Agent 通用压榨 Skill 与必读索引

端到端模型接入、一次性 `MIVFP4e` 编码与全维度极限压榨流程已沉淀为**平台无关的通用 Agent Skill**，在 **Antigravity、Claude Code、Codex 及其他 Agent** 环境下平行挂载、开箱即用：

- **通用压榨 Skill 主源**：[`skills/m5-silicon-squeeze/SKILL.md`](../../../skills/m5-silicon-squeeze/SKILL.md) *（已通过相对符号链接平行挂载至 `.agents/skills/m5-silicon-squeeze`、`.claude/skills/m5-silicon-squeeze` 与 `.codex/skills/m5-silicon-squeeze`）*
- **[Apple M5 全系硅片优化手册 v3.0](../../silicon-guides/m5-series-optimization-playbook.md)** — 统一整理后的 18 条 Apple10 物理铁律、8 档 SKU 矩阵与真机排雷录。
- **[核认证与准入标准 v3.0](../../standards/core-certification-standard.md)** — Gate 1–4 准入细则、SPI v2 契约与证据包规范。
- **[系统架构与全量内核文件映射](architecture.md)** — 全部 `miv/src/` 调度模块、57 个 `miv/kernels/*.metal` 与 `v0.0.1 → v0.1.0 → v0.2.0` 架构演进总览。
