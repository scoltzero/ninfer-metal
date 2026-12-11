# `ninfer-metal` 核认证与准入标准（Core Certification Standard v3.0）

> **版本基线**：`v3.0`（同步 `v0.2.0` 主线 · 涵盖 `Arch-1/2/3/4/S` 按架构与几何隔离体系、Qwen4 QSA/HC/PLE、`MIVFP4e`、内嵌 SMG Rust 网关与 Apple10 四层零溢出硬门禁）  
> **适用对象**：`ninfer-metal`（`miv/` 核心、`serve/` 独立服务、`miv-app/` 原生桌面端与第三方 Path B 并行 Sidecar）  
> **配套文档**：跨 Agent 通用压榨 Skill [`skills/m5-silicon-squeeze/SKILL.md`](../../skills/m5-silicon-squeeze/SKILL.md) · 硅片优化手册 v3.0 [`m5-series-optimization-playbook.md`](../silicon-guides/m5-series-optimization-playbook.md) · 微内核工厂 [`microkernel-foundry.md`](../microkernel-foundry.md) · 四层审计脚本 [`scripts/verify_apple10_sram_spills.py`](../../scripts/verify_apple10_sram_spills.py) · 基准套件 [`miv/tools/bench_omlx_vs_m5rt.py`](../../miv/tools/bench_omlx_vs_m5rt.py)

---

## 0. 适用范围与四条铁律

本标准规定新模型核、架构模块与第三方并行 Sidecar 在合入 `miv/` 主干（Path A）或登记入 `oMLX-extend` / `serve/` 注册表（Path B）前必须通过的四道门禁（**Gate 1–Gate 4**）。

1. **双峰值物理常数归一化（Dual-Roofline Normalized）**：禁止用单一 SKU 或单一参数量模型的绝对 `tok/s` / `ms` 作为跨机型门槛。所有算力与带宽指标必须归一化至目标机 Stage B `H0` 实测物理常数：`gpu_cores`、持续硬件 DMA 带宽 $B_{\text{DRAM}}$、纯 `BF16/FP16 -> FP32` NAX 峰值 $P_{\text{NAX,BF16}}$、**`INT8×INT8 -> INT32` NAX 峰值 $P_{\text{NAX,I8}}$**、片上缓存拐点 $C_{\text{SLC}}$ 与推荐工作集 $W_{\text{ws}}$。
2. **全局 `<= 16.0 KiB` / 高驻留 `<= 10.0 KiB` SRAM 与 `0 B` AGX 溢出硬门禁**：Apple10 每核物理 TG SRAM 仅 `32 KiB`。无论 Prefill 还是 Decode/Verify，所有受审 `.metallib` 必须通过四层审计（公开 API、`@encode` 安全 AGX `RuntimeState` 内省、`MTLBinaryArchive` 真机切片、`MTL_SHADER_VALIDATION=1` 活体冒烟）；审计 Decode/Verify/Draft/GDN/QSA/HC 时须传 `--discover-all --strict-all-psos`（或 `--libs`）。
3. **失败即拒绝（Fail-Closed）与源格式防呆**：任一门禁未通过、跨 SKU 借标、能力虚报、过期 ANE 校准缓存未递增命名空间或尝试对社区 `oQ4e` 二次有损量化为 `mivfp4`，一律 `REJECT`。
4. **机读证据可复核**：所有通过声明必须绑定 5 文件机读证据包与执行指纹（`ExecutionIdentityFields` / `kernel_bundle_id` / `artifact_digest`）。

---

## 1. 六产物架构与双轨接入路径（反重复约束）

仓库根目录按职责拆分为六大产物（保留上游同步 `omlx/`）：[`miv/`](../../miv/)（纯核心运行时与 Metal 4 核）、[`serve/`](../../serve/README.md)（独立 OpenAI HTTP 服务）、[`packer/`](../../packer/README.md)（`.miv v2/v2.1` 双层检测与打包重排器）、[`encoder/`](../../encoder/README.md)（5 级 `mivfp4`/`mivfp4e` 离线量化器）、[`miv-app/`](../../miv-app/README.md)（SwiftUI 桌面端）与 `omlx-extend/`（Sidecar 扩展补丁与注册表）。

### 1.1 Path A：主干核模块 PR（In-Tree Core Module，推荐）

合入 `miv/` 主干并链接公共运行时底座 `libomlx_m5_core_runtime`：

| 公共子系统 | 底座组件（禁止复制） | 模块可扩展边界 |
|---|---|---|
| **Metal 4 运行时与 Dual-ANE 2.0** | `MetalContext`、`MTL4CommandQueue`、双槽 `ar_pipe_[2]`、`MTLResidencySet`、`< 2 GiB` / `< 1 GiB` Compute ICB 编码器、`read_write` 反射屏障、`AneDualOffload`（分片 Bank + Canary 自动守门） | 仅编排目标架构计算图；禁止自建队列/分配器、绕过 ICB 分段上限或绕过 ANE Canary |
| **分页 KV 与前缀池** | `KvPagePool`、`SharedKvArenaPool`、CoW 引用计数、`retained_kv_pages_` 唯一页计费、`SharedPrefixCache`（含 `<think>` 预解码锚点）、`UmaCheckpointPool`（`32 MiB` 量子、`1×` `supersede_entry_id`）、`Hybrid GDN-CacheBlend` | 仅注册架构几何与专属递推状态 GPU 快照回调（若有） |
| **三态 NAX 与解码原语** | `w4a8_nax` / `w4a8_moe_nax`（`oQ4e` `2× 32×32×32`、`MXFP4` `B1_swar`、`mivfp4` zero-bias、Zero-DRAM `128t SWI8` Mode B）、`affine_nax` / `mxfp4_nax` / `bf16_nax` / `moe_nax`（`<= 16 KiB` Decode/Verify）、`row_exact` 零 `uitofp` QMV、`attention_nax_prefill` / `attention_affine4` / `attention_sage2` / `attention_minference`、`gdn_chunk_nax`、`lora`（`merge`/`bypass`） | 仅在通用原语无法表达的算子（如 DeepSeek MLA、Gemma GeGLU/Softcap、自定义 MoE 路由）上新增专属核 |
| **检测、打包与量化工具链** | [`packer/m5_artifact.py`](../../packer/README.md)（`< 5 ms` O(1) 双层能力检测 `inspect-source`、Canonical Pad-on-Pack `64` 对齐、`.miv v2/v2.1` 重排）、[`encoder/m5_mivfp4_quantize.py`](../../encoder/README.md)（5 级 SpinQuant + `MACaQ`、`[oq_requant_forbidden]` 守卫） | 仅补充新家族拓扑识别、张量映射与重排规则 |
| **双模前端与观测** | `mseries_backendd`（Sidecar SPI v2）、[`serve/ninfer-metal-serve`](../../serve/README.md)、[`miv-app/`](../../miv-app/README.md)、`24 MHz` `HwCounterCollector`、`omlx_m5_prefill_matrix_bench --profile-sublayers` | 禁止模块自建 HTTP/UDS 服务或重复 UI 旋钮 |

**Path A 反重复规则**：通用投影、`SwiGLU`、`RMSNorm`、词表头、采样与标准 GQA 必须复用底座 PSO；新增平行或专用 `.metal` 核须经 15 秒冷 DRAM 微探针证实净收益 **`>= 0.05 ms/step`**（或高 Roofline 区间可复现的 `>= +0.5%–1.0%` 净胜），通过 4 层零溢出审计（Gate 2.4），且配独立 `DISABLE` 回退开关。

### 1.2 Path B：独立并行 Sidecar 核（Standalone Parallel-Loadable Sidecar）

完整实现 `oMLX-extend` Provider SPI v2，安装于 `~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/`，经原子 POSIX `os.replace` 切换 `current` 软链暴露 `provider.json`、二进制与 `.metallib`。每模型实例独立进程、独立临时 `AF_UNIX` 套接字，严格服从 `memory_budget_bytes` 与 `trim_cache`，并登记入 `omlx-extend/registry/microkernels.json`。

---

## 2. Gate 1 — Sidecar SPI v2、能力门控与多核共存

### 2.1 `provider.json` 清单与真实能力契约（`v2.0`）

`current/provider.json` 必须精确声明真实可执行能力（严禁虚报或暴露被精度门禁淘汰的实验项，例如 `W4A4 / A4`）：

```json
{
  "schema": "omlx-provider-manifest-v2",
  "provider_id": "io.ninfer.metal",
  "display_name": "miv Core Backend (ninfer-metal)",
  "version": "0.0.5",
  "protocol_version": 2,
  "core_abi_version": 1,
  "min_omlx_extend_version": "0.8.4-extend",
  "entrypoint": "bin/mseries_backendd",
  "metallib_dir": "metallib",
  "artifact_extensions": [".miv", ".omlxm5"],
  "converter": {
    "entrypoint": "tools/m5_artifact.py",
    "subcommand": "convert",
    "output_filename": "model.v2.miv",
    "artifact_extension": ".miv",
    "default_args": ["--nax-pretile"],
    "supported_quant_modes": ["affine", "mxfp4", "mxfp4-pack-quantized", "mivfp4-e2m1"]
  },
  "supported_topologies": [
    "qwen35_hybrid_dense_v1",
    "qwen36_hybrid_moe256_k8_shared_v1",
    "pure_gqa_swiglu_dense_v1",
    "pure_gqa_swiglu_moe_v1"
  ],
  "supported_quant_formats": [
    "mxfp4_e2m1_g32_e8m0_v1",
    "oq_affine_q4_g64_bf16_v1",
    "oq_affine_q5_g64_bf16_v1",
    "oq_affine_q6_g64_bf16_v1",
    "oq_affine_q8_g64_bf16_v1",
    "mivfp4_e2m1_g64_s16_v1",
    "mivfp4_gauss_g64_s16_v1"
  ],
  "supported_kv_formats": ["bf16", "affine4_g128"],  // 可扩展验证 int8 / fp8 中间档 KV
  "supported_speculative": ["none", "mtp", "dflash2"],
  "options_schema": [
    {"key": "max_concurrency", "type": "int", "min": 1, "max": 8, "default": 4, "reload_required": true},
    {"key": "prefix_cache_gb", "type": "bytes_gb", "min": 0, "max": 128, "default": 4, "reload_required": true},
    {"key": "rolling_prefix_cache", "type": "bool", "default": true, "reload_required": true},
    {"key": "prefill_linear_mode", "type": "enum", "options": ["auto", "bf16", "w4a8"], "default": "auto", "reload_required": true},
    {"key": "prefill_attention_mode", "type": "enum", "options": ["exact_nax", "sage2"], "default": "exact_nax", "reload_required": true},
    {"key": "prefill_sparse_minference", "type": "bool", "default": false, "reload_required": true},
    {"key": "prefill_cache_blend", "type": "bool", "default": false, "reload_required": true},
    {"key": "prefill_ane_mode", "type": "enum", "options": ["off", "auto", "compact_int8", "ultra_fp16_swiglu"], "default": "off", "reload_required": true},
    {"key": "sampling_contract", "type": "enum", "options": ["position_coupled_v1", "legacy_rejection_v1"], "default": "position_coupled_v1", "reload_required": true}
  ]
}
```

- **零虚假能力与安全回退**：每项声明必须具备可执行底层算子与对应 CTest；若请求组合在目标权重上不适用（如非法线性模式），须返回清晰结构化遥测（`prefill_linear_mode_effective`、`prefill_linear_fallback`、`prefill_linear_fallback_reason`）安全回退而非崩溃。
- **随包打包器与 `< 5 ms` O(1) 双层检测**：凡使用预重排容器的微内核必须随附打包器（`--source --output --source-repo`，原子写盘，严禁删改源 `.safetensors`），并提供 `< 5 ms` 两层结构门控（返回 `can_load` + 精确 blocker reasons）；源格式严格遵守 `[oq_requant_forbidden]`，禁止 UI 对现成 `oQ4e` 二次有损量化为 `mivfp4`。

### 2.2 握手、UMA 硬上限、`trim_cache` 与零冲突共存

| 检查项 | 强制要求（Fail-Closed） |
|---|---|
| **`hello` 与 `core_abi`** | 必返 `provider_id`、`provider_version`、`protocol_version`、`core_abi_version`、`pid`、`phys_footprint_bytes`、`capabilities[]`、`supported_topologies[]`、`supported_kv_formats[]`；ABI/拓扑不匹配立即结构化报错；**首 Token 发出后严禁重放或切换引擎** |
| **`memory_budget_bytes` 硬钳位** | 所有内存池总额受限于 $\text{avail\_ws} = \min(W_{\text{ws}} - \text{cur\_alloc},\; \max(0, \text{memory\_budget\_bytes} - \text{cur\_alloc}))$；峰值 `phys_footprint_bytes` 不超过预算（允许 `<= 2%` 页对齐误差） |
| **`trim_cache(target_free_bytes)`** | **`<= 100 ms`** 内驱逐未 `pinned` 前缀、释放 `UmaCheckpointPool::free_slabs` 并从 `MTLResidencySet` 解绑提交释放 Wired 页 |
| **GPU 争用协调与 `AF_UNIX` IPC** | `gpu_contended == true` 时长预填切入 `64`-tok 页对齐有界分块并暂停异构 ANE；Sidecar 仅用独立 `AF_UNIX`（目录 `0700`、套接字 `0600`、`--exit-on-disconnect`），禁止监听 TCP；`stop()` 后 `process_memory_bytes() == 0` 且无残留 `.sock` |

---

## 3. Gate 2 — 硅片工程、四层零溢出审计与 Roofline 门禁

| 编号 | 检查维度 | 硬门限（Fail-Closed） | 核验依据 |
|---|---|---|---|
| **G2.1** | **Stage B `H0` 裸硅双峰值标定** | 目标 `MTLGPUFamilyApple10+` 真机核验 `apple_gpu_family >= 10`、`native_tensorops_eligible`、`metal4_icb_eligible`、`max_threadgroup_memory_length == 32,768 B`；用硬件 DMA（`MTLBlitPassDescriptor`）扫 `4–512+ MiB` 测 $C_{\text{SLC}}$ 与稳态 $B_{\text{DRAM}}$；实测 `BF16 -> FP32` $P_{\text{NAX,BF16}}$ 与 **`INT8×INT8 -> INT32` $P_{\text{NAX,I8}}$** | `h0-capability.json`、`hw-counters-h0.json` |
| **G2.2** | **冷 DRAM 微探针与废代码清零** | 新算子族模板化前须经 `~50–100` 行冷 DRAM 探针（工作集 `>= 3–4 × C_SLC`、`MTLResourceStorageModePrivate`、`>= 30` 次串行屏障中位数、`icb=0/1` 双检），相对基线净增益 **`>= 0.05 ms/step`**（或高 Roofline 区间可复现的 `>= +0.5%–1.0%` 净胜）且 `0 B` 溢出并配独立 `DISABLE` 开关；淘汰实验 PSO 与死分支合入前物理删除 | `h1-calibration-<sku>.json`、代码 diff |
| **G2.3** | **Compute ICB 分段与并发屏障安全** | 绑定进 ICB 的权重段 **`< 2 GiB`**、辅助紧凑段（`Q5High1Cache`、`sb_tiled`）**`< 1 GiB`**、KV 页偏移 **`< 2 GiB`**；子图切换调用 `Encoder::dynamic_parameters.clear()`；并发无屏障核反射标记 `read_write`；多槽动态采样带唯一槽位标签；**循环内复用的 TG SRAM `union`/槽位写入前必加 `if (step > 0) threadgroup_barrier`**（防 `attention_sage2.metal:1581` 类 WAR 竞争） | 静态断言 + `omlx_m5_inspect_icb_canary` 10,000 步重放 + 256K 压力验证 |
| **G2.4** | **Apple10 四层 `<= 16 KiB` SRAM & `0 B` AGX 溢出审计（核心硬门禁）** | 执行 **`python3 scripts/verify_apple10_sram_spills.py --discover-all --strict-all-psos`**（或 `--all` 审默认 15–16 Prefill/NAX 库 + `--libs` 审触及解码库）全绿（`passed == true`）：<br>1. **Layer 1（`icb=0` & `icb=1` 公开 API）**：全部受审 `.metallib` 全局 **`<= 16,384 B` (`16.0 KiB`)**；`w4a8_*` / `w4a4_*` / `ane_pack_unpack` / `out64` / `dv16_flex` **`<= 10,240 B` (`10.0 KiB`)**；`gqa_bk16_wn4` **`<= 14,336 B` (`14.0 KiB`)**；<br>2. **Layer 2（AGX `RuntimeState` 内省）**：全部受审 PSO **`total_spill_buffer_bytes == 0 B`**（`8-SG` 留意 `<= 96` GPR，`4-SG W4A8` 到 `124–128` GPR 仍保 `3 TGs/core`）；<br>3. **Layer 3（`MTLBinaryArchive`）**：`metal-lipo` + `metal-objdump -h` 验真机 `applegpu_g17d` `__compute` 切片；<br>4. **Layer 4（`MTL_SHADER_VALIDATION=1`）**：核心内核活体 GPU 派发冒烟 **`100%` PASS**。<br>另须满足：`T=1..2` QMV **`0` `uitofp` / `0` `uchar` / `0` `alloca`**；禁 `SK>1` 配 `RF>1`、禁 `-ffast-math` 下 `0x6400` 减法、禁在 ANE 上 `2×` 重复读取主干权重（非主干辅助 ANE 卸载仍可证伪） | `apple10-sram-spill-audit.json`（含 Layer 1–4 报告） |
| **G2.5** | **单份预重排内存上限** | `.miv v2/v2.1` 加载后空闲权重物理驻留满足 $M_{\text{resident,weights}} \le \mathbf{1.05\times} M_{\text{artifact}}$（消除在线重排 `~1.92×` 影子膨胀） | `post_load_phys_footprint_gb` vs 制品字节数 |
| **G2.6** | **`24 MHz` 子层剖析与 0 回退** | 支持 `HwCounterCollector` 与 `--profile-sublayers`，`< 10 s` 输出各子层 GPU ms 占比、`Eff. TF / P_NAX`、`GB/s / B_DRAM` 与快速路径覆盖率（主力投影 `0` BF16 意外回退） | `hw_counter_probe --mode model` / `--profile-sublayers` |
| **G2.7** | **多 SKU 校准隔离与 ANE 缓存键卫生** | 校准表严格绑定单一 `profile_id`（禁跨 SKU 借标）；GPU 预填核提速时**强制递增 `ane_cal_v*` 校准命名空间**并通过 Layer-0 Canary（`<= 0.96`）守门防负优化 | `calibrations/<profile_id>.json`、`ane_dual_offload.mm` 键审计 |
| **G2.8** | **双层隔离门控、`RowExact` 策略与参照系对齐** | 语义/契约分支走**显式架构族+语义标志**（禁裸形状），通用系统/微架构快核走**硬件与对齐不变量**（禁点锁死单模型维度）；大几何差异独立 `.metal`/后缀隔离、`// [MODEL:<ModelName>]` 源码注释、`plan_key_suffix()` 隔离、`LinearNumericPolicy::RowExactPortableV1` 安全回退（`PositionCoupledV1` 下精确 FP16/BF16 QSA 仍保持放行），以及基于目标制品真实 manifest 与 BF16 语义/`0-bit` SHA-256 确定性的参照系校准 | `rg "\[MODEL:"` 审计 + `m5_ctl.py --audit-diff` + `RowExact` 并发单测 + Stage 1 `T=1 vs T=64` 对拍 |

---

## 4. Gate 3 — Dim A–F + `1K–256K` 长上下文与 RAG 基准矩阵

### 4.1 净室执行协议

1. **独立子进程**：每个引擎与模式在独立进程运行（带 `flock` GPU 互斥锁），防 Metal 堆与峰值内存串扰。
2. **锁定输入与统计**：统一记录 `prompt_sha256`、`cached_tokens == 0`（冷测）；Dim A–E `warmups >= 2, repeats >= 5`（中位数验收）；Dim F `warmups >= 1, repeats >= 3`；物理内存统一用 XNU `task_vm_info.phys_footprint`（禁 `ps rss`）。

### 4.2 全维度门限总览

| 维度 | 套件与输出 | 硬通过门限（Fail-Closed） | 标杆目标（M5 Ultra 80c 实测参考） |
|---|---|---|---|
| **Dim A1**<br>*(常规 Prefill)* | `--suite dim_a`<br>`dim-a-prefill.json` | 无损 `BF16` MLP **`>= 85%`** $P_{\text{NAX,BF16}}$；**`W4A8` 活网主力子层 `>= 82%` $P_{\text{NAX,I8}}$**；`0` `bf16->f16`/`xsum`/`gather`/DRAM SwiGLU 税；`0` 瞬时非 KV RSS 爆炸 | `W4A8` `88%–98%` $P_{\text{NAX,I8}}$（`oQ4e` `155–167 TF`，`MXFP4` `150–155 TF`） |
| **Dim A2**<br>*(1K–256K 扩展与 RAG)* | `scripts/bench_m5ultra_prefill_matrix.py`<br>`prefill-256k-matrix.json` | 声明支持长上下文加速时：无稀疏 Dense `Sage2` 在 `16K–256K` 严快于 `Exact`；`W4A8 + Sage2 + MInf` `256K` 冷 TTFT 较无损 `BF16` 提速 **`>= 2.5×`**；**`10%/50%/90%` Multi-Needle NIAH `100%` 通过**；`CacheBlend` `16K–128K` 乱序 RAG 提速 **`>= 3.0×`** 且 `100%` 多跳 QA；`Dual-ANE` 开启态在 Canary 自动守门下 **`0` 回归** | `256K` `3.20×–3.26×`（`106.7–110.5 s` / `2,371–2,457 tok/s`）；`192/192` NIAH；`CacheBlend` `4.1×–4.6×`（`8,156 tok/s`） |
| **Dim B**<br>*(`T=1` Pure AR)* | `--suite dim_b`<br>`dim-b-ar-decode.json` | Dense `TDom=1` **`>= 90%`** $B_{\text{DRAM}}$（纯 GPU `TPOT <= 1.11× TPOT_floor`）；主机间隙 **`< 3%`**；`0 uitofp / 0 uchar / 0 alloca` | `95%–100%` $B_{\text{DRAM}}$；主机间隙 `< 2%`（27B MXFP4 `64.6 tok/s`、35B MoE `216.4 tok/s`） |
| **Dim C**<br>*(投机解码)* | `--suite dim_c`<br>`dim-c-spec-decode.json` | $S_{\text{spec}} > \mathbf{1.05\times}$（分母严格为 `PureAR`）；**默认 `PositionCoupledV1` 双跑 `0-bit` SHA + 无损 PPL/NIAH，跨 `M` SHA 对拍在 `RowExactPortableV1` 下 `100%` `0-ULP`**；`select+commit+glue < 5%`；暖请求 `0` 轮 `K=0` 冷探测 | Coding $S_{\text{spec}} \ge 2.5\times$（`185–187 tok/s`）；非计算 `< 3%` |
| **Dim D**<br>*(多流并发)* | `--suite dim_d`<br>`dim-d-batched-decode.json` | `B=2 >= 1.50×`、`B=4 >= 2.20×`（vs `B=1`）；`B=8 > B=4`；`B=4` 单流中位 `>= 55%` `B=1`；**`PositionCoupledV1` 双跑 `0-bit` SHA + `RowExactPortableV1` 跨 `M` `0-ULP`**；`1`-CB 原位采样 | `B=4` DFlash2 `497–501 tok/s`；35B `B=8` `846 tok/s` |
| **Dim E**<br>*(长上下文 & KVQuant)* | `--suite dim_e`<br>`dim-e-longctx-mem-prefix.json` | 混合架构 `2K→64K` 衰减 **`<= 10%`**（纯全注意力 `>= 65%` $B_{\text{DRAM}}$）；`affine4_g128` 压缩 **`>= 3.0×`** 且 `64K` 解码快于 `BF16`、预填差 `< 10%`（另可证伪 `int8/fp8` 中间档 KV）；**`0-bit` 确定性与无损精度门禁**；`0` Swap/`0` Jetsam；`prefix=2048` `100%` 命中 | 混合衰减 `<= 5%`（`-4.1%`）；`64K` Peak UMA `15.69 GiB` |
| **Dim F**<br>*(多轮滚动 & `<think>`)* | `--suite multiturn`<br>`multiturn-short-chat.json` | `B=1` 10 轮与 `B=4` 6 波命中率 **`>= 90%`**；重预填削减 **`>= 1.7×`**；AR 10 轮漂移 **`<= 32 MB`**（`0` pinned 驱逐、`0` 孤儿 Slab）；GPU 快照/恢复 **`<= 2.0 ms`**；支持 `<think>` 模型剥离思考链后仍命中预解码锚点；**`0-bit` 确定性**；单轮回归 `<= 1.0%` | 命中 `>= 92%`；AR 漂移 `+0.02 MB`；20K `<think>` Turn 2+ TTFT `0.25–0.30 s` |

---

## 5. Gate 4 — 数值质量、长稳、代码卫生与五文件证据包

### 5.1 数值质量与长上下文召回（Hard Gate）

| 检查项 | 方法 | 硬门限 |
|---|---|---|
| **源精度 Teacher-Forced PPL / KL** | C++ Teacher-Forced `4K` & `16K` 语料（`omlx_m5_prefill_matrix_bench --mode ppl`）+ WikiText-2 / 代码集 | 无损重排/核：`KL <= 1e-4`、`ΔPPL <= +0.02`；`W4A8`（含 `FWHT-64`）与 `KVQuant`：`16K ΔPPL <= +0.05`（推荐追平或优于 `M0`）；新编码（如 `mivfp4`）：4K/16K W4A8 PPL 不劣于同位宽 `MXFP4` 基线 |
| **多针长上下文召回（Multi-Needle NIAH）** | 覆盖 `1K–256K`（或声明最大上下文），每档同时埋入 `10% / 50% / 90%` 三针 | 无损与 `W4A8 + Sage2 + MInf` 均 **`100%`**（如 `192/192`）；`KVQuant` 折损 **`<= 2.0` pp** |
| **长序列零数值异常** | 连续生成 `>= 4,096` 步（短/长上下文 + 高温采样）与 `256K` 预填 | **`0` NaN、`0` Inf** |

### 5.2 稳定性、长时浸泡与 Clean-Mac 审计（Hard Gate）

- **万步 ICB 重放金丝雀**：`omlx_m5_inspect_icb_canary` `>= 10,000` 步 `100%` 逐位一致、`0` GPU Hang/Reset。
- **100 轮滚动浸泡压测**：第 10→100 轮 `phys_footprint` 漂移 **`<= 1%` 且 `<= 64 MB`**；结束时 `KvPagePool` 空闲页 `100%` 回弹、`0` 孤儿 Slab；`<think>` 双锚点无驱逐。
- **混合 OOM / Jetsam 与崩溃清理**：`1` Stock MLX + `1..2` Sidecar 压至 `0.95 × W_cap`，`trim_cache <= 100 ms` 零 Jetsam；宿主 `SIGKILL` 后 Sidecar **`<= 2.0 s`** 自退，`0` 孤儿进程、`0` `/tmp` 残留 `.sock`。
- **Clean-Mac `otool -L` 审计**：全部 Mach-O（`ninfer-metal-serve`、`mseries_backendd`、`m5rt_runner`、探针）仅允许 Apple 系统框架（`Metal`、`Foundation`、`CoreFoundation`、`IOKit`、`libc++.1`、`libSystem.B`、`libobjc.A`）；**严禁 `libmlx`、`libpython`、`/opt/homebrew/`、`/usr/local/`、`/Applications/Xcode`、`/Users/`**。

### 5.3 代码与编译卫生

- **零死调优字段与零死 PSO**：所有配置字段须有单测断言生效；未过 Gate 2.2 的实验核合入前物理删除；`-O3 -ffast-math` 仅限白名单 `.metal`（目前仅 `attention_affine4.metal` 与 `attention_nax_prefill.metal`），其余保持 `-fno-fast-math`。
- **确定性执行身份与全栈测试**：完整暴露 `ExecutionIdentityFields`（含全部 `.metallib` 有序 SHA-256 `kernel_bundle_id`）；单条 CMake 命令零警告从零构建，`ctest` + `pytest` + `swift test`（若触及 `miv-app/`）`100%` 通过。

### 5.4 五文件机读证据包

每次 Path A PR 或 Path B 认证申请随提交附上 `certification-evidence/<core-id>-<version>-<sku>/`，全部 5 文件顶层绑定一致的 `git_commit`、`core_version`、`core_abi_version`、`kernel_bundle_id` 与 `hardware_fingerprint`：

```text
certification-evidence/<core-id>-<version>-<sku>/
├── h0-capability.json             # Stage B H0 能力、DMA B_DRAM、P_NAX_BF16、P_NAX_I8、24 MHz 计数器与万步 ICB 校验
├── h1-calibration-<sku>.json      # 目标 SKU H1 标定、冷 DRAM 探针净增益与 prior_vs_measured_diff
├── dim-a-f-bench.json             # 净室 Dim A1/A2 (1K–256K) + Dim B–F 汇总、--profile-sublayers 与 phys_footprint
├── parity-report.json             # 0-ULP (Dim C/D/E/F)、4K/16K PPL/KL、1K–256K Multi-Needle NIAH、RAG QA 与 0 NaN/Inf
└── otool-audit.txt                # 全部 Mach-O otool -L、verify_apple10_sram_spills.py 4 层报告、100 轮浸泡与 CTest/Pytest 结果
```

---

## 6. 认证分级

- **`Tier 1 — SPI & Correctness Preview`**：通过 Gate 1（SPI v2 与能力检测）、Gate 2.4（四层 SRAM/零溢出审计）、Gate 4.2（`otool -L` 与崩溃清理）及 `0-ULP` / NIAH 正确性门禁，作为实验预览不授硅片认证徽章。
- **`Tier 2 — Silicon-Squeezed Certified Core`**：Gate 1–Gate 4（含 5 文件证据包与四层 Apple10 零溢出证明）`100%` 通过，且在至少 `1` 款真实 M5+ SKU 取得 `measured_qualified` 实测标定，列入官方支持清单并授予硅片认证徽章。
