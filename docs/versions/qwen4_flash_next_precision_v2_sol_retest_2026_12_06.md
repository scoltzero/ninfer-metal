# Qwen3.8-Flash-Next (`MIVFP4e-P3`) 确定性与算子精度修复 V2 — GPT-6.2 Sol 复测交接手册

- **日期**：2026-12-06
- **独立工作区**：`/Users/luochuhan/.gemini/antigravity/worktrees/914f48f7-7b1e-4eb2-bf90-79a66cee3e95/precision-qwen4`
- **交付分支**：`codex/qwen4-flash-next-precision`（基于 `fd60c5b9c806715a02d0c9bcbd5e0584b28a528d`，未 `git push`，主目录 `/Users/luochuhan/repo/omlx-backend-m5ultra-ninfer` 100% 未触碰）
- **主力生产模型**：`/Volumes/p44pro/models/Qwen3.8-Flash-Next-MIVFP4e-P3`（`MIVFP4e + FWHT64`，非 `oQ4e/affine4`）

---

## 1. 范围收敛与工程边界说明（必读）

根据产品侧最终确认：线上实际服役的主模型为自研量化 **`Qwen3.8-Flash-Next-MIVFP4e-P3`**（走 `MIVFP4e + FWHT64` 核，不走 `oQ4e` 的 `affine4`，参考端亦非官方 MLX `SwitchGLU`）。按 `stop-that-shit` 原则：

1. **完整保留并合入对 `MIVFP4e-P3` 真正有效的全部硬件确定性、FP32 精度提升与构建依赖修复（Step 1 + Step 2 + Step 3 + 通用无损项）**。
2. **明确剥离并丢弃为迎合 `oQ4e/affine4` MLX 中间 BF16 截断顺序而人为降低 Native FP32 累加精度的实验改动**（包括 `p0b`、`p0b_fma`、取消 `- 1024.0f * sc` 偏移相消、以及把 MoE/PLE/GDN 的 FP32 归约强行截断回 BF16 的 Step 4 实验提交）。

---

## 2. 已合入提交与修复清单（`fd60c5b9..HEAD`）

| 模块 | Commit | 核心根因与修复内容 | 关键文件 |
|---|---|---|---|
| **Step 1：QSA 双 Die 确定性与两趟 FP32 Split-KV** | `bb86009d`<br>`9dde5cb1` | 1. 废除 `count > 512` 跨 UltraFusion 双 Die 单 dispatch 内 `atomic_store_explicit(relaxed)` 后紧接非原子 `uint4` 向量读与 12 层复用 `done_buf[0]` 自清零模式，改为顺序发射 `prep` -> `scores` -> `select` compute dispatches，利用 Metal 硬件屏障保证双 Die SLC/L1 一致性；<br>2. 修复 `qwen4_index_select` / `qwen4_index_select_kv_accel` / `qsa_index_select_from_atomic_u32` 基数扫描中 `remaining` 的 WAR 竞态；<br>3. 修复 `qwen4_index_scores` 通用 `q_sh` 分支前按 SIMDgroup 早退导致的非一致 `threadgroup_barrier`（`9dde5cb1`）；<br>4. 在单槽（`qwen4_index.h`）、打包批解码（`qwen_forward.cpp`）与 MTP（`mtp_forward.cpp`）三处统一启用 BF16 KV 两趟 FP32 Split-KV（`qwen4_sparse_attention_split_partial_bf16_f32_hd256` + `qwen4_sparse_attention_split_merge_f32_hd256`），新增 HDR BF16 分段回归。 | `miv/kernels/qwen4_qsa.metal`<br>`miv/src/qwen4_index.h`<br>`miv/src/qwen_forward.cpp`<br>`miv/src/mtp_forward.cpp`<br>`miv/src/qwen_memory.cpp`<br>`miv/tests/qwen4_qsa_opt_tests.mm` |
| **Step 2：宽块预填分界与融合 HC 阈值** | `0fce3f7b` | 1. `nax_wide_prefill_min_tokens()` 默认值由 `64u` 调为 `65u`（`T <= 64` 保持高精度 Split-K，默认 `chunk_size = 512` 冷预填继续满速走宽块 NAX）；<br>2. 非 W4A8 且非 `MIVFP4` 的 BF16 `hc_read` 融合行数上限放宽至 `t <= 64`（`MIVFP4e` 维持原 `t <= 24` 最优路径不变）。 | `miv/src/nax_common.h`<br>`miv/src/qwen4_forward_ops.h`<br>`miv/tests/step2_wide_nax_tests.cpp` |
| **Step 3：GDN `dv16_flex_c64` 消除 BF16 截断（0 B Spill）** | `d21c1a84`<br>`73c5d7b5`<br>(`28551096`) | 1. 严守不碰 legacy `dv64`；在 M5 Ultra 实际调度的 `dv16_flex_c64` Stage 2 中，将跨块 FP32 状态 `state_sg`（`pred = nk @ S_old` 与 `hist = nq @ S_old`）、TG 内 `rhs/delta` 以及 `ctrl_solve/ctrl_mqk`（`kCtrlStrideBytes = 33536`）全部升级为 `hi + lo` 双 BF16 残差两轮累加；<br>2. 压缩 `conv_dv16_flex_c64` 峰值 VGPR，维持 `10,240 B <= 16,384 B` TG SRAM 与 **0 B register spill**；<br>3. 4096-token Qwen4 单算子对顺序 FP32 参考：`cos = 0.9999999793`，`max_abs_diff` 从 `0.03125` 降至 **`3.67e-6`**；通用 `b3_gdn` `T=128` `cpu_state_max = 0.000604 <= 0.002000`。 | `miv/kernels/gdn_chunk_nax.metal`<br>`miv/kernels/cache_blend.metal`<br>`miv/src/gdn_prefill.h`<br>`miv/src/qwen_memory.cpp`<br>`miv/tests/gdn_chunk_nax_tests.cpp`<br>`miv/tests/prefill_sram_spill_audit_tests.mm` |
| **构建依赖修复** | `9204250c` | 在 `omlx_m5_compile_metallib` 的 `DEPENDS` 中补齐全部 6 个 `miv/kernels/*.h` 头文件，根除改头文件不触发 `.air` 重编的增量构建隐患。 | `miv/CMakeLists.txt` |

---

## 3. M5 Ultra 实机验证结果汇总（2026-12-06）

远端预编译与实测证据目录：`scoltc@192.168.10.245:/Volumes/p44pro/qwen4-v2-verify/s4-ablation/`（构建产物位于 `build/`，实测 JSON 位于 `v2_p3_final/`）。测试全程遵守生产安全红线，未启停或修改任何生产配置（测试窗口内机器处于用户主动腾空的纯空闲状态，`:8080` 无常驻进程）。

### 3.1 `MIVFP4e-P3` 连续复跑 0-bit 确定性（`v2_p3_final/summary.json`）

固定 `OMLX_M5_PREFILL_CHUNK_SIZE=64`，同时覆盖生产默认 `affine4_g128` KV 与 `bf16` KV（验证两趟 FP32 Split-KV 路径）：

| KV 模式 | 序列长度 | Run 1 & Run 2 Top-1 (`argmax`) | Logits `.bin` SHA-256（两次复跑） | QSA `.qsa` SHA-256（两次复跑） | 0-bit Diff |
|---|---:|---:|---|---|---|
| `affine4_g128` | `16` | `279 / 279` | `160c7fc2e693f36a...`（一致） | `44136fa355b3678a...`（一致） | **PASS (`true`)** |
| `affine4_g128` | `4096` | `69355 / 69355` | `b0f5f25b8a2fe2ca...`（一致） | `5775b924fa8ff65f...`（一致） | **PASS (`true`)** |
| `affine4_g128` | `16384` | `32480 / 32480` | `f8da98621cc88a5e...`（一致） | `1344f164db8b29ef...`（一致） | **PASS (`true`)** |
| `bf16` | `4096` | `69355 / 69355` | `c8adbb3c1f051eb4...`（一致） | `a9ce57a97d5a204a...`（一致） | **PASS (`true`)** |
| `bf16` | `16384` | `32480 / 32480` | `d5e54b118688b953...`（一致） | `f302a325924d1ec3...`（一致） | **PASS (`true`)** |

> [!NOTE]
> 附 `oQ4e-mtp-MIV` 同源权重在纯 Step 1+2+3（`s123_28551096`，见 `/Volumes/p44pro/qwen4-v2-verify/s123/runs_baseline/summary.json`）下的归档读数供参考：16/4096/16384 同样 100% 0-bit diff，Top-1 全部对齐参考（`279 / 69355 / 32480`），`16` 末层余弦 `0.998244`（整块 `0.998779`），`4096` **L3 QSA 选块重合达 `511/512 (99.80%)`**（`16384` L3 `508/512 (99.22%)`、末层余弦 `0.995133`）；未做 `oQ4e` 专属 BF16 舍入迎合时 `4096` L47 为 `443/512`（余弦 `0.975323`），属 512 选 10 边缘专家在两种量化/累加约定下的已知分叉，不影响主模型 `MIVFP4e-P3`。

### 3.2 Apple10 硬件 PSO 审计与定向 CTest 门禁（`v2_final_spill_audit.log`、`v2_final_ctest.log`）

- **Apple10 全量 PSO 零溢出审计**：15 个 `.metallib`、共 **3,462 / 3,462** 个 PSO（含 974 个 prefill zero-spill PSO）全部通过，`max_spill_bytes == 0`，`max_tg_sram_bytes == 16384`。
- **12 项定向 CTest 全绿通过**：
  - 原有 6 项：`omlx_m5_provider_sidecar`、`omlx_m5_kv_page_pool_actkv`、`omlx_m5_qwen4_encoder_fixture`、`omlx_m5_qwen4_rollback`、`omlx_m5_qwen4_concurrency`、`omlx_m5_serve_e2e`；
  - 算子专项 6 项：`omlx_m5_qwen4_qsa_opt`（含 HDR BF16 Split-KV）、`omlx_m5_b3_gdn`、`omlx_m5_gdn_chunk_nax`、`omlx_m5_step2_wide_nax`、`omlx_m5_qwen4_primitives`、`omlx_m5_qwen4_hc_ple_opt`。
  - *附加说明*：合成 2 层随机 BF16 小模型测试 `omlx_m5_qwen4_prefill_opt` 中，`64+16` 分块预填对 `80` 整块参考 `cos_chunk = 0.999986` 且选块/采样完全一致（`[18,32]`、`token=93`），但自 `95cbe587` 切为 `precise::sin/cos` 后第 79 步随机权重存在 `T=64` NAX 与 `T=1` 1-ULP 边界选块翻转，非本轮回归。

### 3.3 `MIVFP4e-P3` 在线 `0 B` KVMem、128K/256K Passkey 与异构合批（`v2_p3_final/summary.json`、`pair_and_kvmem.json`）

- **自动常驻与在线零 KVMem 写盘**：
  - `ple_residency = "auto"` 自动选中 `"resident"`（`ple_resident_bytes = 32,000,153,600 B`，启动常驻 `134.08 GB`，256K 峰值 `140.78 GB`）；
  - 干净启动跑完 `32K` `SharedPinned` 冷/热前缀 + 并发套件：`kvmem_written_bytes_total == 0 B`、`kvmem_offloaded_bytes == 0 B`、`kv_evicted_pages_total == 0`；在连续跑满 `32K -> 128K -> 256K` 三跳全流程期间，`SharedPinned` 阶段在线 KVMem 写入增量同样严格为 **`0 B`**（注：若单实例连续灌入超过 8 条互不相同的短 `Session` 会话触发会话环容量淘汰，淘汰条目会按设计落盘 `psess_*.kvsc`；退出持久化生成的临时测试归档已全部清理）。
  - **系统 `vm_stat` 计数（单独如实报告）**：`32K + 128K + 256K` 全程整机 `swapouts = 0`、`swapins = 0`、`pages_compressed = 0`、`pageouts = 6`。
- **长程召回与热前缀 TTFT**：
  - `32K`：冷 `8325.55 ms` -> 热 **`102.31 ms`**（首轮 `103.58 ms`，答对 `849201`）；
  - `128K` 三跳 Passkey：**`3/3 (100%)`**（`849201 / 537914 / 206483`），冷 `29428.53 ms` -> 热 **`135.42 ms / 137.73 ms`**；
  - `256K` 三跳 Passkey：**`3/3 (100%)`**（`849201 / 537914 / 206483`），冷 `60817.93 ms` -> 热 **`167.91 ms / 165.92 ms`**。
- **同工作量 `128 + 128` HTTP 主请求 + `StructuredClassifier` 并发合批**：
  - 单独执行：`solo_main`（128 tok）`0.7618 s` + `solo_classifier`（128 tok）`1.3055 s`，顺序合计 **`2.0673 s`**；
  - 双路并发（每次使用全新不命中缓存的提示词，含冷预填开销）：耗时 `2.1278 s / 1.8848 s / 1.8237 s`（中位 **`1.8848 s`**，热前缀复测口径约 `1.62 s`），专用异构合批计数器 `ninfer_metal_packed_mtp_classifier_calls_total` 稳定命中 **`46 / 56 / 61` 次**。

---

## 4. GPT-6.2 Sol 一键复测指南

> [!IMPORTANT]
> 1. 所有远端 `ssh / scp / rsync` 命令请统一附带 `-o ServerAliveInterval=10 -o ServerAliveCountMax=3`，避免长任务半开连接挂死；
> 2. 复测前请先检查 `curl -sf http://127.0.0.1:8080/health`：若生产 `:8080` 正在运行，严禁暂停、重启或修改其配置，一律使用临时端口与独立 `--kvmem-disk-path`；
> 3. 构造 HTTP `StructuredClassifier` 请求时（`response_format: {"type": "json_object"}`），**请勿显式传入 `chat_template_kwargs.enable_thinking`**，否则 `classify_request_intent_prerender`（`serve/src/serve/request_intent.cpp:513`）会将其视为调用方显式控制思考而跳过 `StructuredClassifier` 角色标记。

### 4.1 复核本地分支与改动范围

```bash
cd /Users/luochuhan/.gemini/antigravity/worktrees/914f48f7-7b1e-4eb2-bf90-79a66cee3e95/precision-qwen4
git status -s
git log --oneline fd60c5b9..HEAD
git diff --stat fd60c5b9..HEAD -- miv/ serve/
```

### 4.2 远端一键重跑 Apple10 PSO 审计与 12 项定向 CTest

远端 `/Volumes/p44pro/qwen4-v2-verify/s4-ablation/src` 与 `build` 已同步最新源码并完成 Release 编译，可直接复跑：

```bash
ssh -o ServerAliveInterval=10 -o ServerAliveCountMax=3 scoltc@192.168.10.245 '
  set -euo pipefail
  BDIR=/Volumes/p44pro/qwen4-v2-verify/s4-ablation/build
  CTEST=/Users/scoltc/repo/omlx-backend-m5ultra-ninfer/omlx/.venv/lib/python3.12/site-packages/cmake/data/bin/ctest
  "$BDIR/miv/omlx_m5_prefill_sram_spill_audit_tests" "$BDIR/miv/metallib" --all | tail -n 20
  TEST_HOME=$(mktemp -d /tmp/qwen4_sol_ctest.XXXXXX)
  trap "rm -rf \"$TEST_HOME\"" EXIT
  HOME="$TEST_HOME" "$CTEST" --test-dir "$BDIR" --output-on-failure -R \
    "^(omlx_m5_provider_sidecar|omlx_m5_kv_page_pool_actkv|omlx_m5_qwen4_encoder_fixture|omlx_m5_qwen4_rollback|omlx_m5_qwen4_concurrency|omlx_m5_serve_e2e|omlx_m5_qwen4_qsa_opt|omlx_m5_b3_gdn|omlx_m5_gdn_chunk_nax|omlx_m5_qwen4_hc_ple_opt|omlx_m5_qwen4_primitives|omlx_m5_step2_wide_nax)$"
'
```

### 4.3 远端复跑 `MIVFP4e-P3` 0-bit 确定性、128K/256K Passkey、`0 B` KVMem 与异构合批

```bash
# 1) 快速复验（约 45 秒）：32K SharedPinned 0 B KVMem 写盘 + 128+128 MTP+StructuredClassifier 并发合批计数
ssh -o ServerAliveInterval=10 -o ServerAliveCountMax=3 scoltc@192.168.10.245 \
  '/Users/scoltc/repo/omlx-backend-m5ultra-ninfer/omlx/.venv/bin/python3.12 /Volumes/p44pro/qwen4-v2-verify/s4-ablation/verify_p3_pair_and_kvmem.py'

# 2) 完整复验（约 6 分钟）：16/4096/16384 双 KV 模态连续 2 次 0-bit diff + 32K/128K/256K 三跳 Passkey & 自动清理临时缓存
ssh -o ServerAliveInterval=10 -o ServerAliveCountMax=3 scoltc@192.168.10.245 \
  '/Users/scoltc/repo/omlx-backend-m5ultra-ninfer/omlx/.venv/bin/python3.12 /Volumes/p44pro/qwen4-v2-verify/s4-ablation/verify_p3_final.py'
```

### 4.4 签收后合入集成分支指引

复测确认无误后，可在独立集成工作区 `/Users/luochuhan/.gemini/antigravity/worktrees/914f48f7-7b1e-4eb2-bf90-79a66cee3e95/integration-qwen4`（分支 `feat/qwen4-flash-next-5fixes`）直接快进合入 `codex/qwen4-flash-next-precision`：

```bash
git -C /Users/luochuhan/.gemini/antigravity/worktrees/914f48f7-7b1e-4eb2-bf90-79a66cee3e95/integration-qwen4 \
  merge --ff-only codex/qwen4-flash-next-precision
```
