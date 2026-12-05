# Qwen3.8-Flash-Next (`is_qwen4_exp`) 五大核心瓶颈修复 — GPT-6.2 Sol 实机验收与后续深挖移交单

- **移交时间**：2026-12-05
- **目标架构**：`Qwen3.8-Flash-Next`（内部标识 `is_qwen4_exp`：`180B-A6.04B`，48L = 36L GDN + 12L QSA，`512×10 MoE`，`4-stream HC`，`~29.8 GiB Engram/PLE`，内置 1L `MTP`）
- **目标运行包络**：256 GiB Apple M5 Ultra（Metal 工作集上限 `~207 GiB`），`max_concurrency = 2`，`max_context = 128K–256K`（`262144`），复用四档模型温度路由（`0.2 / 0.4 / 0.6 / 0.7`）、`PositionCoupledV1` 耦合采样、`SharedPinned + Session` 双区前缀缓存与 MTP 64-TG 验证核。

---

## 1. 工作区、分支状态与前置保护说明（必读）

1. **基线保护**：干净基线为 `main` 原提交 `33f35e6d`（已完整包含 `d448be24` 四档模型温度路由与 MIV 核心设置精简、`0600ced3` 同线程抢占、`33f35e6d` Claude Code 子代理抢占，零回退）。
2. **并行会话隔离提醒**：
   - 本地主仓库目录 `/Users/luochuhan/repo/omlx-backend-m5ultra-ninfer` 当前有另一并行会话正在 `feat/sgl-model-gateway` 分支上进行 `serve/rust` 网关改造，**请勿在该主工作区执行 `git checkout` / `git reset` / `git clean`**。
   - 本次五大工作流全部在独立干净 Worktree 中合入并完成本地全量编译与单测验证：
     - **本地集成工作区**：`/Users/luochuhan/.gemini/antigravity/worktrees/914f48f7-7b1e-4eb2-bf90-79a66cee3e95/integration-qwen4`
     - **集成分支**：`feat/qwen4-flash-next-5fixes`（`main` 分支引用亦已无损快进同步至同一最新提交，未推送远端）。
3. **M5 Ultra 远端预部署状态（开箱即测）**：
   - 实机 SSH：`scoltc@192.168.10.245`（Tailscale `scoltc@100.66.0.245`）
   - **生产 `:8080` 状态**：已确认恢复健康闲置（`/Applications/MIV.app` 托管 `Qwen3.8-27B-MIVFP4e-heretic-mlx`，`status: "ok"`, `active_requests: 0`）。
   - **远端隔离验收目录**：`/Users/scoltc/.cache/ninfer-checks/qwen4-5fixes-sol`
     - `src-base` + `build-base`：干净基线 `33f35e6d` 已完成 Release 编译（含 `ninfer-metal-serve`、`omlx_m5_prefill_matrix_bench`、`mseries_backendd` 与全套 `metallib`）；
     - `src-cand` + `build-cand`：修复后候选分支已完成 Release 编译（含 `71712901` 全部五路修复与 `metallib`）；
     - `run_all_step2.py`（仓库内同步版本：`scripts/bench_qwen4_flash_next_sol.py`）：支持 `--phases a,b,c,d` 分阶段或全量一键驱动，内置 `:8080` 双重空闲确认、快照保存、优雅退出与 `finally` 自动拉起恢复校验。

---

## 2. 五大工作流代码改动清单与本地单测结果

| Workstream | 核心根因与修复要点 | 关键修改文件 | Commit | 本地定向单测与门禁 |
|---|---|---|---|---|
| **A：QSA 稀疏选块与长程精度** | 1. `>2048` `qwen4_sparse_attention_*_bf16_hd256` 原先将 BF16 Q/K/V 无夹紧强转 `half4`（`>65504` 无归一化 V 通道溢出、`half4` 点积与 `fast::exp2` 误差经 4-stream HC 逐层放大），现改为 `bfloat4` 零舍入驻留 + **FP32 `Q·K` 点积 + `precise::exp` + FP32 V 累加** + Split-KV `half4` partial `[-65504, 65504]` 饱和保护；<br>2. `qwen4_inv_freq` / `qwen4_yarn_sincos` 改用 `precise::divide/pow/cos/sin` 消除 `4K–256K` 最高 8-ULP 相位漂移；<br>3. `qwen4_index_scores_nax` 改用 `precise::divide` 并在 `qwen4_index.h` 补齐 `flags=1` 冷页掩码；<br>4. `qwen_forward.cpp` `qsa_dense_guaranteed` 统一绑定 `qsa_table_ref`。 | `miv/kernels/qwen4_qsa.metal`<br>`miv/kernels/attention_sage2.metal`<br>`miv/src/qwen4_index.h`<br>`miv/src/qwen_forward.cpp`<br>`miv/tests/qwen4_qsa_opt_tests.mm` | `95cbe587` | `omlx_m5_qwen4_qsa_opt` **PASS**（4K/16K/256K 单核对照 MLX 公式选块重合 `99.80%`、余弦 `0.999881`）；3462 PSO `max_spill = 0B` |
| **B：长上下文冷启动 Prefill 加速** | 1. 非末块 `trunk_only` 跳过全行 `final_hc` 5 次分派；末块解锁 `extract_last_row_head`（单行 `qwen4_hc_all_mivfp4_fwht_t512`）+ MXFP4 `nax_head`；<br>2. 修复 `linear_base` 在 chunk prefill 下检查 `capacity == 1U` 导致 `explicit_t=1U` `lm_head` 漏掉 `pretiled_qmv_t1` 坠入标量慢核的 Bug；<br>3. 融合 `512×10 MoE` `qwen4_weighted_shared_combine` / `topk_reduce` 与 `W4A8` `4-stream HC` 三阶段动态激活量化（每 chunk 减少 **336 次分派 + 336 道屏障**，128K 预填省 **~936 GiB** DRAM 往返，0-ULP 逐位一致）；<br>4. 在 `ws_cap = min(workspace_rows, 24)`、`secondary <= 16` 保护下放开 `B=2` 双槽 Packed TTFT 预填与 1-tok 尾块协同，修正 `prime_mtp_tasks` `from_packed_primary = false`。 | `miv/src/qwen_forward.cpp`<br>`miv/src/qwen4_forward_ops.h`<br>`miv/src/native_backend.cpp`<br>`miv/src/w4a8_nax.h`<br>`miv/kernels/qwen4_hc_ple.metal`<br>`miv/kernels/w4a8_nax.metal`<br>`miv/tests/qwen4_prefill_opt_tests.mm` | `fe046ff1`<br>`71712901` | `omlx_m5_qwen4_prefill_opt` **PASS**（融合核 0-ULP 一致，末行余弦 `>=0.9999`，B=2 TTFT 逐 token 一致）；3462 PSO `max_spill = 0B` |
| **C：30 GiB Engram 水位与 2 槽 `mmap` 合批** | 1. 新增 `stage_ple_packed(slices)`，按槽独立读取私有 `sp.ple_tokens` 历史边界计算 N-gram 索引（零跨槽串扰），拼接写入连续 staging 缓冲，彻底移除 `qwen4_needs_cpu_ple_staging()` 对 `batchable()`、`use_packed_batch` 与 Packed TTFT 的阻塞；<br>2. 新增 `resolve_auto_ple_residency` 与 `inspect_artifact_ple_split`：256 GiB M5 Ultra（可用预算 `≥180 GiB`、单模型、`max_concurrency <= 2`、`max_context <= 262144`）下 `ple_residency = "auto"` 默认优选 `resident`，超包络或多模型并存时平滑回退 `mmap`（且 `MultiModelHost` 不再对 `mmap` 虚扣 30 GiB）；<br>3. 将 Resident Engram（`~29.8 GiB`）、`4-stream HC` 工作区/备份、36L GDN 状态槽与 `UmaCheckpointPool` 精确纳入 `UmaMemoryArbiter` 与 85%/100% 准入让行水位门（`SharedPinned` 纯内存释放，`kvmem_written_bytes_total == 0`）。 | `miv/src/qwen4_forward_ops.h`<br>`miv/src/materialization.cpp`<br>`miv/src/native_backend.cpp`<br>`miv/src/qwen_forward.cpp`<br>`serve/src/serve/multi_model_host.cpp`<br>`serve/apps/ninfer_metal_serve.cpp`<br>`miv/tests/qwen4_rollback.cpp` | `84aa77bb`<br>`71712901` | `omlx_m5_qwen4_rollback`、`omlx_m5_qwen4_concurrency`、`omlx_m5_serve_e2e`、`omlx_m5_kv_page_pool_actkv` **全部 PASS** |
| **D：`512×10 MoE` + MTP 动态深度校准** | 1. 建立 `is_qwen4_exp` 专属唯一专家曲线 `U(M, B)`（`kQwen4TokenCorrelation = 0.84`, `kQwen4RoutedWeightShare = 0.36`）及跨越 `hc_all_t512 (<=6)` → `BM8 (<=8)` → `moe9_bt (<=24)` 的核分派阶跃乘子；<br>2. 对齐四档温度路由初始先验（`0.2 -> 0.84`、`0.4 -> 0.72`、`0.6 -> 0.62`、`0.7 -> 0.52`）与 `K=0` 探针阈值 `0.58`；<br>3. 新增 `allocate_qwen4_mtp_batch_depths`：`B=2` 同构双 MTP 严守 `M_total <= 8`（每槽 `K=2..3`），`B=2` `MTP + T=1` 异构合批时主槽可用满 `M_slot0 <= 7`（`K=4..5`），并以独立 `het_batch_` 桶隔离同构/异构耗时统计。 | `miv/src/spec_controller.h`<br>`miv/include/omlx_m5/mtp_forward.h`<br>`miv/src/mtp_forward.cpp`<br>`miv/src/native_backend.cpp`<br>`miv/tests/spec_controller_tests.cpp` | `9c3f5391` | `omlx_m5_spec_controller` **PASS**（0 警告 `-Werror`） |
| **E：`B=2` 异构宽度混合 Packed CB** | 1. `PackedShapeKey::verify_mask` 解耦逐切片 `s.verify` 与提交逻辑（Verify 槽进 `TargetGpuVerifier` + `commit_prefix` 回滚，AR 槽当场 `commit(1)`）；<br>2. 36L GDN 同一 Wave 内逐槽并发发射 `gdn_t1_conv_recurrent_norm_gate_inplace`（AR）与 `gdn_verify_t8_mega`（Verify + 私有 replay 快照）；<br>3. **修复采样关键隐蔽 Bug**：`any_verify` 全行 `lm_head` 分支补齐向 `!slot_verify(b_idx)` 槽散射 `sp.last_logits`（`batch_logits_buffer()`）；<br>4. 放开 `native_backend.cpp` `qwen4_slices_eligible` 混合合批门控，对 Claude Code 旁路 `StructuredClassifier` 请求跳过 MTP priming 直走 `T=1` AR，新增 `packed_mixed_batch_calls` / `packed_mixed_batch_tokens` 遥测。 | `miv/src/qwen_forward.cpp`<br>`miv/src/native_backend.cpp`<br>`miv/include/omlx_m5/types.h`<br>`miv/apps/mseries_backendd.cpp`<br>`miv/bindings/python_module.cpp`<br>`miv/tests/qwen4_concurrency_tests.cpp` | `969a5594` | `omlx_m5_qwen4_concurrency` **PASS**（`[4,1]`、`[1,4]`、`[4,2]+部分拒绝回滚` 与逐槽串行逐位置 logits/GDN/PLE/QSA/KV 状态严格一致） |

**合入后本地集成全套回归结果**（`integration-qwen4`）：
- `omlx_m5_prefill_sram_spill_audit`（15 metallibs / 3462 PSOs，`max_spill_bytes = 0`）：**PASS**
- `omlx_m5_spec_controller`、`omlx_m5_qwen4_primitives`、`omlx_m5_qwen4_qsa_opt`、`omlx_m5_qwen4_prefill_opt`、`omlx_m5_qwen4_hc_ple_opt`、`omlx_m5_qwen4_rollback`、`omlx_m5_qwen4_concurrency`、`omlx_m5_kv_page_pool_actkv`、`omlx_m5_serve_e2e`、`pytest miv/tests/test_qwen4_exp.py`：**11/11 全绿 PASS**。

---

## 3. 交由 GPT-6.2 Sol 执行的实机回归与遗留深挖工作单

### 3.1 已采集的实机 Phase A 中期结果与深挖指引（重点关注！）

在暂停前，`verifier` 已在 `m5ultra` 上跑完 **Phase A（`4096` 同权重 `Qwen3.8-Flash-Next-oQ4e-mtp-MIV` vs 现成 `/Users/scoltc/.cache/ninfer-checks/qwen4-engram.5856Wl/ref-4096.npy` & `ref-qsa.json`，`bf16 KV / chunk=64`）**，原始输出已保存在 `/Users/scoltc/.cache/ninfer-checks/qwen4-5fixes-sol/results/phase_a_qsa.json` 与 `results/qsa/native-{4096,16384}.{bin,json}`：

| 对比版本 | `4096` 末层 Logits 余弦 | Top-1 Token (Native / MLX) | 第 3 层 QSA 选块重合 | 第 47 层 QSA 选块重合 |
|---|---:|---:|---:|---:|
| 修复前基线 (`33f35e6d`) | `0.987325` | `760 / 760` | `504 / 512` (`98.44%`) | `471 / 512` (`91.99%`) |
| 当前候选 (`71712901`) | `0.989413` (+0.0021) | `760 / 760` | **`506 / 512` (`98.83%`, 达标)** | `463 / 512` (`90.43%`, **未达 `≥98%`**) |

#### 给 GPT-6.2 Sol 的根因诊断与下一步排查建议：
1. **为什么单核 QSA 对照已达 `99.80%` 重合 / `0.99988` 余弦，整模第 47 层仍掉到 `90.43%`？**
   - 关键证据：在 **`16 tokens` 纯稠密窗口**（`seq_len = 16 <= 2048`，**100% 不触发 QSA 稀疏选块**，见 `qualification/oq-matched-postfix.json`）下，`oQ4e-mtp-MIV` 原生与 MLX 同权重余弦本身就只有 **`0.996062`**（而非单算子预期的 `>=0.9995`）！
   - 第 3 层（前面仅经过 3 层 GDN + HC + MoE）QSA 选块重合已达 **`98.83%`（506/512）**；但经过中间 44 层（33L GDN + 11L QSA + 44× `4-stream HC` + 44× `512×10 MoE`）逐层推进后，隐状态微小差异累积使第 47 层 `index_qk_proj` 打分在 top-512 阈值边缘翻转了 ~49 个边界块。
2. **建议 GPT-6.2 Sol 执行的精准二分定位（无需盲猜）**：
   - **Step A1（二分逐层隐状态发散源）**：用 `omlx_m5_prefill_matrix_bench`（或 `inspect_tensors`）与 `/Users/scoltc/repo/omlx-backend-m5ultra-ninfer/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat` 在 **16 tokens**（先排除 QSA 稀疏选块干扰！）逐层对比 Layer 0..10 的 `(hc_hidden, norm, gdn_out, qsa_out, moe_out, ple_out)` 余弦，10 分钟内即可精确定位 `0.996062` 来自：
     - (i) `oQ4e` MIV 重排权重/偏置/group-scale 解码与 MLX `nn.QuantizedLinear` 的细微差异；
     - (ii) 36L GDN chunk prefill（`chunk=64` WY / 递推核）与 MLX GDN 参考的浮点序差异；
     - (iii) `4-stream HC` 动态混合系数（`hc_down / hc_up / rms_norm`）或 `qsa_index_body_p5` 4-token 压缩块池化/权重聚合（`index_weights` 激活函数/缩放）的微小公式差异。
   - **Step A2（补齐 `16384` MLX 参考环境）**：`m5ultra` 的 `/Users/scoltc/repo/omlx-backend-m5ultra-ninfer/omlx/.venv` 已安装 `mlx` 但未装 `mlx_vlm`；可在独立 venv 安装 `mlx-vlm` 或修改 `/Users/scoltc/.cache/ninfer-checks/qwen4-5fixes-sol/results/qsa/run_mlx_16k.py` 直接用 `mlx` 加载 `Jundot/Qwen3.8-Flash-Next-oQ4e-mtp` 生成 `ref-16384.npy` 与 `ref-qsa-16384.json`（原生 `native-16384.bin` 与 `native-qsa-16384.json` 已在远端生成完毕）。

---

### 3.2 一键执行剩余实机回归套件（Phase B / C / D）

远端 `build-base`（`33f35e6d`）与 `build-cand`（`71712901`）二进制及驱动脚本已全部就位。GPT-6.2 Sol 只需 SSH 登录 `m5ultra` 执行以下命令即可串行跑完全部剩余门禁（含自动暂停与恢复 `:8080`）：

```bash
ssh scoltc@192.168.10.245 '
  /Users/scoltc/repo/omlx-backend-m5ultra-ninfer/omlx/.venv/bin/python3 \
    /Users/scoltc/.cache/ninfer-checks/qwen4-5fixes-sol/run_all_step2.py \
    --phases b,c,d \
    2>&1 | tee /Users/scoltc/.cache/ninfer-checks/qwen4-5fixes-sol/results/run_bcd.log
'
```

（若已同步修复了 3.1 节的 `oQ4e` 逐层对齐问题，只需把改动 `rsync` 到 `/Users/scoltc/.cache/ninfer-checks/qwen4-5fixes-sol/src-cand/`，执行 `PATH="/Users/scoltc/.local/bin:$PATH" ninja -C /Users/scoltc/.cache/ninfer-checks/qwen4-5fixes-sol/build-cand ninfer-metal-serve omlx_m5_prefill_matrix_bench mseries_backendd`，然后不带 `--phases` 跑全量 `a,b,c,d` 即可！）

---

### 3.3 实测验收回填总表（供 GPT-6.2 Sol 跑完回填）

脚本跑完后会自动写出结构化汇总 `/Users/scoltc/.cache/ninfer-checks/qwen4-5fixes-sol/results/stage2_full_summary.json`（及分项 `phase_a_qsa.json`、`phase_b_prefill.json`、`phase_c_serve.json`、`phase_d_uds.json`、`prod_8080_restored.json`），直接按下表核对签收：

| 门禁类别 | 具体指标（模型：`Qwen3.8-Flash-Next-MIVFP4e-P3`，256 GiB M5 Ultra） | 目标门槛 | 对应 JSON 字段路径 | 当前状态 |
|---|---|---|---|---|
| **1. 精度门禁** | `4096` QSA 选块重合率（L3 / L47）与末层余弦 | 重合 `≥98%`，余弦 `≥0.998` | `phase_a_qsa["4096"]` | L3 `98.83%` 通过，L47 `90.43%` / cos `0.9894` 待按 3.1 深挖 |
| | `16384` QSA 选块重合率（L3 / L47）与末层余弦 | 重合 `≥98%`，余弦 `≥0.998` | `phase_a_qsa["16384"]` | 原生件已出，待补齐 `mlx_vlm` 参考重跑 |
| | `128K` 暖续写三组多跳 Passkey 召回（ORION / LYRA / VELA） | **3 / 3 (100%)** | `phase_c_serve.passkey["128k"]` | 脚本已就绪，待执行 Phase C |
| | `256K` 暖续写三组多跳 Passkey 召回（ORION / LYRA / VELA） | **3 / 3 (100%)** | `phase_c_serve.passkey["256k"]` | 脚本已就绪，待执行 Phase C |
| **2. 冷/热 TTFT** | `32K` 冷预填 tok/s：`33f35e6d` 基线 vs `71712901` 候选 | 显著提速且 `argmax` 一致 | `phase_b_prefill.{baseline,candidate,speedup}["32768"]` | 双端二进制已编好，待执行 Phase B |
| | `128K` 冷预填 tok/s：`33f35e6d` 基线 vs `71712901` 候选 | 显著提速且 `argmax` 一致 | `phase_b_prefill.{baseline,candidate,speedup}["131072"]` | 双端二进制已编好，待执行 Phase B |
| | `SharedPinned` 前缀缓存命中后 `32K / 128K / 256K` 热续写 TTFT | 毫秒级热恢复 | `phase_c_serve.warm_ttft_32k` & `passkey[*].warm_ttft_ms` | 脚本已就绪，待执行 Phase C |
| **3. 吞吐与并发** | `B=1` 四档温度路由单流吞吐与 MTP 接受率（省略 `temperature` 自动路由 `T=0.2 / 0.4 / 0.6`） | 记录 tok/s、`accept_rate`、`mean_k` / `depth_rounds` | `phase_c_serve.b1_temp` & `phase_d_uds.auto.b1_*` | 脚本已就绪，待执行 Phase C/D |
| | `B=2` 同构双 MTP 并发总吞吐（`M_total <= 8` 控制验证） | 双槽 Packed 合批生效，高于单槽吞吐 | `phase_c_serve.b2.homogeneous` & `phase_d_uds.{auto,mmap}.b2_homogeneous` | 脚本已就绪，待执行 Phase C/D |
| | `B=2` 异构（Slot 0 主代理 MTP + Slot 1 `StructuredClassifier` `T=1`）混合合批命中率与总吞吐 | `packed_mixed_batch_calls > 0`，记录命中率与总 tok/s | `phase_c_serve.b2.heterogeneous_http` & `phase_d_uds.{auto,mmap}.b2_heterogeneous` | 脚本已就绪，待执行 Phase C/D |
| **4. 内存与生产安全** | `ple_residency = "auto"` 自动选中 `resident`（`~29.8 GiB` 常驻）且 `mmap` 合批亦可用 | `ple_residency_effective == "resident"` | `phase_c_serve.mem_boot` & `phase_d_uds` | 脚本已就绪，待执行 Phase C/D |
| | 全程 `vm_stat` Pageouts / Swapouts 增量 | **严格 `0`** | `phase_c_serve.memory_safety.vm_delta` & `total_vm_delta` | 脚本已就绪，待执行 Phase B/C/D |
| | `ActKV / NVMe` 意外写盘字节数 (`kvmem_written_bytes_total`) | **严格 `0 B`** | `phase_c_serve.memory_safety.end.kvmem_written_bytes_total` | 脚本已就绪，待执行 Phase C |
| | 验证后 `m5ultra` `:8080` 常驻生产服务恢复闲置健康 | `status == "ok"`, `active_requests == 0` | `prod_8080_restored.json` | **当前已验证恢复健康闲置** |
