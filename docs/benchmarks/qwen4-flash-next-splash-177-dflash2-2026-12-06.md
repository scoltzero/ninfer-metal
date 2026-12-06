# Qwen3.8-Flash-Next 对标 Splash 1.7.7 与 DFlash2 全量差距补齐验收报告（2026-12-06）

- **测试硬件**：Apple M5 Ultra（80 核 Apple10 NAX GPU，1,100 GB/s UMA，256 GiB，`scoltc@192.168.10.245`）
- **生产主模型**：`/Volumes/p44pro/models/Qwen3.8-Flash-Next-MIVFP4e-P3`（`180B-A6.04B`，36L GDN + 12L QSA，`h=2560, f=640, hc_count=4, hc_lowrank=320`，`512×10 MoE`，`~30 GiB PLE`）
- **新增 DFlash2 伴生模型包**：
  - `Q8`（`/Volumes/p44pro/models/Qwen3.8-Flash-Next-DFlash2-Q8`，`740 MiB / 8.5 bpw`，`45.133 dB` SQNR，SHA256 `7a45743c0372d469...`）
  - `MIVFP4`（`/Volumes/p44pro/models/Qwen3.8-Flash-Next-DFlash2-MIVFP4`，`521 MiB / 4.5 bpw`，`21.646 dB` SQNR，SHA256 `05b21ed27117b1c3...`）
- **隔离安全性**：全程在独立端口与 `/Volumes/p44pro/qwen4-v2-verify/gap-complete/` 执行，生产 `:8080` 与主工作区 `feat/sgl-model-gateway` 零触碰。

---

## 1. 四大核心差距闭环摘要

1. **HC 融合快核失配修复、Verify `MAX_ROWS=8` 扩容与 Encoder 成对回退自检（对标 Splash 1.7.7 `PR #962`）**
   - **Runtime**：修复 `MIVFP4e-P3` 96 层 `block_inject_weight [4, 10240]` 采用 `oq_rowsplit_k128_v1` 时被 `pure_miv_fwht` 误拒出融合快核的问题（0-ULP 逐位一致）；将 `hc_all_*_bt_t512` 从 `MAX_ROWS=6` 扩至 `MAX_ROWS=8`（`TG SRAM <= 10,240 B <= 16,384 B`，`0 B spill`），消除 `B=2` Verify（`total_m = 7..8`）每步 192 次多余 dispatch；对 `stage_ple` / `stage_ple_packed` 引入合并 `MADV_WILLNEED`/`F_RDADVISE` 预取与 GCD 并行分块读取。
   - **Encoder（方案 B）**：保持 `quantize_qwen4_hc="auto" -> "mivfp4_fwht64"`，将同一 HC 模块的 `(input_mix_weight_down, input_mix_weight_up)` 绑定为成对回退单元（任一 `< 18.0 dB` 则成对回退 `oq_affine_q8_g64_bf16_v1` + `oq_nax_lane_g64_v2`），并在落盘前执行快核契约自检。

2. **多轮 Agent 工具流回复末尾状态缓存（对标 Splash 1.7.7 `PR #988` End-of-Reply State Caching）**
   - 修复 `maybe_record_l3_assistant_turn` 写入侧与 `prepare_chat_prompt` 查询侧 `tool_calls[].function.arguments`（JSON String vs Object）规范化不一致导致的 L3 `0%` 命中；
   - 新增递归键排序二级规范化索引 `l3_canonical_index_` 与 `pregen_history_token_offset`（防止末尾 `cache_control: {"type": "ephemeral"}` 触发 `SharedPinned` 吞并 `PreGenHistory` 导致跳过 L3 写入）；
   - 修复 `k=0` / `<|im_end|>` 收尾时 `seal_mtp_after_decode` 折叠条件及 `B>=2` 跨槽 `SlotMtpFrontierSnapshot` 恢复。

3. **`chunk=512 W4A8` 预填闭环与 80 核 `T=1` 微核去伪存真**
   - 接入 12 层 QSA `index_qk_proj [640, 2560]` 的零重算 `W4A8`（直接复用 `attn_hc_read` 产出的 `(a8_qa, a8_sa, a8_ra)`），加固 48 层 MoE `mlp_mix_a8` 与 Mode-B `use_w4a8_down = true` 100% 命中，并为未开前缀缓存的运行补充首 1024 token 不切 512 护栏；
   - 新增 QSA 全 Q8 四合一 `concat4_q8_r4_t1`（`1,744 TGs`，每 token 省 12 次 dispatch）、`down_v2_bt_impl` 寄存器减压（`96 -> 68 GPRs`）及 `>=64c` `qmv_wide_r2`（`o_proj`/`gdn_out` `320 -> 640 TGs`）。经 M5 Ultra 真机 256 步 GPU 计时 A/B 验证：保留正收益项将纯 `T=1 AR` 压至 **`8.051 ms/tok`（`124.20 GPU tok/s`）**，按 `stop-that-shit` 原则默认关闭真机呈负收益的 `moe9_down_r2` 与 `qmv_narrow_r1`。

4. **`incoai/Qwen3.8-Flash-Next-DFlash2` 4-Stream HC 均值特征捕获与端到端启用**
   - 对照官方 `patches/qwen38-dflash2-capture.patch`，新增 `qwen4_capture_hc_stream_mean`（在 `[5, 15, 25, 35, 45]` 完成层输出上执行 4-stream `FP32->BF16` 均值捕获至 `12800` 维，消除原先错误的 5 次 `final_hc_read` 混流开销）；
   - 放开 `dflash2_program` 中 `query_heads * head_dim > hidden_size`（`32 * 128 = 4096 > 2560`）限制，补齐 `h=2560` / `h=2048` 寄存器缓存 `bfloat4` 快核，并在启用 `dflash2` 时自动跳过内嵌 `ModelComponent::mtp`（实测节省 **15.72 GiB** 物理驻留内存：`140.68 GiB -> 124.96 GiB`）。

---

## 2. Apple10 硬件 PSO 审计与 0-Bit 确定性门禁（Gate 1）

- **`omlx_m5_prefill_sram_spill_audit_tests --all`**：审计 15 个 `.metallib` 共 **`3,478` 个真实 Apple10 AGX PSO**，**`max_spill_bytes = 0`**，**`max_tg_sram_bytes = 16,384`**（全部通过）。
- **`MIVFP4e-P3` `chunk=512 W4A8 + Sage2` 双跑 0-Bit 确定性**：

| 序列长度 | Run 1 耗时 / 吞吐 | Run 2 耗时 / 吞吐 | Argmax | Logits SHA256 (前 12 位) | QSA Blocks SHA256 (前 12 位) | 0-Bit 一致 |
| --- | --- | --- | --- | --- | --- | --- |
| `16` | `0.411 s` | `0.382 s` | `279` | `ade3c86dc280` | `44136fa355b3` | **PASS** |
| `4,096` | `1.208 s` (`3,392.0 tok/s`) | `1.206 s` (`3,397.3 tok/s`) | `69355` | `dc4ac82ad2eb` | `9caf959c00cd` | **PASS** |
| `16,384` | `3.717 s` (`4,407.9 tok/s`) | `3.713 s` (`4,412.5 tok/s`) | `32480` | `426d339a7851` | `d18e7a877fe1` | **PASS** |

---

## 3. 对标 Splash 1.7.7：24 轮多轮 Agent 工具流 `PostDecode` 实测（Gate 2）

覆盖 OpenAI `/v1/chat/completions`（含 `<think>` + XML `<tool_call>` + 奇数轮嵌套 `arguments` JSON 键逆序重排）与 Anthropic `/v1/messages`（Claude Code `tool_use` + `tool_result` + 同轮 `<system-reminder>` + `cache_control: {"type": "ephemeral"}`）连续 24 个跟进轮次：

| 方案 / 配置 | 模型规模 | `PostDecode` 全前缀命中率 | 首文本 Token 最低 TTFT | 24 轮中位 TTFT（含 XML `tool_calls` 解析缓冲） | 未命中重算回复 Token 数 |
| --- | --- | --- | --- | --- | --- |
| 修复前（仅 `PreGenHistory` / L3 失配） | `Flash-Next 180B-A6.04B` | `0 / 24` (`0%`) | `124.29 ms` | `157.57 ms`（长回复可达 `256+ ms`） | 每轮重算整段助手回复 |
| **本次修复后（`Native 1L MTP` + L3 拼接）** | `Flash-Next 180B-A6.04B` | **`24 / 24` (`100%`)** | **`75.79 ms`** | **`114.88 ms`**（双消息 `delta=82` 压测 `132.28 ms`） | **`0`** |
| **本次修复后（`DFlash2-Q8` + L3 拼接）** | `Flash-Next 180B-A6.04B` | **`24 / 24` (`100%`)** | **`73.84 ms`** | **`112.61 ms`** | **`0`** |
| 参考：Splash `1.7.7` (`PR #988`) | `Qwen4-35B-A3B` | `24 / 24` (`100%`) | — | `54.0 ms`（3B 激活参数） | `0` |

> 说明：`Flash-Next` 为 48 层 `180B-A6.04B` + `30 GiB PLE`（单步激活规模约为 `35B-A3B` 的 2 倍），纯文本首 token 跟进 TTFT 已压至 **`73.8–79.1 ms`**；当助手直接输出 `<tool_call>\n{"name":...` 时，流式解析器需缓冲约 12 个结构化前缀 token 后才发出首个 `delta.tool_calls` SSE 分片（增加约 `35–40 ms`）。

---

## 4. `chunk=512 W4A8 + Sage2` 冷预填吞吐、128K Passkey 与 0 B KVMem（Gate 3）

| 上下文长度 | 实际 Prompt Tokens | 冷启动 TTFT | 引擎预填吞吐 (`last_prompt_tps`) | HTTP 端到端预填吞吐 | `W4A8` 命中 Tokens | 对标参考（Vardaan97 M5 Max / 修复前） |
| --- | --- | --- | --- | --- | --- | --- |
| `4K` | `3,963` | `1.194 s` | **`3,321.2 tok/s`** | `3,318.1 tok/s` | `3,956` | M5 Max `1,312–1,628 tok/s`（**2.04x–2.53x**） |
| `16K` | `16,283` | `3.915 s` | **`4,161.3 tok/s`** | `4,158.9 tok/s` | `16,276` | V2 `chunk=64` 基线 `829 tok/s`（**5.02x**） |
| `32K` | `32,654` | `7.455 s` | **`4,382.2 tok/s`** | `4,379.9 tok/s` | `32,647` | 合流前 `3,936 tok/s`（**`+11.3%`**） |
| `128K` | `130,956` | `29.393 s` | **`4,463.0 tok/s`** | `4,455.2 tok/s` | `130,944` | **128K 3-Hop Passkey `3/3` 全对**（热命中 TTFT `137.9 ms`） |

- **在线零盘写验证（`--prefix-cache-nvme-spill off`）**：`130,956` tokens 全程 `kvmem_written_bytes_total = 0 B`、`kvmem_offloaded_bytes = 0 B`、`kv_evicted_pages_total = 0`（**PASS**）。

---

## 5. 解码性能 1:1 横评：`Pure AR` vs `Native 1L MTP` vs `DFlash2-Q8` vs `DFlash2-MIVFP4`（Gate 4）

所有配置均在相同 `MIVFP4e-P3` 主模型、`ple_residency=resident`、`kv_dtype=affine4_g128`、HTTP SSE 流式端到端（`300` completion tokens，`B=2` 为 `256+256` 并发）下实测：

| 场景 / 温度 | `Pure T=1 AR` (`none`) | `Native 1L MTP` | `DFlash2-Q8` (`8.5 bpw`) | `DFlash2-MIVFP4` (`4.5 bpw`) | 外部参考（Vardaan97 M5 Max） |
| --- | --- | --- | --- | --- | --- |
| **物理驻留内存 (`phys_footprint`)** | `~124.2 GiB` | `140.68 GiB` | **`124.96 GiB` (`-15.7 GiB`)** | **`~124.7 GiB` (`-16.0 GiB`)** | — |
| `B=1` 冷散文 300 tok (`T=0.0`, 无思考) | `110.84 tok/s` | **`150.42 tok/s`** (acc `47.6%`) | `118.40 tok/s` (acc `45.9%`) | `146.69 tok/s` (acc `59.1%`) | `79.7 tok/s` (MTP) |
| `B=1` Agent 代码 300 tok (`T=0.0`, 无思考) | `122.63 tok/s` | `193.48 tok/s` (acc `59.8%`) | `189.00 tok/s` (acc `63.1%`) | **`197.87 tok/s`** (acc `64.6%`) | `96.1 tok/s` (MTP) / `134.0 tok/s` (DFlash2) |
| `B=1` Agent 代码 300 tok (`T=0.2`, 无思考) | `122.33 tok/s` | `205.90 tok/s` (acc `75.2%`) | **`224.93 tok/s`** (acc `78.0%`) | `222.50 tok/s` (acc `77.5%`) | `134.0 tok/s` (DFlash2) |
| `B=1` Agent SQL+JSON (`T=0.4`, 无思考) | `115.61 tok/s` | **`157.86 tok/s`** (acc `55.6%`) | `136.42 tok/s` (acc `55.6%`) | `127.09 tok/s` (acc `52.5%`) | — |
| `B=1` Agent 代码 300 tok (`T=0.6`, 无思考) | `111.58 tok/s` | `186.52 tok/s` (acc `61.6%`) | **`217.08 tok/s`** (acc `77.9%`) | `185.45 tok/s` (acc `69.7%`) | — |
| `B=1` 经典算法题 160 tok (`T=0.0`, 冒烟) | — | — | **`249.20 tok/s`** (acc `85.0%`) | — | `134.0 tok/s` |
| `B=1` Thinking 代码 (`T=0.6`, 开启思考) | `121.64 tok/s` | **`137.78 tok/s`** (acc `46.8%`) | `137.36 tok/s` (acc `60.5%`) | `126.23 tok/s` (acc `41.6%`) | — |
| **`B=2` 双槽并发 `256×2` (`T=0.0`)** | `158.37 tok/s` | **`194.80 tok/s`** (`+43.4%` vs 合流前 `135.8`) | `179.96 tok/s` (acc `73.0%`) | `184.24 tok/s` (acc `82.4%`) | — |

### 选型结论
- **代码/工具 Agent 主力单流（`T=0.2–0.6`）或内存敏感场景**：优先启用 **`DFlash2-Q8`**（`--spec-backend dflash2 --draft-dir /Volumes/p44pro/models/Qwen3.8-Flash-Next-DFlash2-Q8`），单流代码生成峰值 **`217–249 tok/s`**，同时因自动跳过内嵌 MTP 权重与共享 MTP KV 页立省 **`15.72 GiB` UMA**。
- **高并发混部（`B=2`）与通用长文/多体裁场景**：内嵌 **`Native 1L MTP`** 在 `hc_all_bt_t512` 扩至 `MAX_ROWS=8` 后，`B=2` 双流总吞吐跃升至 **`194.80 tok/s`**，散文/SQL/Thinking 综合下限最稳（`137.8–205.9 tok/s`）。

---

## 6. 跨分支合流安全审计（`Qwen4-35B-A3B` vs `Qwen3.8-Flash-Next`）

所有触及共享 Qwen4 门控的核心文件均已显式标注双模型几何契约注释，后续与主工作区 `Qwen4-35B-A3B` 合流时请保留两端门控并集：
- `Qwen4-35B-A3B`：`h=2048, f=512, shared_f=512, hc_count=4, hc_lowrank=256, 256×8 MoE, 30L GDN + 10L QSA`
- `Qwen3.8-Flash-Next`：`h=2560, f=640, shared_f=640, hc_count=4, hc_lowrank=320, 512×10 MoE, 36L GDN + 12L QSA`
- 已加注文件：`miv/src/qwen4_forward_ops.h`、`miv/src/qwen4_mtp_ops.h`、`miv/src/moe_nax.h`、`miv/src/qwen_forward.cpp`、`miv/src/native_backend.cpp`、`miv/src/dflash2_program.cpp`、`miv/kernels/qwen4_hc_projection.metal`、`miv/kernels/qwen4_hc_ple.metal`、`miv/kernels/dflash_forward.metal`、`encoder/m5_mivfp4_quantize.py`。
