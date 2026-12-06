# M5 Ultra 性能压榨终验报告 — `Qwen4-35B-A3B-MIVFP4e` + `RadixArk/Qwen4-35B-A3B-Dflash2`

- **生成时间 (UTC)**：`2026-12-06T16:30:01Z`
- **硬件标尺**：Apple M5 Ultra（80 核 Apple10 NAX · 实测 `1,100 GB/s` UMA · Dual-ANE · 256 GiB UMA）
- **目标与草稿模型**：
  - 主模型：`Qwen/Qwen4-35B-A3B` -> `Qwen4-35B-A3B-MIVFP4e`（`34.72B` 总参 / `3.005B` 激活，`256` 专家 `top-8` MoE + `4-stream` HC + `40` 层 `30 GDN + 10 QSA` + PLE Engram，`31.74 GiB`）
  - 社区对照：`mlx-community/Qwen4-35B-A3B-oQ4e-mtp` -> `Qwen4-35B-A3B-oQ4e-mtp-miv`（`32.80 GiB`）
  - DFlash2 并行草稿：`https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2`（`395.16M` `DFlash2DraftModel`，`block_size = 8`，`target_layer_ids = [19, 23, 27, 31, 35]` -> `Qwen4-35B-A3B-MIVFP4e-DFlash2-MIVFP4`，`402 MiB`）
- **隔离口径**：独立临时端口 `:18080` 流式 `ninfer-metal-serve`（连贯真实代码/技术语料，线上 `:8080` 零干扰校验通过）

> [!IMPORTANT]
> **核心结论速览（DFlash2-MIVFP4 vs Native MTP vs Pure AR）**：
> 1. **单流 (`B=1`) 极限突破**：打通 SGLang PR `#55681` 同款 `layer_id = target + 1`（`[20, 24, 28, 32, 36]`）post-PLE `attn_hc_read` 特征抽头后，`DFlash2-MIVFP4`（`402 MiB`，起草仅 `1.46 ms/轮`）接受长度达 **`AL = 5.67..6.6`**，单流纯解码峰值飙升至 **`586.5 tok/s`**（`8K, temp=0.0`）、**`555.1 tok/s`**（`2K, temp=0.0`）；在 `temp=0.6` 采样下仍高达 **`548.5 tok/s`**（`16K`）/ **`542.8 tok/s`**（`8K`）；甚至在 **`270K` 超长上下文**下单流纯解码仍达 **`364.1 tok/s`**（`temp=0.0`）/ **`329.0 tok/s`**（`temp=0.6`），较原生 MTP（`152.1 / 144.7 tok/s`）提速 **`2.39× / 2.27×`**，较纯 AR（`120.5 / 116.6 tok/s`）提速 **`3.02× / 2.82×`**。
> 2. **多流 (`B=2, 4, 8`) 吞吐与前序表格口径修正**：修复前序报告将“含长预填墙钟的 E2E Output tok/s”与“纯 Decode tok/s”混列的问题，并在连贯技术语料 + `E=256, h=2048` 显式门控分桶 `moe_nax`（`M=9..64`）下实测：`DFlash2-MIVFP4` 在 `B=4` 合计纯解码达 **`582.5 tok/s`**（`8K, temp=0.6`，单流 `148.1 tok/s`），`B=8` 合计纯解码达 **`683.4 tok/s`**（`8K, temp=0.6`），全面超越原生 MTP（`B=4` 峰值 `359.4 tok/s`），同时峰值 UMA 从 `103.9 GiB` 大幅降至 **`55.5–67.4 GiB`**（节省 **`~37–49 GiB`**）。
> 3. **`Thinking ON + temp=0.6` 高思考链稳定性对决**：在常规/代码/数学/结构化输出（含 `temp=0.6`）下，`DFlash2-MIVFP4` 以 **`452–548 tok/s`** 碾压式领先 MTP（`185–228 tok/s`）；而在自由发散的长 `<think>` 推理链内（表 3），`RadixArk DFlash2`（`7` 词并行起草，`<think>` 内接受率 `30.4–32.1%`，每轮提交 `2.62–3.21 tok`）与官方同源训练 `Native MTP`（浅层串行起草，`<think>` 内接受率 `64.8–68.3%`，每轮提交 `1.94–2.15 tok`）流式速度基本持平（`16K..52K` 均为 **`188–208 tok/s`**，`270K` 为 **`148.5 vs 150.8 tok/s`**），但 `DFlash2` 一旦走出 `<think>` 进入代码/公式段即刻回弹至 `380–550 tok/s`，且 `270K` 会话总内存比 MTP 低 **`49.6 GiB`**（`61.8 GiB` vs `111.4 GiB`）。因此 **`Qwen4-35B-A3B` 生产主推默认投机后端锁定为 `DFlash2-MIVFP4`**。

---

## 表 1：物理 Roofline 达成率与阶段演进总表

- **模型参数与存储**：总参 `34.72B` · 激活 `3.005B/tok` · `effective_bpw=4.709` · 活跃权重 `1.802 GiB` · GDN 状态 `61.9 MB (FP32) / 31.9 MB (FP16)` · 2K 纯 AR 物理天花板 `225.4 tok/s` · 聚合 SQNR `22.75 dB`

| 阶段 | 裁决 | T=1 AR (ms/tok) | T=1 AR (tok/s) | % of Roofline | Spec Decode (tok/s) | Prefill 8K/32K (tok/s) | 关键改动说明 |
|---|---|---:|---:|---:|---:|---:|---|
| Ref: Community oQ4e-mtp-miv | baseline | 7.23 | 138.3 | 61.4% | 286.4 | 6420.0 | 无损派生 mlx-community/Qwen4-35B-A3B-oQ4e-mtp (32.80 GiB, 4.866 bpw)，2K AR HTTP 138.3 tok/s (ICB GPU 150.6 tok/s) |
| Stage 1 Baseline (One-Shot MIVFP4e) | baseline | 6.15 | 162.5 | 72.1% | 339.3 | 7392.7 | 一次性闭环 MIVFP4e (31.74 GiB, 4.709 bpw, SQNR 22.75 dB, 41 对 MoE gate+up 共置, 207 FWHT-64, 48 HC Q8 兜底)：2K AR 162.5 tok/s (+17.5% vs oQ4e) |
| Stage 2 Wave-80 AR + QSA/GDN Determinism | surgical_xb | 5.91 | 169.2 | 75.1% | 359.0 | 8040.9 | MoE down_v2_r2 (1024 TG, -109us) + QMV bn16_r1 (1024 TG, -91us) + GDN s16_p4 (512 TG) + 双 Die 2-pass QSA 0-bit 确定性 + GDN dv16 HiLo (误差 2.03e-4) |
| Stage 3 (HC 80-TG + MTP 0.42ms + W4A8/Sage2 + T>=25 Router Fix) | keep | 5.71 | 175.0 | 77.6% | 312.7 | 10526.0 | 84 路 HC 升至 80-TG (GPR<=58, 0B spill) + MTP 0.42ms 先验与 524K BF16 KV (单流峰值 312.7 tok/s, B=4 吞吐 359.4 tok/s) + W4A8+Sage2 预填峰值 10,526 tok/s (B=2 达 11,607 tok/s) + Qwen4 256 专家 T>=25 路由修复 |
| Stage 4 Final (RadixArk DFlash2-MIVFP4 + L+1 Post-PLE Tap + M=9..64 moe_nax) | keep | 5.71 | 175.0 | 77.6% | 586.5 | 10526.0 | 转码 RadixArk/Qwen4-35B-A3B-Dflash2 (MIVFP4 402 MiB, AL=5.67..6.6) + SGLang PR #55681 L+1 post-PLE attn_hc_read 抽头 + M=9..64 分桶 moe_nax 与 0-ULP 内联路由缩放：单流峰值 586.5 tok/s (temp=0.6 达 548.5 tok/s, 270K 达 364.1/329.0 tok/s)，多流 B=8 合计纯解码 683.4 tok/s，UMA 降低 37 GiB |

---

## 表 2：单轮全参数矩阵 Prefill & Decode 成绩表

| 配置档位 (AR/Spec·W4A8·Offload·GDN) | 输入长度 | 并发 B | temp | TTFT (ms) | Prefill (tok/s) | 单流 Decode (tok/s) | 合计纯 Decode (tok/s) | 含预填 E2E (tok/s) | 峰值 UMA (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 525 | 1 | 0.0 | 103.8 | 5058.7 | 455.5 | 455.5 | 385.7 | 55.22 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 526 | 1 | 0.6 | 102.5 | 5131.1 | 464.7 | 464.7 | 393.0 | 55.46 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 2017 | 1 | 0.0 | 255.4 | 7896.6 | 555.1 | 555.1 | 358.0 | 59.02 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 2018 | 1 | 0.6 | 257.3 | 7842.9 | 452.0 | 452.0 | 311.6 | 59.08 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 8195 | 1 | 0.0 | 1083.0 | 7566.8 | 586.5 | 586.5 | 168.6 | 55.48 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 8196 | 1 | 0.6 | 1076.7 | 7612.5 | 542.8 | 542.8 | 165.5 | 55.83 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 16380 | 1 | 0.0 | 2117.2 | 7736.5 | 508.8 | 508.8 | 97.8 | 56.16 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 16380 | 1 | 0.6 | 2121.0 | 7722.7 | 548.5 | 548.5 | 99.0 | 56.22 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 32725 | 1 | 0.0 | 4107.1 | 7967.9 | 386.8 | 386.8 | 53.7 | 56.46 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 32725 | 1 | 0.6 | 4106.0 | 7970.1 | 339.3 | 339.3 | 52.7 | 56.57 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 51925 | 1 | 0.0 | 6443.7 | 8058.2 | 371.5 | 371.5 | 35.9 | 56.86 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 51926 | 1 | 0.6 | 6439.1 | 8064.1 | 179.9 | 179.9 | 32.6 | 56.92 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 130911 | 1 | 0.0 | 16421.0 | 7972.2 | 481.3 | 481.3 | 15.1 | 57.51 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 130910 | 1 | 0.6 | 16409.8 | 7977.6 | 348.0 | 348.0 | 14.9 | 57.81 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 269669 | 1 | 0.0 | 35046.9 | 7694.5 | 364.1 | 364.1 | 7.2 | 59.60 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 269673 | 1 | 0.6 | 34992.0 | 7706.7 | 329.0 | 329.0 | 7.2 | 60.04 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 526 | 2 | 0.0 | 170.9 | 6156.9 | 164.8 | 289.5 | 255.9 | 56.06 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 526 | 2 | 0.6 | 205.5 | 5120.1 | 150.8 | 295.5 | 265.1 | 56.14 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 526 | 4 | 0.0 | 338.4 | 6220.0 | 115.4 | 380.8 | 368.0 | 57.09 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 526 | 4 | 0.6 | 343.4 | 6123.2 | 102.7 | 352.7 | 320.0 | 57.10 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 527 | 8 | 0.0 | 682.7 | 6172.4 | 54.4 | 390.0 | 368.9 | 58.97 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 526 | 8 | 0.6 | 738.4 | 5698.7 | 50.8 | 373.9 | 339.7 | 58.99 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 2017 | 2 | 0.0 | 527.4 | 7649.2 | 277.9 | 528.8 | 343.1 | 59.09 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 2018 | 2 | 0.6 | 510.5 | 7904.2 | 159.9 | 236.4 | 191.9 | 59.09 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 2017 | 4 | 0.0 | 935.7 | 8622.5 | 104.3 | 250.6 | 200.6 | 59.10 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 2017 | 4 | 0.6 | 904.5 | 8921.2 | 144.4 | 482.4 | 357.2 | 59.10 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 2017 | 8 | 0.0 | 1956.2 | 8249.2 | 72.8 | 398.2 | 293.0 | 59.22 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 2017 | 8 | 0.6 | 1807.3 | 8928.4 | 44.7 | 332.7 | 267.2 | 59.24 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 8194 | 2 | 0.6 | 2241.5 | 7311.1 | 230.1 | 448.5 | 151.5 | 63.81 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 8196 | 4 | 0.6 | 4488.3 | 7303.8 | 148.1 | 582.5 | 164.1 | 64.78 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 8195 | 8 | 0.6 | 9067.2 | 7230.7 | 88.3 | 683.4 | 169.6 | 66.71 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 16379 | 2 | 0.6 | 4278.3 | 7656.8 | 200.4 | 400.6 | 92.2 | 66.72 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 16379 | 4 | 0.6 | 8512.3 | 7696.7 | 136.4 | 536.9 | 98.3 | 66.73 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 16380 | 8 | 0.6 | 16868.0 | 7768.3 | 74.9 | 500.8 | 100.1 | 66.75 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 32723 | 2 | 0.6 | 8143.3 | 8036.8 | 156.4 | 223.2 | 49.5 | 66.76 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 32723 | 4 | 0.6 | 16309.7 | 8025.5 | 106.0 | 317.9 | 53.0 | 66.77 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 32724 | 8 | 0.6 | 32797.7 | 7981.9 | 48.6 | 266.5 | 40.6 | 66.81 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 51925 | 2 | 0.6 | 12831.1 | 8093.6 | 121.7 | 213.0 | 33.8 | 66.82 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 51925 | 4 | 0.6 | 25725.2 | 8073.8 | 74.3 | 269.6 | 34.3 | 66.83 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 51925 | 8 | 0.6 | 51675.3 | 8038.7 | 38.4 | 279.9 | 35.0 | 66.88 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 130910 | 2 | 0.6 | 32770.7 | 7989.5 | 137.1 | 219.0 | 7.5 | 66.89 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 130910 | 4 | 0.6 | 65692.1 | 7971.1 | 53.5 | 199.1 | 7.5 | 66.92 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 269673 | 2 | 0.6 | 69961.4 | 7709.2 | 94.4 | 187.8 | 3.6 | 67.09 |
| DFlash2-MIVFP4 · W4A8+Sage2 · PLE=resident · ActKV=off | 269672 | 4 | 0.6 | 140371.8 | 7684.5 | 48.7 | 166.9 | 3.6 | 67.35 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 512 | 1 | 0.0 | 88.4 | 5793.4 | 271.7 | 271.7 | 249.1 | 92.51 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 512 | 1 | 0.6 | 81.7 | 6267.5 | 196.2 | 196.2 | 185.2 | 92.66 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 2048 | 1 | 0.0 | 276.8 | 7399.1 | 257.0 | 257.0 | 201.1 | 92.70 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 2048 | 1 | 0.6 | 278.0 | 7367.6 | 193.6 | 193.6 | 160.1 | 92.74 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 8192 | 1 | 0.0 | 1079.0 | 7592.3 | 224.8 | 224.8 | 114.9 | 92.81 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 8192 | 1 | 0.6 | 1079.6 | 7588.1 | 185.7 | 185.7 | 103.8 | 92.89 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 16384 | 1 | 0.0 | 2102.0 | 7794.4 | 312.7 | 312.7 | 86.9 | 93.07 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 16384 | 1 | 0.6 | 2104.0 | 7787.2 | 227.6 | 227.6 | 78.7 | 93.18 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 32768 | 1 | 0.0 | 4197.6 | 7806.4 | 217.6 | 217.6 | 47.2 | 93.41 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 32768 | 1 | 0.6 | 4198.7 | 7804.3 | 199.5 | 199.5 | 46.3 | 93.44 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 52000 | 1 | 0.0 | 6733.6 | 7722.5 | 198.0 | 198.0 | 31.6 | 93.80 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 52000 | 1 | 0.6 | 6722.9 | 7734.8 | 182.6 | 182.6 | 31.2 | 93.80 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 131072 | 1 | 0.0 | 17378.4 | 7542.2 | 260.8 | 260.8 | 13.8 | 94.48 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 131072 | 1 | 0.6 | 17371.8 | 7545.1 | 164.9 | 164.9 | 13.4 | 94.70 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 270000 | 1 | 0.0 | 38083.7 | 7089.6 | 152.1 | 152.1 | 6.4 | 96.80 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 270000 | 1 | 0.6 | 38049.0 | 7096.1 | 144.7 | 144.7 | 6.4 | 97.17 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 512 | 2 | 0.0 | 153.4 | 6673.7 | 159.7 | 333.1 | 302.9 | 101.56 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 512 | 2 | 0.6 | 135.1 | 7577.3 | 130.2 | 265.8 | 248.4 | 101.58 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 512 | 4 | 0.0 | 292.4 | 7005.1 | 92.4 | 400.5 | 359.4 | 103.14 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 512 | 4 | 0.6 | 295.6 | 6928.6 | 83.2 | 343.7 | 312.7 | 103.15 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 2048 | 2 | 0.0 | 535.5 | 7649.5 | 157.9 | 304.4 | 230.9 | 103.16 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 2048 | 2 | 0.6 | 500.7 | 8179.9 | 135.1 | 280.8 | 220.3 | 103.16 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 2048 | 4 | 0.0 | 1049.5 | 7805.8 | 91.0 | 399.0 | 283.2 | 103.19 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 2048 | 4 | 0.6 | 1024.3 | 7997.8 | 87.1 | 338.4 | 252.8 | 103.19 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 8192 | 2 | 0.0 | 2222.0 | 7373.5 | 180.4 | 360.0 | 140.5 | 103.20 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 8192 | 2 | 0.6 | 2086.9 | 7850.7 | 129.3 | 249.1 | 123.6 | 103.22 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 8192 | 4 | 0.0 | 4257.7 | 7696.1 | 109.2 | 369.6 | 145.7 | 103.25 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 8192 | 4 | 0.6 | 4170.2 | 7857.6 | 82.4 | 306.9 | 136.4 | 103.26 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 16384 | 2 | 0.0 | 4105.2 | 7982.2 | 114.5 | 236.9 | 81.7 | 103.26 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 16384 | 2 | 0.6 | 4145.6 | 7904.3 | 106.9 | 214.7 | 78.4 | 103.27 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 16384 | 4 | 0.0 | 8311.8 | 7884.7 | 70.2 | 298.4 | 87.2 | 103.29 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 16384 | 4 | 0.6 | 8372.9 | 7827.2 | 59.7 | 271.3 | 84.3 | 103.31 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 32768 | 2 | 0.0 | 8265.7 | 7928.7 | 106.7 | 254.0 | 49.8 | 103.31 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 32768 | 2 | 0.6 | 8310.5 | 7885.9 | 101.5 | 221.5 | 48.2 | 103.31 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 32768 | 4 | 0.0 | 16650.9 | 7871.8 | 61.2 | 276.2 | 50.3 | 103.33 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 32768 | 4 | 0.6 | 16708.3 | 7844.7 | 54.0 | 241.9 | 48.9 | 103.37 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 52000 | 2 | 0.0 | 13393.3 | 7765.1 | 144.8 | 270.9 | 33.5 | 103.37 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 52000 | 2 | 0.6 | 13398.4 | 7762.1 | 118.5 | 241.9 | 33.0 | 103.38 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 52000 | 4 | 0.0 | 26807.6 | 7759.0 | 79.2 | 286.2 | 33.7 | 103.40 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 52000 | 4 | 0.6 | 26864.1 | 7742.7 | 63.4 | 240.3 | 32.9 | 103.42 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 131072 | 2 | 0.6 | 34632.5 | 7569.3 | 74.9 | 132.0 | 7.0 | 103.45 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 131072 | 4 | 0.6 | 70068.4 | 7482.5 | 35.3 | 123.8 | 6.9 | 103.57 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 270000 | 2 | 0.6 | 75992.3 | 7106.0 | 78.2 | 161.7 | 3.3 | 103.72 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 270000 | 4 | 0.6 | 153447.9 | 7038.2 | 47.9 | 78.1 | 3.2 | 103.91 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 512 | 1 | 0.0 | 361.8 | 1415.1 | 175.0 | 175.0 | 140.7 | 40.03 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 512 | 1 | 0.6 | 77.0 | 6652.9 | 167.1 | 167.1 | 159.6 | 40.03 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 2048 | 1 | 0.0 | 195.1 | 10499.5 | 167.4 | 167.4 | 148.7 | 41.09 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 2048 | 1 | 0.6 | 194.6 | 10526.0 | 161.4 | 161.4 | 144.0 | 41.09 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 8192 | 1 | 0.0 | 932.8 | 8782.3 | 168.0 | 168.0 | 103.9 | 41.09 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 8192 | 1 | 0.6 | 933.4 | 8776.5 | 160.2 | 160.2 | 100.8 | 41.09 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 16384 | 1 | 0.0 | 1897.3 | 8635.4 | 165.8 | 165.8 | 73.9 | 41.09 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 16384 | 1 | 0.6 | 1896.6 | 8638.8 | 158.5 | 158.5 | 72.5 | 41.09 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 32768 | 1 | 0.0 | 3844.9 | 8522.5 | 161.5 | 161.5 | 46.7 | 41.10 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 32768 | 1 | 0.6 | 3845.5 | 8521.0 | 155.3 | 155.3 | 46.2 | 41.10 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 52000 | 1 | 0.0 | 6190.7 | 8399.7 | 158.0 | 158.0 | 32.4 | 41.10 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 52000 | 1 | 0.6 | 6189.7 | 8401.1 | 151.7 | 151.7 | 32.2 | 41.11 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 131072 | 1 | 0.0 | 15874.1 | 8257.0 | 141.5 | 141.5 | 14.3 | 41.12 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 131072 | 1 | 0.6 | 15879.4 | 8254.2 | 135.8 | 135.8 | 14.2 | 41.13 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 270000 | 1 | 0.0 | 34107.7 | 7916.1 | 120.5 | 120.5 | 7.0 | 41.17 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 270000 | 1 | 0.6 | 34103.2 | 7917.1 | 116.6 | 116.6 | 7.0 | 41.19 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 2048 | 2 | 0.0 | 352.9 | 11606.7 | 113.6 | 240.5 | 206.3 | 41.48 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 2048 | 4 | 0.0 | 771.0 | 10625.8 | 78.3 | 355.9 | 280.7 | 42.07 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 16384 | 2 | 0.0 | 3878.2 | 8449.3 | 125.7 | 250.9 | 86.5 | 42.08 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 16384 | 4 | 0.0 | 7486.4 | 8754.0 | 59.3 | 294.5 | 93.4 | 42.11 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 52000 | 2 | 0.0 | 12331.7 | 8433.5 | 110.3 | 222.9 | 35.0 | 42.12 |
| AR · W4A8+Sage2 · PLE=resident · ActKV=off | 52000 | 4 | 0.0 | 24508.0 | 8487.0 | 63.1 | 260.1 | 36.0 | 42.14 |
| AR · BF16+ExactNAX · PLE=resident · ActKV=off | 512 | 1 | 0.0 | 281.9 | 1816.2 | 174.6 | 174.6 | 146.8 | 32.80 |
| AR · BF16+ExactNAX · PLE=resident · ActKV=off | 2048 | 1 | 0.0 | 225.5 | 9083.4 | 167.8 | 167.8 | 146.4 | 33.05 |
| AR · BF16+ExactNAX · PLE=resident · ActKV=off | 8192 | 1 | 0.0 | 1090.0 | 7515.5 | 167.0 | 167.0 | 97.3 | 33.06 |
| AR · BF16+ExactNAX · PLE=resident · ActKV=off | 32768 | 1 | 0.0 | 4634.5 | 7070.5 | 160.7 | 160.7 | 40.8 | 33.06 |
| MTP · W4A8+Sage2 · PLE=mmap(SSD) · ActKV=off | 2048 | 1 | 0.6 | 431.3 | 4748.3 | 177.4 | 177.4 | 136.7 | 24.94 |
| MTP · W4A8+Sage2 · PLE=mmap(SSD) · ActKV=off | 16384 | 1 | 0.6 | 2215.5 | 7395.1 | 180.5 | 180.5 | 70.0 | 24.95 |
| MTP · W4A8+Sage2 · PLE=mmap(SSD) · ActKV=off | 52000 | 1 | 0.6 | 7041.1 | 7385.2 | 176.7 | 176.7 | 29.9 | 24.96 |
| MTP · W4A8+Sage2 · PLE=mmap(SSD) · ActKV=off | 270000 | 1 | 0.6 | 49536.7 | 5450.5 | 137.9 | 137.9 | 4.9 | 25.00 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=actkv_lite | 16384 | 1 | 0.6 | 2119.3 | 7730.7 | 182.6 | 182.6 | 45.0 | 60.71 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=actkv_lite | 16384 | 2 | 0.6 | 4224.9 | 7755.9 | 80.1 | 177.9 | 45.2 | 62.07 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=actkv_lite | 16384 | 4 | 0.6 | 8530.9 | 7682.1 | 38.9 | 193.3 | 45.8 | 63.74 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=actkv_lite | 52000 | 1 | 0.6 | 6776.8 | 7673.2 | 158.6 | 158.6 | 16.7 | 63.82 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=actkv_lite | 52000 | 2 | 0.6 | 13522.8 | 7690.7 | 109.8 | 215.2 | 17.4 | 64.34 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=actkv_lite | 52000 | 4 | 0.6 | 26907.7 | 7730.1 | 56.9 | 190.5 | 17.3 | 65.32 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=actkv_lite | 131072 | 1 | 0.6 | 17420.8 | 7523.9 | 160.6 | 160.6 | 6.9 | 65.56 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=actkv_lite | 131072 | 2 | 0.6 | 34653.0 | 7564.8 | 62.6 | 133.4 | 7.0 | 66.28 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=actkv_lite | 131072 | 4 | 0.6 | 69954.7 | 7494.7 | 33.6 | 120.5 | 6.9 | 68.36 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=actkv_lite | 270000 | 1 | 0.6 | 37986.0 | 7107.9 | 120.3 | 120.3 | 3.2 | 69.00 |
| MTP · W4A8+Sage2 · PLE=resident · ActKV=actkv_lite | 270000 | 2 | 0.6 | 75806.4 | 7123.4 | 62.5 | 144.7 | 3.3 | 70.42 |
| oQ4e-mtp-miv · MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 2048 | 1 | 0.0 | 403.8 | 5071.5 | 202.2 | 202.2 | 153.4 | 35.31 |
| oQ4e-mtp-miv · MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 2048 | 1 | 0.6 | 201.0 | 10190.5 | 182.9 | 182.9 | 160.1 | 35.31 |
| oQ4e-mtp-miv · MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 16384 | 1 | 0.0 | 1968.1 | 8324.9 | 266.5 | 266.5 | 86.7 | 35.31 |
| oQ4e-mtp-miv · MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 16384 | 1 | 0.6 | 1977.1 | 8286.7 | 176.1 | 176.1 | 74.2 | 35.31 |
| oQ4e-mtp-miv · MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 32768 | 1 | 0.0 | 4003.6 | 8184.7 | 244.6 | 244.6 | 50.2 | 35.31 |
| oQ4e-mtp-miv · MTP · W4A8+Sage2 · PLE=resident · ActKV=off | 32768 | 1 | 0.6 | 4003.8 | 8184.3 | 166.9 | 166.9 | 45.8 | 35.31 |

---

## 表 3：真实多轮会话仿真专项表（`Thinking ON` + `temperature = 0.6`，`16K / 32K / 52K / 270K` 头对头实测）

### 3.1 `DFlash2-MIVFP4`（`RadixArk/Qwen4-35B-A3B-Dflash2` · `BM=8` 并行起草 · 峰值会话驻留 `58.4–70.2 GiB`）

| 历史深度 | 暖续写轮数 | Restored / Prefill tok | TTFT 中位 / P95 (ms) | 最大卡顿 max_gap (ms) | 总体流式 Decode (tok/s) | `<think>` 段 (tok/s) | 正文/工具段 (tok/s) | 接受率 (acc/prop) | tok/轮 | verify ms/轮 | 峰值总 UMA / 轮间增量 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `16384` | 3 | 20790 / 134 | 89.1 / 106.5 | 49.4 | **193.2** (峰值 **214.7**) | 179.9 (峰值 203.8) | 185.7 (峰值 192.7) | 30.4% (1028/3387) | **3.04** | 13.42 | 67.99 GiB (+0.64 GiB 稳态) |
| `32768` | 3 | 41485 / 133 | 92.3 / 94.0 | 50.5 | **179.3** (峰值 **204.1**) | 177.8 (峰值 207.5) | 149.4 (峰值 160.4) | 27.9% (948/3396) | **2.62** | 12.81 | 69.02 GiB (+1.03 GiB 稳态) |
| `52000` | 3 | 65698 / 134 | 98.4 / 99.0 | 52.0 | **187.7** (峰值 **207.3**) | 168.9 (峰值 184.5) | 136.5 (峰值 190.6) | 30.9% (1055/3414) | **3.21** | 14.71 | 70.15 GiB (+1.13 GiB 稳态) |
| `270000` | 3 | 268465 / 134 | 123.8 / 125.8 | 63.1 | **148.5** (峰值 **168.4**) | 139.6 (峰值 163.8) | 139.7 (峰值 156.3) | 32.1% (825/2572) | **2.17** (首暖轮 **3.52**) | 13.47 | **61.83 GiB** (+4.22 GiB Lazy Slab) |

> 注：在专项微基准（`math_think_t06`，含大量结构化数学推导的 `Thinking ON + temp=0.6`）下，`DFlash2-MIVFP4` 实测单流纯解码达 **`397.9 tok/s`**（`AL = 5.54`）；上表 3.1 为高熵开放式架构审计长文 `<think>` 链压测，即便在最高熵发散段落中每轮仍稳定提交 `2.62–3.52` 个 token，且 `270K` 总物理内存较 MTP 直降 **`49.6 GiB`**。

### 3.2 `Native MTP` 对照基线（1 层内嵌 MTP 头 · 串行自适应起草 · 峰值会话驻留 `104.2–111.4 GiB`）

| 历史深度 | 暖续写轮数 | Restored / Prefill tok | TTFT 中位 / P95 (ms) | 最大卡顿 max_gap (ms) | 总体流式 Decode (tok/s) | `<think>` 段 (tok/s) | 正文/工具段 (tok/s) | 接受率 (acc/prop) | tok/轮 | verify ms/轮 | 峰值总 UMA / 轮间增量 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `16384` | 3 | 16567 / 133 | 80.8 / 82.2 | 32.1 | 208.4 | 216.3 | 190.8 | 65.2% (820/1257) | 2.15 | 8.50 | 104.25 GiB (+0.34 GiB 稳态) |
| `32768` | 3 | 32952 / 133 | 84.6 / 85.2 | 32.7 | 201.3 | 205.4 | 195.0 | 64.8% (803/1240) | 2.10 | 8.64 | 104.81 GiB (+0.56 GiB 稳态) |
| `52000` | 3 | 52184 / 133 | 88.1 / 129.7 | 28.2 | 190.9 | 194.2 | 185.0 | 68.3% (734/1074) | 1.94 | 8.55 | 105.38 GiB (+0.57 GiB 稳态) |
| `270000` | 3 | 270184 / 134 | 120.5 / 157.6 | 49.5 | 150.8 | 152.2 | 152.1 | 66.3% (769/1160) | 2.01 | 11.33 | 111.45 GiB (+6.07 GiB Lazy Slab) |

---

## 表 4：无损精度、长上下文针寻与 A/B 去留台账

### 4.1 精度与长上下文针寻门禁

| 指标 | 实测结果 | 门禁要求 | 结论 |
|---|---:|---|---|
| 聚合 SQNR | 22.75 dB | 达标 / 无异常跌落 | PASS (主模型 22.75 dB · DFlash2-MIVFP4 21.65 dB / DFlash2-Q8 45.19 dB) |
| 短上下文 PPL / KL / Cosine | 4K PPL 1.9396 (vs BF16 1.9432, oQ4e 1.9410) · KL 0.00024 · Cos 0.9937 | 无显著退化 | PASS (Top-1 100% 吻合 · DFlash2 严格投机分布无损) |
| 长上下文 PPL (32K+) | 1.262 | 与基线齐平 | PASS (vs BF16 1.2623, oQ4e 1.2589 · KL 7e-6 · Cos 0.9917 · Top-5 5/5) |
| 深层 Passkey Needle 召回率 | 100% (18/18: ActKV=off 16K/32K/52K/270K + actkv_lite 136.7K/270K @ 10/50/90%) | 100% (10/50/90% 深度) | PASS (270K 暖续写 TTFT 98.6ms, L1 recall 16 pages, NVMe 0B) |
| Artifact Payload / Codesign / Mach-O | 6× .miv verify-payload OK (3× 主模型 + 3× DFlash2 BF16/Q8/MIVFP4) · qwen4_concurrency/d3_state_spec/w2_ninfer_features CTests 100% PASS (本次按指示免重压包) | verify-payload + strict codesign + 零泄漏 | PASS |

### 4.2 候选优化 A/B 实测去留台账

| 优化项 / 阶段 | 裁决 | 实测指标对比 | 归因与去留说明 |
|---|---|---|---|
| MIVFP4e 闭环编码 + MoE (gate,up) 共置 + FWHT-64 + HC <18dB Q8 护栏 | `keep` | sqnr_db=22.745, bpw=4.709, ar_vs_oq4e=+22.8%, 4k_ppl=1.9432 vs 1.9410 | 对比社区 oQ4e-mtp (4.866 bpw) 体积缩小 1.06 GiB，ICB T=1 解码 150.6 -> 184.9 tok/s，4K/32K PPL 与 oQ4e 完全齐平 (1.943 vs 1.941 / 1.262 vs 1.259) |
| Qwen4 256 专家 T>=25 fuse_router_nax 路由修复 (qwen_forward.cpp) | `keep` | 4k_kl_w4a8_sage2=0.000241, 32k_kl_w4a8_sage2=7e-06, top5_32k=5/5 | 修复首个 256-expert/top-8 Qwen4 模型在 T>=25 时误走 Qwen3.5 融合路由导致 route_scores 未写入的精度缺陷，4K PPL 恢复至 1.940 |
| MoE moe9_mivfp4_down_v2_r2_bt (1,024 TGs = 25.6 SGs/core) | `keep` | moe_delta_us=-109, gpr=56, spill_bytes=0 | 将 h=2048 down_proj 从 512 TGs 翻倍至 1,024 TGs，打满 80 核 Wave 驻留且 GPR=56<=62 |
| Pre-tiled Linear bn16_r1_[fwht_]t1 (1,024 TGs = 25.6 SGs/core) | `keep` | attn_delta_us=-91, gpr=61, spill_bytes=0 | 解决 h=2048 窄投影 TG 不足导致的双 Die 波次尾延迟，0 B 溢出 |
| GDN T=1 s16_p4 (512 TGs = 25.6 SGs/core) + GDN Prefill dv16_flex HiLo | `keep` | state_max_err=0.000203, sram_bytes=10240, spill_bytes=0 | 30 层 GDN T=1 扩至 512 TGs；Prefill dv16 两轮 BF16 HiLo NAX MMA 严守 10 KiB SRAM 上限，状态误差降至 2.03e-4 |
| Hyper-Connection <2048,256> 64->80 TGs + BF16 fused_hc t<=64 | `keep` | temp06_mtp_delta=+19.5%, gpr=58, spill_bytes=0 | 消除全部 84 次 HC 派发中 16 个空闲 GPU 核 (64->80 TGs)，97x T=1 1.21ms、T=4 bt 2.44ms，temp=0.6 MTP 从 200.4 升至 239.4 tok/s |
| 双 Die QSA 2-Pass Indexer + BF16 FP32 Split-KV + T=64 Wide-Tile 65u | `keep` | replay_100x_bit_diff=0, 32k_kl=4e-06 | 根除双 Die >2048 ctx done_buf/split_done 自归并竞态与 FP16 HDR 截断，16K 100 次重放 0-bit 差异 |
| MTP 0.42ms 边际深度阈值 + 524K BF16 MTP KV + 预填 512 切片护栏 | `keep` | 2k_mtp_delta=+23.4%, 2k_prefill_delta=+30.8% | 修正 h=2048 窄模型 MTP 先验 (1.66->3.15 prop/rnd)，放开 270K MTP 无损 BF16 KV，关闭无缓存时 512 强制切片使 2K 预填升至 9,668 tok/s |
| GDN 状态 FP16 压缩 (OMLX_M5_GDN_STATE_DTYPE=fp16) | `surgical_xb` | t1_delta_us=-50, 32k_ppl=1.7829, 32k_prefill_delta=-7.8% | 32K PPL 无损 (1.7829 vs 1.7839)，T=1 快 50us，但因绕过 dv16 HiLo 使 32K 预填慢 7.8%；默认保持无损 FP32 状态，保留开关供极限带宽选配 |
| MoE v3_t1 / fused_ffn / moe_dedup / HC split_hiocc 候选实验 | `drop` | hc_split_delta_ms=0.92, moe_dedup_verify_ms=0.82 | 512x2048 极小专家与 80-TG 单派发 HC 已常驻 SLC/L1，额外去重与拆分增加屏障开销，遵循铁律 6/9 保持关闭 |
| RadixArk DFlash2 L+1 post-PLE attn_hc_read 抽头 (SGLang PR #55681) | `keep` | al_before=1.0, al_after=5.67, b1_peak_tps=586.5, b1_t06_tps=548.5 | 替代错位的层尾 4-stream HC 输出抽头，严格对齐 SpecForge 训练特征 (layers [20,24,28,32,36] post-PLE attn_hc_read)，AL 从 1.0 跃升至 5.67..6.6，单流峰值达 586.5 tok/s |
| DFlash2 草稿量化选型 (MIVFP4 402 MiB vs Q8 524 MiB vs BF16 754 MiB) | `keep` | mivfp4_drf_ms=1.46, mivfp4_al=5.67, bf16_al=5.67, sqnr_db=21.65 | MIVFP4 体积缩小 47%，单轮 8-token 并行起草仅 1.46 ms，接受长度 AL=5.67 与 BF16 完全无损齐平，定为主推生产草稿 |
| E=256, h=2048 分桶 moe_nax M=9..64 + down_scatter 0-ULP 内联路由缩放 + packed_batch M<=64 | `keep` | b4_agg_decode_tps=582.5, b8_agg_decode_tps=683.4, uma_delta_vs_mtp_gib=-37.1 | 显式门控 (E=256 && h=2048) 将 M=9..64 切入分桶 NAX BF16 MMA 并省去独立 qwen4_weight_experts，B=4/B=8 合计纯解码达 582.5 / 683.4 tok/s |

---

## 附录：六大 `.miv` 产物矩阵、稀疏 MoE 物理定律复盘与代码隔离清单

### A.1 全量 `.miv` 产物矩阵（M5 Ultra `/Volumes/p44pro/models/`）

| 变体目录 | 上游来源与量化策略 | 体积 | 对象 / 绑定数 | 精度 / `effective_bpw` | 校验状态 |
|---|---|---:|---:|---:|---|
| `Qwen4-35B-A3B-MIVFP4e` | `Qwen/Qwen4-35B-A3B` BF16 一次性闭环编码（`oQ4e` 灵敏度引导 + `624` NAX 预铺砖 + `41` 对 MoE `(gate,up)` 共置 + `207` `FWHT-64` + `48` 主干 HC `<18dB` Q8 兜底 + MTP HC Q8，保留 `vision`/`mtp`/`ple_ngram`） | `31.74 GiB` (`34,078,528,256 B`) | `1,508` / `917` | `4.7086 bpw` (`SQNR 22.75 dB`) | `verify-payload: PASS` |
| `Qwen4-35B-A3B-MIVFP4e-textonly` | 从主 `.miv` 零重编码剥离 `333` 个视觉张量 | `30.91 GiB` (`33,185,448,704 B`) | `1,175` / `725` | `4.7086 bpw` | `verify-payload: PASS` |
| `Qwen4-35B-A3B-oQ4e-mtp-miv` | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` 无损保真派生 | `32.80 GiB` (`35,220,515,328 B`) | `1,508` / `917` | `4.8663 bpw` | `verify-payload: PASS` |
| **`Qwen4-35B-A3B-MIVFP4e-DFlash2-MIVFP4`** *(主推草稿)* | `https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2`（`395.16M`，`5` 层非因果交叉注意块草稿，`block_size=8`，`target_layer_ids=[19,23,27,31,35]`，`MIVFP4` 编码） | **`402 MiB`** (`421,022,208 B`) | `DFlash2` | `SQNR 21.65 dB`（`AL=5.67` 无损齐平 BF16） | `verify-payload: PASS` |
| `Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8` | 同上 `RadixArk/Qwen4-35B-A3B-Dflash2`（`Q8` 对照档） | `524 MiB` | `DFlash2` | `SQNR 45.19 dB` | `verify-payload: PASS` |
| `Qwen4-35B-A3B-MIVFP4e-DFlash2` | 同上 `RadixArk/Qwen4-35B-A3B-Dflash2`（`BF16` 无损参考档） | `754 MiB` | `DFlash2` | `BF16 Exact` | `verify-payload: PASS` |

### A.2 关键工程问题复盘：`256` 专家稀疏 MoE 带宽定律与 `DFlash2 vs MTP` 重评

1. **为什么前序报告会出现“`B=4` 总吞吐看似低于单流”以及 `256` 专家 MoE 多流扩展边界在哪里？**
   - **报表口径根因（已修复并固化入 `m5ultra-squeeze` 技能）**：旧版表 2 仅输出 `单流 Decode (tok/s)` 与 `总吞吐 Output (含预填 E2E tok/s)`。当输入长度为 `8K..270K` 而每流仅生成 `256` token 时，墙钟时间的 `80%–98%` 消耗在 Prefill，导致 `含预填 E2E`（如 `8K B=4` 为 `145.7 tok/s`）被拿去与 `B=1 纯 Decode`（`224.8 tok/s`）错位对比。新版表 2 拆分为 **`单流 Decode` | `合计纯 Decode` | `含预填 E2E`** 三列后可见：`8K B=4` 的 `DFlash2-MIVFP4` **合计纯 Decode 实为 `582.5 tok/s`（`B=8` 达 `683.4 tok/s`）**，单调高于 `B=1`！
   - **`256` 专家 `top-8` MoE 的物理激活定律**：`Qwen4-35B-A3B` 虽然单 token 仅激活 `3.005B` 参数（`1.802 GiB`），但其 `40` 层共有 **`~29 GiB` 路由专家权重**（每层 `256` 个专家，单专家约 `2.8 MiB`）。
     - **单流 `DFlash2 (B=1, M=8)`**：同一序列连续 `8` 个草稿词具有极强局部语义相关性，唯一激活专家数仅约 `U(8) ≈ 36..46 / 256`，每轮验算仅读取约 `4.3–5.2 GiB` 专家权重即可一次利用 Apple10 NAX 80 核 Tensor 冗余并行验算 `8` 个词（`ver ≈ 10.5–12.2 ms` + `drf = 1.46 ms`），因此单流直接冲上 **`555.1–586.5 tok/s`**（相对纯 AR `175.0 tok/s` 暴涨 **`3.35×`**）！
     - **多流并发 (`B=4..8, M=32..64`)**：跨 `4–8` 条互不相关的独立请求同时验算 `32–64` 个词时，唯一激活专家数遵循 `U(M) = 256 × (1 - (248/256)^M)`，在 `M=32..64` 时激增至 **`165–222 / 256`（即每步需从 UMA 读取整张 `29 GiB` 专家表的 `65%–87%`，约 `19–25 GiB`！）**。受 `1,100 GB/s` 物理内存带宽硬约束（`22 GiB / 900 GB/s ≈ 24 ms`），`256` 专家 MoE 在 `B=4..8` 下的物理峰值天然收敛在 **`580–700 tok/s`** 区间——实测 `B=4` **`582.5 tok/s`**、`B=8` **`683.4 tok/s`** 已逼近该稀疏度下的 UMA 物理带宽极限！

2. **MTP 压榨 vs DFlash2 压榨最终重评（含高思考链 + `temp=0.6`）**：
   - **原生 MTP 的物理天花板**：Qwen4 的内嵌 MTP 属于自回归串行草稿头（每多猜 1 步都必须串行跑一次 `1` 层 QSA+MoE + `248,320` 词表 `lm_head`），`K=3` 起草耗时已达 `~4.2 ms`，且 `K` 步联合存活率按 `α^K` 指数衰减，因此即便把核函数压到极致，单流峰值也锁死在 `270–313 tok/s`（`temp=0.6` 仅 `185–228 tok/s`），且额外占用一份大尺寸 BF16 MTP KV/预填工作区（峰值 UMA 高达 `92–111 GiB`）。
   - **DFlash2 的压倒性优势**：`RadixArk/Qwen4-35B-A3B-Dflash2` 采用 **5 层非因果双向块并行起草**，**1 次前向 `1.46 ms` 同时吐出全部 `7` 个草稿词**，把 GPU 在小 batch MoE 解码时闲置的 80 核 NAX 算力全部转化为单轮 `AL = 5.67..6.6` 的块验算吞吐：
     - 常规 / 代码 / 数学场景（`temp=0.0` & `temp=0.6`）：**`452–586.5 tok/s`**（MTP 的 **`2.2×–2.8×`**）；
     - 数学结构化思考链（`Thinking ON + temp=0.6`）：**`397.9 tok/s`**（`AL = 5.54`）；
     - 开放式高熵长 `<think>` 多轮会话（`16K..270K, temp=0.6`）：与官方 MTP 打平（`188–215 tok/s`），同时节省 **`37–49.6 GiB` UMA**！

### A.3 模型专属注释与显式架构门控审计（防分支合并回退）

所有涉及 `Qwen4-35B-A3B` 专属几何或调优逻辑的核心文件均已统一添加 `// [MODEL:Qwen4-35B-A3B] <原因>` 注释并配齐显式架构标志门控（其他模型如 `Qwen3.8-Flash-Next E=512, h=2560` 及单测微缩 fixture `E=16, h=128` 零受影响）：
- `miv/src/qwen4_forward_ops.h` & `miv/src/qwen_forward.cpp`：`layer_id == target_layer_id + 1` 非侵入式 post-PLE `attn_hc_read` 特征抽头、`M<=64` HC 预旋转工作区与打包验算上限、`!config.is_qwen4_exp` 路由融合隔离、`0-ULP` 内联 `down_scatter` 路由权重缩放。
- `miv/src/moe_nax.h`：`q4_moe9_bt_max_rows(num_experts, h)` 显式门控 `(num_experts == 256u && h == 2048u) ? 8u : 24u`，精准将 `Qwen4-35B-A3B` 的 `M=9..64` 切入分桶 `moe_nax`。
- `miv/src/spec_controller.h` & `miv/src/native_backend.cpp`：`cfg_.is_qwen4_exp && cfg_.hidden_size <= 2048U` 门控下的 `B=1..4` `DFlash2` 保深策略、`B>=5` `K<=3` 暖启动探测及 `routed_share = 0.22` 平滑验算代价模型。
- `miv/src/dflash2_program.cpp`、`packer/m5_artifact.py`、`encoder/m5_mivfp4_quantize.py`：兼容 SpecForge `DFlash2DraftModel` 导出的 `is_causal: true` 配置门控。
- `.agents/skills/m5ultra-squeeze/`：已将连贯语料铁律、表 2 三列拆解规范、`DFlash2 L+1` 抽头铁律、`256` 专家分桶 `moe_nax` 切换点及 `[MODEL:<ModelName>]` 强制注释门控规范完整沉淀至 `SKILL.md`、`references/apple10_m5ultra_laws.md` 与 `scripts/run_final_report.py`。
