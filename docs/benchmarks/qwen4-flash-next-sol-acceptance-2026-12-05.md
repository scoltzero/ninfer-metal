# Qwen3.8-Flash-Next M5 Ultra 实机验收｜2026-12-05

候选 `71712901`，性能基线 `33f35e6d`。A 用 oQ4e 原始权重及其 MIV；B/C/D 用 MIVFP4e-P3。所有 GPU 测量均在 `m5ultra`，未改动业务主工作区或生产配置。本次未改推理内核。

## A｜精度未达标，已补齐 16K

原生 BF16 KV、64-token prefill chunk（前缀分块，末 token 单行）；MLX 是现有隔离环境里的 oMLX `v0.8.4` 参考路径，使用同一 oQ4e 源模型和 token 序列。QSA 从实际 gathered decode 的选块中取样，没有替换选块计算。

| 输入 | 末行 logits 余弦 | Top-1 原生 / MLX | L3 QSA | L47 QSA |
|---|---:|---:|---:|---:|
| 16 tokens | 0.996363 | 760 / 760 | 不触发稀疏 | 不触发稀疏 |
| 4,096 tokens | 0.982714 | 760 / 760 | 506 / 512（98.83%） | 463 / 512（90.43%） |
| 16,384 tokens | 0.989040 | 760 / 760 | 501 / 512（97.85%） | 449 / 512（87.70%） |

门槛：T16 余弦 ≥0.9995；长输入余弦 ≥0.998，两个 QSA 层均 ≥98%。4K 旧参考给候选 0.989413；本次 MLX 参考与旧参考 logits 余弦 0.995970，但两个 QSA 层的参考选块各 512/512 相同。两份 4K logits 结果保留并区分，不视为同一参考。

T16 取 48 层的末 token HC 混合表征：零基 L0/L1/L2 的余弦为 0.999952 / 0.999866 / 0.991069。L2 是 GDN 块，L3 才是首个 QSA；模型唯一 PLE 在零基 L1。第一个明显偏差出现在 **L2 的块输出**，不是稀疏 QSA 首次启用。此取样不能区分是 L1 PLE 后的未混合状态、L2 HC/RMSNorm、GDN、MoE，还是相关投影的算术差异。后续应对 L1 PLE 后的四流残差，到 L2 HC norm、GDN 输出和 MoE 输出按顺序取样，找第一处同输入分叉。

## B｜冷预填提速，末行 argmax 一致

| 同一提示长度 | 基线 tok/s | 候选 tok/s | 提升 | Argmax |
|---|---:|---:|---:|---:|
| 32,768 | 4,252.49 | 4,723.74 | +11.08% | 760 / 760 |
| 131,072 | 4,450.10 | 4,984.68 | +12.01% | 760 / 760 |

四个预填测量区间的系统 pageouts / swapouts 均为 0；但首轮脚本的**整个窗口**为 62 / 0，不能写成全程零换出，也不能把这 62 页直接归因于某一个模型进程。此轮 C 用估算填充行数，名义 32K 实为 51,117 tokens，名义 128K 实为 204,639，名义 256K 返回 HTTP 400；此轮 C 无效，B 的精确 token 文件不受影响。

## C｜长上下文通过；默认缓存策略不是零写盘

修正验收脚本，用模型 tokenizer 预估文档长度、留出模板和输出空间，以实际 HTTP `usage.prompt_tokens` 复核。先保留默认缓存策略实测，再独立测纯内存配置。

| 名义长度（纯内存配置） | 实际提示 tokens | 冷 TTFT | 热 TTFT | 多跳召回 |
|---|---:|---:|---:|---:|
| 32K | 32,580（热请求） | 7,320.72 ms | 103.13 ms | — |
| 128K | 130,898 | 28,909.79 ms | 136.80 / 135.24 ms | 3 / 3 |
| 256K | 261,952 | 59,773.46 ms | 165.79 / 165.81 ms | 3 / 3 |

`auto` 选中 `resident`，Engram 常驻 32,000,153,600 B（29.80 GiB）。默认允许前缀缓存溢写，`kv-accel-mode=off` 并不能关闭独立的 `prefix_cache_nvme_spill`：默认实测 KVMem 新写 **1,838,190,592 B**，未达零写盘。独立测试进程显式关闭前缀溢写及退出持久化后，KVMem 写入 / offloaded / evicted 均为 **0**，Phase C pageouts / swapouts **0 / 0**。这不是默认配置修复，也不包含对生产缓存的修改。

HTTP B=1 四档 P3 吞吐（0.2 / 0.4 / 0.6 / 0.7）：176.67 / 162.44 / 129.98 / 142.15 tok/s。接受率 40.48% / 48.09% / 44.36% / 58.37%。短请求各自提前结束，单轮数据不能解释为温度对吞吐的因果曲线。HTTP B=2 双 MTP / MTP+JSON classifier 聚合 144.85 / 117.06 tok/s；不满足相对最快 B=1 的提速门槛。

## D｜双 MTP Packed 命中；专设异构场景未签收

第一轮 UDS 驱动固定了 seed，会触发 `PositionCoupledV1` 的 verify-parity T=1 路径；因此 `packed_batch_calls=0`。去掉 seed 后，用下表复测。UDS 的异构探针只是不同采样参数，这个接口没有设置 classifier 角色；不能把它当成 HTTP classifier 的内部计数。

| PLE 模式 | 双 MTP 聚合 tok/s | Packed / 其中混合宽度 | 异构探针聚合 tok/s | 异构 Packed |
|---|---:|---:|---:|---:|
| `auto` → `resident` | 171.46 | 47 / 10 | 148.30 | 0 |
| `mmap` | 140.19 | 45 / 25 | 148.86 | 0 |

`mmap` 双 MTP 当轮读了 7,440 行 PLE，常驻 Engram 0 B。10 / 25 次混合宽度来自**双 MTP**场景（不等价于指定的 MTP+classifier）。要签收指定异构门槛，需在实际 HTTP classifier 场景采集内部计数，并区分 `MTP Verify + T=1 AR` 和两个 verify 切片宽度不同这两种命中。纯内存 C/D 整个测量窗口 pageouts / swapouts 为 0 / 0。

## 恢复与证据

- 最后一次恢复时间 21:51:43（北京时间），复查 21:53:08：`8080` 为 `ok`、`active_requests=0`、原模型 `Qwen3.8-27B-MIVFP4e-heretic-mlx`。恢复前后模型元数据只见 `nvme_index_load_ms` 变化。
- A 的原生 `T16` 去掉所有层取样，末行 logits 与全层取样逐元素相同；只取 L0/L1/L2 也复现该落差。`chunk=1` 探针被运行时拒绝采用，实际 cap 是 144；这不是有效的单 token 递推对照。
- M5 Ultra 原始证据根目录：`/Users/scoltc/.cache/ninfer-checks/qwen4-5fixes-sol/`。下面路径均相对此根目录；以前的 `results/` 保留。
  - `sol-a.lOrkvr/comparison.json`、`probe_comparison.json`，以及 `ref-gather.py` 和模型原始取样。
  - `sol-bcd.bnvCwP/phase_b_prefill.json`、`stage2_full_summary.json`。
  - `sol-cd.pvEKT2/phase_c_serve.json`：默认允许前缀 SSD 溢写的对照。
  - `sol-d.8BgYst/phase_d_uds.json`：固定 seed 的对照。
  - `sol-mem-cd.wjwDtN/stage2_full_summary.json`：纯内存 C/D 最终复测，`exit-status=0` 仅代表脚本完整执行，不代表所有验收门槛通过。
