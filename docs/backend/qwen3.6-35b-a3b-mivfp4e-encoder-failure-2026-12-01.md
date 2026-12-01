# Qwen3.6-35B-A3B 官方 BF16 转 MIVFP4e 失败记录

2026-12-01，Apple M5 Ultra，上海时间。官方 BF16 模型已完整下载。MIV.app 自带的 encoder 在第 1 个 MoE 层收集校准激活时退出，返回码为 `1`。输出目录中没有生成 `model.miv`。

## 输入与下载校验

| 项目 | 实测值 |
|---|---|
| 官方模型 | `Qwen/Qwen3.6-35B-A3B` |
| Hugging Face 修订 | `345d467b117d1fd5eda9b879a5988de9ae5f47a7` |
| M5 上的原版目录 | `/Users/scoltc/repo/models/Qwen/Qwen3.6-35B-A3B` |
| 下载时间 | 00:17:51 至 00:39:33 |
| 校验结果 | 40 个文件，71,926,859,142 字节，26 个权重分片，1,045 个索引张量 |
| 模型配置 | BF16，40 层，隐藏维度 2,048，每层 256 个路由专家，每个 token 选 8 个 |

下载使用官方仓库的固定修订。逐文件核对了 LFS SHA-256 或 Git blob 标识，并逐分片核对 safetensors 文件头中的张量名与索引归属。第 24 个分片首次连接失败，重试后通过校验。[Hugging Face 固定修订](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/345d467b117d1fd5eda9b879a5988de9ae5f47a7)

## 转换命令与结果

00:39:36 启动 MIV.app 随包发布的 encoder，使用默认校准参数（12 个样本，每个 96 个 token），启用闭环量化。00:39:37 进程退出。此次使用原始权重和现有工具，未经代码修改或权重改名。

```sh
kit=/Applications/MIV.app/Contents/Resources/ModelTools
run_dir=/Users/scoltc/repo/.qwen36-35b-miv-_h7zlop5
export PYTHONHOME="$kit/Python/cpython-3.11"
export PYTHONPATH="$kit:$kit/Python/framework-mlx-base/lib/python3.11/site-packages"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1

"$PYTHONHOME/bin/python3" "$kit/miv_tools/m5_mivfp4_quantize.py" \
  --source /Users/scoltc/repo/models/Qwen/Qwen3.6-35B-A3B \
  --source-repo Qwen/Qwen3.6-35B-A3B \
  --output-dir "$run_dir/encoded/Qwen3.6-35B-A3B-MIVFP4e" \
  --tier mivfp4e --closed-loop
```

```text
[  5.0%] [imatrix] Collecting calibration activations (streaming)...
[  8.0%] [imatrix] Streaming calibration layer 1/40
KeyError: 'Module weight not found: model.language_model.layers.0.mlp.switch_mlp.gate_proj'
```

## 失败原因

官方模型将所有专家的 gate 和 up 投影合并存放。下面是直接从第 0 层分片文件头读取的两个张量。40 个主干层都使用相同的 `experts.gate_up_proj` 命名，末尾没有 `.weight`。

| 官方张量全名 | BF16 形状 | 实际分片 |
|---|---|---|
| `model.language_model.layers.0.mlp.experts.gate_up_proj` | `[256, 1024, 2048]` | `model-00001-of-00026.safetensors` |
| `model.language_model.layers.0.mlp.experts.down_proj` | `[256, 2048, 512]` | `model-00002-of-00026.safetensors` |

encoder 将源模型识别为 `full_precision`。随包打包器的 `discover_moe_expert_groups` 匹配合并专家张量时要求名称以 `.weight` 或 `.weight_packed` 结尾。在同一份官方输入上直接调用该函数，实测识别出的专家组为 **0**。

校准随后在 `m5_mivfp4_quantize.py` 第 1498 行请求内部表示 `switch_mlp.gate_proj`。由于没有建立从官方合并张量到该表示的映射，读取函数在第 1164 行抛出上面的异常。这是此次运行遇到的第一个阻塞点。后续量化、模型写出和推理阶段均未执行。

## 复核记录

M5 上的记录目录为 `/Users/scoltc/repo/.qwen36-35b-miv-_h7zlop5`。

| 文件 | 内容 |
|---|---|
| `hf-manifest.json`、`download.log`、`download.ok.json` | 官方逐文件摘要、传输过程和最终校验结果 |
| `encoder.start.json`、`encoder.log`、`encoder.exit.json` | 实际参数、完整错误栈、起止时间和退出码 |
| `expert-mapping.json` | 工具识别出的专家组数量、实际张量名、类型和形状 |

M5 实际运行的两个脚本与本次工作区版本的 SHA-256 一致。

| 脚本 | SHA-256 |
|---|---|
| `m5_mivfp4_quantize.py` | `8af3de2880a7ad1ab2b515ae321c8e20be082e27c7c87a1c8930a0d7c6b4cfea` |
| `m5_artifact.py` | `064fcff520925ab1bebcbc4518cfefac6f04765192eb7683951921346880de3d` |

## 根因修复与 M5 Ultra 全量复测结论（同日闭环）

1. **裸融合 MoE 专家与视觉权重省略根因修复**：
   - `packer/m5_artifact.py` 新增零权重统一结构化解析器 `resolve_source_plan(config, tensor_headers)`，对无 `.weight` 后缀的官方 HF 融合专家参数（`*.mlp.experts.{gate_up_proj,down_proj}` 及伴随 `_scale`/`_scale_inv`）进行全模型通用的结构归一化，不再依赖 `model_type` 分支；
   - 默认 `strip_non_text=False`，将多模态视觉/投影权重（含 5D Conv3D、ViT `.bias`、非 64 对齐 2D 投影）无损保留至 `.miv` 容器的 `ModelComponent::vision` 分区，文本模式（`text,mtp`）驻留开销为 `0 B`；
   - `encoder/m5_mivfp4_quantize.py` 增加零权重预检门禁 `plan_mivfp4_encode` 与 `--dry-run` CLI（`< 50 ms` 完成 Pass 0/1/2 槽位、校准依赖与容器布局核验），同时修复了 3D 路由专家 `switch_mlp.down_proj` 在 SpinQuant `R_1` 输出旋转时缺少转置（原 `einsum("oi,eif->eof", ...)` 修正为精确 $R_1^T$ 单次 BLAS `SGEMM`，编码耗时由 `3202.6s` 降至 `656.0s`），并纳入真实 Checkpoint Header 快照契约测试 `miv/tests/test_checkpoint_snapshot_contracts.py`。

2. **M5 Ultra 实测编码与推理产物（`Qwen/Qwen3.6-35B-A3B` 官方 BF16 -> `MIVFP4e`）**：

| 项目 | 实测值 |
|---|---|
| 输出目录 | `/Volumes/p44pro/models/Qwen3.6-35B-A3B-MIVFP4e` |
| `model.miv` 字节数 | `20,952,485,888`（含 333 个无损 BF16 视觉对象 + 20 个 MTP 对象） |
| `model.miv` SHA-256 | `effb8d7305f7c9a0bf117dbc08c9457cacbe606848eaa3a1b32caf51037aadac` |
| 等效位宽 / 聚合 SQNR / 编码耗时 | `4.5192 bpw` / `22.012 dB` / `656.02 s` |
| `--dry-run` 预检耗时 / 对象数 | `13.58 ms` / `1,086`（与实跑 C++ `omlx_m5_inspect_artifact --verify-payload` 完全一致） |
| `ninfer-metal-serve` 真机推理（MTP） | `208.88 tok/s`（`53` tokens / `0.254 s`，物理问答与 `17 * 23 = 391` 完全准确） |
