# Qwen3.8-Flash-Next 的 Engram SSD 卸载

2026-11-30 在 256 GiB M5 Ultra 上测试了 `Jundot/Qwen3.8-Flash-Next-oQ4e-mtp`。原生 MIV 服务已经可以从 SSD 按需读取 Engram 并生成文本。当前分支仍有与 MLX 参考前向的数值差异，详细结果见下文。

## 使用

已经打包的 M5 模型目录为 `/Users/scoltc/repo/experimental-models/Qwen3.8-Flash-Next-oQ4e-mtp-MIV`，内含 `model.miv`、原始模型配置、分词器和聊天模板。使用本分支构建的核心及同一次构建的 Metal 库。从 M5 的隔离构建目录可以直接运行以下命令。

```sh
cd /Users/scoltc/.cache/ninfer-checks/qwen4-engram.5856Wl
build/serve/ninfer-metal-serve \
  --no-default-config \
  --model-dir /Users/scoltc/repo/experimental-models/Qwen3.8-Flash-Next-oQ4e-mtp-MIV \
  --metallib-dir "$PWD/build/miv/metallib" \
  --ple-residency mmap --kv-dtype bf16 \
  --max-concurrency 1 --max-context 4096 \
  --spec-backend mtp --draft-tokens 3 \
  --host 127.0.0.1 --port 18080
```

服务配置、模型覆盖配置和 `m5rt_runner --ple-residency` 接受相同的三个值。MIV App 的模型设置在「MIV 核心参数」下提供「Engram 存储位置」，重新加载模型后生效。

| 设置 | 实际行为 |
| --- | --- |
| `mmap` | 表保存在 SSD 上的同一个 `.miv` 中。运行时计算 N-gram 索引，用 `pread` 读取命中行的编码、缩放、偏置，并在 GPU 解量化。预填充可向系统提前申报下一块需要的文件页。 |
| `resident` | 加载时把表上传到 Metal 权重缓冲区。GPU 计算索引并查表。 |
| `auto` | 根据设备物理内存选择模式。低于 160 GiB 使用 SSD，达到 160 GiB 使用驻留模式。 |

```toml
[engine]
ple_residency = "mmap"
```

`GET /v1/models` 返回实际采用的 `ple_residency_effective`、表大小 `ple_table_bytes`、表的 Metal 常驻字节 `ple_resident_bytes`，以及文件读取的累计行数和逻辑字节数。每个 token 有 16 个 head，每行 80 字节编码、10 字节缩放和 10 字节偏置，合计 1,600 字节。文件系统以页为单位缓存数据，物理 SSD 读流量取决于缓存命中情况。

## 真机结果

| 指标 | SSD 按需读取 | 全表驻留 |
| --- | ---: | ---: |
| Engram 表的 Metal 常驻空间 | 0 B | 32,000,153,600 B |
| 相同独立进程的最大 RSS | 68.51 GiB | 98.32 GiB |
| 5-token 输入，生成 6 个 token 的累计文件读取 | 160 行，16,000 B | 0 行 |
| 16-token 单次预填充的最终 logits | 两种模式的全部 248,320 个 float32 值逐字节相同 | 同左 |

两个进程分别打开同一个 99.505 GiB 的 MIV v2 文件。对输入 `The capital of France is`，两种模式和归档 MLX 实现均依次生成 `[11751, 13, 561, 6511, 314, 9564]`。HTTP 流式聊天生成了「Paris」，该请求实际读取了 448 行，合计 44,800 个逻辑字节。前缀缓存实验的冷请求命中 0 个 token，热请求命中全部 217 个 token，首个输出一致。

打包器的预检通过了 48 层图、512 个路由专家、top-10 和 128 个 Engram 分片。最终载荷校验通过。限制同时映射的张量后，重排的最大 RSS 为 1.74 GiB，两次打包的 1,375 个权重对象和校验信息一致。对每片的首行、中间行、末行分别从源 safetensors 和 MIV 读取编码、缩放、偏置，共比对 1,152 段原始数据。128 片全部保留 160 列，三个 int64 元数据张量及共享缩放也逐字节相同。

在 256 GiB 实机上，服务设置 96 GiB 加载预算后，也成功从上述独立模型目录启动并完成 HTTP 流式生成。96 GiB 物理机的系统内存压力、并发和长上下文上限仍待实测。原始 BF16 模型的 131 个文件在 M5 上完成了头部检查，真实表的抽样行完成了 g32 编码。闭环 MIVFP4e 端到端测试使用小型 BF16/FP8 模型，覆盖原始 HF 命名、打包过的表直接复制、整数精度、HC/QSA/PLE 校准及 MTP 权重保留。

## 精度验收

比较对象是仓库归档的 `mlx_vlm_qwen4_exp_compat`。使用 BF16 KV、相同权重和 token ID。短样本使用 16-token 整段预填充。4096-token 样本固定双方的分块，并在最后一个 token 比较完整词表与 QSA 的 512 个候选块。

| 对比项 | 实测 | 计划门槛 |
| --- | ---: | ---: |
| 最终 logits 余弦，16 tokens | 0.996072，双方 top-1 为 1 | ≥ 0.9995 |
| 最终 logits 余弦，4096 tokens | 0.987325，双方 top-1 为 760 | ≥ 0.999 |
| 第 3 层 QSA 选块重合 | 504 / 512，98.44% | ≥ 99% |
| 第 47 层 QSA 选块重合 | 471 / 512，91.99% | ≥ 99% |

这些结果尚未达到计划的参考精度门槛。SSD 与驻留模式的相同 logits 把排查范围缩小到了共同的原生计算路径。作为对照，同一 MLX 短样本从整段改为 15+1 分块，参考实现自身的 logits 余弦为 0.997372，top-1 从 1 变为 760。后续逐层定位须固定参考实现、分块、精度和解码入口。

## 解码与回归

MTP 在 1K 和 8K 重复序列上各生成 16 个 token，与关闭 MTP 逐个一致。含 EOS 的合成测试覆盖接受 0、1、2、3 个候选后的继续生成、普通检查点和 UMA 检查点恢复，恢复后 logits 与重跑逐字节一致。

使用全表驻留、MTP 和 64-token 预填充块，1K、8K、32K 三次运行均生成 16 个 token。核心记录的主干预填充 GPU 时间分别为 22.36、185.64、829.45 秒，折合 45.8、44.1、39.5 tok/s。这是阶段性运行记录，包含同机其他验证活动，不能用于给融合内核的提速幅度定标。11 专家单行融合保留为实验开关 `OMLX_M5_QWEN4_MOE11=1`。32-token 对照的输出一致，默认路径与实验路径的 GPU 解码分别为 50.13 和 10.74 tok/s，默认仍使用原有分组路径。

现有 `Qwen3.8-27B-oQ4e-mtp` 以基线、候选、候选、基线顺序运行，每次生成两组 48 个 token。四次输出一致，GPU 解码中位数为 52.24 和 52.22 tok/s。宽 MoE 测试覆盖 1、8、64、512 行及 512 个专家，高位专家的分桶、分数和填充位置均有断言。M5 的 AGX 管线审计显示，BM8、BM32、BM64 三个 512 专家分桶核均使用 8,192 B 线程组内存，spill 均为 0 B。

## 复测

```sh
python3 packer/m5_artifact.py inspect-source "$MODEL"
python3 packer/m5_artifact.py convert --source "$MODEL" --output "$ARTIFACT" \
  --source-repo Jundot/Qwen3.8-Flash-Next-oQ4e-mtp --no-fwht64
python3 packer/m5_artifact.py inspect "$ARTIFACT" --verify-payload
python3 -m pytest -q miv/tests/test_qwen4_exp.py
ctest --test-dir build -R 'qwen4_|omlx_m5_(b0_artifact|b2_moe|b3_gdn|serve_e2e)$' --output-on-failure
```

当前分支新增的 CTest 覆盖原语、编解码、回滚和缓存恢复。既有 `test_m2_mivfp4_quantizer.py` 的两项断言在子分支基线也失败，一项仍要求 `lm_head` 升到 Q8，另一项仍要求已经归档的 `omlx/omlx` 校准文件存在。完整原始 BF16 模型的重新量化，以及达到逐层数值门槛后的融合性能验收仍待完成。

M5 原始日志保存在 `/Users/scoltc/.cache/ninfer-checks/qwen4-engram.5856Wl`。其中 `final-acceptance.log` 记录驻留对照和参考精度，`row-parity.json` 记录原始行校验，`prefix-real.log` 记录 HTTP 缓存命中，`regression-27b.log` 记录旧模型回归。
