# Qwen3.8-Flash-Next 的 Engram SSD 卸载

2026-11-30 在 256 GiB M5 Ultra 上完成了 `Jundot/Qwen3.8-Flash-Next-oQ4e-mtp` 的无损重排，以及 `Qwen/Qwen3.8-Flash-Next` 官方 BF16 文本主干、Engram 和 MTP 的闭环 MIVFP4e 编码。运行时可从 SSD 按需读取 Engram。原生核心与 MLX 的同权重精度对照见下文。

## 使用

M5 外置 SSD 上的 MIVFP4e 模型目录为 `/Volumes/p44pro/models/Qwen3.8-Flash-Next-MIVFP4e`。oQ4e 重排的独立目录为 `/Users/scoltc/repo/experimental-models/Qwen3.8-Flash-Next-oQ4e-mtp-MIV`。两个目录都有 `model.miv`、模型配置、分词器和聊天模板。以下命令使用本分支构建的核心和 Metal 库。

```sh
cd /Users/scoltc/.cache/ninfer-checks/qwen4-engram.5856Wl
build/serve/ninfer-metal-serve \
  --no-default-config \
  --model-dir /Volumes/p44pro/models/Qwen3.8-Flash-Next-MIVFP4e \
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

## oQ4e 重排与 Engram 驻留对照

| 指标 | SSD 按需读取 | 全表驻留 |
| --- | ---: | ---: |
| Engram 表的 Metal 常驻空间 | 0 B | 32,000,153,600 B |
| 相同独立进程的最大 RSS | 68.51 GiB | 98.32 GiB |
| 5-token 输入，生成 6 个 token 的累计文件读取 | 160 行，16,000 B | 0 行 |
| 16-token 单次预填充的最终 logits | 两种模式的全部 248,320 个 float32 值逐字节相同 | 同左 |

两个进程分别打开同一个 99.505 GiB 的 MIV v2 文件。对输入 `The capital of France is`，两种模式和归档 MLX 实现均依次生成 `[11751, 13, 561, 6511, 314, 9564]`。HTTP 流式聊天生成了「Paris」，该请求实际读取了 448 行，合计 44,800 个逻辑字节。前缀缓存实验的冷请求命中 0 个 token，热请求命中全部 217 个 token，首个输出一致。

打包器的预检通过了 48 层图、512 个路由专家、top-10 和 128 个 Engram 分片。最终载荷校验通过。限制同时映射的张量后，重排的最大 RSS 为 1.74 GiB，两次打包的 1,375 个权重对象和校验信息一致。对每片的首行、中间行、末行分别从源 safetensors 和 MIV 读取编码、缩放、偏置，共比对 1,152 段原始数据。128 片全部保留 160 列，三个 int64 元数据张量及共享缩放也逐字节相同。

256 GiB 实机设置 96 GiB 加载预算后，也从 oQ4e 目录完成了 HTTP 流式生成。96 GiB 物理机的系统内存压力、并发和长上下文上限仍待实测。合成 BF16/FP8 单测另外覆盖原始 HF 命名、打包过的表直接复制、整数精度、HC/QSA/PLE 校准及 MTP 权重保留。

## 官方 BF16 到 MIVFP4e

输入为 M5 上 `/Users/scoltc/repo/models/Qwen/Qwen3.8-Flash-Next` 的 131 个 safetensors 文件，共 335.28 GiB。使用 12 组 96-token 语料、闭环校准、局部 FWHT-64、NAX 预排布及 MTP 保留。正式校准耗时 333 秒，得到 497 项有限激活数据。使用这份校准数据的 Metal 编码和写盘耗时 2,345 秒。48 层 × 512 个专家的三维权重沿用 Gaussian 权重拟合；有校准输入的二维权重使用原有闭环配方。四流 HC 按架构约定跳过全局 SpinQuant R1。

| 成品核验 | M5 Ultra 实测 |
| --- | --- |
| `model.miv` | 104,687,623,680 字节，97.498 GiB |
| 整文件 SHA-256 | `ce5da3fb96696f048066add45613a45be0a91e5789eb3ca341507c1e33864f28` |
| 量化对象的实际位宽 | 4.6642 bit/weight，以对象存储字节除以逻辑权重数计算 |
| 模型结构 | 1,375 个权重对象，其中 32 个属于 MTP，128 个属于 Engram |
| 独立源权重对照 | Engram 的 1,152 段编码、缩放、偏置均与源 BF16 重算相同，3 个整数元数据张量逐字节相同，另有 10,240 个路由专家解码值与 NumPy 拟合逐值相同 |
| Metal 编码 | 加速拟合 124,016,066,560 个权重，正式运行抽查 5,504 组，触发 NumPy 回退 0 次 |

完整词表对照使用原始 BF16 权重逐层执行归档 MLX 前向。两端均先处理提示前缀，再输入末 token，每条比较 248,320 个 logits。

| 提示 | BF16 首选 | MIVFP4e 首选 | 余弦相似度 |
| --- | --- | --- | ---: |
| `The capital of France is` | Paris | Paris | 0.978613 |
| `The chemical symbol for gold is` | derived | Au | 0.993232 |
| `中国的首都是` | 北京 | 北京 | 0.994512 |
| `def square(x):` 后续写 `return x *` | x | x | 0.991051 |

化学提示的两个候选在 BF16 和 MIVFP4e 中均排前两位，量化后次序互换。以上四条只覆盖短提示的下一 token。独立的贪婪续写测试由普通解码和 MTP 同时生成 `Paris. The capital of Germany is Berlin. The capital of Italy is Rome.`，16 个 token 逐个一致，6 轮 MTP 提议 12 个 token，接受 9 个。

首次整模生成检出 NAX 专家核在反查输入 token 时固定按 top-8 计算。这个模型采用 top-10，原实现会把第 9、10 路分给下一行。核心已改为使用模型的实际 top-k。回归测试为两行输入设置不同的值，覆盖 top-8、top-10 及 BM8、BM32、BM64 三种 Metal 分块。

从外置 SSD 的最终目录以 96 GiB 加载预算启动服务，两次流式聊天分别返回 `Paris` 和 `北京`，均收到 `[DONE]`。此时 Engram 的 Metal 常驻空间为 0 B，服务实际读取了 864 行、86,400 个逻辑字节。同一成品的 SSD / 全表驻留对照中，248,320 个 logits 逐位相同，随后生成的 16 个 token 也完全相同。进程最大 RSS 分别为 66.54 GiB 和 96.35 GiB，Metal 常驻空间相差 32,000,153,600 B（29.80 GiB）。模型目录的 `model.miv.sha256` 和 `validation.json` 保留校验值及推理结果。

用同一提示在 SSD 模式下分别连续运行两次，每次生成 48 个 token。普通解码两次为 48.34、48.37 tok/s，MTP 两次为 63.11、70.89 tok/s。速度按客户端收到第一个至最后一个 token 的 47 个间隔计算。四次的 48 个 token 逐个相同，两次 MTP 共接受 60 / 76 个提议。这组短提示用于验证真实解码速度，长上下文的同权重验收见下节。

## oQ4e 同权重精度验收

比较对象是仓库归档的 `mlx_vlm_qwen4_exp_compat`。使用 BF16 KV、相同权重和 token ID。短样本使用 16-token 整段预填充。4096-token 样本固定双方的分块，并在最后一个 token 比较完整词表与 QSA 的 512 个候选块。

| 对比项 | 实测 | 计划门槛 |
| --- | ---: | ---: |
| 最终 logits 余弦，16 tokens | 0.996072，双方 top-1 为 1 | ≥ 0.9995 |
| 最终 logits 余弦，4096 tokens | 0.987325，双方 top-1 为 760 | ≥ 0.999 |
| 第 3 层 QSA 选块重合 | 504 / 512，98.44% | ≥ 99% |
| 第 47 层 QSA 选块重合 | 471 / 512，91.99% | ≥ 99% |

这些结果尚未达到计划的参考精度门槛。SSD 与驻留模式的相同 logits 把排查范围缩小到了共同的原生计算路径。作为对照，同一 MLX 短样本从整段改为 15+1 分块，参考实现自身的 logits 余弦为 0.997372，top-1 从 1 变为 760。修正 top-k 后，双方同用 15+1 分块时实测余弦为 0.996062，top-1 均为 760。4096-token 对照重跑仍为 0.987325，第 3、47 层分别重合 504、471 个块。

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
sh encoder/metal/build.sh "$ENCODER_TOOLS"
python3 encoder/m5_mivfp4_quantize.py --source "$BF16_MODEL" --output-dir "$OUTPUT" \
  --source-repo Qwen/Qwen3.8-Flash-Next --tier mivfp4e --closed-loop --preserve-mtp \
  --calibration-samples 12 --calibration-seq-len 96 --jobs 32 --fwht64 --nax-pretile \
  --metal-encoder-dir "$ENCODER_TOOLS"
python3 -m pytest -q miv/tests/test_qwen4_exp.py
ctest --test-dir build -R 'qwen4_|omlx_m5_(b0_artifact|b2_moe|b3_gdn|serve_e2e)$' --output-on-failure
```

当前分支新增的 CTest 覆盖原语、编解码、回滚和缓存恢复。既有 `test_m2_mivfp4_quantizer.py` 的两项断言在子分支基线也失败，一项仍要求 `lm_head` 升到 Q8，另一项仍要求已经归档的 `omlx/omlx` 校准文件存在。原计划的同权重逐层精度和融合提速验收仍待完成。

M5 的 oQ4e 原始日志保存在 `/Users/scoltc/.cache/ninfer-checks/qwen4-engram.5856Wl`。其中 `final-acceptance.log` 记录驻留对照和参考精度，`row-parity.json` 记录原始行校验，`prefix-real.log` 记录 HTTP 缓存命中，`regression-27b.log` 记录旧模型回归。

官方 BF16 编码及复核记录位于 M5 外置盘 `/Volumes/p44pro/models/.qwen38-flash-next-encode.znbeAX/qualification`。`integrity.json` 记录整包及源权重核验，`topk-qualification.log` 记录修正后的生成与 BF16 对照，`residency.json`、`external-http.json`、`serving48.json` 分别记录两种驻留模式、实际 HTTP 回答和解码测速，`oq-matched-postfix.json` 记录同权重内核复测。在 M5 上，本次 7 项定向 CTest 及 10 项定向 Python 测试通过。
