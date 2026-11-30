# MIV for macOS

MIV 的 Swift 界面、菜单、图标、中文资源和工具源码均位于本目录。推理由仓库中的原生 `ninfer-metal-serve` 执行。模型下载、oQ 量化和评测使用随 App 打包的独立 Python 环境。两个 App 可以分别修改、构建和运行。

## 构建

在 Apple Silicon、macOS 27 和 Xcode 27 上安装 CMake、Ninja 和 uv，从仓库根目录运行：

```sh
./miv-app/build-app.sh
open dist/MIV.app
```

首次构建从本目录的运行时配方生成 `build/miv-python`。已有对应布局的可重定位 CPython 3.11 与依赖集时，可以用 `MIV_PYTHON_RUNTIME` 指定。发布包包含运行时，使用者不需要安装 Python 或 oMLX。

## 配置和数据

- 在「服务器」中选用端口、模型库和可选的外部 TOML。原生实例可通过「连接现有服务」查看状态和运行基准。
- 本机托管使用 MIV 自己的设置和应用支持目录。单模型的「MIV 核心」分栏覆盖选中模型的启动设置，留空继承。加载参数在模型重新加载后生效。请求中显式指定的生成参数优先于单模型和全局默认值。
- 单模型设置新增独立 **「KV 加速」** 子页，完整支持 `ActKV-Lite`、`KVMem`（NVMe 两级冷归档）与 `512K / 1M` `Dynamic YaRN`：
  - **上下文扩展快捷预设（256K / 512K / 1M）**：一键应用 **「256K 原生无损」**（`max_context=262,144`、`off`）、**「512K 动态扩展」**（`max_context=524,288`、`Dynamic YaRN` + `ActKV-Lite` `16K` 预算）或 **「1M 动态扩展 + KVMem」**（`max_context=1,048,576`、`Dynamic YaRN` + `KVMem + ActKV-Lite` `16K` 预算 + `32 GiB` NVMe 冷归档）；同时提供场景预设（严格无损 / `ActKV-Lite` / `KVMem + ActKV-Lite`）与跨字段实时校验（`R < B`、`beta_fast > beta_slow`、`Static YaRN` 倍率 `> 1.0`）。
  - **`KvAccelRuntimeSection` 运行状态面板**：模型加载后实时展示架构适配器（`full_attention` / `hybrid_gdn_full_attn` / `mla_latent`）、本次加载与实际生效模式、加速状态与未激活/回退原因、RoPE 扩展模式与当前 YaRN 倍率、物理/逻辑 KV 页池容量（解耦流式时自动提示）以及当前活跃页、累计淘汰页、NVMe 冷归档体积、冷页召回与整会话恢复计数。
  - 修改 KV 加速与 Dynamic YaRN 参数后，保存并重新加载模型即可生效；App 本地单元测试可通过 `cd miv-app && swift test` 运行（当前 `25/25` 通过，含中英文本地化 `plutil -lint` 校验）。
- 量化页同时提供通用 oQ 量化与 M5 Ultra 原生 `MIVFP4` / `MIVFP4e` 转换器（支持全精度/FP8 五级 SpinQuant+W4A8 闭环量化、`MXFP4`/`NVFP4` 无损转码及 `oQ4e` 二次量化防呆拦截）。
- 代码评测在单独的 macOS 沙箱内执行。准确率可分评测集选择样本数，支持导出逐题结果。上下文测试验证当前已加载实例的可用长度，结果可以保存到本机模型设置。
