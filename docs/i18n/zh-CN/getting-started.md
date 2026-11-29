[English](../../getting-started.md) | **简体中文** | [繁體中文](../zh-TW/getting-started.md) | [日本語](../ja/getting-started.md) | [한국어](../ko/getting-started.md) | [Español](../es/getting-started.md) | [Français](../fr/getting-started.md) | [Deutsch](../de/getting-started.md)

# 快速入门与配置

本文说明如何编译零 MLX 的 `miv/` 核心与独立 `serve/` 服务、使用 `packer/` 检测与打包 `.miv` 权重、使用 `encoder/` 量化 `mivfp4`/`mivfp4e` 权重、构建独立 macOS 桌面应用 `MIV.app`（`miv-app/`）、接入 `oMLX-extend`、配置 `serve/config/ninfer-metal.toml`，以及调用底层 CLI 和守护进程。如果使用 `oMLX` macOS 应用，亦可先看 **[`oMLX-extend` 可视化上手指南](omlx-extend-guide.md)**。

---

## 环境要求

| 模式 | 硬件 | 系统与工具链 |
|---|---|---|
| **运行时（预编译包 / `MIV.app`）** | Apple M5 / M5 Pro / M5 Max / M5 Ultra（`MTLGPUFamilyApple10+`） | `macOS 27+`（`miv/` 与 `serve/` 零 Xcode、Python、MLX 或 Homebrew 依赖） |
| **源码编译** | Apple Silicon（`arm64`） | `macOS 27+`、`Xcode 27+`（macOS 27 SDK）、`CMake 3.27+`、`Ninja`（构建 `miv-app/` 另需 `uv`） |

---

## 1. 编译 `miv/` 核心与 `serve/` 独立服务（零 MLX / 零 Python）

根目录 [`CMakeLists.txt`](../../../CMakeLists.txt) 分别构建 `miv/`（静态运行时、预编译 Metal 4 `.metallib` 着色器、`mseries_backendd`、`m5rt_runner`、探针）与 `serve/`（含内嵌 `/` 网页控制台的 `ninfer-metal-serve`）：

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer

cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOMLX_M5_BUILD_NAX_METALLIB=ON \
  -DOMLX_M5_BUILD_MLX_LEGACY_SMOKE=OFF \
  -DOMLX_M5_BUILD_PROBES=ON \
  -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release

# 校验独立服务与 Sidecar 守护进程版本
./build/release/serve/ninfer-metal-serve --version
./build/release/miv/mseries_backendd --version

# 运行 CTest 套件
ctest --test-dir build/release --output-on-failure
```

如需同步编译可选 `omlx_m5_native` Python 扩展，附加 `-DOMLX_M5_BUILD_PYTHON=ON -DPython_EXECUTABLE=<path-to-python-with-nanobind>`。开发预设见 [`CMakePresets.json`](../../../CMakePresets.json)。

---

## 2. 权重检测、打包（`packer/`）与编码量化（`encoder/`）

### 2.1 双层兼容性检测器（`packer/m5_artifact.py inspect-source`）

在转换前运行 `< 5 ms` 仅读头部的检测器，直接确认模型能否打包运行：

```bash
python3 packer/m5_artifact.py inspect-source --source /path/to/model --json
```

检测器依次执行 Layer 1（拓扑与几何门控）与 Layer 2（逐张量量化规划及 VLM 非文本剥离），输出 `"eligible": true` 或精确 `blocker_code`。

### 2.2 打包重排已有模型（`packer/m5_artifact.py convert`）

一次性将 `oQ` Affine（`q3–q8`、`g64/g128`）、`MXFP4`（`E2M1 × UE8M0`）、`BF16`/`FP16`、`DFlash2` 与嵌入式 `MTP` 预重排为单副本 `.miv` v2 容器：

```bash
python3 packer/m5_artifact.py convert \
  --source <model_dir> \
  --output <model_dir>/model.miv \
  --source-repo <repo_id> \
  --nax-pretile
```

### 2.3 无损转码 `MXFP4` / `NVFP4` 或编码 `BF16` / `FP16` / `FP8`（`encoder/`）

- **`MXFP4` / `NVFP4` → `mivfp4_e2m1`（`4.50 bpw`，秒级无损/高保真直转）**：
  ```bash
  python3 packer/m5_artifact.py transcode-mivfp4 \
    --source <mxfp4_or_nvfp4_dir> \
    --output <output_dir>/model.miv \
    --source-repo <repo_id>
  ```
- **`BF16` / `FP16` / `FP8` → `mivfp4e`（`~4.7 bpw`，推荐）或 `mivfp4`（`4.50 bpw`）**：
  ```bash
  python3 encoder/m5_mivfp4_quantize.py \
    --source <bf16_fp16_or_fp8_dir> \
    --output-dir <output_dir> \
    --tier mivfp4e \
    --preset balanced
  ```
- **`oQ` 系列（`oQ3–oQ8` / `oQ4e`）**：严禁二次有损转 `mivfp4`（触发 `[oq_requant_forbidden]`），请直接用 `packer/m5_artifact.py convert --nax-pretile` 重排为原生 `oq_nax_lane_g64_v2`（实测 `161–167 TF`）。

> 旧路径 `miv/tools/m5_artifact.py` 与 `miv/tools/m5_mivfp4_quantize.py` 均保留薄兼容转发垫片。

---

## 3. 净室 Mac 发布包

```bash
python3 miv/tools/build_m5_release.py \
  --build-dir build/release \
  --version miv-v0.05 \
  --output-dir dist \
  --allow-no-python
```

生成 `dist/ninfer-metal-miv-v0.05-macos27-arm64.tar.gz`（含 `.sha256`、`provider.json`、`latest.json`）并对所有 Mach-O 二进制执行 `otool -L` 审计（仅链接 Apple 系统框架），解压后运行 `install.sh` 即可原子切换 `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/current -> versions/miv-v0.05/`。

---

## 4. 使用 `serve/` 独立运行（`ninfer-metal-serve`）

`ninfer-metal-serve` 直接链接 `libomlx_m5_core_runtime.a`，在同一端口提供 OpenAI HTTP/SSE 接口与根路径 `/` 离线网页控制台，并支持并行托管进程内 `miv` 与外部路径 B SPI v2 微内核。

### 一键启动

```bash
# 默认端口 8080（避开 oMLX 的 8000），自动加载共享配置 serve/config/ninfer-metal.toml
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# 省略目录时自动拾取 ./models 或 oMLX 目录下的首个 .miv 模型
./serve/scripts/start_ninfer_serve.sh

# 通过命令行覆盖任意预填 / KV / 投机 / LoRA 开关
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B \
  --port 8080 \
  --max-context 262144 \
  --kv-dtype affine4_g128 \
  --prefill-linear-mode auto \
  --prefill-attention-mode sage2 \
  --prefill-sparse-minference on \
  --prefill-ane-mode auto \
  --lora /path/to/adapter --lora-mode merge
```

### 多微内核并行托管（`--providers-dir` / `[[models]]`）

```bash
./build/release/serve/ninfer-metal-serve \
  --providers-dir "$HOME/Library/Application Support/oMLX/Providers" \
  --model-dir /path/to/Qwen3.8-27B \
  --model-dir /path/to/Llama-3.3-70B-Instruct \
  --memory-budget-gb 128
```

### HTTP 接口

| 接口 | 行为 |
|---|---|
| `GET /` | 内嵌离线 MIV 网页控制台 |
| `GET /health` | 就绪状态 JSON（`status`、`model`、`models[]`、`gpu_contended`、`memory_budget_bytes`、`version`） |
| `GET /metrics` | Prometheus 指标（总计 + 按 `model`/`provider`/`backend_mode` 明细与 UMA/缓存统计） |
| `GET /v1/models`、`GET /v1/models/:id` | OpenAI 模型目录（含 `max_model_len`、`provider_id`、`backend_mode`、LoRA 与预填遥测） |
| `POST /v1/chat/completions` | 同步 JSON 与流式 SSE、`<think>` 拆入 `reasoning_content`、Qwen XML/JSON `<tool_call>` 解析、`stop`、`usage` |
| `POST /v1/completions` | 原始文本补全（同步 JSON 与流式 SSE） |

---

## 5. 构建并运行独立桌面应用 `MIV.app`（`miv-app/`）

`miv-app/` 构建自包含的 SwiftUI macOS 应用，内嵌 `ninfer-metal-serve`、编译好的 `.metallib` 着色器、模型下载器、`oQ` 与 `MIVFP4`/`MIVFP4e` 量化工作台及 16 项沙箱准确率/上下文评测：

```bash
./miv-app/build-app.sh
open dist/MIV.app
```

在「服务设置」中选择模型库目录或外部 `ninfer-metal.toml` 即可启动随包核心，也可连接现有服务；在模型核心设置中点击 **「全速预填（GPU + ANE）」** 一键预设即可同时开启 `W4A8`（`auto`）+ `Sage2` + `MInference` + Dual-ANE `auto`。

---

## 6. 配合 `oMLX-extend` 共存运行（`omlx-extend/` + `omlx/`）

```bash
# 校验 Provider SPI v2 补丁与上游 jundot/omlx v0.8.4 对齐
./omlx-extend/scripts/apply_spi_patch.sh --omlx-dir ./omlx --check-only

# 三方合并同步上游 oMLX 版本
./omlx-extend/scripts/sync_omlx.sh

# 构建可拖拽安装的 oMLX-extend DMG
./omlx-extend/scripts/build_omlx_extend_dmg.sh
```

安装 `io.ninfer.metal/current/` 后，`oMLX-extend` 自动发现 **`miv 核心后端`**（`mseries_backendd`），已适配 `.miv` 模型按 O(1) 自动路由，未适配模型原样留在 Stock MLX，界面直接提供 4 档 `prefill_ane_mode`、`W4A8`/`Sage2`/`MInference`/`CacheBlend` 开关、`MIVFP4` 量化面板与一键 **「全速预填（GPU + ANE）」** 预设。

---

## 7. 共享配置（`serve/config/ninfer-metal.toml`）

独立 `ninfer-metal-serve` 与 `oMLX-extend` 共用 [`serve/config/ninfer-metal.toml`](../../../serve/config/ninfer-metal.toml)（`omlx-extend/config/` 通过相对软链复用，零重复维护）。自动查找优先级：

1. `$NINFER_METAL_CONFIG`
2. `./ninfer-metal.toml`
3. `~/.config/ninfer-metal/ninfer-metal.toml`
4. `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/current/config/ninfer-metal.toml`
5. `<exe_dir>/../config/ninfer-metal.toml`
6. `<repo_root>/serve/config/ninfer-metal.toml`

### 核心配置项

| 键名 | 配置节 | 取值 | 说明 |
|---|---|---|---|
| `host` / `port` / `api_key` | `[server]` | `"127.0.0.1"`、`8080`、`""` | 独立 HTTP/SSE 服务参数（AF_UNIX Sidecar 模式忽略） |
| `providers_dir` / `memory_budget_gb` | `[server]` | 路径数组，浮点（GiB） | 路径 B SPI v2 根目录与总 UMA 内存上限（默认物理内存 `81%`） |
| `max_concurrency` | `[engine]` | `1..8`（模板 `4`） | 多用户并发批槽位数（`B`/`C`） |
| `max_context` | `[engine]` | `1024..1048576`（模板 `262144`） | 上下文窗口长度（`L`，支持 `256K+`） |
| `kv_dtype` | `[engine]` | `"bf16"` \| `"affine4_g128"` | KV 缓存存储格式（`affine4_g128` 占 `0.5625 B/val`，`0-ULP` 校验） |
| `prefill_linear_mode` | `[engine]` | `"auto"` \| `"bf16"` \| `"w4a8"` | 预填线性层路线（`auto` 在 `mivfp4`/`mivfp4e` 自动启用 `W4A8`，`oQ`/`MXFP4` 默认保 `BF16`；解码恒保精确 `W4A16`） |
| `prefill_attention_mode` | `[engine]` | `"exact_nax"` \| `"sage2"` | 预填注意力（`sage2` = `INT8` QK + `FP16` PV） |
| `prefill_sparse_minference` | `[engine]` | `true` \| `false` | 在 `sage2` 之上启用垂直斜线动态块稀疏 |
| `prefill_cache_blend` | `[engine]` | `true` \| `false` | 非前缀 RAG KV 选区重算（`CacheBlend`） |
| `prefill_ane_mode` | `[engine]` | `"off"` \| `"auto"` \| `"compact_int8"` \| `"ultra_fp16_swiglu"` | Dual-ANE 2.0 协同（`auto` 在 Dense 启用 80 核波次对齐 + 异步 `gdn_z`、MoE 启用共享专家卸载，并带金丝雀防回退门控） |
| `rolling_prefix_cache` / `prefix_cache_gb` | `[engine]` | `bool`、`0..128` | 多轮滚动 UMA 前缀复用与 `<think>` 预解码锚点恢复 |
| `lora_adapter` / `lora_mode` | `[engine]` | 路径、`"merge"` \| `"bypass"` | 原生 PEFT / `mlx-lm` LoRA（`merge` 加载期融合，`bypass` 运行期 `BF16` 热切换） |
| `backend` / `draft_tokens` | `[speculative]` | `"auto"` \| `"none"` \| `"mtp"` \| `"dflash2"`、`0..7` | 投机解码后端（`auto` 优先 `dflash2`，次之 `mtp`，否则 `none`） |
| `sampling_contract` | `[engine]` | `"position_coupled_v1"` \| `"legacy_rejection_v1"` | GPU 零回读校验契约（默认 `position_coupled_v1`） |

完整注释模板：[`serve/config/ninfer-metal.toml.example`](../../../serve/config/ninfer-metal.toml.example)。

---

## 8. 底层 CLI、守护进程与 C++ 静态库（`miv/`）

1. **`m5rt_runner`** — 直接输入 Token ID 的命令行运行器（单流、`B=1..8` 批处理、`DFlash2`/`MTP`，输出 NDJSON）：
   ```bash
   ./build/release/miv/m5rt_runner \
     --artifact /path/to/model.miv \
     --config /path/to/config.json \
     --prompt 151644,8948,198,2610,525,264 \
     --max-context 8192 --max-new-tokens 128
   ```
2. **`mseries_backendd`** — AF_UNIX NDJSON RPC v2 Sidecar 守护进程（支持 `--describe`、`hello`、`load`、`submit`、`cancel`、`reload_lora`、`trim_cache`、`set_scheduler_hint`、`shutdown`）：
   ```bash
   ./build/release/miv/mseries_backendd --socket /tmp/ninfer-metal.sock --exit-on-disconnect
   ```
3. **`libomlx_m5_core_runtime.a`** — 通过 [`miv/include/omlx_m5/engine.h`](../../../miv/include/omlx_m5/engine.h) 直接嵌入 `omlx::m5::Engine`。
4. **`omlx_m5_native`** — 可选 Nanobind Python 绑定（`-DOMLX_M5_BUILD_PYTHON=ON`）。
