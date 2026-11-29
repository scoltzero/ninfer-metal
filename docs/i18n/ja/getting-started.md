[English](../../getting-started.md) | [简体中文](../zh-CN/getting-started.md) | [繁體中文](../zh-TW/getting-started.md) | **日本語** | [한국어](../ko/getting-started.md) | [Español](../es/getting-started.md) | [Français](../fr/getting-started.md) | [Deutsch](../de/getting-started.md)

# クイックスタートと設定

本ガイドでは、ゼロ MLX の `miv/` コアと単体 `serve/` サーバーのビルド、`packer/` によるウェイト検査・パッキング、`encoder/` による `mivfp4`/`mivfp4e` チェックポイントのエンコード、単体 macOS アプリ `MIV.app`（`miv-app/`）のビルド、`oMLX-extend` への **`miv Core Backend`** 統合、`serve/config/ninfer-metal.toml` のカスタマイズ、および低レベル CLI／デーモンバイナリの呼び出し方法を解説する。macOS 版 `oMLX` アプリを利用する場合は、5 ステップの画面付き手順をまとめた **[`oMLX-extend` ビジュアルガイド](omlx-extend-guide.md)** を参照。

---

## 動作要件

| モード | ハードウェア | OS & ツールチェーン |
|---|---|---|
| **実行時（ビルド済みバンドル / `MIV.app`）** | Apple M5 / M5 Pro / M5 Max / M5 Ultra（`MTLGPUFamilyApple10+`） | `macOS 27+`（`miv/` & `serve/` の実行時に Xcode・Python・MLX・Homebrew への依存なし） |
| **ソースからのビルド** | Apple Silicon（`arm64`） | `macOS 27+`、`Xcode 27+`（macOS 27 SDK）、`CMake 3.27+`、`Ninja`（`miv-app/` には追加で `uv`） |

---

## 1. `miv/` コア & `serve/` サーバーのビルド（MLX 非依存 / Python 非依存）

ルートの [`CMakeLists.txt`](../../../CMakeLists.txt) は、`miv/`（ランタイムライブラリ、事前コンパイル済み Metal 4 `.metallib` シェーダ、`mseries_backendd`、`m5rt_runner`、各種プローブ）と `serve/`（`/` にオフライン Web UI を内蔵した `ninfer-metal-serve`）をそれぞれのビルドサブディレクトリへクリーンにコンパイルする：

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer

cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOMLX_M5_BUILD_NAX_METALLIB=ON \
  -DOMLX_M5_BUILD_MLX_LEGACY_SMOKE=OFF \
  -DOMLX_M5_BUILD_PROBES=ON \
  -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release

# 単体サーバーとサイドカーデーモンの双方を確認
./build/release/serve/ninfer-metal-serve --version
./build/release/miv/mseries_backendd --version

# CTest 検証スイートを実行
ctest --test-dir build/release --output-on-failure
```

オプションの `omlx_m5_native` Python バインディングをビルドするには、`-DOMLX_M5_BUILD_PYTHON=ON -DPython_EXECUTABLE=<path-to-python-with-nanobind>` を指定する。開発用プリセットは [`CMakePresets.json`](../../../CMakePresets.json) に定義されている。

---

## 2. ウェイトの検査・パッキング（`packer/`）とエンコード（`encoder/`）

### 2.1 互換性判定器（`packer/m5_artifact.py inspect-source`）

チェックポイントを変換する前に、`< 5 ms` のヘッダ専用チェックを実行する：

```bash
python3 packer/m5_artifact.py inspect-source --source /path/to/model --json
```

判定器は Layer 1（グラフトポロジ & ジオメトリ検証）および Layer 2（テンソル単位量子化計画器 + 非テキスト VLM 除去）を実行し、`"eligible": true` または正確な `blocker_code` を返す。

### 2.2 既存チェックポイントのパッキング & プリタイリング（`packer/m5_artifact.py convert`）

`oQ` Affine（`q3–q8`、`g64/g128`）、`MXFP4`（`E2M1 × UE8M0`）、`BF16`/`FP16`、`DFlash2`、内蔵 `MTP` を単一常駐 `.miv` v2 コンテナへパックする（`--nax-pretile`）：

```bash
python3 packer/m5_artifact.py convert \
  --source <model_dir> \
  --output <model_dir>/model.miv \
  --source-repo <repo_id> \
  --nax-pretile
```

### 2.3 `MXFP4` / `NVFP4` のトランスコードまたは `BF16` / `FP16` / `FP8` の量子化（`encoder/`）

- **`MXFP4` / `NVFP4` → `mivfp4_e2m1`（`4.50 bpw`、高速ロスレス／高精度トランスコード）**:
  ```bash
  python3 packer/m5_artifact.py transcode-mivfp4 \
    --source <mxfp4_or_nvfp4_dir> \
    --output <output_dir>/model.miv \
    --source-repo <repo_id>
  ```
- **`BF16` / `FP16` / `FP8` → `mivfp4e`（`~4.7 bpw`、推奨）または `mivfp4`（`4.50 bpw`）**:
  ```bash
  python3 encoder/m5_mivfp4_quantize.py \
    --source <bf16_fp16_or_fp8_dir> \
    --output-dir <output_dir> \
    --tier mivfp4e \
    --preset balanced
  ```
- **`oQ` 系列（`oQ3–oQ8` / `oQ4e`）**: `mivfp4` への劣化を伴う二次変換は禁止されている（`[oq_requant_forbidden]`）。`packer/m5_artifact.py convert --nax-pretile` で直接パックし、`oq_nax_lane_g64_v2` 上で `161–167 TF` のネイティブ実行を行うこと。

> 互換性維持のための軽量フォワーディングシムが `miv/tools/m5_artifact.py` および `miv/tools/m5_mivfp4_quantize.py` に残されている。

---

## 3. クリーン Mac 向けリリースバンドル

```bash
python3 miv/tools/build_m5_release.py \
  --build-dir build/release \
  --version miv-v0.05 \
  --output-dir dist \
  --allow-no-python
```

`dist/ninfer-metal-miv-v0.05-macos27-arm64.tar.gz`（および `.sha256`、`provider.json`、`latest.json`）を生成し、すべての Mach-O バイナリに対して `otool -L` 監査を実施して Apple システムフレームワークのみへのリンクを保証した上で、以下へインストールする：

```text
~/Library/Application Support/oMLX/Providers/io.ninfer.metal/
├── current -> versions/miv-v0.05/     # ホットアップデート & ロールバック用アトミック symlink
└── versions/
    └── miv-v0.05/
        ├── provider.json
        ├── RELEASE-MANIFEST.json
        ├── bin/                       # ninfer-metal-serve, mseries_backendd, m5rt_runner, probes
        ├── config/ninfer-metal.toml   # そのまま使える M5+ 共有デフォルト設定
        ├── scripts/start_ninfer_serve.sh
        ├── metallib/                  # 事前コンパイル済み Metal 4 .metallib ファイル群
        ├── calibrations/              # SKU 分離済み JSON プロファイル（64-GPU, 80-GPU）
        └── tools/                     # m5_artifact.py, m5_mivfp4_quantize.py, silicon probes
```

---

## 4. `serve/` による単体起動（`ninfer-metal-serve`）

`ninfer-metal-serve` は `libomlx_m5_core_runtime.a` を直接リンクし、`/` の内蔵オフライン Web コンソールとともに OpenAI HTTP/SSE エンドポイントを提供する。インプロセス `miv` モデルと外部ルート B SPI v2 マイクロカーネルの両方を 1 つのポートでホストできる。

### ワンクリック起動

```bash
# デフォルトポート 8080（oMLX の 8000 と分離）、serve/config/ninfer-metal.toml を自動読み込み
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# ./models または oMLX の models フォルダ内にある最初の .miv モデルを自動選択
./serve/scripts/start_ninfer_serve.sh

# コマンドラインから Prefill・KV・投機実行・LoRA スイッチを任意に上書き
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

### マルチマイクロカーネル・ホスティング（`--providers-dir` / `[[models]]`）

```bash
./build/release/serve/ninfer-metal-serve \
  --providers-dir "$HOME/Library/Application Support/oMLX/Providers" \
  --model-dir /path/to/Qwen3.8-27B \
  --model-dir /path/to/Llama-3.3-70B-Instruct \
  --memory-budget-gb 128
```

### HTTP エンドポイント

| エンドポイント | 動作 |
|---|---|
| `GET /` | 内蔵オフライン MIV Web コンソール |
| `GET /health` | 稼働確認 JSON（`status`, `model`, `models[]`, `gpu_contended`, `memory_budget_bytes`, `version`） |
| `GET /metrics` | Prometheus メトリクス（全体集計 + `model`/`provider`/`backend_mode` 単位、UMA & キャッシュ統計） |
| `GET /v1/models`, `GET /v1/models/:id` | `max_model_len`、`provider_id`、`backend_mode`、LoRA & Prefill テレメトリ付き OpenAI モデルカタログ |
| `POST /v1/chat/completions` | 同期 JSON + SSE ストリーミング、`<think>` の `reasoning_content` 分離、Qwen XML & JSON `<tool_call>` 解析、`stop`、`usage` |
| `POST /v1/completions` | 生テキスト補完（同期 JSON & SSE ストリーミング） |

---

## 5. 単体 `MIV.app` のビルド & 起動（`miv-app/`）

`miv-app/` は、`ninfer-metal-serve`、コンパイル済み `.metallib` シェーダ、モデルダウンローダ、oQ + `MIVFP4`/`MIVFP4e` 量子化スタジオ、サンドボックス化された精度／コンテキストベンチマークを 1 つにまとめた自己完結型 macOS SwiftUI デスクトップアプリをビルドする：

```bash
./miv-app/build-app.sh
open dist/MIV.app
```

**Server Settings** でモデルディレクトリまたは共有 `ninfer-metal.toml` を選択して内蔵コアを起動するか、既存の `ninfer-metal-serve` インスタンスへ接続できる。モデル設定のワンクリック **Full Speed (GPU + ANE)** プリセットを使うと、`W4A8`（`auto`）+ `Sage2` + `MInference` + Dual-ANE `auto` が一括有効化される。

---

## 6. `oMLX-extend` との併用（`omlx-extend/` + `omlx/`）

```bash
# 固定版アップストリーム jundot/omlx v0.8.4 に対して Provider SPI v2 パッチを検証
./omlx-extend/scripts/apply_spi_patch.sh --omlx-dir ./omlx --check-only

# ベンダー済み ./omlx をアップストリームリリースと 3-way マージ同期
./omlx-extend/scripts/sync_omlx.sh

# ドラッグ＆ドロップでインストール可能な oMLX-extend macOS DMG をビルド
./omlx-extend/scripts/build_omlx_extend_dmg.sh
```

`io.ninfer.metal/current/` がインストールされると、`oMLX-extend` は **`miv Core Backend`**（`mseries_backendd`）を自動検出し、変換済み `.miv` モデルを O(1) で自動ルーティングし、未変換モデルは Stock MLX 上でそのまま保持する。さらに 4 段階の `prefill_ane_mode`、`W4A8`/`Sage2`/`MInference`/`CacheBlend`、`MIVFP4` 量子化タブ、およびワンクリック **Full Speed (GPU + ANE)** プリセットを提供する。

---

## 7. 共有設定ファイル（`serve/config/ninfer-metal.toml`）

単体 `ninfer-metal-serve` と `oMLX-extend` の双方が [`serve/config/ninfer-metal.toml`](../../../serve/config/ninfer-metal.toml) を共有する（重複排除のため `omlx-extend/config/ninfer-metal.toml` からシンボリックリンクされている）。自動検出の優先順位は以下の通り：

1. `$NINFER_METAL_CONFIG`
2. `./ninfer-metal.toml`
3. `~/.config/ninfer-metal/ninfer-metal.toml`
4. `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/current/config/ninfer-metal.toml`
5. `<exe_dir>/../config/ninfer-metal.toml`
6. `<repo_root>/serve/config/ninfer-metal.toml`

### 主な設定項目

| キー | セクション | 設定値 | 説明 |
|---|---|---|---|
| `host` / `port` / `api_key` | `[server]` | `"127.0.0.1"`, `8080`, `""` | 単体 HTTP/SSE サーバー設定（AF_UNIX サイドカーモードでは無視） |
| `providers_dir` / `memory_budget_gb` | `[server]` | パス（複数可）, 浮動小数（GiB） | ルート B SPI v2 プロバイダルートと総 UMA 上限（デフォルトは RAM の `81%`） |
| `max_concurrency` | `[engine]` | `1..8`（テンプレート `4`） | マルチユーザー同時バッチスロット数（`B`/`C`） |
| `max_context` | `[engine]` | `1024..1048576`（テンプレート `262144`） | コンテキストウィンドウ長（`L`、`256K+` 対応） |
| `kv_dtype` | `[engine]` | `"bf16"` \| `"affine4_g128"` | KV キャッシュ格納形式（`affine4_g128` = `0.5625 B/val`、`0-ULP` 検証済み） |
| `prefill_linear_mode` | `[engine]` | `"auto"` \| `"bf16"` \| `"w4a8"` | Prefill 線形層ルート（`auto` は `mivfp4`/`mivfp4e` で `W4A8`、`oQ`/`MXFP4` で `BF16` を選択；デコードは常に厳密 `W4A16`） |
| `prefill_attention_mode` | `[engine]` | `"exact_nax"` \| `"sage2"` | Prefill アテンション方式（`sage2` = `INT8` QK + `FP16` PV） |
| `prefill_sparse_minference` | `[engine]` | `true` \| `false` | `sage2` 上での動的 Vertical-Slash ブロックスパース性 |
| `prefill_cache_blend` | `[engine]` | `true` \| `false` | 非プレフィックス RAG 向け選択的 KV 再計算（`CacheBlend`） |
| `prefill_ane_mode` | `[engine]` | `"off"` \| `"auto"` \| `"compact_int8"` \| `"ultra_fp16_swiglu"` | Dual-ANE 2.0 協調実行（`auto` は Dense で 80 コアウェーブ調整 + 非同期 `gdn_z`、MoE で `shared_expert` オフロードをカナリアバイパス保護付きで有効化） |
| `rolling_prefix_cache` / `prefix_cache_gb` | `[engine]` | `bool`, `0..128` | マルチターン・ローリング UMA プレフィックス再利用 + `<think>` アンカー復元 |
| `lora_adapter` / `lora_mode` | `[engine]` | パス, `"merge"` \| `"bypass"` | ネイティブ PEFT / `mlx-lm` LoRA（`merge` = ロード時 UMA 融合、`bypass` = 実行時 `BF16` ホットスワップ） |
| `backend` / `draft_tokens` | `[speculative]` | `"auto"` \| `"none"` \| `"mtp"` \| `"dflash2"`, `0..7` | 投機デコードバックエンド（`auto` は `dflash2` → `mtp` → `none` の順に選択） |
| `sampling_contract` | `[engine]` | `"position_coupled_v1"` \| `"legacy_rejection_v1"` | GPU ゼロリードバック検証規約（デフォルトは `position_coupled_v1`） |

コメント付きの全項目リファレンスは [`serve/config/ninfer-metal.toml.example`](../../../serve/config/ninfer-metal.toml.example) を参照。

---

## 8. 低レベル CLI・デーモン & C++ ライブラリ（`miv/`）

1. **`m5rt_runner`** — 直接トークン ID 入力の CLI ランナー（シングルストリーム、`B=1..8` バッチ、`DFlash2`/`MTP`、NDJSON 出力）：
   ```bash
   ./build/release/miv/m5rt_runner \
     --artifact /path/to/model.miv \
     --config /path/to/config.json \
     --prompt 151644,8948,198,2610,525,264 \
     --max-context 8192 --max-new-tokens 128
   ```
2. **`mseries_backendd`** — AF_UNIX NDJSON RPC v2 サイドカーデーモン（`--describe`, `hello`, `load`, `submit`, `cancel`, `reload_lora`, `trim_cache`, `set_scheduler_hint`, `shutdown`）：
   ```bash
   ./build/release/miv/mseries_backendd --socket /tmp/ninfer-metal.sock --exit-on-disconnect
   ```
3. **`libomlx_m5_core_runtime.a`** — [`miv/include/omlx_m5/engine.h`](../../../miv/include/omlx_m5/engine.h) を通じて `omlx::m5::Engine` を直接組み込み可能。
4. **`omlx_m5_native`** — オプションの Nanobind Python モジュール（`-DOMLX_M5_BUILD_PYTHON=ON`）。
