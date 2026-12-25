<p align="center"><img src="../../assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>Apple M5 シリーズ向け純 Metal 4 / NAX 推論エンジン — モデルアーキテクチャごとに最適化。</strong>
</p>

<p align="center">
  <a href="https://github.com/scoltzero/ninfer-metal/stargazers"><img src="https://img.shields.io/github/stars/scoltzero/ninfer-metal?style=flat-square&logo=github" alt="GitHub Stars" /></a>
  <a href="https://github.com/scoltzero/ninfer-metal/releases"><img src="https://img.shields.io/github/downloads/scoltzero/ninfer-metal/total?style=flat-square" alt="GitHub Downloads" /></a>
  <a href="https://github.com/scoltzero/ninfer-metal/releases/tag/v0.2.4"><img src="https://img.shields.io/badge/release-v0.2.4-264742?style=flat-square" alt="Latest Release v0.2.4" /></a>
  <img src="https://img.shields.io/badge/platform-Apple%20M5%20Series%20%C2%B7%20macOS%2027%2B-18181b?style=flat-square" alt="Platform Apple M5 Series macOS 27+" />
  <img src="https://img.shields.io/badge/backend-Pure%20Metal%204%20%2F%20NAX%20%2B%20Dual--ANE-4b6268?style=flat-square" alt="Backend Pure Metal 4 / NAX + Dual-ANE" />
  <a href="../../../LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-52525b.svg?style=flat-square" alt="License GPL-3.0" /></a>
</p>

<div align="center">

[English](../../../README.md) | [简体中文](../zh-CN/README.md) | [繁體中文](../zh-TW/README.md) | **日本語** | [한국어](../ko/README.md) | [Español](../es/README.md) | [Français](../fr/README.md) | [Deutsch](../de/README.md)

</div>

---

**`ninfer-metal`**（コアコードネーム **`miv`**）は、**Apple10（`MTLGPUFamilyApple10+`、Apple M5 シリーズ以降、`macOS 27+`）専用**の Python 非依存・MLX 非依存なローカル LLM 推論エンジンであり、純粋な C++20、Objective-C++、および **Metal 4 / NAX** で記述されています。M4 以前の旧機種（Apple9 以下）は**リモートクライアントとしてのみ利用可能**（`MIV.app` の External モードや HTTP クライアントスクリプト経由）であり、推論エンジンは旧 GPU 上では起動直後に明確なエラーで終了します。異なるモデルを単一の汎用カーネルパスに押し込むのではなく、`miv` は独自開発の **`MIVFP4e`** 重みエンコーディングと計算アーキテクチャおよびジオメトリに特化した Metal 4 マイクロカーネルを組み合わせ、Apple Silicon のメモリ帯域幅および演算性能の物理的限界へと迫ります。

- **依存関係ゼロのベアメタル（`miv/`）**：Apple システムフレームワークのみにリンクされたネイティブ Mach-O バイナリおよび事前コンパイル済み Metal 4 `.metallib` シェーダ。実行時の Python、MLX、Xcode、Homebrew 依存は一切ありません。
- **アーキテクチャ＆ジオメトリ特化型マイクロカーネル**：アーキテクチャおよびジオメトリ単位で物理的に分離された Metal 4 NAX、Compute ICB、Dual-ANE カーネル（`SIMD QMV`、`0-ULP` Verify、`INT8×INT8 W4A8`、`GDN`、`QSA`、`4-Stream HC`、`PLE`）により、全 `.metallib` で `0 B` の AGX レジスタスピルを保証します。
- **独自 `MIVFP4e` フォーマット（`encoder/` + `packer/`）**：ハードウェア協調設計の 5 段階オフライン量子化（SpinQuant + AWQ + FWHT-64 + GPTQ + Simulated-A8 MACaQ）により、単一の `1.0×` 重みコピーからデコード、投機検証、Prefill のすべてを駆動します。
- **組み込み Rust SMG ゲートウェイ（`serve/`）**：Shepherd Model Gateway（`smg`）を搭載した本番用 OpenAI & Anthropic HTTP/SSE サーバー。9 種類の Harness（Claude Code、Codex など）との互換性と、統合 L3 正規化ツールターン `PostDecode` キャッシュを備えます。
- **超長文コンテキスト＆階層化 UMA メモリ**：`affine4_g128` KV、ローリングプレフィックスキャッシュ、オンデマンド SSD `mmap` PLE オフロード、および最大 `1M` トークンまで対応する `ActKV-Lite + KVMem + Dynamic YaRN` 2 層 UMA/NVMe コンテキスト拡張をサポートします。
- **単体 macOS デスクトップアプリ（`miv-app/`）**：`ninfer-metal-serve`、オフライン Web UI、ワンクリック `MIVFP4e` 量子化スタジオ、`256K/512K/1M` KV プリセット、およびクライアント Harness 設定ジェネレータを同梱したネイティブ SwiftUI 製 **`MIV.app`**。

| ディレクトリ | 成果物 | 役割 |
|---|---|---|
| [`miv/`](../../../miv/) | **MIV コア** | 純 C++20 / ObjC++ / Metal 4 NAX & Dual-ANE ランタイム（`libomlx_m5_core_runtime.a`）、`.metallib` マイクロカーネル、`mseries_backendd`、`m5rt_runner` |
| [`serve/`](../../../serve/) | **単体サーバー** | 組み込み Rust `smg` ゲートウェイ搭載の `ninfer-metal-serve`、9-Harness 互換性、L3 ツールターンキャッシュ、`/metrics`、`start_ninfer_serve.sh` *（旧 `cpp-httplib` は未リンクのまま `serve/legacy/` にアーカイブ）* |
| [`encoder/`](../../../encoder/) | **MIVFP4 / MIVFP4e / MIVT2.5e エンコーダ** | 5 段階オフライン量子化器 & `MXFP4`/`NVFP4` トランスコーダ（`m5_mivfp4_quantize.py`）＆ `DeepSeek-V4.1-Flash-1214` ローカル Trellis エンコーダ（`m5_mivt_quantize.py`） |
| [`packer/`](../../../packer/) | **パッカー & 判定器** | `< 5 ms` 二層互換性判定器（`inspect-source`）& 単一コピー `.miv` v2/v2.1 NAX プリタイラ（`m5_artifact.py`） |
| [`miv-app/`](../../../miv-app/) | **MIV デスクトップアプリ** | macOS 向け単体 SwiftUI 製 **`MIV.app`** |

---

## クイックスタート

### 1. `MIV.app` の起動（最速）

```bash
./miv-app/build-app.sh
open dist/MIV.app
```

### 2. ソースからコアとサーバーをビルド（Python 非依存 / MLX 非依存）

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release -DOMLX_M5_BUILD_NAX_METALLIB=ON -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release
```

### 3. `MIVFP4e` へ量子化してサービングを開始

```bash
# BF16 / FP16 / FP8 を MIVFP4e に量子化（ドラフトとペアリングする場合は --dflash2-dir /path/to/raw-dflash2 --dflash2-quant mivfp4 を追加）
python3 encoder/m5_mivfp4_quantize.py --source /path/to/bf16-or-fp8 --output-dir /path/to/model-mivfp4e --tier mivfp4e

# 単体 OpenAI / Anthropic サーバーを起動（デフォルトポート 8080、serve/config/ninfer-metal.toml を自動読み込み）
./serve/scripts/start_ninfer_serve.sh /path/to/model-mivfp4e
```

> **詳細なセットアップと高度な設定**：
> - **[クイックスタートと設定ガイド](../../getting-started.md)** — 全ビルドフラグ、`packer/` 互換性チェックとフォーマットルーティング、**`512K / 1M` `Dynamic YaRN + ActKV-Lite + KVMem` スイッチ**、`ninfer-metal.toml` リファレンス、Path B `--providers-dir`、クリーン Mac 向けリリースパッケージング。
> - **[DFlash2 コンパニオンと SpinQuant $R_1$ ペアリング規則](../../getting-started.md#24-dflash2-companion-quantization--spinquant-r_1-pairing-rule)** — BF16/Q8/MIVFP4 ドラフトの厳密な $R_1$ ペアリング手順、SHA-256 検証、Heretic 互換性、Qwen4 DFlash2 に関する注記。

---

## 対応モデル

`ninfer-metal` は、独自の **`MIVFP4e`** / **`MIVT2.5e`** フォーマット（`27B–180B` 向け単一コピー `4.5–4.7 bpw` 混合 Gauss-FP4 + 選択的 Q8 保護 + `FWHT-64` + NAX プリタイリング、256 GiB M5 Ultra 上の `763B` 向け `~2.55 bpw` 混合 2.5/3-bit Trellis 量子化）において、以下 5 つのフラッグシップモデルに対する徹底したシリコン最適化に注力しています。

| モデル | アーキテクチャ & ジオメトリ | 推奨フォーマット | モデル入手方法 | 備考 & 推奨並列数 |
|---|---|---|---|---|
| **Qwen3.8-27B** | 3:1 GDN + GQA Dense（`27B`, 64L = 48 GDN + 16 GQA, `H=5120`） | **`MIVFP4e`**<br>*（任意で `DFlash2-MIVFP4` または内蔵 `MTP`）* | • **公式 HF ミラー**：[`scoltzero/Qwen3.8-27B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e) *（+ [`DFlash2-MIVFP4`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4)）*<br>• **ローカルエンコード**：[`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) から `encoder/` でワンクリック量子化（+ ドラフトは [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)） | **推奨並列数：`B = 1–4`** *（256 GiB M5 Ultra；96 GiB では `B = 1–2`）*。ロスレス VLM ビジョンタワーを含む `15.24 GiB` アーティファクト（テキストモード時のオーバーヘッド `0 B`）；`512K / 1M` `Dynamic YaRN` + `ActKV-Lite` / `KVMem` 検証済み。エンコード元：ベース [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) & DFlash2 BF16 [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)。 |
| **Muse-Glimmer-1.5-30B** | 3:1 SWA-2048 + Global NoPE Dense（`30.5B`, 52L = 39 SWA + 13 Global, `H=6656, hd=128, GQA=16`, Sandwich CenteredRMSNorm, ATEM） | **`MIVFP4e`**<br>*（推奨 `DFlash2-MIVFP4`、ネイティブ `block_size=16`）* | • **公式 HF ミラー**：[`scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e`](https://huggingface.co/scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e) *（+ [`DFlash2-MIVFP4`](https://huggingface.co/scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-MIVFP4)）*<br>• **ローカルエンコード**：[`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) から `encoder/` で量子化（+ 公式ドラフト [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)） | **推奨並列数：`B = 1–4`（最大 `B = 8`）** *（256 GiB M5 Ultra；96 GiB では `B = 1–2`）*。ロスレス VLM タワー含む `18.99 GiB`（`4.75 bpw` / テキスト幹線 `4.56 bpw`、`30.47 dB` SQNR；テキスト専用 `15.40 GiB`）。ネイティブ `1M`（Passkey `32K–128K 9/9`、`256K 3/3`）、公式ハイブリッド KV（`39L SWA BF16 + 13L Global Affine4_g128`）、ネイティブ `b=16` Tree16 + `M=16` `B=4 × 4-node` マイクロツリー（`Prefill 32K 2,501 tok/s`、`W3 459.9 ms p50`、`Conc B=4 8K 267.5–319.3 agg tok/s`）。`reasoning_effort`（`low`/`medium`/`high`/`xhigh`）のみ対応（Anthropic `thinking={"type":"disabled"}` 非推奨）。 |
| **Qwen3.8-Flash-Next** | GDN + QSA + 4-Stream HC + N-gram PLE MoE（`180B-A6.04B`, 48L = 36 GDN + 12 QSA, `512×10`, `H=2560, R=320`） | **`MIVFP4e`（`P3v2` 3 ファイル構成）**<br>*（推奨 `incoai` `DFlash2-Q8` / `MIVFP4`、またはコンパニオン `mtp.miv`）* | • **公式 HF ミラー**：*未公開（近日公開予定）*<br>• **ローカルエンコード（`P3v2`）**：BF16 → 3 ファイル分離構成 **`P3v2`**（`model.miv` `66.85 GiB` + `mtp.miv` `1.38 GiB` + `engram.miv` `q6` `41.72 GiB`）を `encoder/m5_mivfp4_quantize.py` でコンパイル（`--tier mivfp4e --closed-loop --expert-closed-loop --target-bpw 4.5066 --hc-snr-fallback-db 18.5 --mtp-output-mode separate --ple-output-mode separate --ple-layout row_interleaved --ple-format q6 --resume`）<br>• **単体 `q6`/`q4` Engram エクスポート**：180B トランクを再エンコードせずに `--engram-only --ple-layout row_interleaved --ple-format {q6\|q4} --engram-output <path>` で BF16 から直接 `q6`（`41.72 GiB`）またはコンパクト `q4`（`29.80 GiB`）行インターリーブ `engram*.miv` をエクスポート | **推奨並列数：`B = 1–2`** *（256 GiB M5 Ultra；`B = 2` は専用の `MAX_ROWS=8` Verify と 2 スロット packed PLE ステージングを備える）*。分離された `q6`（`41.72 GiB`）または `q4`（`29.80 GiB`）行インターリーブ PLE（`--engram-artifact` / `MIV.app` セレクタ）は、速度低下ゼロの SSD `mmap` オフロードに対応（`--ple-residency mmap` または `MIV.app` **SSD Offload** により GPU PLE `0 B` で `41.8 / 29.9 GiB` UMA を節約）；`DFlash2` 使用時はコンパニオン `mtp.miv` を自動スキップ（`-15.72 GiB` ディスク/UMA 分離）。 |
| **Qwen4-35B-A3B** | GDN + QSA + 4-Stream HC + N-gram PLE MoE（`35B-A3B`, 40L = 30 GDN + 10 QSA, `256×8`, `H=2048, R=256`） | **`MIVFP4e`（3 ファイル構成）**<br>*（ワークロード別選択：`B=1` Thinking は `Q8-v2`、コード / 非思考 / `T=0` / `B≥2` 並列は `Q8-v1`；または `mtp.miv`）* | • **公式 HF ミラー***（推奨：**`Q8 v1 / v2`** をダウンロード）*：<br>  - ベース：[`scoltzero/Qwen4-35B-A3B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e)<br>  - **`v1 Q8`**（`incoai` 由来）：[`DFlash2-Q8-v1`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1) · BF16 原本：[`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)<br>  - **`v2 Q8`**（`ThinkDistill`）：[`DFlash2-Q8-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2) · BF16 母本：[`DFlash2-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2)<br>  - 上流元（`incoai` ベース）：[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)<br>• **ローカル量子化**：[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) から `encoder/` で変換；`q6`/`q4` Engram は `--engram-only --ple-layout row_interleaved --ple-format {q6\|q4}` で個別出力 | **推奨並列数：`B = 1–4`（最大 `B = 8`）** *（256 GiB M5 Ultra）*。Stage 6D 動的 KV Slab（単一 `41.1–47.2 GiB` / `B=4` `52.04 GiB`）；`--ple-residency mmap` で `16.8 / 12.0 GiB` UMA 解放。**`v1 / v2` の使い分け**：**`v2`** は Thinking（`W2_SEEDED AL +4.4%`）；**`v1`** はコード / 非思考 / `T=0` / `B≥2` 並列（`W1 AL +4.8%`、`W4 AL +37.3%`、`Conc B=4 +4.7%`）；`W3` は同等。 |
| **Qwen4-35B-A3B**<br>*（`heretic-mlx` Trial 33・検閲解除版）* | GDN + QSA + 4-Stream HC + N-gram PLE MoE（`35B-A3B`, 40L = 30 GDN + 10 QSA, `256×8`, `H=2048, R=256`）· `heretic-mlx` ARA（`L19–28`、拒否率 `85→7/100`、KL `0.0526`） | **`MIVFP4e`（3 ファイル構成）**<br>*（同一 `DFlash2-Q8-v1 / v2` または `mtp.miv`）* | • **公式 HF ミラー**：[`scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33) *（3 ファイル `model.miv` + `mtp.miv` + `engram.miv` `q6` / `engram_q4.miv` `q4` + `reproduce/` ARA 差分）*<br>• **互換ドラフト**：[`DFlash2-Q8-v1`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1) / [`DFlash2-Q8-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2) *（SpinQuant $R_1$ 基底共有）*<br>• **エクスポートツール**：[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx) *（`Qwen4-35B-A3B-MIVFP4e` から ARA インプレース出力）* | **推奨並列数：`B = 1–4`（最大 `B = 8`）** *（256 GiB M5 Ultra）*。`Qwen4-35B-A3B-MIVFP4e` の **`heretic-mlx` 検閲解除派生**（`selected_trial=33`、`Refusals 85/100 → 7/100`、`KL = 0.0526`）。3 ファイル分離構成（`4.71 bpw`、`q6`/`q4` Engram + SSD `mmap` オフロード）、ロスレス VLM タワー、`DFlash2-Q8 v1/v2` 互換性を完全維持。 |
| **DeepSeek-V4.1-Flash-1214** | MLA/CSA2 + 4-Stream Sinkhorn HC + 16M 語彙 Engram MoE（`763B`, 40L, `384×6 + 1 shared`, `H=5120, win=128, topk=512`、ネイティブ `1M`、内蔵 3L `DSpark` MTP） | **`MIVT2.5e`（3 ファイル構成・256 GiB 枠）**<br>*（内蔵 3L `DSpark` MTP `mtp.miv` + SSD オフロード `engram.miv` `fp8`/`q6`）* | • **公式 HF ミラー**：*ローカルエンコード専用（事前量子化 HF ミラーなし — `encoder/` または `MIV.app` 量子化スタジオでビルド）*<br>• **ローカルエンコード（`MIVT2.5e`）**：公式 [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) を `encoder/m5_mivt_quantize.py --source <dir> --output-dir <out> --tier A --engram-format fp8 --resume --metal-dir <encoder-tools>` で変換 *（事前に `sh encoder/metal/build.sh <encoder-tools>` で Metal Trellis ツールを構築；`--engram-format q6` で SSD 約 40 GB 節約）* | **推奨並列数：`B = 1–4`** *（256 GiB M5 Ultra、`iogpu.wired_limit_mb=256000` 必須；512 GiB 機では `MIVFP4e` 枠あり）*。Tier-A 3 ファイル分離（`model.miv` `198.94 GB` + `mtp.miv` `5.57 GB` = `204.51 GB` 常駐 + `engram.miv` `202.76 GB` FP8 0-ULP / `~162 GB` Q6 SSD オフロード、`0 B` GPU Engram）。ネイティブ `FP4` CSA2 KV、CED Prefill（`32K 3,556 / 128K 3,669 / 256K 3,524 tok/s`）、`B=1 AR 65–68 / MTP 98–155 tok/s`、バッチ `DSpark` MTP（`B=2 131–146 / B=4 154–173 tok/s`）、`Passkey 32K–256K 4/4`、`W3 11/11`。 |

<details>
<summary><strong>その他の対応モデル（Other Supported Models）</strong>（汎用マイクロカーネルパス — Qwen3.6 / Qwen3.5 / Qwen3 / Llama 3 / Mistral &amp; コミュニティ製 oQ4e / MXFP4 / NVFP4）</summary>

<br />

`python3 packer/m5_artifact.py inspect-source --source <dir> --json` を通過するあらゆるモデルは、ハードコードされたモデル名ホワイトリストなしで `miv/` 上でネイティブに動作します。以下のチェックポイントは汎用パス経由で動作します（フラッグシップ専用の徹底チューニングは未適用）：

| モデル / ファミリー | アーキテクチャ & フォーマット | 入手 / サポート方法 | 検証ノート |
|---|---|---|---|
| **[`scoltzero/Qwen3.6-35B-A3B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.6-35B-A3B-MIVFP4e)** | 3:1 GDN + GQA ハイブリッド MoE（`256×8`）· `MIVFP4e`（`19.51 GiB`、ロスレス VLM タワー） | 公式 HF ミラーまたは [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) から `encoder/` で生成 | M5 Ultra 検証済み（`1,086` ペイロードオブジェクト、Native MTP `208.9 tok/s`）；KVMem/YaRN は別途スイープ未実施 |
| **[`OsaurusAI/Qwen3.6-35B-A3B-mxfp4`](https://huggingface.co/OsaurusAI/Qwen3.6-35B-A3B-mxfp4)** · **[`Jundot/Qwen3.6-35B-A3B-oQ4e-mtp`](https://huggingface.co/Jundot/Qwen3.6-35B-A3B-oQ4e-mtp)** | 3:1 GDN + GQA ハイブリッド MoE（`256×8`）· `MXFP4` / `oQ4e` | `packer/m5_artifact.py convert --nax-pretile` | M5 Ultra 検証済み（MXFP4 で B=1 `216.4 tok/s`、B=8 AR `846.3 tok/s`） |
| **[`Qwen/Qwen3.6-27B`](https://huggingface.co/Qwen/Qwen3.6-27B)** | 3:1 GDN + GQA Dense（`27B`）· `BF16` → `MIVFP4e` | `encoder/` または `packer/` | 過去の B0–B3 密ハイブリッド検証 |
| **[`mlx-community/Qwen3.5-0.8B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-0.8B-MLX-4bit)** · **[`Qwen3.5-4B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit)** | 3:1 GDN + GQA Dense · `oQ` 4-bit アフィン（`g64`） | `packer/m5_artifact.py convert --nax-pretile` | *過去の検証記録（Apple10+ 限定前）：*`0.8B` を 16 GiB M4 上で検証済み（`524K` `4.0×` Dynamic YaRN + `kvmem_actkv`、`78.8×` プール分離、`48.9×` NVMe TTFT、`3/3` NIAH）。現行エンジンは Apple10（M5+）専用 |
| **Qwen3 / Qwen2.5, Llama 3 / 3.1 / 3.2 / 3.3, Mistral / Mixtral** | 汎用 Pure-Attention GQA + SwiGLU（Dense & MoE `2..256` エキスパート、`head_dim` `64/128/256`） | `encoder/`（`BF16/FP16/FP8 → MIVFP4e`）または `packer/`（`oQ3–q8`、`MXFP4`、`BF16/FP16`） | 汎用 Path A メインライン基盤（`PureFullAttentionAdapter` GPU 検証済み） |
| **フラッグシップモデルのコミュニティ `oQ4e` / `MXFP4` / `NVFP4`** | 例：`Jundot/Qwen3.8-27B-oQ4e-mtp`、`mlx-community/Qwen3.8-27B-mxfp4`、`RedHatAI/Qwen3.8-27B-MXFP4`、`nvidia/Qwen3.8-27B-NVFP4` | `oQ`：直接 `packer/ convert`（`[oq_requant_forbidden]`）；`MXFP4/NVFP4`：高速ロスレス/高忠実度 `packer/ transcode-mivfp4` | 全モデル M5 Ultra 上で `1K–256K` prefill、`B=1/4` `0-ULP` AR/MTP/DFlash2 検証済み |

</details>

---

## パフォーマンス概要

> **インタラクティブベンチマークダッシュボード**：単体・ゼロ依存の **[インタラクティブベンチマークダッシュボード](../../benchmarks/dashboard.html)**（EN / 中文、ライト / ダークモード対応、または [HTMLPreview によるオンラインプレビュー](https://htmlpreview.github.io/?https://github.com/scoltzero/ninfer-metal/blob/main/docs/benchmarks/dashboard.html)）をご覧ください。同一の **Apple M5 Ultra（80-GPU · 256 GiB）** における 3 エンジン × 3 モデル × 4 ワークロードのオリジナル重み実測結果を収録しています*（過去の `v0.1.0` 6 本柱実測結果もダッシュボードのアーカイブビューに保存されています）*。

### 1. 3 エンジン比較プロトコル

すべてのフラッグシップモデルは、同一の物理 **Apple M5 Ultra（80-GPU / 256 GiB）** 上で **3 つの最新バージョンエンジン** にわたり同一条件でベンチマークされています：
1. **`oMLX`（`oQ4e`）** — 最新版 [`jundot/omlx`](https://github.com/jundot/omlx) で `oQ4e` を実行。
2. **`Splash`（`MLX` · `GGUF` Prefill `+8%` 推定値）** — 最新版 [`incoai/splash`](https://github.com/incoai/splash) で MLX 重み（`27B` は `MXFP4`、`Flash-Next` は `oQ4e`、**`Qwen4-35B-A3B` は Splash 1.8.2 ロスレス `INT8KV` 上の `MLX 4-bit affine g64` `mlx-community/Qwen4-35B-A3B-4bit`**）を実測し、Splash 1.7.7 に GGUF `+8%` 参考値を併記。
3. **`ninfer-metal (miv)`（`MIVFP4e`）** — 組み込み SMG Rust ゲートウェイと各モデルのデフォルト投機バックエンド（`DFlash2` / `MTP`）を備えた最新 `main`。

### 2. 主要比較マトリクス *（Apple M5 Ultra 実測 · オリジナル重み）*

| モデル | エンジン & フォーマット | Prefill `4K / 32K / 70K / 256K` (tok/s) | コーディング & 数学 (tok/s) | 思考チェーン `temp=0.6`（`<think>` / 本文 tok/s） | Claude Code ツール呼出 + 思考（ターン TTFT · L2/L3 ヒット · 壁時計時間） | `temp=0` 非思考ベースライン（AR / Spec tok/s） | ピーク UMA & 推奨並列デコード |
|---|---|---|---|---|---|---|---|
| **Qwen3.8-27B** *（512K 検証済み · 1M YaRN）* | `oMLX (oQ4e)` | `2,606 / 2,373 / 1,952 / 1,042` | `169.1` | `97.2 / 120.8` *(総合 101.8 · 202.9ms ギャップ)* | `695.8ms · 90.9% · 40.2s (11/11)` | `43.2 / 123.3` | `86.58 GiB · 55.5 (37.2/s)` |
| | `Splash (MXFP4 + DF2)` | `2,145 / 1,967 / 1,702 / 1,006` | `238.8` | `145.2 / `**`194.8`** *(総合 160.1 · 48.8ms ギャップ)* | `560.5ms · 90.9% · 38.9s (11/11)` | `— / 291.4†` | `98.23 GiB · 56.8 (73.0/s)` |
| | **`miv (MIVFP4e + DF2)`** | **`2,868 / 2,907 / 2,839 / 2,600`** *(512K: 2,575)* | **`255.6`** | **`156.7`** / `192.9` (**`171.0` 総合** · **`42.6ms` ギャップ**) | **`462.8ms` · 90.9% · `38.5s` (11/11)** | **`60.0`** / `202.3†` | **`66.31 GiB` · `292.5` (`78.8/s`)** |
| **Qwen3.8-Flash-Next** | `oMLX (oQ4e)` | `5,861 / `**`6,360`**` / `**`6,209`**` / 5,668` | `165.8` | `137.1 / 151.9` *(総合 144.0 · 349.9ms ギャップ)* | `356.4ms · 90.9% · 26.9s (11/11)` | `105.4 / 150.6` | `141.97 GiB · 79.4 (32.8/s)` |
| | `Splash (oQ4e + DF2)` | `5,417 / 4,794 / 4,567 / 4,222` | **`252.8`** | `150.1 / 182.3` *(総合 161.7 · **`36.3ms`** ギャップ)* | **`261.4ms` · 90.9%** · `26.5s (11/11)` | `— / `**`181.9`** | **`135.85 GiB`** · `112.9 (69.3/s)` |
| | **`miv (MIVFP4e + DF2)`** | **`6,102`**` / 6,236 / 6,068 / `**`5,740`** | `245.5` | **`160.6 / 192.4` (`171.2` 総合** · `38.2ms` ギャップ) | `277.9ms · 90.9% · `**`22.3s`**` (11/11)` | **`125.7`** / `174.6` | `141.63 GiB · `**`272.2` (`70.7/s`)** |
| **Qwen4-35B-A3B** | `oMLX (oQ4e)` | `10,871 / 11,250 / 10,886 / 9,624` | `231.1` | `202.1 / 207.1` *(総合 204.0 · 361.3ms ギャップ)* | `214.4ms · 90.9% · 19.8s (10/11)` | `181.8 / 222.3` | `69.97 GiB · 92.6 (41.9/s)` |
| | `Splash 1.8.2 (af4g64 + DF2, INT8KV)` | `10,261 / 9,506 / — / 8,142` | `403.9` | `298.3 / 299.0` *(総合 294.2 · 22.0ms ギャップ)* | `161.7ms · 90.9% · 19.0s (8/11)` | `— / 356.2` | `49.96 GiB · 218.0 (128.9/s)` |
| | **`miv (MIVFP4e + DF2-Q8 v1/v2)`** | **`12,251 / 11,527 / 10,903 / 10,151`** | **`418.4` (`v1`)** | **`289.5 / 292.7` (`291.8` 総合 · `14.8ms` ギャップ, `v2`)** | **`169.6ms` · `90.9%` · `11.4s` (`11/11`, `v2`)** | **`204.4 / 587.5` (`v1`)** | **`52.04 GiB` · `572.6` (`149.5/s`, `v1`)** |

> `†` **W4 自由継続タスクの二峰性注記（`Qwen3.8-27B`）**：`bench_3way_showcase.py` のランダム `uuid4` プレフィックス付き 4 サンプル W4 プロンプトでは、逐語コピー（`~374–409 tok/s`）と新規生成（`~180–215 tok/s`）に分岐します（`miv` Stage 9 WI9.6 はコピー 1 / 新規 3 = `202.3 tok/s`、Splash はコピー 2 / 新規 2 = `291.4 tok/s`）。分岐しない制御下 `W4_SPLIT` プロンプトでは、オリジナル `Qwen3.8-27B` `miv` は 16K 新規で **`215.7 tok/s`**（Splash の `215.1` を上回る）、4K 新規で **`233.7 tok/s`**、コピーで **`351.4–385.3 tok/s`** を達成します（`Qwen3.8-27B` コールド Prefill は `W4A8 + Sage2 + MInference` を使用して 512K で `2,575 tok/s` に到達；`Qwen4-35B-A3B` Stage 9C は自動常駐 PLE 付きのロスレス `ExactNax + u4_nax4sg` + `qwen4_up_mix_a8` + `DFlash2-Q8 v1/v2` を実行）。

> **ピーク UMA & PLE 常駐モードに関する注記（`Qwen3.8-Flash-Next` & `Qwen4-35B-A3B`）**：3 つのエンジン（`miv`、`oMLX`、`Splash`）はすべて **PLE / Engram 全表メモリ常駐（`resident`）モード**（SSD オフロード無効）にて、同一の XNU `proc_pid_rusage`（`ri_phys_footprint`）プロセスツリー計測により測定されています：
> - **動的 KV Slab（`Qwen4-35B-A3B`）vs 事前確保（`Flash-Next`）**：`Qwen4-35B-A3B` は Stage 6D 動的 KV Slab と遅延スロット確保により、PLE 常駐でも単一ストリーム UMA **`41.1–47.2 GiB`**、`B=4` ピーク **`52.04 GiB`** を維持（`oMLX` の `69.97 GiB` および `Splash 1.8.2 INT8KV` の `49.96 GiB`（`ex 56.38 GiB`） の双方を下回る）。`Qwen3.8-Flash-Next` は起動時に固定 KV ページプールを事前確保するため短文コンテキスト（`≤512`）では高くなりますが（`122.43` vs `101.87 / 102.87 GiB`）、`256K` までの増加幅は `+12.6 GiB`（`oMLX` は `+39.1 GiB`）に抑えられます。
> - **オンデマンド SSD オフロードと `P3v2` `q6` について**：表中の `Qwen3.8-Flash-Next` の `miv` `141.63 GiB` は Stage 5c `MIVFP4e-P3`（`29.80 GiB` の `q4` 常駐 PLE）での実測値です。最新の 3 ファイル構成 `P3v2` のデフォルト `q6` Engram（`41.72 GiB`）を常駐させた場合はピークが約 `+12 GiB` 高くなりますが、実運用で `--ple-residency mmap`（**SSD Offload**）を有効化すると GPU PLE 常駐は `0 B` となり、ウォームデコード速度をほぼ落とさずに `Flash-Next` で約 `~29.9 / 41.8 GiB`（`mmap` スポット計測ピーク約 `~91.8 GiB`）、`Qwen4-35B-A3B` で約 `~12.0 / 16.8 GiB` の UMA を削減できます。

### 3. `Qwen4-35B-A3B`：ロスレス `miv` Stage 9C vs `Splash 1.8.2`（ロスレス KV / 非可逆フルスピード）

> **seeded AL によるワークロード別選択（100% ロスレス `Passkey 9/9`）**：**Thinking ON (`B=1`) は `v2` (`ThinkDistill-Q8`)**、**Thinking OFF (`W1/W4`) と `B≥2` 並列は `v1` (`incoai-Q8`)**。注：`2× Cold T=0` SHA-256 完全一致は**同一ドラフト内**の保証です（ドラフト間は検証幅の違いで BF16 タイブレークにより分岐し得ます）。

| 項目 | MIV · `v1` (`incoai-Q8`) | MIV · `v2` (`ThinkDistill-Q8`) | Splash 1.8.2 ロスレス KV<br>(`af4g64 + INT8KV`) | Splash 1.8.2 フルスピード非可逆<br>(`nvfp4 + ResPLE + A8`) | 結論 |
| --- | --- | --- | --- | --- | --- |
| 精度 / Passkey | `Passkey 9/9` (`KL==0`；同一ドラフト `2×T=0` 一致) | `Passkey 9/9` (`KL==0`；同一ドラフト `2×T=0` 一致) | `Passkey 9/9` | `Passkey 8/9` | 100% ロスレス（ドラフト間 SHA は分岐可） |
| **`W1_SEEDED AL`（主指標）** | **`4.5823`（`+4.8%`、推奨）** | `4.3718` | `—` | `—` | **`v1` 優位（`+4.8% AL`）** |
| `W1` コード＆数学 (tok/s) | `418.4` (ABAB) / `441.3` (seeded) | `428.4` (`med 442.5`) | `403.9` (`767.3ms`) | `427.0` (`679.9ms`) | 共にロスレス Splash 超過；AL で `v1` |
| **`W2_SEEDED AL`（主指標）** | `2.9008` | **`3.0274`（`+4.4%`、推奨）** | `—` | `—` | **`v2` 優位（`+4.4% AL`）** |
| `W2` Thinking / `w2_extra` | `ovr 297.4 / ex 281.7` | `ovr 285.7–297.9 / ex 290.9 (th 288.3)` | `th 298.3 / ex 288.1` | `th 288.9 / ex 325.6` | `v2` はロスレス Splash と同等 |
| `W3` Claude Code ツール | `11.30 s` (`11/11`) | `11.35 s` (`11/11`, `p50 169.6ms`) | `19.0 s` (`8/11`) | `15.8 s` (`10/11`) | 同等；`1.39×–1.67×` 高速、唯一 `11/11` |
| **`W4 (T=0) AL`（主指標）** | **`6.1021`（`+37.3%`、推奨）** | `4.4435` | `—` | `—` | **`v1` 優位（3 巡無ノイズ `+37.3%`）** |
| `W4` `T=0` 決定論 / コピー | **`587.5 tok/s`**（3 巡中央値） | `466.6 tok/s`（3 巡中央値） | `356.2` (`16K 792`) | `307.4` (`16K 754`) | `v1` が Splash 比 `+65% ~ +91%` |
| **`Conc B=4` 合計 & AL** | **`572.6 tok/s`（`AL 2.6357`, `+4.7%`、推奨）** | `547.2 tok/s`（`AL 2.5436`） | `218.0*` (`e2e 186.8`) | `249.3*` (`e2e 213.5`) | **`v1` 優位（`+4.7%`）；Splash 比 `2.30×–2.63×`** |
| `Prefill 4K / 64K / 256K` | `12,251 / 11,105 / 10,151` | `12,251 / 11,105 / 10,151` | `10,261 / 9,124 / 8,142` | `11,804 / 10,127 / 8,910` | 全長リード、`256K` 唯一の 10K 超 |
| 常駐 / ピーク `UMA` | `41.1–47.2 / B=4 52.04 GiB` | `41.1–47.2 / B=4 52.04 GiB` | `49.96 GiB` (`ex 56.38`) | `51.05 GiB` (`ex 55.88`) | 単一ストリームで省メモリ |

![3-Way Cold Prefill Context Ladder](../../assets/charts/3way-prefill-ladder.svg)

![3-Way Real-World Decode Workloads](../../assets/charts/3way-harness-decode.svg)

![Claude Code Multi-Turn TTFT & Recommended Concurrency Pure Decode](../../assets/charts/3way-claudecode-concurrency.svg)

### 4. 標準化された測定軸

- **Prefill コンテキスト長ラダー**：`≤512`、`4K`、`16K`、`32K`、`64K`、**`70K`** *（64K 超境界プローブ）*、`128K`、`256K` *（ベース設定が 1M である `Qwen3.8-27B` については `512K / 1M` も測定）* — `TTFT (ms)`、`Prefill (tok/s)`、および `Peak UMA (GiB)` を計測。
- **4 つの実環境ワークロード（Claude Code Harness）**：(W1) コーディング＆数式、(W2) 長文思考チェーン（`Thinking ON, temp=0.6`）、(W3) Claude Code マルチターンツール呼び出し + 思考（`tool_call`/`tool_result`/`cache_control`）、および (W4) 決定的ベースライン（`Thinking OFF, temp=0.0`、AR & Spec）。
- **一覧指標**：コールド＆マルチターン **TTFT**（ターン間隔）、**L2/L3 プレフィックスヒット率**、**`<think>` 対 本文 `tok/s`**、**`max_gap_ms`**、**ピーク UMA（`GiB`）**、**セッション壁時計時間**、**推奨並列数の純デコード性能**（Prefill から分離）、および **品質ゲート**（Passkey / Tool-JSON）。
- **過去の `v0.1.0` & 詳細レポート**：[`docs/benchmarks/dashboard.html`](../../benchmarks/dashboard.html) · [`kv_accel_512k_1m_benchmarks.md`](../../benchmarks/kv_accel_512k_1m_benchmarks.md) · [`m5ultra_phase3_1_256k_acceptance.md`](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md)。

---

## マイクロカーネルアーキテクチャ

`ninfer-metal` は、**マーケティング上のモデルファミリー名ではなく、計算アーキテクチャとシリコンジオメトリに基づいて**ランタイムとシェーダを編成しています。同じ命名ファミリー内のモデルであっても、計算グラフが根本的に異なる場合があり（例：`Qwen3.6-35B` は `GDN + GQA + 256×8 MoE` であるのに対し、`Qwen4-35B-A3B` は `QSA` スパースアテンション、`4-Stream Hyper-Connections`、`N-gram PLE` を導入）、同じグラフを共有するモデルであっても、隠れ次元・HC ランク・エキスパートジオメトリによって Apple10 GPU CU ウェーブ占有率が変化する場合には（例：`H=2560, R=320, 512×10` の `Qwen3.8-Flash-Next` 対 `H=2048, R=256, 256×8` の `Qwen4-35B-A3B`）、物理的に分離された Metal カーネルが必要となります。

### 1. 計算アーキテクチャとコード＆カーネル対応表

| アーキテクチャ層 | 代表モデル | 主要 `miv/src/` ホストファイル | 主要 `miv/kernels/` シェーダ | 主なハードウェア特化 |
|---|---|---|---|---|
| **共有 Metal 4 基盤** | 全対応モデル | `metal.mm`, `qwen_forward.cpp`, `qwen_program.cpp`, `qmv.cpp`, `w4a8_nax.h`, `actkv_manager.cpp`, `nvme_kv_tier.cpp`, `ane/` | `row_exact.metal`, `qmv_t1.metal`, `w4a8_nax.metal`, `mxfp4_nax.metal`, `affine_nax.metal`, `bf16_nax.metal`, `ane_pack_unpack.metal`, `cache_blend.metal`, `lora.metal` | `< 2 GiB` Compute ICB、トライステート QMV/W4A16/W4A8（`1.0×` 重みコピー）、`<= 16 KiB` / `<= 10 KiB` SRAM & `0 B` スピル、Dual-ANE 2.0、`ActKV-Lite / KVMem / Dynamic YaRN` |
| **Arch-1：純 GQA + SwiGLU** *（Dense & MoE）* | Qwen2.5/3, Llama 3.x, Mistral / Mixtral | `attention.cpp`, `attention_sage2.h`, `mlp.cpp`, `moe.cpp`, `model_config.cpp` | `attention_{nax_prefill,sage2,minference,affine4,split_kv}.metal`, `mlp.metal`, `moe.metal`, `w4a8_moe_nax.metal` | `head_dim` 64/128/256、`WN=4 FP16-PV Sage2` + `MInference`、`2-SG affine4_g128` Split-KV |
| **Arch-2：3:1 GDN + GQA ハイブリッド** *（Dense & `256×8` MoE）* | **Qwen3.8-27B**, Qwen3.6, Qwen3.5 | `gdn.cpp`, `gdn_prefill.h`, `kv_arch_adapter.cpp` (`HybridGdnFullAttnAdapter`) | `gdn_layer.metal`, `gdn_chunk_nax.metal`, `gdn_replay.metal` | 全 M5 SKU でテールウェーブゼロの `9.0 KiB` `dv16_flex_c64`；FP32/FP16 GDN 状態（BF16 禁止）；`uma_slab` スナップショット |
| **Arch-2b：3:1 SWA-2048 + Global NoPE Dense（`H=6656, hd=128, GQA=16`）** | **Muse-Glimmer-1.5-30B**（`30.5B`） | `qwen_forward.cpp`, `dflash_forward.cpp`, `miv_muse_reasoning_parser.rs` | `attention_nax_prefill.metal` (`hd128 wm4`), `attention_affine4.metal` (`hd128`), `attention_split_kv.metal` (`r16_batched_mt4_hd128`), `rmsnorm_projection.metal` (Sandwich CenteredRMSNorm + `FWHT-64`), `target_verify_gpu.metal` (`microtree4`) | ハイブリッド KV（`39L SWA BF16 + 13L Global Affine4_g128`）、ネイティブ `b=16` Tree16、`M=16` 単一タイル `B=4 × 4-node` ロスレスマイクロツリー |
| **Arch-3a：GDN + QSA + 4-Stream HC + PLE（`H=2560, R=320, 512×10`）** | **Qwen3.8-Flash-Next**（`180B-A6.04B`） | `qwen4_forward_ops.h`, `qwen4_index.h`, `qwen4_ple.cpp`, `moe_nax.h` | **`qwen4_hc_projection.metal`** *（専用）*, `qwen4_{hc_ple,qsa,moe11}.metal`, `moe_nax.metal` (`down_v2_r4`) | 物理分離された `<2560, 320>` HC カーネル（`MAX_ROWS=8`、`(p.flags & 2u)` `inj_nax_v2`）、`a8` 再利用の 2-pass QSA インデクサ、`down_v2_r4` (640-TG)、2 スロット並列 `mmap` PLE |
| **Arch-3b：GDN + QSA + 4-Stream HC + PLE（`H=2048, R=256, 256×8`）** | **Qwen4-35B-A3B**（`35B-A3B`） | `qwen4_forward_ops.h`, `qwen4_mtp_ops.h`, `qwen4_index.h`, `moe_nax.h` | **`qwen4_hc_projection_h2048.metal`** *（分離）*, `moe_nax.metal` (`down_v2_r2_bt`, `M=9..64`), `qwen4_qsa.metal` | 物理分離された `_h2048` 80-TG HC カーネル、`M<=8` 対 `M=9..64` バケット化 `moe_nax` の厳密 `(E==256 && h==2048)` ゲート + `0-ULP` インラインルートスケーリング + `RowExactPortableV1` フォールバック |
| **Arch-4：MLA / CSA2 + Sinkhorn HC + Engram + MIVT2.5e** | **DeepSeek-V4.1-Flash-1214**（`763B`）、DeepSeek V3 / R1 *（MLA 基盤）* | `deepseek_v41_backend.mm`, `deepseek_v41_mivt.mm`, `deepseek_v41_forward.cpp`, `deepseek_engram.cpp`, `kv_arch_adapter.cpp` (`MlaLatentAdapter`) | `deepseek_v41_{backend,mla_csa2,hc,engram,moe_gate}.metal`, `mivt_{moe_decode,verify_nax,wxa8_nax}.metal`, `mla_attention.metal` | `MIVT SyAv 2.5/3-bit` Trellis NAX、CED Prefill（`tail=2,541`）、`FP4` CSA2 + `FP8` Radix-256/2048 インデクサ、非同期 `MTLSharedEvent` SSD Engram、バッチ 3L `DSpark` MTP + `ContextCopy` |
| **Arch-S：投機ドラフト（`MTP` / `DFlash2`）** | `z-lab`、`RadixArk`、`incoai` `DFlash2` & Native `MTP` | `mtp_forward.cpp`, `dflash2*.cpp`, `target_verify_gpu.cpp`, `spec_controller.h` | `mtp_forward.metal`, `dflash2_program.metal`, `dflash_forward.metal`, `target_verify_gpu.metal` | ゼロリードバック GPU 検証、8-SG `DFlash2`（`BF16` ドラフト KV、内蔵 MTP を自動スキップ）、アップストリーム整合の Qwen4 タップ（`L_i+1` post-PLE 対 4-stream HC 平均） |

*（全 57 個の `.metal` シェーダおよび `miv/src/` モジュールのファイル別完全一覧：[`docs/architecture.md`](../../architecture.md)。）*

### 2. バージョンの進化（`v0.0.1` → `v0.1.0` → `v0.2.0` → `v0.2.1` → `v0.2.2` → `v0.2.3` → `v0.2.4`）

| バージョン | アーキテクチャの進化 |
|---|---|
| **`v0.0.1`** | **Arch-2（3:1 GDN + GQA Dense & 256×8 MoE）** をサポートする初期ベアメタル Metal 4 / NAX コア（`MXFP4`/`oQ` QMV、`0-ULP` `W4A16` Verify、`< 2 GiB` Compute ICB、`affine4_g128` Split-KV、`MTP`/`DFlash2`、Provider SPI v2 デーモン対応）。 |
| **`v0.1.0`** | 完全な単体製品ライン（`MIV.app` + `ninfer-metal-serve`）；**Arch-1（純 GQA Dense/MoE）** および **Arch-4（MLA 基盤）** の汎用化；独自 **`MIVFP4/MIVFP4e`** 5 段階エンコーダ；`174.9 TF` `W4A8` + `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0；`512K/1M` `ActKV-Lite + KVMem + Dynamic YaRN`；4 層 `<= 16 KiB` SRAM / `0 B` スピル CI 監査。 |
| **`v0.2.0`** | **`Arch-3a`（`Qwen3.8-Flash-Next`）** と **`Arch-3b`（`Qwen4-35B-A3B`）** 間の**厳密な物理ジオメトリ分離**を伴う **Arch-3（GDN + QSA + 4-Stream HC + N-gram PLE）** を追加；アップストリーム整合の二重 `DFlash2` タップ；並列 `mmap` PLE ステージング；9-Harness 互換性 & L3 正規化ツールターン `PostDecode` キャッシュを備えた組み込み Rust **Shepherd Model Gateway（`smg`）**。 |
| **`v0.2.1`** | **Qwen4-35B-A3B Stage 1–9**：等調上凹包絡優先度付き `16-row` ハイブリッド推測木、`DraftAhead` GPU テールパイプライン（稼働率 `99.83%`）、`80-TG 62-GPR hc_read _r6`、Stage 6D 動的 KV Slab（単一 `41.1–47.2 GiB` UMA）。**Stage 9C** 自己蒸留 `DFlash2-Q8-v2` とワークロード別デュアルドラフト **`--draft-policy {v1,v2,auto}`**（`B=1` Thinking は `v2`、コード/非思考/`T=0`/`B≥2` は `v1`）。**`MIV.app`** に Qwen4 3段階ドラフト選択と主要3モデルダウンロード画面を追加。 |
| **`v0.2.2`** | **ストリーミング Slot 拡張＆UMA ヘッドルームブレーキ**：コールド `B=4`/`B=8` TTFT バリアを解消、ワーカー外段階的割り当て、Stage 6D-D KV Slab 成長保護、`libproc` Top-3 診断、アイドル Slot 縮小、`POST /v1/models/{id}/slots` を追加。**`MIV.app`**：起動モデル欠損時の警告スキップ、3段階ダウンロード識別、リアルタイム **Network Activity (`NET`)** メニューバーモニターを追加。 |
| **`v0.2.3`** | **Apple10+（`M5` シリーズ）専用エンジン、Qwen4-35B-A3B P4 Prefill＆SSD Offload、マルチ SKU 最適化**：Apple10+ フェイルファスト検証（Apple9/M4 推論パス削除）；P4 Prefill が `≤512 → 256K` 全域で Splash 1.9.1 を超過、`PleRowCache` Q4/Q6 SSD Offload（`auto` デフォルト）、Tree16 `mmap` PLE オーバーラップ、遅延並列 `B=4` Slot（`659–685 tok/s`）、BF16 段階的 `index_scores`、Stage 4–7 KV/プレフィックス最適化；`64c Ultra / 40c Max / 20c Pro` 対応；**`Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`** を公開。 |
| **`v0.2.4`** *（現行リリース）* | **DeepSeek-V4.1-Flash-1214（`763B`・ローカル `encoder/` `MIVT2.5e`）＆ Muse-Glimmer-1.5-30B（`30.5B`・`MIVFP4e` + `DFlash2-MIVFP4`）**：分離型 **Arch-4** MLA/CSA2/Sinkhorn HC/Engram/DSpark カーネルと `S0–S6-D` 最適化を追加（`204.51 GB` 常駐 + SSD Engram、CED Prefill `32K–256K 3.5K–3.7K tok/s`、`PR #6574 MTP 98.14`、バッチ `B=2/4` MTP；ローカル `encoder/` ビルド専用）；**Arch-2b** `hd=128 GQA=16`、公式ハイブリッド KV（`39L SWA BF16 + 13L Global Affine4_g128`）、`M=16` `B=4 × 4-node` マイクロツリー、SMG ATEM `reasoning_effort` パーサ、および `MIV.app` ダウンロード/モデル/量子化スタジオ更新。 |

### 3. 2 つのマイクロカーネル拡張パス、オーサリング規約 & クロスエージェント Skill

`ninfer-metal` はマイクロカーネルを追加・進化させるための 2 つの構造化された方法を提供します：
- **Path A — メインラインコア統合（`miv/`、GPL-3.0）**：アーキテクチャグラフ、`packer/`/`encoder/` 規則、ジオメトリ分離された `.metal` カーネルを `libomlx_m5_core_runtime` へ直接マージします（`serve/`、`MIV.app`、KV 階層化、CI 監査を自動的に継承）。
- **Path B — 並列サイドカーマイクロカーネル（Provider SPI v2、ライセンス自由）**：`~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/` 配下に独立したサイドカーバンドルを配置し、統一 UMA アービトレーションのもと `AF_UNIX` 経由で `ninfer-metal-serve --providers-dir` により `miv` と並列ホストします。

すべてのカーネルオーサリング基準、Apple10 シリコン規則、およびエンドツーエンドのモデル絞り込みループは統合され、**Antigravity、Claude Code、Codex、およびあらゆる標準 Agent-Skills ランナー**から直接利用可能な**プラットフォーム非依存 Agent Skill** としてパッケージングされています（`.agents/skills/m5-silicon-squeeze`、`.claude/skills/m5-silicon-squeeze`、`.codex/skills/m5-silicon-squeeze` に相対シンボリックリンクで並列マウント）：

- **[クロスエージェント絞り込み Skill (`skills/m5-silicon-squeeze`)](../../../skills/m5-silicon-squeeze/SKILL.md)** — エンドツーエンドの Phase 0 → Stage 5 立ち上げ、ワンショット `MIVFP4e` エンコーディング、マイクロカーネルオーサリング規約、およびルーフライン絞り込みワークフロー。
- **[Microkernel Foundry & オーサリングガイドライン](../../microkernel-foundry.md)** — Path A/B 規約、明示的アーキテクチャ+ジオメトリゲーティング、物理分離、`// [MODEL:<Name>]` タグ付け、および `RowExactPortableV1` フォールバック。
- **[Apple M5 シリーズ最適化プレイブック (v3.0)](../../silicon-guides/m5-series-optimization-playbook.md)** — 全 18 個の Apple10 ハードウェア法則、8-SKU チューニングマトリクス、UMA アドミッション数式、および実機トラブルシューティングをまとめた単一の権威あるリファレンス。
- **[コア認証基準 (v3.0)](../../standards/core-certification-standard.md)** — 必須 Gate 1–4 基準、4 層 `0 B` スピル監査、および機械可読エビデンスパック。

---

## 謝辞

### サービング・ゲートウェイ & モデルエコシステム
- **[Shepherd Model Gateway (`smg-project/smg`)](https://github.com/smg-project/smg)** *（旧 SGLang Model Gateway）* — `serve/` に組み込まれ、OpenAI/Anthropic API、マルチ Harness 互換性、ストリーミング観測性を提供する高性能 Rust モデルルーティングゲートウェイ。
- **[Qwen チーム (`Qwen3.5 / 3.6 / 3.8 / Qwen4`)](https://github.com/QwenLM/Qwen3)** — フラッグシップ M5 カーネルの原動力となったオープンなハイブリッド線形/スパースモデルアーキテクチャ（`GDN`、`QSA`、`4-Stream Hyper-Connections`、`N-gram PLE`）およびベース重み。
- **[Meta (`Muse-Glimmer-1.5-30B` & `-assistant`)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** — 3:1 SWA-2048 + Global NoPE Dense アーキテクチャ、ネイティブ `1M` コンテキスト、ATEM チャネル化推論、ネイティブ `block_size=16` 投機ドラフト。
- **[DeepSeek (`DeepSeek-V4.1-Flash-1214`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** — ハイブリッド MLA/CSA2 スパースアテンション、4-Stream Sinkhorn Hyper-Connections、16M 語彙 Engram メモリ、内蔵 3 層 DSpark MTP アーキテクチャ。
- **[`jundot/omlx`](https://github.com/jundot/omlx)** — Apple Silicon 推論エコシステムおよび `oQ` 量子化ベースライン。
- **[`Neroued/ninfer`](https://github.com/Neroued/ninfer)** — 明示的メモリ所有権、決定論的スケジューリング、C++ テキストユーティリティの設計に着想を与えたリファレンスネイティブ推論エンジン。
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — `serve/` で Python 非依存の C++ チャットテンプレート描画を実現するアップストリーム `common/jinja`（`llama-jinja`）。
- **[`p-e-w/heretic`](https://github.com/p-e-w/heretic)** & **[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)** — 学習不要なモデル改変フレームワークおよび Apple Silicon MLX エコシステム。
- **[`incoai/splash`](https://github.com/incoai/splash)** — Apple Silicon ローカル推論コミュニティからの着想（応答末尾 L3 キャッシュおよび Hyper-Connection カーネルのベンチマークを含む）。

### 投機デコード & ドラフトエコシステム
- **[`z-lab/dflash`](https://github.com/z-lab/dflash)** & **[`bstnxbt/dflash-mlx`](https://github.com/bstnxbt/dflash-mlx)** — DFlash / DFlash2 ブロック拡散投機デコードアーキテクチャおよび Apple Silicon ドラフトエコシステム。
- **[RadixArk / SpecForge](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — `Qwen4-35B-A3B-Dflash2` コンパニオンドラフト重みおよび SGLang PR `#55681` post-PLE `L_i+1` 特徴タップ仕様。
- **[`incoai`](https://huggingface.co/incoai)** — `Qwen3.8-Flash-Next-DFlash2` および `Qwen4-35B-A3B-DFlash2` コンパニオンドラフト重み（Stage 9C 自己蒸留 [`DFlash2-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2) のベース）、および 4-stream HC 平均特徴キャプチャ設計。
- **Multi-Token Prediction (`MTP`)** & **位置結合投機検証** — ゼロリードバック GPU 検証（`position_coupled_v1`）を備えた内蔵ドラフトヘッド。

### アーキテクチャ・量子化 & ハードウェア協調設計
- **Hyper-Connections (`HC`)**、**Qwen Sparse Attention (`QSA`)** & **Engram / Per-Layer Embeddings (`PLE`)** — マルチストリーム残差ミキシング、スパース Top-K アテンションインデクシング、およびトークンインデックス型レイヤー別埋め込み。
- **[`Gated DeltaNet` (`GDN`)](https://arxiv.org/abs/2412.06464)** & **[`Flash Linear Attention` (`FLA`)](https://github.com/fla-org/flash-linear-attention)** — チャンク単位 WY 形式線形アテンション Prefill カーネル（`gdn_chunk_nax`）および単一 CB GPU UMA 状態継続。
- **[`KVQuant`](https://github.com/SqueezeAILab/KVQuant)**、**[`FOSCAR`](https://github.com/FutureMLS-Lab/FOSCAR)** & **[`FlashDecoding`](https://github.com/Dao-AILab/flash-attention)** — 低ビット `affine4_g128` KV 量子化および Split-KV 並列オンライン Softmax デコード。
- **`ActKV-Lite` / `KVMem` / `Quest` & `YaRN` (`Dynamic YaRN`)** — LRFU 退避、NEON SDOT Quest リコール付き 2 層 UMA ↔ NVMe アーカイブ、および `512K / 1M` コンテキスト向け NTK-by-parts RoPE 拡張。
- **OCP Microscaling (`MXFP4`)**、**NVIDIA `NVFP4`**、**[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)**、**[`QuIP#` / `FWHT`](https://github.com/Cornell-RelaxML/quip-sharp)**、**[`AWQ`](https://github.com/mit-han-lab/llm-awq)**、**[`DuQuant`](https://github.com/Hsu1023/DuQuant)**、**[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** & **`MACaQ`** — `encoder/` の `MIVFP4` / `MIVFP4e` パイプラインを支える量子化と直交回転の基盤技術。
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**、**[`SageAttention2`](https://github.com/thu-ml/SageAttention)**、**[`MInference`](https://github.com/microsoft/MInference)**、**[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** & **[`LoRA`](https://arxiv.org/abs/2106.09685)** — タイル化 NAX Prefill アテンション、`INT8` QK + `FP16` PV、Vertical-Slash スパース性、選択的 RAG 再計算、およびデュアルモード LoRA（`merge`/`bypass`）。
