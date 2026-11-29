<p align="center"><img src="../../assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>Apple M5+ 向けネイティブ Metal 4 NAX・Compute ICB &amp; Dual-ANE LLM 推論スイート（コアコードネーム <code>miv</code>）</strong>
</p>

<p align="center">
  <a href="https://github.com/scoltzero/ninfer-metal/stargazers"><img src="https://img.shields.io/github/stars/scoltzero/ninfer-metal?style=flat-square&logo=github" alt="GitHub Stars" /></a>
  <a href="https://github.com/scoltzero/ninfer-metal/releases"><img src="https://img.shields.io/github/downloads/scoltzero/ninfer-metal/total?style=flat-square" alt="GitHub Downloads" /></a>
  <a href="miv-v0.05-changelog.md"><img src="https://img.shields.io/badge/release-miv--v0.05-264742?style=flat-square" alt="Latest Release miv-v0.05" /></a>
  <img src="https://img.shields.io/badge/platform-Apple%20M5%2B%20%C2%B7%20macOS%2027%2B-18181b?style=flat-square" alt="Platform Apple M5+ macOS 27+" />
  <img src="https://img.shields.io/badge/backend-Metal%204%20NAX%20%2B%20Dual--ANE-4b6268?style=flat-square" alt="Backend Metal 4 NAX + Dual-ANE" />
  <a href="../../../LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-52525b.svg?style=flat-square" alt="License GPL-3.0" /></a>
</p>

<div align="center">

[English](../../../README.md) | [简体中文](../zh-CN/README.md) | [繁體中文](../zh-TW/README.md) | **日本語** | [한국어](../ko/README.md) | [Español](../es/README.md) | [Français](../fr/README.md) | [Deutsch](../de/README.md)

</div>

---

**`ninfer-metal`** は、ハードウェア **Neural Accelerators (NAX)**、**Compute ICB**、および **Dual-ANE** を備えた Apple Silicon（`M5 / M5 Pro / M5 Max / M5 Ultra`、`MTLGPUFamilyApple10+`、`macOS 27+`）向けの純 C++20 / Objective-C++ / Metal 4 LLM 推論スイートである。

- **Python 非依存・MLX ランタイム非依存（`miv/` + `serve/`）**: Apple システムフレームワークのみにリンクされたクリーン Mac 向け Mach-O バイナリ（`ninfer-metal-serve`、`mseries_backendd`、`m5rt_runner`、および各種ハードウェアプローブ）と事前コンパイル済み Metal 4 `.metallib` シェーダを同梱する。実行時に Xcode・Python・Homebrew への依存は一切ない。
- **単体 macOS デスクトップアプリ（`miv-app/`、同梱済み）**: `ninfer-metal-serve`、`/` のオフライン Web コンソール、モデルダウンローダ、oQ および `MIVFP4`/`MIVFP4e` 量子化スタジオ、サンドボックス化された精度・コンテキストベンチマーク、ワンクリックのクライアント接続プロファイルを内蔵するネイティブ SwiftUI 製 **`MIV.app`**。oMLX や Python をインストールすることなく独立してビルド・起動できる。
- **単体 OpenAI サーバー（`serve/`）**: 単一の C++20 バイナリ（`ninfer-metal-serve`）でインプロセス `miv` と並列ルート B SPI v2 マイクロカーネルを 1 つの HTTP/SSE ポート（`/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/health`、`/metrics`）にホストし、C++ BPE トークナイザ、Jinja チャットテンプレート、`<think>` の `reasoning_content` 分離、Qwen XML/JSON `<tool_call>` パーサを内蔵する。
- **単一常駐トライステート NAX エンジン & `256K` Prefill スタック**: オフライン `.miv` v2/v2.1 プリタイリングにより、単一の常駐ウェイトコピー（`1.0×`）から `M=1..2` コアレス `SIMD QMV`、`M=4..16` `0-ULP` `W4A16` 投機検証（`Native MTP` / `DFlash2`）、および `M>=32` `INT8×INT8` `W4A8` NAX Prefill（`150–167 TF`、`0 B` スピル）+ `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0 を駆動する。さらに `affine4_g128` KV キャッシュ、`<think>` 対応ローリング UMA プレフィックス再利用、デュアルモード LoRA（`merge`/`bypass`）を備える。
- **ドロップイン `oMLX-extend` 共存（`omlx-extend/` + `omlx/`）**: アップストリーム `jundot/omlx`（`v0.8.4`）を `AF_UNIX` Provider SPI v2 サイドカー経由の **`miv Core Backend`** で拡張する。変換済み `.miv` モデルは O(1) で自動ルーティングされ、未変換モデルは Stock MLX 上でそのまま動作し、サイドカーモデルと MLX モデルは単一のメモリ上限のもとで UMA を共有する。

### リポジトリ構成（6 つの独立プロダクト）

| ディレクトリ | 成果物 | 役割 |
|---|---|---|
| [`miv/`](../../../miv/) | **MIV コア** | 純 C++20 / ObjC++ / Metal 4 NAX & Dual-ANE ランタイム（`libomlx_m5_core_runtime.a`）、`.metallib` カーネル、`mseries_backendd` SPI v2 デーモン、`m5rt_runner` |
| [`serve/`](../../../serve/) | **単体サーバー** | ネイティブ C++20 OpenAI HTTP/SSE サーバー（`ninfer-metal-serve`）、内蔵 Web UI（`/`）、共有 `ninfer-metal.toml`、ワンクリック `start_ninfer_serve.sh` |
| [`packer/`](../../../packer/) | **成果物パッカー & 判定器** | `.miv` v2/v2.1 コンテナパッカー、オフライン NAX レーン／タイルリパッカー、および `< 5 ms` 二層ソース互換性判定器（`m5_artifact.py`） |
| [`encoder/`](../../../encoder/) | **MIVFP4 / MIVFP4e エンコーダ** | ハードウェア協調設計の 5 段階オフライン量子化器（SpinQuant + AWQ + FWHT-64 + GPTQ/LDLQ + Simulated-A8 MACaQ）& ロスレス `MXFP4`/`NVFP4` トランスコーダ（`m5_mivfp4_quantize.py`） |
| [`miv-app/`](../../../miv-app/) | **MIV デスクトップアプリ** | `ninfer-metal-serve`、モデルツール、量子化スタジオ、評価ベンチマークを同梱する単体 SwiftUI macOS アプリ（`MIV.app`） |
| [`omlx-extend/`](../../../omlx-extend/) | **oMLX-extend アプリ層** | 軽量 Provider SPI v2 オーバーレイ、アップストリーム `jundot/omlx`（`omlx/`）3-way 同期スクリプト、DMG パッケージャ、マイクロカーネルレジストリ |

---

## パフォーマンス概要

![シングルストリームデコードおよび 0-ULP 投機デコードの高速化](../../assets/charts/decode-speedup.svg)

![1K から 256K コールド Prefill スループットおよび 256K TTFT 高速化](../../assets/charts/prefill-scaling.svg)

![マルチユーザー並列スケーリングにおける合計スループット](../../assets/charts/concurrency-scaling.svg)

物理 Apple M5 Ultra（`80-GPU / 256 GiB` および `64-GPU / 96 GiB`）上の独立クリーンサブプロセスでの実測値：
- **デコード & `0-ULP` 投機実行**: `Qwen3.8-27B` は **`186.74 tok/s`**（`DFlash2`、AR 比 `2.89×`）および **`140.48 tok/s`**（`Native MTP`、標準 oMLX 比 `+36.0%`）を達成。`Qwen3.6-35B-A3B` は純粋 AR で **`216.44 tok/s`**（`+23.7%`）、`B=8` で **`846.29 tok/s`**（`+52.6%`）に到達。`27B` `B=4` `DFlash2` は **`500.57 tok/s`**（oMLX 比 `3.37×–3.83×`）を記録。
- **`1K–256K` コールド Prefill（Phase 3.1）**: `W4A8 + Sage2 + MInference` により `32K` で **`2,832 tok/s`**（`oQ4e`）／**`2,715 tok/s`**（`MXFP4`）を維持し、**`256K` コールド Prefill を `106.7 s`（`2,457 tok/s`）／`110.5 s`（`2,371 tok/s`）** で完了 — `v0.03 BF16` 比 **`3.20×–3.26×`** 高速で、**`192/192`（`100%`）Multi-Needle NIAH** を達成し、監査対象 `2,656` PSO すべてでレジスタスピル `0 B` を維持。
- 全 5 枚のチャート（`64K` 安定性およびマルチターン・ローリング UMA メモリ平坦性を含む）と詳細なハードウェア計測表は **[`miv-v0.05` リリースノート](miv-v0.05-changelog.md)** および **[Phase 3.1 `1K–256K` 受入マトリクス](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md)** を参照。

---

## 対応モデル、パッカー、エンコーダ & マイクロカーネル

### 1. パッカー & 互換性判定器（[`packer/m5_artifact.py`](../../../packer/README.md)）

任意のチェックポイントをパックまたはロードする前に、内蔵の **O(1) 二層互換性判定器**（`inspect-source`、`< 5 ms`、ウェイト読み込みなしのヘッダ検査のみ）が対応可否とその理由を即座に報告する：
- **Layer 1（グラフ機能ゲート）**: トポロジ、`head_dim`、GDN / GQA パラメータ、MoE ジオメトリ、任意の `q_norm`/`k_norm`、任意のアテンション出力ゲート、および共有 `lm_head` を検証する。
- **Layer 2（テンソル単位リパック計画器）**: 各ウェイトテンソルの量子化形式を検査し、非テキスト VLM タワー（`visual.*`、`vision_tower.*`、`audio_tower.*` 等）を自動除去した上で、未対応方式（AWQ/GPTQ `.qweight` や MLA 等）には正確な `blocker_code` 診断を出力する。

| ソースウェイト系統 | 対応フォーマット | パック後 `.miv` v2/v2.1 NAX レイアウト | 備考 |
|---|---|---|---|
| **`oQ` Affine 系列** | `q3`, `q4`, `q5`, `q6`, `q8`（`g64` / `g128`、混合 `oQ4e` & `affine8` を含む） | `oq_nax_lane_g64_v2` / `oq_nax_lane_g128_v2`（`oq_nax_tiled_g64_v1` 互換） | ゼロコピー NAX レーンレイアウト；ネイティブ `161–167 TF` `W4A8` Prefill + 厳密 `W4A16` デコード |
| **`MXFP4` 系列** | MLX `MXFP4` & `compressed-tensors` `mxfp4-pack-quantized`（`E2M1 × UE8M0`, `g32`） | `mx_nax_tiled_bk128_v1`（または `mivfp4_e2m1` へのロスレストランスコード） | ネイティブ `150–155 TF` `W4A8` Prefill + `0-ULP` デコード；レイヤー単位 `MXFP4 + affine8` 混合モデルに対応 |
| **フル精度** | `BF16`, `FP16`（およびテンソル単位 `BF16`/`FP16` + 量子化混合） | `direct_bf16_v1` / `direct_f16_v1` | 非量子化チェックポイントや `DFlash2` ドラフトウェイトの直接ロスレスパッキング |
| **ネイティブ `MIVFP4` / `MIVFP4e`** | `mivfp4_e2m1_g64_s16_v1`, `mivfp4_gauss_g64_s16_v1`（`+ q8_lane_v2`） | `mivfp4_nax_lane_g64_v2` / `mivfp4_expert_nax_lane_g64_v2` | 単一常駐 `4.50 bpw` / `~4.7 bpw`、Canonical Pad-on-Pack（`K % 64 == 0`）、ゼロ点 `ra` オーバーヘッド `0` |
| **投機実行コンパニオン** | `DFlash2DraftModel`（`BF16`）、内蔵 `MTP` ヘッド | ネイティブ `.miv`（`extract-mtp` / `bundle-mtp`） | ターゲットチェックポイントと同時リパック可能 |

### 2. エンコーダ & ソースフォーマットルーティング（[`encoder/m5_mivfp4_quantize.py`](../../../encoder/README.md)）

オフラインエンコーダにはヘッダのみで判定するソース分類器（`classify_mivfp4_source`）が組み込まれており、主要ウェイトフォーマットに対する最適ルートを強制する：

| ソースフォーマット | エンコーダ方針 | 出力成果物 | 理由 |
|---|---|---|---|
| **`MXFP4` / `NVFP4`** | **ロスレス／高精度トランスコード**（`transcode-mivfp4`） | `mivfp4_e2m1_g64_s16_v1`（`4.50 bpw`） | 整数空間で `G=16` サブスケールを直接畳み込み（`MXFP4` で `>99.8%` `0-ULP` ブロック、`NVFP4` で高精度 `g16 E4M3` 変換）を数秒で完了 |
| **`oQ` 系列（`oQ3–oQ8` / `oQ4e`）** | **二次変換禁止**（`[oq_requant_forbidden]`） | **推奨：`packer/` ネイティブ `miv` リパック**（`oq_nax_lane_g64_v2`） | `oQ` ウェイトは `miv/` 上で既にネイティブ `161–167 TF` INT8×INT8 で動作するため、劣化を伴う 4-bit 再量子化は UI とデフォルト CLI で禁止（メモリ 4× 削減の補助感度モデル用途のみ許可） |
| **`BF16` / `FP16` / `FP8`** | **フル 5 段階量子化 & リパック**（または `packer/` によるロスレス `BF16`/`FP16` リパック） | `mivfp4`（`4.50 bpw`, `MIV_GAUSS_I8`）または `mivfp4e`（`~4.7 bpw`, 混合 `+ q8_lane_v2`） | オフライン SpinQuant $R_1/R_2$（`DFlash2.fc` / `MTP.fc` への同期吸収を含む）→ AWQ/DuQuant スムージング → Pad-on-Pack + `FWHT-64` → GPTQ/LDLQ → Simulated-A8 `MACaQ` を実行 |

### 3. `miv` コア対応モデルファミリー & マイクロカーネル一覧

`miv/` はもはや固定的な `model_type` ホワイトリストに依存しない。`packer/m5_artifact.py inspect-source` および `QwenForward::supports_config` を通過するあらゆるチェックポイントが Metal 4 NAX 上でネイティブ動作する：

| モデルファミリー / トポロジ | 対応バリアント & ジオメトリ | フォーマット | 形態 | クレジット / 出典 |
|---|---|---|---|---|
| **Qwen3.5 / 3.6 / 3.8 Hybrid Dense**（`gdn_hybrid_gqa`） | `0.8B – 27B`、3:1 GDN + GQA、任意 `Native MTP` & `DFlash2`、VLM テキスト抽出 | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | ルート A（メインライン） | `ninfer-metal` コア |
| **Qwen3.5 / 3.6 / 3.8 Hybrid MoE**（`gdn_hybrid_gqa` + MoE） | `35B-A3B`, `122B-A10B`（`256×8` + 共有エキスパート）、`DFlash2` / `MTP` | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | ルート A（メインライン） | `ninfer-metal` コア |
| **汎用 Pure-Attention GQA + SwiGLU**（`pure_gqa_swiglu`） | Dense & MoE（`2..256` エキスパート、`top-1..8`、任意共有エキスパート）；例：**Qwen2.5 / Qwen3, Llama 3/3.1/3.2/3.3, Mistral / Mixtral**（`head_dim` `64/128/256`、任意 `q_norm`/`k_norm`、任意 `attn_output_gate`、共有 `lm_head`） | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | ルート A（メインライン） | `ninfer-metal` コア |
| **投機ドラフトモデル**（`dflash2_draft`, `MTP`） | `DFlash2DraftModel`（0.8B–122B Qwen3.5–3.8 エコシステム）& 内蔵 `MTP` | `BF16`, `oQ`, `MXFP4`, `MIVFP4` | ルート A（メインライン） | `ninfer-metal` コア |
| *DeepSeek MLA, Gemma (GeGLU/Softcap), GLM, MiniMax, カスタムルーター* | *アーキテクチャ固有オペレータ* | *募集中* | ルート A / ルート B | **[Microkernel Foundry へ参加 →](microkernel-foundry.md)** |

コントリビュータやコーディングエージェントは **[Microkernel Foundry](microkernel-foundry.md)** を通じてこの一覧を拡張できる（コントリビュータクレジット付きルート A メインライン PR、または [`omlx-extend/registry/microkernels.json`](../../../omlx-extend/registry/microkernels.json) へ登録するルート B 並列 SPI v2 サイドカー）。

---

## クイックスタート

### 1. `miv/` コア & `serve/` 単体サーバーのビルド（MLX 非依存 / Python 非依存）

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOMLX_M5_BUILD_NAX_METALLIB=ON \
  -DOMLX_M5_BUILD_MLX_LEGACY_SMOKE=OFF \
  -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release
```

### 2. モデルの検査、パッキング、またはエンコード

```bash
# < 5 ms で互換性を検査
python3 packer/m5_artifact.py inspect-source --source /path/to/model --json

# oQ / MXFP4 / BF16 / FP16 を .miv v2 へリパック
python3 packer/m5_artifact.py convert --source /path/to/model --output /path/to/model/model.miv --source-repo org/model --nax-pretile

# または BF16 / FP16 / FP8 を mivfp4e へ量子化（MXFP4 / NVFP4 はトランスコード）
python3 encoder/m5_mivfp4_quantize.py --source /path/to/bf16-or-fp8 --output-dir /path/to/out-mivfp4e --tier mivfp4e
```

### 3. `serve/`、`MIV.app`、または `oMLX-extend` の起動

```bash
# ワンクリック単体 OpenAI サーバー（serve/config/ninfer-metal.toml を自動読み込み、デフォルトポート 8080）
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# macOS 向け単体 SwiftUI MIV.app
./miv-app/build-app.sh
open dist/MIV.app

# oMLX-extend SPI v2 共存層の検証
./omlx-extend/scripts/apply_spi_patch.sh --omlx-dir ./omlx --check-only
```

---

## ドキュメント一覧

| ガイド | 内容 |
|---|---|
| **[`oMLX-extend` ビジュアルガイド](omlx-extend-guide.md)** | macOS 版 `oMLX` の 5 ステップ画面ガイド：マイクロカーネルカード、アクティブエンジンバッジ、自動ルーティング / Stock MLX 切替、MTP / DFlash2 & 4-bit KVQuant、ワンクリック共有設定 |
| **[クイックスタートと設定](getting-started.md)** | 動作要件、ゼロ MLX CMake ビルド（`miv/` + `serve/`）、`packer/` & `encoder/` の使い方、`MIV.app` ビルド、ワンクリック `serve/scripts/start_ninfer_serve.sh`、`oMLX-extend` サイドカー構築、`serve/config/ninfer-metal.toml`（Prefill / ANE / LoRA スイッチを含む）、低レベル CLI / デーモン利用方法 |
| **[アーキテクチャと共存設計](architecture.md)** | 6 プロダクト構成のルート設計、トライステート Metal 4 NAX + Dual-ANE 2.0 コア（`miv/`）、単体 `serve/` + `miv-app/`、Provider SPI v2、O(1) 自動ルーティング、UMA メモリ協調、アトミック symlink ホットアップデート |
| **[Microkernel Foundry](microkernel-foundry.md)** | 共有 Metal 4 NAX 基盤および Silicon-Squeeze Skill 上に新たな M5+ モデルファミリー向けマイクロカーネル（DeepSeek MLA、Gemma、GLM、MiniMax）を追加するためのコントリビュータ＆コーディングエージェント向けガイド |
| **[リリースノート（`miv-v0.05`）](miv-v0.05-changelog.md)** | Phase 3.1 `1K–256K` Prefill チャート＆マトリクス（`3.26×` 256K、`150–167 TF`）、`mivfp4`/`mivfp4e` + Dual-ANE 2.0、`MIV.app`、6 プロダクト分割、`otool -L` / ゼロスピル監査、および [`miv-v0.02`](../../releases/miv-v0.02-changelog.md) & [`miv-v0.01`](miv-v0.01-changelog.md) ベースライン |
| **[ロードマップ](roadmap.md)** | 今後の計画マイルストーンと設計仕様 |
| **[ドキュメント索引](../../README.md)** | 全 8 言語ドキュメントミラー、ハードウェアガイド、SKU キャリブレーション（`64-GPU` / `80-GPU`）、バックエンド仕様、認証基準 |

---

## 謝辞

### エコシステム・サービング & 投機実行基盤
- **[`jundot/omlx`](https://github.com/jundot/omlx)** — `oMLX-extend` によって拡張されるアップストリーム oMLX 推論サーバーおよび macOS アプリ。
- **[`Neroued/ninfer`](https://github.com/Neroued/ninfer)** — 明示的メモリ所有権、決定論的スケジューリング、C++ テキストユーティリティ設計に着想を与えたリファレンスネイティブ推論エンジン。
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — `serve/` における Python 非依存の C++ チャットテンプレート描画を実現するアップストリーム `common/jinja`（`llama-jinja`）。
- **[`z-lab/dflash`](https://github.com/z-lab/dflash)** & **[`bstnxbt/dflash-mlx`](https://github.com/bstnxbt/dflash-mlx)** — DFlash / DFlash2 ブロック拡散投機デコードアーキテクチャおよび Apple Silicon ドラフトモデルエコシステム。
- **[`p-e-w/heretic`](https://github.com/p-e-w/heretic)** & **[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)** — アップストリームの学習不要モデル改変フレームワーク Heretic、Apple Silicon MLX 移植版、およびコミュニティ量子化ウェイト。

### デコード最適化技術
- **[`KVQuant`](https://github.com/SqueezeAILab/KVQuant)** & **[`FOSCAR`](https://github.com/FutureMLS-Lab/FOSCAR)** — `miv` の `0-ULP` `affine4_g128` Metal 4 NAX カーネルを支える低ビット KV キャッシュ量子化およびアフィン畳み込みデコードアテンション。
- **[`FlashDecoding`](https://github.com/Dao-AILab/flash-attention)** — `2K` から `64K+` コンテキストまで平坦なデコードスループットを維持する Split-KV 並列オンライン Softmax リダクション。
- **Multi-Token Prediction（`MTP`）** & **位置結合投機検証（Position-Coupled Speculative Verification）** — ゼロリードバック GPU 検証（`position_coupled_v1`）および `<think>` 対応ローリング UMA プレフィックス再利用と連携する内蔵ドラフトヘッド。
- **[`LoRA`](https://arxiv.org/abs/2106.09685)**（HF PEFT & `mlx-lm`） — ロード時 NAX タイル融合（`merge`）と実行時 `BF16` 低ランクホットスワップ（`bypass`）のデュアルモード実装。

### Prefill・量子化 & ハードウェア協調設計技術
- **OCP Microscaling（`MXFP4`）** & **NVIDIA `NVFP4`** — Apple10 NAX 上でネイティブ高速化され、`mivfp4_e2m1` へロスレストランスコードされる 4-bit `E2M1` マイクロスケーリングウェイト形式。
- **[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)** & **[`QuIP#` / Fast Walsh-Hadamard Transform（`FWHT`）](https://github.com/Cornell-RelaxML/quip-sharp)** — `INT8×INT8` `W4A8` Prefill における活性化外れ値を抑制するオフライン Cayley-SGD 直交回転（$R_1 / R_2$）とレジスタレベル `FWHT-64` 非干渉変換。
- **[`AWQ`](https://github.com/mit-han-lab/llm-awq)** & **[`DuQuant`](https://github.com/Hsu1023/DuQuant)** — 結合射影および正規化ウェイトへオフライン移行される活性化対応チャネルスムージング。
- **[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** & **`MACaQ`** — `encoder/` の `mivfp4` / `mivfp4e` パイプラインを支える回転領域ヘッセ誤差伝播およびシミュレート `INT8` 離散座標ポリッシング。
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**、**[`SageAttention2`（`Sage2`）](https://github.com/thu-ml/SageAttention)**、**[`MInference`](https://github.com/microsoft/MInference)** & **[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** — タイル化 NAX ページド Prefill アテンション、`INT8` QK + `FP16` PV 量子化、動的 Vertical-Slash ブロックスパース性（`100%` NIAH で `3.26×` 256K 高速化）、および選択的 RAG KV 再計算。
- **[`Gated DeltaNet`（`GDN`）](https://arxiv.org/abs/2412.06464)** & **[`Flash Linear Attention`（`FLA`）](https://github.com/fla-org/flash-linear-attention)** — チャンク単位 WY 形式リニアアテンション Prefill カーネル（`gdn_chunk_nax`）および単一 CB GPU UMA 状態継続。
