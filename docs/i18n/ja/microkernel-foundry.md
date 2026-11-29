[English](../../microkernel-foundry.md) | [简体中文](../zh-CN/microkernel-foundry.md) | [繁體中文](../zh-TW/microkernel-foundry.md) | **日本語** | [한국어](../ko/microkernel-foundry.md) | [Español](../es/microkernel-foundry.md) | [Français](../fr/microkernel-foundry.md) | [Deutsch](../de/microkernel-foundry.md)

# Microkernel Foundry

`ninfer-metal`（`miv/`）は、**Qwen3.5 / Qwen3.6 / Qwen3.8 Hybrid（3:1 GDN + GQA）** モデルに加え、**汎用 Pure-Attention GQA + SwiGLU Dense & MoE** ファミリー（Qwen2.5/Qwen3、Llama 3/3.1/3.2/3.3、Mistral/Mixtral）に対して Apple M5+ 上のベアシリコン Metal 4 NAX & Dual-ANE 推論を提供する。**Microkernel Foundry** は、専用オペレータを必要とするアーキテクチャを追加する人間のコントリビュータやコーディングエージェントに対し、同一のランタイム基盤、`packer/`/`encoder/` ツール群、`serve/` フロントエンド、キャリブレーションスイート、および認証パイプラインを開放する。

優先募集ファミリーには、**DeepSeek（MLA）**、**Gemma（GeGLU + Logit Softcap）**、**GLM**、**MiniMax**、および [`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx) のような特化型コミュニティ量子化派生モデルが含まれる。

---

## 2 つの貢献ルート

### ルート A：メインライン PR → コントリビュータクレジット（推奨）

モデルファミリーのマイクロカーネルを、共有 **`libomlx_m5_core_runtime`** Metal 4 NAX 基盤上の `miv/` へ直接マージする。

**共有基盤（`miv/` + `serve/` + `packer/` + `encoder/`）が提供するもの：**
- Metal 4 実行ランタイム（`MetalContext`、`MTL4CommandQueue`、ダブルバッファ `ar_pipe_[2]`、`< 2 GiB` Compute ICB エンコーダ、`read_write` バリアリフレクション、`Dual-ANE 2.0` コーディネータ）。
- 共有ページド KV およびプレフィックスメモリ（`KvPagePool`、`SharedKvArenaPool`、CoW 参照カウント、`SharedPrefixCache`、`<think>` アンカー、`UmaCheckpointPool`、`CacheBlend`）。
- トライステート NAX & デコードプリミティブ（`mivfp4_nax`、`mxfp4_nax`、`affine_nax`、`bf16_nax`、`moe_nax`、ゼロ LUT／ゼロ DRAM `w4a8_nax`、コアレス `SIMD QMV`、`Split-KV` / `Flash-NAX`、`Sage2 + MInference`、`gdn_chunk_nax`、デュアルモード `LoRA`）。
- `.miv` v2/v2.1 コンテナローダ、二層互換性判定器 & リパッカー（[`packer/m5_artifact.py`](../../../packer/README.md)）、`mivfp4`/`mivfp4e` 5 段階エンコーダ（[`encoder/m5_mivfp4_quantize.py`](../../../encoder/README.md)）、`24 MHz` ハードウェアカウンタ、単体 OpenAI サーバー（[`serve/`](../../../serve/README.md)）、`MIV.app`（[`miv-app/`](../../../miv-app/README.md)）、および SPI v2 デーモン（`mseries_backendd`）。

**PR で追加するもの：** 対象アーキテクチャのレイヤーグラフ & コンフィグパーサ、`packer/m5_artifact.py` のウェイトマッピング規則、およびコールド DRAM マイクロプローブで **`>= +10%–12%`** の純高速化をもたらすアーキテクチャ固有カーネル（MLA 潜在圧縮／展開、GeGLU、Softcap、スライディングウィンドウシンク、カスタム MoE ルーター等）。追加されたファミリーは `serve/`、`MIV.app`、`oMLX-extend` のすべてで自動的に動作し、[対応モデル](README.md)一覧にコントリビュータクレジット付きで掲載される。

### ルート B：並列サイドカー → PR または Issue → オリジナルリポジトリ帰属表示

実験的アーキテクチャ、独自ウェイトフォーマット、または独立したリリースサイクルには、以下へ配置する分離型 Sidecar SPI v2 バンドルとして提供する：

```text
~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/
```

`supported_topologies`、`supported_model_types`、`artifact_extensions`、および同梱 `converter` エントリポイント（`--source <dir> --output <file> --source-repo <id>`）を宣言した `provider.json` を備え、アトミックな `current` シンボリックリンクを公開する。PR または Issue を提出して [`omlx-extend/registry/microkernels.json`](../../../omlx-extend/registry/microkernels.json)（`sync_microkernels.sh`）へ登録し、[対応モデル](README.md)一覧へリポジトリリンクを掲載する。`oMLX-extend` と単体 `serve/ninfer-metal-serve --providers-dir` の双方が、統一 UMA 調停のもとでルート B サイドカーを `miv` と並列に自動検出・ホストする。

**ライセンス：** **ルート A** のメインライン PR は **[GPL-3.0](../../../LICENSE)** のもとで `miv/` にリンクされる（GPL-3.0、Apache-2.0、または MIT での提出を受理）。**ルート B** の並列サイドカーは `AF_UNIX` SPI v2 経由で通信するため任意のライセンスを選択できる。

---

## モデルファミリー一覧

| アーキテクチャファミリー | 代表モデル | ステータス | ルート |
|---|---|---|---|
| **Qwen Hybrid（3:1 GDN + GQA）** | Qwen3.5 / 3.6 / 3.8 Dense（`0.8B–27B`）& MoE（`35B-A3B`, `122B-A10B`）+ `DFlash2` / `MTP` | **出荷済み**（`miv/`） | ルート A（メインライン） |
| **Pure-Attention GQA + SwiGLU（Dense & MoE）** | Qwen2.5 / Qwen3, Llama 3 / 3.1 / 3.2 / 3.3, Mistral / Mixtral（`head_dim` 64/128/256、任意 QK-norm & 出力ゲート、`2..256` エキスパート） | **出荷済み**（`miv/`、`packer/ inspect-source` 検証済み） | ルート A（メインライン） |
| **Multi-Head Latent Attention（MLA）** | DeepSeek V3 / R1 / V3.2 ファミリー | PR 募集中 | ルート A / ルート B |
| **GeGLU / Softcap / Sliding-Window** | Gemma 2 / 3 / 4 ファミリー | PR 募集中 | ルート A |
| **カスタム MoE / ハイブリッドアーキテクチャ** | GLM-4/5, MiniMax, Mamba-2, コミュニティ量子化派生（`heretic-mlx`） | PR 募集中 | ルート A / ルート B |

---

## 4 ステップの実装・認証ループ

1. **対象 Mac のキャリブレーション（`Stage B: H0 + H1`）**: `omlx_m5_probe` / `H0` DMA スイープと `H1` オペレータスイープにより $B_{\text{DRAM}}$、$C_{\text{SLC}}$、$P_{\text{NAX}}$、および $I_{\text{ridge}}$ を実測し、すべての受入しきい値を実測シリコン定数へ正規化する。
2. **コールド DRAM マイクロプローブ先行（`~50–100` 行）**: 単体コールド DRAM プローブ（`working set >= 3–4 × C_SLC`、`>= 30` 回の直列バリア中央値）で計測する。純高速化 **`>= +10%–12%`** を満たすカーネルのみを採用し、負けた PSO は PR 作成前に削除する。
3. **サブレイヤープロファイリング & Apple10 4 層ゼロスピル監査**: `omlx_m5_hw_counter_probe` で GPU サブレイヤーをプロファイルし、`python3 scripts/verify_apple10_sram_spills.py --all` を実行する（グローバル TG SRAM `<= 16 KiB`、W4A8 TG SRAM `<= 10 KiB`、**AGX レジスタスピル `0 B`**、`MTL_SHADER_VALIDATION=1` クリーン）。
4. **5 ファイルの機械可読エビデンスパック提出**: `h0-capability.json`、`h1-calibration-<sku>.json`、`dim-a-f-bench.json`、`parity-report.json`（`0-ULP` + PPL + Multi-Needle NIAH）、および `otool-audit.txt`（Apple システムフレームワークのみ + CTest 出力）を含む `certification-evidence/<core-id>-<version>-<sku>/` を添付する。

---

## コントリビュータ & エージェント必読資料

- **[Silicon-Squeeze コア実装スキル](../../dim-guides/qwen-mxfp4-oq4e-silicon-squeeze-skill.md)** — コーディングエージェントへそのまま読み込めるベアシリコン `MTLGPUFamilyApple10+` 開発手法。
- **[コア認証基準](../../standards/core-certification-standard.md)** — Gate 1–4 の厳密な合格基準、Provider SPI v2 契約、Roofline しきい値、および Tier 1 / Tier 2 認証ルール。
- **[Apple M5 シリーズ最適化プレイブック](../../silicon-guides/m5-series-optimization-playbook.md)** — `32 KiB` スレッドグループ占有率計算、ユニファイドメモリ受入方程式、および Base / Pro / Max / Ultra スケーリング。
