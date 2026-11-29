[English](../../architecture.md) | [简体中文](../zh-CN/architecture.md) | [繁體中文](../zh-TW/architecture.md) | **日本語** | [한국어](../ko/architecture.md) | [Español](../es/architecture.md) | [Français](../fr/architecture.md) | [Deutsch](../de/architecture.md)

# アーキテクチャとマルチモデル共存設計

`ninfer-metal` はリポジトリを **6 つの独立したトップレベルプロダクト** — **`packer/`**、**`encoder/`**、**`miv/`**、**`serve/`**、**`miv-app/`**、および **`omlx-extend/`**（アップストリーム同期された `omlx/` を併設）— に分離し、すべてを単一の単一常駐 `.miv` v2/v2.1 ウェイトフォーマットと単一の純 C++20 / Objective-C++ / Metal 4 NAX & Dual-ANE ランタイム（`miv/`、`libomlx_m5_core_runtime.a`）へ収束させている。

---

## システムトポロジ（6 プロダクト & デュアルモードホスティング）

```mermaid
flowchart LR
    subgraph Prep["オフラインウェイトツール群 (Python)"]
        Packer["packer/m5_artifact.py<br/>二層互換性判定器 · NAX プリタイル<br/>MXFP4/NVFP4 ロスレストランスコード"]
        Encoder["encoder/m5_mivfp4_quantize.py<br/>SpinQuant · AWQ · FWHT-64<br/>GPTQ/LDLQ · Sim-A8 MACaQ"]
    end

    subgraph Desktop["単体デスクトップ (miv-app/)"]
        MivApp["MIV.app (SwiftUI macOS)<br/>内蔵コア · 量子化スタジオ · 評価"]
    end

    subgraph ServeHost["単体サーバー (serve/)"]
        Serve["ninfer-metal-serve (C++20)<br/>HTTP/SSE · Web UI (/) · BPE · Jinja<br/>&lt;think&gt; &amp; &lt;tool_call&gt; パーサ"]
        MultiHost["MultiModelHost + ProviderRegistry<br/>O(1) ルーティング · UMA 上限 · gpu_contended"]
        InProc["LocalEngineBackend (インプロセス)"]
        UdsClient["UdsSidecarBackend (SPI v2)"]
    end

    subgraph Host["oMLX-extend (omlx-extend/ + omlx/ v0.8.4)"]
        Router["O(1) 自動ルーター<br/>detect_adapted()"]
        Stock["Stock oMLX MLX<br/>(未変換モデルはそのまま維持)"]
        Enforcer["ProcessMemoryEnforcer<br/>&amp; EnginePool"]
    end

    subgraph Core["MIV コア (miv/ · MLX 非依存 · Python 非依存)"]
        Daemon["mseries_backendd<br/>AF_UNIX NDJSON RPC v2"]
        Runtime["libomlx_m5_core_runtime.a<br/>Tri-State NAX/QMV · Dual-ANE 2.0<br/>Sage2+MInf · CacheBlend · LoRA"]
    end

    subgraph PathB["ルート B マイクロカーネル (Providers/*/current/provider.json)"]
        SidecarB["外部 SPI v2 デーモン<br/>(MLA / Gemma / カスタムコア)"]
    end

    Packer -- ".miv v2/v2.1" --> Runtime
    Encoder -- "mivfp4 / mivfp4e" --> Packer
    MivApp -- "HTTP/SSE + ローカルツール" --> Serve
    Serve --> MultiHost
    MultiHost --> InProc --> Runtime
    MultiHost --> UdsClient -- "AF_UNIX SPI v2" --> SidecarB
    Router -- ".miv なし" --> Stock
    Router -- ".miv / 自動リパック" --> Daemon --> Runtime
    Router -- "ルート B マニフェスト" --> SidecarB
    Enforcer -- "memory_budget / trim_cache / hints" --> Daemon
    Enforcer --> SidecarB
```

---

## 1. オフラインウェイトパイプライン（`packer/` + `encoder/`）

- **`packer/m5_artifact.py`** は、`< 5 ms` のヘッダ専用 **二層互換性判定器**（`inspect-source`）、VLM 非テキストテンソル除去、単一常駐 NAX レーン／タイルパッキング（`oq_nax_lane_g64_v2`、`mx_nax_tiled_bk128_v1`、`mivfp4_nax_lane_g64_v2`、`direct_bf16_v1` / `direct_f16_v1`）、`DFlash2` / `MTP` バンドリング、および高速ロスレス `MXFP4` / `NVFP4` → `mivfp4_e2m1` トランスコードを実装する。
- **`encoder/m5_mivfp4_quantize.py`** は、`BF16` / `FP16` / `FP8` チェックポイントを `mivfp4`（`4.50 bpw`, `MIV_GAUSS_I8`）または `mivfp4e`（`~4.7 bpw`、敏感レイヤーを `oq_affine_q8_g64_bf16_v1` で保持）へ変換するハードウェア協調設計オフライン量子化を実装する：SpinQuant $R_1/R_2$（`DFlash2.fc` / `MTP.fc` への同期直交吸収付き）→ AWQ/DuQuant スムージング → Canonical Pad-on-Pack（`K % 64 == 0`）+ `FWHT-64` → 回転領域 GPTQ/LDLQ → Simulated-A8 `MACaQ`。既存の `oQ` チェックポイントは `[oq_requant_forbidden]` により明示的に保護され、`packer/` を介してネイティブ `oq_nax_lane_g64_v2` へロスレスにリパックされる。

---

## 2. トライステート Metal 4 NAX & Dual-ANE 2.0 コア（`miv/`）

1 つの `mmap` 常駐 `.miv` ウェイトファイルが、**実行時リタイリングなし（フットプリント `1.0×`）** かつ **レジスタスピル `0 B`**（3 TGs/core 維持のため W4A8 カーネルで TG SRAM `<= 10 KiB`）のまま、Apple M5 Ultra の 3 つのハードウェア領域すべてへ供給する：

1. **純粋デコード（`M = 1..2`、帯域律速 `992 GB/s`）**: コアレス `uint4` `SIMD QMV`（`pretiled_qmv_*_t1/m2`）が `pi64` / lane-v2 プレーンを直接読み込み、融合 RMSNorm と 2 段階 GPU Argmax を実行する。
2. **投機検証 & 小バッチ（`M = 4..16`）**: `BM=8` `W4A16` NAX（`SK=8`）が `T=1` デコードとの厳密な **`0-ULP` 一致** のもとで `Native MTP` および `DFlash2`（8-SIMDgroup ドラフトアテンションおよび `retain_frontier` リング KV 再利用付き）を駆動する。
3. **Prefill & 大バッチ（`M >= 32`、演算律速）**:
   - **ゼロ LUT / ゼロ DRAM `INT8×INT8` `W4A8` NAX**（M5 Ultra 実サブレイヤー `150–167 TF`、`0 B` スピル）：ゼロ平均 `mivfp4` により活性化和 `ra` バッファを完全に排除し（`8.50 KiB` SRAM）、`128t BM=64 SWI8` Mode B が中間活性化を DRAM に書き出すことなく Gate+Up+SwiGLU+FWHT-64+A8 を融合実行する。
   - **アテンション & コンテキストスタック**: `2-SG NAX Split-KV`（`0-ULP` `affine4_g128`, `0.5625 B/val`）、`Sage2`（`INT8` QK + `FP16` PV）、`MInference` 動的ブロックスパース性（`3.26×` 256K 高速化、`100%` NIAH）、`CacheBlend` 選択的 RAG 再計算、および `gdn_chunk_nax` WY 形式リニアアテンション。
   - **Dual-ANE 2.0 協調実行（`ane_dual_offload.mm`）**: ゼロ再変換抽出（非 FWHT `mivfp4` からの `0-ULP` 直接対称 `G=64 INT8` を含む）、`skip_ra` ゼロ平均アンパック、80 コアウェーブ整合分割（`17,408 -> 15,360 GPU + 2,048 Dual-ANE`）、Dense でのステージ横断非同期 `gdn_z` オーバーラップ、MoE での融合 `MoeSharedExpertFfn` オフロード、および ANE が GPU 単独スループットを下回らないよう保護する自己較正カナリアバイパス（`ane_cal_v3_p31`）。
   - **メモリ・プレフィックス再利用 & LoRA**: ダブルバッファ `ar_pipe_[2]` 付き `< 2 GiB` 安全 Compute ICB、`QwenUmaContinuation` 単一 CB GDN 状態スナップショット（`0.22–1.62 ms`）、`<think>` 対応プリデコード・ローリング UMA アンカー（10 ターンで `+0.02 MB`）、デュアルモード PEFT/`mlx-lm` LoRA（`merge` + `bypass` ホットスワップ）、および厳格な SKU 単位キャリブレーションプロファイル（`64-GPU` / `80-GPU`）。

---

## 3. 単体サーバー（`serve/`）& デスクトップアプリ（`miv-app/`）

- **`serve/ninfer-metal-serve`**: 単一の C++20 Mach-O バイナリ（`cpp-httplib`、`tomlplusplus`、`utf8proc` BPE トークナイザ、`llama-jinja` テンプレート、ストリーミング `<think>` & Qwen XML/JSON `<tool_call>` パーサ、`/` の内蔵 Web コンソール）。`ProviderRegistry` + `MultiModelHost` が単一の UMA 上限と `gpu_contended` スケジューリングのもと、1 つの HTTP ポート（デフォルト `8080`）上でインプロセス `miv` と外部ルート B SPI v2 デーモンを並列実行する。
- **`miv-app/`（`MIV.app`）**: `ninfer-metal-serve`、コンパイル済み `.metallib` シェーダ、リロケータブル Python モデルツール（HF/ModelScope ダウンロード、oQ + `MIVFP4`/`MIVFP4e` 量子化スタジオ、16 スイートのサンドボックス評価ベンチマーク）、およびサーバーテレメトリを 1 つの自己完結 `.app` バンドルへ統合した単体 SwiftUI macOS アプリ。

---

## 4. `oMLX-extend` Provider SPI v2 & UMA 共存（`omlx-extend/` + `omlx/`）

- **O(1) 自動ルーティング**: `detect_adapted(model_dir)` はサブプロセスを起動せず `< 1 ms` で `.miv` / `.omlxm5` 成果物（または自動リパック可能なチェックポイント）を判定する。未変換モデルは 100% Stock MLX に留まり、変換済みモデルも `external_engine: "stock"` によりいつでも Stock MLX へ戻せる。
- **UMA 協調制御（Protocol v2）**: `ProcessMemoryEnforcer` が厳格な `memory_budget_bytes` 上限（常駐 `lora_buffer_bytes` を含む）を強制し、モデル退避の前に未ピン留めプレフィックススラブの `<= 100 ms` `trim_cache` 解放を起動する。さらに MLX とサイドカーモデルが同時実行される際は `set_scheduler_hint(gpu_contended=true/false)` を送信して Prefill チャンクを制限する。各サイドカーはインスタンス専用の `AF_UNIX` ソケット経由で独立したプロセスグループ上で動作する。
- **アトミックホットアップデート**: リリースは `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/versions/<tag>/` 以下へ並列展開され、oMLX の Python 環境に一切触れずに `current` シンボリックリンクの POSIX アトミックリネームで切り替わる。

---

## 5. モノレポ・リリーストラック

| トラック | ディレクトリ | タグ形式 | ワークフロー |
|---|---|---|---|
| **コア + サーバー + ツール群** | `miv/`, `serve/`, `packer/`, `encoder/` | `miv-v0.05`（`<codename>-vX.YZ`） | [`.github/workflows/release-ninfer-metal.yml`](../../../.github/workflows/release-ninfer-metal.yml) |
| **oMLX-extend ホスト** | `omlx-extend/` + `omlx/` | `omlx-extend-vX.Y.Z` / `-mixN` | [`.github/workflows/sync-omlx-extend.yml`](../../../.github/workflows/sync-omlx-extend.yml) |
| **単体デスクトップアプリ** | `miv-app/` | `./miv-app/build-app.sh` | 単体 macOS `.app` バンドル |

---

## 詳細技術リファレンス

- [`v0.05` `mivfp4` / `mivfp4e` & Dual-ANE 2.0 仕様](../../roadmap/v0.05-mivfp4-native-plan.md)
- [ポーティングアーキテクチャ v2](../../backend/ninfer-m5-porting-architecture-v2.md) · [`.miv` 成果物フォーマット v1](../../backend/artifact-format-v1.md) · [ディスパッチ契約 v1](../../backend/dispatch-contract-v1.md)
- [ハードウェア・ソフトウェア境界 v1](../../foundations/hardware-software-boundaries-v1.md) · [コア認証基準](../../standards/core-certification-standard.md)
