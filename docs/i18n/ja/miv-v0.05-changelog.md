[English](../../releases/miv-v0.05-changelog.md) | [简体中文](../zh-CN/miv-v0.05-changelog.md) | [繁體中文](../zh-TW/miv-v0.05-changelog.md) | **日本語** | [한국어](../ko/miv-v0.05-changelog.md) | [Español](../es/miv-v0.05-changelog.md) | [Français](../fr/miv-v0.05-changelog.md) | [Deutsch](../de/miv-v0.05-changelog.md)

# `ninfer-metal` `miv-v0.05` リリースノート

> **コア & サーバー**: `ninfer-metal` `miv-v0.05`（`codename: miv` · `core_abi: 1` · `protocol_version: 2`）
> **単体デスクトップ**: `MIV.app`（`miv-app/`、`ninfer-metal-serve`・モデルツール・量子化スタジオ・ベンチマークを同梱する SwiftUI macOS アプリ）
> **コンパニオンホスト**: `oMLX-extend`（`jundot/omlx` `v0.8.4` 上の `omlx-extend/`）
> **対象プラットフォーム**: Apple M5 / M5 Pro / M5 Max / M5 Ultra（`MTLGPUFamilyApple10+` + Dual-ANE）、macOS 27+

`miv-v0.05` は、**Phase 3.1 `1K–256K` Prefill 高速化スタック**（`256K` TTFT `3.26×` 高速化、実 NAX サブレイヤー `150–167 TF`、`0 B` スピル、`100%` Multi-Needle NIAH）、**ネイティブ `mivfp4` / `mivfp4e` ハードウェア協調設計 4-bit エンコーディング & Dual-ANE 2.0 協調実行**、**単体 SwiftUI `MIV.app`**、**汎用 Pure-Attention GQA + MoE 対応**、および **クリーンな 6 プロダクト構成のルートリポジトリ設計**（`miv/`、`serve/`、`packer/`、`encoder/`、`miv-app/`、`omlx-extend/`）を統合したリリースである。

---

## 1. Apple M5 Ultra（`80-GPU / 256 GiB`）実測ベンチマーク

### 1.1 シングルストリームデコード & `0-ULP` 投機高速化

![シングルストリームデコードおよび 0-ULP 投機デコードの高速化](../../assets/charts/decode-speedup.svg)

- 純粋 AR デコードでは全ウェイトフォーマットで標準 `oMLX 0.8.0` を上回る：`Qwen3.8-27B MXFP4` で **`64.63 tok/s`**（`+14.5%`）、`27B oQ4e` で **`54.03 tok/s`**（`+7.3%`）、`Qwen3.6-35B-A3B MXFP4` で **`216.44 tok/s`**（`+23.7%`）。
- 投機デコードにより `27B` コーディングストリームは `128/128` `0-ULP` 一致を維持したまま **`186.74 tok/s`**（`DFlash2`、AR 比 `2.89×`）および **`140.48 tok/s`**（`Native MTP`、oMLX MTP `103.28 tok/s` 比 `+36.0%`）へ到達。

### 1.2 `1K → 256K` コールド Prefill 高速化（Phase 3.1 実機受入）

![1K から 256K コールド Prefill スループットおよび 256K TTFT 高速化](../../assets/charts/prefill-scaling.svg)

- **ゼロ LUT `B1_swar` MXFP4 + ゼロ DRAM `128t BM=64 SWI8` Mode B**: ホスト側の `mxfp4_lut` バインドと中間 SwiGLU の DRAM トラフィック（`-4.56 GiB/chunk`）を排除し、64 層実働 `T=16K` NAX スループットを `oQ4e` で QKV **`166.9 TF`** / Mode-B SwiGLU **`161.5 TF`** / Down **`155.2 TF`**、`MXFP4` で QKV **`154.5 TF`** / Mode-B SwiGLU **`150.1 TF`**（レジスタスピル `0 B`）まで引き上げた。
- **`Qwen3.8-27B-oQ4e-mtp`（`model.v2.miv`）**: `32K` で **`2,831.7 tok/s`**（`11.53 s`）、`256K` で **`106.65 s`（`2,456.8 tok/s`、`246.2 eff. TF`）** を達成 — `v0.03 BF16`（`347.23 s`）比 **`3.26×`** 高速、ピーク UMA `23.29 GiB`。
- **`Qwen3.8-27B-mxfp4`（`model.v2.miv`）**: `32K` で **`2,715.4 tok/s`**（`12.02 s`）、`256K` で **`110.52 s`（`2,370.9 tok/s`）** を達成 — `v0.03 BF16`（`353.84 s`）比 **`3.20×`** 高速、ピーク UMA `19.35 GiB`。
- **精度 & 想起率**: 全 `1K–256K` ティアの `10%/50%/90%` 同時 Multi-Needle NIAH で **`192/192`（`100.0%`）**、`4K`/`16K` Teacher-Forced PPL でビット完全一致、マルチホップ `CacheBlend` RAG QA で `24/24`（`100%`）を達成。全計測表は [Phase 3.1 受入マトリクス](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md) を参照。

### 1.3 マルチユーザー並列スケーリング（`B/C = 1..8`）

![マルチユーザー並列スケーリングにおける合計スループット](../../assets/charts/concurrency-scaling.svg)

- `B=4` において、`27B` は `128/128 × B` の `0-ULP` 一致を維持しながら **`500.57 tok/s`**（`oQ4e DFlash2`）、**`496.60 tok/s`**（`MXFP4 DFlash2`）、および **`434.92 tok/s`**（`oQ4e MTP`）を達成 — 標準 oMLX 比 **`2.93×–3.83×`**。
- `Qwen3.6-35B-A3B` は `B=8` 純粋 AR でウィンドウ **`846.29 tok/s`**（E2E `794.39 tok/s`）までスケール（oMLX 比 `+52.6%`、TTFT `4.16×` 高速化）。

### 1.4 長コンテキスト安定性（`2K → 64K`）& マルチターン・ローリング UMA 再利用

![長コンテキスト 2K から 64K デコード安定性および affine4_g128 UMA フットプリント](../../assets/charts/long-context-curve.svg)

![マルチターン短文チャットのローリングプレフィックス再利用および Turn 1 から Turn 10 の平坦メモリ](../../assets/charts/multiturn-rolling.svg)

- `affine4_g128` は `64K` KV キャッシュを **`71.8%`** 削減し（`4.00 → 1.13 GiB`）、クリーンな `64K` ピーク UMA を **`15.69 GiB`**（oMLX 比 `-3.44 GiB`）に抑えつつ、`58.92 tok/s` AR（`2K → 64K` の低下は `-4.1%`）と実テキスト `DFlash2` `139.70 tok/s`（`0-ULP`）を維持。
- ローリング UMA プレフィックス再利用（ヒット率 `> 92%`）および `<think>` 対応プリデコードアンカーにより、10 ターンにわたる UMA 増加を **`+0.02 MB`**（退避 `0` 回）に抑え、`20K` `<think>` Turn 2 以降の TTFT を `~9.7 s` から **`~0.25–0.30 s`** へ短縮。

---

## 2. `miv-v0.05` に含まれる主要エンジニアリングマイルストーン

1. **`mivfp4` / `mivfp4e` ハードウェアファースト・エンコーディング & トライステートカーネル**:
   - デュアルモード `4.50 bpw` コードブック（ロスレス `MXFP4`/`NVFP4` トランスコード用の `mivfp4_e2m1_g64_s16_v1`、`BF16`/`FP16`/`FP8` からの SpinQuant + AWQ + `FWHT-64` + GPTQ/LDLQ + Simulated-A8 `MACaQ` 用 `mivfp4_gauss_g64_s16_v1`）、および敏感レイヤーを `oq_affine_q8_g64_bf16_v1` へ昇格させる `mivfp4e`（`~4.7 bpw`）。
   - ゼロ平均対称エンコーディングにより活性化和 `ra` バッファを撤廃（W4A8 TG SRAM `8.50 KiB`）し、単一の `.miv` ファイルから `M=1..2` QMV / `M=4..16` `0-ULP` `W4A16` NAX / `M>=32` `W4A8` NAX を切り替えるとともに、`[oq_requant_forbidden]` により `oQ` モデルをネイティブ `oq_nax_lane_g64_v2` 上に維持する。
2. **Dual-ANE 2.0 協調実行**:
   - 非 FWHT `mivfp4` からの直接 `0-ULP` 対称 `G=64 INT8` 抽出、`skip_ra` ゼロ平均アンパック、80 コアウェーブ整合分割（`17,408 -> 15,360 GPU + 2,048 Dual-ANE`）、Dense でのステージ横断非同期 `gdn_z` オーバーラップ、MoE での融合 `MoeSharedExpertFfn` オフロード、`ane_cal_v3_p31` カナリアガード、および `MIV.app` & `oMLX-extend` でのワンクリック **Full Speed (GPU + ANE)** プリセット。
3. **単体 `MIV.app`（`miv-app/`）& 6 プロダクト構成へのルート分割**:
   - `ninfer-metal-serve`、内蔵 Web ダッシュボード、量子化スタジオ（`oQ` + `MIVFP4`/`MIVFP4e`）、16 スイートのベンチマークを同梱するネイティブ SwiftUI `MIV.app` を出荷。
   - ルートリポジトリを `miv/`、`serve/`、`packer/`、`encoder/`、`miv-app/`、`omlx-extend/`（アップストリーム `omlx/` を併設）へクリーンに分離。
4. **汎用アーキテクチャ対応 & デュアルモード LoRA**:
   - `< 5 ms` の `packer/m5_artifact.py inspect-source` に裏打ちされた汎用 `pure_gqa_swiglu` Dense & MoE 実行（`head_dim` 64/128/256、`2..256` エキスパート、任意 `q_norm`/`k_norm`、`attn_output_gate`、`shared_expert`、共有 `lm_head`、VLM 除去）。
   - ネイティブ HF PEFT & `mlx-lm` LoRA（ロード時 NAX 融合 `merge` + `reload_lora` による実行時 `BF16` ホットスワップ `bypass`）。

---

## 3. 検証 & 監査結果

- **Apple10 4 層 SRAM & レジスタスピル監査**: `15/15` `.metallib` ライブラリ、`2,656/2,656` AGX 検査済み PSO（`icb=0` & `icb=1`）、W4A8 最大 TG SRAM `10,000 B <= 10,240 B`、**`max_spill_bytes = 0 B`**、`MTL_SHADER_VALIDATION=1` 実機スモークテスト PASS。
- **クリーン Mac `otool -L` 監査**: 全バイナリ（`ninfer-metal-serve`、`mseries_backendd`、`m5rt_runner`、プローブ群）が Apple システムフレームワーク（`CoreFoundation`、`Foundation`、`IOKit`、`Metal`）およびシステム dylib（`libc++.1`、`libSystem.B`、`libobjc.A`）のみに厳密リンク。
- **過去のリリース**: [`miv-v0.02` リリースノート](../../releases/miv-v0.02-changelog.md) · [`miv-v0.01` リリースノート](miv-v0.01-changelog.md)。
