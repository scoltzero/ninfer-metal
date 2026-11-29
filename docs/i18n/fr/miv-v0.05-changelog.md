[English](../../releases/miv-v0.05-changelog.md) | [简体中文](../zh-CN/miv-v0.05-changelog.md) | [繁體中文](../zh-TW/miv-v0.05-changelog.md) | [日本語](../ja/miv-v0.05-changelog.md) | [한국어](../ko/miv-v0.05-changelog.md) | [Español](../es/miv-v0.05-changelog.md) | **Français** | [Deutsch](../de/miv-v0.05-changelog.md)

# Notes de version `ninfer-metal` `miv-v0.05`

> **Cœur et serveur** : `ninfer-metal` `miv-v0.05` (`codename: miv` · `core_abi: 1` · `protocol_version: 2`)
> **Bureau autonome** : `MIV.app` (`miv-app/`, application macOS SwiftUI embarquant `ninfer-metal-serve`, outils modèles, studio de quantification et benchmarks)
> **Hôte compagnon** : `oMLX-extend` (`omlx-extend/` sur `jundot/omlx` `v0.8.4`)
> **Plateforme cible** : Apple M5 / M5 Pro / M5 Max / M5 Ultra (`MTLGPUFamilyApple10+` + Dual-ANE), macOS 27+

`miv-v0.05` réunit la **pile d'accélération de prefill Phase 3.1 `1K–256K`** (TTFT `256K` `3.26×` plus rapide, `150–167 TF` sur les sous-couches NAX en production, `0 B` de spills, `100%` Multi-Needle NIAH), l'**encodage 4 bits natif `mivfp4` / `mivfp4e` co-conçu avec le matériel et la co-exécution Dual-ANE 2.0**, l'application **SwiftUI autonome `MIV.app`**, la **prise en charge généralisée Attention pure GQA + MoE** ainsi qu'une **architecture racine propre en 6 produits** (`miv/`, `serve/`, `packer/`, `encoder/`, `miv-app/`, `omlx-extend/`).

---

## 1. Benchmarks mesurés sur Apple M5 Ultra (`80-GPU / 256 GiB`)

### 1.1 Accélération du décodage mono-flux et spéculatif `0-ULP`

![Accélération du décodage mono-flux et spéculatif 0-ULP](../../assets/charts/decode-speedup.svg)

- L'AR pur devance `oMLX 0.8.0` standard sur chaque format de poids : **`64.63 tok/s`** (`+14.5%`) sur `Qwen3.8-27B MXFP4`, **`54.03 tok/s`** (`+7.3%`) sur `27B oQ4e` et **`216.44 tok/s`** (`+23.7%`) sur `Qwen3.6-35B-A3B MXFP4`.
- Le décodage spéculatif porte les flux de code `27B` à **`186.74 tok/s`** (`DFlash2`, `2.89×` AR) et **`140.48 tok/s`** (`Native MTP`, `+36.0%` par rapport à oMLX MTP à `103.28 tok/s`) avec parité `128/128` `0-ULP`.

### 1.2 Accélération du prefill à froid `1K → 256K` (Acceptation matériel réel Phase 3.1)

![Débit de prefill à froid de 1K à 256K et accélération du TTFT à 256K](../../assets/charts/prefill-scaling.svg)

- **`B1_swar` MXFP4 zéro-LUT + Mode B `128t BM=64 SWI8` zéro-DRAM** : Supprime les liaisons hôte `mxfp4_lut` et le trafic DRAM SwiGLU intermédiaire (`-4.56 GiB/chunk`), portant le débit NAX réel sur 64 couches à `T=16K` à **`166.9 TF`** QKV / **`161.5 TF`** SwiGLU Mode B / **`155.2 TF`** Down sur `oQ4e`, et **`154.5 TF`** QKV / **`150.1 TF`** SwiGLU Mode B sur `MXFP4` (`0 B` de spills de registres).
- **`Qwen3.8-27B-oQ4e-mtp` (`model.v2.miv`)** : Atteint **`2,831.7 tok/s`** (`11.53 s`) à `32K` et **`106.65 s` (`2,456.8 tok/s`, `246.2 eff. TF`)** à `256K` — **`3.26×`** plus rapide que `v0.03 BF16` (`347.23 s`), pic UMA `23.29 GiB`.
- **`Qwen3.8-27B-mxfp4` (`model.v2.miv`)** : Atteint **`2,715.4 tok/s`** (`12.02 s`) à `32K` et **`110.52 s` (`2,370.9 tok/s`)** à `256K` — **`3.20×`** plus rapide que `v0.03 BF16` (`353.84 s`), pic UMA `19.35 GiB`.
- **Précision et rappel** : **`192/192` (`100.0%`)** en Multi-Needle NIAH simultané `10%/50%/90%` sur tous les paliers `1K–256K`, avec PPL teacher-forced exacte au bit près à `4K`/`16K` et `24/24` (`100%`) en QA RAG multi-sauts `CacheBlend`. Tableau complet dans la [Matrice d'acceptation Phase 3.1](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md).

### 1.3 Montée en charge en concurrence multi-utilisateurs (`B/C = 1..8`)

![Montée en charge du débit agrégé en concurrence multi-utilisateurs](../../assets/charts/concurrency-scaling.svg)

- À `B=4`, `27B` atteint **`500.57 tok/s`** (`oQ4e DFlash2`), **`496.60 tok/s`** (`MXFP4 DFlash2`) et **`434.92 tok/s`** (`oQ4e MTP`) — **`2.93×–3.83×`** oMLX standard avec parité `128/128 × B` `0-ULP`.
- `Qwen3.6-35B-A3B` monte à **`846.29 tok/s`** sur fenêtre (`794.39 tok/s` bout en bout) à `B=8` en AR pur (`+52.6%` vs oMLX, TTFT `4.16×` plus rapide).

### 1.4 Stabilité en contexte long (`2K → 64K`) et réutilisation UMA glissante multi-tours

![Stabilité du décodage en contexte long de 2K à 64K et empreinte UMA affine4_g128](../../assets/charts/long-context-curve.svg)

![Réutilisation glissante de préfixes sur chat court multi-tours et mémoire stable du tour 1 au tour 10](../../assets/charts/multiturn-rolling.svg)

- `affine4_g128` réduit le cache KV `64K` de **`71.8%`** (`4.00 → 1.13 GiB`), maintient un pic UMA propre à `64K` de **`15.69 GiB`** (`-3.44 GiB` vs oMLX) et soutient `58.92 tok/s` en AR (baisse de `-4.1%` de `2K → 64K`) et `139.70 tok/s` en `DFlash2` sur texte réel (`0-ULP`).
- La réutilisation glissante de préfixes UMA (taux de succès `> 92%`) associée aux ancres de pré-décodage sensibles à `<think>` limite la croissance UMA sur 10 tours à **`+0.02 MB`** (`0` éviction) et réduit le TTFT dès le tour 2 sur `20K` avec `<think>` de `~9.7 s` à **`~0.25–0.30 s`**.

---

## 2. Jalons d'ingénierie majeurs inclus dans `miv-v0.05`

1. **Encodage matériel d'abord `mivfp4` / `mivfp4e` et noyaux tri-état** :
   - Dictionnaire bimode `4.50 bpw` (`mivfp4_e2m1_g64_s16_v1` pour le transcodage sans perte `MXFP4`/`NVFP4` ; `mivfp4_gauss_g64_s16_v1` pour SpinQuant + AWQ + `FWHT-64` + GPTQ/LDLQ + Simulated-A8 `MACaQ` depuis `BF16`/`FP16`/`FP8`), plus `mivfp4e` (`~4.7 bpw`) promouvant les couches sensibles en `oq_affine_q8_g64_bf16_v1`.
   - L'encodage symétrique à moyenne nulle supprime les tampons de somme d'activation `ra` (`8.50 KiB` de SRAM TG W4A8), achemine QMV `M=1..2` / `W4A16` NAX `0-ULP` `M=4..16` / `W4A8` NAX `M>=32` depuis un unique fichier `.miv`, et applique `[oq_requant_forbidden]` pour conserver les modèles `oQ` sur `oq_nax_lane_g64_v2` natif.
2. **Co-exécution Dual-ANE 2.0** :
   - Extraction directe `0-ULP` symétrique `G=64 INT8` pour `mivfp4` sans FWHT, décompression à moyenne nulle `skip_ra`, découpage calé sur les vagues 80 cœurs (`17,408 -> 15,360 GPU + 2,048 Dual-ANE`), recouvrement asynchrone inter-étages `gdn_z` sur Dense, déchargement fusionné `MoeSharedExpertFfn` sur MoE, garde canari `ane_cal_v3_p31` et préréglage en un clic **Full Speed (GPU + ANE)** dans `MIV.app` et `oMLX-extend`.
3. **`MIV.app` autonome (`miv-app/`) et séparation racine en 6 produits** :
   - Livraison de `MIV.app` en SwiftUI natif avec `ninfer-metal-serve` intégré, tableau de bord web embarqué, studio de quantification (`oQ` + `MIVFP4`/`MIVFP4e`) et benchmarks sur 16 suites.
   - Séparation propre du dépôt racine en `miv/`, `serve/`, `packer/`, `encoder/`, `miv-app/` et `omlx-extend/` (aux côtés d'`omlx/` upstream).
4. **Capacité universelle et LoRA bimode** :
   - Exécution généralisée `pure_gqa_swiglu` Dense & MoE (`head_dim` 64/128/256, `2..256` experts, `q_norm`/`k_norm` optionnels, `attn_output_gate`, `shared_expert`, `lm_head` lié, suppression VLM) adossée à `packer/m5_artifact.py inspect-source` en `< 5 ms`.
   - LoRA natif HF PEFT & `mlx-lm` (`merge` : fusion NAX au chargement + `bypass` : échange à chaud `BF16` à l'exécution via `reload_lora`).

---

## 3. Vérifications et audits

- **Audit Apple10 4 couches SRAM et spills de registres** : `15/15` bibliothèques `.metallib`, `2,656/2,656` PSO inspectés sur AGX (`icb=0` & `icb=1`), SRAM TG max W4A8 `10,000 B <= 10,240 B`, **`max_spill_bytes = 0 B`**, test smoke en direct `MTL_SHADER_VALIDATION=1` PASS.
- **Audit `otool -L` pour Mac vierge** : Tous les binaires (`ninfer-metal-serve`, `mseries_backendd`, `m5rt_runner`, sondes) se lient exclusivement aux frameworks système Apple (`CoreFoundation`, `Foundation`, `IOKit`, `Metal`) et aux bibliothèques dynamiques système (`libc++.1`, `libSystem.B`, `libobjc.A`).
- **Versions antérieures** : [Notes de version `miv-v0.02`](../../releases/miv-v0.02-changelog.md) · [Notes de version `miv-v0.01`](miv-v0.01-changelog.md).
