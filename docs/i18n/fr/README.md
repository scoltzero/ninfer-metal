<p align="center"><img src="../../assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>Suite d'inférence LLM native Metal 4 NAX, Compute ICB &amp; Dual-ANE pour Apple M5+ (nom de code du cœur : <code>miv</code>)</strong>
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

[English](../../../README.md) | [简体中文](../zh-CN/README.md) | [繁體中文](../zh-TW/README.md) | [日本語](../ja/README.md) | [한국어](../ko/README.md) | [Español](../es/README.md) | **Français** | [Deutsch](../de/README.md)

</div>

---

**`ninfer-metal`** est une suite d'inférence LLM en pur C++20 / Objective-C++ / Metal 4 conçue pour Apple Silicon avec **Neural Accelerators (NAX)**, **Compute ICB** et **Dual-ANE** matériels (`M5 / M5 Pro / M5 Max / M5 Ultra`, `MTLGPUFamilyApple10+`, `macOS 27+`).

- **Zéro Python, zéro runtime MLX (`miv/` + `serve/`)** : Livre des binaires Mach-O prêts pour un Mac vierge (`ninfer-metal-serve`, `mseries_backendd`, `m5rt_runner` et sondes matérielles) ainsi que des shaders Metal 4 `.metallib` précompilés, liés uniquement aux frameworks système Apple — aucune dépendance d'exécution Xcode, Python ou Homebrew.
- **Application macOS autonome (`miv-app/`, livrée)** : Application SwiftUI native **`MIV.app`** embarquant `ninfer-metal-serve`, une console web hors ligne sur `/`, un téléchargeur de modèles, un studio de quantification oQ et `MIVFP4`/`MIVFP4e`, des benchmarks de précision et de contexte en bac à sable ainsi que des profils de connexion client en un clic — prête à être compilée et lancée indépendamment sans installer oMLX ni Python.
- **Serveur OpenAI autonome (`serve/`)** : Un unique binaire C++20 (`ninfer-metal-serve`) hébergeant `miv` in-process et des microkernels SPI v2 Voie B en parallèle sur un même port HTTP/SSE (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`), avec tokenizer BPE en C++, modèles de chat Jinja, séparation `<think>` vers `reasoning_content` et parsing XML/JSON `<tool_call>` de Qwen.
- **Moteur NAX tri-état à copie unique et pile de prefill `256K`** : Le pré-tuilage hors ligne `.miv` v2/v2.1 alimente le `SIMD QMV` coalescé (`M=1..2`), la vérification spéculative `W4A16` `0-ULP` (`M=4..16`, `Native MTP` / `DFlash2`) et le prefill NAX `INT8×INT8` `W4A8` (`M>=32`, `150–167 TF`, `0 B` de spills) + `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0 à partir d'une seule copie résidente des poids (`1.0×`), avec cache KV `affine4_g128`, réutilisation glissante de préfixes UMA sensible à `<think>` et LoRA bimode (`merge`/`bypass`).
- **Coexistence directe avec `oMLX-extend` (`omlx-extend/` + `omlx/`)** : Étend `jundot/omlx` upstream (`v0.8.4`) avec **`miv Core Backend`** via un sidecar `AF_UNIX` Provider SPI v2 — les modèles `.miv` adaptés sont routés automatiquement en O(1), les modèles non adaptés restent intacts sur Stock MLX et les modèles sidecar + MLX partagent l'UMA sous un budget mémoire unifié.

### Organisation du dépôt (6 livrables séparés)

| Répertoire | Livrable | Responsabilité |
|---|---|---|
| [`miv/`](../../../miv/) | **Cœur MIV** | Runtime pur C++20 / ObjC++ / Metal 4 NAX & Dual-ANE (`libomlx_m5_core_runtime.a`), noyaux `.metallib`, démon SPI v2 `mseries_backendd`, `m5rt_runner` |
| [`serve/`](../../../serve/) | **Serveur autonome** | Serveur HTTP/SSE OpenAI natif C++20 (`ninfer-metal-serve`), interface web embarquée (`/`), configuration partagée `ninfer-metal.toml`, lancement 1 clic `start_ninfer_serve.sh` |
| [`packer/`](../../../packer/) | **Empaqueteur d'artefacts et détecteur** | Empaqueteur de conteneurs `.miv` v2/v2.1, reconditionneur hors ligne de voies/tuiles NAX et détecteur de compatibilité source à deux couches en `< 5 ms` (`m5_artifact.py`) |
| [`encoder/`](../../../encoder/) | **Encodeur MIVFP4 / MIVFP4e** | Quantificateur hors ligne en 5 étapes co-conçu avec le matériel (SpinQuant + AWQ + FWHT-64 + GPTQ/LDLQ + Simulated-A8 MACaQ) et transcodeur sans perte `MXFP4`/`NVFP4` (`m5_mivfp4_quantize.py`) |
| [`miv-app/`](../../../miv-app/) | **Application de bureau MIV** | Application macOS SwiftUI autonome (`MIV.app`) intégrant `ninfer-metal-serve`, outils modèles, studio de quantification et benchmarks d'évaluation |
| [`omlx-extend/`](../../../omlx-extend/) | **Couche applicative oMLX-extend** | Surcouche légère Provider SPI v2, scripts de synchronisation 3-way avec `jundot/omlx` upstream (`omlx/`), générateur DMG et registre de microkernels |

---

## Aperçu des performances

![Accélération du décodage mono-flux et spéculatif 0-ULP](../../assets/charts/decode-speedup.svg)

![Débit de prefill à froid de 1K à 256K et accélération du TTFT à 256K](../../assets/charts/prefill-scaling.svg)

![Montée en charge du débit agrégé en concurrence multi-utilisateurs](../../assets/charts/concurrency-scaling.svg)

Mesuré sur matériel physique Apple M5 Ultra (`80-GPU / 256 GiB` et `64-GPU / 96 GiB`) dans des sous-processus propres et isolés :
- **Décodage et spéculatif `0-ULP`** : `Qwen3.8-27B` atteint **`186.74 tok/s`** (`DFlash2`, `2.89×` AR) et **`140.48 tok/s`** (`Native MTP`, `+36.0%` vs oMLX standard) ; `Qwen3.6-35B-A3B` atteint **`216.44 tok/s`** en AR pur (`+23.7%`) et **`846.29 tok/s`** à `B=8` (`+52.6%`) ; `27B` à `B=4` en `DFlash2` atteint **`500.57 tok/s`** (`3.37×–3.83×` oMLX).
- **Prefill à froid `1K–256K` (Phase 3.1)** : `W4A8 + Sage2 + MInference` maintient **`2,832 tok/s`** (`oQ4e`) / **`2,715 tok/s`** (`MXFP4`) à `32K` et achève un **prefill à froid `256K` en `106.7 s` (`2,457 tok/s`) / `110.5 s` (`2,371 tok/s`)** — **`3.20×–3.26×`** plus rapide que `v0.03 BF16`, avec **`192/192` (`100%`) au test Multi-Needle NIAH** et `0 B` de spills de registres sur `2,656` PSO audités.
- Les cinq graphiques (dont la stabilité à `64K` et la mémoire UMA glissante constante sur plusieurs tours) ainsi que les tableaux matériels complets figurent dans les **[Notes de version `miv-v0.05`](miv-v0.05-changelog.md)** et la **[Matrice d'acceptation Phase 3.1 `1K–256K`](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md)**.

---

## Modèles pris en charge, Packer, Encoder et Microkernels

### 1. Empaqueteur et détecteur de compatibilité ([`packer/m5_artifact.py`](../../../packer/README.md))

Avant d'empaqueter ou de charger un checkpoint, le **détecteur de compatibilité à deux couches en O(1)** intégré (`inspect-source`, `< 5 ms`, lecture d'en-têtes uniquement sans lecture des poids) indique directement si un modèle est pris en charge et pourquoi :
- **Couche 1 (Porte de capacité du graphe)** : Valide la topologie, `head_dim`, les paramètres GDN / GQA, la géométrie MoE, les `q_norm`/`k_norm` optionnels, la porte de sortie d'attention optionnelle et le `lm_head` lié.
- **Couche 2 (Planificateur de reconditionnement par tenseur)** : Inspecte le format de quantification de chaque tenseur de poids, retire automatiquement les tours VLM non textuelles (`visual.*`, `vision_tower.*`, `audio_tower.*`, etc.) et émet des diagnostics `blocker_code` précis pour les schémas non pris en charge (ex. `.qweight` AWQ/GPTQ ou MLA).

| Famille de poids source | Formats pris en charge | Disposition NAX empaquetée `.miv` v2/v2.1 | Notes |
|---|---|---|---|
| **Série Affine `oQ`** | `q3`, `q4`, `q5`, `q6`, `q8` (`g64` / `g128`, incl. mixtes `oQ4e` & `affine8`) | `oq_nax_lane_g64_v2` / `oq_nax_lane_g128_v2` (compat `oq_nax_tiled_g64_v1`) | Disposition par voies NAX zéro-copie ; prefill natif `W4A8` `161–167 TF` + décodage exact `W4A16` |
| **Série `MXFP4`** | MLX `MXFP4` & `compressed-tensors` `mxfp4-pack-quantized` (`E2M1 × UE8M0`, `g32`) | `mx_nax_tiled_bk128_v1` (ou transcodage sans perte vers `mivfp4_e2m1`) | Prefill natif `W4A8` `150–155 TF` + décodage `0-ULP` ; prend en charge les modèles mixtes `MXFP4 + affine8` par couche |
| **Pleine précision** | `BF16`, `FP16` (et mixtes par tenseur `BF16`/`FP16` + quantifiés) | `direct_bf16_v1` / `direct_f16_v1` | Empaquetage direct sans perte pour checkpoints non quantifiés ou poids brouillons `DFlash2` |
| **`MIVFP4` / `MIVFP4e` natif** | `mivfp4_e2m1_g64_s16_v1`, `mivfp4_gauss_g64_s16_v1` (`+ q8_lane_v2`) | `mivfp4_nax_lane_g64_v2` / `mivfp4_expert_nax_lane_g64_v2` | Copie unique `4.50 bpw` / `~4.7 bpw`, Canonical Pad-on-Pack (`K % 64 == 0`), surcharge de zéro-point `ra` nulle (`0`) |
| **Spéculatif compagnon** | `DFlash2DraftModel` (`BF16`), têtes `MTP` intégrées | `.miv` natif (`extract-mtp` / `bundle-mtp`) | Co-reconditionné aux côtés des checkpoints cibles |

### 2. Encodeur et routage des formats source ([`encoder/m5_mivfp4_quantize.py`](../../../encoder/README.md))

L'encodeur hors ligne inclut un classifieur source par en-têtes uniquement (`classify_mivfp4_source`) qui impose un routage optimal parmi les formats de poids courants :

| Format source | Politique de l'encodeur | Artefact de sortie | Pourquoi |
|---|---|---|---|
| **`MXFP4` / `NVFP4`** | **Transcodage sans perte / haute fidélité** (`transcode-mivfp4`) | `mivfp4_e2m1_g64_s16_v1` (`4.50 bpw`) | Replie les sous-échelles `G=16` directement en espace entier (`>99.8%` de blocs `0-ULP` sur `MXFP4`, transfert haute fidélité `g16 E4M3` sur `NVFP4`) en quelques secondes |
| **Série `oQ` (`oQ3–oQ8` / `oQ4e`)** | **Conversion secondaire interdite** (`[oq_requant_forbidden]`) | **Recommandé : reconditionnement `miv` natif via `packer/`** (`oq_nax_lane_g64_v2`) | Les poids `oQ` s'exécutent déjà nativement à `161–167 TF` INT8×INT8 dans `miv/` ; la requantification 4 bits avec perte est bloquée dans l'interface et la CLI par défaut (autorisée uniquement comme modèle auxiliaire de sensibilité 4× moins gourmand en mémoire) |
| **`BF16` / `FP16` / `FP8`** | **Quantification et reconditionnement complet en 5 étapes** (ou reconditionnement sans perte `BF16`/`FP16` via `packer/`) | `mivfp4` (`4.50 bpw`, `MIV_GAUSS_I8`) ou `mivfp4e` (`~4.7 bpw`, mixte `+ q8_lane_v2`) | Exécute hors ligne SpinQuant $R_1/R_2$ (avec absorption synchronisée de `DFlash2.fc` / `MTP.fc`) → lissage AWQ/DuQuant → Pad-on-Pack + `FWHT-64` → GPTQ/LDLQ → Simulated-A8 `MACaQ` |

### 3. Familles de modèles prises en charge par le cœur `miv` et catalogue de microkernels

`miv/` ne repose plus sur une liste blanche rigide de `model_type` ; tout checkpoint passant `packer/m5_artifact.py inspect-source` et `QwenForward::supports_config` s'exécute nativement sur Metal 4 NAX :

| Famille de modèles / Topologie | Variantes et géométrie prises en charge | Formats | Mode | Crédit / Source |
|---|---|---|---|---|
| **Qwen3.5 / 3.6 / 3.8 Hybride Dense** (`gdn_hybrid_gqa`) | `0.8B – 27B`, GDN 3:1 + GQA, `Native MTP` et `DFlash2` optionnels, extraction texte VLM | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | Voie A (Mainline) | cœur `ninfer-metal` |
| **Qwen3.5 / 3.6 / 3.8 Hybride MoE** (`gdn_hybrid_gqa` + MoE) | `35B-A3B`, `122B-A10B` (`256×8` + expert partagé), `DFlash2` / `MTP` | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | Voie A (Mainline) | cœur `ninfer-metal` |
| **Attention pure universelle GQA + SwiGLU** (`pure_gqa_swiglu`) | Dense & MoE (`2..256` experts, `top-1..8`, expert partagé optionnel) ; ex. **Qwen2.5 / Qwen3, Llama 3/3.1/3.2/3.3, Mistral / Mixtral** (`head_dim` `64/128/256`, `q_norm`/`k_norm` optionnels, `attn_output_gate` optionnelle, `lm_head` lié) | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | Voie A (Mainline) | cœur `ninfer-metal` |
| **Modèles brouillons spéculatifs** (`dflash2_draft`, `MTP`) | `DFlash2DraftModel` (écosystème Qwen3.5–3.8 de 0.8B à 122B) et `MTP` intégré | `BF16`, `oQ`, `MXFP4`, `MIVFP4` | Voie A (Mainline) | cœur `ninfer-metal` |
| *DeepSeek MLA, Gemma (GeGLU/Softcap), GLM, MiniMax, routeurs personnalisés* | *Opérateurs spécifiques à l'architecture* | *Ouvert* | Voie A / Voie B | **[Rejoindre Microkernel Foundry →](microkernel-foundry.md)** |

Contributeurs et agents de code peuvent enrichir ce catalogue via **[Microkernel Foundry](microkernel-foundry.md)** (PR Mainline Voie A avec crédit contributeur, ou sidecar SPI v2 parallèle Voie B enregistré dans [`omlx-extend/registry/microkernels.json`](../../../omlx-extend/registry/microkernels.json)).

---

## Démarrage rapide

### 1. Compiler le cœur `miv/` et le serveur autonome `serve/` (zéro MLX / zéro Python)

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOMLX_M5_BUILD_NAX_METALLIB=ON \
  -DOMLX_M5_BUILD_MLX_LEGACY_SMOKE=OFF \
  -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release
```

### 2. Inspecter, empaqueter ou encoder un modèle

```bash
# Vérifier la compatibilité en < 5 ms
python3 packer/m5_artifact.py inspect-source --source /path/to/model --json

# Reconditionner oQ / MXFP4 / BF16 / FP16 en .miv v2
python3 packer/m5_artifact.py convert --source /path/to/model --output /path/to/model/model.miv --source-repo org/model --nax-pretile

# Ou quantifier BF16 / FP16 / FP8 en mivfp4e (ou transcoder MXFP4 / NVFP4)
python3 encoder/m5_mivfp4_quantize.py --source /path/to/bf16-or-fp8 --output-dir /path/to/out-mivfp4e --tier mivfp4e
```

### 3. Lancer `serve/`, `MIV.app` ou `oMLX-extend`

```bash
# Serveur OpenAI autonome en 1 clic (charge automatiquement serve/config/ninfer-metal.toml, port par défaut 8080)
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# Application macOS SwiftUI autonome MIV.app
./miv-app/build-app.sh
open dist/MIV.app

# Vérifier la couche de coexistence SPI v2 d'oMLX-extend
./omlx-extend/scripts/apply_spi_patch.sh --omlx-dir ./omlx --check-only
```

---

## Aller plus loin

| Guide | Contenu |
|---|---|
| **[Guide visuel d'`oMLX-extend`](omlx-extend-guide.md)** | Parcours illustré en 5 étapes d'`oMLX` sur macOS : cartes de microkernels, badges de moteur actif, routage auto / bascule Stock MLX, MTP / DFlash2 et KVQuant 4 bits, et configuration partagée en 1 clic |
| **[Démarrage et configuration](getting-started.md)** | Prérequis, compilation CMake sans MLX (`miv/` + `serve/`), utilisation de `packer/` & `encoder/`, compilation de `MIV.app`, lancement 1 clic `serve/scripts/start_ninfer_serve.sh`, installation du sidecar `oMLX-extend`, `serve/config/ninfer-metal.toml` (incl. options prefill/ANE/LoRA) et utilisation CLI/démon bas niveau |
| **[Architecture et coexistence](architecture.md)** | Architecture racine en 6 produits, cœur tri-état Metal 4 NAX + Dual-ANE 2.0 (`miv/`), `serve/` autonome + `miv-app/`, Provider SPI v2, routage automatique O(1), coordination mémoire UMA et mise à jour atomique par lien symbolique |
| **[Microkernel Foundry](microkernel-foundry.md)** | Guide pour contributeurs et agents de code afin d'ajouter de nouveaux microkernels de familles de modèles sur M5+ (DeepSeek MLA, Gemma, GLM, MiniMax) sur le substrat partagé Metal 4 NAX et le Silicon-Squeeze Skill |
| **[Notes de version (`miv-v0.05`)](miv-v0.05-changelog.md)** | Graphiques et matrice de prefill Phase 3.1 `1K–256K` (`3.26×` à 256K, `150–167 TF`), `mivfp4`/`mivfp4e` + Dual-ANE 2.0, `MIV.app`, séparation en 6 produits, audits `otool -L` / zéro-spill, plus références [`miv-v0.02`](../../releases/miv-v0.02-changelog.md) & [`miv-v0.01`](miv-v0.01-changelog.md) |
| **[Feuille de route](roadmap.md)** | Jalons planifiés et spécifications de conception |
| **[Index de la documentation](../../README.md)** | Miroir complet en 8 langues, guides matériel, calibrations par SKU (`64-GPU` / `80-GPU`), spécifications backend et standards de certification |

---

## Remerciements

### Écosystème, serving et fondations spéculatives
- **[`jundot/omlx`](https://github.com/jundot/omlx)** — Serveur d'inférence oMLX upstream et application macOS étendus via `oMLX-extend`.
- **[`Neroued/ninfer`](https://github.com/Neroued/ninfer)** — Moteur d'inférence natif de référence ayant inspiré la gestion explicite de la mémoire, l'ordonnancement déterministe et les utilitaires texte C++.
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — Module upstream `common/jinja` (`llama-jinja`) permettant le rendu de modèles de chat C++ sans Python dans `serve/`.
- **[`z-lab/dflash`](https://github.com/z-lab/dflash)** et **[`bstnxbt/dflash-mlx`](https://github.com/bstnxbt/dflash-mlx)** — Architecture de décodage spéculatif par diffusion par blocs DFlash / DFlash2 et écosystème de modèles brouillons pour Apple Silicon.
- **[`p-e-w/heretic`](https://github.com/p-e-w/heretic)** et **[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)** — Framework Heretic upstream de modification de modèles sans réentraînement, portage MLX pour Apple Silicon et poids quantifiés communautaires.

### Techniques d'optimisation du décodage
- **[`KVQuant`](https://github.com/SqueezeAILab/KVQuant)** et **[`FOSCAR`](https://github.com/FutureMLS-Lab/FOSCAR)** — Quantification bas-bits du cache KV et attention de décodage par repliement affine derrière les noyaux Metal 4 NAX `affine4_g128` `0-ULP` de `miv`.
- **[`FlashDecoding`](https://github.com/Dao-AILab/flash-attention)** — Réduction Split-KV parallèle avec softmax en ligne maintenant un débit de décodage stable de `2K` à `64K+` de contexte.
- **Multi-Token Prediction (`MTP`)** et **Vérification spéculative couplée à la position** — Têtes brouillons intégrées avec vérification GPU sans relecture (`position_coupled_v1`) et réutilisation glissante des préfixes UMA sensible à `<think>`.
- **[`LoRA`](https://arxiv.org/abs/2106.09685)** (HF PEFT & `mlx-lm`) — Fusion bimode des tuiles NAX au chargement (`merge`) et échange à chaud bas-rang `BF16` à l'exécution (`bypass`).

### Techniques de prefill, de quantification et de co-conception matérielle
- **OCP Microscaling (`MXFP4`)** et **NVIDIA `NVFP4`** — Formats de poids à micro-échelles 4 bits `E2M1` accélérés nativement sur Apple10 NAX et transcodés sans perte vers `mivfp4_e2m1`.
- **[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)** et **[`QuIP#` / Transformée de Walsh-Hadamard rapide (`FWHT`)](https://github.com/Cornell-RelaxML/quip-sharp)** — Rotations orthogonales hors ligne Cayley-SGD ($R_1 / R_2$) et transformées d'incohérence `FWHT-64` au niveau registre supprimant les valeurs aberrantes d'activation pour le prefill `INT8×INT8` `W4A8`.
- **[`AWQ`](https://github.com/mit-han-lab/llm-awq)** et **[`DuQuant`](https://github.com/Hsu1023/DuQuant)** — Lissage de canaux sensible aux activations migré hors ligne vers les projections couplées et les poids de normalisation.
- **[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** et **`MACaQ`** — Propagation d'erreur hessienne dans le domaine tourné et raffinement discret par coordonnées simulé en `INT8` au cœur du pipeline `mivfp4` / `mivfp4e` d'`encoder/`.
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**, **[`SageAttention2` (`Sage2`)](https://github.com/thu-ml/SageAttention)**, **[`MInference`](https://github.com/microsoft/MInference)** et **[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** — Attention de prefill paginée tuilée NAX, quantification `INT8` QK + `FP16` PV, parcimonie par blocs verticale-diagonale dynamique (accélération `3.26×` à 256K avec `100%` NIAH) et recalcul sélectif du cache KV RAG.
- **[`Gated DeltaNet` (`GDN`)](https://arxiv.org/abs/2412.06464)** et **[`Flash Linear Attention` (`FLA`)](https://github.com/fla-org/flash-linear-attention)** — Noyaux de prefill d'attention linéaire par blocs sous forme WY (`gdn_chunk_nax`) et continuation d'état UMA GPU en un seul command buffer.
