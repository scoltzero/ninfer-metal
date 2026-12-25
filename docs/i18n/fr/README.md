<p align="center"><img src="../../assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>Un moteur d'inférence pur Metal 4 / NAX pour la série Apple M5, taillé sur mesure pour chaque architecture de modèle.</strong>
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

[English](../../../README.md) | [简体中文](../zh-CN/README.md) | [繁體中文](../zh-TW/README.md) | [日本語](../ja/README.md) | [한국어](../ko/README.md) | [Español](../es/README.md) | **Français** | [Deutsch](../de/README.md)

</div>

---

**`ninfer-metal`** (nom de code **`miv`**) est un moteur d'inférence LLM local sans Python ni MLX, écrit en pur C++20, Objective-C++ et **Metal 4 / NAX** **exclusivement pour Apple10 (`MTLGPUFamilyApple10+`, série Apple M5 et ultérieures)** sur `macOS 27+`. Les Mac M4 et antérieurs (Apple9 et précédents) sont pris en charge **uniquement comme clients distants** (via le mode External de `MIV.app` ou des scripts clients HTTP) ; le moteur d'inférence s'arrête immédiatement au démarrage avec une erreur explicite sur les GPU plus anciens. Au lieu de forcer des modèles disparates dans un chemin de noyau générique unique, `miv` associe notre encodage de poids **`MIVFP4e`** à des micro-noyaux Metal 4 adaptés à chaque architecture et géométrie pour pousser Apple Silicon au plus près de ses plafonds physiques de bande passante et de calcul.

- **Bare Metal sans dépendance (`miv/`)** : Binaires natifs Mach-O et shaders Metal 4 `.metallib` précompilés liés uniquement aux frameworks système Apple — zéro dépendance Python, MLX, Xcode ou Homebrew à l'exécution.
- **Micro-noyaux spécialisés par architecture et géométrie** : Noyaux Metal 4 NAX, Compute ICB et Dual-ANE physiquement isolés (`SIMD QMV`, `0-ULP` Verify, `INT8×INT8 W4A8`, `GDN`, `QSA`, `4-Stream HC`, `PLE`) garantissant `0 B` de débordement de registres AGX sur l'ensemble des `.metallib`.
- **Format propriétaire `MIVFP4e` (`encoder/` + `packer/`)** : Quantification hors ligne en 5 étapes co-conçue avec le matériel (SpinQuant + AWQ + FWHT-64 + GPTQ + Simulated-A8 MACaQ) alimentant le décodage, la vérification spéculative et le prefill depuis une unique copie de poids `1.0×`.
- **Passerelle Rust SMG embarquée (`serve/`)** : Serveur HTTP/SSE OpenAI et Anthropic de production propulsé par Shepherd Model Gateway (`smg`), avec compatibilité 9-harness (Claude Code, Codex, etc.) et mise en cache L3 unifiée des tours d'outils canoniques `PostDecode`.
- **Contexte ultra-long et mémoire UMA hiérarchisée** : Prend en charge le KV `affine4_g128`, le cache de préfixe glissant, le déchargement PLE à la demande sur SSD via `mmap` et l'extension de contexte UMA/NVMe à 2 niveaux `ActKV-Lite + KVMem + Dynamic YaRN` jusqu'à `1M` tokens.
- **Application macOS autonome (`miv-app/`)** : **`MIV.app`** native en SwiftUI intégrant `ninfer-metal-serve`, interface web hors ligne, studio de quantification `MIVFP4e` en un clic, préréglages KV `256K/512K/1M` et générateurs de configuration pour clients harness.

| Répertoire | Livrable | Responsabilité |
|---|---|---|
| [`miv/`](../../../miv/) | **Cœur MIV** | Runtime pur C++20 / ObjC++ / Metal 4 NAX & Dual-ANE (`libomlx_m5_core_runtime.a`), micro-noyaux `.metallib`, `mseries_backendd`, `m5rt_runner` |
| [`serve/`](../../../serve/) | **Serveur Autonome** | `ninfer-metal-serve` avec passerelle Rust `smg` embarquée, compatibilité 9-harness, cache de tours d'outils L3, `/metrics` et `start_ninfer_serve.sh` *(l'ancien `cpp-httplib` est archivé non lié dans `serve/legacy/`)* |
| [`encoder/`](../../../encoder/) | **Encodeur MIVFP4 / MIVFP4e / MIVT2.5e** | Quantificateur hors ligne en 5 étapes et transcodeur `MXFP4`/`NVFP4` (`m5_mivfp4_quantize.py`) + encodeur Trellis local pour `DeepSeek-V4.1-Flash-1214` (`m5_mivt_quantize.py`) |
| [`packer/`](../../../packer/) | **Empaqueteur & Détecteur** | Détecteur de compatibilité à deux couches `< 5 ms` (`inspect-source`) et pré-tuileur NAX `.miv` v2/v2.1 à copie unique (`m5_artifact.py`) |
| [`miv-app/`](../../../miv-app/) | **Application Bureau MIV** | **`MIV.app`** SwiftUI autonome pour macOS |

---

## Démarrage Rapide

### 1. Lancer `MIV.app` (Le plus rapide)

```bash
./miv-app/build-app.sh
open dist/MIV.app
```

### 2. Compiler le Cœur et le Serveur depuis les Sources (Zéro Python / Zéro MLX)

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release -DOMLX_M5_BUILD_NAX_METALLIB=ON -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release
```

### 3. Quantifier en `MIVFP4e` et Démarrer le Serveur

```bash
# Quantifier BF16 / FP16 / FP8 vers MIVFP4e (ajoutez --dflash2-dir /path/to/raw-dflash2 --dflash2-quant mivfp4 pour associer un brouillon)
python3 encoder/m5_mivfp4_quantize.py --source /path/to/bf16-or-fp8 --output-dir /path/to/model-mivfp4e --tier mivfp4e

# Démarrer le serveur OpenAI / Anthropic autonome (port 8080 par défaut, charge automatiquement serve/config/ninfer-metal.toml)
./serve/scripts/start_ninfer_serve.sh /path/to/model-mivfp4e
```

> **Installation Complète & Configuration Avancée** :
> - **[Démarrage et Configuration](../../getting-started.md)** — Drapeaux de compilation complets, vérifications de compatibilité et routage de formats `packer/`, **commutateurs `512K / 1M` `Dynamic YaRN + ActKV-Lite + KVMem`**, référence `ninfer-metal.toml`, Path B `--providers-dir` et empaquetage Clean-Mac.
> - **[Compagnon DFlash2 & Règle d'Appairage SpinQuant $R_1$](../../getting-started.md#24-dflash2-companion-quantization--spinquant-r_1-pairing-rule)** — Flux exact d'appairage $R_1$ pour les brouillons BF16/Q8/MIVFP4, vérification SHA-256, compatibilité Heretic et notes Qwen4 DFlash2.

---

## Modèles Pris en Charge

`ninfer-metal` concentre son optimisation silicium la plus poussée sur cinq modèles phares dans nos formats propriétaires **`MIVFP4e`** / **`MIVT2.5e`** (`4.5–4.7 bpw` copie unique Gauss-FP4 mixte + protection Q8 ciblée + `FWHT-64` + pré-tuilage NAX pour les modèles `27B–180B`, et quantification Trellis mixte `~2.55 bpw` 2.5/3-bit pour `763B` sur M5 Ultra 256 GiB).

| Modèle | Architecture & Géométrie | Format Recommandé | Acquisition du Modèle | Notes & Concurrence Recommandée |
|---|---|---|---|---|
| **Qwen3.8-27B** | 3:1 GDN + GQA Dense (`27B`, 64L = 48 GDN + 16 GQA, `H=5120`) | **`MIVFP4e`**<br>*(optionnel `DFlash2-MIVFP4` ou `MTP` intégré)* | • **Miroir HF Officiel** : [`scoltzero/Qwen3.8-27B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e) *(+ [`DFlash2-MIVFP4`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4))*<br>• **Encodage Local** : Quantification en un clic depuis [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) via `encoder/` (+ brouillon depuis [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)) | **Concurrence recommandée : `B = 1–4`** *(M5 Ultra 256 GiB ; `B = 1–2` sur 96 GiB)*. Artefact de `15.24 GiB` incl. tour de vision VLM sans perte (`0 B` de surcoût en mode texte) ; vérifié `512K / 1M` `Dynamic YaRN` + `ActKV-Lite` / `KVMem`. Sources pré-encodeur : base [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) & DFlash2 BF16 [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2). |
| **Muse-Glimmer-1.5-30B** | 3:1 SWA-2048 + Global NoPE Dense (`30.5B`, 52L = 39 SWA + 13 Global, `H=6656, hd=128, GQA=16`, Sandwich CenteredRMSNorm, ATEM) | **`MIVFP4e`**<br>*(recommandé `DFlash2-MIVFP4`, `block_size=16` natif)* | • **Miroir HF Officiel** : [`scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e`](https://huggingface.co/scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e) *(+ [`DFlash2-MIVFP4`](https://huggingface.co/scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-MIVFP4))*<br>• **Encodage Local** : Quantifier depuis [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) via `encoder/` (+ brouillon officiel [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)) | **Concurrence recommandée : `B = 1–4` (jusqu'à `B = 8`)** *(M5 Ultra 256 GiB ; `B = 1–2` sur 96 GiB)*. Artefact de `18.99 GiB` (`4.75 bpw` incl. tour VLM sans perte / `4.56 bpw` tronc texte, `30.47 dB` SQNR ; texte seul `15.40 GiB`) ; contexte natif `1M` (`Passkey 32K–128K 9/9`, `256K 3/3`), KV hybride officiel (`39L SWA BF16 + 13L Global Affine4_g128`), Tree16 natif `b=16` + micro-arbre `M=16` `B=4 × 4-node` (`Prefill 32K 2,501 tok/s`, `W3 459.9 ms p50`, `Conc B=4 8K 267.5–319.3 agg tok/s`). Utilise `reasoning_effort` (`low`/`medium`/`high`/`xhigh`, défaut `xhigh`) — ne pas envoyer Anthropic `thinking={"type":"disabled"}`. |
| **Qwen3.8-Flash-Next** | GDN + QSA + 4-Stream HC + N-gram PLE MoE (`180B-A6.04B`, 48L = 36 GDN + 12 QSA, `512×10`, `H=2560, R=320`) | **`MIVFP4e` (`P3v2` 3 fichiers)**<br>*(recommandé `incoai` `DFlash2-Q8` / `MIVFP4`, ou compagnon `mtp.miv`)* | • **Miroir HF Officiel** : *Pas encore publié (bientôt disponible)*<br>• **Encodage Local (`P3v2`)** : Compiler BF16 → **`P3v2`** découplé en 3 fichiers (`model.miv` `66.85 GiB` + `mtp.miv` `1.38 GiB` + `engram.miv` `q6` `41.72 GiB`) via `encoder/m5_mivfp4_quantize.py` (`--tier mivfp4e --closed-loop --expert-closed-loop --target-bpw 4.5066 --hc-snr-fallback-db 18.5 --mtp-output-mode separate --ple-output-mode separate --ple-layout row_interleaved --ple-format q6 --resume`)<br>• **Export Autonome Engram `q6`/`q4`** : Exporte `engram*.miv` entrelacé par lignes `q6` (`41.72 GiB`) ou compact `q4` (`29.80 GiB`) directement depuis BF16 sans réencoder le tronc 180B via `--engram-only --ple-layout row_interleaved --ple-format {q6\|q4} --engram-output <path>` | **Concurrence recommandée : `B = 1–2`** *(M5 Ultra 256 GiB ; `B = 2` dispose d'un Verify dédié `MAX_ROWS=8` et d'un staging PLE empaqueté à 2 emplacements)*. Le PLE entrelacé par lignes `q6` (`41.72 GiB`) ou `q4` (`29.80 GiB`) découplé (sélecteur `--engram-artifact` / `MIV.app`) prend en charge le déchargement SSD `mmap` sans ralentissement (`--ple-residency mmap` ou **SSD Offload** dans `MIV.app`, économisant `41.8 / 29.9 GiB` d'UMA avec `0 B` de PLE GPU) ; `DFlash2` ignore automatiquement le `mtp.miv` compagnon (`-15.72 GiB` de découplage disque/UMA). |
| **Qwen4-35B-A3B** | GDN + QSA + 4-Stream HC + N-gram PLE MoE (`35B-A3B`, 40L = 30 GDN + 10 QSA, `256×8`, `H=2048, R=256`) | **`MIVFP4e` (3 fichiers)**<br>*(selon la charge : `Q8-v2` pour Thinking `B=1`, `Q8-v1` pour code / no-think / `T=0` / `B≥2` ; ou `mtp.miv`)* | • **Miroirs HF Officiels** *(recommandé : télécharger **`Q8 v1 / v2`**)* :<br>  - Base : [`scoltzero/Qwen4-35B-A3B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e)<br>  - **`v1 Q8`** (source `incoai`) : [`DFlash2-Q8-v1`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1) · BF16 : [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)<br>  - **`v2 Q8`** (`ThinkDistill`) : [`DFlash2-Q8-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2) · BF16 : [`DFlash2-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2)<br>  - Amont d'`incoai` : [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)<br>• **Encodage local** : depuis [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) via `encoder/` (Engram `q6`/`q4` via `--engram-only --ple-layout row_interleaved --ple-format {q6\|q4}`) | **Concurrence recommandée : `B = 1–4` (jusqu'à `B = 8`)** *(M5 Ultra 256 GiB)*. Stage 6D dynamic KV slab (`41.1–47.2 GiB` / `B=4 52.04 GiB`) ; `--ple-residency mmap` libère `16.8 / 12.0 GiB` UMA. **Choix `v1 / v2`** : **`v2`** pour Thinking (`W2_SEEDED AL +4.4%`) ; **`v1`** pour code / no-think / `T=0` / `B≥2` (`W1 AL +4.8%`, `W4 AL +37.3%`, `Conc B=4 +4.7%`) ; `W3` à égalité. |
| **Qwen4-35B-A3B**<br>*(heretic-mlx Trial 33 · Décensuré)* | GDN + QSA + 4-Stream HC + N-gram PLE MoE (`35B-A3B`, 40L = 30 GDN + 10 QSA, `256×8`, `H=2048, R=256`) · `heretic-mlx` ARA (`L19–28`, refus `85→7/100`, KL `0.0526`) | **`MIVFP4e` (3 fichiers)**<br>*(mêmes `DFlash2-Q8-v1 / v2` ou `mtp.miv`)* | • **Miroir HF Officiel** : [`scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33) *(3 fichiers `model.miv` + `mtp.miv` + `engram.miv` `q6` / `engram_q4.miv` `q4` + `reproduce/` deltas ARA)*<br>• **Brouillons compatibles** : [`DFlash2-Q8-v1`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1) / [`DFlash2-Q8-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2) *(base SpinQuant $R_1$ partagée)*<br>• **Outil** : [`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx) *(export ARA in situ depuis `Qwen4-35B-A3B-MIVFP4e`)* | **Concurrence recommandée : `B = 1–4` (jusqu'à `B = 8`)** *(M5 Ultra 256 GiB)*. Dérivé décensuré (`heretic-mlx` ARA `selected_trial=33`, `Refusals 85/100 → 7/100`, `KL = 0.0526`) de `Qwen4-35B-A3B-MIVFP4e` préservant le format découplé à 3 fichiers (`4.71 bpw`, Engram `q6`/`q4` + déchargement SSD `mmap`), la tour VLM sans perte et la compatibilité `DFlash2-Q8 v1/v2`. |
| **DeepSeek-V4.1-Flash-1214** | MLA/CSA2 + 4-Stream Sinkhorn HC + Engram 16M MoE (`763B`, 40L, `384×6 + 1 shared`, `H=5120, win=128, topk=512`, contexte natif `1M`, `DSpark` MTP 3L intégré) | **`MIVT2.5e` (3 fichiers, palier 256 GiB)**<br>*(`DSpark` MTP 3L `mtp.miv` intégré + `engram.miv` `fp8`/`q6` sur SSD)* | • **Miroir HF Officiel** : *Encodage local uniquement (aucun miroir HF pré-quantifié — compiler localement via `encoder/` ou `MIV.app` Quantization Studio)*<br>• **Encodage Local (`MIVT2.5e`)** : Encoder [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) via `encoder/m5_mivt_quantize.py --source <dir> --output-dir <out> --tier A --engram-format fp8 --resume --metal-dir <encoder-tools>` *(compiler d'abord l'outil Metal Trellis via `sh encoder/metal/build.sh <encoder-tools>` ; `--engram-format q6` économise ~40 GB SSD)* | **Concurrence recommandée : `B = 1–4`** *(M5 Ultra 256 GiB avec `iogpu.wired_limit_mb=256000` ; palier `MIVFP4e` disponible pour 512 GiB)*. Agencement découplé Tier-A à 3 fichiers (`model.miv` `198.94 GB` + `mtp.miv` `5.57 GB` = `204.51 GB` résidents + `engram.miv` `202.76 GB` FP8 0-ULP / `~162 GB` Q6 SSD, `0 B` Engram GPU) ; KV CSA2 `FP4` natif, CED Prefill (`32K 3,556 / 128K 3,669 / 256K 3,524 tok/s`), `B=1 AR 65–68 / MTP 98–155 tok/s`, `DSpark` MTP par lots (`B=2 131–146 / B=4 154–173 tok/s`), `Passkey 32K–256K 4/4` et `W3 11/11`. |

<details>
<summary><strong>Autres Modèles Pris en Charge</strong> (chemins de micro-noyaux généralisés — Qwen3.6 / Qwen3.5 / Qwen3 / Llama 3 / Mistral &amp; oQ4e / MXFP4 / NVFP4 communautaires)</summary>

<br />

Tout modèle réussissant `python3 packer/m5_artifact.py inspect-source --source <dir> --json` s'exécute nativement sur `miv/` sans listes blanches codées en dur. Les points de contrôle ci-dessous utilisent les chemins généralisés (sans optimisation extrême dédiée aux modèles phares) :

| Modèle / Famille | Architecture & Format | Acquisition / Méthode de Support | Notes de Vérification |
|---|---|---|---|
| **[`scoltzero/Qwen3.6-35B-A3B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.6-35B-A3B-MIVFP4e)** | 3:1 GDN + GQA MoE Hybride (`256×8`) · `MIVFP4e` (`19.51 GiB`, tour VLM sans perte) | Miroir HF officiel ou `encoder/` depuis [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | Vérifié sur M5 Ultra (`1,086` objets de charge, Native MTP `208.9 tok/s`) ; KVMem/YaRN non balayés séparément |
| **[`OsaurusAI/Qwen3.6-35B-A3B-mxfp4`](https://huggingface.co/OsaurusAI/Qwen3.6-35B-A3B-mxfp4)** · **[`Jundot/Qwen3.6-35B-A3B-oQ4e-mtp`](https://huggingface.co/Jundot/Qwen3.6-35B-A3B-oQ4e-mtp)** | 3:1 GDN + GQA MoE Hybride (`256×8`) · `MXFP4` / `oQ4e` | `packer/m5_artifact.py convert --nax-pretile` | Vérifié sur M5 Ultra (`216.4 tok/s` B=1, `846.3 tok/s` B=8 AR sur MXFP4) |
| **[`Qwen/Qwen3.6-27B`](https://huggingface.co/Qwen/Qwen3.6-27B)** | 3:1 GDN + GQA Dense (`27B`) · `BF16` → `MIVFP4e` | `encoder/` ou `packer/` | Vérification historique hybride dense B0–B3 |
| **[`mlx-community/Qwen3.5-0.8B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-0.8B-MLX-4bit)** · **[`Qwen3.5-4B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit)** | 3:1 GDN + GQA Dense · `oQ` affine 4-bit (`g64`) | `packer/m5_artifact.py convert --nax-pretile` | *Vérification historique (avant l'exigence Apple10+) :* `0.8B` vérifié sur M4 16 GiB (`524K` `4.0×` Dynamic YaRN + `kvmem_actkv`, découplage de pool `78.8×`, TTFT NVMe `48.9×`, `3/3` NIAH). Le moteur actuel exige Apple10 (M5+) |
| **Qwen3 / Qwen2.5, Llama 3 / 3.1 / 3.2 / 3.3, Mistral / Mixtral** | GQA Attention Pure Universelle + SwiGLU (Dense & MoE `2..256` experts, `head_dim` `64/128/256`) | `encoder/` (`BF16/FP16/FP8 → MIVFP4e`) ou `packer/` (`oQ3–q8`, `MXFP4`, `BF16/FP16`) | Substrat généralisé Path A (`PureFullAttentionAdapter` vérifié sur GPU) |
| **`oQ4e` / `MXFP4` / `NVFP4` communautaires des Modèles Phares** | ex. `Jundot/Qwen3.8-27B-oQ4e-mtp`, `mlx-community/Qwen3.8-27B-mxfp4`, `RedHatAI/Qwen3.8-27B-MXFP4`, `nvidia/Qwen3.8-27B-NVFP4` | `oQ` : `packer/ convert` direct (`[oq_requant_forbidden]`) ; `MXFP4/NVFP4` : `packer/ transcode-mivfp4` rapide sans perte/haute fidélité | Tous vérifiés sur M5 Ultra en prefill `1K–256K`, `B=1/4` `0-ULP` AR/MTP/DFlash2 |

</details>

---

## Performances en un Coup d'Œil

> **Explorateur de Benchmarks Interactif** : Ouvrez le **[Tableau de Bord de Benchmarks Interactif](../../benchmarks/dashboard.html)** autonome et sans dépendance (EN / 中文 + mode Clair / Sombre, ou [aperçu en ligne via HTMLPreview](https://htmlpreview.github.io/?https://github.com/scoltzero/ninfer-metal/blob/main/docs/benchmarks/dashboard.html)) — alimenté par des résultats vérifiés sur **Apple M5 Ultra (80-GPU · 256 GiB)** à travers **3 Moteurs × 3 Modèles × 4 Charges de Travail** sur poids originaux *(avec les résultats historiques à 6 piliers de `v0.1.0` conservés dans la vue d'archive du tableau de bord)*.

### 1. Protocole de Comparaison à Trois Moteurs

Chaque modèle phare est évalué proprement sur le même **Apple M5 Ultra physique (80-GPU / 256 GiB)** sur **trois moteurs en dernière version** :
1. **`oMLX` (`oQ4e`)** — Dernière version de [`jundot/omlx`](https://github.com/jundot/omlx) exécutant `oQ4e`.
2. **`Splash` (`MLX` · Prefill `GGUF` `+8%` est.)** — Dernier [`incoai/splash`](https://github.com/incoai/splash) sur poids MLX (`MXFP4` pour `27B`, `oQ4e` pour `Flash-Next`, **`MLX 4-bit affine g64` `mlx-community/Qwen4-35B-A3B-4bit` avec `INT8KV` sans perte sous Splash 1.8.2 pour `Qwen4-35B-A3B`**), note `+8%` GGUF pour Splash 1.7.7.
3. **`ninfer-metal (miv)` (`MIVFP4e`)** — Dernier `main` avec passerelle Rust SMG embarquée et le backend spéculatif par défaut de chaque modèle (`DFlash2` / `MTP`).

### 2. Matrice Comparative Principale *(Vérifiée sur Apple M5 Ultra · Poids Originaux)*

| Modèle | Moteur & Format | Prefill `4K / 32K / 70K / 256K` (tok/s) | Code & Maths (tok/s) | Chaîne de Pensée `temp=0.6` (`<think>` / Réponse tok/s) | Claude Code Tool-Call + Pensée (TTFT Tour · Hit L2/L3 · Temps Total) | Baseline Sans Pensée `temp=0` (AR / Spec tok/s) | Pic UMA & Décodage Concurrence Rec. |
|---|---|---|---|---|---|---|---|
| **Qwen3.8-27B** *(512K vérifié · 1M YaRN)* | `oMLX (oQ4e)` | `2,606 / 2,373 / 1,952 / 1,042` | `169.1` | `97.2 / 120.8` *(101.8 glob. · 202.9ms gap)* | `695.8ms · 90.9% · 40.2s (11/11)` | `43.2 / 123.3` | `86.58 GiB · 55.5 (37.2/s)` |
| | `Splash (MXFP4 + DF2)` | `2,145 / 1,967 / 1,702 / 1,006` | `238.8` | `145.2 / `**`194.8`** *(160.1 glob. · 48.8ms gap)* | `560.5ms · 90.9% · 38.9s (11/11)` | `— / 291.4†` | `98.23 GiB · 56.8 (73.0/s)` |
| | **`miv (MIVFP4e + DF2)`** | **`2,868 / 2,907 / 2,839 / 2,600`** *(512K: 2,575)* | **`255.6`** | **`156.7`** / `192.9` (**`171.0` glob.** · **`42.6ms` gap**) | **`462.8ms` · 90.9% · `38.5s` (11/11)** | **`60.0`** / `202.3†` | **`66.31 GiB` · `292.5` (`78.8/s`)** |
| **Qwen3.8-Flash-Next** | `oMLX (oQ4e)` | `5,861 / `**`6,360`**` / `**`6,209`**` / 5,668` | `165.8` | `137.1 / 151.9` *(144.0 glob. · 349.9ms gap)* | `356.4ms · 90.9% · 26.9s (11/11)` | `105.4 / 150.6` | `141.97 GiB · 79.4 (32.8/s)` |
| | `Splash (oQ4e + DF2)` | `5,417 / 4,794 / 4,567 / 4,222` | **`252.8`** | `150.1 / 182.3` *(161.7 glob. · **`36.3ms`** gap)* | **`261.4ms` · 90.9%** · `26.5s (11/11)` | `— / `**`181.9`** | **`135.85 GiB`** · `112.9 (69.3/s)` |
| | **`miv (MIVFP4e + DF2)`** | **`6,102`**` / 6,236 / 6,068 / `**`5,740`** | `245.5` | **`160.6 / 192.4` (`171.2` glob.** · `38.2ms` gap) | `277.9ms · 90.9% · `**`22.3s`**` (11/11)` | **`125.7`** / `174.6` | `141.63 GiB · `**`272.2` (`70.7/s`)** |
| **Qwen4-35B-A3B** | `oMLX (oQ4e)` | `10,871 / 11,250 / 10,886 / 9,624` | `231.1` | `202.1 / 207.1` *(204.0 glob. · 361.3ms gap)* | `214.4ms · 90.9% · 19.8s (10/11)` | `181.8 / 222.3` | `69.97 GiB · 92.6 (41.9/s)` |
| | `Splash 1.8.2 (af4g64 + DF2, INT8KV)` | `10,261 / 9,506 / — / 8,142` | `403.9` | `298.3 / 299.0` *(294.2 glob. · 22.0ms gap)* | `161.7ms · 90.9% · 19.0s (8/11)` | `— / 356.2` | `49.96 GiB · 218.0 (128.9/s)` |
| | **`miv (MIVFP4e + DF2-Q8 v1/v2)`** | **`12,251 / 11,527 / 10,903 / 10,151`** | **`418.4` (`v1`)** | **`289.5 / 292.7` (`291.8` glob. · `14.8ms` gap, `v2`)** | **`169.6ms` · `90.9%` · `11.4s` (`11/11`, `v2`)** | **`204.4 / 587.5` (`v1`)** | **`52.04 GiB` · `572.6` (`149.5/s`, `v1`)** |

> `†` **Note Bimodale sur la Continuation Ouverte W4 (`Qwen3.8-27B`)** : Avec des préfixes aléatoires `uuid4` dans `bench_3way_showcase.py`, le prompt W4 à 4 échantillons bifurque entre copie verbatim (`~374–409 tok/s`) et génération nouvelle (`~180–215 tok/s`) (`miv` Stage 9 WI9.6 a obtenu 1 copie / 3 nouvelles = `202.3 tok/s`, contre Splash 2 copies / 2 nouvelles = `291.4 tok/s`). Sous des prompts contrôlés sans bifurcation `W4_SPLIT`, le `Qwen3.8-27B` original sous `miv` atteint **`215.7 tok/s`** à 16K nouveau (dépassant Splash `215.1`), **`233.7 tok/s`** à 4K nouveau, et **`351.4–385.3 tok/s`** en copie (le prefill à froid de `Qwen3.8-27B` utilise `W4A8 + Sage2 + MInference` atteignant `2,575 tok/s` à 512K ; `Qwen4-35B-A3B` Stage 9C exécute `ExactNax + u4_nax4sg` + `qwen4_up_mix_a8` + `DFlash2-Q8 v1/v2` sans perte avec PLE auto-résident).

> **Note sur le Pic UMA et la Résidence PLE (`Qwen3.8-Flash-Next` & `Qwen4-35B-A3B`)** : Les trois moteurs (`miv`, `oMLX`, `Splash`) ont tous été évalués en **mode `resident` complet du PLE/Engram** (sans déchargement SSD) selon un échantillonnage identique de l'arbre de processus via XNU `proc_pid_rusage` (`ri_phys_footprint`) :
> - **Slab KV dynamique (`Qwen4-35B-A3B`) vs pré-allocation (`Flash-Next`)** : Sur `Qwen4-35B-A3B`, Stage 6D maintient l'UMA résidente mono-flux à **`41.1–47.2 GiB`** et le pic `B=4` à **`52.04 GiB`** (inférieur à `oMLX` `69.97 GiB` et `Splash 1.8.2 INT8KV` `49.96 GiB` (`ex 56.38 GiB`)). Sur `Qwen3.8-Flash-Next`, `miv` pré-alloue son pool fixe au démarrage (`122.43` vs `101.87 / 102.87 GiB` à `≤512`), mais la hausse jusqu'à `256K` n'est que de `+12.6 GiB` (contre `+39.1 GiB` pour `oMLX`).
> - **Déchargement SSD optionnel du PLE et note `P3v2` `q6`** : La valeur `141.63 GiB` de `miv` pour `Qwen3.8-Flash-Next` correspond à Stage 5c `MIVFP4e-P3` (`29.80 GiB` de PLE `q4` résident) ; le dernier Engram `q6` par défaut de `P3v2` en 3 fichiers (`41.72 GiB`) ajoute `~12 GiB` s'il reste résident, tandis que l'activation de `--ple-residency mmap` (**SSD Offload**) ramène la résidence GPU du PLE à `0 B` et réduit le pic UMA de `~29.9 / 41.8 GiB` sur `Flash-Next` (pic d'environ `~91.8 GiB` en contrôle ponctuel `mmap`) ou de `~12.0 / 16.8 GiB` sur `Qwen4-35B-A3B` avec une perte quasi nulle en décodage à chaud.

### 3. `Qwen4-35B-A3B` : `miv` Stage 9C Sans Perte vs `Splash 1.8.2` (KV Sans Perte & Mode Rapide Avec Perte)

> **Sélection selon la charge par seeded AL (100% sans perte `Passkey 9/9`)** : **Thinking ON (`B=1`) → `v2` (`ThinkDistill-Q8`)**, **Thinking OFF (`W1/W4`) & `B≥2` → `v1` (`incoai-Q8`)**. Note : `2× Cold T=0` même SHA-256 vaut **au sein du même brouillon** ; entre brouillons, les égalités BF16 peuvent diverger.

| Dimension | MIV · `v1` (`incoai-Q8`) | MIV · `v2` (`ThinkDistill-Q8`) | Splash 1.8.2 KV sans perte<br>(`af4g64 + INT8KV`) | Splash 1.8.2 Full-Speed<br>(`nvfp4 + ResPLE + A8`, avec perte) | Verdict |
| --- | --- | --- | --- | --- | --- |
| Précision / Passkey | `Passkey 9/9` (`KL==0` ; même brouillon `2×T=0`) | `Passkey 9/9` (`KL==0` ; même brouillon `2×T=0`) | `Passkey 9/9` | `Passkey 8/9` | 100% sans perte ; SHA inter-brouillon peut diverger |
| **`W1_SEEDED AL` (Primaire)** | **`4.5823` (`+4.8%`, rec.)** | `4.3718` | `—` | `—` | **`v1` gagne (`+4.8% AL`)** |
| `W1` Code & Maths (tok/s) | `418.4` (ABAB) / `441.3` (seeded) | `428.4` (`med 442.5`) | `403.9` (`767.3ms`) | `427.0` (`679.9ms`) | Tous > Splash sans perte ; `v1` par AL |
| **`W2_SEEDED AL` (Primaire)** | `2.9008` | **`3.0274` (`+4.4%`, rec.)** | `—` | `—` | **`v2` gagne (`+4.4% AL`)** |
| `W2` Thinking / `w2_extra` | `ovr 297.4 / ex 281.7` | `ovr 285.7–297.9 / ex 290.9 (th 288.3)` | `th 298.3 / ex 288.1` | `th 288.9 / ex 325.6` | `v2` égale Splash sans perte |
| `W3` Claude Code | `11.30 s` (`11/11`) | `11.35 s` (`11/11`, `p50 169.6ms`) | `19.0 s` (`8/11`) | `15.8 s` (`10/11`) | Égalité ; `1.39×–1.67×` plus rapide, seul `11/11` |
| **`W4 (T=0) AL` (Primaire)** | **`6.1021` (`+37.3%`, rec.)** | `4.4435` | `—` | `—` | **`v1` gagne (3 rondes `+37.3%`)** |
| `W4` `T=0` Déterministe | **`587.5 tok/s`** (méd. 3 rnd) | `466.6 tok/s` (méd. 3 rnd) | `356.2` (`16K 792`) | `307.4` (`16K 754`) | `v1` en tête de `+65% ~ +91%` vs Splash |
| **`Conc B=4` Agrégé & AL** | **`572.6 tok/s` (`AL 2.6357`, `+4.7%`, rec.)** | `547.2 tok/s` (`AL 2.5436`) | `218.0*` (`e2e 186.8`) | `249.3*` (`e2e 213.5`) | **`v1` gagne (`+4.7%`) ; `2.30×–2.63×` vs Splash** |
| `Prefill 4K / 64K / 256K` | `12,251 / 11,105 / 10,151` | `12,251 / 11,105 / 10,151` | `10,261 / 9,124 / 8,142` | `11,804 / 10,127 / 8,910` | En tête partout, seul `>10K` à `256K` |
| `UMA` Résidente / Pic | `41.1–47.2 / B=4 52.04 GiB` | `41.1–47.2 / B=4 52.04 GiB` | `49.96 GiB` (`ex 56.38`) | `51.05 GiB` (`ex 55.88`) | Plus léger en mono-flux (`-3~-9 GiB`) |

![3-Way Cold Prefill Context Ladder](../../assets/charts/3way-prefill-ladder.svg)

![3-Way Real-World Decode Workloads](../../assets/charts/3way-harness-decode.svg)

![Claude Code Multi-Turn TTFT & Recommended Concurrency Pure Decode](../../assets/charts/3way-claudecode-concurrency.svg)

### 4. Dimensions de Mesure Standardisées

- **Échelle de Contexte Prefill** : `≤512`, `4K`, `16K`, `32K`, `64K`, **`70K`** *(sonde de frontière post-64K)*, `128K`, `256K` *(plus `512K / 1M` pour `Qwen3.8-27B`, dont la configuration de base est 1M)* — mesurant `TTFT (ms)`, `Prefill (tok/s)` et `Peak UMA (GiB)`.
- **4 Charges de Travail Directes (Claude Code Harness)** : (W1) Code & formules mathématiques, (W2) Longue Chaîne de Pensée (`Thinking ON, temp=0.6`), (W3) Appels d'Outils Multi-Tours Claude Code + Pensée (`tool_call`/`tool_result`/`cache_control`), et (W4) Baseline Déterministe (`Thinking OFF, temp=0.0`, AR & Spec).
- **Métriques en un Coup d'Œil** : **TTFT** à froid et multi-tours (espacement des tours), **taux de succès préfixe L2/L3**, **`<think>` vs Réponse `tok/s`**, **`max_gap_ms`**, **Pic UMA (`GiB`)**, **temps total de session**, **décodage pur à la concurrence recommandée** (découplé du prefill) et **portes de qualité** (Passkey / Tool-JSON).
- **Historique `v0.1.0` & Rapports Détaillés** : [`docs/benchmarks/dashboard.html`](../../benchmarks/dashboard.html) · [`kv_accel_512k_1m_benchmarks.md`](../../benchmarks/kv_accel_512k_1m_benchmarks.md) · [`m5ultra_phase3_1_256k_acceptance.md`](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md).

---

## Architecture des Micro-Noyaux

`ninfer-metal` organise son runtime et ses shaders **par architecture de calcul et géométrie silicium — et non par noms marketing de familles de modèles**. Des modèles d'une même famille peuvent diverger fondamentalement dans leur graphe de calcul (par ex., `Qwen3.6-35B` est `GDN + GQA + 256×8 MoE`, tandis que `Qwen4-35B-A3B` introduit l'attention éparse `QSA`, les `4-Stream Hyper-Connections` et `N-gram PLE`), et même des modèles partageant le même graphe nécessitent des noyaux Metal physiquement isolés lorsque la dimension cachée, le rang HC ou la géométrie des experts modifient l'occupation des vagues CU du GPU Apple10 (par ex., `Qwen3.8-Flash-Next` à `H=2560, R=320, 512×10` vs `Qwen4-35B-A3B` à `H=2048, R=256, 256×8`).

### 1. Carte Architecture de Calcul ↔ Code & Noyaux

| Couche Architecturale | Modèles Représentatifs | Fichiers Hôtes `miv/src/` Clés | Shaders `miv/kernels/` Clés | Spécialisation Matérielle Clé |
|---|---|---|---|---|
| **Substrat Metal 4 Partagé** | Tous les modèles supportés | `metal.mm`, `qwen_forward.cpp`, `qwen_program.cpp`, `qmv.cpp`, `w4a8_nax.h`, `actkv_manager.cpp`, `nvme_kv_tier.cpp`, `ane/` | `row_exact.metal`, `qmv_t1.metal`, `w4a8_nax.metal`, `mxfp4_nax.metal`, `affine_nax.metal`, `bf16_nax.metal`, `ane_pack_unpack.metal`, `cache_blend.metal`, `lora.metal` | Compute ICB `< 2 GiB`, QMV/W4A16/W4A8 tri-état (copie de poids `1.0×`), SRAM `<= 16 KiB` / `<= 10 KiB` & `0 B` spill, Dual-ANE 2.0, `ActKV-Lite / KVMem / Dynamic YaRN` |
| **Arch-1 : GQA Pur + SwiGLU** *(Dense & MoE)* | Qwen2.5/3, Llama 3.x, Mistral / Mixtral | `attention.cpp`, `attention_sage2.h`, `mlp.cpp`, `moe.cpp`, `model_config.cpp` | `attention_{nax_prefill,sage2,minference,affine4,split_kv}.metal`, `mlp.metal`, `moe.metal`, `w4a8_moe_nax.metal` | `head_dim` 64/128/256, `WN=4 FP16-PV Sage2` + `MInference`, Split-KV `2-SG affine4_g128` |
| **Arch-2 : Hybride 3:1 GDN + GQA** *(Dense & MoE `256×8`)* | **Qwen3.8-27B**, Qwen3.6, Qwen3.5 | `gdn.cpp`, `gdn_prefill.h`, `kv_arch_adapter.cpp` (`HybridGdnFullAttnAdapter`) | `gdn_layer.metal`, `gdn_chunk_nax.metal`, `gdn_replay.metal` | `9.0 KiB` `dv16_flex_c64` sans onde de traîne sur tous les SKU M5 ; état GDN FP32/FP16 (BF16 interdit) ; instantanés `uma_slab` |
| **Arch-2b : 3:1 SWA-2048 + Global NoPE Dense (`H=6656, hd=128, GQA=16`)** | **Muse-Glimmer-1.5-30B** (`30.5B`) | `qwen_forward.cpp`, `dflash_forward.cpp`, `miv_muse_reasoning_parser.rs` | `attention_nax_prefill.metal` (`hd128 wm4`), `attention_affine4.metal` (`hd128`), `attention_split_kv.metal` (`r16_batched_mt4_hd128`), `rmsnorm_projection.metal` (Sandwich CenteredRMSNorm + `FWHT-64`), `target_verify_gpu.metal` (`microtree4`) | KV hybride (`39L SWA BF16 + 13L Global Affine4_g128`), Tree16 natif `b=16` et micro-arbre sans perte `M=16` `B=4 × 4-node` |
| **Arch-3a : GDN + QSA + 4-Stream HC + PLE (`H=2560, R=320, 512×10`)** | **Qwen3.8-Flash-Next** (`180B-A6.04B`) | `qwen4_forward_ops.h`, `qwen4_index.h`, `qwen4_ple.cpp`, `moe_nax.h` | **`qwen4_hc_projection.metal`** *(dédié)*, `qwen4_{hc_ple,qsa,moe11}.metal`, `moe_nax.metal` (`down_v2_r4`) | Noyaux HC `<2560, 320>` physiquement isolés (`MAX_ROWS=8`, `(p.flags & 2u)` `inj_nax_v2`), indexeur QSA 2-pass réutilisant `a8`, `down_v2_r4` (640-TG), staging PLE `mmap` parallèle à 2 emplacements |
| **Arch-3b : GDN + QSA + 4-Stream HC + PLE (`H=2048, R=256, 256×8`)** | **Qwen4-35B-A3B** (`35B-A3B`) | `qwen4_forward_ops.h`, `qwen4_mtp_ops.h`, `qwen4_index.h`, `moe_nax.h` | **`qwen4_hc_projection_h2048.metal`** *(isolé)*, `moe_nax.metal` (`down_v2_r2_bt`, `M=9..64`), `qwen4_qsa.metal` | Noyaux HC `_h2048` 80-TG physiquement isolés, porte exacte `(E==256 && h==2048)` pour `moe_nax` compartimenté `M<=8` vs `M=9..64` + mise à l'échelle de routage en ligne `0-ULP` + repli `RowExactPortableV1` |
| **Arch-4 : MLA / CSA2 + Sinkhorn HC + Engram + MIVT2.5e** | **DeepSeek-V4.1-Flash-1214** (`763B`), DeepSeek V3 / R1 *(substrat MLA)* | `deepseek_v41_backend.mm`, `deepseek_v41_mivt.mm`, `deepseek_v41_forward.cpp`, `deepseek_engram.cpp`, `kv_arch_adapter.cpp` (`MlaLatentAdapter`) | `deepseek_v41_{backend,mla_csa2,hc,engram,moe_gate}.metal`, `mivt_{moe_decode,verify_nax,wxa8_nax}.metal`, `mla_attention.metal` | `MIVT SyAv 2.5/3-bit` Trellis NAX, CED Prefill (`tail=2,541`), `FP4` CSA2 + Indexeur `FP8` Radix-256/2048, Engram SSD asynchrone `MTLSharedEvent`, `DSpark` MTP 3L par lots + `ContextCopy` |
| **Arch-S : Brouillon Spéculatif (`MTP` / `DFlash2`)** | `z-lab`, `RadixArk`, `incoai` `DFlash2` & `MTP` Natif | `mtp_forward.cpp`, `dflash2*.cpp`, `target_verify_gpu.cpp`, `spec_controller.h` | `mtp_forward.metal`, `dflash2_program.metal`, `dflash_forward.metal`, `target_verify_gpu.metal` | Vérification GPU sans relecture, `DFlash2` 8-SG (KV brouillon `BF16`, ignore automatiquement MTP intégré), prises de caractéristiques Qwen4 alignées upstream (`L_i+1` post-PLE vs moyenne 4-stream HC) |

*(Inventaire complet fichier par fichier des 57 shaders `.metal` et modules `miv/src/` : [`docs/architecture.md`](../../architecture.md).)*

### 2. Évolution des Versions (`v0.0.1` → `v0.1.0` → `v0.2.0` → `v0.2.1` → `v0.2.2` → `v0.2.3` → `v0.2.4`)

| Version | Évolution Architecturale |
|---|---|
| **`v0.0.1`** | Noyau bare-metal Metal 4 / NAX initial prenant en charge **Arch-2 (3:1 GDN + GQA Dense & 256×8 MoE)** avec QMV `MXFP4`/`oQ`, Verify `0-ULP` `W4A16`, Compute ICB `< 2 GiB`, Split-KV `affine4_g128`, `MTP`/`DFlash2` et support démon Provider SPI v2. |
| **`v0.1.0`** | Gamme de produits autonome complète (`MIV.app` + `ninfer-metal-serve`) ; **Arch-1 (Pure GQA Dense/MoE)** & **Arch-4 (substrat MLA)** généralisés ; encodeur propriétaire **`MIVFP4/MIVFP4e`** en 5 étapes ; `174.9 TF` `W4A8` + `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0 ; `512K/1M` `ActKV-Lite + KVMem + Dynamic YaRN` ; audit CI 4 couches SRAM `<= 16 KiB` / `0 B` spill. |
| **`v0.2.0`** | Ajout d'**Arch-3 (GDN + QSA + 4-Stream HC + N-gram PLE)** avec **isolation géométrique physique stricte** entre **`Arch-3a` (`Qwen3.8-Flash-Next`)** et **`Arch-3b` (`Qwen4-35B-A3B`)** ; double prise `DFlash2` alignée upstream ; staging PLE `mmap` parallèle ; passerelle Rust embarquée **Shepherd Model Gateway (`smg`)** avec compatibilité 9-harness & cache L3 de tours d'outils canoniques `PostDecode`. |
| **`v0.2.1`** | **Qwen4-35B-A3B Stage 1–9** : arbre spéculatif hybride `16-row` à priorité d'enveloppe concave isotonique, pipeline GPU `DraftAhead` (`99.83%` d'occupation), `80-TG 62-GPR hc_read _r6` et slab KV dynamique Stage 6D (`41.1–47.2 GiB` UMA mono-flux). **Stage 9C** `DFlash2-Q8-v2` auto-distillé + routage double brouillon **`--draft-policy {v1,v2,auto}`** (`v2` pour `B=1` Thinking, `v1` pour code/no-think/`T=0`/`B≥2`). **`MIV.app`** : sélecteur Qwen4 à 3 modes et catalogue de téléchargement des 3 modèles phares. |
| **`v0.2.2`** | **Extension progressive des slots & frein de marge UMA** : suppression de la barrière TTFT à froid `B=4`/`B=8`, allocation progressive hors thread worker, croissance sécurisée du slab KV Stage 6D-D, diagnostic Top-3 `libproc`, réduction des slots inactifs et `POST /v1/models/{id}/slots`. **`MIV.app`** : modèles de démarrage manquants ignorés avec avertissement, identification à 3 niveaux des téléchargements et moniteur **Network Activity (`NET`)** dans la barre des menus. |
| **`v0.2.3`** | **Moteur dédié Apple10+ (série `M5`), prefill P4 & offload SSD Qwen4-35B-A3B et adaptation Multi-SKU M5** : garde fail-fast Apple10+ (chemins Apple9/M4 supprimés) ; le prefill P4 surpasse Splash 1.9.1 de `≤512 → 256K`, offload SSD `PleRowCache` Q4/Q6 (`auto` par défaut), recouvrement PLE `mmap` Tree16, slots `B=4` parallèles paresseux (`659–685 tok/s`), `index_scores` BF16 par paliers, optimisations KV/préfixe Stage 4–7 ; adaptation `64c Ultra / 40c Max / 20c Pro` ; et publication de **`Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`**. |
| **`v0.2.4`** *(version actuelle)* | **DeepSeek-V4.1-Flash-1214 (`763B`, `MIVT2.5e` local via `encoder/`) & Muse-Glimmer-1.5-30B (`30.5B`, `MIVFP4e` + `DFlash2-MIVFP4`)** : ajout des noyaux isolés **Arch-4** MLA/CSA2/Sinkhorn HC/Engram/DSpark et de l'optimisation `S0–S6-D` (`204.51 GB` résidents + Engram SSD, CED prefill `32K–256K 3.5K–3.7K tok/s`, `PR #6574 MTP 98.14`, MTP par lots `B=2/4` ; encodage local `encoder/` uniquement) ; ajout d'**Arch-2b** `hd=128 GQA=16`, KV hybride officiel (`39L SWA BF16 + 13L Global Affine4_g128`), micro-arbre `M=16` `B=4 × 4-node`, parseur SMG ATEM `reasoning_effort` et mises à jour Téléchargements / Modèles / Quantization Studio dans `MIV.app`. |

### 3. Deux Voies d'Extension de Micro-Noyaux, Règles d'Écriture & Skill Multi-Agent

`ninfer-metal` prend en charge deux méthodes structurées pour ajouter ou faire évoluer des micro-noyaux :
- **Voie A — Intégration au Cœur Principal (`miv/`, GPL-3.0)** : Fusionnez les graphes d'architecture, règles `packer/`/`encoder/` et noyaux `.metal` isolés par géométrie directement dans `libomlx_m5_core_runtime` (héritant automatiquement de `serve/`, `MIV.app`, la hiérarchie KV et les audits CI).
- **Voie B — Micro-Noyau Sidecar Parallèle (Provider SPI v2, Toute Licence)** : Déployez un bundle sidecar isolé sous `~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/` hébergé aux côtés de `miv` via `ninfer-metal-serve --providers-dir` sur `AF_UNIX` sous arbitrage UMA unifié.

Toutes les normes d'écriture de noyaux, lois silicium Apple10 et la boucle d'optimisation de bout en bout sont unifiées et empaquetées en un **Agent Skill agnostique de plateforme** utilisable directement dans **Antigravity, Claude Code, Codex et tout exécuteur standard Agent-Skills** (monté en parallèle via des liens symboliques relatifs dans `.agents/skills/m5-silicon-squeeze`, `.claude/skills/m5-silicon-squeeze` et `.codex/skills/m5-silicon-squeeze`) :

- **[Skill Multi-Agent d'Optimisation Silicium (`skills/m5-silicon-squeeze`)](../../../skills/m5-silicon-squeeze/SKILL.md)** — Mise en service de bout en bout Phase 0 → Stage 5, encodage `MIVFP4e` en une passe, contrats d'écriture de micro-noyaux et workflow d'optimisation roofline.
- **[Microkernel Foundry & Directives d'Écriture](../../microkernel-foundry.md)** — Règles Voie A/B, filtrage explicite architecture+géométrie, isolation physique, marquage `// [MODEL:<Name>]` et repli `RowExactPortableV1`.
- **[Guide d'Optimisation Série Apple M5 (v3.0)](../../silicon-guides/m5-series-optimization-playbook.md)** — L'unique référence faisant autorité pour les 18 lois matérielles Apple10, la matrice de réglage 8-SKU, les équations d'admission UMA et le dépannage sur silicium réel.
- **[Standard de Certification du Cœur (v3.0)](../../standards/core-certification-standard.md)** — Critères obligatoires Gate 1–4, audit à 4 couches de `0 B` spill et pack de preuves lisible par machine.

---

## Remerciements

### Écosystème Service, Passerelle & Modèles
- **[Shepherd Model Gateway (`smg-project/smg`)](https://github.com/smg-project/smg)** *(anciennement SGLang Model Gateway)* — Passerelle de routage de modèles Rust haute performance embarquée dans `serve/` pour les API OpenAI/Anthropic, la compatibilité multi-harness et l'observabilité en streaming.
- **[Équipe Qwen (`Qwen3.5 / 3.6 / 3.8 / Qwen4`)](https://github.com/QwenLM/Qwen3)** — Architectures ouvertes hybrides linéaires/éparses (`GDN`, `QSA`, `4-Stream Hyper-Connections`, `N-gram PLE`) et poids de base alimentant nos noyaux phares M5.
- **[Meta (`Muse-Glimmer-1.5-30B` & `-assistant`)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** — Architecture dense 3:1 SWA-2048 + Global NoPE, contexte natif `1M`, raisonnement canalisé ATEM et brouillon spéculatif natif `block_size=16`.
- **[DeepSeek (`DeepSeek-V4.1-Flash-1214`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** — Attention éparse hybride MLA/CSA2, Sinkhorn Hyper-Connections à 4 flux, mémoire Engram 16M et architecture DSpark MTP 3 couches intégrée.
- **[`jundot/omlx`](https://github.com/jundot/omlx)** — Écosystème d'inférence Apple Silicon et références de quantification `oQ`.
- **[`Neroued/ninfer`](https://github.com/Neroued/ninfer)** — Moteur d'inférence natif de référence inspirant la propriété explicite de la mémoire, l'ordonnancement déterministe et les utilitaires texte C++.
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — `common/jinja` (`llama-jinja`) upstream assurant le rendu de modèles de chat C++ sans Python dans `serve/`.
- **[`p-e-w/heretic`](https://github.com/p-e-w/heretic)** & **[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)** — Cadre de modification de modèles sans entraînement et écosystème MLX Apple Silicon.
- **[`incoai/splash`](https://github.com/incoai/splash)** — Source d'inspiration communautaire d'inférence locale Apple Silicon (y compris la mise en cache L3 de fin de réponse et l'étalonnage des noyaux Hyper-Connection).

### Décodage Spéculatif & Écosystème Brouillon
- **[`z-lab/dflash`](https://github.com/z-lab/dflash)** & **[`bstnxbt/dflash-mlx`](https://github.com/bstnxbt/dflash-mlx)** — Architecture de décodage spéculatif par diffusion par blocs DFlash / DFlash2 et écosystème de brouillons Apple Silicon.
- **[RadixArk / SpecForge](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — Poids brouillons compagnons `Qwen4-35B-A3B-Dflash2` et spécification SGLang PR `#55681` de capture de caractéristiques `L_i+1` post-PLE.
- **[`incoai`](https://huggingface.co/incoai)** — Poids brouillons compagnons `Qwen3.8-Flash-Next-DFlash2` et `Qwen4-35B-A3B-DFlash2` (base upstream de notre [`DFlash2-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2) auto-distillé en Stage 9C) et conception de capture de caractéristiques par moyenne 4-stream HC.
- **Multi-Token Prediction (`MTP`)** & **Vérification Spéculative Couplée par Position** — Têtes de brouillon intégrées avec vérification GPU sans relecture (`position_coupled_v1`).

### Architecture, Quantification & Co-Conception Matérielle
- **Hyper-Connections (`HC`)**, **Qwen Sparse Attention (`QSA`)** & **Engram / Per-Layer Embeddings (`PLE`)** — Mélange résiduel multi-flux, indexation d'attention éparse top-k et plongements par couche indexés par token.
- **[`Gated DeltaNet` (`GDN`)](https://arxiv.org/abs/2412.06464)** & **[`Flash Linear Attention` (`FLA`)](https://github.com/fla-org/flash-linear-attention)** — Noyaux de prefill d'attention linéaire par blocs sous forme WY (`gdn_chunk_nax`) et continuation d'état UMA GPU en un seul CB.
- **[`KVQuant`](https://github.com/SqueezeAILab/KVQuant)**, **[`FOSCAR`](https://github.com/FutureMLS-Lab/FOSCAR)** & **[`FlashDecoding`](https://github.com/Dao-AILab/flash-attention)** — Quantification KV bas-bits `affine4_g128` et décodage Split-KV avec softmax en ligne parallèle.
- **`ActKV-Lite` / `KVMem` / `Quest` & `YaRN` (`Dynamic YaRN`)** — Éviction LRFU, archivage UMA ↔ NVMe à 2 niveaux avec rappel Quest NEON SDOT et extension RoPE NTK-by-parts pour contexte `512K / 1M`.
- **OCP Microscaling (`MXFP4`)**, **NVIDIA `NVFP4`**, **[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)**, **[`QuIP#` / `FWHT`](https://github.com/Cornell-RelaxML/quip-sharp)**, **[`AWQ`](https://github.com/mit-han-lab/llm-awq)**, **[`DuQuant`](https://github.com/Hsu1023/DuQuant)**, **[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** & **`MACaQ`** — Fondements de quantification et de rotation orthogonale derrière le pipeline `MIVFP4` / `MIVFP4e` d'`encoder/`.
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**, **[`SageAttention2`](https://github.com/thu-ml/SageAttention)**, **[`MInference`](https://github.com/microsoft/MInference)**, **[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** & **[`LoRA`](https://arxiv.org/abs/2106.09685)** — Attention prefill NAX tuilée, QK `INT8` + PV `FP16`, parcimonie vertical-slash, recalcul sélectif RAG et LoRA double mode (`merge`/`bypass`).
