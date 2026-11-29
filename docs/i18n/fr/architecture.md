[English](../../architecture.md) | [简体中文](../zh-CN/architecture.md) | [繁體中文](../zh-TW/architecture.md) | [日本語](../ja/architecture.md) | [한국어](../ko/architecture.md) | [Español](../es/architecture.md) | **Français** | [Deutsch](../de/architecture.md)

# Architecture et coexistence multi-modèles

`ninfer-metal` sépare son dépôt en **six produits indépendants de premier niveau** — **`packer/`**, **`encoder/`**, **`miv/`**, **`serve/`**, **`miv-app/`** et **`omlx-extend/`** (aux côtés d'`omlx/` synchronisé avec l'upstream) — qui convergent tous vers un format de poids unique à copie unique `.miv` v2/v2.1 et un seul runtime pur C++20 / Objective-C++ / Metal 4 NAX & Dual-ANE (`miv/`, `libomlx_m5_core_runtime.a`).

---

## Topologie du système (6 produits et hébergement bimode)

```mermaid
flowchart LR
    subgraph Prep["Outillage poids hors ligne (Python)"]
        Packer["packer/m5_artifact.py<br/>Détecteur 2 couches · Pré-tuilage NAX<br/>Transcodage sans perte MXFP4/NVFP4"]
        Encoder["encoder/m5_mivfp4_quantize.py<br/>SpinQuant · AWQ · FWHT-64<br/>GPTQ/LDLQ · Sim-A8 MACaQ"]
    end

    subgraph Desktop["Bureau autonome (miv-app/)"]
        MivApp["MIV.app (SwiftUI macOS)<br/>Cœur embarqué · Studio Quant · Évals"]
    end

    subgraph ServeHost["Serveur autonome (serve/)"]
        Serve["ninfer-metal-serve (C++20)<br/>HTTP/SSE · Web UI (/) · BPE · Jinja<br/>Parseur &lt;think&gt; &amp; &lt;tool_call&gt;"]
        MultiHost["MultiModelHost + ProviderRegistry<br/>Routage O(1) · Plafond UMA · gpu_contended"]
        InProc["LocalEngineBackend (inproc)"]
        UdsClient["UdsSidecarBackend (SPI v2)"]
    end

    subgraph Host["oMLX-extend (omlx-extend/ + omlx/ v0.8.4)"]
        Router["Routeur auto O(1)<br/>detect_adapted()"]
        Stock["Stock oMLX MLX<br/>(Modèles non adaptés intacts)"]
        Enforcer["ProcessMemoryEnforcer<br/>&amp; EnginePool"]
    end

    subgraph Core["Cœur MIV (miv/ · Zéro MLX · Zéro Python)"]
        Daemon["mseries_backendd<br/>AF_UNIX NDJSON RPC v2"]
        Runtime["libomlx_m5_core_runtime.a<br/>Tri-State NAX/QMV · Dual-ANE 2.0<br/>Sage2+MInf · CacheBlend · LoRA"]
    end

    subgraph PathB["Microkernels Voie B (Providers/*/current/provider.json)"]
        SidecarB["Démons externes SPI v2<br/>(MLA / Gemma / cœurs personnalisés)"]
    end

    Packer -- ".miv v2/v2.1" --> Runtime
    Encoder -- "mivfp4 / mivfp4e" --> Packer
    MivApp -- "HTTP/SSE + Outils locaux" --> Serve
    Serve --> MultiHost
    MultiHost --> InProc --> Runtime
    MultiHost --> UdsClient -- "AF_UNIX SPI v2" --> SidecarB
    Router -- "Sans .miv" --> Stock
    Router -- ".miv / auto-repack" --> Daemon --> Runtime
    Router -- "Manifeste Voie B" --> SidecarB
    Enforcer -- "memory_budget / trim_cache / hints" --> Daemon
    Enforcer --> SidecarB
```

---

## 1. Pipeline de poids hors ligne (`packer/` + `encoder/`)

- **`packer/m5_artifact.py`** implémente un **détecteur de compatibilité à deux couches** par en-têtes uniquement en `< 5 ms` (`inspect-source`), la suppression des tenseurs VLM non textuels, l'empaquetage de voies/tuiles NAX à copie unique (`oq_nax_lane_g64_v2`, `mx_nax_tiled_bk128_v1`, `mivfp4_nax_lane_g64_v2`, `direct_bf16_v1` / `direct_f16_v1`), l'intégration `DFlash2` / `MTP` ainsi que le transcodage rapide sans perte `MXFP4` / `NVFP4` → `mivfp4_e2m1`.
- **`encoder/m5_mivfp4_quantize.py`** implémente la quantification hors ligne co-conçue avec le matériel pour les checkpoints `BF16` / `FP16` / `FP8` vers `mivfp4` (`4.50 bpw`, `MIV_GAUSS_I8`) ou `mivfp4e` (`~4.7 bpw`, couches sensibles conservées en `oq_affine_q8_g64_bf16_v1`) : SpinQuant $R_1/R_2$ (avec absorption orthogonale synchrone dans `DFlash2.fc` / `MTP.fc`) → lissage AWQ/DuQuant → Canonical Pad-on-Pack (`K % 64 == 0`) + `FWHT-64` → GPTQ/LDLQ dans le domaine tourné → Simulated-A8 `MACaQ`. Les checkpoints `oQ` existants sont explicitement protégés par `[oq_requant_forbidden]` afin d'être reconditionnés sans perte via `packer/` sur `oq_nax_lane_g64_v2` natif.

---

## 2. Cœur tri-état Metal 4 NAX et Dual-ANE 2.0 (`miv/`)

Un unique fichier de poids `.miv` mappé via `mmap` alimente les trois régimes matériels d'Apple M5 Ultra sans **aucun re-tuilage à l'exécution (empreinte `1.0×`)** et **`0 B` de spills de registres** (`<= 10 KiB` de SRAM TG sur les noyaux W4A8 pour 3 TG/cœur) :

1. **Décodage pur (`M = 1..2`, limité par la bande passante `992 GB/s`)** : `SIMD QMV` `uint4` coalescé (`pretiled_qmv_*_t1/m2`) lisant directement les plans `pi64` / lane-v2 avec RMSNorm fusionné et Argmax GPU en deux étapes.
2. **Vérification spéculative et petits lots (`M = 4..16`)** : `W4A16` NAX `BM=8` (`SK=8`) alimentant `Native MTP` et `DFlash2` (avec attention brouillon à 8 SIMDgroups et réutilisation du tampon circulaire KV `retain_frontier`) sous une stricte **parité `0-ULP`** avec le décodage `T=1`.
3. **Prefill et grands lots (`M >= 32`, limité par le calcul)** :
   - **`INT8×INT8` `W4A8` NAX zéro-LUT / zéro-DRAM** (`150–167 TF` mesurés sur les sous-couches M5 Ultra, `0 B` de spills) : `mivfp4` à moyenne nulle supprime totalement les tampons de somme d'activation `ra` (`8.50 KiB` de SRAM) ; le Mode B `128t BM=64 SWI8` fusionne Gate+Up+SwiGLU+FWHT-64+A8 sans écrire d'activations intermédiaires en DRAM.
   - **Pile d'attention et de contexte** : `2-SG NAX Split-KV` (`affine4_g128` `0-ULP`, `0.5625 B/val`), `Sage2` (`INT8` QK + `FP16` PV), parcimonie dynamique par blocs `MInference` (accélération `3.26×` à 256K, `100%` NIAH), recalcul sélectif RAG `CacheBlend` et attention linéaire sous forme WY `gdn_chunk_nax`.
   - **Co-exécution Dual-ANE 2.0 (`ane_dual_offload.mm`)** : Extraction sans reconversion (y compris `G=64 INT8` symétrique direct `0-ULP` depuis `mivfp4` sans FWHT), décompression à moyenne nulle `skip_ra`, découpage calé sur les vagues 80 cœurs (`17,408 -> 15,360 GPU + 2,048 Dual-ANE`), recouvrement asynchrone inter-étages `gdn_z` sur Dense, déchargement fusionné `MoeSharedExpertFfn` sur MoE et contournement canari auto-calibré (`ane_cal_v3_p31`) garantissant que l'ANE ne dégrade jamais le débit GPU seul.
   - **Mémoire, réutilisation de préfixes et LoRA** : Compute ICB sûr `< 2 GiB` avec double tampon `ar_pipe_[2]`, instantanés d'état GDN en un seul command buffer `QwenUmaContinuation` (`0.22–1.62 ms`), ancres UMA glissantes de pré-décodage sensibles à `<think>` (`+0.02 MB` sur 10 tours), LoRA bimode PEFT/`mlx-lm` (`merge` + échange à chaud `bypass`) et profils de calibration stricts par SKU (`64-GPU` / `80-GPU`).

---

## 3. Serveur autonome (`serve/`) et application de bureau (`miv-app/`)

- **`serve/ninfer-metal-serve`** : Un unique binaire Mach-O C++20 (`cpp-httplib`, `tomlplusplus`, tokenizer BPE `utf8proc`, modèles `llama-jinja`, parseur streaming `<think>` et `<tool_call>` XML/JSON de Qwen, console web embarquée sur `/`). `ProviderRegistry` + `MultiModelHost` exécutent `miv` in-process aux côtés de démons externes SPI v2 Voie B sur un seul port HTTP (`8080` par défaut) sous un plafond UMA unifié et un ordonnancement `gpu_contended`.
- **`miv-app/` (`MIV.app`)** : Application macOS SwiftUI autonome empaquetant `ninfer-metal-serve`, les shaders `.metallib` compilés, des outils modèles Python déplaçables (téléchargements HF/ModelScope, studio de quantification oQ + `MIVFP4`/`MIVFP4e`, benchmarks en bac à sable sur 16 suites) ainsi que la télémétrie serveur dans un unique bundle `.app` autonome.

---

## 4. Provider SPI v2 et coexistence UMA d'`oMLX-extend` (`omlx-extend/` + `omlx/`)

- **Routage automatique O(1)** : `detect_adapted(model_dir)` détecte les artefacts `.miv` / `.omlxm5` (ou les checkpoints auto-reconditionnables) en `< 1 ms` sans lancer de sous-processus. Les modèles non adaptés restent à 100% sur Stock MLX ; les modèles adaptés peuvent revenir à Stock MLX à tout moment via `external_engine: "stock"`.
- **Coordination UMA (Protocole v2)** : `ProcessMemoryEnforcer` impose des plafonds stricts `memory_budget_bytes` (y compris `lora_buffer_bytes` résidents), déclenche l'éviction `trim_cache` en `<= 100 ms` des tranches de préfixes non épinglées avant toute éviction de modèle et envoie `set_scheduler_hint(gpu_contended=true/false)` pour borner les blocs de prefill lorsque des modèles MLX et sidecar tournent simultanément. Chaque sidecar s'exécute dans un groupe de processus isolé via un socket `AF_UNIX` privé par instance.
- **Mise à jour atomique à chaud** : Les versions se décompressent côte à côte sous `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/versions/<tag>/` et s'activent par renommage POSIX atomique du lien symbolique `current`, sans toucher à l'environnement Python d'oMLX.

---

## 5. Filières de release du monorepo

| Filière | Répertoires | Modèle de tag | Workflow |
|---|---|---|---|
| **Cœur + Serveur + Outillage** | `miv/`, `serve/`, `packer/`, `encoder/` | `miv-v0.05` (`<codename>-vX.YZ`) | [`.github/workflows/release-ninfer-metal.yml`](../../../.github/workflows/release-ninfer-metal.yml) |
| **Hôte oMLX-extend** | `omlx-extend/` + `omlx/` | `omlx-extend-vX.Y.Z` / `-mixN` | [`.github/workflows/sync-omlx-extend.yml`](../../../.github/workflows/sync-omlx-extend.yml) |
| **Application de bureau autonome** | `miv-app/` | `./miv-app/build-app.sh` | Bundle macOS `.app` autonome |

---

## Références techniques approfondies

- [Spécification `v0.05` `mivfp4` / `mivfp4e` et Dual-ANE 2.0](../../roadmap/v0.05-mivfp4-native-plan.md)
- [Architecture de portage v2](../../backend/ninfer-m5-porting-architecture-v2.md) · [Format d'artefact `.miv` v1](../../backend/artifact-format-v1.md) · [Contrat de dispatch v1](../../backend/dispatch-contract-v1.md)
- [Frontières matériel / logiciel v1](../../foundations/hardware-software-boundaries-v1.md) · [Standard de certification des cœurs](../../standards/core-certification-standard.md)
