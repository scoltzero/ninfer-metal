[English](../../microkernel-foundry.md) | [简体中文](../zh-CN/microkernel-foundry.md) | [繁體中文](../zh-TW/microkernel-foundry.md) | [日本語](../ja/microkernel-foundry.md) | [한국어](../ko/microkernel-foundry.md) | [Español](../es/microkernel-foundry.md) | **Français** | [Deutsch](../de/microkernel-foundry.md)

# Microkernel Foundry

`ninfer-metal` (`miv/`) offre une inférence Metal 4 NAX et Dual-ANE au plus près du silicium sur Apple M5+ pour les modèles **Qwen3.5 / Qwen3.6 / Qwen3.8 Hybrides (GDN 3:1 + GQA)** ainsi que les familles généralisées **Attention pure GQA + SwiGLU Dense & MoE** (Qwen2.5/Qwen3, Llama 3/3.1/3.2/3.3, Mistral/Mixtral). **Microkernel Foundry** ouvre ce même substrat runtime, l'outillage `packer/`/`encoder/`, la façade `serve/`, la suite de calibration et le pipeline de certification aux contributeurs humains et aux agents de code qui ajoutent des architectures dotées d'opérateurs spécialisés.

Les familles ouvertes prioritaires incluent **DeepSeek (MLA)**, **Gemma (GeGLU + Logit Softcap)**, **GLM**, **MiniMax** ainsi que les dérivés communautaires quantifiés spécialisés tels que [`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx).

---

## Deux façons de contribuer

### Voie A : PR Mainline → Crédit contributeur (recommandé)

Fusionnez directement le microkernel de votre famille de modèles dans `miv/` au-dessus du substrat partagé Metal 4 NAX **`libomlx_m5_core_runtime`**.

**Fourni par le substrat partagé (`miv/` + `serve/` + `packer/` + `encoder/`) :**
- Runtime d'exécution Metal 4 (`MetalContext`, `MTL4CommandQueue`, double tampon `ar_pipe_[2]`, encodeur Compute ICB `< 2 GiB`, réflexion de barrières `read_write`, coordinateur `Dual-ANE 2.0`).
- Mémoire partagée de cache KV paginé et de préfixes (`KvPagePool`, `SharedKvArenaPool`, comptage de références CoW, `SharedPrefixCache`, ancres `<think>`, `UmaCheckpointPool`, `CacheBlend`).
- Primitives NAX tri-état et de décodage (`mivfp4_nax`, `mxfp4_nax`, `affine_nax`, `bf16_nax`, `moe_nax`, `w4a8_nax` zéro-LUT/zéro-DRAM, `SIMD QMV` coalescé, `Split-KV` / `Flash-NAX`, `Sage2 + MInference`, `gdn_chunk_nax`, `LoRA` bimode).
- Chargeur de conteneurs `.miv` v2/v2.1, détecteur à deux couches et reconditionneur ([`packer/m5_artifact.py`](../../../packer/README.md)), encodeur 5 étapes `mivfp4`/`mivfp4e` ([`encoder/m5_mivfp4_quantize.py`](../../../encoder/README.md)), compteurs matériels `24 MHz`, serveur OpenAI autonome ([`serve/`](../../../serve/README.md)), `MIV.app` ([`miv-app/`](../../../miv-app/README.md)) et démon SPI v2 (`mseries_backendd`).

**Ce qu'ajoute votre PR :** le graphe de couches et le parseur de configuration de l'architecture cible, les règles de correspondance des poids dans `packer/m5_artifact.py` ainsi que les noyaux spécifiques à l'architecture (ex. compression/décompression latente MLA, GeGLU, Softcap, puits à fenêtre glissante ou routeurs MoE personnalisés) apportant un gain net **`>= +10%–12%`** sur micro-sondes DRAM à froid. Votre famille fonctionne automatiquement dans `serve/`, `MIV.app` et `oMLX-extend`, et est référencée avec crédit contributeur dans le tableau des [Modèles pris en charge](README.md).

### Voie B : Sidecar parallèle → PR ou Issue → Attribution au dépôt d'origine

Pour les architectures expérimentales, les formats de poids sur mesure ou les cadences de release indépendantes, publiez un bundle Sidecar SPI v2 isolé sous :

```text
~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/
```

Exposez un lien symbolique atomique `current` contenant `provider.json` qui déclare `supported_topologies`, `supported_model_types`, `artifact_extensions` et un point d'entrée `converter` embarqué (`--source <dir> --output <file> --source-repo <id>`). Soumettez une PR ou une Issue pour l'inscrire dans [`omlx-extend/registry/microkernels.json`](../../../omlx-extend/registry/microkernels.json) (`sync_microkernels.sh`) et référencer votre dépôt dans le catalogue des [Modèles pris en charge](README.md). Aussi bien `oMLX-extend` que le serveur autonome `serve/ninfer-metal-serve --providers-dir` découvrent et hébergent les sidecars Voie B aux côtés de `miv` sous arbitrage UMA unifié.

**Licence :** Les PR Mainline **Voie A** se lient dans `miv/` sous **[GPL-3.0](../../../LICENSE)** (soumissions GPL-3.0, Apache-2.0 ou MIT acceptées) ; les sidecars parallèles **Voie B** communiquent via `AF_UNIX` SPI v2 et peuvent utiliser n'importe quelle licence.

---

## Catalogue des familles de modèles

| Famille d'architecture | Modèles représentatifs | Statut | Voie |
|---|---|---|---|
| **Qwen Hybride (GDN 3:1 + GQA)** | Qwen3.5 / 3.6 / 3.8 Dense (`0.8B–27B`) & MoE (`35B-A3B`, `122B-A10B`) + `DFlash2` / `MTP` | **Livré** (`miv/`) | Voie A (Mainline) |
| **Attention pure GQA + SwiGLU (Dense & MoE)** | Qwen2.5 / Qwen3, Llama 3 / 3.1 / 3.2 / 3.3, Mistral / Mixtral (`head_dim` 64/128/256, QK-norm et porte de sortie optionnelles, `2..256` experts) | **Livré** (`miv/`, vérifié via `packer/ inspect-source`) | Voie A (Mainline) |
| **Multi-Head Latent Attention (MLA)** | Famille DeepSeek V3 / R1 / V3.2 | Ouvert aux PR | Voie A / Voie B |
| **GeGLU / Softcap / Fenêtre glissante** | Famille Gemma 2 / 3 / 4 | Ouvert aux PR | Voie A |
| **Architectures MoE personnalisées / Hybrides** | GLM-4/5, MiniMax, Mamba-2, dérivés communautaires quantifiés (`heretic-mlx`) | Ouvert aux PR | Voie A / Voie B |

---

## Boucle de développement et de certification en quatre étapes

1. **Calibrer le Mac cible (`Stage B: H0 + H1`)** : Mesurez $B_{\text{DRAM}}$, $C_{\text{SLC}}$, $P_{\text{NAX}}$ et $I_{\text{ridge}}$ via `omlx_m5_probe` / balayages DMA `H0` et balayages d'opérateurs `H1` ; normalisez tous les seuils d'acceptation aux constantes silicium mesurées.
2. **Commencer par une micro-sonde DRAM à froid (`~50–100` lignes)** : Mesurez des sondes autonomes en DRAM froide (`working set >= 3–4 × C_SLC`, `>= 30` médianes à barrière série). Ne conservez que les noyaux apportant **`>= +10%–12%`** de gain net et supprimez les PSO perdants avant d'ouvrir une PR.
3. **Profilage des sous-couches et audit Apple10 zéro-spill à 4 couches** : Profilez les sous-couches GPU via `omlx_m5_hw_counter_probe` et exécutez `python3 scripts/verify_apple10_sram_spills.py --all` (`<= 16 KiB` de SRAM TG globale, `<= 10 KiB` de SRAM TG W4A8, **`0 B` de spills de registres AGX**, validation propre `MTL_SHADER_VALIDATION=1`).
4. **Soumettre le dossier de preuves lisible par machine en 5 fichiers** : Joignez `certification-evidence/<core-id>-<version>-<sku>/` contenant `h0-capability.json`, `h1-calibration-<sku>.json`, `dim-a-f-bench.json`, `parity-report.json` (`0-ULP` + PPL + Multi-Needle NIAH) et `otool-audit.txt` (frameworks système Apple uniquement + sortie CTest).

---

## Lectures indispensables pour contributeurs et agents

- **[Silicon-Squeeze Core-Authoring Skill](../../dim-guides/qwen-mxfp4-oq4e-silicon-squeeze-skill.md)** — Méthodologie bare-silicon `MTLGPUFamilyApple10+` prête à être chargée dans des agents de code.
- **[Standard de certification des cœurs](../../standards/core-certification-standard.md)** — Critères exacts des portes 1 à 4, contrat Provider SPI v2, seuils Roofline et règles de certification Tier 1 / Tier 2.
- **[Guide d'optimisation Apple série M5](../../silicon-guides/m5-series-optimization-playbook.md)** — Calculs d'occupation de threadgroup `32 KiB`, équations d'admission mémoire unifiée et passage à l'échelle Base / Pro / Max / Ultra.
