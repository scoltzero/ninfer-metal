[English](../../getting-started.md) | [简体中文](../zh-CN/getting-started.md) | [繁體中文](../zh-TW/getting-started.md) | [日本語](../ja/getting-started.md) | [한국어](../ko/getting-started.md) | [Español](../es/getting-started.md) | **Français** | [Deutsch](../de/getting-started.md)

# Démarrage et configuration

Ce guide couvre la compilation du cœur `miv/` sans MLX et du serveur autonome `serve/`, l'inspection et l'empaquetage des poids avec `packer/`, l'encodage des checkpoints `mivfp4`/`mivfp4e` avec `encoder/`, la compilation de l'application macOS autonome `MIV.app` (`miv-app/`), l'intégration de **`miv Core Backend`** avec `oMLX-extend`, la personnalisation de `serve/config/ninfer-metal.toml` ainsi que l'appel aux binaires CLI et démon bas niveau. Si vous utilisez l'application macOS `oMLX`, consultez le **[Guide visuel d'`oMLX-extend`](omlx-extend-guide.md)** pour un parcours illustré en 5 étapes.

---

## Prérequis

| Mode | Matériel | OS et chaîne d'outils |
|---|---|---|
| **Exécution (bundle précompilé / `MIV.app`)** | Apple M5 / M5 Pro / M5 Max / M5 Ultra (`MTLGPUFamilyApple10+`) | `macOS 27+` (aucune dépendance d'exécution Xcode, Python, MLX ou Homebrew pour `miv/` et `serve/`) |
| **Compilation depuis les sources** | Apple Silicon (`arm64`) | `macOS 27+`, `Xcode 27+` (SDK macOS 27), `CMake 3.27+`, `Ninja` (`uv` en plus pour `miv-app/`) |

---

## 1. Compiler le cœur `miv/` et le serveur `serve/` (zéro MLX / zéro Python)

Le fichier racine [`CMakeLists.txt`](../../../CMakeLists.txt) compile proprement `miv/` (bibliothèque runtime, shaders Metal 4 `.metallib` précompilés, `mseries_backendd`, `m5rt_runner`, sondes) et `serve/` (`ninfer-metal-serve` avec console web embarquée sur `/`) dans des sous-répertoires de build distincts :

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer

cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOMLX_M5_BUILD_NAX_METALLIB=ON \
  -DOMLX_M5_BUILD_MLX_LEGACY_SMOKE=OFF \
  -DOMLX_M5_BUILD_PROBES=ON \
  -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release

# Vérifier à la fois le serveur autonome et le démon sidecar
./build/release/serve/ninfer-metal-serve --version
./build/release/miv/mseries_backendd --version

# Exécuter la suite de vérification CTest
ctest --test-dir build/release --output-on-failure
```

Pour compiler le binding Python optionnel `omlx_m5_native`, passez `-DOMLX_M5_BUILD_PYTHON=ON -DPython_EXECUTABLE=<path-to-python-with-nanobind>`. Les préréglages de développement se trouvent dans [`CMakePresets.json`](../../../CMakePresets.json).

---

## 2. Inspecter, empaqueter (`packer/`) et encoder (`encoder/`) les poids

### 2.1 Détecteur de compatibilité (`packer/m5_artifact.py inspect-source`)

Effectuez une vérification d'en-têtes uniquement en `< 5 ms` avant de convertir un checkpoint :

```bash
python3 packer/m5_artifact.py inspect-source --source /path/to/model --json
```

Le détecteur exécute la Couche 1 (vérification de topologie et de géométrie du graphe) et la Couche 2 (planificateur de quantification par tenseur + suppression des composants VLM non textuels) et renvoie `"eligible": true` ou un `blocker_code` précis.

### 2.2 Empaqueter et pré-tuiler des checkpoints existants (`packer/m5_artifact.py convert`)

Empaquete `oQ` Affine (`q3–q8`, `g64/g128`), `MXFP4` (`E2M1 × UE8M0`), `BF16`/`FP16`, `DFlash2` et `MTP` intégré dans des conteneurs `.miv` v2 à copie unique (`--nax-pretile`) :

```bash
python3 packer/m5_artifact.py convert \
  --source <model_dir> \
  --output <model_dir>/model.miv \
  --source-repo <repo_id> \
  --nax-pretile
```

### 2.3 Transcoder `MXFP4` / `NVFP4` ou quantifier `BF16` / `FP16` / `FP8` (`encoder/`)

- **`MXFP4` / `NVFP4` → `mivfp4_e2m1` (`4.50 bpw`, transcodage rapide sans perte / haute fidélité)** :
  ```bash
  python3 packer/m5_artifact.py transcode-mivfp4 \
    --source <mxfp4_or_nvfp4_dir> \
    --output <output_dir>/model.miv \
    --source-repo <repo_id>
  ```
- **`BF16` / `FP16` / `FP8` → `mivfp4e` (`~4.7 bpw`, recommandé) ou `mivfp4` (`4.50 bpw`)** :
  ```bash
  python3 encoder/m5_mivfp4_quantize.py \
    --source <bf16_fp16_or_fp8_dir> \
    --output-dir <output_dir> \
    --tier mivfp4e \
    --preset balanced
  ```
- **Série `oQ` (`oQ3–oQ8` / `oQ4e`)** : La conversion secondaire avec perte vers `mivfp4` est bloquée (`[oq_requant_forbidden]`) ; empaquetez directement avec `packer/m5_artifact.py convert --nax-pretile` pour exécuter nativement sur `oq_nax_lane_g64_v2` à `161–167 TF`.

> Des relais légers de compatibilité restent disponibles à `miv/tools/m5_artifact.py` et `miv/tools/m5_mivfp4_quantize.py`.

---

## 3. Bundle de release pour Mac vierge

```bash
python3 miv/tools/build_m5_release.py \
  --build-dir build/release \
  --version miv-v0.05 \
  --output-dir dist \
  --allow-no-python
```

Produit `dist/ninfer-metal-miv-v0.05-macos27-arm64.tar.gz` (plus `.sha256`, `provider.json` et `latest.json`), audite chaque binaire Mach-O via `otool -L` afin de garantir des liens uniquement vers les frameworks système Apple, et s'installe dans :

```text
~/Library/Application Support/oMLX/Providers/io.ninfer.metal/
├── current -> versions/miv-v0.05/     # Lien symbolique atomique pour mise à jour à chaud et rollback
└── versions/
    └── miv-v0.05/
        ├── provider.json
        ├── RELEASE-MANIFEST.json
        ├── bin/                       # ninfer-metal-serve, mseries_backendd, m5rt_runner, sondes
        ├── config/ninfer-metal.toml   # Valeurs par défaut M5+ partagées prêtes à l'emploi
        ├── scripts/start_ninfer_serve.sh
        ├── metallib/                  # Fichiers Metal 4 .metallib précompilés
        ├── calibrations/              # Profils JSON isolés par SKU (64-GPU, 80-GPU)
        └── tools/                     # m5_artifact.py, m5_mivfp4_quantize.py, sondes silicium
```

---

## 4. Exécuter en mode autonome avec `serve/` (`ninfer-metal-serve`)

`ninfer-metal-serve` lie directement `libomlx_m5_core_runtime.a`, expose des endpoints OpenAI HTTP/SSE ainsi qu'une console web hors ligne embarquée sur `/`, et héberge sur un même port aussi bien les modèles `miv` in-process que les microkernels externes SPI v2 Voie B.

### Lancement en 1 clic

```bash
# Port par défaut 8080 (distinct du 8000 d'oMLX), charge automatiquement serve/config/ninfer-metal.toml
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# Sélection automatique du premier modèle .miv dans ./models ou le dossier de modèles d'oMLX
./serve/scripts/start_ninfer_serve.sh

# Surcharger toute option de prefill, KV, spéculatif ou LoRA en ligne de commande
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B \
  --port 8080 \
  --max-context 262144 \
  --kv-dtype affine4_g128 \
  --prefill-linear-mode auto \
  --prefill-attention-mode sage2 \
  --prefill-sparse-minference on \
  --prefill-ane-mode auto \
  --lora /path/to/adapter --lora-mode merge
```

### Hébergement multi-microkernel (`--providers-dir` / `[[models]]`)

```bash
./build/release/serve/ninfer-metal-serve \
  --providers-dir "$HOME/Library/Application Support/oMLX/Providers" \
  --model-dir /path/to/Qwen3.8-27B \
  --model-dir /path/to/Llama-3.3-70B-Instruct \
  --memory-budget-gb 128
```

### Endpoints HTTP

| Endpoint | Comportement |
|---|---|
| `GET /` | Console web MIV hors ligne embarquée |
| `GET /health` | JSON de disponibilité (`status`, `model`, `models[]`, `gpu_contended`, `memory_budget_bytes`, `version`) |
| `GET /metrics` | Métriques Prometheus (agrégées + par `model`/`provider`/`backend_mode`, statistiques UMA et cache) |
| `GET /v1/models`, `GET /v1/models/:id` | Catalogue de modèles OpenAI avec `max_model_len`, `provider_id`, `backend_mode`, télémétrie LoRA et prefill |
| `POST /v1/chat/completions` | JSON synchrone + streaming SSE, séparation `<think>` vers `reasoning_content`, parsing XML et JSON `<tool_call>` de Qwen, `stop`, `usage` |
| `POST /v1/completions` | Complétion de texte brut (JSON synchrone et streaming SSE) |

---

## 5. Compiler et lancer `MIV.app` autonome (`miv-app/`)

`miv-app/` construit une application de bureau macOS SwiftUI autonome intégrant `ninfer-metal-serve`, les shaders `.metallib` compilés, un téléchargeur de modèles, le studio de quantification oQ + `MIVFP4`/`MIVFP4e` et des benchmarks de précision/contexte en bac à sable :

```bash
./miv-app/build-app.sh
open dist/MIV.app
```

Dans **Server Settings**, sélectionnez votre répertoire de modèles ou le fichier partagé `ninfer-metal.toml` pour démarrer le cœur intégré, ou connectez-vous à une instance `ninfer-metal-serve` existante. Utilisez le préréglage en un clic **Full Speed (GPU + ANE)** dans les paramètres du modèle pour activer `W4A8` (`auto`) + `Sage2` + `MInference` + Dual-ANE `auto`.

---

## 6. Exécuter aux côtés d'`oMLX-extend` (`omlx-extend/` + `omlx/`)

```bash
# Vérifier proprement le patch Provider SPI v2 par rapport à jundot/omlx v0.8.4 épinglé
./omlx-extend/scripts/apply_spi_patch.sh --omlx-dir ./omlx --check-only

# Synchroniser ./omlx vendored avec les releases upstream via une fusion 3-way
./omlx-extend/scripts/sync_omlx.sh

# Construire le DMG macOS glisser-déposer d'oMLX-extend
./omlx-extend/scripts/build_omlx_extend_dmg.sh
```

Une fois `io.ninfer.metal/current/` installé, `oMLX-extend` découvre automatiquement **`miv Core Backend`** (`mseries_backendd`), route les modèles `.miv` adaptés en O(1), laisse les modèles non adaptés intacts sur Stock MLX et expose les 4 niveaux de `prefill_ane_mode`, `W4A8`/`Sage2`/`MInference`/`CacheBlend`, l'onglet de quantification `MIVFP4` ainsi que le préréglage en un clic **Full Speed (GPU + ANE)**.

---

## 7. Configuration partagée (`serve/config/ninfer-metal.toml`)

Le serveur autonome `ninfer-metal-serve` et `oMLX-extend` partagent [`serve/config/ninfer-metal.toml`](../../../serve/config/ninfer-metal.toml) (lié symboliquement depuis `omlx-extend/config/ninfer-metal.toml` sans duplication). Ordre de priorité de la découverte automatique :

1. `$NINFER_METAL_CONFIG`
2. `./ninfer-metal.toml`
3. `~/.config/ninfer-metal/ninfer-metal.toml`
4. `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/current/config/ninfer-metal.toml`
5. `<exe_dir>/../config/ninfer-metal.toml`
6. `<repo_root>/serve/config/ninfer-metal.toml`

### Principales options de configuration

| Clé | Section | Valeurs | Description |
|---|---|---|---|
| `host` / `port` / `api_key` | `[server]` | `"127.0.0.1"`, `8080`, `""` | Paramètres du serveur HTTP/SSE autonome (ignorés en mode sidecar AF_UNIX) |
| `providers_dir` / `memory_budget_gb` | `[server]` | chemin(s), flottant (GiB) | Racine(s) des fournisseurs SPI v2 Voie B et plafond UMA total (par défaut `81%` de la RAM) |
| `max_concurrency` | `[engine]` | `1..8` (modèle `4`) | Emplacements de lot concurrents multi-utilisateurs (`B`/`C`) |
| `max_context` | `[engine]` | `1024..1048576` (modèle `262144`) | Longueur de la fenêtre de contexte (`L`, prend en charge `256K+`) |
| `kv_dtype` | `[engine]` | `"bf16"` \| `"affine4_g128"` | Stockage du cache KV (`affine4_g128` = `0.5625 B/val`, vérifié `0-ULP`) |
| `prefill_linear_mode` | `[engine]` | `"auto"` \| `"bf16"` \| `"w4a8"` | Route linéaire de prefill (`auto` active `W4A8` sur `mivfp4`/`mivfp4e`, `BF16` sur `oQ`/`MXFP4` ; le décodage reste toujours en `W4A16` exact) |
| `prefill_attention_mode` | `[engine]` | `"exact_nax"` \| `"sage2"` | Attention de prefill (`sage2` = `INT8` QK + `FP16` PV) |
| `prefill_sparse_minference` | `[engine]` | `true` \| `false` | Parcimonie dynamique par blocs verticale-diagonale par-dessus `sage2` |
| `prefill_cache_blend` | `[engine]` | `true` \| `false` | Recalcul sélectif du cache KV RAG hors préfixe (`CacheBlend`) |
| `prefill_ane_mode` | `[engine]` | `"off"` \| `"auto"` \| `"compact_int8"` \| `"ultra_fp16_swiglu"` | Co-exécution Dual-ANE 2.0 (`auto` active l'ajustement par vagues 80 cœurs + `gdn_z` asynchrone sur Dense, le déchargement `shared_expert` sur MoE, avec garde canari de contournement) |
| `rolling_prefix_cache` / `prefix_cache_gb` | `[engine]` | `bool`, `0..128` | Réutilisation glissante des préfixes UMA sur plusieurs tours + récupération d'ancre `<think>` |
| `lora_adapter` / `lora_mode` | `[engine]` | chemin, `"merge"` \| `"bypass"` | LoRA natif PEFT / `mlx-lm` (`merge` = fusion UMA au chargement, `bypass` = échange à chaud `BF16` à l'exécution) |
| `backend` / `draft_tokens` | `[speculative]` | `"auto"` \| `"none"` \| `"mtp"` \| `"dflash2"`, `0..7` | Backend spéculatif (`auto` privilégie `dflash2`, puis `mtp`, sinon `none`) |
| `sampling_contract` | `[engine]` | `"position_coupled_v1"` \| `"legacy_rejection_v1"` | Vérification GPU sans relecture (`position_coupled_v1` par défaut) |

Référence complète commentée : [`serve/config/ninfer-metal.toml.example`](../../../serve/config/ninfer-metal.toml.example).

---

## 8. CLI bas niveau, démon et bibliothèque C++ (`miv/`)

1. **`m5rt_runner`** — Lanceur CLI direct par IDs de tokens (mono-flux, lot `B=1..8`, `DFlash2`/`MTP`, sortie NDJSON) :
   ```bash
   ./build/release/miv/m5rt_runner \
     --artifact /path/to/model.miv \
     --config /path/to/config.json \
     --prompt 151644,8948,198,2610,525,264 \
     --max-context 8192 --max-new-tokens 128
   ```
2. **`mseries_backendd`** — Démon sidecar AF_UNIX NDJSON RPC v2 (`--describe`, `hello`, `load`, `submit`, `cancel`, `reload_lora`, `trim_cache`, `set_scheduler_hint`, `shutdown`) :
   ```bash
   ./build/release/miv/mseries_backendd --socket /tmp/ninfer-metal.sock --exit-on-disconnect
   ```
3. **`libomlx_m5_core_runtime.a`** — Intégrez directement `omlx::m5::Engine` via [`miv/include/omlx_m5/engine.h`](../../../miv/include/omlx_m5/engine.h).
4. **`omlx_m5_native`** — Module Python Nanobind optionnel (`-DOMLX_M5_BUILD_PYTHON=ON`).
