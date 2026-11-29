[English](../../getting-started.md) | [简体中文](../zh-CN/getting-started.md) | [繁體中文](../zh-TW/getting-started.md) | [日本語](../ja/getting-started.md) | [한국어](../ko/getting-started.md) | [Español](../es/getting-started.md) | [Français](../fr/getting-started.md) | **Deutsch**

# Einstieg & Konfiguration

Dieser Leitfaden beschreibt den MLX-freien Build des `miv/`-Kerns und des eigenständigen `serve/`-Servers, das Prüfen und Packen von Gewichten mit `packer/`, das Kodieren von `mivfp4`/`mivfp4e`-Checkpoints mit `encoder/`, das Erstellen der eigenständigen macOS-App `MIV.app` (`miv-app/`), die Integration von **`miv Core Backend`** in `oMLX-extend`, das Anpassen von `serve/config/ninfer-metal.toml` sowie den Aufruf der Low-Level-CLI- und Daemon-Binaries. Wenn du die `oMLX`-macOS-App nutzt, findest du im **[Visuellen Leitfaden zu `oMLX-extend`](omlx-extend-guide.md)** eine 5-Schritte-Tour mit Screenshots.

---

## Voraussetzungen

| Modus | Hardware | Betriebssystem & Toolchain |
|---|---|---|
| **Laufzeit (vorgebautes Bundle / `MIV.app`)** | Apple M5 / M5 Pro / M5 Max / M5 Ultra (`MTLGPUFamilyApple10+`) | `macOS 27+` (keine Xcode-, Python-, MLX- oder Homebrew-Laufzeitabhängigkeiten für `miv/` & `serve/`) |
| **Build aus dem Quellcode** | Apple Silicon (`arm64`) | `macOS 27+`, `Xcode 27+` (macOS-27-SDK), `CMake 3.27+`, `Ninja` (`uv` zusätzlich für `miv-app/`) |

---

## 1. `miv/`-Kern & `serve/`-Server bauen (Ohne MLX / Ohne Python)

Die oberste [`CMakeLists.txt`](../../../CMakeLists.txt) kompiliert `miv/` (Laufzeitbibliothek, vorkompilierte Metal-4-`.metallib`-Shader, `mseries_backendd`, `m5rt_runner`, Probes) und `serve/` (`ninfer-metal-serve` mit eingebetteter Web-UI unter `/`) sauber in getrennte Build-Unterverzeichnisse:

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer

cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOMLX_M5_BUILD_NAX_METALLIB=ON \
  -DOMLX_M5_BUILD_MLX_LEGACY_SMOKE=OFF \
  -DOMLX_M5_BUILD_PROBES=ON \
  -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release

# Eigenständigen Server und Sidecar-Daemon überprüfen
./build/release/serve/ninfer-metal-serve --version
./build/release/miv/mseries_backendd --version

# CTest-Verifikationssuite ausführen
ctest --test-dir build/release --output-on-failure
```

Um das optionale Python-Binding `omlx_m5_native` zu bauen, übergib `-DOMLX_M5_BUILD_PYTHON=ON -DPython_EXECUTABLE=<path-to-python-with-nanobind>`. Entwicklungs-Presets sind in [`CMakePresets.json`](../../../CMakePresets.json) hinterlegt.

---

## 2. Gewichte prüfen, packen (`packer/`) und kodieren (`encoder/`)

### 2.1 Kompatibilitätsdetektor (`packer/m5_artifact.py inspect-source`)

Führe vor der Konvertierung eines Checkpoints eine rein Header-basierte Prüfung in `< 5 ms` aus:

```bash
python3 packer/m5_artifact.py inspect-source --source /path/to/model --json
```

Der Detektor durchläuft Schicht 1 (Graph-Topologie- & Geometrieprüfung) sowie Schicht 2 (Per-Tensor-Quantisierungsplaner + Entfernen von Nicht-Text-VLM-Komponenten) und liefert `"eligible": true` oder einen exakten `blocker_code`.

### 2.2 Vorhandene Checkpoints packen & vor-kacheln (`packer/m5_artifact.py convert`)

Packt `oQ` Affine (`q3–q8`, `g64/g128`), `MXFP4` (`E2M1 × UE8M0`), `BF16`/`FP16`, `DFlash2` und eingebettetes `MTP` in Single-Copy-`.miv`-v2-Container (`--nax-pretile`):

```bash
python3 packer/m5_artifact.py convert \
  --source <model_dir> \
  --output <model_dir>/model.miv \
  --source-repo <repo_id> \
  --nax-pretile
```

### 2.3 `MXFP4` / `NVFP4` transkodieren oder `BF16` / `FP16` / `FP8` quantisieren (`encoder/`)

- **`MXFP4` / `NVFP4` → `mivfp4_e2m1` (`4.50 bpw`, schnelle verlustfreie/hochpräzise Transkodierung)**:
  ```bash
  python3 packer/m5_artifact.py transcode-mivfp4 \
    --source <mxfp4_or_nvfp4_dir> \
    --output <output_dir>/model.miv \
    --source-repo <repo_id>
  ```
- **`BF16` / `FP16` / `FP8` → `mivfp4e` (`~4.7 bpw`, empfohlen) oder `mivfp4` (`4.50 bpw`)**:
  ```bash
  python3 encoder/m5_mivfp4_quantize.py \
    --source <bf16_fp16_or_fp8_dir> \
    --output-dir <output_dir> \
    --tier mivfp4e \
    --preset balanced
  ```
- **`oQ`-Serie (`oQ3–oQ8` / `oQ4e`)**: Eine verlustbehaftete Sekundärkonvertierung nach `mivfp4` ist gesperrt (`[oq_requant_forbidden]`); packe diese direkt mit `packer/m5_artifact.py convert --nax-pretile`, damit sie nativ auf `oq_nax_lane_g64_v2` mit `161–167 TF` laufen.

> Schlanke Weiterleitungs-Shims zur Abwärtskompatibilität bleiben unter `miv/tools/m5_artifact.py` und `miv/tools/m5_mivfp4_quantize.py` bestehen.

---

## 3. Clean-Mac-Release-Bundle

```bash
python3 miv/tools/build_m5_release.py \
  --build-dir build/release \
  --version miv-v0.05 \
  --output-dir dist \
  --allow-no-python
```

Erzeugt `dist/ninfer-metal-miv-v0.05-macos27-arm64.tar.gz` (samt `.sha256`, `provider.json` und `latest.json`), prüft jedes Mach-O-Binary mittels `otool -L` auf reine Apple-System-Frameworks und installiert nach:

```text
~/Library/Application Support/oMLX/Providers/io.ninfer.metal/
├── current -> versions/miv-v0.05/     # Atomarer Symlink für Hot-Update & Rollback
└── versions/
    └── miv-v0.05/
        ├── provider.json
        ├── RELEASE-MANIFEST.json
        ├── bin/                       # ninfer-metal-serve, mseries_backendd, m5rt_runner, Probes
        ├── config/ninfer-metal.toml   # Sofort nutzbare gemeinsame M5+-Standardwerte
        ├── scripts/start_ninfer_serve.sh
        ├── metallib/                  # Vorkompilierte Metal-4-.metallib-Dateien
        ├── calibrations/              # SKU-isolierte JSON-Profile (64-GPU, 80-GPU)
        └── tools/                     # m5_artifact.py, m5_mivfp4_quantize.py, Silicon-Probes
```

---

## 4. Eigenständiger Betrieb mit `serve/` (`ninfer-metal-serve`)

`ninfer-metal-serve` linkt `libomlx_m5_core_runtime.a` direkt, bedient OpenAI-HTTP/SSE-Endpunkte samt eingebetteter Offline-Webkonsole unter `/` und hostet sowohl In-Process-`miv`-Modelle als auch externe Pfad-B-SPI-v2-Microkernel über einen einzigen Port.

### 1-Klick-Start

```bash
# Standardport 8080 (getrennt von oMLX auf 8000), lädt automatisch serve/config/ninfer-metal.toml
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# Wählt automatisch das erste .miv-Modell in ./models oder im oMLX-Modellordner
./serve/scripts/start_ninfer_serve.sh

# Beliebige Prefill-, KV-, Spekulations- oder LoRA-Schalter per Kommandozeile überschreiben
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

### Multi-Microkernel-Hosting (`--providers-dir` / `[[models]]`)

```bash
./build/release/serve/ninfer-metal-serve \
  --providers-dir "$HOME/Library/Application Support/oMLX/Providers" \
  --model-dir /path/to/Qwen3.8-27B \
  --model-dir /path/to/Llama-3.3-70B-Instruct \
  --memory-budget-gb 128
```

### HTTP-Endpunkte

| Endpunkt | Verhalten |
|---|---|
| `GET /` | Eingebettete Offline-MIV-Webkonsole |
| `GET /health` | Bereitschafts-JSON (`status`, `model`, `models[]`, `gpu_contended`, `memory_budget_bytes`, `version`) |
| `GET /metrics` | Prometheus-Metriken (aggregiert + pro `model`/`provider`/`backend_mode`, UMA- & Cache-Statistiken) |
| `GET /v1/models`, `GET /v1/models/:id` | OpenAI-Modellkatalog mit `max_model_len`, `provider_id`, `backend_mode`, LoRA- & Prefill-Telemetrie |
| `POST /v1/chat/completions` | Synchrones JSON + SSE-Streaming, `<think>`-Trennung in `reasoning_content`, Qwen-XML- & JSON-`<tool_call>`-Parsing, `stop`, `usage` |
| `POST /v1/completions` | Rohe Textvervollständigung (synchrones JSON & SSE-Streaming) |

---

## 5. Eigenständige `MIV.app` bauen & starten (`miv-app/`)

`miv-app/` erzeugt eine in sich geschlossene macOS-SwiftUI-Desktop-App mit gebündeltem `ninfer-metal-serve`, kompilierten `.metallib`-Shadern, Modell-Downloader, Quantisierungsstudio für `oQ` + `MIVFP4`/`MIVFP4e` sowie isolierten Genauigkeits- und Kontext-Benchmarks:

```bash
./miv-app/build-app.sh
open dist/MIV.app
```

Wähle unter **Server Settings** dein Modellverzeichnis oder die gemeinsame `ninfer-metal.toml`, um den gebündelten Kern zu starten, oder verbinde dich mit einer laufenden `ninfer-metal-serve`-Instanz. Mit dem 1-Klick-Preset **Full Speed (GPU + ANE)** in den Modelleinstellungen aktivierst du `W4A8` (`auto`) + `Sage2` + `MInference` + Dual-ANE `auto`.

---

## 6. Betrieb neben `oMLX-extend` (`omlx-extend/` + `omlx/`)

```bash
# Provider-SPI-v2-Patch sauber gegen das gepinnte Upstream-jundot/omlx v0.8.4 prüfen
./omlx-extend/scripts/apply_spi_patch.sh --omlx-dir ./omlx --check-only

# Eingebundenes ./omlx per 3-Wege-Merge mit Upstream-Releases synchronisieren
./omlx-extend/scripts/sync_omlx.sh

# Drag-to-Install-macOS-DMG für oMLX-extend erstellen
./omlx-extend/scripts/build_omlx_extend_dmg.sh
```

Sobald `io.ninfer.metal/current/` installiert ist, erkennt `oMLX-extend` automatisch **`miv Core Backend`** (`mseries_backendd`), routet angepasste `.miv`-Modelle in O(1), belässt unangepasste Modelle unverändert auf Stock MLX und stellt den 4-stufigen `prefill_ane_mode`, `W4A8`/`Sage2`/`MInference`/`CacheBlend`, den `MIVFP4`-Quantisierer-Tab sowie das 1-Klick-Preset **Full Speed (GPU + ANE)** bereit.

---

## 7. Gemeinsame Konfiguration (`serve/config/ninfer-metal.toml`)

Sowohl das eigenständige `ninfer-metal-serve` als auch `oMLX-extend` teilen sich [`serve/config/ninfer-metal.toml`](../../../serve/config/ninfer-metal.toml) (von `omlx-extend/config/ninfer-metal.toml` ohne Duplikat verlinkt). Reihenfolge der automatischen Erkennung:

1. `$NINFER_METAL_CONFIG`
2. `./ninfer-metal.toml`
3. `~/.config/ninfer-metal/ninfer-metal.toml`
4. `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/current/config/ninfer-metal.toml`
5. `<exe_dir>/../config/ninfer-metal.toml`
6. `<repo_root>/serve/config/ninfer-metal.toml`

### Wichtige Konfigurationsoptionen

| Schlüssel | Abschnitt | Werte | Beschreibung |
|---|---|---|---|
| `host` / `port` / `api_key` | `[server]` | `"127.0.0.1"`, `8080`, `""` | Einstellungen des eigenständigen HTTP/SSE-Servers (im AF_UNIX-Sidecar-Modus ignoriert) |
| `providers_dir` / `memory_budget_gb` | `[server]` | Pfad(e), Float (GiB) | Wurzelverzeichnis(se) für Pfad-B-SPI-v2-Provider und gesamtes UMA-Limit (Standard `81%` RAM) |
| `max_concurrency` | `[engine]` | `1..8` (Vorlage `4`) | Gleichzeitige Multi-User-Batch-Slots (`B`/`C`) |
| `max_context` | `[engine]` | `1024..1048576` (Vorlage `262144`) | Kontextfensterlänge (`L`, unterstützt `256K+`) |
| `kv_dtype` | `[engine]` | `"bf16"` \| `"affine4_g128"` | KV-Cache-Speicherformat (`affine4_g128` = `0.5625 B/val`, `0-ULP`-verifiziert) |
| `prefill_linear_mode` | `[engine]` | `"auto"` \| `"bf16"` \| `"w4a8"` | Linearpfad im Prefill (`auto` aktiviert `W4A8` für `mivfp4`/`mivfp4e`, `BF16` für `oQ`/`MXFP4`; Decode bleibt stets exaktes `W4A16`) |
| `prefill_attention_mode` | `[engine]` | `"exact_nax"` \| `"sage2"` | Prefill-Attention (`sage2` = `INT8`-QK + `FP16`-PV) |
| `prefill_sparse_minference` | `[engine]` | `true` \| `false` | Dynamische Vertical-Slash-Block-Sparsity auf Basis von `sage2` |
| `prefill_cache_blend` | `[engine]` | `true` \| `false` | Selektive Neuberechnung von Nicht-Präfix-RAG-KV (`CacheBlend`) |
| `prefill_ane_mode` | `[engine]` | `"off"` \| `"auto"` \| `"compact_int8"` \| `"ultra_fp16_swiglu"` | Dual-ANE-2.0-Koausführung (`auto` aktiviert 80-Core-Wave-Trimming + asynchrones `gdn_z` bei Dense, `shared_expert`-Offload bei MoE samt Canary-Bypass-Schutz) |
| `rolling_prefix_cache` / `prefix_cache_gb` | `[engine]` | `bool`, `0..128` | Rollierende Multi-Turn-UMA-Präfix-Wiederverwendung + `<think>`-Anker-Wiederherstellung |
| `lora_adapter` / `lora_mode` | `[engine]` | Pfad, `"merge"` \| `"bypass"` | Natives PEFT-/ `mlx-lm`-LoRA (`merge` = UMA-Fusion zur Ladezeit, `bypass` = `BF16`-Hot-Swap zur Laufzeit) |
| `backend` / `draft_tokens` | `[speculative]` | `"auto"` \| `"none"` \| `"mtp"` \| `"dflash2"`, `0..7` | Spekulatives Backend (`auto` bevorzugt `dflash2`, dann `mtp`, sonst `none`) |
| `sampling_contract` | `[engine]` | `"position_coupled_v1"` \| `"legacy_rejection_v1"` | GPU-Verifikation ohne Readback (`position_coupled_v1` als Standard) |

Vollständig kommentierte Referenz: [`serve/config/ninfer-metal.toml.example`](../../../serve/config/ninfer-metal.toml.example).

---

## 8. Low-Level-CLI, Daemon & C++-Bibliothek (`miv/`)

1. **`m5rt_runner`** — Direkter Token-ID-CLI-Runner (Single-Stream, `B=1..8`-Batch, `DFlash2`/`MTP`, NDJSON-Ausgabe):
   ```bash
   ./build/release/miv/m5rt_runner \
     --artifact /path/to/model.miv \
     --config /path/to/config.json \
     --prompt 151644,8948,198,2610,525,264 \
     --max-context 8192 --max-new-tokens 128
   ```
2. **`mseries_backendd`** — AF_UNIX-NDJSON-RPC-v2-Sidecar-Daemon (`--describe`, `hello`, `load`, `submit`, `cancel`, `reload_lora`, `trim_cache`, `set_scheduler_hint`, `shutdown`):
   ```bash
   ./build/release/miv/mseries_backendd --socket /tmp/ninfer-metal.sock --exit-on-disconnect
   ```
3. **`libomlx_m5_core_runtime.a`** — Direkte Einbettung von `omlx::m5::Engine` über [`miv/include/omlx_m5/engine.h`](../../../miv/include/omlx_m5/engine.h).
4. **`omlx_m5_native`** — Optionales Nanobind-Python-Modul (`-DOMLX_M5_BUILD_PYTHON=ON`).
