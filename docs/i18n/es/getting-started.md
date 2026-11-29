[English](../../getting-started.md) | [简体中文](../zh-CN/getting-started.md) | [繁體中文](../zh-TW/getting-started.md) | [日本語](../ja/getting-started.md) | [한국어](../ko/getting-started.md) | **Español** | [Français](../fr/getting-started.md) | [Deutsch](../de/getting-started.md)

# Inicio y configuración

Esta guía cubre la compilación del núcleo `miv/` sin MLX y del servidor autónomo `serve/`, la inspección y empaquetado de pesos con `packer/`, la codificación de checkpoints `mivfp4`/`mivfp4e` con `encoder/`, la compilación de la aplicación autónoma macOS `MIV.app` (`miv-app/`), la integración de **`miv Core Backend`** con `oMLX-extend`, la personalización de `serve/config/ninfer-metal.toml` y la invocación de los binarios CLI y demonio de bajo nivel. Si utilizas la aplicación macOS `oMLX`, consulta la **[Guía visual de `oMLX-extend`](omlx-extend-guide.md)** para un recorrido de 5 pasos con capturas.

---

## Requisitos previos

| Modo | Hardware | Sistema operativo y herramientas |
|---|---|---|
| **Ejecución (paquete precompilado / `MIV.app`)** | Apple M5 / M5 Pro / M5 Max / M5 Ultra (`MTLGPUFamilyApple10+`) | `macOS 27+` (sin dependencias en tiempo de ejecución de Xcode, Python, MLX ni Homebrew para `miv/` y `serve/`) |
| **Compilación desde código fuente** | Apple Silicon (`arm64`) | `macOS 27+`, `Xcode 27+` (SDK de macOS 27), `CMake 3.27+`, `Ninja` (`uv` adicionalmente para `miv-app/`) |

---

## 1. Compilar el núcleo `miv/` y el servidor `serve/` (sin MLX / sin Python)

El archivo raíz [`CMakeLists.txt`](../../../CMakeLists.txt) compila `miv/` (biblioteca de ejecución, shaders `.metallib` precompilados de Metal 4, `mseries_backendd`, `m5rt_runner`, sondas) y `serve/` (`ninfer-metal-serve` con interfaz web integrada en `/`) de forma limpia en subdirectorios de compilación separados:

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer

cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOMLX_M5_BUILD_NAX_METALLIB=ON \
  -DOMLX_M5_BUILD_MLX_LEGACY_SMOKE=OFF \
  -DOMLX_M5_BUILD_PROBES=ON \
  -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release

# Verificar tanto el servidor autónomo como el demonio sidecar
./build/release/serve/ninfer-metal-serve --version
./build/release/miv/mseries_backendd --version

# Ejecutar la suite de verificación CTest
ctest --test-dir build/release --output-on-failure
```

Para compilar el enlace opcional de Python `omlx_m5_native`, pasa `-DOMLX_M5_BUILD_PYTHON=ON -DPython_EXECUTABLE=<path-to-python-with-nanobind>`. Los perfiles predefinidos de desarrollo están en [`CMakePresets.json`](../../../CMakePresets.json).

---

## 2. Inspeccionar, empaquetar (`packer/`) y codificar (`encoder/`) pesos

### 2.1 Detector de compatibilidad (`packer/m5_artifact.py inspect-source`)

Ejecuta una comprobación de solo cabeceras en `< 5 ms` antes de convertir cualquier checkpoint:

```bash
python3 packer/m5_artifact.py inspect-source --source /path/to/model --json
```

El detector ejecuta la Capa 1 (verificación de topología del grafo y geometría) y la Capa 2 (planificador de cuantización por tensor + recorte de componentes no textuales de VLM) y devuelve `"eligible": true` o un `blocker_code` exacto.

### 2.2 Empaquetar y aplicar premosaico a checkpoints existentes (`packer/m5_artifact.py convert`)

Empaqueta `oQ` Affine (`q3–q8`, `g64/g128`), `MXFP4` (`E2M1 × UE8M0`), `BF16`/`FP16`, `DFlash2` y `MTP` integrado en contenedores `.miv` v2 de copia única (`--nax-pretile`):

```bash
python3 packer/m5_artifact.py convert \
  --source <model_dir> \
  --output <model_dir>/model.miv \
  --source-repo <repo_id> \
  --nax-pretile
```

### 2.3 Transcodificar `MXFP4` / `NVFP4` o cuantizar `BF16` / `FP16` / `FP8` (`encoder/`)

- **`MXFP4` / `NVFP4` → `mivfp4_e2m1` (`4.50 bpw`, transcodificación rápida sin pérdida / alta fidelidad)**:
  ```bash
  python3 packer/m5_artifact.py transcode-mivfp4 \
    --source <mxfp4_or_nvfp4_dir> \
    --output <output_dir>/model.miv \
    --source-repo <repo_id>
  ```
- **`BF16` / `FP16` / `FP8` → `mivfp4e` (`~4.7 bpw`, recomendado) o `mivfp4` (`4.50 bpw`)**:
  ```bash
  python3 encoder/m5_mivfp4_quantize.py \
    --source <bf16_fp16_or_fp8_dir> \
    --output-dir <output_dir> \
    --tier mivfp4e \
    --preset balanced
  ```
- **Serie `oQ` (`oQ3–oQ8` / `oQ4e`)**: La conversión secundaria con pérdida hacia `mivfp4` está bloqueada (`[oq_requant_forbidden]`); empaqueta directamente con `packer/m5_artifact.py convert --nax-pretile` para ejecutarse nativamente sobre `oq_nax_lane_g64_v2` a `161–167 TF`.

> Se mantienen shims ligeros de reenvío por compatibilidad en `miv/tools/m5_artifact.py` y `miv/tools/m5_mivfp4_quantize.py`.

---

## 3. Paquete de distribución para Mac limpio

```bash
python3 miv/tools/build_m5_release.py \
  --build-dir build/release \
  --version miv-v0.05 \
  --output-dir dist \
  --allow-no-python
```

Genera `dist/ninfer-metal-miv-v0.05-macos27-arm64.tar.gz` (junto con `.sha256`, `provider.json` y `latest.json`), audita cada binario Mach-O mediante `otool -L` para asegurar que enlaza únicamente con frameworks del sistema Apple y se instala en:

```text
~/Library/Application Support/oMLX/Providers/io.ninfer.metal/
├── current -> versions/miv-v0.05/     # Enlace simbólico atómico para actualización en caliente y reversión
└── versions/
    └── miv-v0.05/
        ├── provider.json
        ├── RELEASE-MANIFEST.json
        ├── bin/                       # ninfer-metal-serve, mseries_backendd, m5rt_runner, sondas
        ├── config/ninfer-metal.toml   # Valores compartidos listos para M5+
        ├── scripts/start_ninfer_serve.sh
        ├── metallib/                  # Archivos .metallib precompilados de Metal 4
        ├── calibrations/              # Perfiles JSON aislados por SKU (64-GPU, 80-GPU)
        └── tools/                     # m5_artifact.py, m5_mivfp4_quantize.py, sondas de silicio
```

---

## 4. Ejecutar de forma autónoma con `serve/` (`ninfer-metal-serve`)

`ninfer-metal-serve` enlaza directamente `libomlx_m5_core_runtime.a`, sirve endpoints HTTP/SSE compatibles con OpenAI junto a una consola web offline integrada en `/` y aloja tanto modelos `miv` en proceso como microkernels externos SPI v2 de la Vía B en un solo puerto.

### Arranque en 1 clic

```bash
# Puerto 8080 por defecto (separado del 8000 de oMLX), carga automáticamente serve/config/ninfer-metal.toml
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# Seleccionar automáticamente el primer modelo .miv en ./models o en la carpeta de modelos de oMLX
./serve/scripts/start_ninfer_serve.sh

# Sobrescribir cualquier opción de prefill, KV, especulativa o LoRA desde la línea de comandos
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

### Alojamiento multimicrokernel (`--providers-dir` / `[[models]]`)

```bash
./build/release/serve/ninfer-metal-serve \
  --providers-dir "$HOME/Library/Application Support/oMLX/Providers" \
  --model-dir /path/to/Qwen3.8-27B \
  --model-dir /path/to/Llama-3.3-70B-Instruct \
  --memory-budget-gb 128
```

### Endpoints HTTP

| Endpoint | Comportamiento |
|---|---|
| `GET /` | Consola web MIV offline integrada |
| `GET /health` | JSON de estado y disponibilidad (`status`, `model`, `models[]`, `gpu_contended`, `memory_budget_bytes`, `version`) |
| `GET /metrics` | Métricas Prometheus (agregadas + por `model`/`provider`/`backend_mode`, estadísticas de UMA y caché) |
| `GET /v1/models`, `GET /v1/models/:id` | Catálogo de modelos OpenAI con `max_model_len`, `provider_id`, `backend_mode`, telemetría de LoRA y prefill |
| `POST /v1/chat/completions` | JSON síncrono + streaming SSE, separación de `<think>` en `reasoning_content`, análisis de `<tool_call>` en XML y JSON de Qwen, `stop`, `usage` |
| `POST /v1/completions` | Completado de texto sin formato (JSON síncrono y streaming SSE) |

---

## 5. Compilar y ejecutar `MIV.app` autónoma (`miv-app/`)

`miv-app/` compila una aplicación de escritorio SwiftUI autónoma para macOS que incluye `ninfer-metal-serve`, shaders `.metallib` compilados, descargador de modelos, estudio de cuantización oQ + `MIVFP4`/`MIVFP4e` y benchmarks aislados de precisión/contexto:

```bash
./miv-app/build-app.sh
open dist/MIV.app
```

En **Server Settings**, selecciona tu directorio de modelos o el archivo compartido `ninfer-metal.toml` para iniciar el núcleo integrado, o conéctate a una instancia existente de `ninfer-metal-serve`. Usa el perfil predefinido en un clic **Full Speed (GPU + ANE)** en los ajustes del modelo para activar `W4A8` (`auto`) + `Sage2` + `MInference` + Dual-ANE `auto`.

---

## 6. Ejecutar junto a `oMLX-extend` (`omlx-extend/` + `omlx/`)

```bash
# Verificar limpiamente el parche Provider SPI v2 sobre el jundot/omlx v0.8.4 fijado
./omlx-extend/scripts/apply_spi_patch.sh --omlx-dir ./omlx --check-only

# Sincronizar ./omlx integrado con las versiones upstream mediante fusión de 3 vías
./omlx-extend/scripts/sync_omlx.sh

# Generar el paquete DMG arrastrable para macOS de oMLX-extend
./omlx-extend/scripts/build_omlx_extend_dmg.sh
```

Una vez instalado `io.ninfer.metal/current/`, `oMLX-extend` descubre automáticamente **`miv Core Backend`** (`mseries_backendd`), enruta los modelos `.miv` adaptados en O(1), mantiene intactos los modelos no adaptados en Stock MLX y expone los 4 niveles de `prefill_ane_mode`, `W4A8`/`Sage2`/`MInference`/`CacheBlend`, la pestaña del cuantizador `MIVFP4` y el perfil en un clic **Full Speed (GPU + ANE)**.

---

## 7. Configuración compartida (`serve/config/ninfer-metal.toml`)

Tanto `ninfer-metal-serve` autónomo como `oMLX-extend` comparten [`serve/config/ninfer-metal.toml`](../../../serve/config/ninfer-metal.toml) (enlazado simbólicamente desde `omlx-extend/config/ninfer-metal.toml` para evitar duplicación). Orden de precedencia en el autodescubrimiento:

1. `$NINFER_METAL_CONFIG`
2. `./ninfer-metal.toml`
3. `~/.config/ninfer-metal/ninfer-metal.toml`
4. `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/current/config/ninfer-metal.toml`
5. `<exe_dir>/../config/ninfer-metal.toml`
6. `<repo_root>/serve/config/ninfer-metal.toml`

### Opciones clave de configuración

| Clave | Sección | Valores | Descripción |
|---|---|---|---|
| `host` / `port` / `api_key` | `[server]` | `"127.0.0.1"`, `8080`, `""` | Ajustes del servidor HTTP/SSE autónomo (ignorados en modo sidecar AF_UNIX) |
| `providers_dir` / `memory_budget_gb` | `[server]` | ruta(s), flotante (GiB) | Directorio(s) raíz de proveedores SPI v2 de Vía B y límite total de UMA (`81%` de RAM por defecto) |
| `max_concurrency` | `[engine]` | `1..8` (plantilla `4`) | Ranuras de lote concurrentes multiusuario (`B`/`C`) |
| `max_context` | `[engine]` | `1024..1048576` (plantilla `262144`) | Longitud de ventana de contexto (`L`, soporta `256K+`) |
| `kv_dtype` | `[engine]` | `"bf16"` \| `"affine4_g128"` | Almacenamiento de caché KV (`affine4_g128` = `0.5625 B/val`, verificado `0-ULP`) |
| `prefill_linear_mode` | `[engine]` | `"auto"` \| `"bf16"` \| `"w4a8"` | Ruta lineal de prefill (`auto` activa `W4A8` en `mivfp4`/`mivfp4e`, `BF16` en `oQ`/`MXFP4`; la decodificación permanece siempre exacta en `W4A16`) |
| `prefill_attention_mode` | `[engine]` | `"exact_nax"` \| `"sage2"` | Atención de prefill (`sage2` = `INT8` QK + `FP16` PV) |
| `prefill_sparse_minference` | `[engine]` | `true` \| `false` | Dispersión dinámica por bloques vertical-slash sobre `sage2` |
| `prefill_cache_blend` | `[engine]` | `true` \| `false` | Recálculo selectivo de KV para RAG fuera de prefijo (`CacheBlend`) |
| `prefill_ane_mode` | `[engine]` | `"off"` \| `"auto"` \| `"compact_int8"` \| `"ultra_fp16_swiglu"` | Coejecución Dual-ANE 2.0 (`auto` activa recorte de ondas de 80 núcleos + `gdn_z` asíncrono en Dense, descarga `shared_expert` en MoE, con guarda canary de bypass) |
| `rolling_prefix_cache` / `prefix_cache_gb` | `[engine]` | `bool`, `0..128` | Reutilización continua de prefijos en UMA multiturno + recuperación de anclas `<think>` |
| `lora_adapter` / `lora_mode` | `[engine]` | ruta, `"merge"` \| `"bypass"` | LoRA nativo PEFT / `mlx-lm` (`merge` = fusión UMA al cargar, `bypass` = intercambio en caliente `BF16` en ejecución) |
| `backend` / `draft_tokens` | `[speculative]` | `"auto"` \| `"none"` \| `"mtp"` \| `"dflash2"`, `0..7` | Backend especulativo (`auto` prefiere `dflash2`, luego `mtp`, si no `none`) |
| `sampling_contract` | `[engine]` | `"position_coupled_v1"` \| `"legacy_rejection_v1"` | Verificación en GPU sin lectura de vuelta (`position_coupled_v1` por defecto) |

Referencia completa comentada: [`serve/config/ninfer-metal.toml.example`](../../../serve/config/ninfer-metal.toml.example).

---

## 8. CLI de bajo nivel, demonio y biblioteca C++ (`miv/`)

1. **`m5rt_runner`** — Ejecutor CLI directo por IDs de tokens (flujo único, lote `B=1..8`, `DFlash2`/`MTP`, salida NDJSON):
   ```bash
   ./build/release/miv/m5rt_runner \
     --artifact /path/to/model.miv \
     --config /path/to/config.json \
     --prompt 151644,8948,198,2610,525,264 \
     --max-context 8192 --max-new-tokens 128
   ```
2. **`mseries_backendd`** — Demonio sidecar AF_UNIX NDJSON RPC v2 (`--describe`, `hello`, `load`, `submit`, `cancel`, `reload_lora`, `trim_cache`, `set_scheduler_hint`, `shutdown`):
   ```bash
   ./build/release/miv/mseries_backendd --socket /tmp/ninfer-metal.sock --exit-on-disconnect
   ```
3. **`libomlx_m5_core_runtime.a`** — Integra `omlx::m5::Engine` directamente mediante [`miv/include/omlx_m5/engine.h`](../../../miv/include/omlx_m5/engine.h).
4. **`omlx_m5_native`** — Módulo Python opcional con Nanobind (`-DOMLX_M5_BUILD_PYTHON=ON`).
