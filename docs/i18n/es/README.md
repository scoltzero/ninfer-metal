<p align="center"><img src="../../assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>Suite nativa de inferencia LLM sobre Metal 4 NAX, Compute ICB y Dual-ANE para Apple M5+ (nombre en clave del núcleo: <code>miv</code>)</strong>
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

[English](../../../README.md) | [简体中文](../zh-CN/README.md) | [繁體中文](../zh-TW/README.md) | [日本語](../ja/README.md) | [한국어](../ko/README.md) | **Español** | [Français](../fr/README.md) | [Deutsch](../de/README.md)

</div>

---

**`ninfer-metal`** es una suite de inferencia LLM escrita en C++20 / Objective-C++ / Metal 4 puro, diseñada para Apple Silicon con **Neural Accelerators (NAX)**, **Compute ICB** y **Dual-ANE** por hardware (`M5 / M5 Pro / M5 Max / M5 Ultra`, `MTLGPUFamilyApple10+`, `macOS 27+`).

- **Sin Python, sin entorno de ejecución MLX (`miv/` + `serve/`)**: Distribuye binarios Mach-O para Mac limpios (`ninfer-metal-serve`, `mseries_backendd`, `m5rt_runner` y sondas de hardware) junto con shaders `.metallib` precompilados de Metal 4 enlazados exclusivamente con frameworks del sistema Apple — sin dependencias de ejecución de Xcode, Python ni Homebrew.
- **Aplicación de escritorio nativa para macOS (`miv-app/`, incluida)**: **`MIV.app`** en SwiftUI nativo que empaqueta `ninfer-metal-serve`, una consola web offline en `/`, gestor de descargas de modelos, estudio de cuantización oQ y `MIVFP4`/`MIVFP4e`, benchmarks aislados de precisión/contexto y perfiles de conexión de cliente en un clic — lista para compilar y ejecutar de forma independiente sin instalar oMLX ni Python.
- **Servidor OpenAI autónomo (`serve/`)**: Un único binario C++20 (`ninfer-metal-serve`) que aloja `miv` en proceso y microkernels SPI v2 de la Vía B en paralelo sobre un solo puerto HTTP/SSE (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`), con tokenizador BPE en C++, plantillas de chat Jinja, separación de `<think>` en `reasoning_content` y análisis de `<tool_call>` en XML/JSON de Qwen.
- **Motor NAX triestado de copia única y pila de prefill `256K`**: El premosaico offline `.miv` v2/v2.1 alimenta `SIMD QMV` coalescido para `M=1..2`, verificación especulativa `W4A16` `0-ULP` para `M=4..16` (`Native MTP` / `DFlash2`) y prefill NAX `INT8×INT8` `W4A8` para `M>=32` (`150–167 TF`, `0 B` de derrames de registros) + `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0 desde una sola copia residente de pesos (`1.0×`), con caché KV `affine4_g128`, reutilización continua de prefijos en UMA compatible con `<think>` y LoRA de modo dual (`merge`/`bypass`).
- **Coexistencia directa con `oMLX-extend` (`omlx-extend/` + `omlx/`)**: Extiende `jundot/omlx` upstream (`v0.8.4`) con **`miv Core Backend`** sobre un sidecar `AF_UNIX` Provider SPI v2 — los modelos `.miv` adaptados se enrutan automáticamente en O(1), los modelos no adaptados permanecen intactos en Stock MLX y los modelos del sidecar y de MLX comparten la UMA bajo un único presupuesto de memoria.

### Estructura del repositorio (6 productos separados)

| Directorio | Producto | Responsabilidad |
|---|---|---|
| [`miv/`](../../../miv/) | **Núcleo MIV** | Runtime puro C++20 / ObjC++ / Metal 4 NAX y Dual-ANE (`libomlx_m5_core_runtime.a`), kernels `.metallib`, demonio SPI v2 `mseries_backendd` y `m5rt_runner` |
| [`serve/`](../../../serve/) | **Servidor autónomo** | Servidor OpenAI HTTP/SSE nativo en C++20 (`ninfer-metal-serve`), interfaz web integrada (`/`), configuración compartida `ninfer-metal.toml` y arranque en 1 clic `start_ninfer_serve.sh` |
| [`packer/`](../../../packer/) | **Empaquetador y detector de artefactos** | Empaquetador de contenedores `.miv` v2/v2.1, reempaquetador offline de carriles/mosaicos NAX y detector de compatibilidad de dos capas en `< 5 ms` (`m5_artifact.py`) |
| [`encoder/`](../../../encoder/) | **Codificador `MIVFP4` / `MIVFP4e`** | Cuantizador offline de 5 etapas codiseñado con el hardware (SpinQuant + AWQ + FWHT-64 + GPTQ/LDLQ + Simulated-A8 MACaQ) y transcodificador sin pérdida de `MXFP4`/`NVFP4` (`m5_mivfp4_quantize.py`) |
| [`miv-app/`](../../../miv-app/) | **Aplicación de escritorio MIV** | Aplicación macOS autónoma en SwiftUI (`MIV.app`) que integra `ninfer-metal-serve`, herramientas de modelos, estudio de cuantización y benchmarks de evaluación |
| [`omlx-extend/`](../../../omlx-extend/) | **Capa de aplicación `oMLX-extend`** | Capa delgada Provider SPI v2, scripts de sincronización de 3 vías con `jundot/omlx` (`omlx/`) upstream, empaquetador DMG y registro de microkernels |

---

## Rendimiento de un vistazo

![Aceleración de decodificación de flujo único y especulativa 0-ULP](../../assets/charts/decode-speedup.svg)

![Rendimiento de prefill en frío de 1K a 256K y aceleración de TTFT en 256K](../../assets/charts/prefill-scaling.svg)

![Escalado de rendimiento agregado con concurrencia multiusuario](../../assets/charts/concurrency-scaling.svg)

Medido en hardware físico Apple M5 Ultra (`80-GPU / 256 GiB` y `64-GPU / 96 GiB`) en subprocesos limpios y aislados:
- **Decodificación y especulativa `0-ULP`**: `Qwen3.8-27B` alcanza **`186.74 tok/s`** (`DFlash2`, `2.89×` AR) y **`140.48 tok/s`** (`Native MTP`, `+36.0%` frente a oMLX estándar); `Qwen3.6-35B-A3B` logra **`216.44 tok/s`** en AR puro (`+23.7%`) y **`846.29 tok/s`** con `B=8` (`+52.6%`); `27B` `B=4` con `DFlash2` llega a **`500.57 tok/s`** (`3.37×–3.83×` oMLX).
- **Prefill en frío `1K–256K` (Fase 3.1)**: `W4A8 + Sage2 + MInference` sostiene **`2,832 tok/s`** (`oQ4e`) / **`2,715 tok/s`** (`MXFP4`) en `32K` y completa el **prefill en frío de `256K` en `106.7 s` (`2,457 tok/s`) / `110.5 s` (`2,371 tok/s`)** — **`3.20×–3.26×`** más rápido que `v0.03 BF16`, con **`192/192` (`100%`) en Multi-Needle NIAH** y `0 B` de derrames de registros en `2,656` PSO auditados.
- Las cinco gráficas (incluida la estabilidad en `64K` y la memoria plana de UMA en reutilización continua multiturno) y las tablas completas de hardware figuran en las **[Notas de lanzamiento de `miv-v0.05`](miv-v0.05-changelog.md)** y la **[Matriz de aceptación `1K–256K` de la Fase 3.1](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md)**.

---

## Modelos soportados, empaquetador, codificador y microkernels

### 1. Empaquetador y detector de compatibilidad ([`packer/m5_artifact.py`](../../../packer/README.md))

Antes de empaquetar o cargar cualquier checkpoint, el **Detector de compatibilidad de dos capas en O(1)** integrado (`inspect-source`, `< 5 ms`, solo lectura de cabeceras sin leer pesos) informa directamente si un modelo es compatible y por qué:
- **Capa 1 (Compuerta de capacidades del grafo)**: Valida la topología, `head_dim`, los parámetros GDN / GQA, la geometría MoE, `q_norm`/`k_norm` opcionales, la compuerta de salida de atención opcional y `lm_head` compartido.
- **Capa 2 (Planificador de reempaquetado por tensor)**: Inspecciona el formato de cuantización de cada tensor de pesos, descarta automáticamente torres no textuales de VLM (`visual.*`, `vision_tower.*`, `audio_tower.*`, etc.) y emite diagnósticos `blocker_code` exactos para esquemas no soportados (p. ej., `.qweight` de AWQ/GPTQ o MLA).

| Familia de pesos de origen | Formatos soportados | Disposición NAX en `.miv` v2/v2.1 empaquetado | Notas |
|---|---|---|---|
| **Serie Affine `oQ`** | `q3`, `q4`, `q5`, `q6`, `q8` (`g64` / `g128`, incl. `oQ4e` mixto y `affine8`) | `oq_nax_lane_g64_v2` / `oq_nax_lane_g128_v2` (compat. `oq_nax_tiled_g64_v1`) | Disposición de carriles NAX sin copias; prefill nativo `W4A8` de `161–167 TF` + decodificación exacta `W4A16` |
| **Serie `MXFP4`** | MLX `MXFP4` y `compressed-tensors` `mxfp4-pack-quantized` (`E2M1 × UE8M0`, `g32`) | `mx_nax_tiled_bk128_v1` (o transcodificación sin pérdida a `mivfp4_e2m1`) | Prefill nativo `W4A8` de `150–155 TF` + decodificación `0-ULP`; soporta modelos mixtos `MXFP4 + affine8` por capa |
| **Precisión completa** | `BF16`, `FP16` (y mixtos por tensor `BF16`/`FP16` + cuantizado) | `direct_bf16_v1` / `direct_f16_v1` | Empaquetado directo sin pérdida para checkpoints sin cuantizar o pesos borrador `DFlash2` |
| **`MIVFP4` / `MIVFP4e` nativo** | `mivfp4_e2m1_g64_s16_v1`, `mivfp4_gauss_g64_s16_v1` (`+ q8_lane_v2`) | `mivfp4_nax_lane_g64_v2` / `mivfp4_expert_nax_lane_g64_v2` | Copia única de `4.50 bpw` / `~4.7 bpw`, Canonical Pad-on-Pack (`K % 64 == 0`), sobrecarga de punto cero `ra` igual a `0` |
| **Especulativos complementarios** | `DFlash2DraftModel` (`BF16`), cabezas `MTP` integradas | `.miv` nativo (`extract-mtp` / `bundle-mtp`) | Reempaquetados conjuntamente con los checkpoints objetivo |

### 2. Codificador y enrutamiento de formatos de origen ([`encoder/m5_mivfp4_quantize.py`](../../../encoder/README.md))

El codificador offline incluye un clasificador de origen basado solo en cabeceras (`classify_mivfp4_source`) que aplica el enrutamiento óptimo para los formatos de pesos principales:

| Formato de origen | Política del codificador | Artefacto de salida | Motivo |
|---|---|---|---|
| **`MXFP4` / `NVFP4`** | **Transcodificación sin pérdida / alta fidelidad** (`transcode-mivfp4`) | `mivfp4_e2m1_g64_s16_v1` (`4.50 bpw`) | Pliega las subescalas `G=16` directamente en el espacio entero (`>99.8%` de bloques `0-ULP` en `MXFP4`, transferencia de alta fidelidad `g16 E4M3` en `NVFP4`) en cuestión de segundos |
| **Serie `oQ` (`oQ3–oQ8` / `oQ4e`)** | **Conversión secundaria prohibida** (`[oq_requant_forbidden]`) | **Recomendado: reempaquetado nativo `miv` con `packer/`** (`oq_nax_lane_g64_v2`) | Los pesos `oQ` ya se ejecutan de forma nativa a `161–167 TF` INT8×INT8 en `miv/`; la recuantización de 4 bits con pérdida está bloqueada en la interfaz y la CLI por defecto (solo se permite como modelo auxiliar de sensibilidad con 4× menos memoria) |
| **`BF16` / `FP16` / `FP8`** | **Cuantización y reempaquetado completo en 5 etapas** (o reempaquetado sin pérdida `BF16`/`FP16` vía `packer/`) | `mivfp4` (`4.50 bpw`, `MIV_GAUSS_I8`) o `mivfp4e` (`~4.7 bpw`, mixto `+ q8_lane_v2`) | Ejecuta SpinQuant $R_1/R_2$ offline (absorbiendo de forma síncrona `DFlash2.fc` / `MTP.fc`) → suavizado AWQ/DuQuant → Pad-on-Pack + `FWHT-64` → GPTQ/LDLQ → Simulated-A8 `MACaQ` |

### 3. Familias de modelos soportadas por el núcleo `miv` y catálogo de microkernels

`miv/` ya no depende de una lista blanca rígida de `model_type`; cualquier checkpoint que supere `packer/m5_artifact.py inspect-source` y `QwenForward::supports_config` se ejecuta de forma nativa en Metal 4 NAX:

| Familia de modelos / Topología | Variantes y geometría soportadas | Formatos | Modo | Crédito / Fuente |
|---|---|---|---|---|
| **Qwen3.5 / 3.6 / 3.8 Hybrid Dense** (`gdn_hybrid_gqa`) | `0.8B – 27B`, 3:1 GDN + GQA, `Native MTP` y `DFlash2` opcionales, recorte de texto VLM | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | Vía A (Mainline) | núcleo `ninfer-metal` |
| **Qwen3.5 / 3.6 / 3.8 Hybrid MoE** (`gdn_hybrid_gqa` + MoE) | `35B-A3B`, `122B-A10B` (`256×8` + experto compartido), `DFlash2` / `MTP` | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | Vía A (Mainline) | núcleo `ninfer-metal` |
| **Pure-Attention GQA + SwiGLU universal** (`pure_gqa_swiglu`) | Dense y MoE (`2..256` expertos, `top-1..8`, experto compartido opcional); p. ej. **Qwen2.5 / Qwen3, Llama 3/3.1/3.2/3.3, Mistral / Mixtral** (`head_dim` `64/128/256`, `q_norm`/`k_norm` opcionales, `attn_output_gate` opcional, `lm_head` compartido) | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | Vía A (Mainline) | núcleo `ninfer-metal` |
| **Modelos borrador especulativos** (`dflash2_draft`, `MTP`) | `DFlash2DraftModel` (ecosistema Qwen3.5–3.8 de 0.8B–122B) y `MTP` integrado | `BF16`, `oQ`, `MXFP4`, `MIVFP4` | Vía A (Mainline) | núcleo `ninfer-metal` |
| *DeepSeek MLA, Gemma (GeGLU/Softcap), GLM, MiniMax, enrutadores personalizados* | *Operadores específicos de arquitectura* | *Abierto* | Vía A / Vía B | **[Unirse a Microkernel Foundry →](microkernel-foundry.md)** |

Los colaboradores y agentes de código pueden ampliar este catálogo mediante **[Microkernel Foundry](microkernel-foundry.md)** (PR Mainline de Vía A con crédito al colaborador, o sidecar paralelo SPI v2 de Vía B registrado en [`omlx-extend/registry/microkernels.json`](../../../omlx-extend/registry/microkernels.json)).

---

## Inicio rápido

### 1. Compilar el núcleo `miv/` y el servidor autónomo `serve/` (sin MLX / sin Python)

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOMLX_M5_BUILD_NAX_METALLIB=ON \
  -DOMLX_M5_BUILD_MLX_LEGACY_SMOKE=OFF \
  -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release
```

### 2. Inspeccionar, empaquetar o codificar un modelo

```bash
# Comprobar compatibilidad en < 5 ms
python3 packer/m5_artifact.py inspect-source --source /path/to/model --json

# Reempaquetar oQ / MXFP4 / BF16 / FP16 a .miv v2
python3 packer/m5_artifact.py convert --source /path/to/model --output /path/to/model/model.miv --source-repo org/model --nax-pretile

# O cuantizar BF16 / FP16 / FP8 a mivfp4e (o transcodificar MXFP4 / NVFP4)
python3 encoder/m5_mivfp4_quantize.py --source /path/to/bf16-or-fp8 --output-dir /path/to/out-mivfp4e --tier mivfp4e
```

### 3. Iniciar `serve/`, `MIV.app` u `oMLX-extend`

```bash
# Servidor OpenAI autónomo en 1 clic (carga automáticamente serve/config/ninfer-metal.toml, puerto 8080 por defecto)
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# Aplicación autónoma MIV.app en SwiftUI para macOS
./miv-app/build-app.sh
open dist/MIV.app

# Verificar la capa de coexistencia SPI v2 de oMLX-extend
./omlx-extend/scripts/apply_spi_patch.sh --omlx-dir ./omlx --check-only
```

---

## Explorar más

| Guía | Qué encontrarás |
|---|---|
| **[Guía visual de `oMLX-extend`](omlx-extend-guide.md)** | Recorrido de 5 pasos con capturas de `oMLX` en macOS: tarjetas de microkernels, insignias de motor activo, enrutamiento automático / selector Stock MLX, MTP / DFlash2 y KVQuant de 4 bits, y configuración compartida en 1 clic |
| **[Inicio y configuración](getting-started.md)** | Requisitos previos, compilación CMake sin MLX (`miv/` + `serve/`), uso de `packer/` y `encoder/`, compilación de `MIV.app`, arranque en 1 clic `serve/scripts/start_ninfer_serve.sh`, configuración del sidecar `oMLX-extend`, `serve/config/ninfer-metal.toml` (incl. opciones de prefill/ANE/LoRA) y uso de CLI/demonio de bajo nivel |
| **[Arquitectura y coexistencia](architecture.md)** | Arquitectura raíz de 6 productos, núcleo triestado Metal 4 NAX + Dual-ANE 2.0 (`miv/`), `serve/` y `miv-app/` autónomos, Provider SPI v2, enrutamiento automático O(1), coordinación de memoria UMA y actualización atómica por enlace simbólico |
| **[Microkernel Foundry](microkernel-foundry.md)** | Guía para colaboradores y agentes de código para añadir microkernels de nuevas familias de modelos M5+ (DeepSeek MLA, Gemma, GLM, MiniMax) sobre el sustrato compartido Metal 4 NAX y el Silicon-Squeeze Skill |
| **[Notas de lanzamiento (`miv-v0.05`)](miv-v0.05-changelog.md)** | Gráficas y matriz de prefill `1K–256K` de Fase 3.1 (`3.26×` en 256K, `150–167 TF`), `mivfp4`/`mivfp4e` + Dual-ANE 2.0, `MIV.app`, división en 6 productos, auditorías `otool -L` / cero derrames, además de las bases [`miv-v0.02`](../../releases/miv-v0.02-changelog.md) y [`miv-v0.01`](miv-v0.01-changelog.md) |
| **[Hoja de ruta](roadmap.md)** | Hitos planificados y especificaciones de diseño |
| **[Índice de documentación](../../README.md)** | Réplica completa de documentación en 8 idiomas, guías de hardware, calibraciones por SKU (`64-GPU` / `80-GPU`), especificaciones de backend y estándares de certificación |

---

## Agradecimientos

### Ecosistema, servicio e inferencia especulativa
- **[`jundot/omlx`](https://github.com/jundot/omlx)** — Servidor de inferencia oMLX upstream y aplicación macOS extendida mediante `oMLX-extend`.
- **[`Neroued/ninfer`](https://github.com/Neroued/ninfer)** — Motor de inferencia nativo de referencia que inspira la propiedad explícita de memoria, la planificación determinista y las utilidades de texto en C++.
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — `common/jinja` (`llama-jinja`) upstream que habilita el renderizado de plantillas de chat en C++ sin Python dentro de `serve/`.
- **[`z-lab/dflash`](https://github.com/z-lab/dflash)** y **[`bstnxbt/dflash-mlx`](https://github.com/bstnxbt/dflash-mlx)** — Arquitectura de decodificación especulativa por difusión en bloques DFlash / DFlash2 y ecosistema de modelos borrador para Apple Silicon.
- **[`p-e-w/heretic`](https://github.com/p-e-w/heretic)** y **[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)** — Framework Heretic upstream de modificación de modelos sin reentrenamiento, su puerto MLX para Apple Silicon y pesos cuantizados de la comunidad.

### Técnicas de optimización de decodificación
- **[`KVQuant`](https://github.com/SqueezeAILab/KVQuant)** y **[`FOSCAR`](https://github.com/FutureMLS-Lab/FOSCAR)** — Cuantización de caché KV de bajos bits y atención de decodificación con plegado afín detrás de los kernels `0-ULP` `affine4_g128` sobre Metal 4 NAX de `miv`.
- **[`FlashDecoding`](https://github.com/Dao-AILab/flash-attention)** — Reducción paralela Split-KV con softmax en línea que mantiene un rendimiento de decodificación plano desde contextos de `2K` hasta `64K+`.
- **Multi-Token Prediction (`MTP`)** y **Verificación especulativa acoplada a posición** — Cabezas borrador integradas con verificación en GPU sin lectura de vuelta (`position_coupled_v1`) y reutilización continua de prefijos en UMA compatible con `<think>`.
- **[`LoRA`](https://arxiv.org/abs/2106.09685)** (HF PEFT y `mlx-lm`) — Modo dual con fusión de mosaicos NAX al cargar (`merge`) e intercambio en caliente de bajo rango en `BF16` en ejecución (`bypass`).

### Técnicas de prefill, cuantización y codiseño con el hardware
- **OCP Microscaling (`MXFP4`)** y **NVIDIA `NVFP4`** — Formatos de pesos microescalados `E2M1` de 4 bits acelerados nativamente en Apple10 NAX y transcodificados sin pérdida a `mivfp4_e2m1`.
- **[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)** y **[`QuIP#` / Fast Walsh-Hadamard Transform (`FWHT`)](https://github.com/Cornell-RelaxML/quip-sharp)** — Rotaciones ortogonales Cayley-SGD offline ($R_1 / R_2$) y transformadas de incoherencia `FWHT-64` a nivel de registros que suprimen valores atípicos de activación para prefill `INT8×INT8` `W4A8`.
- **[`AWQ`](https://github.com/mit-han-lab/llm-awq)** y **[`DuQuant`](https://github.com/Hsu1023/DuQuant)** — Suavizado de canales sensible a activaciones migrado offline a las proyecciones acopladas y pesos de normalización.
- **[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** y **`MACaQ`** — Propagación de errores hessianos en dominio rotado y pulido discreto por coordenadas con `INT8` simulado que sustentan la canalización `mivfp4` / `mivfp4e` de `encoder/`.
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**, **[`SageAttention2` (`Sage2`)](https://github.com/thu-ml/SageAttention)**, **[`MInference`](https://github.com/microsoft/MInference)** y **[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** — Atención de prefill paginada en mosaicos NAX, cuantización `INT8` QK + `FP16` PV, dispersión dinámica por bloques vertical-slash (`3.26×` de aceleración en 256K con `100%` en NIAH) y recálculo selectivo de KV para RAG.
- **[`Gated DeltaNet` (`GDN`)](https://arxiv.org/abs/2412.06464)** y **[`Flash Linear Attention` (`FLA`)](https://github.com/fla-org/flash-linear-attention)** — Kernels de prefill de atención lineal por bloques en forma WY (`gdn_chunk_nax`) y continuación de estado en UMA de GPU con un único command buffer.
