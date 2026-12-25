<p align="center"><img src="../../assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>Un motor de inferencia puro Metal 4 / NAX para la serie Apple M5, adaptado a cada arquitectura de modelo.</strong>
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

[English](../../../README.md) | [简体中文](../zh-CN/README.md) | [繁體中文](../zh-TW/README.md) | [日本語](../ja/README.md) | [한국어](../ko/README.md) | **Español** | [Français](../fr/README.md) | [Deutsch](../de/README.md)

</div>

---

**`ninfer-metal`** (nombre en clave **`miv`**) es un motor local de inferencia LLM sin Python ni MLX escrito íntegramente en C++20, Objective-C++ y **Metal 4 / NAX** **exclusivamente para Apple10 (`MTLGPUFamilyApple10+`, serie Apple M5 y posteriores)** en `macOS 27+`. Los Mac con M4 y anteriores (Apple9 y previos) **solo se admiten como clientes remotos** (mediante el modo External de `MIV.app` o scripts cliente HTTP); el motor de inferencia falla de inmediato al iniciar en GPUs anteriores. En lugar de forzar modelos dispares a través de una única ruta genérica de kernels, `miv` combina nuestra codificación de pesos **`MIVFP4e`** con microkernels Metal 4 adaptados a cada arquitectura y geometría para llevar Apple Silicon cerca de sus límites físicos de ancho de banda y cómputo.

- **Bare Metal sin dependencias (`miv/`)**: Binarios nativos Mach-O y shaders Metal 4 `.metallib` precompilados enlazados únicamente contra frameworks del sistema Apple — cero dependencias en tiempo de ejecución de Python, MLX, Xcode o Homebrew.
- **Microkernels adaptados por arquitectura y geometría**: Kernels Metal 4 NAX, Compute ICB y Dual-ANE físicamente aislados (`SIMD QMV`, `0-ULP` Verify, `INT8×INT8 W4A8`, `GDN`, `QSA`, `4-Stream HC`, `PLE`) que garantizan `0 B` de desbordamiento de registros AGX en todos los `.metallib`.
- **Formato propio `MIVFP4e` (`encoder/` + `packer/`)**: Cuantización offline en 5 etapas codiseñada con el hardware (SpinQuant + AWQ + FWHT-64 + GPTQ + Simulated-A8 MACaQ) que alimenta decodificación, verificación especulativa y prefill desde una única copia de pesos `1.0×`.
- **Pasarela Rust SMG integrada (`serve/`)**: Servidor HTTP/SSE OpenAI y Anthropic de producción impulsado por Shepherd Model Gateway (`smg`), con compatibilidad para 9 harnesses (Claude Code, Codex, etc.) y caché unificada L3 de turnos canónicos de herramientas `PostDecode`.
- **Contexto ultralargo y memoria UMA escalonada**: Soporta KV `affine4_g128`, caché de prefijo deslizante, descarga PLE bajo demanda por `mmap` a SSD y extensión de contexto UMA/NVMe de 2 niveles `ActKV-Lite + KVMem + Dynamic YaRN` hasta `1M` de tokens.
- **Aplicación de escritorio macOS independiente (`miv-app/`)**: **`MIV.app`** nativa en SwiftUI que empaqueta `ninfer-metal-serve`, interfaz web offline, estudio de cuantización `MIVFP4e` en un clic, perfiles KV `256K/512K/1M` y generadores de configuración para harnesses cliente.

| Directorio | Entregable | Responsabilidad |
|---|---|---|
| [`miv/`](../../../miv/) | **Núcleo MIV** | Runtime puro C++20 / ObjC++ / Metal 4 NAX y Dual-ANE (`libomlx_m5_core_runtime.a`), microkernels `.metallib`, `mseries_backendd`, `m5rt_runner` |
| [`serve/`](../../../serve/) | **Servidor Independiente** | `ninfer-metal-serve` con pasarela Rust `smg` integrada, compatibilidad 9-harness, caché L3 de turnos de herramientas, `/metrics` y `start_ninfer_serve.sh` *(el antiguo `cpp-httplib` archivado sin enlazar en `serve/legacy/`)* |
| [`encoder/`](../../../encoder/) | **Codificador MIVFP4 / MIVFP4e / MIVT2.5e** | Cuantizador offline en 5 etapas y transcodificador `MXFP4`/`NVFP4` (`m5_mivfp4_quantize.py`) + codificador Trellis local para `DeepSeek-V4.1-Flash-1214` (`m5_mivt_quantize.py`) |
| [`packer/`](../../../packer/) | **Empaquetador y Detector** | Detector de compatibilidad en dos capas `< 5 ms` (`inspect-source`) y pre-tiler NAX `.miv` v2/v2.1 de copia única (`m5_artifact.py`) |
| [`miv-app/`](../../../miv-app/) | **Aplicación de Escritorio MIV** | **`MIV.app`** nativa independiente en SwiftUI para macOS |

---

## Inicio Rápido

### 1. Lanzar `MIV.app` (Más Rápido)

```bash
./miv-app/build-app.sh
open dist/MIV.app
```

### 2. Compilar Núcleo y Servidor desde el Código Fuente (Sin Python / Sin MLX)

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release -DOMLX_M5_BUILD_NAX_METALLIB=ON -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release
```

### 3. Cuantizar a `MIVFP4e` e Iniciar el Servicio

```bash
# Cuantizar BF16 / FP16 / FP8 a MIVFP4e (añade --dflash2-dir /path/to/raw-dflash2 --dflash2-quant mivfp4 para emparejar un borrador)
python3 encoder/m5_mivfp4_quantize.py --source /path/to/bf16-or-fp8 --output-dir /path/to/model-mivfp4e --tier mivfp4e

# Iniciar servidor independiente OpenAI / Anthropic (puerto 8080 por defecto, carga automáticamente serve/config/ninfer-metal.toml)
./serve/scripts/start_ninfer_serve.sh /path/to/model-mivfp4e
```

> **Configuración Completa y Opciones Avanzadas**:
> - **[Guía de Inicio y Configuración](../../getting-started.md)** — Banderas de compilación completas, comprobaciones de compatibilidad y enrutamiento de formatos de `packer/`, **interruptores `512K / 1M` `Dynamic YaRN + ActKV-Lite + KVMem`**, referencia de `ninfer-metal.toml`, Path B `--providers-dir` y empaquetado de lanzamiento Clean-Mac.
> - **[Regla de Emparejamiento DFlash2 y SpinQuant $R_1$](../../getting-started.md#24-dflash2-companion-quantization--spinquant-r_1-pairing-rule)** — Flujo exacto de emparejamiento $R_1$ para borradores BF16/Q8/MIVFP4, verificación SHA-256, compatibilidad con Heretic y notas sobre Qwen4 DFlash2.

---

## Modelos Soportados

`ninfer-metal` concentra su optimización extrema de silicio en cinco modelos insignia en nuestros formatos propios **`MIVFP4e`** / **`MIVT2.5e`** (`4.5–4.7 bpw` copia única Gauss-FP4 mixto + protección Q8 selectiva + `FWHT-64` + pre-tiling NAX para modelos `27B–180B`, y cuantización Trellis mixta `~2.55 bpw` 2.5/3-bit para `763B` en M5 Ultra de 256 GiB).

| Modelo | Arquitectura y Geometría | Formato Recomendado | Adquisición del Modelo | Notas y Concurrencia Recomendada |
|---|---|---|---|---|
| **Qwen3.8-27B** | 3:1 GDN + GQA Denso (`27B`, 64L = 48 GDN + 16 GQA, `H=5120`) | **`MIVFP4e`**<br>*(opcional `DFlash2-MIVFP4` o `MTP` integrado)* | • **Réplica Oficial HF**: [`scoltzero/Qwen3.8-27B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e) *(+ [`DFlash2-MIVFP4`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4))*<br>• **Codificación Local**: Cuantización en un clic desde [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) vía `encoder/` (+ borrador desde [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)) | **Concurrencia recomendada: `B = 1–4`** *(M5 Ultra de 256 GiB; `B = 1–2` en 96 GiB)*. Artefacto de `15.24 GiB` incl. torre de visión VLM sin pérdidas (`0 B` de sobrecarga en modo texto); verificado `512K / 1M` `Dynamic YaRN` + `ActKV-Lite` / `KVMem`. Fuentes pre-codificador: base [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) y DFlash2 BF16 [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2). |
| **Muse-Glimmer-1.5-30B** | 3:1 SWA-2048 + Global NoPE Denso (`30.5B`, 52L = 39 SWA + 13 Global, `H=6656, hd=128, GQA=16`, Sandwich CenteredRMSNorm, ATEM) | **`MIVFP4e`**<br>*(recomendado `DFlash2-MIVFP4`, `block_size=16` nativo)* | • **Réplica Oficial HF**: [`scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e`](https://huggingface.co/scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e) *(+ [`DFlash2-MIVFP4`](https://huggingface.co/scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-MIVFP4))*<br>• **Codificación Local**: Cuantizar desde [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) vía `encoder/` (+ borrador oficial [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)) | **Concurrencia recomendada: `B = 1–4` (hasta `B = 8`)** *(M5 Ultra de 256 GiB; `B = 1–2` en 96 GiB)*. Artefacto de `18.99 GiB` (`4.75 bpw` incl. torre VLM sin pérdidas / `4.56 bpw` tronco texto, `30.47 dB` SQNR; solo texto `15.40 GiB`); contexto nativo `1M` (`Passkey 32K–128K 9/9`, `256K 3/3`), KV híbrido oficial (`39L SWA BF16 + 13L Global Affine4_g128`), Tree16 nativo `b=16` + micro-árbol `M=16` `B=4 × 4-node` (`Prefill 32K 2,501 tok/s`, `W3 459.9 ms p50`, `Conc B=4 8K 267.5–319.3 agg tok/s`). Solo `reasoning_effort` (`low`/`medium`/`high`/`xhigh`, por defecto `xhigh`) — no enviar Anthropic `thinking={"type":"disabled"}`. |
| **Qwen3.8-Flash-Next** | GDN + QSA + 4-Stream HC + N-gram PLE MoE (`180B-A6.04B`, 48L = 36 GDN + 12 QSA, `512×10`, `H=2560, R=320`) | **`MIVFP4e` (`P3v2` 3 archivos)**<br>*(recomendado `incoai` `DFlash2-Q8` / `MIVFP4`, o compañero `mtp.miv`)* | • **Réplica Oficial HF**: *Aún no publicada (próximamente)*<br>• **Codificación Local (`P3v2`)**: Compilar BF16 → **`P3v2`** desacoplado en 3 archivos (`model.miv` `66.85 GiB` + `mtp.miv` `1.38 GiB` + `engram.miv` `q6` `41.72 GiB`) vía `encoder/m5_mivfp4_quantize.py` (`--tier mivfp4e --closed-loop --expert-closed-loop --target-bpw 4.5066 --hc-snr-fallback-db 18.5 --mtp-output-mode separate --ple-output-mode separate --ple-layout row_interleaved --ple-format q6 --resume`)<br>• **Exportación Independiente Engram `q6`/`q4`**: Exporta `engram*.miv` intercalado por filas `q6` (`41.72 GiB`) o compacto `q4` (`29.80 GiB`) directamente desde BF16 sin recodificar el tronco de 180B vía `--engram-only --ple-layout row_interleaved --ple-format {q6\|q4} --engram-output <path>` | **Concurrencia recomendada: `B = 1–2`** *(M5 Ultra de 256 GiB; `B = 2` cuenta con Verify dedicado `MAX_ROWS=8` y staging PLE empaquetado de 2 ranuras)*. PLE intercalado por filas `q6` (`41.72 GiB`) o `q4` (`29.80 GiB`) desacoplado (selector `--engram-artifact` / `MIV.app`) compatible con descarga SSD `mmap` sin pérdida de velocidad (`--ple-residency mmap` o **SSD Offload** en `MIV.app`, ahorrando `41.8 / 29.9 GiB` de UMA con `0 B` PLE en GPU); `DFlash2` omite automáticamente el `mtp.miv` compañero (`-15.72 GiB` de desacoplamiento disco/UMA). |
| **Qwen4-35B-A3B** | GDN + QSA + 4-Stream HC + N-gram PLE MoE (`35B-A3B`, 40L = 30 GDN + 10 QSA, `256×8`, `H=2048, R=256`) | **`MIVFP4e` (3 archivos)**<br>*(según carga: `Q8-v2` para Thinking `B=1`, `Q8-v1` para código / no-think / `T=0` / `B≥2`; o `mtp.miv`)* | • **Réplicas Oficiales HF** *(recomendado: descargar **`Q8 v1 / v2`**)*:<br>  - Base: [`scoltzero/Qwen4-35B-A3B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e)<br>  - **`v1 Q8`** (origen `incoai`): [`DFlash2-Q8-v1`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1) · BF16: [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)<br>  - **`v2 Q8`** (`ThinkDistill`): [`DFlash2-Q8-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2) · BF16: [`DFlash2-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2)<br>  - Base de `incoai`: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)<br>• **Codificación local**: desde [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) vía `encoder/` (Engram `q6`/`q4` con `--engram-only --ple-layout row_interleaved --ple-format {q6\|q4}`) | **Concurrencia recomendada: `B = 1–4` (hasta `B = 8`)** *(M5 Ultra 256 GiB)*. Stage 6D dynamic KV slab (`41.1–47.2 GiB` / `B=4 52.04 GiB`); `--ple-residency mmap` libera `16.8 / 12.0 GiB` UMA. **Elección `v1 / v2`**: **`v2`** para Thinking (`W2_SEEDED AL +4.4%`); **`v1`** para código / no-think / `T=0` / `B≥2` (`W1 AL +4.8%`, `W4 AL +37.3%`, `Conc B=4 +4.7%`); `W3` empatado. |
| **Qwen4-35B-A3B**<br>*(heretic-mlx Trial 33 · Sin censura)* | GDN + QSA + 4-Stream HC + N-gram PLE MoE (`35B-A3B`, 40L = 30 GDN + 10 QSA, `256×8`, `H=2048, R=256`) · `heretic-mlx` ARA (`L19–28`, rechazos `85→7/100`, KL `0.0526`) | **`MIVFP4e` (3 archivos)**<br>*(mismos `DFlash2-Q8-v1 / v2` o `mtp.miv`)* | • **Réplica Oficial HF**: [`scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33) *(3 archivos `model.miv` + `mtp.miv` + `engram.miv` `q6` / `engram_q4.miv` `q4` + `reproduce/` deltas ARA)*<br>• **Borradores compatibles**: [`DFlash2-Q8-v1`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1) / [`DFlash2-Q8-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2) *(base SpinQuant $R_1$ compartida)*<br>• **Herramienta**: [`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx) *(exportación ARA in situ desde `Qwen4-35B-A3B-MIVFP4e`)* | **Concurrencia recomendada: `B = 1–4` (hasta `B = 8`)** *(M5 Ultra 256 GiB)*. Derivado sin censura (`heretic-mlx` ARA `selected_trial=33`, `Refusals 85/100 → 7/100`, `KL = 0.0526`) de `Qwen4-35B-A3B-MIVFP4e` manteniendo los 3 archivos desacoplados (`4.71 bpw`, Engram `q6`/`q4` + descarga SSD `mmap`), torre VLM sin pérdida y compatibilidad `DFlash2-Q8 v1/v2`. |
| **DeepSeek-V4.1-Flash-1214** | MLA/CSA2 + 4-Stream Sinkhorn HC + Engram 16M MoE (`763B`, 40L, `384×6 + 1 shared`, `H=5120, win=128, topk=512`, contexto nativo `1M`, `DSpark` MTP 3L integrado) | **`MIVT2.5e` (3 archivos, nivel 256 GiB)**<br>*(`DSpark` MTP 3L `mtp.miv` integrado + `engram.miv` `fp8`/`q6` en SSD)* | • **Réplica Oficial HF**: *Solo codificación local (sin réplica HF pre-cuantizada — compilar localmente vía `encoder/` o `MIV.app` Quantization Studio)*<br>• **Codificación Local (`MIVT2.5e`)**: Codificar [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) con `encoder/m5_mivt_quantize.py --source <dir> --output-dir <out> --tier A --engram-format fp8 --resume --metal-dir <encoder-tools>` *(compilar antes el asistente Metal Trellis con `sh encoder/metal/build.sh <encoder-tools>`; `--engram-format q6` ahorra ~40 GB SSD)* | **Concurrencia recomendada: `B = 1–4`** *(M5 Ultra 256 GiB con `iogpu.wired_limit_mb=256000`; nivel `MIVFP4e` disponible para 512 GiB)*. Diseño desacoplado Tier-A de 3 archivos (`model.miv` `198.94 GB` + `mtp.miv` `5.57 GB` = `204.51 GB` residentes + `engram.miv` `202.76 GB` FP8 0-ULP / `~162 GB` Q6 SSD, `0 B` Engram en GPU); KV CSA2 `FP4` nativo, CED Prefill (`32K 3,556 / 128K 3,669 / 256K 3,524 tok/s`), `B=1 AR 65–68 / MTP 98–155 tok/s`, `DSpark` MTP en lote (`B=2 131–146 / B=4 154–173 tok/s`), `Passkey 32K–256K 4/4` y `W3 11/11`. |

<details>
<summary><strong>Otros Modelos Soportados</strong> (rutas de microkernels generalizadas — Qwen3.6 / Qwen3.5 / Qwen3 / Llama 3 / Mistral y oQ4e / MXFP4 / NVFP4 comunitarios)</summary>

<br />

Cualquier modelo que supere `python3 packer/m5_artifact.py inspect-source --source <dir> --json` se ejecuta de forma nativa en `miv/` sin listas blancas fijas por nombre de modelo. Los siguientes checkpoints se ejecutan mediante rutas generalizadas (sin optimización extrema dedicada):

| Modelo / Familia | Arquitectura y Formato | Adquisición / Método de Soporte | Notas de Verificación |
|---|---|---|---|
| **[`scoltzero/Qwen3.6-35B-A3B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.6-35B-A3B-MIVFP4e)** | 3:1 GDN + GQA MoE Híbrido (`256×8`) · `MIVFP4e` (`19.51 GiB`, torre VLM sin pérdidas) | Réplica oficial HF o `encoder/` desde [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | Verificado en M5 Ultra (`1,086` objetos de carga, Native MTP `208.9 tok/s`); KVMem/YaRN no barridos por separado |
| **[`OsaurusAI/Qwen3.6-35B-A3B-mxfp4`](https://huggingface.co/OsaurusAI/Qwen3.6-35B-A3B-mxfp4)** · **[`Jundot/Qwen3.6-35B-A3B-oQ4e-mtp`](https://huggingface.co/Jundot/Qwen3.6-35B-A3B-oQ4e-mtp)** | 3:1 GDN + GQA MoE Híbrido (`256×8`) · `MXFP4` / `oQ4e` | `packer/m5_artifact.py convert --nax-pretile` | Verificado en M5 Ultra (`216.4 tok/s` B=1, `846.3 tok/s` B=8 AR en MXFP4) |
| **[`Qwen/Qwen3.6-27B`](https://huggingface.co/Qwen/Qwen3.6-27B)** | 3:1 GDN + GQA Denso (`27B`) · `BF16` → `MIVFP4e` | `encoder/` o `packer/` | Verificación histórica híbrida densa B0–B3 |
| **[`mlx-community/Qwen3.5-0.8B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-0.8B-MLX-4bit)** · **[`Qwen3.5-4B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit)** | 3:1 GDN + GQA Denso · `oQ` 4-bit afín (`g64`) | `packer/m5_artifact.py convert --nax-pretile` | *Verificación histórica (antes del requisito Apple10+):* `0.8B` verificado en M4 de 16 GiB (`524K` `4.0×` Dynamic YaRN + `kvmem_actkv`, desacoplamiento de pool `78.8×`, TTFT NVMe `48.9×`, `3/3` NIAH). El motor actual requiere Apple10 (M5+) |
| **Qwen3 / Qwen2.5, Llama 3 / 3.1 / 3.2 / 3.3, Mistral / Mixtral** | GQA de Atención Pura Universal + SwiGLU (Denso y MoE `2..256` expertos, `head_dim` `64/128/256`) | `encoder/` (`BF16/FP16/FP8 → MIVFP4e`) o `packer/` (`oQ3–q8`, `MXFP4`, `BF16/FP16`) | Sustrato generalizado Path A (`PureFullAttentionAdapter` verificado en GPU) |
| **`oQ4e` / `MXFP4` / `NVFP4` comunitarios de Modelos Insignia** | p. ej. `Jundot/Qwen3.8-27B-oQ4e-mtp`, `mlx-community/Qwen3.8-27B-mxfp4`, `RedHatAI/Qwen3.8-27B-MXFP4`, `nvidia/Qwen3.8-27B-NVFP4` | `oQ`: `packer/ convert` directo (`[oq_requant_forbidden]`); `MXFP4/NVFP4`: `packer/ transcode-mivfp4` rápido sin pérdidas/alta fidelidad | Todos verificados en M5 Ultra en prefill `1K–256K`, `B=1/4` `0-ULP` AR/MTP/DFlash2 |

</details>

---

## Rendimiento de un Vistazo

> **Explorador Interactivo de Benchmarks**: Abre el **[Panel Interactivo de Benchmarks](../../benchmarks/dashboard.html)** independiente y sin dependencias (EN / 中文 + modo Claro / Oscuro, o [vista previa en línea vía HTMLPreview](https://htmlpreview.github.io/?https://github.com/scoltzero/ninfer-metal/blob/main/docs/benchmarks/dashboard.html)) — poblado con resultados verificados en **Apple M5 Ultra (80-GPU · 256 GiB)** con pesos originales en **3 Motores × 3 Modelos × 4 Cargas de Trabajo** *(con los resultados históricos de 6 pilares de `v0.1.0` conservados en la vista de archivo del panel)*.

### 1. Protocolo de Comparación de Tres Motores

Cada modelo insignia se evalúa limpiamente en el mismo **Apple M5 Ultra físico (80-GPU / 256 GiB)** entre **tres motores en su última versión**:
1. **`oMLX` (`oQ4e`)** — Última versión de [`jundot/omlx`](https://github.com/jundot/omlx) ejecutando `oQ4e`.
2. **`Splash` (`MLX` · Prefill `GGUF` `+8%` est.)** — Último [`incoai/splash`](https://github.com/incoai/splash) sobre pesos MLX (`MXFP4` en `27B`, `oQ4e` en `Flash-Next`, **`MLX 4-bit affine g64` `mlx-community/Qwen4-35B-A3B-4bit` con `INT8KV` sin pérdidas en Splash 1.8.2 para `Qwen4-35B-A3B`**), con nota `+8%` GGUF para Splash 1.7.7.
3. **`ninfer-metal (miv)` (`MIVFP4e`)** — Último `main` con pasarela Rust SMG integrada y el backend especulativo por defecto de cada modelo (`DFlash2` / `MTP`).

### 2. Matriz Comparativa Principal *(Verificada en Apple M5 Ultra · Pesos Originales)*

| Modelo | Motor y Formato | Prefill `4K / 32K / 70K / 256K` (tok/s) | Programación y Matemáticas (tok/s) | Cadena de Pensamiento `temp=0.6` (`<think>` / Respuesta tok/s) | Claude Code Tool-Call + Pensamiento (TTFT Turno · Acierto L2/L3 · Tiempo Total) | Línea Base Sin Pensamiento `temp=0` (AR / Spec tok/s) | Pico UMA y Decodificación Concurrencia Rec. |
|---|---|---|---|---|---|---|---|
| **Qwen3.8-27B** *(512K verificado · 1M YaRN)* | `oMLX (oQ4e)` | `2,606 / 2,373 / 1,952 / 1,042` | `169.1` | `97.2 / 120.8` *(101.8 glob. · pausa 202.9ms)* | `695.8ms · 90.9% · 40.2s (11/11)` | `43.2 / 123.3` | `86.58 GiB · 55.5 (37.2/s)` |
| | `Splash (MXFP4 + DF2)` | `2,145 / 1,967 / 1,702 / 1,006` | `238.8` | `145.2 / `**`194.8`** *(160.1 glob. · pausa 48.8ms)* | `560.5ms · 90.9% · 38.9s (11/11)` | `— / 291.4†` | `98.23 GiB · 56.8 (73.0/s)` |
| | **`miv (MIVFP4e + DF2)`** | **`2,868 / 2,907 / 2,839 / 2,600`** *(512K: 2,575)* | **`255.6`** | **`156.7`** / `192.9` (**`171.0` glob.** · **`42.6ms` pausa**) | **`462.8ms` · 90.9% · `38.5s` (11/11)** | **`60.0`** / `202.3†` | **`66.31 GiB` · `292.5` (`78.8/s`)** |
| **Qwen3.8-Flash-Next** | `oMLX (oQ4e)` | `5,861 / `**`6,360`**` / `**`6,209`**` / 5,668` | `165.8` | `137.1 / 151.9` *(144.0 glob. · pausa 349.9ms)* | `356.4ms · 90.9% · 26.9s (11/11)` | `105.4 / 150.6` | `141.97 GiB · 79.4 (32.8/s)` |
| | `Splash (oQ4e + DF2)` | `5,417 / 4,794 / 4,567 / 4,222` | **`252.8`** | `150.1 / 182.3` *(161.7 glob. · **`36.3ms`** pausa)* | **`261.4ms` · 90.9%** · `26.5s (11/11)` | `— / `**`181.9`** | **`135.85 GiB`** · `112.9 (69.3/s)` |
| | **`miv (MIVFP4e + DF2)`** | **`6,102`**` / 6,236 / 6,068 / `**`5,740`** | `245.5` | **`160.6 / 192.4` (`171.2` glob.** · `38.2ms` pausa) | `277.9ms · 90.9% · `**`22.3s`**` (11/11)` | **`125.7`** / `174.6` | `141.63 GiB · `**`272.2` (`70.7/s`)** |
| **Qwen4-35B-A3B** | `oMLX (oQ4e)` | `10,871 / 11,250 / 10,886 / 9,624` | `231.1` | `202.1 / 207.1` *(204.0 glob. · pausa 361.3ms)* | `214.4ms · 90.9% · 19.8s (10/11)` | `181.8 / 222.3` | `69.97 GiB · 92.6 (41.9/s)` |
| | `Splash 1.8.2 (af4g64 + DF2, INT8KV)` | `10,261 / 9,506 / — / 8,142` | `403.9` | `298.3 / 299.0` *(294.2 glob. · 22.0ms gap)* | `161.7ms · 90.9% · 19.0s (8/11)` | `— / 356.2` | `49.96 GiB · 218.0 (128.9/s)` |
| | **`miv (MIVFP4e + DF2-Q8 v1/v2)`** | **`12,251 / 11,527 / 10,903 / 10,151`** | **`418.4` (`v1`)** | **`289.5 / 292.7` (`291.8` glob. · `14.8ms` gap, `v2`)** | **`169.6ms` · `90.9%` · `11.4s` (`11/11`, `v2`)** | **`204.4 / 587.5` (`v1`)** | **`52.04 GiB` · `572.6` (`149.5/s`, `v1`)** |

> `†` **Nota Bimodal de Continuación Abierta W4 (`Qwen3.8-27B`)**: Con prefijos `uuid4` aleatorios en `bench_3way_showcase.py`, el prompt W4 de 4 muestras se bifurca entre copia literal (`~374–409 tok/s`) y generación nueva (`~180–215 tok/s`) (`miv` Stage 9 WI9.6 obtuvo 1 copia / 3 nuevas = `202.3 tok/s`, frente a Splash 2 copias / 2 nuevas = `291.4 tok/s`). Bajo prompts controlados sin bifurcación `W4_SPLIT`, el `Qwen3.8-27B` original en `miv` alcanza **`215.7 tok/s`** a 16K nuevo (superando a Splash `215.1`), **`233.7 tok/s`** a 4K nuevo y **`351.4–385.3 tok/s`** en copia (el prefill frío de `Qwen3.8-27B` usa `W4A8 + Sage2 + MInference` alcanzando `2,575 tok/s` a 512K; `Qwen4-35B-A3B` Stage 9C ejecuta `ExactNax + u4_nax4sg` + `qwen4_up_mix_a8` + `DFlash2-Q8 v1/v2` sin pérdidas con PLE autorresidente).

> **Nota sobre Pico UMA y Residencia PLE (`Qwen3.8-Flash-Next` & `Qwen4-35B-A3B`)**: Los tres motores (`miv`, `oMLX`, `Splash`) se evaluaron en **modo `resident` completo de PLE/Engram** (sin descarga a SSD) bajo el mismo muestreo del árbol de procesos con XNU `proc_pid_rusage` (`ri_phys_footprint`):
> - **Slab KV dinámico (`Qwen4-35B-A3B`) vs. preasignación (`Flash-Next`)**: En `Qwen4-35B-A3B`, Stage 6D mantiene la UMA residente de un flujo en **`41.1–47.2 GiB`** y el pico `B=4` en **`52.04 GiB`** (menor que `oMLX` `69.97 GiB` y `Splash 1.8.2 INT8KV` `49.96 GiB` (`ex 56.38 GiB`)). En `Qwen3.8-Flash-Next`, `miv` preasigna su pool fijo al inicio (`122.43` frente a `101.87 / 102.87 GiB` en `≤512`), pero el crecimiento hasta `256K` es de solo `+12.6 GiB` (frente a `+39.1 GiB` en `oMLX`).
> - **Descarga opcional de PLE a SSD y nota `P3v2` `q6`**: La cifra `141.63 GiB` de `miv` para `Qwen3.8-Flash-Next` corresponde a Stage 5c `MIVFP4e-P3` (`29.80 GiB` de PLE `q4` residente); el Engram `q6` por defecto de `P3v2` de 3 archivos (`41.72 GiB`) añade `~12 GiB` si se mantiene residente, mientras que activar `--ple-residency mmap` (**SSD Offload**) reduce la residencia GPU de PLE a `0 B` y recorta el pico UMA en `~29.9 / 41.8 GiB` en `Flash-Next` (pico de `~91.8 GiB` en prueba puntual `mmap`) o `~12.0 / 16.8 GiB` en `Qwen4-35B-A3B` con una pérdida de velocidad en decodificación en caliente prácticamente nula.

### 3. `Qwen4-35B-A3B`: `miv` Stage 9C Sin Pérdidas vs. `Splash 1.8.2` (KV Sin Pérdidas y Modo Rápido Con Pérdidas)

> **Selección por carga según seeded AL (100% sin pérdidas `Passkey 9/9`)**: **Thinking ON (`B=1`) → `v2` (`ThinkDistill-Q8`)**, **Thinking OFF (`W1/W4`) y `B≥2` → `v1` (`incoai-Q8`)**. Nota: `2× Cold T=0` con mismo SHA-256 aplica **dentro del mismo borrador**; entre borradores puede divergir por desempate BF16.

| Dimensión | MIV · `v1` (`incoai-Q8`) | MIV · `v2` (`ThinkDistill-Q8`) | Splash 1.8.2 KV sin pérdidas<br>(`af4g64 + INT8KV`) | Splash 1.8.2 Full-Speed<br>(`nvfp4 + ResPLE + A8`, con pérdidas) | Veredicto |
| --- | --- | --- | --- | --- | --- |
| Precisión / Passkey | `Passkey 9/9` (`KL==0`; mismo borrador `2×T=0`) | `Passkey 9/9` (`KL==0`; mismo borrador `2×T=0`) | `Passkey 9/9` | `Passkey 8/9` | 100% sin pérdidas; SHA entre borradores puede variar |
| **`W1_SEEDED AL` (Primario)** | **`4.5823` (`+4.8%`, rec.)** | `4.3718` | `—` | `—` | **`v1` gana (`+4.8% AL`)** |
| `W1` Código & Mate (tok/s) | `418.4` (ABAB) / `441.3` (seeded) | `428.4` (`med 442.5`) | `403.9` (`767.3ms`) | `427.0` (`679.9ms`) | Ambos > Splash sin pérdidas; `v1` por AL |
| **`W2_SEEDED AL` (Primario)** | `2.9008` | **`3.0274` (`+4.4%`, rec.)** | `—` | `—` | **`v2` gana (`+4.4% AL`)** |
| `W2` Thinking / `w2_extra` | `ovr 297.4 / ex 281.7` | `ovr 285.7–297.9 / ex 290.9 (th 288.3)` | `th 298.3 / ex 288.1` | `th 288.9 / ex 325.6` | `v2` iguala a Splash sin pérdidas |
| `W3` Claude Code | `11.30 s` (`11/11`) | `11.35 s` (`11/11`, `p50 169.6ms`) | `19.0 s` (`8/11`) | `15.8 s` (`10/11`) | Empate; `1.39×–1.67×` más rápido, único `11/11` |
| **`W4 (T=0) AL` (Primario)** | **`6.1021` (`+37.3%`, rec.)** | `4.4435` | `—` | `—` | **`v1` gana (3 rondas `+37.3%`)** |
| `W4` `T=0` Determinista | **`587.5 tok/s`** (med 3 rnd) | `466.6 tok/s` (med 3 rnd) | `356.2` (`16K 792`) | `307.4` (`16K 754`) | `v1` supera `+65% ~ +91%` vs Splash |
| **`Conc B=4` Agregado & AL** | **`572.6 tok/s` (`AL 2.6357`, `+4.7%`, rec.)** | `547.2 tok/s` (`AL 2.5436`) | `218.0*` (`e2e 186.8`) | `249.3*` (`e2e 213.5`) | **`v1` gana (`+4.7%`); `2.30×–2.63×` vs Splash** |
| `Prefill 4K / 64K / 256K` | `12,251 / 11,105 / 10,151` | `12,251 / 11,105 / 10,151` | `10,261 / 9,124 / 8,142` | `11,804 / 10,127 / 8,910` | Líder total, único `>10K` en `256K` |
| `UMA` Residente / Pico | `41.1–47.2 / B=4 52.04 GiB` | `41.1–47.2 / B=4 52.04 GiB` | `49.96 GiB` (`ex 56.38`) | `51.05 GiB` (`ex 55.88`) | Más ligero en flujo único (`-3~-9 GiB`) |

![3-Way Cold Prefill Context Ladder](../../assets/charts/3way-prefill-ladder.svg)

![3-Way Real-World Decode Workloads](../../assets/charts/3way-harness-decode.svg)

![Claude Code Multi-Turn TTFT & Recommended Concurrency Pure Decode](../../assets/charts/3way-claudecode-concurrency.svg)

### 4. Dimensiones de Medición Estandarizadas

- **Escalera de Contexto en Prefill**: `≤512`, `4K`, `16K`, `32K`, `64K`, **`70K`** *(sonda de frontera post-64K)*, `128K`, `256K` *(además de `512K / 1M` para `Qwen3.8-27B`, cuya configuración base es 1M)* — midiendo `TTFT (ms)`, `Prefill (tok/s)` y `Peak UMA (GiB)`.
- **4 Cargas de Trabajo Directas (Claude Code Harness)**: (W1) Programación y fórmulas matemáticas, (W2) Cadena de Pensamiento Largo (`Thinking ON, temp=0.6`), (W3) Llamada a Herramientas Multiturno de Claude Code + Pensamiento (`tool_call`/`tool_result`/`cache_control`), y (W4) Línea Base Determinista (`Thinking OFF, temp=0.0`, AR y Spec).
- **Métricas de un Vistazo**: **TTFT** en frío y multiturno (espaciado entre turnos), **tasa de acierto de prefijo L2/L3**, **`tok/s` de `<think>` frente a Respuesta**, **`max_gap_ms`**, **UMA Pico (`GiB`)**, **tiempo de reloj de sesión**, **decodificación pura en concurrencia recomendada** (desacoplada del prefill) y **puertas de calidad** (Passkey / Tool-JSON).
- **Histórico `v0.1.0` e Informes Detallados**: [`docs/benchmarks/dashboard.html`](../../benchmarks/dashboard.html) · [`kv_accel_512k_1m_benchmarks.md`](../../benchmarks/kv_accel_512k_1m_benchmarks.md) · [`m5ultra_phase3_1_256k_acceptance.md`](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md).

---

## Arquitectura de Microkernels

`ninfer-metal` organiza su runtime y sus shaders **por arquitectura de cómputo y geometría de silicio — no por nombres comerciales de familias de modelos**. Modelos dentro de una misma familia pueden divergir fundamentalmente en su grafo de cómputo (por ejemplo, `Qwen3.6-35B` es `GDN + GQA + 256×8 MoE`, mientras que `Qwen4-35B-A3B` introduce atención dispersa `QSA`, `4-Stream Hyper-Connections` y `N-gram PLE`), e incluso modelos que comparten el mismo grafo requieren kernels Metal físicamente aislados cuando la dimensión oculta, el rango HC o la geometría de expertos cambian la ocupación de ondas de las CU en GPU Apple10 (por ejemplo, `Qwen3.8-Flash-Next` en `H=2560, R=320, 512×10` frente a `Qwen4-35B-A3B` en `H=2048, R=256, 256×8`).

### 1. Mapa de Arquitectura de Cómputo a Código y Kernels

| Capa de Arquitectura | Modelos Representativos | Archivos Host `miv/src/` Clave | Shaders `miv/kernels/` Clave | Especialización Hardware Clave |
|---|---|---|---|---|
| **Sustrato Metal 4 Compartido** | Todos los modelos soportados | `metal.mm`, `qwen_forward.cpp`, `qwen_program.cpp`, `qmv.cpp`, `w4a8_nax.h`, `actkv_manager.cpp`, `nvme_kv_tier.cpp`, `ane/` | `row_exact.metal`, `qmv_t1.metal`, `w4a8_nax.metal`, `mxfp4_nax.metal`, `affine_nax.metal`, `bf16_nax.metal`, `ane_pack_unpack.metal`, `cache_blend.metal`, `lora.metal` | Compute ICB `< 2 GiB`, QMV/W4A16/W4A8 triestado (copia de peso `1.0×`), SRAM `<= 16 KiB` / `<= 10 KiB` y `0 B` de spill, Dual-ANE 2.0, `ActKV-Lite / KVMem / Dynamic YaRN` |
| **Arch-1: GQA Puro + SwiGLU** *(Dense y MoE)* | Qwen2.5/3, Llama 3.x, Mistral / Mixtral | `attention.cpp`, `attention_sage2.h`, `mlp.cpp`, `moe.cpp`, `model_config.cpp` | `attention_{nax_prefill,sage2,minference,affine4,split_kv}.metal`, `mlp.metal`, `moe.metal`, `w4a8_moe_nax.metal` | `head_dim` 64/128/256, `WN=4 FP16-PV Sage2` + `MInference`, Split-KV `2-SG affine4_g128` |
| **Arch-2: Híbrido 3:1 GDN + GQA** *(Dense y MoE `256×8`)* | **Qwen3.8-27B**, Qwen3.6, Qwen3.5 | `gdn.cpp`, `gdn_prefill.h`, `kv_arch_adapter.cpp` (`HybridGdnFullAttnAdapter`) | `gdn_layer.metal`, `gdn_chunk_nax.metal`, `gdn_replay.metal` | `9.0 KiB` `dv16_flex_c64` sin cola de ondas en todas las SKU M5; estado GDN FP32/FP16 (BF16 prohibido); instantáneas `uma_slab` |
| **Arch-2b: 3:1 SWA-2048 + Global NoPE Denso (`H=6656, hd=128, GQA=16`)** | **Muse-Glimmer-1.5-30B** (`30.5B`) | `qwen_forward.cpp`, `dflash_forward.cpp`, `miv_muse_reasoning_parser.rs` | `attention_nax_prefill.metal` (`hd128 wm4`), `attention_affine4.metal` (`hd128`), `attention_split_kv.metal` (`r16_batched_mt4_hd128`), `rmsnorm_projection.metal` (Sandwich CenteredRMSNorm + `FWHT-64`), `target_verify_gpu.metal` (`microtree4`) | KV híbrido (`39L SWA BF16 + 13L Global Affine4_g128`), Tree16 nativo `b=16` y micro-árbol sin pérdidas `M=16` `B=4 × 4-node` |
| **Arch-3a: GDN + QSA + 4-Stream HC + PLE (`H=2560, R=320, 512×10`)** | **Qwen3.8-Flash-Next** (`180B-A6.04B`) | `qwen4_forward_ops.h`, `qwen4_index.h`, `qwen4_ple.cpp`, `moe_nax.h` | **`qwen4_hc_projection.metal`** *(dedicado)*, `qwen4_{hc_ple,qsa,moe11}.metal`, `moe_nax.metal` (`down_v2_r4`) | Kernels HC `<2560, 320>` físicamente aislados (`MAX_ROWS=8`, `(p.flags & 2u)` `inj_nax_v2`), indexador QSA 2-pass reutilizando `a8`, `down_v2_r4` (640-TG), staging PLE `mmap` paralelo de 2 ranuras |
| **Arch-3b: GDN + QSA + 4-Stream HC + PLE (`H=2048, R=256, 256×8`)** | **Qwen4-35B-A3B** (`35B-A3B`) | `qwen4_forward_ops.h`, `qwen4_mtp_ops.h`, `qwen4_index.h`, `moe_nax.h` | **`qwen4_hc_projection_h2048.metal`** *(aislado)*, `moe_nax.metal` (`down_v2_r2_bt`, `M=9..64`), `qwen4_qsa.metal` | Kernels HC `_h2048` 80-TG físicamente aislados, compuerta exacta `(E==256 && h==2048)` para `moe_nax` en bloques `M<=8` vs `M=9..64` + escalado de ruta en línea `0-ULP` + respaldo `RowExactPortableV1` |
| **Arch-4: MLA / CSA2 + Sinkhorn HC + Engram + MIVT2.5e** | **DeepSeek-V4.1-Flash-1214** (`763B`), DeepSeek V3 / R1 *(sustrato MLA)* | `deepseek_v41_backend.mm`, `deepseek_v41_mivt.mm`, `deepseek_v41_forward.cpp`, `deepseek_engram.cpp`, `kv_arch_adapter.cpp` (`MlaLatentAdapter`) | `deepseek_v41_{backend,mla_csa2,hc,engram,moe_gate}.metal`, `mivt_{moe_decode,verify_nax,wxa8_nax}.metal`, `mla_attention.metal` | `MIVT SyAv 2.5/3-bit` Trellis NAX, CED Prefill (`tail=2,541`), `FP4` CSA2 + Indexador `FP8` Radix-256/2048, Engram SSD asíncrono `MTLSharedEvent`, `DSpark` MTP 3L en lote + `ContextCopy` |
| **Arch-S: Borrador Especulativo (`MTP` / `DFlash2`)** | `z-lab`, `RadixArk`, `incoai` `DFlash2` y `MTP` Nativo | `mtp_forward.cpp`, `dflash2*.cpp`, `target_verify_gpu.cpp`, `spec_controller.h` | `mtp_forward.metal`, `dflash2_program.metal`, `dflash_forward.metal`, `target_verify_gpu.metal` | Verificación GPU sin lectura de retorno, `DFlash2` 8-SG (KV de borrador `BF16`, omite automáticamente MTP integrado), puntos de extracción Qwen4 alineados al upstream (`L_i+1` post-PLE vs media 4-stream HC) |

*(Inventario completo archivo por archivo de los 57 shaders `.metal` y módulos `miv/src/`: [`docs/architecture.md`](../../architecture.md).)*

### 2. Evolución de Versiones (`v0.0.1` → `v0.1.0` → `v0.2.0` → `v0.2.1` → `v0.2.2` → `v0.2.3` → `v0.2.4`)

| Versión | Evolución Arquitectónica |
|---|---|
| **`v0.0.1`** | Núcleo inicial bare-metal Metal 4 / NAX compatible con **Arch-2 (3:1 GDN + GQA Dense y 256×8 MoE)** con `MXFP4`/`oQ` QMV, Verify `0-ULP` `W4A16`, Compute ICB `< 2 GiB`, Split-KV `affine4_g128`, `MTP`/`DFlash2` y soporte daemon Provider SPI v2. |
| **`v0.1.0`** | Línea de producto independiente completa (`MIV.app` + `ninfer-metal-serve`); **Arch-1 (Pure GQA Dense/MoE)** y **Arch-4 (sustrato MLA)** generalizados; codificador propio **`MIVFP4/MIVFP4e`** en 5 etapas; `174.9 TF` `W4A8` + `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0; `512K/1M` `ActKV-Lite + KVMem + Dynamic YaRN`; auditoría CI en 4 capas SRAM `<= 16 KiB` / `0 B` spill. |
| **`v0.2.0`** | Añadido **Arch-3 (GDN + QSA + 4-Stream HC + N-gram PLE)** con **aislamiento físico estricto de geometría** entre **`Arch-3a` (`Qwen3.8-Flash-Next`)** y **`Arch-3b` (`Qwen4-35B-A3B`)**; doble extracción `DFlash2` alineada al upstream; staging PLE `mmap` paralelo; pasarela Rust integrada **Shepherd Model Gateway (`smg`)** con compatibilidad 9-harness y caché L3 de turnos canónicos de herramientas `PostDecode`. |
| **`v0.2.1`** | **Qwen4-35B-A3B Stage 1–9**: árbol especulativo híbrido `16-row` con prioridad de envolvente cóncava isotónica, pipeline GPU `DraftAhead` (`99.83%` de ocupación), `80-TG 62-GPR hc_read _r6` y slab KV dinámico Stage 6D (`41.1–47.2 GiB` UMA en flujo único). **Stage 9C** `DFlash2-Q8-v2` autodestilado + enrutamiento dual **`--draft-policy {v1,v2,auto}`** (`v2` para `B=1` Thinking, `v1` para código/no-think/`T=0`/`B≥2`). **`MIV.app`**: selector de 3 opciones para Qwen4 y catálogo de descargas de los 3 modelos principales. |
| **`v0.2.2`** | **Expansión progresiva de slots y freno de margen UMA**: elimina la barrera TTFT en frío para `B=4`/`B=8`, asignación progresiva fuera del hilo worker, crecimiento seguro del slab KV Stage 6D-D, diagnóstico Top-3 `libproc`, reducción de slots inactivos y `POST /v1/models/{id}/slots`. **`MIV.app`**: omitir modelos de inicio faltantes con aviso, identificación de descargas en 3 niveles y monitor **Network Activity (`NET`)** en la barra de menú. |
| **`v0.2.3`** | **Motor exclusivo Apple10+ (serie `M5`), prefill P4 y offload SSD de Qwen4-35B-A3B, y adaptación Multi-SKU M5**: comprobación fail-fast Apple10+ (rutas Apple9/M4 eliminadas); prefill P4 supera a Splash 1.9.1 en `≤512 → 256K`, `PleRowCache` Q4/Q6 offload SSD (`auto` por defecto), solapamiento PLE `mmap` en Tree16, slots `B=4` paralelos perezosos (`659–685 tok/s`), `index_scores` BF16 escalonado, optimizaciones Stage 4–7 KV/prefijo; adaptación para `64c Ultra / 40c Max / 20c Pro`; y lanzamiento de **`Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`**. |
| **`v0.2.4`** *(versión actual)* | **DeepSeek-V4.1-Flash-1214 (`763B`, `MIVT2.5e` local vía `encoder/`) y Muse-Glimmer-1.5-30B (`30.5B`, `MIVFP4e` + `DFlash2-MIVFP4`)**: añadidos kernels aislados **Arch-4** MLA/CSA2/Sinkhorn HC/Engram/DSpark y optimización `S0–S6-D` (`204.51 GB` residentes + Engram SSD, CED prefill `32K–256K 3.5K–3.7K tok/s`, `PR #6574 MTP 98.14`, MTP en lote `B=2/4`; solo compilación local `encoder/`); añadidos **Arch-2b** `hd=128 GQA=16`, KV híbrido oficial (`39L SWA BF16 + 13L Global Affine4_g128`), micro-árbol `M=16` `B=4 × 4-node`, parser SMG ATEM `reasoning_effort` y mejoras de Descargas / Modelos / Quantization Studio en `MIV.app`. |

### 3. Dos Rutas de Extensión de Microkernels, Reglas de Autoría y Skill Multi-Agente

`ninfer-metal` ofrece dos formas estructuradas de añadir o evolucionar microkernels:
- **Ruta A — Integración en el Núcleo Principal (`miv/`, GPL-3.0)**: Integra grafos de arquitectura, reglas `packer/`/`encoder/` y kernels `.metal` aislados por geometría directamente en `libomlx_m5_core_runtime` (heredando automáticamente `serve/`, `MIV.app`, niveles KV y auditorías CI).
- **Ruta B — Microkernel Sidecar Paralelo (Provider SPI v2, Cualquier Licencia)**: Distribuye un paquete sidecar aislado bajo `~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/` alojado junto a `miv` mediante `ninfer-metal-serve --providers-dir` sobre `AF_UNIX` bajo arbitraje UMA unificado.

Todos los estándares de escritura de kernels, leyes de silicio Apple10 y el ciclo completo de optimización de modelos están unificados y empaquetados como un **Agent Skill independiente de plataforma** utilizable directamente en **Antigravity, Claude Code, Codex y cualquier ejecutor estándar de Agent-Skills** (montado en paralelo mediante enlaces simbólicos relativos en `.agents/skills/m5-silicon-squeeze`, `.claude/skills/m5-silicon-squeeze` y `.codex/skills/m5-silicon-squeeze`):

- **[Skill Multi-Agente de Compresión en Silicio (`skills/m5-silicon-squeeze`)](../../../skills/m5-silicon-squeeze/SKILL.md)** — Puesta en marcha de extremo a extremo Phase 0 → Stage 5, codificación `MIVFP4e` en un paso, contratos de autoría de microkernels y flujo de optimización al roofline.
- **[Microkernel Foundry y Guía de Autoría](../../microkernel-foundry.md)** — Reglas Ruta A/B, compuertas explícitas de arquitectura+geometría, aislamiento físico, etiquetado `// [MODEL:<Name>]` y respaldo `RowExactPortableV1`.
- **[Manual de Optimización Serie Apple M5 (v3.0)](../../silicon-guides/m5-series-optimization-playbook.md)** — Única referencia autorizada para las 18 leyes hardware Apple10, matriz de ajuste de 8 SKU, matemática de admisión UMA y resolución de problemas en silicio real.
- **[Estándar de Certificación del Núcleo (v3.0)](../../standards/core-certification-standard.md)** — Criterios obligatorios Gate 1–4, auditoría de 4 capas de `0 B` spill y paquete de evidencias legible por máquina.

---

## Agradecimientos

### Ecosistema de Servicio, Pasarelas y Modelos
- **[Shepherd Model Gateway (`smg-project/smg`)](https://github.com/smg-project/smg)** *(antes SGLang Model Gateway)* — Pasarela de enrutamiento de modelos Rust de alto rendimiento integrada en `serve/` para APIs OpenAI/Anthropic, compatibilidad multi-harness y observabilidad en streaming.
- **[Equipo Qwen (`Qwen3.5 / 3.6 / 3.8 / Qwen4`)](https://github.com/QwenLM/Qwen3)** — Arquitecturas abiertas de modelos híbridos lineales/dispersos (`GDN`, `QSA`, `4-Stream Hyper-Connections`, `N-gram PLE`) y pesos base que impulsan nuestros kernels insignia M5.
- **[Meta (`Muse-Glimmer-1.5-30B` y `-assistant`)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** — Arquitectura densa 3:1 SWA-2048 + Global NoPE, contexto nativo `1M`, razonamiento canalizado ATEM y borrador especulativo nativo `block_size=16`.
- **[DeepSeek (`DeepSeek-V4.1-Flash-1214`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** — Atención dispersa híbrida MLA/CSA2, Sinkhorn Hyper-Connections de 4 flujos, memoria Engram de vocabulario 16M y arquitectura DSpark MTP de 3 capas integrada.
- **[`jundot/omlx`](https://github.com/jundot/omlx)** — Ecosistema de inferencia en Apple Silicon y líneas base de cuantización `oQ`.
- **[`Neroued/ninfer`](https://github.com/Neroued/ninfer)** — Motor nativo de referencia que inspira la propiedad explícita de memoria, la planificación determinista y las utilidades de texto en C++.
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — `common/jinja` (`llama-jinja`) upstream que impulsa el renderizado de plantillas de chat en C++ sin Python dentro de `serve/`.
- **[`p-e-w/heretic`](https://github.com/p-e-w/heretic)** y **[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)** — Marco de modificación de modelos sin entrenamiento y ecosistema MLX para Apple Silicon.
- **[`incoai/splash`](https://github.com/incoai/splash)** — Fuente de inspiración de la comunidad de inferencia local en Apple Silicon (incluyendo caché L3 de fin de respuesta y benchmarking de kernels Hyper-Connection).

### Decodificación Especulativa y Ecosistema de Borradores
- **[`z-lab/dflash`](https://github.com/z-lab/dflash)** y **[`bstnxbt/dflash-mlx`](https://github.com/bstnxbt/dflash-mlx)** — Arquitectura de decodificación especulativa por difusión en bloques DFlash / DFlash2 y ecosistema de borradores en Apple Silicon.
- **[RadixArk / SpecForge](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — Pesos borradores compañeros `Qwen4-35B-A3B-Dflash2` y especificación SGLang PR `#55681` de captura de características `L_i+1` post-PLE.
- **[`incoai`](https://huggingface.co/incoai)** — Pesos borradores compañeros `Qwen3.8-Flash-Next-DFlash2` y `Qwen4-35B-A3B-DFlash2` (base upstream de nuestro [`DFlash2-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2) autodestilado en Stage 9C) y diseño de captura de características por media 4-stream HC.
- **Multi-Token Prediction (`MTP`)** y **Verificación Especulativa Acoplada por Posición** — Cabezas de borrador integradas con verificación GPU sin lectura de retorno (`position_coupled_v1`).

### Arquitectura, Cuantización y Codiseño Hardware-Software
- **Hyper-Connections (`HC`)**, **Qwen Sparse Attention (`QSA`)** y **Engram / Per-Layer Embeddings (`PLE`)** — Mezcla residual multiflujo, indexación dispersa de atención top-k y embeddings por capa indexados por token.
- **[`Gated DeltaNet` (`GDN`)](https://arxiv.org/abs/2412.06464)** y **[`Flash Linear Attention` (`FLA`)](https://github.com/fla-org/flash-linear-attention)** — Kernels de prefill de atención lineal por bloques en forma WY (`gdn_chunk_nax`) y continuación de estado UMA GPU en un único CB.
- **[`KVQuant`](https://github.com/SqueezeAILab/KVQuant)**, **[`FOSCAR`](https://github.com/FutureMLS-Lab/FOSCAR)** y **[`FlashDecoding`](https://github.com/Dao-AILab/flash-attention)** — Cuantización KV de bajos bits `affine4_g128` y decodificación Split-KV con softmax en línea paralelo.
- **`ActKV-Lite` / `KVMem` / `Quest` y `YaRN` (`Dynamic YaRN`)** — Expulsión LRFU, archivado UMA ↔ NVMe de 2 niveles con recuperación Quest NEON SDOT y extensión RoPE NTK-by-parts para contexto `512K / 1M`.
- **OCP Microscaling (`MXFP4`)**, **NVIDIA `NVFP4`**, **[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)**, **[`QuIP#` / `FWHT`](https://github.com/Cornell-RelaxML/quip-sharp)**, **[`AWQ`](https://github.com/mit-han-lab/llm-awq)**, **[`DuQuant`](https://github.com/Hsu1023/DuQuant)**, **[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** y **`MACaQ`** — Fundamentos de cuantización y rotación ortogonal detrás de la tubería `MIVFP4` / `MIVFP4e` de `encoder/`.
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**, **[`SageAttention2`](https://github.com/thu-ml/SageAttention)**, **[`MInference`](https://github.com/microsoft/MInference)**, **[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** y **[`LoRA`](https://arxiv.org/abs/2106.09685)** — Atención prefill NAX en bloques, QK `INT8` + PV `FP16`, dispersión vertical-slash, recálculo selectivo RAG y LoRA dual (`merge`/`bypass`).
