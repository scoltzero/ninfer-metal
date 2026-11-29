[English](../../microkernel-foundry.md) | [简体中文](../zh-CN/microkernel-foundry.md) | [繁體中文](../zh-TW/microkernel-foundry.md) | [日本語](../ja/microkernel-foundry.md) | [한국어](../ko/microkernel-foundry.md) | **Español** | [Français](../fr/microkernel-foundry.md) | [Deutsch](../de/microkernel-foundry.md)

# Microkernel Foundry

`ninfer-metal` (`miv/`) ofrece inferencia Metal 4 NAX y Dual-ANE a nivel de silicio en Apple M5+ para modelos **Qwen3.5 / Qwen3.6 / Qwen3.8 Hybrid (3:1 GDN + GQA)** así como para familias generalizadas **Pure-Attention GQA + SwiGLU Dense y MoE** (Qwen2.5/Qwen3, Llama 3/3.1/3.2/3.3, Mistral/Mixtral). **Microkernel Foundry** abre el mismo sustrato de ejecución, las herramientas `packer/`/`encoder/`, la interfaz `serve/`, la suite de calibración y la canalización de certificación a colaboradores humanos y agentes de código que incorporen arquitecturas con operadores especializados.

Entre las familias prioritarias abiertas se incluyen **DeepSeek (MLA)**, **Gemma (GeGLU + Logit Softcap)**, **GLM**, **MiniMax** y derivados comunitarios cuantizados especializados como [`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx).

---

## Dos formas de contribuir

### Vía A: PR Mainline → Crédito al colaborador (recomendada)

Integra tu microkernel de familia de modelos directamente en `miv/` sobre el sustrato compartido Metal 4 NAX **`libomlx_m5_core_runtime`**.

**Proporcionado por el sustrato compartido (`miv/` + `serve/` + `packer/` + `encoder/`):**
- Runtime de ejecución Metal 4 (`MetalContext`, `MTL4CommandQueue`, doble búfer `ar_pipe_[2]`, codificador Compute ICB `< 2 GiB`, reflexión de barreras `read_write`, coordinador `Dual-ANE 2.0`).
- Memoria paginada compartida de KV y prefijos (`KvPagePool`, `SharedKvArenaPool`, conteo de referencias CoW, `SharedPrefixCache`, anclas `<think>`, `UmaCheckpointPool`, `CacheBlend`).
- Primitivas triestado de NAX y decodificación (`mivfp4_nax`, `mxfp4_nax`, `affine_nax`, `bf16_nax`, `moe_nax`, `w4a8_nax` sin LUT/sin DRAM, `SIMD QMV` coalescido, `Split-KV` / `Flash-NAX`, `Sage2 + MInference`, `gdn_chunk_nax`, `LoRA` de modo dual).
- Cargador de contenedores `.miv` v2/v2.1, detector de dos capas y reempaquetador ([`packer/m5_artifact.py`](../../../packer/README.md)), codificador de 5 etapas `mivfp4`/`mivfp4e` ([`encoder/m5_mivfp4_quantize.py`](../../../encoder/README.md)), contadores de hardware de `24 MHz`, servidor OpenAI autónomo ([`serve/`](../../../serve/README.md)), `MIV.app` ([`miv-app/`](../../../miv-app/README.md)) y demonio SPI v2 (`mseries_backendd`).

**Qué añade tu PR:** El grafo de capas y analizador de configuración de la arquitectura objetivo, las reglas de mapeo de pesos en `packer/m5_artifact.py` y los kernels específicos de la arquitectura (p. ej., compresión/descompresión latente MLA, GeGLU, Softcap, sumideros de ventana deslizante o enrutadores MoE personalizados) que aporten una ganancia neta de **`>= +10%–12%`** en microsondas sobre DRAM en frío. Tu familia funcionará automáticamente en `serve/`, `MIV.app` y `oMLX-extend`, y aparecerá con crédito al colaborador en la tabla de [Modelos soportados](README.md).

### Vía B: Sidecar paralelo → PR o Issue → Atribución al repositorio original

Para arquitecturas experimentales, formatos de pesos a medida o ciclos de lanzamiento independientes, distribuye un paquete aislado Sidecar SPI v2 bajo:

```text
~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/
```

Expón un enlace simbólico atómico `current` con un `provider.json` que declare `supported_topologies`, `supported_model_types`, `artifact_extensions` y un punto de entrada `converter` incluido (`--source <dir> --output <file> --source-repo <id>`). Envía un PR o Issue para registrarlo en [`omlx-extend/registry/microkernels.json`](../../../omlx-extend/registry/microkernels.json) (`sync_microkernels.sh`) y enlazar tu repositorio en el catálogo de [Modelos soportados](README.md). Tanto `oMLX-extend` como el servidor autónomo `serve/ninfer-metal-serve --providers-dir` descubren y alojan sidecars de la Vía B junto a `miv` bajo arbitraje UMA unificado.

**Licencias:** Los PR mainline de la **Vía A** enlazan en `miv/` bajo **[GPL-3.0](../../../LICENSE)** (se aceptan contribuciones GPL-3.0, Apache-2.0 o MIT); los sidecars paralelos de la **Vía B** se comunican sobre `AF_UNIX` SPI v2 y pueden usar cualquier licencia.

---

## Catálogo de familias de modelos

| Familia de arquitectura | Modelos representativos | Estado | Vía |
|---|---|---|---|
| **Qwen Hybrid (3:1 GDN + GQA)** | Qwen3.5 / 3.6 / 3.8 Dense (`0.8B–27B`) y MoE (`35B-A3B`, `122B-A10B`) + `DFlash2` / `MTP` | **Disponible** (`miv/`) | Vía A (Mainline) |
| **Pure-Attention GQA + SwiGLU (Dense y MoE)** | Qwen2.5 / Qwen3, Llama 3 / 3.1 / 3.2 / 3.3, Mistral / Mixtral (`head_dim` 64/128/256, QK-norm y compuerta de salida opcionales, `2..256` expertos) | **Disponible** (`miv/`, verificado mediante `packer/ inspect-source`) | Vía A (Mainline) |
| **Multi-Head Latent Attention (MLA)** | Familia DeepSeek V3 / R1 / V3.2 | Abierto a PRs | Vía A / Vía B |
| **GeGLU / Softcap / Ventana deslizante** | Familia Gemma 2 / 3 / 4 | Abierto a PRs | Vía A |
| **MoE personalizados / Arquitecturas híbridas** | GLM-4/5, MiniMax, Mamba-2, derivados cuantizados comunitarios (`heretic-mlx`) | Abierto a PRs | Vía A / Vía B |

---

## Ciclo de autoría y certificación en cuatro pasos

1. **Calibrar el Mac objetivo (`Stage B: H0 + H1`)**: Mide $B_{\text{DRAM}}$, $C_{\text{SLC}}$, $P_{\text{NAX}}$ e $I_{\text{ridge}}$ mediante `omlx_m5_probe` / barridos DMA `H0` y barridos de operadores `H1`; normaliza todos los umbrales de aceptación con las constantes de silicio medidas.
2. **Primero una microsonda sobre DRAM en frío (`~50–100` líneas)**: Evalúa microsondas independientes sobre DRAM en frío (`working set >= 3–4 × C_SLC`, `>= 30` medianas con barrera serie). Conserva solo kernels con **`>= +10%–12%`** de ganancia neta y elimina los PSO perdedores antes de abrir un PR.
3. **Perfilado por subcapa y auditoría de 4 capas de cero derrames Apple10**: Perfila subcapas de GPU con `omlx_m5_hw_counter_probe` y ejecuta `python3 scripts/verify_apple10_sram_spills.py --all` (`<= 16 KiB` de SRAM global de TG, `<= 10 KiB` de SRAM de TG en W4A8, **`0 B` de derrames de registros AGX**, `MTL_SHADER_VALIDATION=1` limpio).
4. **Enviar el paquete de evidencia legible por máquina de 5 archivos**: Adjunta `certification-evidence/<core-id>-<version>-<sku>/` con `h0-capability.json`, `h1-calibration-<sku>.json`, `dim-a-f-bench.json`, `parity-report.json` (`0-ULP` + PPL + Multi-Needle NIAH) y `otool-audit.txt` (solo frameworks del sistema Apple + salida de CTest).

---

## Lectura obligatoria para colaboradores y agentes

- **[Skill de autoría de núcleos Silicon-Squeeze](../../dim-guides/qwen-mxfp4-oq4e-silicon-squeeze-skill.md)** — Metodología de bajo nivel para `MTLGPUFamilyApple10+` lista para cargar en agentes de código.
- **[Estándar de certificación del núcleo](../../standards/core-certification-standard.md)** — Criterios exactos de aprobación de las Compuertas 1–4, contrato Provider SPI v2, umbrales Roofline y reglas de certificación Tier 1 / Tier 2.
- **[Manual de optimización de la serie Apple M5](../../silicon-guides/m5-series-optimization-playbook.md)** — Cálculo de ocupación de threadgroup de `32 KiB`, ecuaciones de admisión de memoria unificada y escalado Base / Pro / Max / Ultra.
