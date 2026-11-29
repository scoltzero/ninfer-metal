[English](../../releases/miv-v0.05-changelog.md) | [简体中文](../zh-CN/miv-v0.05-changelog.md) | [繁體中文](../zh-TW/miv-v0.05-changelog.md) | [日本語](../ja/miv-v0.05-changelog.md) | [한국어](../ko/miv-v0.05-changelog.md) | **Español** | [Français](../fr/miv-v0.05-changelog.md) | [Deutsch](../de/miv-v0.05-changelog.md)

# Notas de lanzamiento de `ninfer-metal` `miv-v0.05`

> **Núcleo y servidor**: `ninfer-metal` `miv-v0.05` (`codename: miv` · `core_abi: 1` · `protocol_version: 2`)
> **Escritorio autónomo**: `MIV.app` (`miv-app/`, aplicación macOS en SwiftUI que integra `ninfer-metal-serve`, herramientas de modelos, estudio de cuantización y benchmarks)
> **Host complementario**: `oMLX-extend` (`omlx-extend/` sobre `jundot/omlx` `v0.8.4`)
> **Plataforma objetivo**: Apple M5 / M5 Pro / M5 Max / M5 Ultra (`MTLGPUFamilyApple10+` + Dual-ANE), macOS 27+

`miv-v0.05` reúne la **pila de aceleración de prefill `1K–256K` de la Fase 3.1** (`3.26×` más rápido en TTFT de `256K`, `150–167 TF` en subcapas NAX reales, `0 B` de derrames, `100%` en Multi-Needle NIAH), la **codificación nativa de 4 bits `mivfp4` / `mivfp4e` codiseñada con el hardware y la coejecución Dual-ANE 2.0**, la **aplicación autónoma SwiftUI `MIV.app`**, el **soporte generalizado Pure-Attention GQA + MoE** y una **arquitectura raíz limpia de 6 productos** (`miv/`, `serve/`, `packer/`, `encoder/`, `miv-app/`, `omlx-extend/`).

---

## 1. Benchmarks medidos en Apple M5 Ultra (`80-GPU / 256 GiB`)

### 1.1 Decodificación de flujo único y aceleración especulativa `0-ULP`

![Aceleración de decodificación de flujo único y especulativa 0-ULP](../../assets/charts/decode-speedup.svg)

- La decodificación AR pura supera a `oMLX 0.8.0` estándar en todos los formatos de pesos: **`64.63 tok/s`** (`+14.5%`) en `Qwen3.8-27B MXFP4`, **`54.03 tok/s`** (`+7.3%`) en `27B oQ4e` y **`216.44 tok/s`** (`+23.7%`) en `Qwen3.6-35B-A3B MXFP4`.
- La decodificación especulativa eleva los flujos de programación en `27B` hasta **`186.74 tok/s`** (`DFlash2`, `2.89×` AR) y **`140.48 tok/s`** (`Native MTP`, `+36.0%` sobre oMLX MTP a `103.28 tok/s`) con paridad `0-ULP` de `128/128`.

### 1.2 Aceleración de prefill en frío `1K → 256K` (aceptación en hardware real Fase 3.1)

![Rendimiento de prefill en frío de 1K a 256K y aceleración de TTFT en 256K](../../assets/charts/prefill-scaling.svg)

- **`B1_swar` MXFP4 sin LUT + `128t BM=64 SWI8` Modo B sin DRAM**: Elimina los enlaces `mxfp4_lut` del host y el tráfico intermedio de DRAM en SwiGLU (`-4.56 GiB/chunk`), llevando el rendimiento NAX real de 64 capas en `T=16K` a **`166.9 TF`** en QKV / **`161.5 TF`** en SwiGLU Modo B / **`155.2 TF`** en Down sobre `oQ4e`, y **`154.5 TF`** en QKV / **`150.1 TF`** en SwiGLU Modo B sobre `MXFP4` (`0 B` de derrames de registros).
- **`Qwen3.8-27B-oQ4e-mtp` (`model.v2.miv`)**: Alcanza **`2,831.7 tok/s`** (`11.53 s`) en `32K` y **`106.65 s` (`2,456.8 tok/s`, `246.2 eff. TF`)** en `256K` — **`3.26×`** más rápido que `v0.03 BF16` (`347.23 s`), con un pico de UMA de `23.29 GiB`.
- **`Qwen3.8-27B-mxfp4` (`model.v2.miv`)**: Alcanza **`2,715.4 tok/s`** (`12.02 s`) en `32K` y **`110.52 s` (`2,370.9 tok/s`)** en `256K` — **`3.20×`** más rápido que `v0.03 BF16` (`353.84 s`), con un pico de UMA de `19.35 GiB`.
- **Precisión y recuperación**: **`192/192` (`100.0%`)** en Multi-Needle NIAH simultáneo `10%/50%/90%` en todos los niveles `1K–256K`, con PPL teacher-forced idéntica bit a bit en `4K`/`16K` y **`24/24` (`100%`)** en QA RAG multisalto con `CacheBlend`. Tabla completa en la [Matriz de aceptación de la Fase 3.1](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md).

### 1.3 Escalado con concurrencia multiusuario (`B/C = 1..8`)

![Escalado de rendimiento agregado con concurrencia multiusuario](../../assets/charts/concurrency-scaling.svg)

- En `B=4`, `27B` alcanza **`500.57 tok/s`** (`oQ4e DFlash2`), **`496.60 tok/s`** (`MXFP4 DFlash2`) y **`434.92 tok/s`** (`oQ4e MTP`) — **`2.93×–3.83×`** respecto a oMLX estándar con paridad `0-ULP` de `128/128 × B`.
- `Qwen3.6-35B-A3B` escala hasta **`846.29 tok/s`** en ventana (`794.39 tok/s` extremo a extremo) en `B=8` AR puro (`+52.6%` frente a oMLX, TTFT `4.16×` más rápido).

### 1.4 Estabilidad en contexto largo (`2K → 64K`) y reutilización continua UMA multiturno

![Estabilidad de decodificación en contexto largo de 2K a 64K y huella UMA de affine4_g128](../../assets/charts/long-context-curve.svg)

![Reutilización continua de prefijos en chat corto multiturno y memoria plana del turno 1 al turno 10](../../assets/charts/multiturn-rolling.svg)

- `affine4_g128` reduce la caché KV de `64K` en un **`71.8%`** (`4.00 → 1.13 GiB`), mantiene el pico limpio de UMA en `64K` en **`15.69 GiB`** (`-3.44 GiB` frente a oMLX) y sostiene `58.92 tok/s` en AR (caída de `-4.1%` de `2K → 64K`) y `139.70 tok/s` con `DFlash2` en texto real (`0-ULP`).
- La reutilización continua de prefijos en UMA (`> 92%` de tasa de aciertos) junto a anclas predecodificación sensibles a `<think>` mantiene el crecimiento de UMA en 10 turnos en **`+0.02 MB`** (`0` desalojos) y recorta el TTFT de Turno 2+ en `<think>` de `20K` de `~9.7 s` a **`~0.25–0.30 s`**.

---

## 2. Principales hitos de ingeniería incluidos en `miv-v0.05`

1. **Codificación centrada en hardware `mivfp4` / `mivfp4e` y kernels triestado**:
   - Libro de códigos dual de `4.50 bpw` (`mivfp4_e2m1_g64_s16_v1` para transcodificación sin pérdida de `MXFP4`/`NVFP4`; `mivfp4_gauss_g64_s16_v1` para SpinQuant + AWQ + `FWHT-64` + GPTQ/LDLQ + Simulated-A8 `MACaQ` desde `BF16`/`FP16`/`FP8`), además de `mivfp4e` (`~4.7 bpw`) que promueve las capas sensibles a `oq_affine_q8_g64_bf16_v1`.
   - La codificación simétrica de media cero elimina los búferes de suma de activaciones `ra` (`8.50 KiB` de SRAM de TG en W4A8), enruta QMV `M=1..2` / NAX `W4A16` `0-ULP` `M=4..16` / NAX `W4A8` `M>=32` desde un único archivo `.miv` y aplica `[oq_requant_forbidden]` para mantener los modelos `oQ` en `oq_nax_lane_g64_v2` nativo.
2. **Coejecución Dual-ANE 2.0**:
   - Extracción directa `0-ULP` simétrica `G=64 INT8` para `mivfp4` sin FWHT, desempaquetado de media cero `skip_ra`, división ajustada a ondas de 80 núcleos (`17,408 -> 15,360 GPU + 2,048 Dual-ANE`), solapamiento asíncrono entre etapas de `gdn_z` en Dense, descarga fusionada de `MoeSharedExpertFfn` en MoE, guarda canary `ane_cal_v3_p31` y perfil en un clic **Full Speed (GPU + ANE)** en `MIV.app` y `oMLX-extend`.
3. **`MIV.app` autónoma (`miv-app/`) y separación raíz en 6 productos**:
   - Lanzamiento de `MIV.app` nativa en SwiftUI con `ninfer-metal-serve` integrado, panel web integrado, estudio de cuantización (`oQ` + `MIVFP4`/`MIVFP4e`) y benchmarks de 16 suites.
   - Separación limpia del repositorio raíz en `miv/`, `serve/`, `packer/`, `encoder/`, `miv-app/` y `omlx-extend/` (junto al `omlx/` upstream).
4. **Capacidad universal y LoRA de modo dual**:
   - Ejecución generalizada `pure_gqa_swiglu` Dense y MoE (`head_dim` 64/128/256, `2..256` expertos, `q_norm`/`k_norm` opcionales, `attn_output_gate`, `shared_expert`, `lm_head` compartido, recorte VLM) respaldada por `packer/m5_artifact.py inspect-source` en `< 5 ms`.
   - LoRA nativo HF PEFT y `mlx-lm` (fusión NAX al cargar `merge` + intercambio en caliente `BF16` en ejecución `bypass` mediante `reload_lora`).

---

## 3. Verificación y auditorías

- **Auditoría de 4 capas de SRAM y derrames de registros en Apple10**: `15/15` bibliotecas `.metallib`, `2,656/2,656` PSO inspeccionados en AGX (`icb=0` e `icb=1`), SRAM máxima de TG en W4A8 de `10,000 B <= 10,240 B`, **`max_spill_bytes = 0 B`**, prueba de humo en vivo con `MTL_SHADER_VALIDATION=1` SUPERADA.
- **Auditoría `otool -L` para Mac limpio**: Todos los binarios (`ninfer-metal-serve`, `mseries_backendd`, `m5rt_runner`, sondas) enlazan estrictamente con frameworks del sistema Apple (`CoreFoundation`, `Foundation`, `IOKit`, `Metal`) y bibliotecas dinámicas del sistema (`libc++.1`, `libSystem.B`, `libobjc.A`).
- **Versiones históricas**: [Notas de lanzamiento de `miv-v0.02`](../../releases/miv-v0.02-changelog.md) · [Notas de lanzamiento de `miv-v0.01`](miv-v0.01-changelog.md).
