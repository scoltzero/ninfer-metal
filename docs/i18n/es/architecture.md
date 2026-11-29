[English](../../architecture.md) | [简体中文](../zh-CN/architecture.md) | [繁體中文](../zh-TW/architecture.md) | [日本語](../ja/architecture.md) | [한국어](../ko/architecture.md) | **Español** | [Français](../fr/architecture.md) | [Deutsch](../de/architecture.md)

# Arquitectura y coexistencia multimodelo

`ninfer-metal` separa su repositorio en **seis productos independientes de nivel superior** — **`packer/`**, **`encoder/`**, **`miv/`**, **`serve/`**, **`miv-app/`** y **`omlx-extend/`** (junto al `omlx/` sincronizado con upstream) — todos convergiendo hacia un formato de pesos `.miv` v2/v2.1 de copia única y un único runtime puro en C++20 / Objective-C++ / Metal 4 NAX y Dual-ANE (`miv/`, `libomlx_m5_core_runtime.a`).

---

## Topología del sistema (6 productos y alojamiento de modo dual)

```mermaid
flowchart LR
    subgraph Prep["Herramientas offline de pesos (Python)"]
        Packer["packer/m5_artifact.py<br/>Detector de 2 capas · Premosaico NAX<br/>Transcodificación sin pérdida MXFP4/NVFP4"]
        Encoder["encoder/m5_mivfp4_quantize.py<br/>SpinQuant · AWQ · FWHT-64<br/>GPTQ/LDLQ · Sim-A8 MACaQ"]
    end

    subgraph Desktop["Escritorio autónomo (miv-app/)"]
        MivApp["MIV.app (SwiftUI macOS)<br/>Núcleo integrado · Estudio Quant · Evals"]
    end

    subgraph ServeHost["Servidor autónomo (serve/)"]
        Serve["ninfer-metal-serve (C++20)<br/>HTTP/SSE · Web UI (/) · BPE · Jinja<br/>Analizador &lt;think&gt; y &lt;tool_call&gt;"]
        MultiHost["MultiModelHost + ProviderRegistry<br/>Enrutamiento O(1) · Límite UMA · gpu_contended"]
        InProc["LocalEngineBackend (inproc)"]
        UdsClient["UdsSidecarBackend (SPI v2)"]
    end

    subgraph Host["oMLX-extend (omlx-extend/ + omlx/ v0.8.4)"]
        Router["Enrutador automático O(1)<br/>detect_adapted()"]
        Stock["Stock oMLX MLX<br/>(Modelos no adaptados intactos)"]
        Enforcer["ProcessMemoryEnforcer<br/>y EnginePool"]
    end

    subgraph Core["Núcleo MIV (miv/ · Sin MLX · Sin Python)"]
        Daemon["mseries_backendd<br/>AF_UNIX NDJSON RPC v2"]
        Runtime["libomlx_m5_core_runtime.a<br/>NAX/QMV triestado · Dual-ANE 2.0<br/>Sage2+MInf · CacheBlend · LoRA"]
    end

    subgraph PathB["Microkernels Vía B (Providers/*/current/provider.json)"]
        SidecarB["Demonios externos SPI v2<br/>(MLA / Gemma / núcleos propios)"]
    end

    Packer -- ".miv v2/v2.1" --> Runtime
    Encoder -- "mivfp4 / mivfp4e" --> Packer
    MivApp -- "HTTP/SSE + Herramientas locales" --> Serve
    Serve --> MultiHost
    MultiHost --> InProc --> Runtime
    MultiHost --> UdsClient -- "AF_UNIX SPI v2" --> SidecarB
    Router -- "Sin .miv" --> Stock
    Router -- ".miv / auto-repack" --> Daemon --> Runtime
    Router -- "Manifiesto Vía B" --> SidecarB
    Enforcer -- "memory_budget / trim_cache / hints" --> Daemon
    Enforcer --> SidecarB
```

---

## 1. Canalización offline de pesos (`packer/` + `encoder/`)

- **`packer/m5_artifact.py`** implementa un **Detector de compatibilidad de dos capas** basado solo en cabeceras en `< 5 ms` (`inspect-source`), eliminación de tensores no textuales de VLM, empaquetado de carriles/mosaicos NAX de copia única (`oq_nax_lane_g64_v2`, `mx_nax_tiled_bk128_v1`, `mivfp4_nax_lane_g64_v2`, `direct_bf16_v1` / `direct_f16_v1`), empaquetado de `DFlash2` / `MTP` y transcodificación rápida sin pérdida `MXFP4` / `NVFP4` → `mivfp4_e2m1`.
- **`encoder/m5_mivfp4_quantize.py`** implementa la cuantización offline codiseñada con el hardware para checkpoints `BF16` / `FP16` / `FP8` hacia `mivfp4` (`4.50 bpw`, `MIV_GAUSS_I8`) o `mivfp4e` (`~4.7 bpw`, manteniendo capas sensibles en `oq_affine_q8_g64_bf16_v1`): SpinQuant $R_1/R_2$ (con absorción ortogonal síncrona en `DFlash2.fc` / `MTP.fc`) → suavizado AWQ/DuQuant → Canonical Pad-on-Pack (`K % 64 == 0`) + `FWHT-64` → GPTQ/LDLQ en dominio rotado → Simulated-A8 `MACaQ`. Los checkpoints `oQ` existentes están protegidos explícitamente mediante `[oq_requant_forbidden]` para que se reempaqueten sin pérdida a través de `packer/` sobre `oq_nax_lane_g64_v2` nativo.

---

## 2. Núcleo triestado Metal 4 NAX y Dual-ANE 2.0 (`miv/`)

Un solo archivo de pesos `.miv` residente vía `mmap` alimenta los tres regímenes de hardware del Apple M5 Ultra con **cero remosaico en tiempo de ejecución (huella `1.0×`)** y **`0 B` de derrames de registros** (`<= 10 KiB` de SRAM de TG en kernels W4A8 para 3 TG/núcleo):

1. **Decodificación pura (`M = 1..2`, limitada por ancho de banda `992 GB/s`)**: `SIMD QMV` `uint4` coalescido (`pretiled_qmv_*_t1/m2`) que lee planos `pi64` / lane-v2 directamente con RMSNorm fusionado y Argmax en GPU en dos etapas.
2. **Verificación especulativa y lotes pequeños (`M = 4..16`)**: NAX `W4A16` `BM=8` (`SK=8`) que alimenta `Native MTP` y `DFlash2` (con atención borrador de 8 SIMDgroups y reutilización en anillo de KV `retain_frontier`) bajo estricta **paridad `0-ULP`** con la decodificación `T=1`.
3. **Prefill y lotes grandes (`M >= 32`, limitados por cómputo)**:
   - **NAX `INT8×INT8` `W4A8` sin LUT y sin DRAM** (`150–167 TF` en subcapas reales sobre M5 Ultra, `0 B` de derrames): `mivfp4` de media cero elimina por completo los búferes de suma de activaciones `ra` (`8.50 KiB` de SRAM); `128t BM=64 SWI8` Modo B fusiona Gate+Up+SwiGLU+FWHT-64+A8 sin escribir activaciones intermedias en DRAM.
   - **Pila de atención y contexto**: `2-SG NAX Split-KV` (`0-ULP` `affine4_g128`, `0.5625 B/val`), `Sage2` (`INT8` QK + `FP16` PV), dispersión dinámica de bloques `MInference` (`3.26×` de aceleración en 256K, `100%` NIAH), recálculo selectivo de RAG `CacheBlend` y atención lineal en forma WY `gdn_chunk_nax`.
   - **Coejecución Dual-ANE 2.0 (`ane_dual_offload.mm`)**: Extracción sin reconversión (incluido `G=64 INT8` simétrico directo `0-ULP` desde `mivfp4` sin FWHT), desempaquetado de media cero `skip_ra`, división ajustada a ondas de 80 núcleos (`17,408 -> 15,360 GPU + 2,048 Dual-ANE`), solapamiento asíncrono entre etapas de `gdn_z` en Dense, descarga fusionada de `MoeSharedExpertFfn` en MoE y bypass canary autocalibrado (`ane_cal_v3_p31`) para que ANE nunca degrade el rendimiento solo de GPU.
   - **Memoria, reutilización de prefijos y LoRA**: Compute ICB seguro de `< 2 GiB` con doble búfer `ar_pipe_[2]`, instantáneas de estado GDN de un único CB `QwenUmaContinuation` (`0.22–1.62 ms`), anclas UMA continuas predecodificación sensibles a `<think>` (`+0.02 MB` en 10 turnos), LoRA nativo PEFT/`mlx-lm` de modo dual (`merge` + intercambio en caliente `bypass`) y perfiles estrictos de calibración por SKU (`64-GPU` / `80-GPU`).

---

## 3. Servidor autónomo (`serve/`) y aplicación de escritorio (`miv-app/`)

- **`serve/ninfer-metal-serve`**: Único binario Mach-O en C++20 (`cpp-httplib`, `tomlplusplus`, tokenizador BPE `utf8proc`, plantillas `llama-jinja`, analizador en streaming de `<think>` y `<tool_call>` XML/JSON de Qwen, consola web integrada en `/`). `ProviderRegistry` + `MultiModelHost` ejecutan `miv` en proceso junto a demonios externos SPI v2 de la Vía B en un solo puerto HTTP (`8080` por defecto) bajo un límite UMA unificado y planificación `gpu_contended`.
- **`miv-app/` (`MIV.app`)**: Aplicación macOS autónoma en SwiftUI que empaqueta `ninfer-metal-serve`, shaders `.metallib` compilados, herramientas Python reubicables de modelos (descargas de HF/ModelScope, estudio de cuantización oQ + `MIVFP4`/`MIVFP4e`, benchmarks aislados de 16 suites) y telemetría del servidor en un único paquete `.app` autocontenido.

---

## 4. Provider SPI v2 de `oMLX-extend` y coexistencia UMA (`omlx-extend/` + `omlx/`)

- **Enrutamiento automático O(1)**: `detect_adapted(model_dir)` comprueba los artefactos `.miv` / `.omlxm5` (o checkpoints reempaquetables automáticamente) en `< 1 ms` sin lanzar subprocesos. Los modelos no adaptados permanecen al 100% en Stock MLX; los modelos adaptados pueden volver a Stock MLX en cualquier momento mediante `external_engine: "stock"`.
- **Coordinación UMA (Protocolo v2)**: `ProcessMemoryEnforcer` aplica límites estrictos `memory_budget_bytes` (incluyendo `lora_buffer_bytes` residentes), activa la expulsión `trim_cache` en `<= 100 ms` de bloques de prefijo no fijados antes de desalojar modelos y envía `set_scheduler_hint(gpu_contended=true/false)` para acotar los fragmentos de prefill cuando MLX y los modelos sidecar se ejecutan simultáneamente. Cada sidecar corre en un grupo de procesos aislado a través de un socket `AF_UNIX` privado por instancia.
- **Actualización atómica en caliente**: Las versiones se desempaquetan en paralelo bajo `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/versions/<tag>/` y se activan mediante renombrado atómico POSIX del enlace simbólico `current` sin tocar el entorno Python de oMLX.

---

## 5. Pistas de lanzamiento del monorepositorio

| Pista | Directorios | Patrón de etiqueta | Flujo de trabajo |
|---|---|---|---|
| **Núcleo + Servidor + Herramientas** | `miv/`, `serve/`, `packer/`, `encoder/` | `miv-v0.05` (`<codename>-vX.YZ`) | [`.github/workflows/release-ninfer-metal.yml`](../../../.github/workflows/release-ninfer-metal.yml) |
| **Host `oMLX-extend`** | `omlx-extend/` + `omlx/` | `omlx-extend-vX.Y.Z` / `-mixN` | [`.github/workflows/sync-omlx-extend.yml`](../../../.github/workflows/sync-omlx-extend.yml) |
| **Aplicación de escritorio autónoma** | `miv-app/` | `./miv-app/build-app.sh` | Paquete `.app` autónomo para macOS |

---

## Referencias técnicas detalladas

- [Especificación `v0.05` `mivfp4` / `mivfp4e` y Dual-ANE 2.0](../../roadmap/v0.05-mivfp4-native-plan.md)
- [Arquitectura de portado v2](../../backend/ninfer-m5-porting-architecture-v2.md) · [Formato de artefacto `.miv` v1](../../backend/artifact-format-v1.md) · [Contrato de despacho v1](../../backend/dispatch-contract-v1.md)
- [Límites de hardware y software v1](../../foundations/hardware-software-boundaries-v1.md) · [Estándar de certificación del núcleo](../../standards/core-certification-standard.md)
