**English** | [简体中文](i18n/zh-CN/architecture.md) | [繁體中文](i18n/zh-TW/architecture.md) | [日本語](i18n/ja/architecture.md) | [한국어](i18n/ko/architecture.md) | [Español](i18n/es/architecture.md) | [Français](i18n/fr/architecture.md) | [Deutsch](i18n/de/architecture.md)

# Architecture & Multi-Model Coexistence

`ninfer-metal` separates its repository into **six independent top-level products** — **`packer/`**, **`encoder/`**, **`miv/`**, **`serve/`**, **`miv-app/`**, and **`omlx-extend/`** (alongside upstream-synced `omlx/`) — all converging onto one single-copy `.miv` v2/v2.1 weight format and one pure C++20 / Objective-C++ / Metal 4 NAX & Dual-ANE runtime (`miv/`, `libomlx_m5_core_runtime.a`).

---

## System Topology (6 Products & Dual-Mode Hosting)

```mermaid
flowchart LR
    subgraph Prep["Offline Weight Tooling (Python)"]
        Packer["packer/m5_artifact.py<br/>2-Layer Detector · NAX Pre-Tile<br/>MXFP4/NVFP4 Lossless Transcode"]
        Encoder["encoder/m5_mivfp4_quantize.py<br/>SpinQuant · AWQ · FWHT-64<br/>GPTQ/LDLQ · Sim-A8 MACaQ"]
    end

    subgraph Desktop["Standalone Desktop (miv-app/)"]
        MivApp["MIV.app (SwiftUI macOS)<br/>Bundled Core · Quant Studio · Evals"]
    end

    subgraph ServeHost["Standalone Server (serve/)"]
        Serve["ninfer-metal-serve (C++20)<br/>HTTP/SSE · Web UI (/) · BPE · Jinja<br/>&lt;think&gt; &amp; &lt;tool_call&gt; parser"]
        MultiHost["MultiModelHost + ProviderRegistry<br/>O(1) routing · UMA cap · gpu_contended"]
        InProc["LocalEngineBackend (inproc)"]
        UdsClient["UdsSidecarBackend (SPI v2)"]
    end

    subgraph Host["oMLX-extend (omlx-extend/ + omlx/ v0.8.4)"]
        Router["O(1) Auto Router<br/>detect_adapted()"]
        Stock["Stock oMLX MLX<br/>(Unadapted models untouched)"]
        Enforcer["ProcessMemoryEnforcer<br/>&amp; EnginePool"]
    end

    subgraph Core["MIV Core (miv/ · Zero MLX · Zero Python)"]
        Daemon["mseries_backendd<br/>AF_UNIX NDJSON RPC v2"]
        Runtime["libomlx_m5_core_runtime.a<br/>Tri-State NAX/QMV · Dual-ANE 2.0<br/>Sage2+MInf · CacheBlend · LoRA"]
    end

    subgraph PathB["Path B Microkernels (Providers/*/current/provider.json)"]
        SidecarB["External SPI v2 Daemons<br/>(MLA / Gemma / custom cores)"]
    end

    Packer -- ".miv v2/v2.1" --> Runtime
    Encoder -- "mivfp4 / mivfp4e" --> Packer
    MivApp -- "HTTP/SSE + Local Tools" --> Serve
    Serve --> MultiHost
    MultiHost --> InProc --> Runtime
    MultiHost --> UdsClient -- "AF_UNIX SPI v2" --> SidecarB
    Router -- "No .miv" --> Stock
    Router -- ".miv / auto-repack" --> Daemon --> Runtime
    Router -- "Path B manifest" --> SidecarB
    Enforcer -- "memory_budget / trim_cache / hints" --> Daemon
    Enforcer --> SidecarB
```

---

## 1. Offline Weight Pipeline (`packer/` + `encoder/`)

- **`packer/m5_artifact.py`** implements a `< 5 ms` header-only **Two-Layer Compatibility Detector** (`inspect-source`), VLM non-text tensor stripping, single-copy NAX lane/tile packing (`oq_nax_lane_g64_v2`, `mx_nax_tiled_bk128_v1`, `mivfp4_nax_lane_g64_v2`, `direct_bf16_v1` / `direct_f16_v1`), `DFlash2` / `MTP` bundling, and fast lossless `MXFP4` / `NVFP4` → `mivfp4_e2m1` transcoding.
- **`encoder/m5_mivfp4_quantize.py`** implements hardware-co-designed offline quantization for `BF16` / `FP16` / `FP8` checkpoints into `mivfp4` (`4.50 bpw`, `MIV_GAUSS_I8`) or `mivfp4e` (`~4.7 bpw`, sensitive layers retained in `oq_affine_q8_g64_bf16_v1`): SpinQuant $R_1/R_2$ (with synchronous orthogonal absorption into `DFlash2.fc` / `MTP.fc`) → AWQ/DuQuant smoothing → Canonical Pad-on-Pack (`K % 64 == 0`) + `FWHT-64` → rotated-domain GPTQ/LDLQ → Simulated-A8 `MACaQ`. Existing `oQ` checkpoints are explicitly protected by `[oq_requant_forbidden]` so they repack losslessly through `packer/` onto native `oq_nax_lane_g64_v2`.

---

## 2. Tri-State Metal 4 NAX & Dual-ANE 2.0 Core (`miv/`)

One `mmap`-resident `.miv` weight file feeds all three Apple M5 Ultra hardware regimes with **zero runtime re-tiling (`1.0×` footprint)** and **`0 B` register spills** (`<= 10 KiB` TG SRAM on W4A8 kernels for 3 TGs/core):

1. **Pure Decode (`M = 1..2`, bandwidth-bound `992 GB/s`)**: Coalesced `uint4` `SIMD QMV` (`pretiled_qmv_*_t1/m2`) reading `pi64` / lane-v2 planes directly with fused RMSNorm and two-stage GPU Argmax.
2. **Speculative Verify & Small Batch (`M = 4..16`)**: `BM=8` `W4A16` NAX (`SK=8`) feeding `Native MTP` and `DFlash2` (with 8-SIMDgroup draft attention and `retain_frontier` ring KV reuse) under strict **`0-ULP` parity** with `T=1` decode.
3. **Prefill & Large Batch (`M >= 32`, compute-bound)**:
   - **Zero-LUT / Zero-DRAM `INT8×INT8` `W4A8` NAX** (`150–167 TF` live sublayers on M5 Ultra, `0 B` spills): Zero-mean `mivfp4` eliminates activation sum `ra` buffers completely (`8.50 KiB` SRAM); `128t BM=64 SWI8` Mode B fuses Gate+Up+SwiGLU+FWHT-64+A8 without writing intermediate activations to DRAM.
   - **Attention & Context Stack**: `2-SG NAX Split-KV` (`0-ULP` `affine4_g128`, `0.5625 B/val`), `Sage2` (`INT8` QK + `FP16` PV), `MInference` dynamic block sparsity (`3.26×` 256K speedup, `100%` NIAH), `CacheBlend` selective RAG recomputation, and `gdn_chunk_nax` WY-form linear attention.
   - **Dual-ANE 2.0 Co-Execution (`ane_dual_offload.mm`)**: Zero-reconversion extraction (including `0-ULP` direct symmetric `G=64 INT8` from non-FWHT `mivfp4`), `skip_ra` zero-mean unpack, 80-core wave-snapped splitting (`17,408 -> 15,360 GPU + 2,048 Dual-ANE`), cross-stage async `gdn_z` overlap on Dense, fused `MoeSharedExpertFfn` offload on MoE, and self-calibrating canary bypass (`ane_cal_v3_p31`) so ANE never regresses GPU-only throughput.
   - **Memory, Prefix Reuse & LoRA**: `< 2 GiB` safe Compute ICB with double-buffered `ar_pipe_[2]`, `QwenUmaContinuation` single-CB GDN state snapshots (`0.22–1.62 ms`), `<think>`-aware pre-decode rolling UMA anchors (`+0.02 MB` over 10 turns), dual-mode PEFT/`mlx-lm` LoRA (`merge` + `bypass` hot-swap), and strict per-SKU calibration profiles (`64-GPU` / `80-GPU`).

---

## 3. Standalone Server (`serve/`) & Desktop App (`miv-app/`)

- **`serve/ninfer-metal-serve`**: Single C++20 Mach-O binary (`cpp-httplib`, `tomlplusplus`, `utf8proc` BPE tokenizer, `llama-jinja` templates, streaming `<think>` & Qwen XML/JSON `<tool_call>` parser, embedded web console at `/`). `ProviderRegistry` + `MultiModelHost` run in-process `miv` alongside external Path B SPI v2 daemons on one HTTP port (`8080` default) under a unified UMA cap and `gpu_contended` scheduling.
- **`miv-app/` (`MIV.app`)**: Standalone SwiftUI macOS app packaging `ninfer-metal-serve`, compiled `.metallib` shaders, relocatable Python model tools (HF/ModelScope downloads, oQ + `MIVFP4`/`MIVFP4e` quantization studio, 16-suite sandboxed benchmarks), and server telemetry in one self-contained `.app` bundle.

---

## 4. `oMLX-extend` Provider SPI v2 & UMA Coexistence (`omlx-extend/` + `omlx/`)

- **O(1) Auto-Routing**: `detect_adapted(model_dir)` checks `.miv` / `.omlxm5` artifacts (or auto-repackable checkpoints) in `< 1 ms` without spawning subprocesses. Unadapted models stay 100% on Stock MLX; adapted models can opt back to Stock MLX anytime via `external_engine: "stock"`.
- **UMA Coordination (Protocol v2)**: `ProcessMemoryEnforcer` enforces hard `memory_budget_bytes` caps (including resident `lora_buffer_bytes`), triggers `<= 100 ms` `trim_cache` eviction of unpinned prefix slabs before model eviction, and sends `set_scheduler_hint(gpu_contended=true/false)` to bound prefill chunks when MLX and sidecar models run simultaneously. Each sidecar runs in an isolated process group over an instance-private `AF_UNIX` socket.
- **Atomic Hot-Update**: Releases unpack side-by-side under `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/versions/<tag>/` and activate via POSIX atomic rename of the `current` symlink without touching oMLX's Python environment.

---

## 5. Monorepo Release Tracks

| Track | Directories | Tag Pattern | Workflow |
|---|---|---|---|
| **Core + Server + Tooling** | `miv/`, `serve/`, `packer/`, `encoder/` | `miv-v0.05` (`<codename>-vX.YZ`) | [`.github/workflows/release-ninfer-metal.yml`](../.github/workflows/release-ninfer-metal.yml) |
| **oMLX-extend Host** | `omlx-extend/` + `omlx/` | `omlx-extend-vX.Y.Z` / `-mixN` | [`.github/workflows/sync-omlx-extend.yml`](../.github/workflows/sync-omlx-extend.yml) |
| **Standalone Desktop App** | `miv-app/` | `./miv-app/build-app.sh` | Standalone macOS `.app` bundle |

---

## Deep-Dive References

- [`v0.05` `mivfp4` / `mivfp4e` & Dual-ANE 2.0 Specification](roadmap/v0.05-mivfp4-native-plan.md)
- [Porting Architecture v2](backend/ninfer-m5-porting-architecture-v2.md) · [`.miv` Artifact Format v1](backend/artifact-format-v1.md) · [Dispatch Contract v1](backend/dispatch-contract-v1.md)
- [Hardware & Software Boundaries v1](foundations/hardware-software-boundaries-v1.md) · [Core Certification Standard](standards/core-certification-standard.md)
