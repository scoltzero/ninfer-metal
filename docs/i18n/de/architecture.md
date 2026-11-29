[English](../../architecture.md) | [简体中文](../zh-CN/architecture.md) | [繁體中文](../zh-TW/architecture.md) | [日本語](../ja/architecture.md) | [한국어](../ko/architecture.md) | [Español](../es/architecture.md) | [Français](../fr/architecture.md) | **Deutsch**

# Architektur & Multi-Modell-Koexistenz

`ninfer-metal` gliedert das Repository in **sechs unabhängige Top-Level-Produkte** — **`packer/`**, **`encoder/`**, **`miv/`**, **`serve/`**, **`miv-app/`** und **`omlx-extend/`** (ergänzt durch das mit Upstream synchronisierte `omlx/`) —, die alle auf ein einziges Single-Copy-`.miv`-v2/v2.1-Gewichtsformat und eine reine C++20- / Objective-C++- / Metal-4-NAX- & Dual-ANE-Laufzeit (`miv/`, `libomlx_m5_core_runtime.a`) zusammenlaufen.

---

## Systemtopologie (6 Produkte & Dual-Mode-Hosting)

```mermaid
flowchart LR
    subgraph Prep["Offline-Gewichtswerkzeuge (Python)"]
        Packer["packer/m5_artifact.py<br/>2-Schicht-Detektor · NAX Pre-Tile<br/>MXFP4/NVFP4 verlustfrei transkodieren"]
        Encoder["encoder/m5_mivfp4_quantize.py<br/>SpinQuant · AWQ · FWHT-64<br/>GPTQ/LDLQ · Sim-A8 MACaQ"]
    end

    subgraph Desktop["Eigenständige Desktop-App (miv-app/)"]
        MivApp["MIV.app (SwiftUI macOS)<br/>Gebündelter Kern · Quant-Studio · Evals"]
    end

    subgraph ServeHost["Eigenständiger Server (serve/)"]
        Serve["ninfer-metal-serve (C++20)<br/>HTTP/SSE · Web-UI (/) · BPE · Jinja<br/>&lt;think&gt;- &amp; &lt;tool_call&gt;-Parser"]
        MultiHost["MultiModelHost + ProviderRegistry<br/>O(1)-Routing · UMA-Limit · gpu_contended"]
        InProc["LocalEngineBackend (inproc)"]
        UdsClient["UdsSidecarBackend (SPI v2)"]
    end

    subgraph Host["oMLX-extend (omlx-extend/ + omlx/ v0.8.4)"]
        Router["O(1)-Auto-Router<br/>detect_adapted()"]
        Stock["Stock oMLX MLX<br/>(Unangepasste Modelle unverändert)"]
        Enforcer["ProcessMemoryEnforcer<br/>&amp; EnginePool"]
    end

    subgraph Core["MIV Core (miv/ · Ohne MLX · Ohne Python)"]
        Daemon["mseries_backendd<br/>AF_UNIX NDJSON RPC v2"]
        Runtime["libomlx_m5_core_runtime.a<br/>Tri-State NAX/QMV · Dual-ANE 2.0<br/>Sage2+MInf · CacheBlend · LoRA"]
    end

    subgraph PathB["Pfad-B-Microkernel (Providers/*/current/provider.json)"]
        SidecarB["Externe SPI-v2-Daemons<br/>(MLA / Gemma / eigene Kerne)"]
    end

    Packer -- ".miv v2/v2.1" --> Runtime
    Encoder -- "mivfp4 / mivfp4e" --> Packer
    MivApp -- "HTTP/SSE + lokale Tools" --> Serve
    Serve --> MultiHost
    MultiHost --> InProc --> Runtime
    MultiHost --> UdsClient -- "AF_UNIX SPI v2" --> SidecarB
    Router -- "Kein .miv" --> Stock
    Router -- ".miv / Auto-Repack" --> Daemon --> Runtime
    Router -- "Pfad-B-Manifest" --> SidecarB
    Enforcer -- "memory_budget / trim_cache / hints" --> Daemon
    Enforcer --> SidecarB
```

---

## 1. Offline-Gewichtspipeline (`packer/` + `encoder/`)

- **`packer/m5_artifact.py`** implementiert einen rein Header-basierten **zweischichtigen Kompatibilitätsdetektor** in `< 5 ms` (`inspect-source`), das Entfernen von Nicht-Text-VLM-Tensoren, Single-Copy-NAX-Lane/Tile-Packing (`oq_nax_lane_g64_v2`, `mx_nax_tiled_bk128_v1`, `mivfp4_nax_lane_g64_v2`, `direct_bf16_v1` / `direct_f16_v1`), das Bündeln von `DFlash2` / `MTP` sowie die schnelle verlustfreie Transkodierung von `MXFP4` / `NVFP4` → `mivfp4_e2m1`.
- **`encoder/m5_mivfp4_quantize.py`** implementiert die hardware-ko-designte Offline-Quantisierung von `BF16`- / `FP16`- / `FP8`-Checkpoints in `mivfp4` (`4.50 bpw`, `MIV_GAUSS_I8`) oder `mivfp4e` (`~4.7 bpw`, wobei empfindliche Layer in `oq_affine_q8_g64_bf16_v1` erhalten bleiben): SpinQuant $R_1/R_2$ (mit synchroner orthogonaler Absorption in `DFlash2.fc` / `MTP.fc`) → AWQ/DuQuant-Glättung → kanonisches Pad-on-Pack (`K % 64 == 0`) + `FWHT-64` → GPTQ/LDLQ im rotierten Raum → Simulated-A8-`MACaQ`. Bestehende `oQ`-Checkpoints werden ausdrücklich durch `[oq_requant_forbidden]` geschützt, sodass sie über `packer/` verlustfrei auf natives `oq_nax_lane_g64_v2` umgepackt werden.

---

## 2. Tri-State-Metal-4-NAX- & Dual-ANE-2.0-Kern (`miv/`)

Eine einzige per `mmap` eingebundene `.miv`-Gewichtsdatei bedient alle drei Hardware-Betriebsregime des Apple M5 Ultra **ohne Laufzeit-Re-Tiling (`1.0×` Speicherbedarf)** und mit **`0 B` Register-Spills** (`<= 10 KiB` TG-SRAM bei W4A8-Kernels für 3 TGs/Core):

1. **Reiner Decode (`M = 1..2`, bandbreitenlimitiert bei `992 GB/s`)**: Koalesziertes `uint4`-`SIMD QMV` (`pretiled_qmv_*_t1/m2`) liest `pi64`- / Lane-v2-Ebenen direkt mit fusioniertem RMSNorm und zweistufigem GPU-Argmax.
2. **Spekulative Verifikation & kleine Batches (`M = 4..16`)**: `BM=8`-`W4A16`-NAX (`SK=8`) speist `Native MTP` und `DFlash2` (mit 8-SIMDgroup-Draft-Attention und `retain_frontier`-Ring-KV-Wiederverwendung) unter strikter **`0-ULP`-Parität** zum `T=1`-Decode.
3. **Prefill & große Batches (`M >= 32`, rechenlimitiert)**:
   - **Zero-LUT / Zero-DRAM `INT8×INT8` `W4A8` NAX** (`150–167 TF` auf Live-Sublayern eines M5 Ultra, `0 B` Spills): Mittelwertfreies `mivfp4` eliminiert Aktivierungssummen-Puffer `ra` vollständig (`8.50 KiB` SRAM); `128t BM=64 SWI8` Mode B fusioniert Gate+Up+SwiGLU+FWHT-64+A8, ohne Zwischenaktivierungen ins DRAM zu schreiben.
   - **Attention- & Kontext-Stack**: `2-SG NAX Split-KV` (`0-ULP` `affine4_g128`, `0.5625 B/val`), `Sage2` (`INT8`-QK + `FP16`-PV), dynamische Block-Sparsity über `MInference` (`3.26×` Beschleunigung bei 256K, `100%` NIAH), selektive RAG-Neuberechnung via `CacheBlend` sowie WY-Form-Linear-Attention über `gdn_chunk_nax`.
   - **Dual-ANE-2.0-Koausführung (`ane_dual_offload.mm`)**: Extraktion ohne Rekonvertierung (inklusive direktem symmetrischem `0-ULP`-`G=64 INT8` aus Nicht-FWHT-`mivfp4`), mittelwertfreies `skip_ra`-Entpacken, 80-Core-Wave-angepasste Aufteilung (`17,408 -> 15,360 GPU + 2,048 Dual-ANE`), stufenübergreifende asynchrone `gdn_z`-Überlappung bei Dense, fusionierter `MoeSharedExpertFfn`-Offload bei MoE sowie selbstkalibrierender Canary-Bypass (`ane_cal_v3_p31`), sodass ANE den reinen GPU-Durchsatz niemals verschlechtert.
   - **Speicher, Präfix-Wiederverwendung & LoRA**: `< 2 GiB`-sicherer Compute ICB mit doppelt gepuffertem `ar_pipe_[2]`, Single-CB-GDN-Zustands-Snapshots (`QwenUmaContinuation`, `0.22–1.62 ms`), `<think>`-bewusste rollierende Pre-Decode-UMA-Anker (`+0.02 MB` über 10 Turns), Dual-Mode-PEFT/`mlx-lm`-LoRA (`merge` + `bypass`-Hot-Swap) und strikt nach SKU getrennte Kalibrierungsprofile (`64-GPU` / `80-GPU`).

---

## 3. Eigenständiger Server (`serve/`) & Desktop-App (`miv-app/`)

- **`serve/ninfer-metal-serve`**: Einzelnes C++20-Mach-O-Binary (`cpp-httplib`, `tomlplusplus`, `utf8proc`-BPE-Tokenizer, `llama-jinja`-Templates, Streaming-`<think>`- & Qwen-XML/JSON-`<tool_call>`-Parser, eingebettete Webkonsole unter `/`). `ProviderRegistry` + `MultiModelHost` betreiben In-Process-`miv` gemeinsam mit externen Pfad-B-SPI-v2-Daemons auf einem HTTP-Port (Standard `8080`) unter einem einheitlichen UMA-Limit und `gpu_contended`-Scheduling.
- **`miv-app/` (`MIV.app`)**: Eigenständige SwiftUI-macOS-App, die `ninfer-metal-serve`, kompilierte `.metallib`-Shader, relokierbare Python-Modellwerkzeuge (HF-/ModelScope-Downloads, Quantisierungsstudio für `oQ` + `MIVFP4`/`MIVFP4e`, 16-Suite-Sandbox-Benchmarks) und Server-Telemetrie in einem in sich geschlossenen `.app`-Bundle vereint.

---

## 4. `oMLX-extend` Provider SPI v2 & UMA-Koexistenz (`omlx-extend/` + `omlx/`)

- **O(1)-Auto-Routing**: `detect_adapted(model_dir)` erkennt `.miv`- / `.omlxm5`-Artefakte (oder automatisch umpackbare Checkpoints) in `< 1 ms` ohne Subprozess-Start. Unangepasste Modelle bleiben zu 100 % auf Stock MLX; angepasste Modelle lassen sich jederzeit über `external_engine: "stock"` auf Stock MLX zurückschalten.
- **UMA-Koordination (Protokoll v2)**: `ProcessMemoryEnforcer` erzwingt harte `memory_budget_bytes`-Obergrenzen (einschließlich residenter `lora_buffer_bytes`), löst vor einer Modellverdrängung eine `trim_cache`-Verdrängung nicht gepinnter Präfix-Slabs in `<= 100 ms` aus und sendet `set_scheduler_hint(gpu_contended=true/false)`, um Prefill-Chunks bei parallelem Betrieb von MLX- und Sidecar-Modellen zu begrenzen. Jeder Sidecar läuft in einer isolierten Prozessgruppe über einen instanzprivaten `AF_UNIX`-Socket.
- **Atomares Hot-Update**: Releases werden parallel unter `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/versions/<tag>/` entpackt und per POSIX-atomarem Rename des `current`-Symlinks aktiviert, ohne die Python-Umgebung von oMLX zu verändern.

---

## 5. Monorepo-Release-Spuren

| Spur | Verzeichnisse | Tag-Muster | Workflow |
|---|---|---|---|
| **Kern + Server + Werkzeuge** | `miv/`, `serve/`, `packer/`, `encoder/` | `miv-v0.05` (`<codename>-vX.YZ`) | [`.github/workflows/release-ninfer-metal.yml`](../../../.github/workflows/release-ninfer-metal.yml) |
| **oMLX-extend-Host** | `omlx-extend/` + `omlx/` | `omlx-extend-vX.Y.Z` / `-mixN` | [`.github/workflows/sync-omlx-extend.yml`](../../../.github/workflows/sync-omlx-extend.yml) |
| **Eigenständige Desktop-App** | `miv-app/` | `./miv-app/build-app.sh` | Eigenständiges macOS-`.app`-Bundle |

---

## Vertiefende Referenzen

- [`v0.05`-Spezifikation für `mivfp4` / `mivfp4e` & Dual-ANE 2.0](../../roadmap/v0.05-mivfp4-native-plan.md)
- [Portierungsarchitektur v2](../../backend/ninfer-m5-porting-architecture-v2.md) · [`.miv`-Artefaktformat v1](../../backend/artifact-format-v1.md) · [Dispatch-Vertrag v1](../../backend/dispatch-contract-v1.md)
- [Hardware- & Software-Grenzen v1](../../foundations/hardware-software-boundaries-v1.md) · [Kern-Zertifizierungsstandard](../../standards/core-certification-standard.md)
