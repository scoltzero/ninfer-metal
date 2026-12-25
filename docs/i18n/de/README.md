<p align="center"><img src="../../assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>Eine reine Metal 4 / NAX-Inferenz-Engine für die Apple M5-Serie — maßgeschneidert für jede Modellarchitektur.</strong>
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

[English](../../../README.md) | [简体中文](../zh-CN/README.md) | [繁體中文](../zh-TW/README.md) | [日本語](../ja/README.md) | [한국어](../ko/README.md) | [Español](../es/README.md) | [Français](../fr/README.md) | **Deutsch**

</div>

---

**`ninfer-metal`** (Kern-Codename **`miv`**) ist eine lokale LLM-Inferenz-Engine ohne Python und ohne MLX, geschrieben in reinem C++20, Objective-C++ und **Metal 4 / NAX** **ausschließlich für Apple10 (`MTLGPUFamilyApple10+`, Apple M5-Serie und neuer)** unter `macOS 27+`. M4 und ältere Macs (Apple9 und älter) werden **nur als Remote-Clients** unterstützt (über den External-Modus von `MIV.app` oder HTTP-Client-Skripte); die Inferenz-Engine bricht auf älteren GPUs beim Start sofort mit einer klaren Fehlermeldung ab. Anstatt unterschiedliche Modelle durch einen einzigen generischen Kernel-Pfad zu zwingen, kombiniert `miv` die eigene **`MIVFP4e`**-Gewichtskodierung mit architektur- und geometriespezifischen Metal-4-Mikrokerneln, um Apple Silicon bis nahe an seine physischen Bandbreiten- und Rechen-Rooflines auszureizen.

- **Abhängigkeitsfreies Bare Metal (`miv/`)**: Native Mach-O-Binaries und vorkompilierte Metal-4-`.metallib`-Shader, die ausschließlich gegen Apple-Systemframeworks gelinkt sind — null Laufzeitabhängigkeiten von Python, MLX, Xcode oder Homebrew.
- **Architektur- & geometriespezifische Mikrokernel**: Physisch isolierte Metal-4-NAX-, Compute-ICB- und Dual-ANE-Kernel (`SIMD QMV`, `0-ULP` Verify, `INT8×INT8 W4A8`, `GDN`, `QSA`, `4-Stream HC`, `PLE`) mit garantiert `0 B` AGX-Register-Spills über alle `.metallib`s hinweg.
- **Eigenes `MIVFP4e`-Format (`encoder/` + `packer/`)**: Hardware-co-designte 5-stufige Offline-Quantisierung (SpinQuant + AWQ + FWHT-64 + GPTQ + Simulated-A8 MACaQ), die Decode, spekulative Verifikation und Prefill aus einer einzigen `1.0×`-Gewichtskopie speist.
- **Eingebettetes Rust SMG-Gateway (`serve/`)**: Produktiver OpenAI- & Anthropic-HTTP/SSE-Server auf Basis des Shepherd Model Gateway (`smg`), mit 9-Harness-Kompatibilität (Claude Code, Codex usw.) und einheitlichem kanonischem L3-Tool-Turn-`PostDecode`-Caching.
- **Ultralanger Kontext & mehrstufiger UMA-Speicher**: Unterstützt `affine4_g128` KV, rollendes Präfix-Caching, bedarfsweises SSD-`mmap`-PLE-Offloading und 2-stufige UMA/NVMe-Kontexterweiterung per `ActKV-Lite + KVMem + Dynamic YaRN` bis zu `1M` Tokens.
- **Eigenständige macOS-Desktop-App (`miv-app/`)**: Native SwiftUI-App **`MIV.app`** mit integriertem `ninfer-metal-serve`, Offline-Web-UI, Ein-Klick-`MIVFP4e`-Quantisierungsstudio, `256K/512K/1M`-KV-Presets und Client-Harness-Konfigurationsgeneratoren.

| Verzeichnis | Lieferobjekt | Zuständigkeit |
|---|---|---|
| [`miv/`](../../../miv/) | **MIV Core** | Reine C++20 / ObjC++ / Metal-4-NAX- & Dual-ANE-Laufzeit (`libomlx_m5_core_runtime.a`), `.metallib`-Mikrokernel, `mseries_backendd`, `m5rt_runner` |
| [`serve/`](../../../serve/) | **Eigenständiger Server** | `ninfer-metal-serve` mit eingebettetem Rust-`smg`-Gateway, 9-Harness-Kompatibilität, L3-Tool-Turn-Cache, `/metrics` und `start_ninfer_serve.sh` *(legacy `cpp-httplib` unverlinkt in `serve/legacy/` archiviert)* |
| [`encoder/`](../../../encoder/) | **MIVFP4 / MIVFP4e / MIVT2.5e Encoder** | 5-stufiger Offline-Quantisierer & `MXFP4`/`NVFP4`-Transcoder (`m5_mivfp4_quantize.py`) + lokaler Trellis-Encoder für `DeepSeek-V4.1-Flash-1214` (`m5_mivt_quantize.py`) |
| [`packer/`](../../../packer/) | **Artifact Packer & Detektor** | `< 5 ms` Zweischicht-Kompatibilitätsdetektor (`inspect-source`) & Single-Copy-`.miv`-v2/v2.1-NAX-Pre-Tiler (`m5_artifact.py`) |
| [`miv-app/`](../../../miv-app/) | **MIV Desktop-App** | Eigenständige SwiftUI-App **`MIV.app`** für macOS |

---

## Schnellstart

### 1. `MIV.app` starten (Am schnellsten)

```bash
./miv-app/build-app.sh
open dist/MIV.app
```

### 2. Core & Server aus den Quellen bauen (Zero Python / Zero MLX)

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release -DOMLX_M5_BUILD_NAX_METALLIB=ON -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release
```

### 3. Nach `MIVFP4e` quantisieren und Server starten

```bash
# BF16 / FP16 / FP8 nach MIVFP4e quantisieren (--dflash2-dir /path/to/raw-dflash2 --dflash2-quant mivfp4 hinzufügen, um einen Draft zu koppeln)
python3 encoder/m5_mivfp4_quantize.py --source /path/to/bf16-or-fp8 --output-dir /path/to/model-mivfp4e --tier mivfp4e

# Eigenständigen OpenAI / Anthropic Server starten (Standardport 8080, lädt automatisch serve/config/ninfer-metal.toml)
./serve/scripts/start_ninfer_serve.sh /path/to/model-mivfp4e
```

> **Vollständige Einrichtung & Erweiterte Konfiguration**:
> - **[Erste Schritte & Konfiguration](../../getting-started.md)** — Alle Build-Flags, `packer/`-Kompatibilitätsprüfungen & Format-Routing, **`512K / 1M` `Dynamic YaRN + ActKV-Lite + KVMem`-Schalter**, `ninfer-metal.toml`-Referenz, Path B `--providers-dir` und Clean-Mac-Release-Paketierung.
> - **[DFlash2-Companion & SpinQuant-$R_1$-Kopplungsregel](../../getting-started.md#24-dflash2-companion-quantization--spinquant-r_1-pairing-rule)** — Exakter $R_1$-Kopplungs-Workflow für BF16/Q8/MIVFP4-Drafts, SHA-256-Verifikation, Heretic-Kompatibilität und Hinweise zu Qwen4 DFlash2.

---

## Unterstützte Modelle

`ninfer-metal` konzentriert seine tiefste Silizium-Optimierung auf fünf Flaggschiff-Modelle in unseren eigenen **`MIVFP4e`**- / **`MIVT2.5e`**-Formaten (`4.5–4.7 bpw` Single-Copy gemischtes Gauss-FP4 + gezielter Q8-Schutz + `FWHT-64` + NAX-Pre-Tiling für `27B–180B`-Modelle sowie gemischte `~2.55 bpw` 2.5/3-Bit-Trellis-Quantisierung für `763B` auf 256 GiB M5 Ultra).

| Modell | Architektur & Geometrie | Empfohlenes Format | Modellbezug | Hinweise & Empfohlene Parallelität |
|---|---|---|---|---|
| **Qwen3.8-27B** | 3:1 GDN + GQA Dense (`27B`, 64L = 48 GDN + 16 GQA, `H=5120`) | **`MIVFP4e`**<br>*(optional `DFlash2-MIVFP4` oder eingebettetes `MTP`)* | • **Offizieller HF-Mirror**: [`scoltzero/Qwen3.8-27B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e) *(+ [`DFlash2-MIVFP4`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4))*<br>• **Lokales Encoding**: Ein-Klick-Quantisierung aus [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) via `encoder/` (+ Draft aus [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)) | **Empfohlene Parallelität: `B = 1–4`** *(256 GiB M5 Ultra; `B = 1–2` auf 96 GiB)*. `15.24 GiB`-Artefakt inkl. verlustfreiem VLM-Vision-Tower (`0 B` Overhead im Textmodus); verifiziert für `512K / 1M` `Dynamic YaRN` + `ActKV-Lite` / `KVMem`. Pre-Encoder-Quellen: Basis [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) & DFlash2 BF16 [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2). |
| **Muse-Glimmer-1.5-30B** | 3:1 SWA-2048 + Global NoPE Dense (`30.5B`, 52L = 39 SWA + 13 Global, `H=6656, hd=128, GQA=16`, Sandwich CenteredRMSNorm, ATEM) | **`MIVFP4e`**<br>*(empfohlen `DFlash2-MIVFP4`, natives `block_size=16`)* | • **Offizieller HF-Mirror**: [`scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e`](https://huggingface.co/scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e) *(+ [`DFlash2-MIVFP4`](https://huggingface.co/scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-MIVFP4))*<br>• **Lokales Encoding**: Quantisierung aus [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) via `encoder/` (+ offizieller Draft [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)) | **Empfohlene Parallelität: `B = 1–4` (bis `B = 8`)** *(256 GiB M5 Ultra; `B = 1–2` auf 96 GiB)*. `18.99 GiB`-Artefakt (`4.75 bpw` inkl. verlustfreiem VLM-Tower / `4.56 bpw` Text-Trunk, `30.47 dB` SQNR; nur Text `15.40 GiB`); nativer `1M`-Kontext (`Passkey 32K–128K 9/9`, `256K 3/3`), offizielles Hybrid-KV (`39L SWA BF16 + 13L Global Affine4_g128`), natives `b=16` Tree16 + `M=16` `B=4 × 4-node` Mikro-Tree (`Prefill 32K 2,501 tok/s`, `W3 459.9 ms p50`, `Conc B=4 8K 267.5–319.3 agg tok/s`). Nutzt `reasoning_effort` (`low`/`medium`/`high`/`xhigh`, Standard `xhigh`) — kein Anthropic `thinking={"type":"disabled"}` senden. |
| **Qwen3.8-Flash-Next** | GDN + QSA + 4-Stream HC + N-gram PLE MoE (`180B-A6.04B`, 48L = 36 GDN + 12 QSA, `512×10`, `H=2560, R=320`) | **`MIVFP4e` (`P3v2` 3-Datei-Layout)**<br>*(empfohlen `incoai` `DFlash2-Q8` / `MIVFP4`, oder Companion `mtp.miv`)* | • **Offizieller HF-Mirror**: *Noch nicht veröffentlicht (folgt in Kürze)*<br>• **Lokales Encoding (`P3v2`)**: Kompilieren von BF16 → entkoppeltem 3-Datei-**`P3v2`** (`model.miv` `66.85 GiB` + `mtp.miv` `1.38 GiB` + `engram.miv` `q6` `41.72 GiB`) via `encoder/m5_mivfp4_quantize.py` (`--tier mivfp4e --closed-loop --expert-closed-loop --target-bpw 4.5066 --hc-snr-fallback-db 18.5 --mtp-output-mode separate --ple-output-mode separate --ple-layout row_interleaved --ple-format q6 --resume`)<br>• **Eigenständiger `q6`/`q4` Engram-Export**: Exportiert zeilenverschränktes `q6` (`41.72 GiB`) oder kompaktes `q4` (`29.80 GiB`) `engram*.miv` direkt aus BF16 ohne Neukodierung des 180B-Trunks via `--engram-only --ple-layout row_interleaved --ple-format {q6\|q4} --engram-output <path>` | **Empfohlene Parallelität: `B = 1–2`** *(256 GiB M5 Ultra; `B = 2` besitzt dediziertes `MAX_ROWS=8` Verify & 2-Slot-Packed-PLE-Staging)*. Entkoppeltes zeilenverschränktes `q6` (`41.72 GiB`) oder `q4` (`29.80 GiB`) PLE (`--engram-artifact` / `MIV.app`-Auswahl) unterstützt verlustfreies SSD-`mmap`-Offloading (`--ple-residency mmap` oder `MIV.app` **SSD Offload**, spart `41.8 / 29.9 GiB` UMA bei `0 B` GPU-PLE); `DFlash2` überspringt automatisch Companion `mtp.miv` (`-15.72 GiB` Disk/UMA-Entkopplung). |
| **Qwen4-35B-A3B** | GDN + QSA + 4-Stream HC + N-gram PLE MoE (`35B-A3B`, 40L = 30 GDN + 10 QSA, `256×8`, `H=2048, R=256`) | **`MIVFP4e` (3-Datei-Layout)**<br>*(workload-spezifisch: `Q8-v2` für `B=1` Thinking, `Q8-v1` für Code / No-Think / `T=0` / `B≥2`; oder `mtp.miv`)* | • **Offizielle HF-Mirrors** *(empfohlen: **`Q8 v1 / v2`** laden)*:<br>  - Basis: [`scoltzero/Qwen4-35B-A3B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e)<br>  - Draft **`v1 Q8`** (`incoai`-Basis): [`DFlash2-Q8-v1`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1) · BF16: [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)<br>  - Draft **`v2 Q8`** (`ThinkDistill`): [`DFlash2-Q8-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2) · BF16: [`DFlash2-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2)<br>  - Upstream von `incoai`: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)<br>• **Lokales Encoding**: aus [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) via `encoder/` (`q6`/`q4` Engram via `--engram-only --ple-layout row_interleaved --ple-format {q6\|q4}`) | **Empfohlene Parallelität: `B = 1–4` (bis `B = 8`)** *(256 GiB M5 Ultra)*. Stage 6D dynamic KV slab (`41.1–47.2 GiB` / `B=4 52.04 GiB`); `--ple-residency mmap` spart `16.8 / 12.0 GiB` UMA. **`v1 / v2` Wahl**: **`v2`** für Thinking (`W2_SEEDED AL +4.4%`); **`v1`** für Code / No-Think / `T=0` / `B≥2` (`W1 AL +4.8%`, `W4 AL +37.3%`, `Conc B=4 +4.7%`); `W3` gleichauf. |
| **Qwen4-35B-A3B**<br>*(heretic-mlx Trial 33 · Unzensiert)* | GDN + QSA + 4-Stream HC + N-gram PLE MoE (`35B-A3B`, 40L = 30 GDN + 10 QSA, `256×8`, `H=2048, R=256`) · `heretic-mlx` ARA (`L19–28`, Ablehnungen `85→7/100`, KL `0.0526`) | **`MIVFP4e` (3-Datei-Layout)**<br>*(gleiche `DFlash2-Q8-v1 / v2` oder `mtp.miv`)* | • **Offizieller HF-Mirror**: [`scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33) *(3 Dateien `model.miv` + `mtp.miv` + `engram.miv` `q6` / `engram_q4.miv` `q4` + `reproduce/` ARA-Deltas)*<br>• **Kompatible Drafts**: [`DFlash2-Q8-v1`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1) / [`DFlash2-Q8-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2) *(gemeinsame SpinQuant-$R_1$-Basis)*<br>• **Export-Tool**: [`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx) *(ARA-In-Place-Export aus `Qwen4-35B-A3B-MIVFP4e`)* | **Empfohlene Parallelität: `B = 1–4` (bis `B = 8`)** *(256 GiB M5 Ultra)*. Entzensierte (`heretic-mlx` ARA `selected_trial=33`, `Refusals 85/100 → 7/100`, `KL = 0.0526`) Variante von `Qwen4-35B-A3B-MIVFP4e` mit vollständigem 3-Datei-Layout (`4.71 bpw`, `q6`/`q4` Engram + SSD-`mmap`-Offload), verlustfreiem VLM-Turm und `DFlash2-Q8 v1/v2`-Kompatibilität. |
| **DeepSeek-V4.1-Flash-1214** | MLA/CSA2 + 4-Stream Sinkhorn HC + 16M-Vokabular-Engram-MoE (`763B`, 40L, `384×6 + 1 shared`, `H=5120, win=128, topk=512`, nativer `1M`-Kontext, integriertes 3L-`DSpark`-MTP) | **`MIVT2.5e` (3-Datei-Layout, 256-GiB-Stufe)**<br>*(integriertes 3L-`DSpark`-MTP `mtp.miv` + SSD-Offload `engram.miv` `fp8`/`q6`)* | • **Offizieller HF-Mirror**: *Nur lokales Encoding (kein vorquantisierter HF-Mirror — lokal über `encoder/` oder `MIV.app` Quantization Studio kompilieren)*<br>• **Lokales Encoding (`MIVT2.5e`)**: Offizielles [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) via `encoder/m5_mivt_quantize.py --source <dir> --output-dir <out> --tier A --engram-format fp8 --resume --metal-dir <encoder-tools>` kodieren *(zuerst `sh encoder/metal/build.sh <encoder-tools>` ausführen; `--engram-format q6` spart ~40 GB SSD)* | **Empfohlene Parallelität: `B = 1–4`** *(256 GiB M5 Ultra mit `iogpu.wired_limit_mb=256000`; `MIVFP4e`-Stufe für 512 GiB)*. Entkoppeltes Tier-A-3-Datei-Layout (`model.miv` `198.94 GB` + `mtp.miv` `5.57 GB` = `204.51 GB` resident + `engram.miv` `202.76 GB` FP8 0-ULP / `~162 GB` Q6 SSD-Offload, `0 B` GPU-Engram); natives `FP4`-CSA2-KV, CED-Prefill (`32K 3,556 / 128K 3,669 / 256K 3,524 tok/s`), `B=1 AR 65–68 / MTP 98–155 tok/s`, gebatchtes `DSpark`-MTP (`B=2 131–146 / B=4 154–173 tok/s`), `Passkey 32K–256K 4/4` & `W3 11/11`. |

<details>
<summary><strong>Weitere unterstützte Modelle</strong> (generalisierte Kernel-Pfade — Qwen3.6 / Qwen3.5 / Qwen3 / Llama 3 / Mistral &amp; Community-oQ4e / MXFP4 / NVFP4)</summary>

<br />

Jedes Modell, das `python3 packer/m5_artifact.py inspect-source --source <dir> --json` besteht, läuft nativ auf `miv/` ohne fest kodierte Modellnamen-Whitelists. Die folgenden Checkpoints nutzen generalisierte Pfade (ohne dediziertes Flaggschiff-Squeezing):

| Modell / Familie | Architektur & Format | Bezug / Unterstützungsmethode | Verifikationshinweise |
|---|---|---|---|
| **[`scoltzero/Qwen3.6-35B-A3B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.6-35B-A3B-MIVFP4e)** | 3:1 GDN + GQA Hybrid-MoE (`256×8`) · `MIVFP4e` (`19.51 GiB`, verlustfreier VLM-Tower) | Offizieller HF-Mirror oder `encoder/` aus [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | M5-Ultra-verifiziert (`1,086` Payload-Objekte, Native MTP `208.9 tok/s`); KVMem/YaRN nicht separat durchgemessen |
| **[`OsaurusAI/Qwen3.6-35B-A3B-mxfp4`](https://huggingface.co/OsaurusAI/Qwen3.6-35B-A3B-mxfp4)** · **[`Jundot/Qwen3.6-35B-A3B-oQ4e-mtp`](https://huggingface.co/Jundot/Qwen3.6-35B-A3B-oQ4e-mtp)** | 3:1 GDN + GQA Hybrid-MoE (`256×8`) · `MXFP4` / `oQ4e` | `packer/m5_artifact.py convert --nax-pretile` | M5-Ultra-verifiziert (`216.4 tok/s` B=1, `846.3 tok/s` B=8 AR auf MXFP4) |
| **[`Qwen/Qwen3.6-27B`](https://huggingface.co/Qwen/Qwen3.6-27B)** | 3:1 GDN + GQA Dense (`27B`) · `BF16` → `MIVFP4e` | `encoder/` oder `packer/` | Historische B0–B3 Dense-Hybrid-Verifikation |
| **[`mlx-community/Qwen3.5-0.8B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-0.8B-MLX-4bit)** · **[`Qwen3.5-4B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit)** | 3:1 GDN + GQA Dense · `oQ` 4-bit affin (`g64`) | `packer/m5_artifact.py convert --nax-pretile` | *Historische Verifikation (vor Apple10+-Beschränkung):* `0.8B` auf 16 GiB M4 verifiziert (`524K` `4.0×` Dynamic YaRN + `kvmem_actkv`, `78.8×` Pool-Entkopplung, `48.9×` NVMe-TTFT, `3/3` NIAH). Aktuelle Engine setzt Apple10 (M5+) voraus |
| **Qwen3 / Qwen2.5, Llama 3 / 3.1 / 3.2 / 3.3, Mistral / Mixtral** | Universelles Pure-Attention GQA + SwiGLU (Dense & MoE `2..256` Experten, `head_dim` `64/128/256`) | `encoder/` (`BF16/FP16/FP8 → MIVFP4e`) oder `packer/` (`oQ3–q8`, `MXFP4`, `BF16/FP16`) | Generalisiertes Path-A-Substrat (`PureFullAttentionAdapter` GPU-verifiziert) |
| **Community-`oQ4e` / `MXFP4` / `NVFP4` der Flaggschiff-Modelle** | z. B. `Jundot/Qwen3.8-27B-oQ4e-mtp`, `mlx-community/Qwen3.8-27B-mxfp4`, `RedHatAI/Qwen3.8-27B-MXFP4`, `nvidia/Qwen3.8-27B-NVFP4` | `oQ`: direktes `packer/ convert` (`[oq_requant_forbidden]`); `MXFP4/NVFP4`: schnelles verlustfreies/hochgenaues `packer/ transcode-mivfp4` | Alle auf M5 Ultra bei `1K–256K` Prefill, `B=1/4` `0-ULP` AR/MTP/DFlash2 verifiziert |

</details>

---

## Leistung auf einen Blick

> **Interaktiver Benchmark-Explorer**: Öffnen Sie das eigenständige, abhängigkeitsfreie **[Interaktive Benchmark-Dashboard](../../benchmarks/dashboard.html)** (EN / 中文 + Hell- / Dunkelmodus, oder [Online-Vorschau via HTMLPreview](https://htmlpreview.github.io/?https://github.com/scoltzero/ninfer-metal/blob/main/docs/benchmarks/dashboard.html)) — gefüllt mit verifizierten **Apple M5 Ultra (80-GPU · 256 GiB)** Originalgewichts-Ergebnissen über **3 Engines × 3 Modelle × 4 Workloads** *(wobei die historischen 6-Säulen-Messergebnisse von `v0.1.0` in der Archivansicht des Dashboards erhalten bleiben)*.

### 1. Drei-Engine-Vergleichsprotokoll

Jedes Flaggschiff-Modell wird sauber auf demselben physischen **Apple M5 Ultra (80-GPU / 256 GiB)** über **drei Engines in der jeweils neuesten Version** gemessen:
1. **`oMLX` (`oQ4e`)** — Aktuelles [`jundot/omlx`](https://github.com/jundot/omlx) mit `oQ4e`.
2. **`Splash` (`MLX` · `GGUF` Prefill `+8%` geschätzt)** — Aktuelles [`incoai/splash`](https://github.com/incoai/splash) auf MLX-Gewichten (`MXFP4` für `27B`, `oQ4e` für `Flash-Next`, **`MLX 4-bit affine g64` `mlx-community/Qwen4-35B-A3B-4bit` mit verlustfreiem `INT8KV` auf Splash 1.8.2 für `Qwen4-35B-A3B`**), inkl. `+8%`-GGUF-Hinweis für Splash 1.7.7.
3. **`ninfer-metal (miv)` (`MIVFP4e`)** — Aktueller `main`-Stand mit eingebettetem SMG-Rust-Gateway und dem jeweiligen Standard-Spekulations-Backend (`DFlash2` / `MTP`).

### 2. Hauptvergleichsmatrix *(Apple M5 Ultra verifiziert · Originalgewichte)*

| Modell | Engine & Format | Prefill `4K / 32K / 70K / 256K` (tok/s) | Coding & Mathe (tok/s) | Thinking Chain `temp=0.6` (`<think>` / Antwort tok/s) | Claude Code Tool-Call + Thinking (Turn-TTFT · L2/L3-Hit · Laufzeit) | `temp=0` No-Think-Basislinie (AR / Spec tok/s) | Spitzen-UMA & Empf. Parallel-Decode |
|---|---|---|---|---|---|---|---|
| **Qwen3.8-27B** *(512K verifiziert · 1M YaRN)* | `oMLX (oQ4e)` | `2,606 / 2,373 / 1,952 / 1,042` | `169.1` | `97.2 / 120.8` *(101.8 ges. · 202.9ms Lücke)* | `695.8ms · 90.9% · 40.2s (11/11)` | `43.2 / 123.3` | `86.58 GiB · 55.5 (37.2/s)` |
| | `Splash (MXFP4 + DF2)` | `2,145 / 1,967 / 1,702 / 1,006` | `238.8` | `145.2 / `**`194.8`** *(160.1 ges. · 48.8ms Lücke)* | `560.5ms · 90.9% · 38.9s (11/11)` | `— / 291.4†` | `98.23 GiB · 56.8 (73.0/s)` |
| | **`miv (MIVFP4e + DF2)`** | **`2,868 / 2,907 / 2,839 / 2,600`** *(512K: 2,575)* | **`255.6`** | **`156.7`** / `192.9` (**`171.0` ges.** · **`42.6ms` Lücke**) | **`462.8ms` · 90.9% · `38.5s` (11/11)** | **`60.0`** / `202.3†` | **`66.31 GiB` · `292.5` (`78.8/s`)** |
| **Qwen3.8-Flash-Next** | `oMLX (oQ4e)` | `5,861 / `**`6,360`**` / `**`6,209`**` / 5,668` | `165.8` | `137.1 / 151.9` *(144.0 ges. · 349.9ms Lücke)* | `356.4ms · 90.9% · 26.9s (11/11)` | `105.4 / 150.6` | `141.97 GiB · 79.4 (32.8/s)` |
| | `Splash (oQ4e + DF2)` | `5,417 / 4,794 / 4,567 / 4,222` | **`252.8`** | `150.1 / 182.3` *(161.7 ges. · **`36.3ms`** Lücke)* | **`261.4ms` · 90.9%** · `26.5s (11/11)` | `— / `**`181.9`** | **`135.85 GiB`** · `112.9 (69.3/s)` |
| | **`miv (MIVFP4e + DF2)`** | **`6,102`**` / 6,236 / 6,068 / `**`5,740`** | `245.5` | **`160.6 / 192.4` (`171.2` ges.** · `38.2ms` Lücke) | `277.9ms · 90.9% · `**`22.3s`**` (11/11)` | **`125.7`** / `174.6` | `141.63 GiB · `**`272.2` (`70.7/s`)** |
| **Qwen4-35B-A3B** | `oMLX (oQ4e)` | `10,871 / 11,250 / 10,886 / 9,624` | `231.1` | `202.1 / 207.1` *(204.0 ges. · 361.3ms Lücke)* | `214.4ms · 90.9% · 19.8s (10/11)` | `181.8 / 222.3` | `69.97 GiB · 92.6 (41.9/s)` |
| | `Splash 1.8.2 (af4g64 + DF2, INT8KV)` | `10,261 / 9,506 / — / 8,142` | `403.9` | `298.3 / 299.0` *(294.2 ges. · 22.0ms Gap)* | `161.7ms · 90.9% · 19.0s (8/11)` | `— / 356.2` | `49.96 GiB · 218.0 (128.9/s)` |
| | **`miv (MIVFP4e + DF2-Q8 v1/v2)`** | **`12,251 / 11,527 / 10,903 / 10,151`** | **`418.4` (`v1`)** | **`289.5 / 292.7` (`291.8` ges. · `14.8ms` Gap, `v2`)** | **`169.6ms` · `90.9%` · `11.4s` (`11/11`, `v2`)** | **`204.4 / 587.5` (`v1`)** | **`52.04 GiB` · `572.6` (`149.5/s`, `v1`)** |

> `†` **Bimodal-Hinweis zu W4 Open-Ended Continuation (`Qwen3.8-27B`)**: Bei zufälligen `uuid4`-Präfixen in `bench_3way_showcase.py` verzweigt sich der 4-Sample-W4-Prompt zwischen wortwörtlicher Kopie (`~374–409 tok/s`) und freier Neugenerierung (`~180–215 tok/s`) (`miv` Stage 9 WI9.6 landete bei 1 Kopie / 3 Neu = `202.3 tok/s`, vs. Splash 2 Kopien / 2 Neu = `291.4 tok/s`). Unter kontrollierten, nicht verzweigenden `W4_SPLIT`-Prompts erreicht das originale `Qwen3.8-27B` unter `miv` **`215.7 tok/s`** bei 16K Neu (übertrifft Splash `215.1`), **`233.7 tok/s`** bei 4K Neu und **`351.4–385.3 tok/s`** beim Kopieren (`Qwen3.8-27B` Cold-Prefill nutzt `W4A8 + Sage2 + MInference` und erreicht `2,575 tok/s` bei 512K; `Qwen4-35B-A3B` Stage 9C läuft verlustfrei mit `ExactNax + u4_nax4sg` + `qwen4_up_mix_a8` + `DFlash2-Q8 v1/v2` und auto-residentem PLE).

> **Hinweis zu Spitzen-UMA & PLE-Residenz (`Qwen3.8-Flash-Next` & `Qwen4-35B-A3B`)**: Alle drei Engines (`miv`, `oMLX`, `Splash`) wurden im **vollständigen PLE/Engram-`resident`-Modus** (ohne SSD-Offload) mit identischem XNU-`proc_pid_rusage`-Prozessbaum-Sampling (`ri_phys_footprint`) gemessen:
> - **Dynamischer KV-Slab (`Qwen4-35B-A3B`) vs. Vorab-Allokation (`Flash-Next`)**: Bei `Qwen4-35B-A3B` hält Stage 6D die residente Single-Stream-UMA bei **`41.1–47.2 GiB`** und die `B=4`-Spitze bei **`52.04 GiB`** (niedriger als `oMLX` `69.97 GiB` und `Splash 1.8.2 INT8KV` `49.96 GiB` (`ex 56.38 GiB`)). Bei `Qwen3.8-Flash-Next` allokiert `miv` seinen festen Pool vorab (`122.43` vs. `101.87 / 102.87 GiB` bei `≤512`), während der Zuwachs bis `256K` bei nur `+12.6 GiB` liegt (gegenüber `+39.1 GiB` bei `oMLX`).
> - **Optionales SSD-PLE-Offloading & `P3v2`-`q6`-Hinweis**: Der `miv`-Wert von `141.63 GiB` für `Qwen3.8-Flash-Next` stammt von Stage 5c `MIVFP4e-P3` (`29.80 GiB` `q4`-residentes PLE); das aktuelle 3-Datei-`P3v2`-Standard-`q6`-Engram (`41.72 GiB`) fügt im residenten Modus `~12 GiB` hinzu, während `--ple-residency mmap` (**SSD Offload**) die GPU-PLE-Residenz auf `0 B` senkt und die Spitzen-UMA bei nahezu null Warm-Decode-Verlust um `~29.9 / 41.8 GiB` bei `Flash-Next` (`~91.8 GiB` Spitze im `mmap`-Stichprobentest) bzw. `~12.0 / 16.8 GiB` bei `Qwen4-35B-A3B` reduziert.

### 3. `Qwen4-35B-A3B`: Verlustfreies `miv` Stage 9C vs. `Splash 1.8.2` (Verlustfreies KV & Verlustbehafteter Full-Speed-Modus)

> **Workload-spezifisch nach seeded AL (100% verlustfrei `Passkey 9/9`)**: **Thinking ON (`B=1`) → `v2` (`ThinkDistill-Q8`)**, **Thinking OFF (`W1/W4`) & `B≥2` → `v1` (`incoai-Q8`)**. Hinweis: Identischer `2× Cold T=0` SHA-256 gilt **innerhalb desselben Drafts**; zwischen Drafts können BF16-Tie-Breaks divergieren.

| Dimension | MIV · `v1` (`incoai-Q8`) | MIV · `v2` (`ThinkDistill-Q8`) | Splash 1.8.2 Verlustfreies KV<br>(`af4g64 + INT8KV`) | Splash 1.8.2 Full-Speed<br>(`nvfp4 + ResPLE + A8`, verlustbehaftet) | Fazit |
| --- | --- | --- | --- | --- | --- |
| Präzision / Passkey | `Passkey 9/9` (`KL==0`; gleicher Draft `2×T=0` gleich) | `Passkey 9/9` (`KL==0`; gleicher Draft `2×T=0` gleich) | `Passkey 9/9` | `Passkey 8/9` | 100% verlustfrei; Cross-Draft-SHA kann abweichen |
| **`W1_SEEDED AL` (Primär)** | **`4.5823` (`+4.8%`, empf.)** | `4.3718` | `—` | `—` | **`v1` gewinnt (`+4.8% AL`)** |
| `W1` Code & Mathe (tok/s) | `418.4` (ABAB) / `441.3` (seeded) | `428.4` (`med 442.5`) | `403.9` (`767.3ms`) | `427.0` (`679.9ms`) | Beide > Splash verlustfrei; AL wählt `v1` |
| **`W2_SEEDED AL` (Primär)** | `2.9008` | **`3.0274` (`+4.4%`, empf.)** | `—` | `—` | **`v2` gewinnt (`+4.4% AL`)** |
| `W2` Thinking / `w2_extra` | `ovr 297.4 / ex 281.7` | `ovr 285.7–297.9 / ex 290.9 (th 288.3)` | `th 298.3 / ex 288.1` | `th 288.9 / ex 325.6` | `v2` gleichauf mit Splash verlustfrei |
| `W3` Claude Code Tools | `11.30 s` (`11/11`) | `11.35 s` (`11/11`, `p50 169.6ms`) | `19.0 s` (`8/11`) | `15.8 s` (`10/11`) | Gleichauf; `1.39×–1.67×` schneller, einziges `11/11` |
| **`W4 (T=0) AL` (Primär)** | **`6.1021` (`+37.3%`, empf.)** | `4.4435` | `—` | `—` | **`v1` gewinnt (3 Runden `+37.3%`)** |
| `W4` `T=0` Deterministisch | **`587.5 tok/s`** (3-Rnd-Med.) | `466.6 tok/s` (3-Rnd-Med.) | `356.2` (`16K 792`) | `307.4` (`16K 754`) | `v1` führt `+65% ~ +91%` vs Splash |
| **`Conc B=4` Gesamt & AL** | **`572.6 tok/s` (`AL 2.6357`, `+4.7%`, empf.)** | `547.2 tok/s` (`AL 2.5436`) | `218.0*` (`e2e 186.8`) | `249.3*` (`e2e 213.5`) | **`v1` gewinnt (`+4.7%`); `2.30×–2.63×` vs Splash** |
| `Prefill 4K / 64K / 256K` | `12,251 / 11,105 / 10,151` | `12,251 / 11,105 / 10,151` | `10,261 / 9,124 / 8,142` | `11,804 / 10,127 / 8,910` | Führend, einziges `>10K` bei `256K` |
| Resident / Peak `UMA` | `41.1–47.2 / B=4 52.04 GiB` | `41.1–47.2 / B=4 52.04 GiB` | `49.96 GiB` (`ex 56.38`) | `51.05 GiB` (`ex 55.88`) | Sparsamer Single-Stream (`-3~-9 GiB`) |

![3-Way Cold Prefill Context Ladder](../../assets/charts/3way-prefill-ladder.svg)

![3-Way Real-World Decode Workloads](../../assets/charts/3way-harness-decode.svg)

![Claude Code Multi-Turn TTFT & Recommended Concurrency Pure Decode](../../assets/charts/3way-claudecode-concurrency.svg)

### 4. Standardisierte Messdimensionen

- **Prefill-Kontextleiter**: `≤512`, `4K`, `16K`, `32K`, `64K`, **`70K`** *(Post-64K-Grenzsonde)*, `128K`, `256K` *(sowie `512K / 1M` für `Qwen3.8-27B`, dessen Basiskonfiguration 1M beträgt)* — Messung von `TTFT (ms)`, `Prefill (tok/s)` und `Peak UMA (GiB)`.
- **4 direkte Workloads (Claude Code Harness)**: (W1) Coding & mathematische Formeln, (W2) Lange Denkkette (`Thinking ON, temp=0.6`), (W3) Claude Code Multi-Turn Tool-Calling + Thinking (`tool_call`/`tool_result`/`cache_control`) und (W4) Deterministische Basislinie (`Thinking OFF, temp=0.0`, AR & Spec).
- **Kennzahlen auf einen Blick**: Kalte & Multi-Turn-**TTFT** (Turn-Abstand), **L2/L3-Präfix-Trefferrate**, **`<think>` vs. Antwort `tok/s`**, **`max_gap_ms`**, **Spitzen-UMA (`GiB`)**, **Sitzungs-Wandzeit**, **reines Decode bei empfohlener Parallelität** (entkoppelt vom Prefill) und **Qualitäts-Gates** (Passkey / Tool-JSON).
- **Historische `v0.1.0`- & Tiefenberichte**: [`docs/benchmarks/dashboard.html`](../../benchmarks/dashboard.html) · [`kv_accel_512k_1m_benchmarks.md`](../../benchmarks/kv_accel_512k_1m_benchmarks.md) · [`m5ultra_phase3_1_256k_acceptance.md`](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md).

---

## Mikrokernel-Architektur

`ninfer-metal` organisiert Runtime und Shader **nach Rechenarchitektur und Siliziumgeometrie — nicht nach Marketing-Modellfamiliennamen**. Modelle innerhalb derselben Namensfamilie können sich im Rechengraphen grundlegend unterscheiden (z. B. ist `Qwen3.6-35B` `GDN + GQA + 256×8 MoE`, während `Qwen4-35B-A3B` spärliche `QSA`-Attention, `4-Stream Hyper-Connections` und `N-gram PLE` einführt), und selbst Modelle mit identischem Graphen benötigen physisch isolierte Metal-Kernel, sobald Hidden-Dimension, HC-Rang oder Expertengeometrie die Apple10-GPU-CU-Wave-Auslastung verändern (z. B. `Qwen3.8-Flash-Next` mit `H=2560, R=320, 512×10` vs. `Qwen4-35B-A3B` mit `H=2048, R=256, 256×8`).

### 1. Zuordnung von Rechenarchitektur zu Code & Kerneln

| Architekturschicht | Repräsentative Modelle | Zentrale `miv/src/`-Host-Dateien | Zentrale `miv/kernels/`-Shader | Zentrale Hardware-Spezialisierung |
|---|---|---|---|---|
| **Gemeinsames Metal-4-Substrat** | Alle unterstützten Modelle | `metal.mm`, `qwen_forward.cpp`, `qwen_program.cpp`, `qmv.cpp`, `w4a8_nax.h`, `actkv_manager.cpp`, `nvme_kv_tier.cpp`, `ane/` | `row_exact.metal`, `qmv_t1.metal`, `w4a8_nax.metal`, `mxfp4_nax.metal`, `affine_nax.metal`, `bf16_nax.metal`, `ane_pack_unpack.metal`, `cache_blend.metal`, `lora.metal` | `< 2 GiB` Compute ICB, Tri-State QMV/W4A16/W4A8 (`1.0×`-Gewichtskopie), `<= 16 KiB` / `<= 10 KiB` SRAM & `0 B` Spill, Dual-ANE 2.0, `ActKV-Lite / KVMem / Dynamic YaRN` |
| **Arch-1: Reines GQA + SwiGLU** *(Dense & MoE)* | Qwen2.5/3, Llama 3.x, Mistral / Mixtral | `attention.cpp`, `attention_sage2.h`, `mlp.cpp`, `moe.cpp`, `model_config.cpp` | `attention_{nax_prefill,sage2,minference,affine4,split_kv}.metal`, `mlp.metal`, `moe.metal`, `w4a8_moe_nax.metal` | `head_dim` 64/128/256, `WN=4 FP16-PV Sage2` + `MInference`, `2-SG affine4_g128` Split-KV |
| **Arch-2: 3:1 GDN + GQA Hybrid** *(Dense & `256×8` MoE)* | **Qwen3.8-27B**, Qwen3.6, Qwen3.5 | `gdn.cpp`, `gdn_prefill.h`, `kv_arch_adapter.cpp` (`HybridGdnFullAttnAdapter`) | `gdn_layer.metal`, `gdn_chunk_nax.metal`, `gdn_replay.metal` | `9.0 KiB` `dv16_flex_c64` ohne Tail-Wave über alle M5-SKUs; FP32/FP16-GDN-State (BF16 verboten); `uma_slab`-Snapshots |
| **Arch-2b: 3:1 SWA-2048 + Global NoPE Dense (`H=6656, hd=128, GQA=16`)** | **Muse-Glimmer-1.5-30B** (`30.5B`) | `qwen_forward.cpp`, `dflash_forward.cpp`, `miv_muse_reasoning_parser.rs` | `attention_nax_prefill.metal` (`hd128 wm4`), `attention_affine4.metal` (`hd128`), `attention_split_kv.metal` (`r16_batched_mt4_hd128`), `rmsnorm_projection.metal` (Sandwich CenteredRMSNorm + `FWHT-64`), `target_verify_gpu.metal` (`microtree4`) | Hybrid-KV (`39L SWA BF16 + 13L Global Affine4_g128`), natives `b=16` Tree16 und verlustfreier `M=16` `B=4 × 4-node` Mikro-Tree |
| **Arch-3a: GDN + QSA + 4-Stream HC + PLE (`H=2560, R=320, 512×10`)** | **Qwen3.8-Flash-Next** (`180B-A6.04B`) | `qwen4_forward_ops.h`, `qwen4_index.h`, `qwen4_ple.cpp`, `moe_nax.h` | **`qwen4_hc_projection.metal`** *(dediziert)*, `qwen4_{hc_ple,qsa,moe11}.metal`, `moe_nax.metal` (`down_v2_r4`) | Physisch isolierte `<2560, 320>`-HC-Kernel (`MAX_ROWS=8`, `(p.flags & 2u)` `inj_nax_v2`), 2-Pass-QSA-Indexer mit `a8`-Wiederverwendung, `down_v2_r4` (640-TG), 2-Slot-Parallel-`mmap`-PLE |
| **Arch-3b: GDN + QSA + 4-Stream HC + PLE (`H=2048, R=256, 256×8`)** | **Qwen4-35B-A3B** (`35B-A3B`) | `qwen4_forward_ops.h`, `qwen4_mtp_ops.h`, `qwen4_index.h`, `moe_nax.h` | **`qwen4_hc_projection_h2048.metal`** *(isoliert)*, `moe_nax.metal` (`down_v2_r2_bt`, `M=9..64`), `qwen4_qsa.metal` | Physisch isolierte `_h2048`-80-TG-HC-Kernel, exaktes `(E==256 && h==2048)`-Gate für gebuckettetes `M<=8` vs. `M=9..64` `moe_nax` + `0-ULP`-Inline-Routing-Skalierung + `RowExactPortableV1`-Fallback |
| **Arch-4: MLA / CSA2 + Sinkhorn HC + Engram + MIVT2.5e** | **DeepSeek-V4.1-Flash-1214** (`763B`), DeepSeek V3 / R1 *(MLA-Substrat)* | `deepseek_v41_backend.mm`, `deepseek_v41_mivt.mm`, `deepseek_v41_forward.cpp`, `deepseek_engram.cpp`, `kv_arch_adapter.cpp` (`MlaLatentAdapter`) | `deepseek_v41_{backend,mla_csa2,hc,engram,moe_gate}.metal`, `mivt_{moe_decode,verify_nax,wxa8_nax}.metal`, `mla_attention.metal` | `MIVT SyAv 2.5/3-Bit`-Trellis-NAX, CED-Prefill (`tail=2,541`), `FP4`-CSA2 + `FP8`-Radix-256/2048-Indexer, asynchrones `MTLSharedEvent`-SSD-Engram, gebatchtes 3L-`DSpark`-MTP + `ContextCopy` |
| **Arch-S: Spekulativer Draft (`MTP` / `DFlash2`)** | `z-lab`, `RadixArk`, `incoai` `DFlash2` & Natives `MTP` | `mtp_forward.cpp`, `dflash2*.cpp`, `target_verify_gpu.cpp`, `spec_controller.h` | `mtp_forward.metal`, `dflash2_program.metal`, `dflash_forward.metal`, `target_verify_gpu.metal` | Zero-Readback-GPU-Verify, 8-SG `DFlash2` (`BF16`-Draft-KV, überspringt automatisch eingebettetes MTP), upstream-abgeglichene Qwen4-Taps (`L_i+1` Post-PLE vs. 4-Stream-HC-Mittelwert) |

*(Vollständiges Datei-für-Datei-Inventar aller 57 `.metal`-Shader und `miv/src/`-Module: [`docs/architecture.md`](../../architecture.md).)*

### 2. Versionsevolution (`v0.0.1` → `v0.1.0` → `v0.2.0` → `v0.2.1` → `v0.2.2` → `v0.2.3` → `v0.2.4`)

| Version | Architektonische Entwicklung |
|---|---|
| **`v0.0.1`** | Initialer Bare-Metal-Metal-4/NAX-Kern für **Arch-2 (3:1 GDN + GQA Dense & 256×8 MoE)** mit `MXFP4`/`oQ` QMV, `0-ULP` `W4A16` Verify, `< 2 GiB` Compute ICB, `affine4_g128` Split-KV, `MTP`/`DFlash2` und Provider-SPI-v2-Daemon-Unterstützung. |
| **`v0.1.0`** | Vollständige eigenständige Produktlinie (`MIV.app` + `ninfer-metal-serve`); generalisierte **Arch-1 (Pure GQA Dense/MoE)** & **Arch-4 (MLA-Substrat)**; eigener **`MIVFP4/MIVFP4e`**-5-Stufen-Encoder; `174.9 TF` `W4A8` + `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0; `512K/1M` `ActKV-Lite + KVMem + Dynamic YaRN`; 4-Schicht-`<= 16 KiB` SRAM / `0 B` Spill CI-Audit. |
| **`v0.2.0`** | **Arch-3 (GDN + QSA + 4-Stream HC + N-gram PLE)** mit **strikter physischer Geometrie-Isolation** zwischen **`Arch-3a` (`Qwen3.8-Flash-Next`)** und **`Arch-3b` (`Qwen4-35B-A3B`)** hinzugefügt; duale upstream-abgeglichene `DFlash2`-Taps; paralleles `mmap`-PLE-Staging; eingebettetes Rust **Shepherd Model Gateway (`smg`)** mit 9-Harness-Kompatibilität & kanonischem L3-Tool-Turn-`PostDecode`-Caching. |
| **`v0.2.1`** | **Qwen4-35B-A3B Stage 1–9**: `16-row`-Hybrid-Spekulationsbaum mit isotoner oberer Konkavenhüllen-Priorität, `DraftAhead`-GPU-Tail-Pipeline (`99.83%` Auslastung), `80-TG 62-GPR hc_read _r6` und Stage-6D dynamischem KV-Slab (`41.1–47.2 GiB` Single-Stream-UMA). **Stage 9C** selbst-destilliertes `DFlash2-Q8-v2` + lastabhängiges Dual-Draft-Routing **`--draft-policy {v1,v2,auto}`** (`v2` für `B=1` Thinking, `v1` für Code/No-Think/`T=0`/`B≥2`). **`MIV.app`**: Qwen4-Dreistufen-Draft-Auswahl & Download-Katalog der 3 Flaggschiff-Modelle. |
| **`v0.2.2`** | **Streaming-Slot-Erweiterung & UMA-Headroom-Bremse**: keine kalte `B=4`/`B=8`-TTFT-Barriere, progressive Off-Worker-Slot-Allokation, abgesichertes Stage-6D-D-KV-Slab-Wachstum, `libproc`-Top-3-Diagnose, Idle-Slot-Verkleinerung und `POST /v1/models/{id}/slots`. **`MIV.app`**: Warnung-statt-Abbruch bei fehlenden Startmodellen, 3-stufige Download-Identitätserkennung und **Network Activity (`NET`)**-Menüleistenmonitor. |
| **`v0.2.3`** | **Fokus auf Apple10+-Engine (`M5`-Serie), Qwen4-35B-A3B P4-Prefill & SSD-Offload sowie Multi-SKU-Anpassung**: Fail-Fast-Prüfung für Apple10+ (Apple9/M4-Engine entfernt); P4-Prefill schlägt Splash 1.9.1 über `≤512 → 256K`, `PleRowCache` Q4/Q6 SSD-Offload (`auto`-Standard), Tree16-`mmap`-PLE-Overlap, parallele Lazy-`B=4`-Slots (`659–685 tok/s`), gestufte BF16-`index_scores`, Stage-4–7-KV/Prefix-Optimierungen; Anpassung für `64c Ultra / 40c Max / 20c Pro`; und Release von **`Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`**. |
| **`v0.2.4`** *(aktuelles Release)* | **DeepSeek-V4.1-Flash-1214 (`763B`, lokales `encoder/` `MIVT2.5e`) & Muse-Glimmer-1.5-30B (`30.5B`, `MIVFP4e` + `DFlash2-MIVFP4`)**: isolierte **Arch-4**-MLA/CSA2/Sinkhorn-HC/Engram/DSpark-Kernel & `S0–S6-D`-Squeeze (`204.51 GB` resident + SSD-Engram, CED-Prefill `32K–256K 3.5K–3.7K tok/s`, `PR #6574 MTP 98.14`, gebatchtes `B=2/4`-MTP; nur lokales `encoder/`-Build); **Arch-2b** `hd=128 GQA=16`, offizielles Hybrid-KV (`39L SWA BF16 + 13L Global Affine4_g128`), `M=16` `B=4 × 4-node` Mikro-Tree, SMG-ATEM-`reasoning_effort`-Parser sowie Updates in `MIV.app` (Downloads / Modelle / Quantization Studio). |

### 3. Zwei Mikrokernel-Erweiterungspfade, Autorenregeln & Cross-Agent-Skill

`ninfer-metal` unterstützt zwei strukturierte Wege, Mikrokernel hinzuzufügen oder weiterzuentwickeln:
- **Pfad A — Mainline-Core-Integration (`miv/`, GPL-3.0)**: Integrieren Sie Architekturgraphen, `packer/`/`encoder/`-Regeln und geometrieisolierte `.metal`-Kernel direkt in `libomlx_m5_core_runtime` (und erben automatisch `serve/`, `MIV.app`, KV-Tiering und CI-Audits).
- **Pfad B — Paralleler Sidecar-Mikrokernel (Provider SPI v2, beliebige Lizenz)**: Liefern Sie ein isoliertes Sidecar-Bundle unter `~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/` aus, das per `ninfer-metal-serve --providers-dir` über `AF_UNIX` unter einheitlicher UMA-Arbitrierung neben `miv` gehostet wird.

Alle Kernel-Autorenstandards, Apple10-Siliziumregeln und die End-to-End-Modell-Squeezing-Schleife sind als **plattformunabhängiger Agent Skill** vereint und direkt in **Antigravity, Claude Code, Codex und jedem standardkonformen Agent-Skills-Runner** nutzbar (parallel eingehängt über relative Symlinks unter `.agents/skills/m5-silicon-squeeze`, `.claude/skills/m5-silicon-squeeze` und `.codex/skills/m5-silicon-squeeze`):

- **[Cross-Agent-Squeezing-Skill (`skills/m5-silicon-squeeze`)](../../../skills/m5-silicon-squeeze/SKILL.md)** — Durchgängiger Phase 0 → Stage 5 Bring-up, One-Shot-`MIVFP4e`-Encoding, Mikrokernel-Autorenverträge und Roofline-Squeezing-Workflow.
- **[Microkernel Foundry & Autorenrichtlinien](../../microkernel-foundry.md)** — Pfad-A/B-Regeln, explizites Architektur+Geometrie-Gating, physische Isolation, `// [MODEL:<Name>]`-Kennzeichnung und `RowExactPortableV1`-Fallback.
- **[Apple M5-Serie Optimierungs-Playbook (v3.0)](../../silicon-guides/m5-series-optimization-playbook.md)** — Die einzige maßgebliche Referenz für alle 18 Apple10-Hardware-Gesetze, die 8-SKU-Tuning-Matrix, UMA-Zulassungsmathematik und Real-Silicon-Fehlerbehebung.
- **[Core-Zertifizierungsstandard (v3.0)](../../standards/core-certification-standard.md)** — Verbindliche Gate-1–4-Kriterien, 4-Schicht-`0 B`-Spill-Audit und maschinenlesbares Nachweispaket.

---

## Danksagungen

### Serving, Gateway & Modell-Ökosystem
- **[Shepherd Model Gateway (`smg-project/smg`)](https://github.com/smg-project/smg)** *(ehemals SGLang Model Gateway)* — Hochperformantes Rust-Modell-Routing-Gateway, eingebettet in `serve/` für OpenAI/Anthropic-APIs, Multi-Harness-Kompatibilität und Streaming-Observability.
- **[Qwen-Team (`Qwen3.5 / 3.6 / 3.8 / Qwen4`)](https://github.com/QwenLM/Qwen3)** — Offene hybride Linear-/Sparse-Modellarchitekturen (`GDN`, `QSA`, `4-Stream Hyper-Connections`, `N-gram PLE`) und Basisgewichte für unsere Flaggschiff-M5-Kernel.
- **[Meta (`Muse-Glimmer-1.5-30B` & `-assistant`)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** — Dichte 3:1-SWA-2048-+-Global-NoPE-Architektur, nativer `1M`-Kontext, kanalisiertes ATEM-Reasoning und nativer `block_size=16`-Spekulations-Draft.
- **[DeepSeek (`DeepSeek-V4.1-Flash-1214`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** — Hybride MLA/CSA2-Sparse-Attention, 4-Stream-Sinkhorn-Hyper-Connections, 16M-Vokabular-Engram-Speicher und integrierte 3-Layer-DSpark-MTP-Architektur.
- **[`jundot/omlx`](https://github.com/jundot/omlx)** — Apple-Silicon-Inferenz-Ökosystem und `oQ`-Quantisierungs-Baselines.
- **[`Neroued/ninfer`](https://github.com/Neroued/ninfer)** — Native Referenz-Inferenz-Engine als Inspiration für explizite Speicherverantwortung, deterministisches Scheduling und C++-Textwerkzeuge.
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — Upstream-`common/jinja` (`llama-jinja`) für Python-freies C++-Chat-Template-Rendering in `serve/`.
- **[`p-e-w/heretic`](https://github.com/p-e-w/heretic)** & **[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)** — Trainingsfreies Modellmodifikations-Framework und Apple-Silicon-MLX-Ökosystem.
- **[`incoai/splash`](https://github.com/incoai/splash)** — Community-Inspiration für lokale Inferenz auf Apple Silicon (einschließlich End-of-Reply-L3-Caching und Hyper-Connection-Kernel-Benchmarking).

### Spekulatives Decoding & Draft-Ökosystem
- **[`z-lab/dflash`](https://github.com/z-lab/dflash)** & **[`bstnxbt/dflash-mlx`](https://github.com/bstnxbt/dflash-mlx)** — DFlash / DFlash2 Block-Diffusions-Architektur für spekulatives Decoding und Apple-Silicon-Draft-Ökosystem.
- **[RadixArk / SpecForge](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — `Qwen4-35B-A3B-Dflash2`-Companion-Draft-Gewichte und SGLang PR `#55681` Post-PLE-`L_i+1`-Feature-Tap-Spezifikation.
- **[`incoai`](https://huggingface.co/incoai)** — `Qwen3.8-Flash-Next-DFlash2`- und `Qwen4-35B-A3B-DFlash2`-Companion-Draft-Gewichte (Upstream-Basis für unser Stage-9C-selbst-destilliertes [`DFlash2-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2)) und 4-Stream-HC-Mittelwert-Feature-Capture-Design.
- **Multi-Token Prediction (`MTP`)** & **Positionsgekoppelte Spekulative Verifikation** — Eingebettete Draft-Heads mit Zero-Readback-GPU-Verifikation (`position_coupled_v1`).

### Architektur, Quantisierung & Hardware-Co-Design
- **Hyper-Connections (`HC`)**, **Qwen Sparse Attention (`QSA`)** & **Engram / Per-Layer Embeddings (`PLE`)** — Multi-Stream-Residual-Mixing, spärliche Top-k-Attention-Indexierung und token-indizierte schichtweise Embeddings.
- **[`Gated DeltaNet` (`GDN`)](https://arxiv.org/abs/2412.06464)** & **[`Flash Linear Attention` (`FLA`)](https://github.com/fla-org/flash-linear-attention)** — Blockweise lineare Attention-Prefill-Kernel in WY-Form (`gdn_chunk_nax`) und Single-CB-GPU-UMA-Zustandsfortführung.
- **[`KVQuant`](https://github.com/SqueezeAILab/KVQuant)**, **[`FOSCAR`](https://github.com/FutureMLS-Lab/FOSCAR)** & **[`FlashDecoding`](https://github.com/Dao-AILab/flash-attention)** — Low-Bit-`affine4_g128`-KV-Quantisierung und paralleler Split-KV-Online-Softmax-Decode.
- **`ActKV-Lite` / `KVMem` / `Quest` & `YaRN` (`Dynamic YaRN`)** — LRFU-Verdrängung, 2-stufige UMA ↔ NVMe-Archivierung mit NEON-SDOT-Quest-Recall und NTK-by-parts-RoPE-Erweiterung für `512K / 1M` Kontext.
- **OCP Microscaling (`MXFP4`)**, **NVIDIA `NVFP4`**, **[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)**, **[`QuIP#` / `FWHT`](https://github.com/Cornell-RelaxML/quip-sharp)**, **[`AWQ`](https://github.com/mit-han-lab/llm-awq)**, **[`DuQuant`](https://github.com/Hsu1023/DuQuant)**, **[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** & **`MACaQ`** — Grundlagen für Quantisierung und orthogonale Rotation hinter der `MIVFP4`- / `MIVFP4e`-Pipeline von `encoder/`.
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**, **[`SageAttention2`](https://github.com/thu-ml/SageAttention)**, **[`MInference`](https://github.com/microsoft/MInference)**, **[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** & **[`LoRA`](https://arxiv.org/abs/2106.09685)** — Gekachelte NAX-Prefill-Attention, `INT8` QK + `FP16` PV, Vertical-Slash-Sparsity, selektive RAG-Neuberechnung und Dual-Mode-LoRA (`merge`/`bypass`).
