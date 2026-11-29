<p align="center"><img src="../../assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>Native Metal-4-NAX-, Compute-ICB- &amp; Dual-ANE-LLM-Inferenz-Suite für Apple M5+ (Kern-Codename <code>miv</code>)</strong>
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

[English](../../../README.md) | [简体中文](../zh-CN/README.md) | [繁體中文](../zh-TW/README.md) | [日本語](../ja/README.md) | [한국어](../ko/README.md) | [Español](../es/README.md) | [Français](../fr/README.md) | **Deutsch**

</div>

---

**`ninfer-metal`** ist eine reine C++20- / Objective-C++- / Metal-4-LLM-Inferenz-Suite für Apple Silicon mit Hardware-**Neural Accelerators (NAX)**, **Compute ICB** und **Dual-ANE** (`M5 / M5 Pro / M5 Max / M5 Ultra`, `MTLGPUFamilyApple10+`, `macOS 27+`).

- **Kein Python, keine MLX-Laufzeit (`miv/` + `serve/`)**: Liefert Clean-Mac-Mach-O-Binaries (`ninfer-metal-serve`, `mseries_backendd`, `m5rt_runner` sowie Hardware-Probes) und vorkompilierte Metal-4-`.metallib`-Shader, die ausschließlich gegen Apple-System-Frameworks gelinkt sind — ganz ohne Xcode-, Python- oder Homebrew-Laufzeitabhängigkeiten.
- **Eigenständige macOS-Desktop-App (`miv-app/`, ausgeliefert)**: Native SwiftUI-App **`MIV.app`** mit integriertem `ninfer-metal-serve`, Offline-Webkonsole unter `/`, Modell-Downloader, Quantisierungsstudio für `oQ` und `MIVFP4`/`MIVFP4e`, isolierten Genauigkeits-/Kontext-Benchmarks und 1-Klick-Client-Verbindungsprofilen — sofort eigenständig kompilier- und startbar, ohne oMLX oder Python zu installieren.
- **Eigenständiger OpenAI-Server (`serve/`)**: Ein einzelnes C++20-Binary (`ninfer-metal-serve`), das In-Process-`miv` und parallele Pfad-B-SPI-v2-Microkernel auf einem HTTP/SSE-Port (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`) hostet — inklusive C++-BPE-Tokenizer, Jinja-Chat-Templates, `<think>`-Trennung in `reasoning_content` sowie Qwen-XML/JSON-`<tool_call>`-Parsing.
- **Single-Copy-Tri-State-NAX-Engine & `256K`-Prefill-Stack**: Offline-`.miv`-v2/v2.1-Pre-Tiling speist `M=1..2` koalesziertes `SIMD QMV`, `M=4..16` `0-ULP`-`W4A16`-spekulative Verifikation (`Native MTP` / `DFlash2`) sowie `M>=32` `INT8×INT8`-`W4A8`-NAX-Prefill (`150–167 TF`, `0 B` Spills) + `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0 aus einer einzigen residenten Gewichtskopie (`1.0×`), ergänzt um `affine4_g128`-KV-Cache, `<think>`-bewusste rollierende UMA-Präfix-Wiederverwendung und Dual-Mode-LoRA (`merge`/`bypass`).
- **Direkte `oMLX-extend`-Koexistenz (`omlx-extend/` + `omlx/`)**: Erweitert Upstream-`jundot/omlx` (`v0.8.4`) um **`miv Core Backend`** über einen `AF_UNIX`-Provider-SPI-v2-Sidecar — angepasste `.miv`-Modelle werden automatisch in O(1) geroutet, unangepasste Modelle bleiben unverändert auf Stock MLX, und Sidecar sowie MLX teilen sich UMA unter einem gemeinsamen Speicherbudget.

### Repository-Struktur (6 getrennte Lieferkomponenten)

| Verzeichnis | Komponente | Zuständigkeit |
|---|---|---|
| [`miv/`](../../../miv/) | **MIV Core** | Reine C++20- / ObjC++- / Metal-4-NAX- & Dual-ANE-Laufzeit (`libomlx_m5_core_runtime.a`), `.metallib`-Kernels, SPI-v2-Daemon `mseries_backendd`, `m5rt_runner` |
| [`serve/`](../../../serve/) | **Standalone Server** | Nativer C++20-OpenAI-HTTP/SSE-Server (`ninfer-metal-serve`), eingebettete Web-UI (`/`), gemeinsame `ninfer-metal.toml`, 1-Klick-Skript `start_ninfer_serve.sh` |
| [`packer/`](../../../packer/) | **Artifact Packer & Detector** | `.miv`-v2/v2.1-Container-Packer, Offline-NAX-Lane/Tile-Repacker und zweischichtiger Quell-Kompatibilitätsdetektor in `< 5 ms` (`m5_artifact.py`) |
| [`encoder/`](../../../encoder/) | **MIVFP4- / MIVFP4e-Encoder** | Hardware-ko-designter 5-stufiger Offline-Quantisierer (SpinQuant + AWQ + FWHT-64 + GPTQ/LDLQ + Simulated-A8 MACaQ) & verlustfreier `MXFP4`/`NVFP4`-Transkoder (`m5_mivfp4_quantize.py`) |
| [`miv-app/`](../../../miv-app/) | **MIV Desktop App** | Eigenständige SwiftUI-macOS-Anwendung (`MIV.app`) mit gebündeltem `ninfer-metal-serve`, Modellwerkzeugen, Quantisierungsstudio und Evaluations-Benchmarks |
| [`omlx-extend/`](../../../omlx-extend/) | **oMLX-extend App Layer** | Schlankes Provider-SPI-v2-Overlay, 3-Wege-Sync-Skripte für Upstream-`jundot/omlx` (`omlx/`), DMG-Packager und Microkernel-Registry |

---

## Leistung auf einen Blick

![Single-Stream-Decode und 0-ULP spekulative Beschleunigung](../../assets/charts/decode-speedup.svg)

![1K bis 256K Cold-Prefill-Durchsatz und 256K-TTFT-Beschleunigung](../../assets/charts/prefill-scaling.svg)

![Skalierung des Gesamtdurchsatzes bei Multi-User-Parallelität](../../assets/charts/concurrency-scaling.svg)

Gemessen auf physischer Apple-M5-Ultra-Hardware (`80-GPU / 256 GiB` und `64-GPU / 96 GiB`) in sauberen, isolierten Subprozessen:
- **Decode & `0-ULP`-Spekulation**: `Qwen3.8-27B` erreicht **`186.74 tok/s`** (`DFlash2`, `2.89×` AR) und **`140.48 tok/s`** (`Native MTP`, `+36.0%` gegenüber Stock-oMLX); `Qwen3.6-35B-A3B` erreicht **`216.44 tok/s`** im reinen AR (`+23.7%`) und **`846.29 tok/s`** bei `B=8` (`+52.6%`); `27B` bei `B=4` mit `DFlash2` erreicht **`500.57 tok/s`** (`3.37×–3.83×` gegenüber oMLX).
- **`1K–256K` Cold Prefill (Phase 3.1)**: `W4A8 + Sage2 + MInference` hält **`2,832 tok/s`** (`oQ4e`) / **`2,715 tok/s`** (`MXFP4`) bei `32K` und schließt **`256K` Cold Prefill in `106.7 s` (`2,457 tok/s`) / `110.5 s` (`2,371 tok/s`)** ab — **`3.20×–3.26×`** schneller als `v0.03 BF16` mit **`192/192` (`100%`) Multi-Needle NIAH** und `0 B` Register-Spills über `2,656` geprüfte PSOs hinweg.
- Alle fünf Diagramme (einschließlich `64K`-Stabilität und konstanter UMA-Speicherbelegung im Multi-Turn-Betrieb) sowie die vollständigen Hardware-Tabellen finden sich in den **[Release Notes zu `miv-v0.05`](miv-v0.05-changelog.md)** und in der **[Phase-3.1-`1K–256K`-Abnahmematrix](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md)**.

---

## Unterstützte Modelle, Packer, Encoder & Microkernel

### 1. Packer & Kompatibilitätsdetektor ([`packer/m5_artifact.py`](../../../packer/README.md))

Vor dem Packen oder Laden eines Checkpoints meldet der integrierte **zweischichtige O(1)-Kompatibilitätsdetektor** (`inspect-source`, `< 5 ms`, rein Header-basiert ohne Lesen von Gewichten) unmittelbar, ob ein Modell unterstützt wird und warum:
- **Schicht 1 (Graph-Fähigkeitsprüfung)**: Validiert Topologie, `head_dim`, GDN-/GQA-Parameter, MoE-Geometrie, optionales `q_norm`/`k_norm`, optionales Attention-Output-Gate und geteilten `lm_head` (`tied`).
- **Schicht 2 (Per-Tensor-Repack-Planer)**: Prüft das Quantisierungsformat jedes Gewichtstensors, entfernt automatisch Nicht-Text-VLM-Türme (`visual.*`, `vision_tower.*`, `audio_tower.*` usw.) und liefert präzise `blocker_code`-Diagnosen für nicht unterstützte Verfahren (z. B. AWQ/GPTQ `.qweight` oder MLA).

| Quellgewichtsfamilie | Unterstützte Formate | Gepacktes `.miv`-v2/v2.1-NAX-Layout | Hinweise |
|---|---|---|---|
| **`oQ`-Affine-Serie** | `q3`, `q4`, `q5`, `q6`, `q8` (`g64` / `g128`, inkl. gemischtem `oQ4e` & `affine8`) | `oq_nax_lane_g64_v2` / `oq_nax_lane_g128_v2` (`oq_nax_tiled_g64_v1`-kompatibel) | Zero-Copy-NAX-Lane-Layout; nativer `161–167 TF` `W4A8`-Prefill + exakter `W4A16`-Decode |
| **`MXFP4`-Serie** | MLX `MXFP4` & `compressed-tensors` `mxfp4-pack-quantized` (`E2M1 × UE8M0`, `g32`) | `mx_nax_tiled_bk128_v1` (oder verlustfreie Transkodierung zu `mivfp4_e2m1`) | Nativer `150–155 TF` `W4A8`-Prefill + `0-ULP`-Decode; unterstützt gemischte Layer-Modelle mit `MXFP4 + affine8` |
| **Volle Präzision** | `BF16`, `FP16` (sowie per Tensor gemischtes `BF16`/`FP16` + quantisiert) | `direct_bf16_v1` / `direct_f16_v1` | Direktes verlustfreies Packen für unquantisierte Checkpoints oder `DFlash2`-Draft-Gewichte |
| **Natives `MIVFP4` / `MIVFP4e`** | `mivfp4_e2m1_g64_s16_v1`, `mivfp4_gauss_g64_s16_v1` (`+ q8_lane_v2`) | `mivfp4_nax_lane_g64_v2` / `mivfp4_expert_nax_lane_g64_v2` | Single-Copy `4.50 bpw` / `~4.7 bpw`, kanonisches Pad-on-Pack (`K % 64 == 0`), `0` Zero-Point-`ra`-Overhead |
| **Spekulative Begleitmodelle** | `DFlash2DraftModel` (`BF16`), eingebettete `MTP`-Heads | Natives `.miv` (`extract-mtp` / `bundle-mtp`) | Werden gemeinsam mit den Ziel-Checkpoints umgepackt |

### 2. Encoder & Quellformat-Routing ([`encoder/m5_mivfp4_quantize.py`](../../../encoder/README.md))

Der Offline-Encoder enthält einen rein Header-basierten Quellklassifizierer (`classify_mivfp4_source`), der für gängige Gewichtsformate automatisch den optimalen Verarbeitungspfad erzwingt:

| Quellformat | Encoder-Richtlinie | Ausgabeartefakt | Begründung |
|---|---|---|---|
| **`MXFP4` / `NVFP4`** | **Verlustfreie / hochpräzise Transkodierung** (`transcode-mivfp4`) | `mivfp4_e2m1_g64_s16_v1` (`4.50 bpw`) | Faltet `G=16`-Sub-Scales direkt im Ganzzahlraum (`>99.8%` `0-ULP`-Blöcke bei `MXFP4`, hochpräziser `g16 E4M3`-Transfer bei `NVFP4`) in wenigen Sekunden |
| **`oQ`-Serie (`oQ3–oQ8` / `oQ4e`)** | **Sekundärkonvertierung gesperrt** (`[oq_requant_forbidden]`) | **Empfohlen: natives `miv`-Repacking über `packer/`** (`oq_nax_lane_g64_v2`) | `oQ`-Gewichte laufen bereits nativ mit `161–167 TF` INT8×INT8 in `miv/`; verlustbehaftete 4-Bit-Requantisierung ist in der UI und Standard-CLI blockiert (nur zulässig als 4× speichersparenderes Hilfs-Sensitivitätsmodell) |
| **`BF16` / `FP16` / `FP8`** | **Vollständige 5-stufige Quantisierung & Repacking** (oder verlustfreies `BF16`/`FP16`-Repacking über `packer/`) | `mivfp4` (`4.50 bpw`, `MIV_GAUSS_I8`) oder `mivfp4e` (`~4.7 bpw`, gemischt `+ q8_lane_v2`) | Führt Offline-SpinQuant $R_1/R_2$ (mit synchroner Absorption in `DFlash2.fc` / `MTP.fc`) → AWQ/DuQuant-Glättung → Pad-on-Pack + `FWHT-64` → GPTQ/LDLQ → Simulated-A8-`MACaQ` aus |

### 3. Vom `miv`-Kern unterstützte Modellfamilien & Microkernel-Übersicht

`miv/` verlässt sich nicht mehr auf eine starre `model_type`-Whitelist; jeder Checkpoint, der `packer/m5_artifact.py inspect-source` und `QwenForward::supports_config` besteht, läuft nativ auf Metal 4 NAX:

| Modellfamilie / Topologie | Unterstützte Varianten & Geometrie | Formate | Modus | Urheber / Quelle |
|---|---|---|---|---|
| **Qwen3.5 / 3.6 / 3.8 Hybrid Dense** (`gdn_hybrid_gqa`) | `0.8B – 27B`, 3:1 GDN + GQA, optionales `Native MTP` & `DFlash2`, VLM-Text-Stripping | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | Pfad A (Mainline) | `ninfer-metal`-Kern |
| **Qwen3.5 / 3.6 / 3.8 Hybrid MoE** (`gdn_hybrid_gqa` + MoE) | `35B-A3B`, `122B-A10B` (`256×8` + Shared Expert), `DFlash2` / `MTP` | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | Pfad A (Mainline) | `ninfer-metal`-Kern |
| **Universelles Pure-Attention GQA + SwiGLU** (`pure_gqa_swiglu`) | Dense & MoE (`2..256` Experten, `top-1..8`, optionaler Shared Expert); z. B. **Qwen2.5 / Qwen3, Llama 3/3.1/3.2/3.3, Mistral / Mixtral** (`head_dim` `64/128/256`, optional `q_norm`/`k_norm`, optional `attn_output_gate`, geteilter `lm_head`) | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | Pfad A (Mainline) | `ninfer-metal`-Kern |
| **Spekulative Draft-Modelle** (`dflash2_draft`, `MTP`) | `DFlash2DraftModel` (0.8B–122B Qwen3.5–3.8-Ökosystem) & eingebettetes `MTP` | `BF16`, `oQ`, `MXFP4`, `MIVFP4` | Pfad A (Mainline) | `ninfer-metal`-Kern |
| *DeepSeek MLA, Gemma (GeGLU/Softcap), GLM, MiniMax, eigene Router* | *Architekturspezifische Operatoren* | *Offen* | Pfad A / Pfad B | **[Microkernel Foundry beitreten →](microkernel-foundry.md)** |

Mitwirkende und Coding-Agents können diese Übersicht über **[Microkernel Foundry](microkernel-foundry.md)** erweitern (Pfad-A-Mainline-PR mit Mitwirkenden-Nennung oder paralleler Pfad-B-SPI-v2-Sidecar mit Eintrag in [`omlx-extend/registry/microkernels.json`](../../../omlx-extend/registry/microkernels.json)).

---

## Schnellstart

### 1. `miv/`-Kern & eigenständigen `serve/`-Server bauen (Ohne MLX / Ohne Python)

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOMLX_M5_BUILD_NAX_METALLIB=ON \
  -DOMLX_M5_BUILD_MLX_LEGACY_SMOKE=OFF \
  -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release
```

### 2. Modell prüfen, packen oder kodieren

```bash
# Kompatibilität in < 5 ms prüfen
python3 packer/m5_artifact.py inspect-source --source /path/to/model --json

# oQ / MXFP4 / BF16 / FP16 in .miv v2 umpacken
python3 packer/m5_artifact.py convert --source /path/to/model --output /path/to/model/model.miv --source-repo org/model --nax-pretile

# Oder BF16 / FP16 / FP8 nach mivfp4e quantisieren (bzw. MXFP4 / NVFP4 transkodieren)
python3 encoder/m5_mivfp4_quantize.py --source /path/to/bf16-or-fp8 --output-dir /path/to/out-mivfp4e --tier mivfp4e
```

### 3. `serve/`, `MIV.app` oder `oMLX-extend` starten

```bash
# Eigenständiger 1-Klick-OpenAI-Server (lädt automatisch serve/config/ninfer-metal.toml, Standardport 8080)
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# Eigenständige SwiftUI-App MIV.app für macOS
./miv-app/build-app.sh
open dist/MIV.app

# Koexistenzschicht oMLX-extend SPI v2 überprüfen
./omlx-extend/scripts/apply_spi_patch.sh --omlx-dir ./omlx --check-only
```

---

## Weiterführende Dokumentation

| Leitfaden | Inhalt |
|---|---|
| **[Visueller Leitfaden zu `oMLX-extend`](omlx-extend-guide.md)** | 5-Schritte-Screenshot-Tour durch `oMLX` unter macOS: Microkernel-Karten, aktive Engine-Badges, Auto-Routing / Stock-MLX-Schalter, MTP / DFlash2 & 4-Bit-KVQuant sowie 1-Klick-Standardkonfiguration |
| **[Einstieg & Konfiguration](getting-started.md)** | Voraussetzungen, MLX-freier CMake-Build (`miv/` + `serve/`), Nutzung von `packer/` & `encoder/`, Build von `MIV.app`, 1-Klick-`serve/scripts/start_ninfer_serve.sh`, `oMLX-extend`-Sidecar-Setup, `serve/config/ninfer-metal.toml` (inkl. Prefill-/ANE-/LoRA-Schaltern) und Low-Level-CLI/Daemon-Nutzung |
| **[Architektur & Koexistenz](architecture.md)** | 6-Produkt-Repository-Architektur, Tri-State-Metal-4-NAX- + Dual-ANE-2.0-Kern (`miv/`), eigenständiges `serve/` + `miv-app/`, Provider SPI v2, O(1)-Auto-Routing, UMA-Speicherkoordination und atomares Symlink-Hot-Update |
| **[Microkernel Foundry](microkernel-foundry.md)** | Leitfaden für Mitwirkende und Coding-Agents zum Hinzufügen neuer M5+-Modellfamilien-Microkernel (DeepSeek MLA, Gemma, GLM, MiniMax) auf dem gemeinsamen Metal-4-NAX-Substrat und dem Silicon-Squeeze Skill |
| **[Release Notes (`miv-v0.05`)](miv-v0.05-changelog.md)** | Phase-3.1-`1K–256K`-Prefill-Diagramme & -Matrix (`3.26×` bei 256K, `150–167 TF`), `mivfp4`/`mivfp4e` + Dual-ANE 2.0, `MIV.app`, 6-Produkt-Aufteilung, `otool -L`- / Zero-Spill-Audits sowie die Basisversionen [`miv-v0.02`](../../releases/miv-v0.02-changelog.md) & [`miv-v0.01`](miv-v0.01-changelog.md) |
| **[Roadmap](roadmap.md)** | Geplante Meilensteine und Entwurfsspezifikationen |
| **[Dokumentationsindex](../../README.md)** | Vollständiger 8-Sprachen-Spiegel, Hardware-Guides, SKU-Kalibrierungen (`64-GPU` / `80-GPU`), Backend-Spezifikationen und Zertifizierungsstandards |

---

## Danksagungen

### Ökosystem, Serving & spekulative Grundlagen
- **[`jundot/omlx`](https://github.com/jundot/omlx)** — Upstream-oMLX-Inferenzserver und macOS-App, erweitert über `oMLX-extend`.
- **[`Neroued/ninfer`](https://github.com/Neroued/ninfer)** — Native Referenz-Inferenz-Engine als Inspiration für explizite Speicherbesitzverhältnisse, deterministisches Scheduling und C++-Textwerkzeuge.
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — Upstream-`common/jinja` (`llama-jinja`), das Python-freies C++-Rendering von Chat-Templates in `serve/` ermöglicht.
- **[`z-lab/dflash`](https://github.com/z-lab/dflash)** & **[`bstnxbt/dflash-mlx`](https://github.com/bstnxbt/dflash-mlx)** — Block-Diffusions-Spekulationsdekodierung (DFlash / DFlash2) und Apple-Silicon-Draft-Modell-Ökosystem.
- **[`p-e-w/heretic`](https://github.com/p-e-w/heretic)** & **[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)** — Upstream-Framework Heretic für trainingsfreie Modellanpassung, dessen Apple-Silicon-MLX-Port und quantisierte Community-Gewichte.

### Verfahren zur Decode-Optimierung
- **[`KVQuant`](https://github.com/SqueezeAILab/KVQuant)** & **[`FOSCAR`](https://github.com/FutureMLS-Lab/FOSCAR)** — Low-Bit-KV-Cache-Quantisierung und Affine-Folding-Decode-Attention hinter den `0-ULP`-`affine4_g128`-Metal-4-NAX-Kernels von `miv`.
- **[`FlashDecoding`](https://github.com/Dao-AILab/flash-attention)** — Parallele Split-KV-Online-Softmax-Reduktion für konstanten Decode-Durchsatz von `2K` bis `64K+` Kontextlänge.
- **Multi-Token Prediction (`MTP`)** & **positionsgekoppelte spekulative Verifikation** — Eingebettete Draft-Heads mit GPU-Verifikation ohne Readback (`position_coupled_v1`) und `<think>`-bewusster rollierender UMA-Präfix-Wiederverwendung.
- **[`LoRA`](https://arxiv.org/abs/2106.09685)** (HF PEFT & `mlx-lm`) — Dual-Mode-NAX-Tile-Fusion zur Ladezeit (`merge`) und `BF16`-Low-Rank-Hot-Swap zur Laufzeit (`bypass`).

### Prefill-, Quantisierungs- & Hardware-Co-Design-Techniken
- **OCP Microscaling (`MXFP4`)** & **NVIDIA `NVFP4`** — 4-Bit-`E2M1`-Microscaling-Gewichtsformate, nativ beschleunigt auf Apple10 NAX und verlustfrei nach `mivfp4_e2m1` transkodierbar.
- **[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)** & **[`QuIP#` / Fast Walsh-Hadamard Transform (`FWHT`)](https://github.com/Cornell-RelaxML/quip-sharp)** — Orthogonale Offline-Cayley-SGD-Rotationen ($R_1 / R_2$) und `FWHT-64`-Inkohärenztransformationen auf Registerebene zur Unterdrückung von Aktivierungsausreißern im `INT8×INT8`-`W4A8`-Prefill.
- **[`AWQ`](https://github.com/mit-han-lab/llm-awq)** & **[`DuQuant`](https://github.com/Hsu1023/DuQuant)** — Aktivierungsbewusste Kanalglättung, offline in gekoppelte Projektionen und Normalisierungsgewichte migriert.
- **[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** & **`MACaQ`** — Hessian-Fehlerfortpflanzung im rotierten Raum und diskrete Koordinatenverfeinerung mit simuliertem `INT8` als Grundlage der `mivfp4`- / `mivfp4e`-Pipeline in `encoder/`.
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**, **[`SageAttention2` (`Sage2`)](https://github.com/thu-ml/SageAttention)**, **[`MInference`](https://github.com/microsoft/MInference)** & **[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** — Gekachelte NAX-Paged-Prefill-Attention, `INT8`-QK- + `FP16`-PV-Quantisierung, dynamische Vertical-Slash-Block-Sparsity (`3.26×` Beschleunigung bei 256K mit `100%` NIAH) und selektive RAG-KV-Neuberechnung.
- **[`Gated DeltaNet` (`GDN`)](https://arxiv.org/abs/2412.06464)** & **[`Flash Linear Attention` (`FLA`)](https://github.com/fla-org/flash-linear-attention)** — Blockweise WY-Form-Linear-Attention-Prefill-Kernels (`gdn_chunk_nax`) und Single-CB-GPU-UMA-Zustandsfortführung.
