[English](../../releases/miv-v0.05-changelog.md) | [简体中文](../zh-CN/miv-v0.05-changelog.md) | [繁體中文](../zh-TW/miv-v0.05-changelog.md) | [日本語](../ja/miv-v0.05-changelog.md) | [한국어](../ko/miv-v0.05-changelog.md) | [Español](../es/miv-v0.05-changelog.md) | [Français](../fr/miv-v0.05-changelog.md) | **Deutsch**

# `ninfer-metal` `miv-v0.05` Release Notes

> **Kern & Server**: `ninfer-metal` `miv-v0.05` (`codename: miv` · `core_abi: 1` · `protocol_version: 2`)
> **Eigenständige Desktop-App**: `MIV.app` (`miv-app/`, SwiftUI-macOS-App mit gebündeltem `ninfer-metal-serve`, Modellwerkzeugen, Quantisierungsstudio und Benchmarks)
> **Begleit-Host**: `oMLX-extend` (`omlx-extend/` auf Basis von `jundot/omlx` `v0.8.4`)
> **Zielplattform**: Apple M5 / M5 Pro / M5 Max / M5 Ultra (`MTLGPUFamilyApple10+` + Dual-ANE), macOS 27+

`miv-v0.05` vereint den **Phase-3.1-`1K–256K`-Prefill-Beschleunigungs-Stack** (`3.26×` schnellere `256K`-TTFT, `150–167 TF` auf Live-NAX-Sublayern, `0 B` Spills, `100%` Multi-Needle NIAH), die **native hardware-ko-designte 4-Bit-Kodierung `mivfp4` / `mivfp4e` samt Dual-ANE-2.0-Koausführung**, die **eigenständige SwiftUI-App `MIV.app`**, **generalisierte Unterstützung für Pure-Attention GQA + MoE** sowie eine **saubere 6-Produkt-Repository-Architektur** (`miv/`, `serve/`, `packer/`, `encoder/`, `miv-app/`, `omlx-extend/`).

---

## 1. Gemessene Benchmarks auf Apple M5 Ultra (`80-GPU / 256 GiB`)

### 1.1 Single-Stream-Decode & `0-ULP`-spekulative Beschleunigung

![Single-Stream-Decode und 0-ULP spekulative Beschleunigung](../../assets/charts/decode-speedup.svg)

- Reiner AR liegt über sämtliche Gewichtsformate vor Stock-`oMLX 0.8.0`: **`64.63 tok/s`** (`+14.5%`) auf `Qwen3.8-27B MXFP4`, **`54.03 tok/s`** (`+7.3%`) auf `27B oQ4e` und **`216.44 tok/s`** (`+23.7%`) auf `Qwen3.6-35B-A3B MXFP4`.
- Spekulative Dekodierung hebt `27B`-Coding-Streams auf **`186.74 tok/s`** (`DFlash2`, `2.89×` AR) und **`140.48 tok/s`** (`Native MTP`, `+36.0%` gegenüber oMLX MTP mit `103.28 tok/s`) bei `128/128` `0-ULP`-Parität.

### 1.2 `1K → 256K` Cold-Prefill-Beschleunigung (Phase-3.1-Hardware-Abnahme)

![1K bis 256K Cold-Prefill-Durchsatz und 256K-TTFT-Beschleunigung](../../assets/charts/prefill-scaling.svg)

- **Zero-LUT-`B1_swar`-MXFP4 + Zero-DRAM-`128t BM=64 SWI8` Mode B**: Eliminiert Host-`mxfp4_lut`-Bindings sowie SwiGLU-Zwischen-DRAM-Verkehr (`-4.56 GiB/chunk`) und steigert den Live-NAX-Durchsatz über 64 Layer bei `T=16K` auf **`166.9 TF`** QKV / **`161.5 TF`** Mode-B-SwiGLU / **`155.2 TF`** Down bei `oQ4e` sowie **`154.5 TF`** QKV / **`150.1 TF`** Mode-B-SwiGLU bei `MXFP4` (`0 B` Register-Spills).
- **`Qwen3.8-27B-oQ4e-mtp` (`model.v2.miv`)**: Erreicht **`2,831.7 tok/s`** (`11.53 s`) bei `32K` und **`106.65 s` (`2,456.8 tok/s`, `246.2 eff. TF`)** bei `256K` — **`3.26×`** schneller als `v0.03 BF16` (`347.23 s`), Peak-UMA `23.29 GiB`.
- **`Qwen3.8-27B-mxfp4` (`model.v2.miv`)**: Erreicht **`2,715.4 tok/s`** (`12.02 s`) bei `32K` und **`110.52 s` (`2,370.9 tok/s`)** bei `256K` — **`3.20×`** schneller als `v0.03 BF16` (`353.84 s`), Peak-UMA `19.35 GiB`.
- **Genauigkeit & Recall**: **`192/192` (`100.0%`)** simultanes `10%/50%/90%`-Multi-Needle-NIAH über alle `1K–256K`-Stufen hinweg bei bit-exakter `4K`/`16K` Teacher-Forced-PPL sowie `24/24` (`100%`) Multi-Hop-`CacheBlend`-RAG-QA. Vollständige Tabelle in der [Phase-3.1-Abnahmematrix](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md).

### 1.3 Skalierung bei Multi-User-Parallelität (`B/C = 1..8`)

![Skalierung des Gesamtdurchsatzes bei Multi-User-Parallelität](../../assets/charts/concurrency-scaling.svg)

- Bei `B=4` erreicht `27B` **`500.57 tok/s`** (`oQ4e DFlash2`), **`496.60 tok/s`** (`MXFP4 DFlash2`) und **`434.92 tok/s`** (`oQ4e MTP`) — **`2.93×–3.83×`** gegenüber Stock-oMLX mit `128/128 × B` `0-ULP`-Parität.
- `Qwen3.6-35B-A3B` skaliert bei `B=8` im reinen AR auf **`846.29 tok/s`** Window (`794.39 tok/s` E2E, `+52.6%` gegenüber oMLX, `4.16×` schnellere TTFT).

### 1.4 Langkontext-Stabilität (`2K → 64K`) & rollierende Multi-Turn-UMA-Wiederverwendung

![Langkontext-Decode-Stabilität von 2K bis 64K und affine4_g128-UMA-Speicherbedarf](../../assets/charts/long-context-curve.svg)

![Rollierende Präfix-Wiederverwendung im Multi-Turn-Kurzchat und konstanter Speicher von Turn 1 bis Turn 10](../../assets/charts/multiturn-rolling.svg)

- `affine4_g128` reduziert den `64K`-KV-Cache um **`71.8%`** (`4.00 → 1.13 GiB`), begrenzt die bereinigte `64K`-Peak-UMA auf **`15.69 GiB`** (`-3.44 GiB` gegenüber oMLX) und hält `58.92 tok/s` AR (`-4.1%` Rückgang von `2K → 64K`) sowie `139.70 tok/s` Real-Text-`DFlash2` (`0-ULP`).
- Rollierende UMA-Präfix-Wiederverwendung (`> 92%` Trefferquote) zusammen mit `<think>`-bewussten Pre-Decode-Ankern begrenzt das UMA-Wachstum über 10 Turns auf **`+0.02 MB`** (`0` Verdrängungen) und senkt die `20K`-`<think>`-TTFT ab Turn 2 von `~9.7 s` auf **`~0.25–0.30 s`**.

---

## 2. Wesentliche technische Meilensteine in `miv-v0.05`

1. **Hardware-First-Kodierung `mivfp4` / `mivfp4e` & Tri-State-Kernels**:
   - Dual-Mode-Codebook mit `4.50 bpw` (`mivfp4_e2m1_g64_s16_v1` für verlustfreie `MXFP4`/`NVFP4`-Transkodierung; `mivfp4_gauss_g64_s16_v1` für SpinQuant + AWQ + `FWHT-64` + GPTQ/LDLQ + Simulated-A8-`MACaQ` aus `BF16`/`FP16`/`FP8`), ergänzt um `mivfp4e` (`~4.7 bpw`), das empfindliche Layer auf `oq_affine_q8_g64_bf16_v1` anhebt.
   - Mittelwertfreie symmetrische Kodierung beseitigt Aktivierungssummen-Puffer `ra` (`8.50 KiB` W4A8-TG-SRAM), routet `M=1..2`-QMV / `M=4..16`-`0-ULP`-`W4A16`-NAX / `M>=32`-`W4A8`-NAX aus einer einzigen `.miv`-Datei und erzwingt `[oq_requant_forbidden]`, damit `oQ`-Modelle nativ auf `oq_nax_lane_g64_v2` bleiben.
2. **Dual-ANE-2.0-Koausführung**:
   - Direkte symmetrische `0-ULP`-`G=64 INT8`-Extraktion für Nicht-FWHT-`mivfp4`, mittelwertfreies `skip_ra`-Entpacken, 80-Core-Wave-angepasste Aufteilung (`17,408 -> 15,360 GPU + 2,048 Dual-ANE`), stufenübergreifende asynchrone `gdn_z`-Überlappung bei Dense, fusionierter `MoeSharedExpertFfn`-Offload bei MoE, `ane_cal_v3_p31`-Canary-Schutz sowie das 1-Klick-Preset **Full Speed (GPU + ANE)** in `MIV.app` & `oMLX-extend`.
3. **Eigenständige `MIV.app` (`miv-app/`) & 6-Produkt-Aufteilung im Repository**:
   - Ausgelieferte native SwiftUI-App `MIV.app` mit gebündeltem `ninfer-metal-serve`, eingebettetem Web-Dashboard, Quantisierungsstudio (`oQ` + `MIVFP4`/`MIVFP4e`) und 16-Suite-Benchmarks.
   - Saubere Aufteilung des Stamm-Repositorys in `miv/`, `serve/`, `packer/`, `encoder/`, `miv-app/` und `omlx-extend/` (neben Upstream-`omlx/`).
4. **Universelle Modellfähigkeit & Dual-Mode-LoRA**:
   - Generalisierte `pure_gqa_swiglu`-Ausführung für Dense & MoE (`head_dim` 64/128/256, `2..256` Experten, optionales `q_norm`/`k_norm`, `attn_output_gate`, `shared_expert`, geteilter `lm_head`, VLM-Stripping), abgesichert durch `packer/m5_artifact.py inspect-source` in `< 5 ms`.
   - Natives HF-PEFT- & `mlx-lm`-LoRA (NAX-Fusion zur Ladezeit im Modus `merge` + `BF16`-Hot-Swap zur Laufzeit über `reload_lora` im Modus `bypass`).

---

## 3. Verifikation & Audits

- **4-Schichten-Apple10-SRAM- & Register-Spill-Audit**: `15/15` `.metallib`-Bibliotheken, `2,656/2,656` AGX-geprüfte PSOs (`icb=0` & `icb=1`), W4A8 max. TG-SRAM `10,000 B <= 10,240 B`, **`max_spill_bytes = 0 B`**, Live-Smoke-Test mit `MTL_SHADER_VALIDATION=1` BESTANDEN.
- **Clean-Mac-`otool -L`-Audit**: Sämtliche Binaries (`ninfer-metal-serve`, `mseries_backendd`, `m5rt_runner`, Probes) linken ausschließlich gegen Apple-System-Frameworks (`CoreFoundation`, `Foundation`, `IOKit`, `Metal`) und System-Dylibs (`libc++.1`, `libSystem.B`, `libobjc.A`).
- **Frühere Releases**: [`miv-v0.02` Release Notes](../../releases/miv-v0.02-changelog.md) · [`miv-v0.01` Release Notes](miv-v0.01-changelog.md).
