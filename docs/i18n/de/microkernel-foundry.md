[English](../../microkernel-foundry.md) | [简体中文](../zh-CN/microkernel-foundry.md) | [繁體中文](../zh-TW/microkernel-foundry.md) | [日本語](../ja/microkernel-foundry.md) | [한국어](../ko/microkernel-foundry.md) | [Español](../es/microkernel-foundry.md) | [Français](../fr/microkernel-foundry.md) | **Deutsch**

# Microkernel Foundry

`ninfer-metal` (`miv/`) liefert direkte Bare-Silicon-Inferenz mit Metal 4 NAX & Dual-ANE auf Apple M5+ sowohl für **Qwen3.5 / Qwen3.6 / Qwen3.8 Hybrid (3:1 GDN + GQA)** als auch für **generalisierte Pure-Attention-GQA- + SwiGLU-Dense-&-MoE-Familien** (Qwen2.5/Qwen3, Llama 3/3.1/3.2/3.3, Mistral/Mixtral). **Microkernel Foundry** öffnet dasselbe Laufzeitsubstrat, die `packer/`-/`encoder/`-Werkzeuge, das `serve/`-Frontend, die Kalibrierungssuite und die Zertifizierungspipeline für menschliche Mitwirkende und Coding-Agents, die Architekturen mit spezialisierten Operatoren hinzufügen möchten.

Zu den vorrangig offenen Familien zählen **DeepSeek (MLA)**, **Gemma (GeGLU + Logit Softcap)**, **GLM**, **MiniMax** sowie spezialisierte quantisierte Community-Derivate wie [`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx).

---

## Zwei Wege zur Mitwirkung

### Pfad A: Mainline-PR → Mitwirkenden-Nennung (bevorzugt)

Merge deinen Modellfamilien-Microkernel direkt in `miv/` auf Basis des gemeinsamen Metal-4-NAX-Substrats **`libomlx_m5_core_runtime`**.

**Bereitgestellt durch das gemeinsame Substrat (`miv/` + `serve/` + `packer/` + `encoder/`):**
- Metal-4-Ausführungslaufzeit (`MetalContext`, `MTL4CommandQueue`, doppelt gepuffertes `ar_pipe_[2]`, `< 2 GiB`-Compute-ICB-Encoder, `read_write`-Barrieren-Reflektion, `Dual-ANE 2.0`-Koordinator).
- Gemeinsamer Paged-KV- und Präfix-Speicher (`KvPagePool`, `SharedKvArenaPool`, CoW-Referenzzählung, `SharedPrefixCache`, `<think>`-Anker, `UmaCheckpointPool`, `CacheBlend`).
- Tri-State-NAX- & Decode-Primitive (`mivfp4_nax`, `mxfp4_nax`, `affine_nax`, `bf16_nax`, `moe_nax`, Zero-LUT/Zero-DRAM-`w4a8_nax`, koalesziertes `SIMD QMV`, `Split-KV` / `Flash-NAX`, `Sage2 + MInference`, `gdn_chunk_nax`, Dual-Mode-`LoRA`).
- `.miv`-v2/v2.1-Container-Loader, zweischichtiger Detektor & Repacker ([`packer/m5_artifact.py`](../../../packer/README.md)), 5-stufiger `mivfp4`/`mivfp4e`-Encoder ([`encoder/m5_mivfp4_quantize.py`](../../../encoder/README.md)), `24 MHz`-Hardware-Zähler, eigenständiger OpenAI-Server ([`serve/`](../../../serve/README.md)), `MIV.app` ([`miv-app/`](../../../miv-app/README.md)) und SPI-v2-Daemon (`mseries_backendd`).

**Was dein PR ergänzt:** Layer-Graph und Konfigurationsparser der Zielarchitektur, Gewichtszuordnungsregeln in `packer/m5_artifact.py` sowie architekturspezifische Kernels (z. B. MLA-Latentkompression/-dekompression, GeGLU, Softcap, Sliding-Window-Sinks oder eigene MoE-Router), die auf Cold-DRAM-Mikro-Probes mindestens **`>= +10%–12%`** Nettogewinn erzielen. Deine Modellfamilie funktioniert automatisch in `serve/`, `MIV.app` und `oMLX-extend` und wird mit Mitwirkenden-Nennung in der Tabelle [Unterstützte Modelle](README.md) aufgeführt.

### Pfad B: Paralleler Sidecar → PR oder Issue → Verweis auf dein Original-Repository

Für experimentelle Architekturen, eigene Gewichtsformate oder unabhängige Release-Zyklen liefere ein isoliertes Sidecar-SPI-v2-Bundle aus unter:

```text
~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/
```

Stelle einen atomaren `current`-Symlink mit einer `provider.json` bereit, die `supported_topologies`, `supported_model_types`, `artifact_extensions` sowie einen gebündelten `converter`-Einstiegspunkt (`--source <dir> --output <file> --source-repo <id>`) deklariert. Reiche einen PR oder ein Issue ein, um das Bundle in [`omlx-extend/registry/microkernels.json`](../../../omlx-extend/registry/microkernels.json) (`sync_microkernels.sh`) einzutragen und dein Repository in der Liste [Unterstützte Modelle](README.md) zu verlinken. Sowohl `oMLX-extend` als auch das eigenständige `serve/ninfer-metal-serve --providers-dir` erkennen und hosten Pfad-B-Sidecars neben `miv` unter einheitlicher UMA-Arbitrierung.

**Lizenzierung:** **Pfad-A**-Mainline-PRs werden unter **[GPL-3.0](../../../LICENSE)** in `miv/` gelinkt (Beiträge unter GPL-3.0, Apache-2.0 oder MIT werden akzeptiert); parallele **Pfad-B**-Sidecars kommunizieren über `AF_UNIX` SPI v2 und können eine beliebige Lizenz verwenden.

---

## Modellfamilien-Übersicht

| Architekturfamilie | Repräsentative Modelle | Status | Pfad |
|---|---|---|---|
| **Qwen Hybrid (3:1 GDN + GQA)** | Qwen3.5 / 3.6 / 3.8 Dense (`0.8B–27B`) & MoE (`35B-A3B`, `122B-A10B`) + `DFlash2` / `MTP` | **Ausgeliefert** (`miv/`) | Pfad A (Mainline) |
| **Pure-Attention GQA + SwiGLU (Dense & MoE)** | Qwen2.5 / Qwen3, Llama 3 / 3.1 / 3.2 / 3.3, Mistral / Mixtral (`head_dim` 64/128/256, optional QK-Norm & Output-Gate, `2..256` Experten) | **Ausgeliefert** (`miv/`, verifiziert über `packer/ inspect-source`) | Pfad A (Mainline) |
| **Multi-Head Latent Attention (MLA)** | DeepSeek-V3- / R1- / V3.2-Familie | Offen für PRs | Pfad A / Pfad B |
| **GeGLU / Softcap / Sliding-Window** | Gemma-2- / 3- / 4-Familie | Offen für PRs | Pfad A |
| **Eigene MoE- / Hybrid-Architekturen** | GLM-4/5, MiniMax, Mamba-2, quantisierte Community-Derivate (`heretic-mlx`) | Offen für PRs | Pfad A / Pfad B |

---

## Vierstufiger Entwicklungs- & Zertifizierungszyklus

1. **Ziel-Mac kalibrieren (`Stage B: H0 + H1`)**: Miss $B_{\text{DRAM}}$, $C_{\text{SLC}}$, $P_{\text{NAX}}$ und $I_{\text{ridge}}$ über `omlx_m5_probe` / `H0`-DMA-Sweeps und `H1`-Operator-Sweeps; normiere sämtliche Abnahmeschwellen auf die gemessenen Silizium-Konstanten.
2. **Zuerst Cold-DRAM-Mikro-Probe (`~50–100` Zeilen)**: Benchmarke eigenständige Cold-DRAM-Probes (`working set >= 3–4 × C_SLC`, `>= 30` serielle Barrieren-Mediane). Behalte nur Kernels mit **`>= +10%–12%`** Nettogewinn und entferne unterlegene PSOs vor dem Öffnen eines PR.
3. **Sublayer-Profiling & 4-Schichten-Apple10-Zero-Spill-Audit**: Profile GPU-Sublayer mit `omlx_m5_hw_counter_probe` und führe `python3 scripts/verify_apple10_sram_spills.py --all` aus (`<= 16 KiB` globales TG-SRAM, `<= 10 KiB` W4A8-TG-SRAM, **`0 B` AGX-Register-Spills**, sauber unter `MTL_SHADER_VALIDATION=1`).
4. **Maschinenlesbares 5-Dateien-Nachweispaket einreichen**: Füge `certification-evidence/<core-id>-<version>-<sku>/` mit `h0-capability.json`, `h1-calibration-<sku>.json`, `dim-a-f-bench.json`, `parity-report.json` (`0-ULP` + PPL + Multi-Needle NIAH) und `otool-audit.txt` (ausschließlich Apple-System-Frameworks + CTest-Ausgabe) bei.

---

## Pflichtlektüre für Mitwirkende & Agents

- **[Silicon-Squeeze Core-Authoring Skill](../../dim-guides/qwen-mxfp4-oq4e-silicon-squeeze-skill.md)** — Bare-Silicon-Methodik für `MTLGPUFamilyApple10+`, direkt zum Laden in Coding-Agents aufbereitet.
- **[Kern-Zertifizierungsstandard](../../standards/core-certification-standard.md)** — Exakte Kriterien für Gate 1–4, Provider-SPI-v2-Vertrag, Roofline-Schwellenwerte sowie Tier-1-/Tier-2-Zertifizierungsregeln.
- **[Apple-M5-Serie-Optimierungs-Playbook](../../silicon-guides/m5-series-optimization-playbook.md)** — Mathematik zur `32 KiB`-Threadgroup-Auslastung, Unified-Memory-Zulassungsgleichungen sowie Skalierung über Base / Pro / Max / Ultra.
