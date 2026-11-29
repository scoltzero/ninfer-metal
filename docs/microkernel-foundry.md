**English** | [简体中文](i18n/zh-CN/microkernel-foundry.md) | [繁體中文](i18n/zh-TW/microkernel-foundry.md) | [日本語](i18n/ja/microkernel-foundry.md) | [한국어](i18n/ko/microkernel-foundry.md) | [Español](i18n/es/microkernel-foundry.md) | [Français](i18n/fr/microkernel-foundry.md) | [Deutsch](i18n/de/microkernel-foundry.md)

# Microkernel Foundry

`ninfer-metal` (`miv/`) delivers bare-silicon Metal 4 NAX & Dual-ANE inference on Apple M5+ for **Qwen3.5 / Qwen3.6 / Qwen3.8 Hybrid (3:1 GDN + GQA)** models as well as **generalized Pure-Attention GQA + SwiGLU Dense & MoE** families (Qwen2.5/Qwen3, Llama 3/3.1/3.2/3.3, Mistral/Mixtral). **Microkernel Foundry** opens the same runtime substrate, `packer/`/`encoder/` tooling, `serve/` frontend, calibration suite, and certification pipeline to human contributors and coding agents adding architectures with specialized operators.

Priority open families include **DeepSeek (MLA)**, **Gemma (GeGLU + Logit Softcap)**, **GLM**, **MiniMax**, and specialized quantized community derivatives such as [`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx).

---

## Two Ways to Contribute

### Path A: Mainline PR → Contributor Credit (Preferred)

Merge your model-family microkernel directly into `miv/` on top of the shared **`libomlx_m5_core_runtime`** Metal 4 NAX substrate.

**Provided by the shared substrate (`miv/` + `serve/` + `packer/` + `encoder/`):**
- Metal 4 execution runtime (`MetalContext`, `MTL4CommandQueue`, double-buffered `ar_pipe_[2]`, `< 2 GiB` Compute ICB encoder, `read_write` barrier reflection, `Dual-ANE 2.0` coordinator).
- Shared paged KV and prefix memory (`KvPagePool`, `SharedKvArenaPool`, CoW refcounting, `SharedPrefixCache`, `<think>` anchors, `UmaCheckpointPool`, `CacheBlend`).
- Tri-state NAX & decode primitives (`mivfp4_nax`, `mxfp4_nax`, `affine_nax`, `bf16_nax`, `moe_nax`, zero-LUT/zero-DRAM `w4a8_nax`, coalesced `SIMD QMV`, `Split-KV` / `Flash-NAX`, `Sage2 + MInference`, `gdn_chunk_nax`, dual-mode `LoRA`).
- `.miv` v2/v2.1 container loader, two-layer detector & repacker ([`packer/m5_artifact.py`](../packer/README.md)), `mivfp4`/`mivfp4e` 5-stage encoder ([`encoder/m5_mivfp4_quantize.py`](../encoder/README.md)), `24 MHz` hardware counters, standalone OpenAI server ([`serve/`](../serve/README.md)), `MIV.app` ([`miv-app/`](../miv-app/README.md)), and SPI v2 daemon (`mseries_backendd`).

**What your PR adds:** Target architecture layer graph & config parser, weight mapping rules in `packer/m5_artifact.py`, and architecture-specific kernels (e.g., MLA latent compression/decompression, GeGLU, Softcap, sliding-window sinks, or custom MoE routers) delivering **`>= +10%–12%`** net gain on cold-DRAM micro-probes. Your family automatically works across `serve/`, `MIV.app`, and `oMLX-extend`, and is listed with contributor credit in the [Supported Models](../README.md) table.

### Path B: Parallel Sidecar → PR or Issue → Original Repo Attribution

For experimental architectures, bespoke weight formats, or independent release cadences, ship an isolated Sidecar SPI v2 bundle under:

```text
~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/
```

Expose an atomic `current` symlink with `provider.json` declaring `supported_topologies`, `supported_model_types`, `artifact_extensions`, and a bundled `converter` entrypoint (`--source <dir> --output <file> --source-repo <id>`). Submit a PR or Issue to register it in [`omlx-extend/registry/microkernels.json`](../omlx-extend/registry/microkernels.json) (`sync_microkernels.sh`) and link your repository in the [Supported Models](../README.md) roster. Both `oMLX-extend` and standalone `serve/ninfer-metal-serve --providers-dir` discover and host Path B sidecars alongside `miv` under unified UMA arbitration.

**Licensing:** **Path A** mainline PRs link into `miv/` under **[GPL-3.0](../LICENSE)** (GPL-3.0, Apache-2.0, or MIT submissions accepted); **Path B** parallel sidecars communicate over `AF_UNIX` SPI v2 and may use any license.

---

## Model-Family Roster

| Architecture Family | Representative Models | Status | Path |
|---|---|---|---|
| **Qwen Hybrid (3:1 GDN + GQA)** | Qwen3.5 / 3.6 / 3.8 Dense (`0.8B–27B`) & MoE (`35B-A3B`, `122B-A10B`) + `DFlash2` / `MTP` | **Shipped** (`miv/`) | Path A (Mainline) |
| **Pure-Attention GQA + SwiGLU (Dense & MoE)** | Qwen2.5 / Qwen3, Llama 3 / 3.1 / 3.2 / 3.3, Mistral / Mixtral (`head_dim` 64/128/256, optional QK-norm & output gate, `2..256` experts) | **Shipped** (`miv/`, verified via `packer/ inspect-source`) | Path A (Mainline) |
| **Multi-Head Latent Attention (MLA)** | DeepSeek V3 / R1 / V3.2 family | Open for PRs | Path A / Path B |
| **GeGLU / Softcap / Sliding-Window** | Gemma 2 / 3 / 4 family | Open for PRs | Path A |
| **Custom MoE / Hybrid Architectures** | GLM-4/5, MiniMax, Mamba-2, community quant derivatives (`heretic-mlx`) | Open for PRs | Path A / Path B |

---

## Four-Step Authoring & Certification Loop

1. **Calibrate the target Mac (`Stage B: H0 + H1`)**: Measure $B_{\text{DRAM}}$, $C_{\text{SLC}}$, $P_{\text{NAX}}$, and $I_{\text{ridge}}$ via `omlx_m5_probe` / `H0` DMA sweeps and `H1` operator sweeps; normalize all acceptance thresholds to measured silicon constants.
2. **Cold-DRAM micro-probe first (`~50–100` lines)**: Benchmark standalone cold-DRAM probes (`working set >= 3–4 × C_SLC`, `>= 30` serial-barrier medians). Keep only kernels with **`>= +10%–12%`** net gain and delete losing PSOs before opening a PR.
3. **Sublayer profiling & Apple10 4-layer zero-spill audit**: Profile GPU sublayers via `omlx_m5_hw_counter_probe` and run `python3 scripts/verify_apple10_sram_spills.py --all` (`<= 16 KiB` global TG SRAM, `<= 10 KiB` W4A8 TG SRAM, **`0 B` AGX register spills**, `MTL_SHADER_VALIDATION=1` clean).
4. **Submit the 5-file machine-readable evidence pack**: Attach `certification-evidence/<core-id>-<version>-<sku>/` containing `h0-capability.json`, `h1-calibration-<sku>.json`, `dim-a-f-bench.json`, `parity-report.json` (`0-ULP` + PPL + Multi-Needle NIAH), and `otool-audit.txt` (Apple system frameworks only + CTest output).

---

## Required Reading for Contributors & Agents

- **[Silicon-Squeeze Core-Authoring Skill](dim-guides/qwen-mxfp4-oq4e-silicon-squeeze-skill.md)** — Bare-silicon `MTLGPUFamilyApple10+` methodology ready to load into coding agents.
- **[Core Certification Standard](standards/core-certification-standard.md)** — Exact Gate 1–4 pass criteria, Provider SPI v2 contract, Roofline thresholds, and Tier 1 / Tier 2 certification rules.
- **[Apple M5 Series Optimization Playbook](silicon-guides/m5-series-optimization-playbook.md)** — `32 KiB` threadgroup occupancy math, unified-memory admission equations, and Base / Pro / Max / Ultra scaling.
