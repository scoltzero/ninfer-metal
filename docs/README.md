# Documentation Index

Current release: **`ninfer-metal` `miv-v0.05` + KV Acceleration (`ActKV-Lite` / `KVMem`) & `512K / 1M` Ultra-Long Context** (`codename: miv` · `core_abi: 1` · `protocol_version: 2`, standalone deliverables `miv/`, `serve/`, `packer/`, `encoder/`, and `miv-app/`; legacy `omlx-extend` archived in `archive/omlx-extend-final`).

All primary user-facing guides (`README`, `oMLX-extend` Visual Guide, Getting Started, Architecture, Microkernel Foundry, `miv-v0.05` Release Notes, and Roadmap) ship in **8 languages**: English at the canonical paths below, plus mirrors under `docs/i18n/<lang>/` for `zh-CN`, `zh-TW`, `ja`, `ko`, `es`, `fr`, and `de`:

[English](../README.md) | [简体中文](i18n/zh-CN/README.md) | [繁體中文](i18n/zh-TW/README.md) | [日本語](i18n/ja/README.md) | [한국어](i18n/ko/README.md) | [Español](i18n/es/README.md) | [Français](i18n/fr/README.md) | [Deutsch](i18n/de/README.md)

---

## Product Entrypoints (Root Directories)

| Product | Directory Guide |
|---|---|
| **MIV Core Runtime** | [`miv/README.md`](../miv/README.md) |
| **Standalone OpenAI Server** | [`serve/README.md`](../serve/README.md) |
| **Standalone `MIV.app`** | [`miv-app/README.md`](../miv-app/README.md) |
| **Packer & Detector** | [`packer/README.md`](../packer/README.md) |
| **MIVFP4 / MIVFP4e Encoder** | [`encoder/README.md`](../encoder/README.md) |

---

## User Guides

| Document | Summary |
|---|---|
| **[Getting Started & Config](getting-started.md)** | Prerequisites, zero-MLX CMake build (`miv/` + `serve/`), `packer/` & `encoder/` CLI, `MIV.app` build & KV Acceleration (`256K/512K/1M`) presets, complete 15-key `kv_accel_*` / `rope_scaling_*` TOML/CLI/Env table, `/v1/models`·`/health`·`/metrics` observability, and low-level CLI/daemon usage |
| **[Architecture & Coexistence](architecture.md)** | Standalone `miv/` + `serve/` + `miv-app/` architecture, UMA 2-tier `ActKV-Lite` + `KVMem` + decoupled streaming pool, tiered `Dynamic YaRN` & 48-bit `2π` RoPE, tri-state Metal 4 NAX + Dual-ANE 2.0 core, and Provider SPI v2 |
| **[`ninfer-metal.toml`](../serve/config/ninfer-metal.toml)** & **[`.example`](../serve/config/ninfer-metal.toml.example)** | Ready-to-run default config and full commented reference (incl. `[engine]`, per-model `[models."<id>"]`, and `[[models]]` KV acceleration & Dynamic YaRN options) |
| **[Legacy `oMLX-extend` Visual Guide](omlx-extend-guide.md)** | Historical 5-step screenshot walkthrough of the archived `oMLX-extend` host layer |

---

## Microkernel Foundry & Certification

| Document | Summary |
|---|---|
| **[Microkernel Foundry](microkernel-foundry.md)** | Open contributor hub for adding new M5+ model-family microkernels (DeepSeek MLA, Gemma, GLM, MiniMax) via Path A shared substrate PRs or Path B parallel sidecars |
| **[Silicon-Squeeze Core-Authoring Skill](dim-guides/qwen-mxfp4-oq4e-silicon-squeeze-skill.md)** | *(ZH)* Bare-silicon `MTLGPUFamilyApple10+` methodology: `H0/H1` calibration, `50`-line cold-DRAM probes, zero-spill NAX/ICB, `< 10 s` `24 MHz` profiling |
| **[Core Certification Standard](standards/core-certification-standard.md)** | *(ZH)* Mandatory Gate 1–4 acceptance rules (SPI v2, Roofline discipline, Dim A–F clean-room matrix, 5-file evidence pack, C1–C6 sign-off) |

---

## Releases, Benchmarks & Roadmap

| Document | Summary |
|---|---|
| **[KV Acceleration (`ActKV-Lite` / `KVMem`) & `512K / 1M` Benchmarks](benchmarks/kv_accel_512k_1m_benchmarks.md)** | Verified M5 Ultra (`Qwen3.8-27B-MIVFP4e`, 64K / 128K / 512K / 1M + multi-session NVMe, `36/36` NIAH) & 16 GiB M4 (`Qwen3.5-0.8B`, 524K `78.8×` decoupled streaming, `48.9×` NVMe TTFT), Apple10 SRAM/zero-spill audit, and architecture adapter matrix |
| **[`miv-v0.05` Release Notes](releases/miv-v0.05-changelog.md)** | Phase 3.1 `1K–256K` prefill charts & matrix (`3.26×` 256K), `mivfp4`/`mivfp4e` + Dual-ANE 2.0, `MIV.app`, and full audits |
| **[Phase 3.1 `1K–256K` Acceptance Matrix](benchmarks/m5ultra_phase3_1_256k_acceptance.md)** | Physical 80-GPU M5 Ultra cold prefill matrix, sublayer TFLOPS breakdown, `15/15` metallib zero-spill audit, and `192/192` Multi-Needle NIAH |
| **[`miv-v0.02` Release Notes](releases/miv-v0.02-changelog.md)** & **[`miv-v0.01` Release Notes](releases/miv-v0.01-changelog.md)** | Historical baseline releases (`mix1–mix4`, Split-KV / Flash-NAX defaults, Dim A–F baseline) |
| **[Roadmap](roadmap/README.md)** | Planned milestones beyond `miv-v0.01` (`mivfp4/mivfp4e` + Dual-ANE 2.0, `KVMem-UMA + ActKV`, `libninfer_metal_substrate`, new model families) |
| **[`v0.05` `mivfp4` / `mivfp4e` & Dual-ANE 2.0 Spec](roadmap/v0.05-mivfp4-native-plan.md)** | *(ZH)* Hardware-first `4.50 bpw` dual-codebook encoding, SpinQuant + Simulated-A8 `MACaQ`, Canonical Pad-on-Pack v2.1, tri-state NAX/QMV kernels, and Dual-ANE 2.0 |
| **[`v0.02+` KVMem-UMA & ActKV Plan](roadmap/v0.02-kvmem-actkv-plan.md)** | *(ZH)* Detailed engineering spec and Verification Gates V1–V6 for `256K → 1M+` agent workspaces and NVMe / token-level ActKV |

---

## Hardware Guides & Foundations

| Document | Summary |
|---|---|
| **[Foundations Index](foundations/README.md)** | *(ZH)* Reading guide to permanent Apple M5 porting foundations |
| **[M5 Ultra Porting Foundations](foundations/m5-ultra-porting-foundations.md)** | *(ZH)* Apple M5 Ultra hardware invariants, RTX 5090 vs Apple10 architectural differences, and six-step porting checklist |
| **[Hardware & Software Boundaries v1](foundations/hardware-software-boundaries-v1.md)** | *(ZH)* 64-GPU 96 GiB & 80-GPU 256 GiB C01–C13 boundaries, NInfer subsystem mapping, and cross-hardware benchmarking rules |
| **[Apple M5 Series Optimization Playbook](silicon-guides/m5-series-optimization-playbook.md)** | *(ZH)* `32 KiB` threadgroup occupancy formulas, UMA admission math, and Base / Pro / Max / Ultra tuning matrix |
| **[Qwen3.8-27B oQ4e Quantization Analysis](quantization.md)** | *(ZH)* Mixed 4-bit / 5-bit `g64` affine tensor inventory and checkpoint geometry |
| **[NAX–ANE Crossover Model v0](nax-ane-crossover-model-v0.md)** | *(ZH)* Analytical model for GPU NAX vs standalone ANE dispatch crossover |

---

## Backend Specifications & SKU Calibrations (`docs/backend/`)

Full overview in **[`backend/README.md`](backend/README.md)**:

- **Architecture & Contracts**: [`ninfer-m5-porting-architecture-v2.md`](backend/ninfer-m5-porting-architecture-v2.md) · [`artifact-format-v1.md`](backend/artifact-format-v1.md) · [`dispatch-contract-v1.md`](backend/dispatch-contract-v1.md) · [`quantization-kernel-strategy-v1.md`](backend/quantization-kernel-strategy-v1.md) · [`qwen36-format-extension-v1.md`](backend/qwen36-format-extension-v1.md)
- **Distribution & Sources**: [`omlx-provider-dmg-roadmap-v1.md`](backend/omlx-provider-dmg-roadmap-v1.md) · [`reference-sources.md`](backend/reference-sources.md)
- **Measured SKU Calibrations**: [`apple-m5-ultra-64gpu.json`](backend/silicon-calibrations/apple-m5-ultra-64gpu.json) · [`apple-m5-ultra-80gpu.json`](backend/silicon-calibrations/apple-m5-ultra-80gpu.json)
- **Static Dispatch & Benchmark Schemas**: [`m5-static-dispatch-table-apple-m5-ultra-64gpu-v1.json`](backend/m5-static-dispatch-table-apple-m5-ultra-64gpu-v1.json) · [`route-candidate-catalog-v1.json`](backend/route-candidate-catalog-v1.json) · [`tensorfold-benchmark-recipe-v1.json`](backend/tensorfold-benchmark-recipe-v1.json)

---

[Back to Repository Root](../README.md)
