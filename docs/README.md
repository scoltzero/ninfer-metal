# Documentation Index

Current release badge: **`v0.1.0`** *(mainline `v0.2.0` features — Qwen4 `Arch-3a/3b` geometry-isolated microkernels & embedded Rust SMG gateway — live on `main` ahead of v0.2.0 benchmark & release tag)*.

Primary user-facing guides ship in **8 languages** (English canonical paths + `docs/i18n/<lang>/`; English and Simplified Chinese are updated first for `v0.2.0`, with the remaining 6 locales synced after the 3-way benchmark pass):

[English](../README.md) | [简体中文](i18n/zh-CN/README.md) | [繁體中文](i18n/zh-TW/README.md) | [日本語](i18n/ja/README.md) | [한국어](i18n/ko/README.md) | [Español](i18n/es/README.md) | [Français](i18n/fr/README.md) | [Deutsch](i18n/de/README.md)

---

## Product Entrypoints

| Product | Directory Guide |
|---|---|
| **MIV Core Runtime (`miv/`)** | [`miv/README.md`](../miv/README.md) |
| **Standalone Server (`serve/`, Embedded Rust SMG)** | [`serve/README.md`](../serve/README.md) |
| **Standalone macOS App (`miv-app/`)** | [`miv-app/README.md`](../miv-app/README.md) |
| **Packer & Detector (`packer/`)** | [`packer/README.md`](../packer/README.md) |
| **MIVFP4 / MIVFP4e Encoder (`encoder/`)** | [`encoder/README.md`](../encoder/README.md) |

---

## User Guides

| Document | Summary |
|---|---|
| **[Getting Started & Configuration](getting-started.md)** | Prerequisites, zero-MLX CMake build, `packer/` & `encoder/` usage, **SpinQuant $R_1$ DFlash2 pairing rules**, SMG `serve/` & `MIV.app` setup, complete 15-key `kv_accel_*` / `rope_scaling_*` TOML/CLI/Env table, and low-level CLI/daemon usage |
| **[Architecture, Microkernel Map & Evolution](architecture.md)** | Full `miv/src/` & 57 `miv/kernels/*.metal` mapping by compute architecture (`Arch-1`–`Arch-4`, `Arch-S`), `v0.0.1 → v0.1.0 → v0.2.0` evolution, UMA 2-tier `ActKV-Lite` + `KVMem` + `Dynamic YaRN`, and SMG server topology |
| **[`ninfer-metal.toml`](../serve/config/ninfer-metal.toml)** & **[`.example`](../serve/config/ninfer-metal.toml.example)** | Ready-to-run defaults and full commented reference |
| **[Legacy `oMLX-extend` Visual Guide](omlx-extend-guide.md)** | Historical walkthrough of the archived `oMLX-extend` host layer |

---

## Microkernel Authoring, Cross-Agent Skill & Hardware Laws

| Document / Skill | Summary |
|---|---|
| **[Microkernel Foundry & Authoring Guidelines](microkernel-foundry.md)** | Architecture-centric taxonomy, Path A mainline vs Path B SPI v2 sidecar, and 6 mandatory microkernel contracts |
| **[Cross-Agent Squeezing Skill (`skills/m5-silicon-squeeze`)](../skills/m5-silicon-squeeze/SKILL.md)** | Universal agent-agnostic skill symlinked at `.agents/skills/`, `.claude/skills/`, and `.codex/skills/` for Antigravity, Claude Code, Codex, and any standard Agent-Skills runner |
| **[Apple M5 Series Optimization Playbook (v3.0)](silicon-guides/m5-series-optimization-playbook.md)** | Single source of truth for all 18 Apple10 physical laws, `<= 16 KiB` / `<= 10 KiB` SRAM caps, `0 B` spill CI audit, 8-SKU tuning matrix, and real-silicon troubleshooting |
| **[Core Certification Standard (v3.0)](standards/core-certification-standard.md)** | Mandatory Gate 1–4 acceptance rules (incl. Gate 2.8 architecture/geometry isolation, `RowExact` fallback, and reference oracle alignment) |
| **[Historical Phase 1–3.1 Microkernel Skill Reference](dim-guides/qwen-mxfp4-oq4e-silicon-squeeze-skill.md)** | Detailed Phase 1–3.1 microkernel examples (superseded by `skills/m5-silicon-squeeze/`) |

---

## Benchmarks, Releases & Foundations

| Document | Summary |
|---|---|
| **[Interactive Benchmark Dashboard](benchmarks/dashboard.html)** | Zero-dependency EN/中文 Light/Dark interactive benchmark dashboard (3 primary models × 3 engine groups × 4 harness workloads + historical v0.1.0 archive) |
| **[KV Acceleration & `512K / 1M` Benchmarks](benchmarks/kv_accel_512k_1m_benchmarks.md)** | M5 Ultra (`Qwen3.8-27B-MIVFP4e`) and 16 GiB M4 (`Qwen3.5-0.8B`) long-context verification |
| **[Release Notes (`miv-v0.05` / `v0.02` / `v0.01`)](releases/miv-v0.05-changelog.md)** | Historical changelogs & acceptance matrices |
| **[Hardware Foundations & SKU Calibrations](foundations/README.md)** | Permanent Apple M5 porting notes, `64-GPU`/`80-GPU` calibration JSONs (`docs/backend/`), and [`quantization.md`](quantization.md) |

---

[Back to Repository Root](../README.md)
