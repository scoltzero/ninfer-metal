**English** | [简体中文](i18n/zh-CN/microkernel-foundry.md) | [繁體中文](i18n/zh-TW/microkernel-foundry.md) | [日本語](i18n/ja/microkernel-foundry.md) | [한국어](i18n/ko/microkernel-foundry.md) | [Español](i18n/es/microkernel-foundry.md) | [Français](i18n/fr/microkernel-foundry.md) | [Deutsch](i18n/de/microkernel-foundry.md)

# Microkernel Foundry & Authoring Guidelines

`ninfer-metal` (`miv/`) delivers bare-silicon **Pure Metal 4 / NAX & Dual-ANE** inference on the Apple M5 series (`M5 / M5 Pro / M5 Max / M5 Ultra`, `MTLGPUFamilyApple10+`), **tailored around each model architecture and geometry** rather than forcing a one-size-fits-all kernel path.

**Microkernel Foundry** defines how human contributors and coding agents (Antigravity, Claude Code, Codex, and others) add or squeeze model architectures on top of the shared runtime substrate, `packer/`/`encoder/` tooling, `serve/` Rust SMG gateway, and certification suite.

---

## Architecture-Centric Taxonomy (Not Model-Family Names)

Models inside the same naming family often have fundamentally different compute graphs (for example, `Qwen3.6-35B-A3B` is `GDN + GQA + 256×8 MoE`, whereas `Qwen4-35B-A3B` adds `QSA` sparse attention, `4-Stream Hyper-Connections`, and `N-gram PLE`). Conversely, models sharing the same graph can still require physically isolated Metal kernels when hidden size, rank, or expert count alters Apple10 80-GPU wave occupancy (for example, `Qwen3.8-Flash-Next` at `H=2560, R=320, 512×10` vs `Qwen4-35B-A3B` at `H=2048, R=256, 256×8`).

| Architecture Class | Operator Topology | Core `miv/` Dispatch & Kernels | Representative Models | Status | Path |
|---|---|---|---|---|---|
| **Arch-1: Pure-Attention GQA + SwiGLU** | Full GQA (`head_dim` 64/128/256, optional QK-norm & output gate) + Dense/MoE SwiGLU (`2..256` experts) | `attention.cpp`, `mlp.cpp`, `moe.cpp` ↔ `attention_{nax_prefill,sage2,minference,affine4,split_kv}.metal`, `mlp.metal`, `moe.metal` | Qwen2.5 / Qwen3, Llama 3.x, Mistral / Mixtral | **Shipped** | Path A |
| **Arch-2: 3:1 GDN + GQA Hybrid** | 3 layers Gated DeltaNet + 1 layer Full GQA (Dense & `256×8` MoE) | `gdn.cpp`, `gdn_prefill.h`, `kv_arch_adapter.cpp` ↔ `gdn_{layer,chunk_nax,replay}.metal`, `w4a8_{nax,moe_nax}.metal` | **Qwen3.8-27B**, Qwen3.6, Qwen3.5 | **Shipped** | Path A |
| **Arch-3a: GDN + QSA + 4-Stream HC + PLE (`H=2560, R=320, 512×10`)** | 36L GDN + 12L QSA + 4-Stream HC + N-gram PLE + `512×10` MoE | `qwen4_forward_ops.h`, `qwen4_index.h`, `qwen4_ple.cpp`, `moe_nax.h` ↔ **`qwen4_hc_projection.metal`**, `qwen4_{hc_ple,qsa,moe11}.metal`, `moe_nax.metal` (`down_v2_r4`) | **Qwen3.8-Flash-Next** (`180B-A6.04B`) | **Shipped** (Geometry-Isolated) | Path A |
| **Arch-3b: GDN + QSA + 4-Stream HC + PLE (`H=2048, R=256, 256×8`)** | 30L GDN + 10L QSA + 4-Stream HC + N-gram PLE + `256×8` MoE | `qwen4_forward_ops.h`, `qwen4_mtp_ops.h`, `moe_nax.h` ↔ **`qwen4_hc_projection_h2048.metal`**, `moe_nax.metal` (`down_v2_r2_bt`, `M=9..64`), `qwen4_qsa.metal` | **Qwen4-35B-A3B** (`35B-A3B`) | **Shipped** (Geometry-Isolated) | Path A |
| **Arch-4: Multi-Head Latent Attention (MLA)** | Compressed latent KV (`c_kv + k_pe`) + custom MoE | `kv_arch_adapter.cpp` (`MlaLatentAdapter`) ↔ `mla_attention.metal` | DeepSeek V3 / R1 / V3.2 | Substrate Ready · Open for PRs | Path A / Path B |
| **Arch-S: Speculative Draft (`MTP` / `DFlash2`)** | Embedded `MTP` heads & block-diffusion `DFlash2` with upstream-aligned feature taps (`L_i+1` post-PLE vs 4-stream HC mean) | `mtp_forward.cpp`, `dflash2*.cpp`, `target_verify_gpu.cpp`, `spec_controller.h` ↔ `mtp_forward.metal`, `dflash2_program.metal`, `target_verify_gpu.metal` | `DFlash2` (`z-lab`, `RadixArk`, `incoai`) & Native `MTP` | **Shipped** | Path A |
| **Open Architectures** | GeGLU + Logit Softcap + Sliding Window, Mamba-2, custom sparse/MoE routers | Shared substrate + new architecture ops | Gemma 2/3/4, GLM-4/5, MiniMax | Open for PRs | Path A / Path B |

---

## Two Ways to Add or Update Microkernels

### Path A: Mainline Core Integration (Preferred)

Merge your architecture graph, `packer/`/`encoder/` rules, and architecture-specific Metal 4 kernels directly into `miv/` on top of the shared **`libomlx_m5_core_runtime`** substrate.

**Reused automatically from the shared substrate (`miv/` + `serve/` + `packer/` + `encoder/` + `miv-app/`):**
- Metal 4 runtime (`MetalContext`, `MTL4CommandQueue`, `< 2 GiB` Compute ICB, double-buffered `ar_pipe_[2]`, `Dual-ANE 2.0`, `24 MHz` hardware counters).
- Paged UMA & NVMe memory (`KvPagePool`, `SharedKvArenaPool`, `SharedPrefixCache`, `<think>` anchors, `UmaCheckpointPool`, `ActKV-Lite`, `KVMem`, `Dynamic YaRN`, `CacheBlend`).
- Tri-state NAX/QMV linear & decode primitives (`mivfp4`, `mxfp4`, `oq_nax_lane_v2`, `w4a8_nax`, `Sage2`, `MInference`, `gdn_chunk_nax`, dual-mode `LoRA`).
- Standalone `serve/` server (embedded Rust Shepherd Model Gateway `smg`, 9-harness compatibility, L3 canonical tool-turn `PostDecode` cache) and `MIV.app`.

**Licensing:** Path A mainline PRs link into `miv/` under **[GPL-3.0](../LICENSE)** (GPL-3.0, Apache-2.0, or MIT submissions accepted).

### Path B: Parallel Sidecar Microkernel (Provider SPI v2)

For experimental architectures, bespoke weight formats, or independent release cadences, ship an isolated sidecar bundle under:

```text
~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/
```

Expose an atomic `current` symlink with `provider.json` declaring `supported_topologies`, `supported_model_types`, `artifact_extensions`, and a bundled `converter` entrypoint. Standalone `serve/ninfer-metal-serve --providers-dir` discovers and hosts Path B sidecars alongside in-process `miv` over `AF_UNIX` SPI v2 under unified UMA arbitration. **Path B sidecars may use any license.**

---

## Mandatory Microkernel Authoring Rules (Unified with `m5-silicon-squeeze`)

Every Path A microkernel PR — whether authored by a human or a coding agent — must satisfy these 6 engineering contracts (full details in **[Core Certification Standard](standards/core-certification-standard.md)** and **[Apple M5 Optimization Playbook](silicon-guides/m5-series-optimization-playbook.md)**):

1. **Explicit Architecture + Geometry Gating & Physical Isolation**:
   - **Never** gate a specialized fast path on raw dimensions alone (e.g., `num_experts <= 256` or `E == 256 && K == 8`). Always combine explicit architecture flags and exact geometry (`config.is_qwen4_exp && num_experts == 256U && h == 2048U`).
   - When two models share an architecture family but require different GPU wave/register tiling, **physically isolate** the kernel into a dedicated file or suffix (e.g., `qwen4_hc_projection.metal` for `<2560, 320>` vs `qwen4_hc_projection_h2048.metal` for `<2048, 256>`) so proven models suffer zero regression.
   - Annotate every model-specific guard in shared core files with `// [MODEL:<ModelName>] <reason>` and update `plan_key_suffix()` whenever ICB graph structure changes.
2. **Apple10 Four-Layer `<= 16 KiB` SRAM & `0 B` Spill Gate**:
   - Run `python3 scripts/verify_apple10_sram_spills.py --build-dir build/release --all` on Apple10 silicon: global `<= 16.0 KiB` TG SRAM, high-occupancy `W4A8 / out64 / dv16_flex / ANE` `<= 10.0 KiB`, **`0 B` AGX register spills** (`icb=0` and `icb=1`), `MTLBinaryArchive` slice check, and `MTL_SHADER_VALIDATION=1` clean.
3. **Cold-DRAM Micro-Probe First & Zero Dead Code**:
   - Validate new operator families in a `~50–100`-line cold-DRAM micro-probe (`working set >= 3–4 × C_SLC`, `>= 30` serial-barrier medians) before expanding templates. Keep only net winners (`>= +10%–12%` or clear top-end gain with `0 B` spill) and physically delete losing PSOs before merge.
4. **`RowExactPortableV1` Numeric Policy Gate**:
   - Any fast block/NAX kernel that alters BF16 floating-point accumulation order (e.g., `M >= 9` bucketed `moe_nax`) must fall back to the `T=1`-consistent `RowExact` / `M <= 8` kernel when `LinearNumericPolicy::RowExactPortableV1` is active.
5. **Align Target Artifact & Reference Oracle First**:
   - Inspect the real `.miv` manifest (`format`, `layout`, `input_transform`) before tuning. Validate `MIVFP4e` kernels against BF16 mathematical semantics, dual-run `0-bit` SHA-256 determinism, and long-context PPL/Passkey — never distort `MIVFP4e` to chase community `oQ4e`/`affine4` rounding quirks.
6. **Hardware-First Calibration & Evidence Pack**:
   - Normalize thresholds against Stage B `H0/H1` silicon constants (`B_DRAM`, `C_SLC`, `P_NAX,BF16`, `P_NAX,I8`), verify `T=1 vs T=64` parity on real text immediately after transcoding, and attach the machine-readable certification evidence pack.

---

## Cross-Agent Squeezing Skill & Required Reading

The full end-to-end model bring-up, one-shot `MIVFP4e` encoding, and roofline squeezing workflow is packaged as a **universal, agent-agnostic skill** automatically discoverable by **Antigravity, Claude Code, Codex, and any standard Agent-Skills runner**:

- **Canonical Cross-Agent Skill**: [`skills/m5-silicon-squeeze/SKILL.md`](../skills/m5-silicon-squeeze/SKILL.md) *(symlinked in parallel at `.agents/skills/m5-silicon-squeeze`, `.claude/skills/m5-silicon-squeeze`, and `.codex/skills/m5-silicon-squeeze`)*
- **[Apple M5 Series Optimization Playbook (v3.0)](silicon-guides/m5-series-optimization-playbook.md)** — The unified 18 Apple10 hardware laws, 8-SKU tuning matrix, UMA admission model, and real-silicon troubleshooting guide.
- **[Core Certification Standard (v3.0)](standards/core-certification-standard.md)** — Mandatory Gate 1–4 acceptance criteria, Provider SPI v2 contract, and evidence pack schema.
- **[Architecture & File-to-Kernel Map](architecture.md)** — Complete mapping of every `miv/src/` dispatcher and all 57 `miv/kernels/*.metal` shaders across architectures and releases (`v0.0.1 → v0.1.0 → v0.2.0`).
