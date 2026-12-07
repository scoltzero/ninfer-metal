**English** | [简体中文](i18n/zh-CN/architecture.md) | [繁體中文](i18n/zh-TW/architecture.md) | [日本語](i18n/ja/architecture.md) | [한국어](i18n/ko/architecture.md) | [Español](i18n/es/architecture.md) | [Français](i18n/fr/architecture.md) | [Deutsch](i18n/de/architecture.md)

# Architecture, Microkernel Map & Version Evolution

`ninfer-metal` is organized into **five active standalone deliverables** — **`miv/`**, **`serve/`**, **`packer/`**, **`encoder/`**, and **`miv-app/`** (legacy `omlx-extend/` archived in `archive/omlx-extend-final`) — converging onto a single-copy `.miv` v2/v2.1 weight format and a pure C++20 / Objective-C++ / Metal 4 NAX & Dual-ANE runtime (`libomlx_m5_core_runtime.a`) tailored to each model architecture and geometry.

---

## 1. System Topology (`miv/` + SMG `serve/` + `miv-app/` + SPI v2)

```mermaid
flowchart LR
    subgraph Prep["Offline Weight Tooling (Python)"]
        Packer["packer/m5_artifact.py<br/>2-Layer Detector · NAX Pre-Tile<br/>MXFP4/NVFP4 Lossless Transcode"]
        Encoder["encoder/m5_mivfp4_quantize.py<br/>SpinQuant · AWQ · FWHT-64<br/>GPTQ/LDLQ · Sim-A8 MACaQ"]
    end

    subgraph Desktop["Standalone Desktop (miv-app/)"]
        MivApp["MIV.app (SwiftUI macOS)<br/>Bundled Core · KV Accel UI<br/>Quant Studio · Harness Profiles"]
    end

    subgraph ServeHost["Standalone Server (serve/)"]
        Serve["ninfer-metal-serve<br/>Embedded Rust SMG Gateway<br/>OpenAI + Anthropic · 9-Harness<br/>L3 Canonical Tool-Turn Cache"]
        MultiHost["MultiModelHost + ProviderRegistry<br/>O(1) routing · UMA cap · gpu_contended"]
        InProc["LocalEngineBackend (inproc)"]
        UdsClient["UdsSidecarBackend (SPI v2)"]
    end

    subgraph Core["MIV Core (miv/ · Zero MLX · Zero Python)"]
        Daemon["mseries_backendd<br/>AF_UNIX NDJSON RPC v2"]
        Runtime["libomlx_m5_core_runtime.a<br/>Architecture & Geometry-Isolated Metal 4 NAX<br/>Dual-ANE 2.0 · ActKV-Lite · KVMem · YaRN 1M"]
    end

    subgraph PathB["Path B Microkernels (Providers/*/current/provider.json)"]
        SidecarB["External SPI v2 Daemons<br/>(MLA / Gemma / custom cores)"]
    end

    Packer -- ".miv v2/v2.1" --> Runtime
    Encoder -- "MIVFP4 / MIVFP4e" --> Packer
    MivApp -- "HTTP/SSE + Local Tools" --> Serve
    Serve --> MultiHost
    MultiHost --> InProc --> Runtime
    MultiHost --> UdsClient -- "AF_UNIX SPI v2" --> SidecarB
    Daemon --> Runtime
```

---

## 2. Architecture Evolution (`v0.0.1` → `v0.1.0` → `v0.2.0`)

| Release | Architectural Milestone | Added Microkernels & System Capabilities |
|---|---|---|
| **`v0.0.1`**<br>*(2026-11)* | Bare-metal Metal 4 NAX substrate + **Arch-2 (3:1 GDN + GQA)** | Zero-Python/zero-MLX C++20 runtime; `MXFP4` / `oQ` coalesced `SIMD QMV`; `W4A16` `0-ULP` speculative verify; `< 2 GiB` Compute ICB; `affine4_g128` 2-SG Split-KV; Native `MTP` & `DFlash2`; initial `oMLX-extend` Provider SPI v2 coexistence |
| **`v0.1.0`**<br>*(2026-11)* | Standalone decoupling + **Arch-1 (Universal Pure-GQA Dense/MoE)** + **1M 2-Tier Memory** | Custom **`MIVFP4` / `MIVFP4e`** 5-stage offline encoder; `INT8×INT8` `W4A8` (`174.9 TF`) + `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0; `ActKV-Lite + KVMem + Dynamic YaRN` 512K/1M decoupled pool; `Arch-4` MLA adapter substrate; standalone `MIV.app` & `ninfer-metal-serve` (`oMLX-extend` archived); repo-wide 4-layer `<= 16 KiB` SRAM / `0 B` AGX spill CI audit |
| **`v0.2.0`**<br>*(Current Mainline)* | **Arch-3 (GDN + QSA + 4-Stream HC + N-gram PLE)** + **Geometry Isolation** + **SMG Rust Gateway** | Physical geometry isolation for **`Arch-3a` (`Qwen3.8-Flash-Next`, `H=2560, R=320, 512×10`)** and **`Arch-3b` (`Qwen4-35B-A3B`, `H=2048, R=256, 256×8`)** (`qwen4_hc_projection.metal` vs `qwen4_hc_projection_h2048.metal`, `M<=8` vs `M=9..64` bucketed `moe_nax`, dual-route `DFlash2` taps, `mmap` parallel PLE staging); embedded Rust **Shepherd Model Gateway (`smg`)** with 9-harness compatibility & L3 canonical tool-turn `PostDecode` caching (legacy `cpp-httplib` preserved unlinked under `serve/legacy/`) |

---

## 3. Complete Architecture-to-File & Microkernel Catalog

Rather than grouping by marketing model names, `miv/` organizes C++ dispatchers (`miv/src/`) and all **57 Metal shaders (`miv/kernels/`)** by **compute architecture and hardware geometry**:

### 3.1 Shared Metal 4 NAX, Memory & Runtime Substrate (All Architectures)

| Role | `miv/src/` Host Files | `miv/kernels/` Shaders & Headers |
|---|---|---|
| **Metal 4 Runtime, ICB & Telemetry** | `metal.mm`, `engine.cpp`, `native_backend.cpp`, `qwen_forward.cpp`, `qwen_program.cpp`, `qwen_memory.cpp`, `program.cpp`, `layer_schedule.cpp`, `dispatch.cpp`, `bounded_batch.cpp`, `execution_contract.cpp`, `capability.cpp`, `hw_counters.mm`, `gpu_arbiter.cpp`, `uma_memory_arbiter.cpp`, `memory_plan.cpp`, `topology_profile.cpp`, `model_config.cpp`, `artifact.cpp`, `safetensors.cpp`, `materialization.cpp`, `p11_tensor_view.cpp`, `state.cpp`, `round_cost.h`, `silicon_tuning.h` | `common_math.h`, `fp4_codec.h`, `fwht64.h`, `rope_yarn_common.h`, `icb_canary.metal`, `smoke.metal`, `bounded_batch.metal`, `qwen_ar.metal`, `qwen_forward.metal` |
| **Tri-State Linear Primitives (`T=1` QMV / `T=2..16` W4A16 / `T>=32` W4A8)** | `qmv.cpp`, `qmm_small_t.cpp`, `qmm_broad.cpp`, `projection.cpp`, `affine_lane.cpp`, `mxfp4_small_t.cpp`, `quantization.cpp`, `normalization.cpp`, `activation.cpp`, `vocab.cpp`, `position_sampling.cpp`, `w4a8_nax.h`, `w4a4_nax.h`, `affine_nax_cache.h`, `mxfp4_nax_cache.h`, `bf16_nax.h`, `nax_common.h`, `spinquant_r1_cache.h`, `reference.cpp` | `row_exact.metal`, `qmv_t1.metal`, `qmm_small_t.metal`, `qmm_broad.metal`, `quantized_matrix.metal`, `affine_lane.metal`, `affine_nax.metal`, `mxfp4_small_t.metal`, `mxfp4_nax.metal`, `mxfp4_tensorops.metal`, `bf16_nax.metal`, `w4a8_nax.metal`, `w4a4_nax.metal`, `p11_fp4_native.metal`, `rmsnorm_projection.metal`, `vocab.metal`, `position_sampling.metal`, `position_sampling_shared.h`, `reference_qmm.metal`, `nax_qmm_smoke.metal` |
| **Paged KV, Prefix Cache, `ActKV-Lite` / `KVMem`, `CacheBlend`, `LoRA` & Dual-ANE 2.0** | `kv_page_pool.cpp`, `kv_arch_adapter.cpp`, `shared_prefix_cache.h`, `actkv_manager.cpp`, `nvme_kv_tier.cpp`, `chunk_blend_cache.cpp`, `lora.cpp`, `ane/` (`ane_dual_offload.mm`) | `attention_page_score.metal`, `cache_blend.metal`, `lora.metal`, `ane_pack_unpack.metal` |

### 3.2 Architecture-Specific & Geometry-Isolated Microkernels

| Architecture | Representative Models | `miv/src/` Dispatchers | `miv/kernels/` Shaders | Specialization & Isolation Notes |
|---|---|---|---|---|
| **Arch-1: Pure-Attention GQA + SwiGLU** *(Dense & MoE)* | Qwen2.5 / Qwen3, Llama 3.x, Mistral / Mixtral | `attention.cpp`, `attention_nax.h`, `attention_sage2.h`, `mlp.cpp`, `moe.cpp`, `moe_nax.h` | `attention_nax_prefill.metal`, `attention_sage2.metal`, `attention_minference.metal`, `attention_affine4.metal`, `attention_split_kv.metal`, `attention_exact.metal`, `attention_contiguous_control.metal`, `attention_postprocess.metal`, `mlp.metal`, `moe.metal`, `moe_nax.metal`, `w4a8_moe_nax.metal`, `w4a4_moe_nax.metal` | Generalized `head_dim` 64/128/256, optional QK-norm & output gate, `2..256` experts; `PureFullAttentionAdapter` |
| **Arch-2: 3:1 GDN + GQA Hybrid** *(Dense & `256×8` MoE)* | **Qwen3.8-27B**, Qwen3.6 (27B / 35B-A3B), Qwen3.5 | `gdn.cpp`, `gdn_prefill.h`, `kv_arch_adapter.cpp` (`HybridGdnFullAttnAdapter`) + Arch-1 stack | `gdn_layer.metal`, `gdn_chunk_nax.metal`, `gdn_replay.metal`, `gdn_candidate_io.metal`, `gdn_candidate_io.h`, `gdn_prefill_candidates.metal` | WY-form `dv16_flex_c64` (`9.0 KiB`, zero tail-waves across all M5 SKUs); FP32/FP16 GDN state (BF16 forbidden); GDN layers exempt from KV eviction and archived via `uma_slab` |
| **Arch-3a: GDN + QSA + 4-Stream HC + PLE (`H=2560, R=320, 512×10`)** | **Qwen3.8-Flash-Next** (`180B-A6.04B`) | `qwen4_forward_ops.h`, `qwen4_mtp_ops.h`, `qwen4_index.h`, `qwen4_ple.cpp`, `moe_nax.h` | **`qwen4_hc_projection.metal`** *(dedicated `<2560, 320>`)*, `qwen4_hc_ple.metal`, `qwen4_qsa.metal`, `qwen4_moe11.metal`, `moe_nax.metal` (`down_v2_r4` 640-TG), `gdn_chunk_nax.metal` | Dedicated zero-regression `<2560, 320>` HC kernels (`MAX_ROWS=8` Verify, `(p.flags & 2u)` `inj_nax_v2`), 2-pass QSA indexer + `a8` reuse, `down_v2_r4` (640-TG, 68 GPR), 2-slot parallel `mmap` PLE staging, 4-stream HC mean DFlash2 capture |
| **Arch-3b: GDN + QSA + 4-Stream HC + PLE (`H=2048, R=256, 256×8`)** | **Qwen4-35B-A3B** (`35B-A3B`) | `qwen4_forward_ops.h`, `qwen4_mtp_ops.h`, `qwen4_index.h`, `qwen4_ple.cpp`, `moe_nax.h` | **`qwen4_hc_projection_h2048.metal`** *(physically isolated `<2048, 256>` 80-TG)*, `qwen4_hc_ple.metal`, `qwen4_qsa.metal` (BF16 1L MTP `dot_qk`), `moe_nax.metal` (`down_v2_r2_bt`, `M=9..64` bucketed + `0-ULP` inline route scale) | Physically isolated `_h2048` 80-TG HC kernels (`t <= 64` 8-row `bt`), exact `(num_experts == 256 && h == 2048)` gating for `M<=8` vs `M=9..64` MoE split + `RowExactPortableV1` fallback, SpecForge `L_i+1` post-PLE DFlash2 tap |
| **Arch-4: MLA Latent Attention** | DeepSeek V3 / R1 / V3.2 *(open for full PR)* | `kv_arch_adapter.cpp` (`MlaLatentAdapter`) | `mla_attention.metal` | 64-token paged `c_kv + k_pe` latent KV adapter & attention shader substrate |
| **Arch-S: Speculative Draft (`MTP` & `DFlash2`)** | Embedded `MTP`; `z-lab`, `RadixArk` & `incoai` `DFlash2` | `mtp_forward.cpp`, `dflash2.cpp`, `dflash2_program.cpp`, `dflash_forward.cpp`, `target_verify_gpu.cpp`, `spec_controller.h` | `mtp_forward.metal`, `dflash2_program.metal`, `dflash_forward.metal`, `target_verify_gpu.metal` | Zero-readback `position_coupled_v1` verify, 8-SG `DFlash2` draft attention (`BF16` draft KV, auto-skips embedded MTP to save UMA), upstream-aligned Qwen4 taps, `> 256K` YaRN local re-anchoring |

---

## 4. Offline Weight Pipeline (`packer/` + `encoder/`)

- **`packer/m5_artifact.py`**: `< 5 ms` header-only two-layer compatibility detector (`inspect-source`), VLM vision/audio tower separation (`ModelComponent::vision` at `0 B` text-mode UMA overhead), single-copy NAX lane/tile packing (`.miv` v2/v2.1), and lossless `MXFP4` / `NVFP4` → `mivfp4_e2m1` transcoding.
- **`encoder/m5_mivfp4_quantize.py`**: 5-stage hardware-co-designed offline quantizer (`BF16 / FP16 / FP8` → **`MIVFP4e`** / `MIVFP4`): SpinQuant $R_1/R_2$ (absorbed synchronously into `DFlash2.fc` / `MTP.fc`) → AWQ/DuQuant smoothing → Canonical Pad-on-Pack (`K % 64 == 0`) + `FWHT-64` → GPTQ/LDLQ → Simulated-A8 `MACaQ`, with coupled Qwen4 HC `(down, up)` Q8 fallback and `[oq_requant_forbidden]` protection.

---

## 5. UMA 2-Tier KV Acceleration (`ActKV-Lite` + `KVMem`) & `512K / 1M` Dynamic YaRN

On Apple Silicon unified memory, `miv/` implements a **strictly 2-tier KV hierarchy (`Tier 1: MTLStorageModeShared UMA Budget B + Reserve R <-> Tier 2: NVMe SSD`)** with zero redundant VRAM ↔ HostRAM copy tier:

- **Architecture Adapters (`miv/include/omlx_m5/kv_accel.h`)**: `PureFullAttentionAdapter` (`full_attention`), `HybridGdnFullAttnAdapter` (`hybrid_gdn_full_attn` — GDN layers exempt from eviction and archived atomically as `uma_slab` checkpoints), and `MlaLatentAdapter` (`mla_latent`).
- **Decoupled Logical vs Physical Pool**: Separates monotonic `logical_rope_tokens` from resident `active_kv_tokens` and `kv_physical_pool_pages` from `kv_logical_max_pages`, preserving the Post-RoPE key storage invariant across eviction, compaction, and NVMe recall.
- **`ActKV-Lite` + `KVMem`**: GPU 40-row observation-window page scoring (`attention_page_score.metal`, `0 B` spill), decaying-peak LRFU, protected sink/tail pages, CRC32-verified NVMe session offload, and multi-threaded ARM NEON SDOT Quest cold-page recall at safe boundaries (forbidden during `DraftVerifyInProgress`).
- **Tiered `Dynamic YaRN` (`miv/kernels/rope_yarn_common.h`)**: `<= orig_max` forced `1.0×` lossless (`0-ULP` parity with `off`), `2.0×` at `512K`, `4.0×` at `1M`; 48-bit float-float `inv_freq / (2π)` reduction immune to `-ffast-math` past 1M tokens; 64-bit `rope_scaling_tier_hash` cache isolation; YaRN inheritance on `MTP` and `> 256K` local sliding-window re-anchoring on `DFlash2`.

---

## 6. Standalone Server (`serve/`) & Desktop App (`miv-app/`)

- **`serve/ninfer-metal-serve`**: Links `libomlx_m5_core_runtime.a` directly with embedded Rust **Shepherd Model Gateway (`smg`)**, OpenAI Chat/Completions + Anthropic Messages APIs, 9-harness agent compatibility (Claude Code, Codex, etc.), `llama-jinja` templates, `<think>` & `<tool_call>` streaming decorators, unified L3 canonical tool-turn `PostDecode` caching, `/v1/models`·`/health`·`/metrics` observability, and simultaneous Path B SPI v2 sidecar hosting. The original pure C++ `cpp-httplib` server is preserved unlinked under `serve/legacy/`.
- **`miv-app/` (`MIV.app`)**: Native SwiftUI macOS desktop app bundling `ninfer-metal-serve`, precompiled `.metallib` shaders, relocatable Python model tools, `MIVFP4e` quantization studio, per-model KV Acceleration (`256K/512K/1M`) presets, and one-click client harness config generators.

---

## Deep-Dive References

- **[Apple M5 Series Optimization Playbook (v3.0)](silicon-guides/m5-series-optimization-playbook.md)** · **[Cross-Agent Squeezing Skill (`skills/m5-silicon-squeeze`)](../skills/m5-silicon-squeeze/SKILL.md)**
- **[Microkernel Foundry & Authoring Guidelines](microkernel-foundry.md)** · **[Core Certification Standard (v3.0)](standards/core-certification-standard.md)**
- **[Getting Started & Configuration](getting-started.md)** · **[Interactive Benchmark Dashboard](benchmarks/dashboard.html)**
