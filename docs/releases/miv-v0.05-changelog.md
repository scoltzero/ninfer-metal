**English** | [简体中文](../i18n/zh-CN/miv-v0.05-changelog.md) | [繁體中文](../i18n/zh-TW/miv-v0.05-changelog.md) | [日本語](../i18n/ja/miv-v0.05-changelog.md) | [한국어](../i18n/ko/miv-v0.05-changelog.md) | [Español](../i18n/es/miv-v0.05-changelog.md) | [Français](../i18n/fr/miv-v0.05-changelog.md) | [Deutsch](../i18n/de/miv-v0.05-changelog.md)

# `ninfer-metal` `miv-v0.05` Release Notes

> **Core & Server**: `ninfer-metal` `miv-v0.05` (`codename: miv` · `core_abi: 1` · `protocol_version: 2`)
> **Standalone Desktop**: `MIV.app` (`miv-app/`, SwiftUI macOS app bundling `ninfer-metal-serve`, model tools, quantization studio, and benchmarks)
> **Companion Host**: `oMLX-extend` (`omlx-extend/` over `jundot/omlx` `v0.8.4`)
> **Target Platform**: Apple M5 / M5 Pro / M5 Max / M5 Ultra (`MTLGPUFamilyApple10+` + Dual-ANE), macOS 27+

`miv-v0.05` brings together the **Phase 3.1 `1K–256K` Prefill Acceleration stack** (`3.26×` faster `256K` TTFT, `150–167 TF` live NAX sublayers, `0 B` spills, `100%` Multi-Needle NIAH), the **native `mivfp4` / `mivfp4e` hardware-co-designed 4-bit encoding & Dual-ANE 2.0 co-execution**, the **standalone SwiftUI `MIV.app`**, **generalized Pure-Attention GQA + MoE support**, and a **clean 6-product root repository architecture** (`miv/`, `serve/`, `packer/`, `encoder/`, `miv-app/`, `omlx-extend/`).

---

## 1. Measured Benchmarks on Apple M5 Ultra (`80-GPU / 256 GiB`)

### 1.1 Single-Stream Decode & `0-ULP` Speculative Speedup

![Single-stream decode and 0-ULP speculative speedup](../assets/charts/decode-speedup.svg)

- Pure AR leads stock `oMLX 0.8.0` across every weight format: **`64.63 tok/s`** (`+14.5%`) on `Qwen3.8-27B MXFP4`, **`54.03 tok/s`** (`+7.3%`) on `27B oQ4e`, and **`216.44 tok/s`** (`+23.7%`) on `Qwen3.6-35B-A3B MXFP4`.
- Speculative decoding lifts `27B` coding streams to **`186.74 tok/s`** (`DFlash2`, `2.89×` AR) and **`140.48 tok/s`** (`Native MTP`, `+36.0%` over oMLX MTP at `103.28 tok/s`) with `128/128` `0-ULP` parity.

### 1.2 `1K → 256K` Cold Prefill Acceleration (Phase 3.1 Real Hardware Acceptance)

![1K to 256K cold prefill throughput and 256K TTFT acceleration](../assets/charts/prefill-scaling.svg)

- **Zero-LUT `B1_swar` MXFP4 + Zero-DRAM `128t BM=64 SWI8` Mode B**: Eliminates host `mxfp4_lut` bindings and intermediate SwiGLU DRAM traffic (`-4.56 GiB/chunk`), pushing live 64-layer `T=16K` NAX throughput to **`166.9 TF`** QKV / **`161.5 TF`** Mode-B SwiGLU / **`155.2 TF`** Down on `oQ4e`, and **`154.5 TF`** QKV / **`150.1 TF`** Mode-B SwiGLU on `MXFP4` (`0 B` register spills).
- **`Qwen3.8-27B-oQ4e-mtp` (`model.v2.miv`)**: Reaches **`2,831.7 tok/s`** (`11.53 s`) at `32K` and **`106.65 s` (`2,456.8 tok/s`, `246.2 eff. TF`)** at `256K` — **`3.26×`** faster than `v0.03 BF16` (`347.23 s`), Peak UMA `23.29 GiB`.
- **`Qwen3.8-27B-mxfp4` (`model.v2.miv`)**: Reaches **`2,715.4 tok/s`** (`12.02 s`) at `32K` and **`110.52 s` (`2,370.9 tok/s`)** at `256K` — **`3.20×`** faster than `v0.03 BF16` (`353.84 s`), Peak UMA `19.35 GiB`.
- **Accuracy & Recall**: **`192/192` (`100.0%`)** simultaneous `10%/50%/90%` Multi-Needle NIAH across all `1K–256K` tiers with bit-exact `4K`/`16K` teacher-forced PPL and `24/24` (`100%`) multi-hop `CacheBlend` RAG QA. Full table in [Phase 3.1 Acceptance Matrix](../benchmarks/m5ultra_phase3_1_256k_acceptance.md).

### 1.3 Multi-User Concurrency Scaling (`B/C = 1..8`)

![Multi-user concurrency scaling aggregate throughput](../assets/charts/concurrency-scaling.svg)

- At `B=4`, `27B` hits **`500.57 tok/s`** (`oQ4e DFlash2`), **`496.60 tok/s`** (`MXFP4 DFlash2`), and **`434.92 tok/s`** (`oQ4e MTP`) — **`2.93×–3.83×`** stock oMLX with `128/128 × B` `0-ULP` parity.
- `Qwen3.6-35B-A3B` scales to **`846.29 tok/s`** window (`794.39 tok/s` E2E) at `B=8` pure AR (`+52.6%` vs oMLX, `4.16×` faster TTFT).

### 1.4 Long-Context Stability (`2K → 64K`) & Multi-Turn Rolling UMA Reuse

![Long-context 2K to 64K decode stability and affine4_g128 UMA footprint](../assets/charts/long-context-curve.svg)

![Multi-turn short chat rolling prefix reuse and flat Turn 1 to Turn 10 memory](../assets/charts/multiturn-rolling.svg)

- `affine4_g128` cuts `64K` KV cache by **`71.8%`** (`4.00 → 1.13 GiB`), holds clean `64K` Peak UMA to **`15.69 GiB`** (`-3.44 GiB` vs oMLX), and sustains `58.92 tok/s` AR (`-4.1%` drop `2K → 64K`) and `139.70 tok/s` real-text `DFlash2` (`0-ULP`).
- Rolling UMA prefix reuse (`> 92%` hit rate) plus `<think>`-aware pre-decode anchors hold 10-turn UMA growth to **`+0.02 MB`** (`0` evictions) and cut `20K` `<think>` Turn 2+ TTFT from `~9.7 s` to **`~0.25–0.30 s`**.

---

## 2. Major Engineering Milestones Included in `miv-v0.05`

1. **`mivfp4` / `mivfp4e` Hardware-First Encoding & Tri-State Kernels**:
   - Dual-mode `4.50 bpw` codebook (`mivfp4_e2m1_g64_s16_v1` for lossless `MXFP4`/`NVFP4` transcoding; `mivfp4_gauss_g64_s16_v1` for SpinQuant + AWQ + `FWHT-64` + GPTQ/LDLQ + Simulated-A8 `MACaQ` from `BF16`/`FP16`/`FP8`), plus `mivfp4e` (`~4.7 bpw`) promoting sensitive layers to `oq_affine_q8_g64_bf16_v1`.
   - Zero-mean symmetric encoding removes activation sum `ra` buffers (`8.50 KiB` W4A8 TG SRAM), routes `M=1..2` QMV / `M=4..16` `0-ULP` `W4A16` NAX / `M>=32` `W4A8` NAX from one `.miv` file, and enforces `[oq_requant_forbidden]` to keep `oQ` models on native `oq_nax_lane_g64_v2`.
2. **Dual-ANE 2.0 Co-Execution**:
   - Direct `0-ULP` symmetric `G=64 INT8` extraction for non-FWHT `mivfp4`, `skip_ra` zero-mean unpack, 80-core wave-snapped splitting (`17,408 -> 15,360 GPU + 2,048 Dual-ANE`), cross-stage async `gdn_z` overlap on Dense, fused `MoeSharedExpertFfn` offload on MoE, `ane_cal_v3_p31` canary guard, and one-click **Full Speed (GPU + ANE)** preset in `MIV.app` & `oMLX-extend`.
3. **Standalone `MIV.app` (`miv-app/`) & 6-Product Root Split**:
   - Shipped native SwiftUI `MIV.app` with bundled `ninfer-metal-serve`, embedded web dashboard, quantization studio (`oQ` + `MIVFP4`/`MIVFP4e`), and 16-suite benchmarks.
   - Separated root repository cleanly into `miv/`, `serve/`, `packer/`, `encoder/`, `miv-app/`, and `omlx-extend/` (alongside upstream `omlx/`).
4. **Universal Capability & Dual-Mode LoRA**:
   - Generalized `pure_gqa_swiglu` Dense & MoE execution (`head_dim` 64/128/256, `2..256` experts, optional `q_norm`/`k_norm`, `attn_output_gate`, `shared_expert`, tied `lm_head`, VLM stripping) backed by `< 5 ms` `packer/m5_artifact.py inspect-source`.
   - Native HF PEFT & `mlx-lm` LoRA (`merge` load-time NAX fusion + `bypass` runtime `BF16` hot-swap via `reload_lora`).

---

## 3. Verification & Audits

- **Apple10 4-Layer SRAM & Register-Spill Audit**: `15/15` `.metallib` libraries, `2,656/2,656` AGX-inspected PSOs (`icb=0` & `icb=1`), W4A8 max TG SRAM `10,000 B <= 10,240 B`, **`max_spill_bytes = 0 B`**, `MTL_SHADER_VALIDATION=1` live smoke PASS.
- **Clean-Mac `otool -L` Audit**: All binaries (`ninfer-metal-serve`, `mseries_backendd`, `m5rt_runner`, probes) link strictly to Apple system frameworks (`CoreFoundation`, `Foundation`, `IOKit`, `Metal`) and system dylibs (`libc++.1`, `libSystem.B`, `libobjc.A`).
- **Historical Releases**: [`miv-v0.02` Release Notes](miv-v0.02-changelog.md) · [`miv-v0.01` Release Notes](miv-v0.01-changelog.md).
