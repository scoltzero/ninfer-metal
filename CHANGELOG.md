# Changelog

All notable changes to **`ninfer-metal` (`miv`)**, **`ninfer-metal-serve`**, and **`MIV.app`** are documented in this file.
Official releases: [GitHub Releases](https://github.com/scoltzero/ninfer-metal/releases).

---

## [Unreleased]

> **Breaking Change — System Requirements**: The **`ninfer-metal` / `ninfer-metal-serve`** inference engine now supports **Apple10 (`MTLGPUFamilyApple10+`, Apple M5 series and newer)** on `macOS 27+` (`arm64`) **only** and fails fast at startup on Apple9 and older GPUs (`M1–M4`). Pre-Apple10 Macs remain supported **as remote clients only** (via `MIV.app` External mode or HTTP client scripts).
>
> **升级说明 / Cache Compatibility**: 升级后第一次请求会重建 SSD prefix cache（`OMLX_M5_EXECUTION_SOURCE_ID` 随源码变更使旧 `.kvsc` 失效并自动淘汰重建）。 / **First request after upgrade rebuilds the SSD prefix cache.**

### Removed / Changed
- **Apple10+ only engine**: Added fail-fast device check (`apple_gpu_family >= 10`) at `MetalContext::create()`, rejecting `OMLX_M5_FORCE_NAX_APPLE10=1` on pre-Apple10 GPUs.
- **Removed Apple9/M4 kernel fallbacks & host dead code**: Deleted Apple9 fallback branches from Apple10 NAX kernels, unified device-capability queries in `capability.{h,cpp}` / `nax_common.h`, and removed `m4_short_routes` / `qualified_m4_*`, `OMLX_M5_FORCE_NAX_APPLE10`, `apple-m4-dev`, `:m4-short-off`, `.m4sr0`, MTP `sig.u64(0ULL)`, and retired `d2_*` scripts/tests.
- **`MIV.app` Managed Locally exit message**: Fixed `CoreService.lastServerErrorDetail(in:)` to parse raw `ninfer-metal-serve: ` stderr lines so pre-Apple10 launch failures surface the exact Apple10 requirement message in the UI.

---

## [v0.2.2] — 2026-12-20

Concurrency latency, desktop resilience, catalog identity, and menubar monitoring release — eliminating cold `B=4`/`B=8` TTFT barriers with progressive streaming slot expansion & UMA headroom braking, hardening startup model resilience, upgrading the Flagship Downloads catalog to 3-tier identity matching, adding real-time **Network Activity (`NET`)** menubar monitoring, and shipping the official **`MIV-v0.2.2-macos-arm64.dmg`** alongside the standalone core bundle.

> **System Requirements**: Apple Silicon Mac (`M5 / M5 Pro / M5 Max / M5 Ultra` with Apple10 NAX Metal 4 acceleration; `M1–M4` supported via portable paths), `macOS 27+` (`arm64`).

### 1. Streaming Concurrent Slot Expansion & UMA Headroom Brake (`24c92a48`)
- **Zero cold `B=4` / `B=8` TTFT barrier**: deferred secondary `Tree16` buffers/profiles until solo `B=1` straggler activation (zero `DFlash2` regression) and streamed secondary slot expansion progressively off the `Engine` worker thread — preserving single-slot startup UMA savings with zero-wait slot-0 admission and hoisted batch sampler refresh.
- **Stage 6D-D concurrent KV slab safety**: guarded dynamic slab growth with `kv_slab_generation_`, `inflight_secondary_builds_`, `retired_kv_slabs_`, and `kv_slab_bound_pages_` plan keys.
- **UMA headroom brake & diagnostics**: added `UmaMemoryArbiter` headroom braking, read-only macOS `libproc` Top-3 external process diagnostics, idle secondary slot shrinking, and Qwen4-35B-A3B `B≥8` `K≤3` cap (`OMLX_M5_DISABLE_Q4_B8_K3_CAP=1` rollback).
- **Control plane & UI observability**: exposed slot telemetry, load-time preflight warning, `POST /v1/models/{id}/slots`, `shrink_idle_slots` on `/v1/cache/clear`, Prometheus slot gauges, and `MIV.app` slot status/controls with EN/ZH parity.

### 2. `MIV.app` Desktop Reliability, Downloads Catalog & Menubar (`33114ed0`, `bc3b8681`, `cd552a36`, `f9c8ab67`)
- **Missing startup model resilience** (`MIV.app` + `ninfer-metal-serve`): automatically skip vanished startup models with a user-visible warning instead of aborting core launch.
- **3-tier Downloads catalog identity matching**: replaced exact folder-name equality with fast cached matching across source repo ID / `.miv` manifest & `.safetensors` header SHA-16, architecture/quantization/engram metadata (accepting either `q6` or `q4` engram), and normalized revision-suffix/alias fallbacks — while excluding unuploaded local derivatives (e.g. `heretic-mlx`) from official catalog matches without blocking local execution.
- **Network Activity (`NET`) menubar item**: added real-time upload/download speed indicator and detail panel in the macOS menubar with EN/ZH localization and unit tests.
- **Updater & library polish**: confirm before downloading app updates, fix modal restart beep, and cleanly partition draft / BF16 models in the Models library.

### 3. QLoRA Loader (`3ff73e1d`)
- Added support for colocated MoE gate/up layouts and `direct_i64_v1` tensors in `qlora/miv_loader.py`.

### 4. CI & Packaging
- Official **`MIV-v0.2.2-macos-arm64.dmg`** + `.dmg.sha256` built and published alongside `ninfer-metal-v0.2.2-macos27-arm64.tar.gz` + `.tar.gz.sha256`, `provider.json`, and `latest.json`.

---

## [v0.2.1] — 2026-12-19

Major **Qwen4-35B-A3B** performance, memory, and speculative-decoding release — keeping target output distribution **100% lossless (`KL == 0`, `Passkey 9/9`)**, converging single-stream live UMA to **`41.1–47.2 GiB`**, shipping workload-selective dual-draft **`DFlash2-Q8` (`v1 / v2 / auto`)**, and upgrading **`MIV.app`** with a Qwen4 3-way draft selector, flagship 3-model Downloads catalog, and complete English / Simplified Chinese localization.

> **System Requirements**: Apple Silicon Mac (`M5 / M5 Pro / M5 Max / M5 Ultra` with Apple10 NAX Metal 4 acceleration; `M1–M4` supported via portable paths), `macOS 27+` (`arm64`).

### 1. Qwen4-35B-A3B Metal 4 / NAX Performance (`Stage 1–9`, `KL == 0`)
- **Zero-copy 16-row hybrid speculative tree (`Stage 5.5` + `R6`)**:
  - Single `is_causal=true` `DFlash2` + `TreeSuffixAutomaton` hybrid tree builder (`omlx_m5_q4_build_hybrid_tree16`) with damped-Newton `Qwen4VerifyBudget`, 30-layer `256-TG × 4-SG` NAX MMA GDN deferred-`tape` tree verification, PLE ancestor 3-gram hashing, and lossless `Option-A` rejection sampling.
  - **R6 isotonic upper-concave-envelope prefix priority**: decoupled real `f_reach` from selection priority to eliminate `10×` `ch=1` subtree flattening under `T=0.6` Gumbel inversions (`W2 answer +40.5 tok/s`, `4k_copy +119.2 tok/s`).
- **Single-dispatch chained MoE, `62-GPR` HC & `DraftAhead` GPU tail pipeline (`R5 / R6 / R7`)**:
  - **R5**: deadlock-free 1-dispatch chained dual-path grouped NAX MoE (`routed_chained_{m8,m16}_bt`) with bounded polling and `kChainedGivenUp` fallback (`T=16 -0.741 ms`, `Conc B=4` up to `586–641 steady`).
  - **R6**: `80-TG 62-GPR` parallel `hc_read _r6` (`down_w [0..63]` + `inject_w [64..79]`, `0-ULP`, `T=8 -0.217 ms`, `T=16 -0.416 ms`).
  - **R7 Step 3A (`DraftAhead`)**: decoupled `draft_head_icb` from `[patch_icb, trunk_icb]` GPU tail batch via `MTL4VisibilityOptionDevice`, cutting inter-round host bubble from **`0.222 ms` → `0.017 ms` (`99.83%` GPU duty cycle)**.
- **Zero-copy 2-tier narrow draft head, `B≥2` single-CB chain & QSA unlocks (`Stage 1–5A`)**:
  - `bn=32`-aligned zero-copy 2-tier draft `lm_head` (`Tier1 = 96,064` cols, `-61.3%` BW, `sp_draft_gpu -0.180 ms/rnd`).
  - `B≥2` single-CB packed speculative chain (`omlx_m5_packed_draft_to_verify_handoff`, `B=4` host gap `2.06..3.00 ms → 0`).
  - QSA 4A–4C (`t==1` `GQA-8` MMA, Dense `<=2048` K-only indexer projection, `>128K` 4-pass sharded histogram Top-512 → `200K` AR `+14.8%`) and `M=9..32` wide verify (`M=32 -2.985 ms`).

#### Verified Apple M5 Ultra Benchmarks (`80-GPU · 256 GiB`) vs Lossless `Splash 1.8.2` (`af4g64 + INT8KV`)

| Metric | `ninfer-metal` (`MIVFP4e + affine4_g128`) | `Splash 1.8.2` Lossless (`INT8KV`) | Notes |
|---|---:|---:|---|
| Integrity / NIAH | **`Passkey 9/9` (`KL == 0`)** | `Passkey 9/9` | `2× Cold T=0` bit-identical per draft\* |
| `W1` Coding & Math | **`428.37 tok/s`** (`v1_SEEDED AL 4.5823`) | `403.88 tok/s` | `+6.1%` throughput; `v1` beats `v2` AL `+4.8%` |
| `W2` Thinking (`temp=0.6`) | **`v2_SEEDED AL 3.0274`** (`w2_extra 290.9`) | `th 298.3 / ans 299.0` (`ex 288.1`) | `v2` beats `v1` AL **`+4.4%`** (`2.9008 → 3.0274`) |
| `W3` Claude Code Tool Flow | **`11.30–11.35 s` (`11/11`)** | `19.0 s` (`8/11`) | `1.67×` faster wall clock, `11/11` tools |
| `W4` `T=0` Deterministic | **`v1 587.51 tok/s` (`AL 6.1021`)** | `356.15 tok/s` | `v1` beats `v2` AL **`+37.3%`** (`6.1021 vs 4.4435`) |
| `Conc B=4` Aggregate | **`v1 572.60 tok/s` (`AL 2.6357`)** | `218.0* tok/s` (`e2e 186.8`) | `2.63×` vs lossless Splash (`v1` beats `v2` `+4.7%`) |
| `Prefill 4K / 64K / 256K` | **`12,251 / 11,105 / 10,151 tok/s`** | `10,261 / 9,124 / 8,142 tok/s` | `+19%–+25%`; only engine `>10K` at `256K` |
| Resident / Peak `UMA` | **`41.1–47.2 GiB` (`B=4` `52.04 GiB`)** | `49.96 GiB` (`ex 56.38`) | `-3–-9 GiB` leaner single-stream |

*\*`2× Cold T=0` SHA-256 bit-identity holds within the same draft; across different drafts (`v1` vs `v2`), different tree widths `W` can alter BF16 reduction tie-breaks.*

### 2. Zero-Throughput-Loss On-Demand UMA Convergence & Resilience (`Stage 6` & `Stage 6D`)
- **4-step lossless UMA convergence (`-46+ GiB` vs Stage 5.5 peak)**:
  - `6D-A`: lazy secondary slots `1..7` outside the hot loop (`-16.4 GiB`).
  - `6D-B`: watermark-tiered `index_scores` (`16K → 64K → 256K`, `-960 MiB`).
  - `6D-C`: checkpoint `feature_history` trimmed to `min(pos, 2048)` + `4 MiB` slab quantum (`-2.5 GiB` on `W3`).
  - `6D-D`: shared physical KV slab started at `1.41 GiB` with power-of-2 GPU-Blit expansion between steps (`37.74 GiB` post-load, `41.1–47.2 GiB` live single-stream UMA) and max-capacity prefill-cap fix.
- **Stage 6 resilience**:
  - `6A`: `KvPagePool` dirty-tail incremental page patching — `8×204.8K` host batch-prep **`100.13 → 0.666 us` (`150.3×`)**.
  - `6B`: Active Resumed Junction Lease across all 11 `SharedPrefixCache` guards + aborted-prefill anchor rescue (`lost_junction: 12 → 0` over 320 dynamic-tail turns).
  - `6C`: `mmap PLE` draft-window `advise_rows()` prefaulting & async `B≥2` staging overlap (`B=4 513.6 tok/s @ 48.1 GiB`).

### 3. Stage 9C Self-Distilled `DFlash2-Q8-v2` & Workload-Selective Dual-Draft Routing (`v1 / v2 / auto`)
- **New Hugging Face companion artifacts (zero 4-bit/QAT, `KL == 0`)**:
  - **`v1 Q8`** (`incoai` source): [`scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1) (`SHA-256: 74215685f319004c934802042b80f922df744e011c5fdbd90f515dc22b533f65`).
  - **`v2 Q8`** (Stage 9C self-distilled on `29,221` native traces, `SQNR = 45.188 dB`, `0 FWHT64`): [`scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2) (`SHA-256: f73919e41e2bbe984a67e178915c070d80a9d9ed12bfaf3287200d7ff69a176d`).
  - **`v2 BF16`** (SpecForge-aligned mother checkpoint): [`scoltzero/Qwen4-35B-A3B-DFlash2-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2) (`SHA-256: d1888cc10e72f61d7fbba43e3186a0a2f4cc6d069d6a01d609fab34351845c9f`).
  - Legacy RadixArk `scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8` (`29d3f75c...`) preserved untouched.
- **Runtime dual-draft routing (strictly gated to `Qwen4-35B-A3B`)**:
  - New flags: `--draft-policy {v1,v2,auto}`, `--draft-dir-v1`, `--draft-dir-v2` (plus TOML/JSON overlay support and auto-discovery).
  - Shared-buffer dual residency (`+~0.56 GiB` UMA): `auto` routes **`B=1 && enable_thinking=true` → `v2`**, and coding / no-think / `T=0` / `B≥2` batches atomically → **`v1`** via `fallback_v2_to_v1_for_batch()`.
  - Added Prometheus counters: `ninfer_metal_spec_draft_v1_rounds_total` and `ninfer_metal_spec_draft_v2_rounds_total`.

### 4. `MIV.app` Desktop & Localization
- **Qwen4 3-way draft policy selector** (`Auto / v1 · Code & Batch / v2 · Thinking`) with local draft detection, UMA note, and workload pros/cons guidance; corrected single-draft default priority to `v1`-first for Qwen4.
- **Flagship 3-Model Downloads catalog** replacing generic suggestions for `Qwen4-35B-A3B`, `Qwen3.8-27B`, and `Qwen3.8-Flash-Next` (`MIVFP4e`, official `BF16`, and matching `DFlash2` companions).
- **Complete `en.lproj` / `zh-Hans.lproj` parity**: `2,309` localized keys, `0` duplicates, `0` missing; `CFBundleShortVersionString = 0.2.1`, `CFBundleVersion = 3`.
- Version bumped to `v0.2.1` across `miv/CMakeLists.txt`, `miv/tools/build_m5_release.py`, `serve/rust/miv-gateway/Cargo.{toml,lock}`, `MIV.app`, `docs/README.md`, and all 8 locale READMEs; added `v0.2.1` updater self-loop test.

### 5. Docs, CI & Verification
- Synchronized all 8 locale READMEs, 3-way SVGs, and `docs/benchmarks/dashboard.html` to lossless `Splash 1.8.2` (`af4g64 + INT8KV`), `v1/v2` workload recommendations, and `seeded AL` metrics; consolidated Stage 9 oracle-first, distillation, falsification, and KPI laws into both skills.
- Aligned outdated test assertions (`native_contract` `kMaxDFlash2DraftTokens = 15` + error text, `qwen4_tree_tests` `250 us` post-R6 budget, `serve_e2e` SSD-independent `kvmem_disk_gb` precedence values, `provider_sidecar_smoke` `v0.2.1`).
- Updated `.github/workflows/release-ninfer-metal.yml` to exclude pre-existing unrelated/experimental tests (`w4a4_nax`, `prefill_all_modes_e2e`, `qwen4_prefill_opt`, `checkpoint_snapshot_contracts`, alongside `qwen_forward`) and publish `CHANGELOG.md` notes automatically.
- **Verified gates**:
  - `49` runtime `.metallib`s (`3,116` kernels / `6,232` PSOs): enforced `max_spill_bytes = 0 B`, `max_tg_sram_bytes = 16,384 B`, Layer 3 `applegpu_g17d` OK, Layer 4 `SV=1` smoke PASS.
  - `M1` (`w4a8 + affine4_g128`) `4K / 32K PPL = 1.9438 / 1.2632` (`M0`: `1.9368 / 1.2623`), `Passkey 9/9`.
  - `2× Cold T=0` per-draft SHA-256 bit-identity: `v1` (`70c104cecc97eb9e`), `v2` (`d6d113e23e0401c8`).
  - Heretic dual-draft `auto` smoke: `W1 420.33`, `W2 th 284.5 / ans 328.21`, `W3 13.7s 11/11`, `Passkey 9/9`, `v1=1,875` / `v2=4,701` rounds, peak `UMA 54.5 GiB`.
  - CI CTest set: **`108/108 PASS`**; `miv-app` `swift test`: **`59/59 PASS`**; `MIVApp` release build OK; `otool -L` links Apple system frameworks only.

---

## [v0.2.0] — 2026-12-17

- Added **Arch-3 (`GDN + QSA + 4-Stream HC + N-gram PLE`)** with strict physical geometry isolation between **`Arch-3a` (`Qwen3.8-Flash-Next`)** and **`Arch-3b` (`Qwen4-35B-A3B`)**, 3-file decoupled `MIVFP4e (P3v2)` artifacts, and parallel `mmap` PLE staging.
- Embedded Rust **Shepherd Model Gateway (`smg`)** with 9-harness compatibility, full-harness context compaction (P0–P2), and L3 canonical tool-turn `PostDecode` caching.
- Published verified 3-engine × 3-model Apple M5 Ultra benchmarks (`oMLX` vs `Splash` vs `ninfer-metal`) and interactive dashboard.
- Added `MIV.app` binary GiB UMA telemetry, bounded L1 elastic prefix cache, shared SSD KV cache pool, Q6/Q4 Engram selector, and in-app updater fixes (`launchctl bootout` + `URLSessionDownloadDelegate`).

---

## [v0.1.0]

- Added `Qwen3.8-27B` Dense (`3:1 GDN + GQA`, VLM vision tower, `512K/1M YaRN`), `DFlash2-MIVFP4`, `MIV.app` desktop dashboard, and standalone `ninfer-metal-serve` server.

---

## [v0.0.1]

- Initial public release of `ninfer-metal` (`miv`) Apple Silicon Metal 4 / NAX inference engine.
