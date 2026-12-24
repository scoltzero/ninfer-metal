# DeepSeek-V4.1-Flash-1214 MIVT2.5e — Apple M5 Ultra (80c NAX) Benchmark & Certification Report

> **Status**: **Stage S5 COMPLETE / CERTIFIED** (2026-12-20)  
> **Hardware**: Apple M5 Ultra (`MTLGPUFamilyApple10`, `applegpu_g17d`, 80-core GPU/NAX, ~1,100 GB/s UMA, 256 GiB unified memory, `iogpu.wired_limit_mb=256000`, macOS 27.2.1 `26B131`)  
> **Artifact**: `/Users/scoltc/repo/models/DeepSeek-V4.1-Flash-1214-MIVT2.5e` (Tier A Scheme 1B, `model.miv` 198.94 GB + `mtp.miv` 5.57 GB = **`204.51 GB` resident** + `engram.miv` 202.76 GB SSD offload)  
> **Code Identity**: `git_commit=81cb3ca2f391` (working tree dirty: S3-B..S5 uncommitted) · `kernel_bundle_id=sha256:0f10fe9d1a3f2b64e1d11c6d864ebe4aa7d09cb76cc6d7014d128da7ee99eeb7`

---

## 1. Stage 7B vs Stage S5 Final Performance (`perf-gate` & `256K` Passkey)

| Metric | Stage 7B Baseline | Stage S5 Certified | Speedup | Peak UMA / Comp / Swap |
|---|---:|---:|---:|---|
| **`B=1` AR Decode** (`ctx=512`, `max_conc=4`) | `25.01 tok/s` (`2,559.1 ms`) | **`58.16 tok/s`** (`1,100.4 ms`) | **`2.33×`** | `195.62 GiB` / `0` / `0` |
| **`B=1` MTP Decode** (`DSpark 3L`, Dynamic `K∈{3,4,5}`) | `40.27 tok/s` (`60.0%` acc) | **`89.75 tok/s`** (`46/78 = 58.97%`, `1.54×` AR) | **`2.23×`** | `195.62 GiB` / `0` / `0` |
| **`B=2` Total Decode** | `30.31 tok/s` | **`82.91 tok/s`** | **`2.74×`** | `195.62 GiB` / `0` / `0` |
| **`B=4` Total Decode** | `40.42 tok/s` | **`144.46 tok/s`** | **`3.57×`** | `195.62 GiB` / `0` / `0` |
| **Cold Prefill `2K`** | `132.17 tok/s` (`15.49 s`) | **`1,304.61 tok/s`** (`1.57 s`) | **`9.87×`** | `195.62 GiB` / `0` / `0` |
| **Cold Prefill `8K`** | `159.27 tok/s` (`51.43 s`) | **`1,462.45 tok/s`** (`5.60 s`) | **`9.18×`** | `195.62 GiB` / `0` / `0` |
| **Cold Prefill `32K`** | `294.54 tok/s` (`111.25 s`) | **`1,445.82 tok/s`** (`22.66 s`) | **`4.91×`** | `195.62 GiB` / `0` / `0` |
| **Cold Prefill `128K`** | `229.07 tok/s` (`572.18 s`) | **`1,391.62 tok/s`** (`94.19 s`) | **`6.08×`** | `195.62 GiB` / `0` / `0` |
| **Passkey `256K`** (`260,015` tok) | `178.26 tok/s` (`1,458.62 s`) | **`1,441.90 tok/s`** (`180.33 s`) | **`8.09×`** | `189.09 GiB` / `0` / `0` |

### 64-Step × 3-Rep Median Progression (`s0-profile`, `kv=bf16`, `max_conc=4`)

| Stage | `ctx512 AR` | `ctx512 MTP` | `B=2` | `B=4` | `8K Prefill` | `32K Prefill` | `128K Prefill` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **S0 Baseline** | `28.21 tok/s` | `29.99 tok/s` | `30.43 tok/s` | `40.40 tok/s` | `153.9 tok/s` | `183.9 tok/s` | `229.1 tok/s` |
| **S1** | `45.39 tok/s` | `43.93 tok/s` | `60.64 tok/s` | `84.63 tok/s` | `589.4 tok/s` | `553.3 tok/s` | — |
| **S2** | `52.57 tok/s` | `48.16 tok/s` | `71.45 tok/s` | `89.00 tok/s` | `593.5 tok/s` | `557.2 tok/s` | — |
| **S3-A** (MoE `decode_v3` + `v4_bm8`) | `58.12 tok/s` | `94.82 tok/s` | `73.64 tok/s` | `120.85 tok/s` | `819.5 tok/s` | `656.8 tok/s` | — |
| **S3-B** (NAX SmallM & `lm_head`) | `58.22 tok/s` | `130.65 tok/s`* | `82.59 tok/s` | `143.37 tok/s` | — | — | — |
| **S3-C** (Fast Draft + Dynamic K) | `58.23 tok/s` | `141.22 tok/s`* | `82.57 tok/s` | `143.48 tok/s` | — | — | — |
| **S3-D** (`c2048` + `WxA8 v2` + Tiled) | `57.91 tok/s` | `87.98 tok/s` | `82.50 tok/s` | `143.88 tok/s` | `1,117.6 tok/s` | `894.7 tok/s` | — |
| **S3-E** (FP16 NAX Idx + CSA2 K16 + `v4_r1`) | `58.15 tok/s` | `89.37 tok/s` | `82.77 tok/s` | `144.17 tok/s` | `1,333.7 tok/s` | `1,348.8 tok/s` | `1,335.0 tok/s` |
| **S4/S5** (Engram Overlap + UAF Fix) | **`58.18 tok/s`** | **`89.69 tok/s`** | **`82.69 tok/s`** | **`144.15 tok/s`** | **`1,358.2 tok/s`** | **`1,382.4 tok/s`** | **`1,451.2 tok/s`**† |

> *S3-B/S3-C `ctx512 MTP` ran on repetitive `passkey` prompts (higher acceptance rate); S3-D+ runs standardized on mixed/cold prompts.  
> †Warm page-cache `128K` in `s4_engram_opt_128k.json` (`passkey` repeated text); cold synthetic `128K` in `S5 perf-gate` is `1,391.62 tok/s`.

---

## 2. Numerical Quality, Determinism & Long-Context Parity

| Gate | Scope | Measured Result | Gate / Baseline | Verdict |
|---|---|---|---|---|
| **Option A Full KL** | `368` docs (`304 Aya + 64 Code`, `73,973` tok, `--chunk-size 256`) | `aya_kl = 0.090983` (`Δ = +0.000834`), `code_kl = 0.032158` (`Δ = -0.000364`), `top1 = 92.24%` | `Δ <= +0.001` vs Stage 7B (`0.090148 / 0.032522`, `92.22%`) | **PASS** |
| **Passkey `32K / 32K_dup`** | `32,761` tok × 2 (`1,472.5 / 1,542.7 tok/s`) | `9173642` HIT × 2, **`dual_run_0bit_deterministic = true`** | 100% hit + bit-exact dup | **PASS** |
| **Passkey `128K`** | `131,086` tok (`1,503.6 tok/s`, `87.2 s`) | `6482915` HIT, `decode = 626.1 ms` | 100% hit | **PASS** |
| **Passkey `256K`** | `260,015` tok (`1,441.9 tok/s`, `180.3 s`) | `8351904` HIT, `decode = 687.3 ms`, `phys = 189.09 GiB` | 100% hit, `<= 205 GiB`, `swap = 0` | **PASS** |
| **`smoke763b` Parity** | `12`-tok probe + `T=0` & `T=0.6` `PositionCoupledV1` | `cos(1,6)=0.999999961`, `top1=12/12`, `first_mtp_diff_idx=-1`, `first_mtp_temp06_diff_idx=-1`, **bit-identical to S4** | 0-bit deterministic | **PASS** |
| **Offline Tool-Call `24r`** | `24` rounds + duplicate round 24 (`6,110` tok) | **`24/24 (100%)`** valid DSML calls, **`dup_exact = true`**, `phys = 188.38 GiB`, `swap = 0` | `24/24` + bit-exact dup | **PASS** |

Per-language Aya KL (304 docs, 42,582 tokens): `fra=0.0697`, `deu=0.0835`, `eng=0.0859`, `kor=0.0865`, `zho=0.0924`, `spa=0.1052`, `jpn=0.1156`.

---

## 3. Live `ninfer-metal-serve` Symmetric Cold-Start E2E Soak (`:18089`, S4 Artifact)

- **Cold Start**: **`52.52 s`** (`/health` + `/v1/models` 200; zero interference with `:8080` / `MIV.app`).
- **24-Round Multi-Turn DSML Tool-Call**: `prefix_hit_ratio_all = 96.39%`, **`t2+ = 98.50%`** (`T02=814/833 [97.72%]` → `T24=2,214/2,231 [99.24%]`), TTFT **`1,687.19 ms → 149.91 ms` (~11.2×)**; `/metrics`: `l2_delta_hits=9`, `l3_turn_splice_hits=9`, `prefix_cache_hits_total=29` (`40,472` restored tokens).
- **`B=4 SharedPinned` Concurrent Wave**: `4/4` HTTP 200, **`752/767 (98.04%)`** hit (`155.2–553.8 ms` TTFT); overflow wave `2/2` 200 + replay `752/773 (97.28%, 170.9 ms)`.
- **`NvmeKvTier` Evict & Restore**: `kvmem_offloaded_bytes = 672.37 MB`, `kvmem_session_restores_total: 0 → 1`, restored **`2,278/2,306 (98.79%, 199.0 ms)`**.
- **Memory & Stability**: Peak RSS **`191.73 GiB`** (`<= 205 GiB`), `swap = 0`, `compressor_pages delta = 0`.

---

## 4. Stability Fix, Apple10 Zero-Spill & Clean-Mac Audit

- **S5 Concurrency Fix**: Fixed a stack-allocated `IoJob` UAF/race in `DeepSeekEngramSharedEventBridge::Impl::io_worker_loop` ([deepseek_v41_mivt.mm](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer-deepseek-v4.1-flash-1214/miv/src/deepseek_v41_mivt.mm)) by switching to persistent `current_io_job` with `io_mu`-protected field snapshotting and exception propagation; verified by a new 200-step / 10,350-row mixed-width stress test ([dsv41_stage7_tests.mm](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer-deepseek-v4.1-flash-1214/miv/tests/dsv41_stage7_tests.mm)) passing **5/5 consecutive runs** on M5 Ultra under `MTL_SHADER_VALIDATION=1` (0 mismatches, 0 crashes).
- **M4 Regression**: `ctest -R "dsv41|prefill_sram_spill|serve_e2e"` **8/8 PASS** + M4 `MTL_SHADER_VALIDATION=1` unit PASS.
- **Apple10 4-Layer Zero-Spill Audit**:
  - `prod24 --all`: **PASS** (`24` libs, `2,031` kernels, `4,062` PSOs, `max_spill_bytes = 0 B`, `max_tg_sram_bytes = 16,384 B`, `0` DeepSeek spills, Layer 3 `air64_v27 air64_v29 applegpu_g17d`, Layer 4 PASS).
  - `8 DeepSeek-V4.1 + MIVT libs --strict-all-psos`: **PASS** (`144` kernels, `288` PSOs, **`unfiltered_max_spill_bytes = 0 B`**, `max_tg_sram_bytes = 10,384 B`, Layer 4 PASS).
- **Clean-Mac `otool -L` Audit**: All 4 M4 and 4 M5U Mach-O binaries (`ninfer-metal-serve`, `mseries_backendd`, `omlx_m5_dsv41_stage7_tests`, `omlx_m5_prefill_sram_spill_audit_tests`) link exclusively against Apple system frameworks & `/usr/lib/*`.

---

## 5. Five-File Machine-Readable Certification Bundle

- [h0-capability.json](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer-deepseek-v4.1-flash-1214/certification-evidence/deepseek-v41-flash-1214-mivt25e-v0.2.0-m5ultra-80c/h0-capability.json)
- [h1-calibration-m5ultra-80c.json](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer-deepseek-v4.1-flash-1214/certification-evidence/deepseek-v41-flash-1214-mivt25e-v0.2.0-m5ultra-80c/h1-calibration-m5ultra-80c.json)
- [dim-a-f-bench.json](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer-deepseek-v4.1-flash-1214/certification-evidence/deepseek-v41-flash-1214-mivt25e-v0.2.0-m5ultra-80c/dim-a-f-bench.json)
- [parity-report.json](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer-deepseek-v4.1-flash-1214/certification-evidence/deepseek-v41-flash-1214-mivt25e-v0.2.0-m5ultra-80c/parity-report.json)
- [otool-audit.txt](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer-deepseek-v4.1-flash-1214/certification-evidence/deepseek-v41-flash-1214-mivt25e-v0.2.0-m5ultra-80c/otool-audit.txt)
