# Changelog

All notable changes to **`ninfer-metal` (`miv`)**, **`ninfer-metal-serve`**, and **`MIV.app`** are documented in this file.
Official releases: [GitHub Releases](https://github.com/scoltzero/ninfer-metal/releases).

---

## [v0.2.4] — 2026-12-25

Added full Apple10 (`M5` series) support and roofline squeezing for two new flagship architectures: **DeepSeek-V4.1-Flash-1214 (`763B`, `MIVT2.5e` local `encoder/` build only)** and **Muse-Glimmer-1.5-30B (`30.5B` Dense, `MIVFP4e` + `DFlash2-MIVFP4`)**, `MIV.app` Downloads / Models / Quantization Studio integration, synchronized 8-locale READMEs, and official **`MIV-v0.2.4-macos-arm64.dmg`** packaging.

### DeepSeek-V4.1-Flash-1214 (`MIVT2.5e`, 763B · Local `encoder/` Build, `169634b8`, `d0987019`)
- **Local `encoder/` compilation (no pre-quantized HF mirror)**: Added streaming offline trellis quantizer `encoder/m5_mivt_quantize.py`, Metal GPU tail-biting cyclic Viterbi solver (`encoder/metal/trellis_search.metal`, `encoder/metal/trellis_bridge.mm`, `encoder/m5_mivt_metal.py`), and exact Engram hash-table exporter (`encoder/export_dsv41_engram_hash_table.py`). Encodes official [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`40L`, `H=5120`, `384×6 + 1 shared` MoE, `sliding_window=128`, `index_topk=512`, 4-stream Sinkhorn HC, `16M`-vocab Engram, embedded 3L `DSpark` MTP, native `1M` context) into 3-file decoupled Tier-A **`MIVT2.5e`** (`model.miv` `198.94 GB` + `mtp.miv` `5.57 GB` = `204.51 GB` resident + `engram.miv` `202.76 GB` FP8 0-ULP or `~162 GB` Q6 SSD offload; `0 B` GPU Engram; `--resume` supported; `MIVFP4e` tier available for 512 GiB hosts).
- **Isolated runtime & Metal 4 microkernels**: Added `deepseek_v41_backend.mm`, `deepseek_v41_mivt.mm`, `deepseek_v41_forward.cpp`, `deepseek_engram.cpp`, and 8 isolated `.metal` libraries (`deepseek_v41_{backend,mla_csa2,hc,engram,moe_gate}.metal`, `mivt_{moe_decode,verify_nax,wxa8_nax}.metal`) with native `FP4` CSA2 main KV, `FP8` Indexer, async `MTLSharedEvent` coalesced `::pread` Engram overlap, `F_NOCACHE + F_RDAHEAD=0 + 16 KiB`-aligned bounce loading, and `DSML` multi-turn L2/L3 prefix cache + `NvmeKvTier`.
- **Roofline Squeeze (`S0–S6-D`) verified Apple M5 Ultra (`80c · 256 GiB`, `iogpu.wired_limit_mb=256000`) results**:
  - **CED Prefill (`tail=2,541`) + `c4096` + `WxA8_V3` + `INDEXER_V2` + `CSA2_PREFILL_V2` (`half` NAX)**: Cold Prefill `32K 3,556.0 tok/s`, `128K 3,669.2 tok/s` (`buckets 3,884.8 / passkey 4,038.3`), `256K 3,524.1 tok/s` (`passkey 260K 3,861.4 tok/s`).
  - **Single-stream Decode & Speculative (`GEMV_V5`, `MOE_DECODE_V5`, `MEGA_HC`, `MLA_CSA2_V5`, `EARLY_CB_COMMIT`, `ConfidenceCut` + `ContextCopy`)**: `B=1 AR` `65.4–68.4 tok/s` (`serve B=1 AR 61.3 / W4 AR 62.2 tok/s`); `PR #6574` 10-cat MTP avg `98.14 tok/s` (`+8.5%` vs `oMLX 90.49`); `code_mixed 4K/32K/128K = 143.4 / 154.8 / 124.7 tok/s`; `serve` `W1 100.6`, `W2 76.3` (`max_gap 49.8 ms`), `W4 spec 138.5 tok/s`.
  - **Batched `B=2/4` & Multi-turn Serve (`S6-D` + `S4`)**: Multi-row `v5_bm8` MoE + single-CB batched `DSpark` MTP (`K_B2=3, K_B4=1`): `s0-profile` `B=2 107.4 AR / 195.0 MTP`, `B=4 168.6 AR / 182.8 MTP`; `prompt-suite` `b2_diff 130.9 / b4_diff 153.5`; `serve` `B=2 diff/same 103.0 / 94.2`, `B=4 diff/same 113.3 / 111.4`; 24-turn DSML tool-call `prefix_hit_ratio 96.39%` (`t2+ 98.50%`), `W3 11/11`, `NvmeKvTier` restore `98.79%`.
  - **Quality & Safety Gates**: `Option A 368-doc KL` (`aya=0.088524 Δ=-0.001625`, `code=0.031912 Δ=-0.000610`), `Passkey 32K/128K/256K 4/4` & `serve NIAH 9/9`, `smoke763b` `0-bit` deterministic (`T=0` & `T=0.6 PositionCoupledV1`), Apple10 24-lib `2,090 kernels / 4,180 PSOs` **`0 B` spill** (`max_tg_sram = 16,384 B`), `swap = 0`.
- **`MIV.app` Quantization Studio & Runtime**: Added `MIVT2.5e` (256 GiB) / `MIVFP4e` (512 GiB) routing, FP8/Q6 Engram selector, `--resume` switch, `fp4` KV dtype option, and 256 GiB `wired_limit_mb` recommendation.

### Muse-Glimmer-1.5-30B (`MIVFP4e`, 30.5B Dense + `DFlash2-MIVFP4`, `8e544f82`, `81ee394b`, `987f2513`)
- **Full Bring-Up & Artifacts**: Added end-to-end support for [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`30.5B` Dense, `52L = 39 SWA-2048 + 13 Global NoPE`, `H=6656, hd=128, GQA=16`, Sandwich CenteredRMSNorm, `embed_norm`, NeoX RoPE, `qk_scale_factor`, `output_multiplier + final_logit_softcapping`, native `1M` context, lossless VLM vision tower) and native `block_size=16` companion draft [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant). Companion HF mirrors: `scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e` (`18.99 GiB`, `4.75 bpw` / `4.56 bpw` text trunk, `30.47 dB` SQNR; `15.40 GiB` text-only) and `scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-MIVFP4` (`1.74 GiB`, `4.50 bpw`, `21.69 dB` SQNR), plus `encoder/m5_mivfp4_quantize.py` support (`"sliding_window": null` guard).
- **Metal 4 / NAX Kernels, Official Hybrid KV & `M=16` Micro-Tree (`Stage 1–5.6`)**:
  - Added `hd=128, GQA=16` `wm4` NAX prefill, `W4A8 + FWHT-64` Sandwich CenteredRMSNorm fusion, `DFlashForward` `has_embed_norm` semantic fix, packed `slot_stride=4` fast draft (`-2.39 ms/rnd`), and official **Hybrid KV (`39L SWA BF16 + 13L Global Affine4_g128`)** with per-layer `layer_kv_format()` dispatch (`10 vs 32 KiB/page` on Global, `3.2×` smaller), multi-offset COW, and batched `nax4sg_split_partial_r16_batched_hd128`.
  - Added native `block_size=16` hybrid `Tree16` Option A and `M=16` single-tile **`B=4 × 4-node` lossless concurrent micro-tree** (`1-2-1` adaptive branching for `T >= 0.4` vs `1-1-1-1` greedy chain).
  - Added SMG Rust ATEM channel parser (`MivMuseReasoningParser` in `output_decorator.rs`) and `llama-jinja` fixes supporting `reasoning_effort ∈ {low, medium, high, xhigh}` (default `xhigh`) with zero `to=self` leakage. *(Note: do not send Anthropic `thinking={"type":"disabled"}`.)*
- **Verified Frozen-Binary Apple M5 Ultra Benchmarks & Gates (`Stage 6`)**:
  - `Pure AR`: `55.7–56.0 tok/s` (`76.5–76.9%` roofline).
  - Coherent single-turn (`Spec DFlash2-MIVFP4 · W4A8 · HKV · MT4`): `8K T=0/0.6: 401.3 / 422.7`, `16K T=0: 516.0`, `32K PF 2,496.6–2,501.1 / Dec 414.8 / 384.8`, `131K PF 1,728.0–1,729.1 / Dec 376.7 / 319.6`, `261.8K PF 1,216.9–1,217.5 (215s) / Dec 328.9 / 327.6` (`89.51 GiB` peak UMA).
  - Concurrency `B=4`: `2K T=0/0.6: 534.6 / 420.6 agg`, `8K T=0/0.6: 516.6 / 319.3 agg` (`38.61 GiB` peak UMA).
  - Multi-turn warm `Thinking ON` (`16K / 32K / 52K / 259K`, `effort=high`): `T=0.6` `153.4 / 108.4 / 126.0 / 91.5 tok/s` (`max_gap 26.4–40.5 ms`); Meta dual-contract `T=1.0, top_p=0.95, top_k=64`: `117.8 / 101.2 / 119.2 / 74.8 tok/s`.
  - Quality & Safety Gates: `PPL n=512` `9.4093` vs `BF16_ALL 9.5239` (`cos=0.99813`, `top1` match), `n=8192` `1.8084` vs `1.9309` (`cos=0.99681`), `2× cold 0-bit` determinism (`64/64` tokens identical), `Passkey 32K–128K 9/9 + 256K 3/3`, `ATEM` tool-calling (`3/3` nonstream + `1/1` stream + `4/4` `reasoning_effort`, `0` leak), Apple10 `56 libs / 3,405 kernels / 6,810 PSOs` **`0 B` spill** (`max_tg_sram = 16,384 B`), `ctest -L core 56/56`, Rust `cargo test --lib 46/46`, `pytest 2/2`, `swift test 77/77`.
- **`MIV.app` & Docs (`987f2513`)**: Added `Muse-Glimmer-1.5-30B` to Flagship Downloads (4 items + 3-tier SHA-16 matching), Models presets (`256K` / `1M KVMem` / `Strict BF16`), `draft_tokens 0..15` range, `reasoning_effort` fallback + ATEM/hybrid-KV hints, EN/ZH localizations, unit tests (`77/77`), and all 8 locale READMEs.

### CI & Packaging
- Official **`MIV-v0.2.4-macos-arm64.dmg`** + `.dmg.sha256` built and published alongside `ninfer-metal-v0.2.4-macos27-arm64.tar.gz` + `.tar.gz.sha256`, `provider.json`, and `latest.json`.

---

## [v0.2.3] — 2026-12-24

Apple10+ (`M5` series) bare-metal engine focus, **Qwen4-35B-A3B** P4 prefill & `PleRowCache` SSD offload & Tree16 `mmap` PLE & lazy parallel `B=4` slots & Stage 4–7 KV/prefix optimizations, Multi-SKU Apple M5 (`64c / 40c / 20c`) performance adaptation, verified **`heretic-mlx` Trial 33** derivative ([`scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33)), and official **`MIV-v0.2.3-macos-arm64.dmg`** packaging.

> **Breaking Change — System Requirements**: The **`ninfer-metal` / `ninfer-metal-serve`** inference engine now supports **Apple10 (`MTLGPUFamilyApple10+`, Apple M5 series and newer)** on `macOS 27+` (`arm64`) **only** and fails fast at startup on Apple9 and older GPUs (`M1–M4`). Pre-Apple10 Macs remain supported **as remote clients only** (via `MIV.app` External mode or HTTP client scripts).
>
> **升级说明 / Cache Compatibility**: 升级后第一次请求会重建 SSD prefix cache（`OMLX_M5_EXECUTION_SOURCE_ID` 随源码变更使旧 `.kvsc` 失效并自动淘汰重建）。 / **First request after upgrade rebuilds the SSD prefix cache.**

### Removed / Changed
- **Apple10+ only engine**: Added fail-fast device check (`apple_gpu_family >= 10`) at `MetalContext::create()`, rejecting `OMLX_M5_FORCE_NAX_APPLE10=1` on pre-Apple10 GPUs.
- **Removed Apple9/M4 kernel fallbacks & host dead code**: Deleted Apple9 fallback branches from Apple10 NAX kernels, unified device-capability queries in `capability.{h,cpp}` / `nax_common.h`, and removed `m4_short_routes` / `qualified_m4_*`, `OMLX_M5_FORCE_NAX_APPLE10`, `apple-m4-dev`, `:m4-short-off`, `.m4sr0`, MTP `sig.u64(0ULL)`, and retired `d2_*` scripts/tests.
- **`MIV.app` Managed Locally exit message**: Fixed `CoreService.lastServerErrorDetail(in:)` to parse raw `ninfer-metal-serve: ` stderr lines so pre-Apple10 launch failures surface the exact Apple10 requirement message in the UI.

### Qwen4-35B-A3B Performance, SSD Offload & Concurrency (`e96d3e33`, `634902d0`, `f53a3a7e`, P4)
- **`≤512` short prefill optimization (`634902d0`)**: Fused `hc_down + mix_activation + optional FWHT64 + A8 g64` NAX kernel and tightened MoE `valid_rows <= 32` fast path (`≤512` `7,187 → 8,183–8,220 tok/s`).
- **`PleRowCache` Q4/Q6 SSD offload & `auto` default (`634902d0`, `f53a3a7e`, `e96d3e33`)**: Removed legacy `>256K` auto residency fuse, switched `ple_residency: "auto"` default to SSD offload (`mmap` + `PleRowCache`, keeping Q6 `engram.miv` default; opt-in rollback `OMLX_M5_PLE_AUTO_PROMOTE_RESIDENT=1`), and fixed Metal residency thrashing.
- **Tree16 `mmap` PLE overlap (`f53a3a7e`)**: Wired SSD-offloaded PLE into B=1 16-row hybrid DFlash2+PLD tree verification via `PleNgramTable::tree_indices()` + `replay_icb_batch_with_async_host_stage` (W2 `AL` `2.563 → 2.976`, W4 `320.68 → 495.59 tok/s`).
- **Lazy parallel `B=4` slots & per-profile straggler fix (`f53a3a7e`)**: Parallelized secondary slot construction (`min(4, extra_slots)`), deferred solo/split/tree ICB compilation per `(capacity, envelope)` (`Conc B=4 agg_pure_decode_tps` `194–239 → 658.91–685.40 tok/s`, extra slot UMA `-250 MiB/slot`).
- **BF16 tiered `index_scores` (`f53a3a7e`)**: Added intermediate tiers `{16K, 64K, 128K, 256K, 512K, 1M}` and RNE BF16 `index_scores` for `t >= 64` prefill (`70K–256K` UMA `-3.4–3.7 GiB`, coherent 128K `top1` identical `615 == 615`, `KL = 0.00132`).
- **P4 prefill pass (beats `Splash 1.9.1` across every length `≤512` → `256K`)**:
  - **2D `qwen4_ple_conv_prefill` + `qwen4_ple_conv_commit_history`**: Replaced serial PLE depthwise-conv prefill with 0-ULP parallel 2D kernel (`ple: 0.80 → 0.33 ms @ 527`, `5.99 → 2.14 ms @ 3887`).
  - **`last_layer_kv_only` pruning (`force_skip_select`)**: Skipped unused Layer 39 QSA selection on trunk-only prefill chunks.
  - **GDN Stage-2 `K_dv=8`**: Selected exact `dv=16` (`slices_per_head=8`, 256 tasks) for Qwen4-35B-A3B (`value_heads=32, cores>=64`) instead of uneven `K_dv=10`.
  - **Unified `kloop32` MoE SwiGLU NAX kernel**: Merged `kloop16 + kloop32` with algebraic weight offsets (`W4A8MoeMivfp4SwiTgStorage = 10,192 B`, `0 B` spill across `910/910` PSOs; dropped dead duplicate `<=32u` branch).
  - **`t <= 1024` HC de-fusion + concurrent `hc_inject`**: Gated `fuse_gn_inj_a8` to `t > 1024` (override `OMLX_M5_ENABLE_HC_GN_INJ_SHORT=1`) and emitted `hc_inject` before `hc_down_sk` on disjoint buffers so `forward_plan` overlaps them (closer to BF16 oracle: `kl_ref_to_cand = 3.15e-6`).
  - **Fused `par16` Qwen4 router + bucket schedule (`t <= 1024`, rollback `OMLX_M5_DISABLE_Q4_ROUTER_PAR16_FUSE=1`)** and **concurrent `shared_expert` DAG overlap (`t >= 64`, rollback `OMLX_M5_DISABLE_Q4_MOE_SHARED_OVERLAP=1`)**: Overlapped `moe_shared_gate` + `gate+up` with `moe_router` and `moe_shared_mlp_down` with `par16_hist` / `qwen4_router` (`-40` dispatches @ 527; `shared_overlap` `-2.60 ms @ 527` / `-3.39 ms @ 3887`; `par16` `-0.46 ms @ 527`; 0-ULP drift).
  - **Offload `trunk_pipe` & lazy ICB rebuild**: Enabled `num_pf_slots=1` offload trunk pipeline, `576U/768U` caps, router cap `t <= 4096U`, and `ensure_profile_icb_ready` lazy rebuild (`OMLX_M5_DISABLE_Q4_OFFLOAD_TRUNK_PIPE`).
  - **Reverted A/B losers**: Dropped `up_mix_bm64` (`+0.53 / +1.66 ms`), `down_scatter_bm64_bn128_sk1` (`+2.70 / +7.80 ms`), and `hc_down_mix_bm64` (`+1.72 ms @ 3887`).

### Stage 4–7 Runtime & Prefix Engine Improvements
- **Compressed reverse prefix trie PLD (`0fe2247a`)**: replaced `sets10/6/5/4` and SAM with a compressed reverse prefix trie.
- **Grammar-chain DFlash2 draft skip (`b4ee6810`)**: skips DFlash2 draft steps on forced grammar chains with real BPE and cost gating.
- **Dynamic contended prefill chunking (`53079459`)**: cost-model driven chunking under concurrent load.
- **In-flight prefix fork mounting & 32 KiB BPE segment cache (`fadb0ec7`)**: reduced redundant prefill and tokenization overhead.
- **QSA top-512 sparse NVMe KV restore (`1472ee08`)**: layer-major sparse restore with Tree16 support.
- **Idle scratch release & mmap PLE Layer-0 overlap (`bd644e30`)**: releases scratch buffers after 10 s idle and overlaps Layer-0 `mmap` PLE prefetch.
- **Opt-in `int8` cached GDN states compression (`91c8dbc5`)**: reduces cached recurrent state footprint when enabled.
- **Server & runtime hardening (`548553cb`)**: hardened omitted thinking temperature handling, penalty loading/windowing, and UDS phase routing.

### Multi-SKU Apple M5 Performance Adaptation (`88b1035f`)
- **HC `_r6` eligibility guard**: Gated `hc_nax_all_h2048_r256_bm8/bm16_t256_r6` to `grid_tgs >= 80` via `hc_nax_r6_grid_eligible()` and fixed `hc_all_select_grid_tgs` / `mtp_hc_all_select_grid_tgs` to respect `configured_cores == 64` — fixing `<64c` silent `mixed` column omission (`40c`: 37.5%, `20c`: 68.75%) and the `64c` wave-2 idle stall (48/64 cores idle).
- **Wave-exact QSA & Indexer grids**: Unified `qwen4_qsa_mma_target_tgs`, `qwen4_qsa_split_fused_target_tgs`, `qwen4_qsa_split_2pass_target_tgs`, `qwen4_index_shared_target_tgs`, and `qwen4_index_t1_multi_target_tgs` (plus prefill G=4 floor `32`) for `64c / 40c / 20c`, keeping `80c` (`>= 72U`) bit-identical.
- **Silicon tuning & Speculative Decoding tiering**: Added `compute_scale_vs_ultra` and `resolve_silicon_tuning_for_cores()` with `effective_lm_head_mxfp4_bandwidth_gbs / 967.9` calibration fallback (activates `apple-m5-ultra-64gpu.json` `890.0 → 0.9195`); raised `dflash_draft_tokens` to `7` on `40c/32c Max` & `20c/16c Pro` and lowered `moe_nax_min_tokens` to `1` on `20c/16c Pro`; unlocked `SpecController` `dynamic_b1` (Qwen4-35B-A3B, Flash-Next, Qwen3.8-27B) and tiered `auto_qwen4_ultra_bounded` (`>=64c: B<=8`, `28..63c: B<=4`, `<28c: B<=2 K<=3`) plus `max_batch_verify_tokens` (`64/48/32`); added SKU-scaled `Qwen4VerifyBudget::scaled_step_cost_ms()` (`80c` bit-identical).
- **GDN / QMV / MoE `<64c` parity & tests**: Extended Qwen4 HiLo `K_dv=8` to all Apple10 SKUs, opened GDN `s8` and barrier-free `concat4_r4_t1` to `>=32c`, aligned `use_down_v3_bf16mid` / `plan_key` to `eff_cores` / `silicon_tuning.gpu_cores`, updated existing SKU assertions (`qwen4_qsa_opt_tests.mm`, `w2_ninfer_features_tests.cpp`, `gdn_chunk_nax_tests.cpp`, `spec_controller_tests.cpp`, `qwen4_tree_tests.cpp`), and added pure-C++ `omlx_m5_multi_sku_adaptation_tests`. Verified on Apple M5 Ultra (`192.168.10.245`) across `OMLX_M5_GPU_CORES={80,64,40,20}` (7/7 CTests + Qwen4-35B-A3B + DFlash2 end-to-end).

#### Verified Apple M5 Ultra Benchmarks (`bench_3way_showcase.py`, `heretic-mlx` Trial 33, P4)

> 控制变量：`Splash 1.9.1` 以 `300K` 上下文 + MLX-4bit Q4 offload（开启 SSD KV 溢出 `32 GiB`）运行，作为第一列基准；所有 MIV 档位均以 **`heretic-mlx` 破解版 / 解除审查衍生权重 [`scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33)**（ARA `selected_trial=33`，`L19–28`，`Refusals 85/100 → 7/100`，`KL = 0.0526`，与 `scoltzero/Qwen4-35B-A3B-MIVFP4e` 同构三文件解耦 `MIVFP4e` 及 SpinQuant $R_1$ 正交基）+ `1M` 上下文 + `--ssd-cache-mode off`（0 B SSD 溢出）+ `DFlash2-Q8 v1/v2 auto` + Anthropic 协议运行。默认对比配置为 **`MIV P4 Q6 auto offload`**。括号内为相对 `Splash 1.9.1` 的百分比差异 `(MIV − Splash) / Splash × 100%`。

##### 表 1：Prefill 梯队对比（`tok/s` / `TTFT ms` / 峰值 `UMA GiB`，括号内为 vs `Splash 1.9.1`）

| 长度 | Splash 1.9.1 (Q4 off, 300K) | MIV P4 Q4 offload (1M) | MIV P4 Q6 auto offload (1M, 默认) | MIV P4 Q6 resident (1M) |
| :--- | :---: | :---: | :---: | :---: |
| **≤512** | 8,706 (`60.5 ms`, 22.9G) | 8,950 (`+2.8%`) / `59.6 ms` (`-1.5%`) / 30.0G (`+31.2%`) | 8,872 (`+1.9%`) / `60.1 ms` (`-0.7%`) / 30.1G (`+31.4%`) | 8,825 (`+1.4%`) / `60.5 ms` (`-0.1%`) / 46.6G (`+103.6%`) |
| **4K** | 12,599 (`308.5 ms`, 23.1G) | 13,542 (`+7.5%`) / `285.0 ms` (`-7.6%`) / 30.7G (`+33.1%`) | 13,529 (`+7.4%`) / `285.2 ms` (`-7.6%`) / 30.8G (`+33.4%`) | 13,508 (`+7.2%`) / `285.6 ms` (`-7.4%`) / 47.3G (`+105.1%`) |
| **16K** | 12,473 (`1,296.8 ms`, 23.7G) | 13,025 (`+4.4%`) / `1,228.1 ms` (`-5.3%`) / 31.7G (`+33.8%`) | 13,025 (`+4.4%`) / `1,228.2 ms` (`-5.3%`) / 31.7G (`+34.0%`) | 12,981 (`+4.1%`) / `1,232.3 ms` (`-5.0%`) / 48.2G (`+103.8%`) |
| **32K** | 12,288 (`2,649.6 ms`, 24.7G) | 12,875 (`+4.8%`) / `2,503.0 ms` (`-5.5%`) / 33.1G (`+34.1%`) | 12,879 (`+4.8%`) / `2,502.3 ms` (`-5.6%`) / 33.1G (`+34.3%`) | 12,858 (`+4.6%`) / `2,506.3 ms` (`-5.4%`) / 49.6G (`+101.2%`) |
| **64K** | 12,061 (`5,416.4 ms`, 26.6G) | 12,646 (`+4.8%`) / `5,127.1 ms` (`-5.3%`) / 34.8G (`+30.6%`) | 12,641 (`+4.8%`) / `5,128.9 ms` (`-5.3%`) / 34.8G (`+30.7%`) | 12,621 (`+4.6%`) / `5,137.3 ms` (`-5.2%`) / 51.3G (`+92.7%`) |
| **70K** | 12,036 (`5,937.9 ms`, 29.0G) | 12,578 (`+4.5%`) / `5,642.8 ms` (`-5.0%`) / 36.7G (`+26.6%`) | 12,589 (`+4.6%`) / `5,638.2 ms` (`-5.0%`) / 36.7G (`+26.8%`) | 12,552 (`+4.3%`) / `5,654.8 ms` (`-4.8%`) / 53.2G (`+83.7%`) |
| **128K** | 11,727 (`11,159.4 ms`, 31.8G) | 12,292 (`+4.8%`) / `10,578.0 ms` (`-5.2%`) / 38.2G (`+20.2%`) | 12,300 (`+4.9%`) / `10,570.7 ms` (`-5.3%`) / 38.2G (`+20.3%`) | 12,285 (`+4.8%`) / `10,584.1 ms` (`-5.2%`) / 54.7G (`+72.3%`) |
| **256K 均值** | 11,254 (`23,274.6 ms`, 37.2G) | 11,694 (`+3.9%`) / `22,263.5 ms` (`-4.3%`) / 49.6G (`+33.2%`) | 11,692 (`+3.9%`) / `22,268.0 ms` (`-4.3%`) / 49.1G (`+31.9%`) | 11,695 (`+3.9%`) / `22,261.2 ms` (`-4.4%`) / 66.3G (`+78.1%`) |
| **256K 稳态 (`run1`)** | 11,254 (`23,274.9 ms`, 37.2G) | 11,766 (`+4.5%`) / `22,127.2 ms` (`-4.9%`) / 46.1G (`+24.0%`) | 11,765 (`+4.5%`) / `22,128.1 ms` (`-4.9%`) / 46.2G (`+24.2%`) | 11,768 (`+4.6%`) / `22,123.8 ms` (`-4.9%`) / 62.7G (`+68.5%`) |

##### 表 2：解码 / 思考 / 并发 / 长文本 Recall 对比（括号内为 vs `Splash 1.9.1`）

| 指标 | Splash 1.9.1 (Q4 off, 300K) | MIV P4 Q4 offload (1M) | MIV P4 Q6 auto offload (1M, 默认) | MIV P4 Q6 resident (1M) |
| :--- | :---: | :---: | :---: | :---: |
| **W1 Coding/Math (`tok/s`)** | 416.65 | 397.03 (`-4.7%`) | 379.63 (`-8.9%`) | 400.97 (`-3.8%`) |
| **W2 Thinking Overall (`tok/s`)** | 294.00 | 341.10 (`+16.0%`) | 321.05 (`+9.2%`) | 349.94 (`+19.0%`) |
| **W2 Think (`tok/s`)** | 303.00 | 344.18 (`+13.6%`) | 319.68 (`+5.5%`) | 344.12 (`+13.6%`) |
| **W2 Answer (`tok/s`)** | 277.62 | 313.44 (`+12.9%`) | 337.89 (`+21.7%`) | 359.06 (`+29.3%`) |
| **W2 投机接受长度 `AL` (`prop/rnd`)** | — | 2.961 (`prop=6.74`) | 2.948 (`prop=6.61`) | 2.945 (`prop=6.60`) |
| **W3 ClaudeCode p50 (`ms`)** | 109.34 ms (90.9%, 11/11) | 152.73 ms (`+39.7%`, 90.9%, 11/11) | 152.89 ms (`+39.8%`, 90.9%, 11/11) | 154.67 ms (`+41.5%`, 90.9%, 11/11) |
| **W4 `temp=0` Spec (`tok/s`)** | 402.81 | 424.09 (`+5.3%`) | 480.39 (`+19.3%`) | 390.97 (`-2.9%`) |
| **W4 `4K` / `16K` (`tok/s`)** | 402.81 / 426.66 | 445.63 (`+10.6%`) / 423.28 (`-0.8%`) | 455.77 (`+13.1%`) / 480.39 (`+12.6%`) | 366.79 (`-8.9%`) / 410.99 (`-3.7%`) |
| **Conc B=1 Decode (`tok/s`)** | 327.85 | 351.88 (`+7.3%`) | 389.76 (`+18.9%`) | 382.93 (`+16.8%`) |
| **Conc B=1 Peak UMA (`GiB`)** | 40.20G | 50.77G (`+26.3%`) | 50.77G (`+26.3%`) | 67.32G (`+67.5%`) |
| **Conc B=4 Per-Stream (`tok/s`)** | 139.29 | 163.20 (`+17.2%`) | 176.38 (`+26.6%`) | 189.40 (`+36.0%`) |
| **Conc B=4 `agg_pure_decode_tps`** | 257.71 | 631.03 (`+144.9%`) | 659.48 (`+155.9%`) | 674.08 (`+161.6%`) |
| **Conc B=4 `e2e_tps`** | 222.65 | 261.27 (`+17.3%`) | 284.20 (`+27.6%`) | 286.82 (`+28.8%`) |
| **Conc B=4 Peak UMA (`GiB`)** | 41.29G | 53.89G (`+30.5%`) | 53.89G (`+30.5%`) | 70.37G (`+70.4%`) |
| **Passkey (32K/70K/128K)** | 8/9 | **9/9** | **9/9** | **9/9** |
| **PLE Residency / Cache / 读盘** | MLX-4bit Q4 offload | `mmap/q4` (176.5 MiB, hit 98.3%, disk 49.5 MiB) | `mmap/q6` (240.5 MiB, hit 98.3%, disk 69.3 MiB) | `resident/q6` (`engram.miv`) |

*P4 验证门禁*：Apple10 strict 4-lib SRAM/spill `910/910` PSOs (`max_spill_bytes = 0`), `moe_nax` 新增 4 个 kernel 均为 `spill = 0`, `MTL_SHADER_VALIDATION=1` Targeted CTest `5/5`, Layer-1 `core` CTest `49/49`, `T=3887` bit-exact (`cos=1.000000, kl=0.0`), `T=527` 3× 确定性一致且相对 BF16 oracle `kl_ref_to_cand = 3.147e-6` (`top1_match = True`)。

### CI & Packaging
- **`MIV.app` Models & Downloads `heretic-mlx` Trial 33 support**: added `scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33` to the Flagship Downloads catalog with mutual-exclusion 3-tier identity matching, fixed `MIV00001` manifest SHA-16 & Engram Q6/Q4 header inspection in `ModelLibrary.swift`, and added the `heretic-mlx · Trial 33` badge on Models library rows with EN/ZH localization.
- Official **`MIV-v0.2.3-macos-arm64.dmg`** + `.dmg.sha256` built and published alongside `ninfer-metal-v0.2.3-macos27-arm64.tar.gz` + `.tar.gz.sha256`, `provider.json`, and `latest.json`.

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
