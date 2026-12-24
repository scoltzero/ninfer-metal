---
name: m5-silicon-squeeze
description: >-
  Universal cross-agent workflow (Antigravity, Claude Code, Codex, and any standard
  Agent-Skills runner) for Apple M5 series (MTLGPUFamilyApple10+ Metal 4 / NAX &
  Dual-ANE) model bring-up, one-shot optimal MIVFP4e encoding, microkernel authoring
  with architecture/geometry isolation, full-roofline squeezing (AR, MTP/DFlash2,
  Prefill, long context, Thinking ON multi-turn), and standardized benchmark reporting.
  Use whenever porting, transcoding, authoring Metal 4 microkernels for, optimizing,
  auditing, packaging, or benchmarking a model on Apple M5 / M5 Pro / M5 Max / M5 Ultra.
---

# Apple M5 Silicon Squeeze & Microkernel Authoring (`m5-silicon-squeeze`)

A **platform-agnostic** engineering skill for `ninfer-metal` (`miv/` + `serve/` + `packer/` + `encoder/` + `miv-app/`), unifying **microkernel authoring standards** with the **end-to-end Apple10 silicon squeezing loop**. Works out of the box in **Antigravity**, **Claude Code**, **Codex**, and any single- or multi-agent coding workflow.

- `[ALL / UNIVERSAL]` Hardware physics & Apple10 laws (#1–#48): [references/apple10-hardware-laws.md](./references/apple10-hardware-laws.md) *(authoritative full playbook: [`docs/silicon-guides/m5-series-optimization-playbook.md`](../../docs/silicon-guides/m5-series-optimization-playbook.md))*
- Stage 1–8 hybrid MoE + GDN/QSA + DFlash2 squeezing manual, Ultra/Medium/Large-MoE (`DeepSeek-V4.1-Flash-1214` / 763B `MIVT2.5e`, `Qwen4-35B-A3B` / `256x8+1, GQA=8, DFlash2-Q8` & `Flash-Next` / `512x10, GQA=12, q=4096`) & Dense Hybrid (`Qwen3.8-27B` / `64L, H=5120`) field summaries: `[MoE-ONLY]` [references/moe-squeeze-playbook.md](./references/moe-squeeze-playbook.md) & `[DENSE-ONLY]` [references/dense-squeeze-playbook.md](./references/dense-squeeze-playbook.md)
- `[ALL / UNIVERSAL]` Microkernel authoring & PR rules: [references/microkernel-authoring-rules.md](./references/microkernel-authoring-rules.md) *(certification gates: [`docs/standards/core-certification-standard.md`](../../docs/standards/core-certification-standard.md))*

## 0. Mandatory Scope-Based Reading Route (Prevent Cross-Architecture Misuse & Context Truncation)

Check `num_experts` of the target model first and load **only** the applicable scope files:

| Scope Tag | Applicability Condition | Required Reading / Misuse Guard |
|---|---|---|
| **`[ALL / UNIVERSAL]`** | **Every model** | This `SKILL.md` + [references/apple10-hardware-laws.md](./references/apple10-hardware-laws.md) + [references/microkernel-authoring-rules.md](./references/microkernel-authoring-rules.md) *(includes single-stream `B=1` 16-row hybrid speculative tree, `3..64`-gram online `TreeSuffixAutomaton`, `LookupAgreement`, lossless `Tree Option A`, `in_thinking_phase_/saw_thinking_phase_` width switching, and `tree_selector_top_k >= sample_top_k`)* |
| **`[MoE-ONLY]`** | `num_experts > 1` (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `DeepSeek`) | Also read [references/moe-squeeze-playbook.md](./references/moe-squeeze-playbook.md) *(expert bucketing & dispatch; **do NOT lock MoE `B=1` to linear `K<=7` — low-entropy streams can evaluate 12/16-row hybrid trees**)*. |
| **`[DENSE-ONLY]`** | `num_experts <= 1` (`Qwen3.8-27B`, dense 8B–32B models) | Also read [references/dense-squeeze-playbook.md](./references/dense-squeeze-playbook.md). **Do NOT copy MoE high-entropy linear `K`-pruning onto flat-verify Dense.** |

| True Physical Divergence | `[MoE-ONLY]` (`num_experts > 1`) | `[DENSE-ONLY]` (`num_experts <= 1`) |
|---|---|---|
| **Speculative Depth & Tree** | Concurrent `B>=2` unique experts grow as $U(M)$; **single-stream `B=1` is NOT capped at linear `K<=7`** — low-entropy streams (`W1` / `W4` / post-`</think>` answer) can evaluate 12/16-row hybrid speculative trees + `TreeSuffixAutomaton` + `Tree Option A` (leveraging `M>=9` bucketed `moe_nax` and prefix-sharing tree locality so $U(M_{\text{tree}}) \ll U(M_{\text{independent}})$), narrowing `w=4..8` or dynamic `K ∈ {3,4,5}` only in high-entropy `<think>` (`T>=0.50`) per measured `M`-curve vs `AL` | `M=2..16` reads weights `1×` per tile (`M=2..8` only `+3.5%`) → keep `K=7` on `B>=2` Packed & linear `B=1`; **for peak single-stream `B=1`, run 16-row hybrid speculative tree (`DFlash2` + `3..64`-gram online `TreeSuffixAutomaton` + `in_thinking_phase_/saw_thinking_phase_` `w=8/w=16` width switch + `Tree Option A`)** |
| **Draft & Kernels** | Small-`H` MoE (`H=2048..2560`) drafts are already compact (`~400–740 MiB`), and post-`DraftAhead` tail overlap leaves `<0.15 ms/rnd` exposed BW saving so 4-bit `AL` loss causes a net `-10..-12 tok/s` regression (`Qwen4 R7 Step 3B` falsified) → **strictly lock `DFlash2-Q8 W8A16`**; split `routed_only_t1` + `shared_only`; `BM=64` baseline for heavy-tail prefill *(per-bucket heterogeneous `BM=64` hot + `BM=16/32` sparse tail remains falsifiable)* | Large-`H` (`>=4096`, `Q8 > 2 GiB` vs `MIVFP4 ~1.27 GiB`) saves `~800+ MiB/round` (`~0.65 ms/rnd`), outweighing minor `AL` loss → **dual-track `DFlash2-MIVFP4` vs `Q8` Pareto**; non-blocking parallel-`uint2` ZRAM; `48L` GDN `FP32` default *(scaled 16-bit falsifiable)*; `8-SG r6/r16` + `8K concat4`; `M=16` layer fusion |

---

---

## 1. Environment Configuration & Safety Guardrails

Never hardcode personal paths, LAN IPs, or usernames into scripts or docs. Configure target silicon via CLI flags or environment variables (defaults run cleanly on the local Apple M5 machine):

| Variable / Flag | Default | Purpose |
|---|---|---|
| `M5_TARGET_HOST` / `--ssh-host` | *(empty = local Mac)* | Optional remote Apple M5 host (e.g. `user@host`). Always pass `-o ServerAliveInterval=10 -o ServerAliveCountMax=3` on SSH/SCP/rsync |
| `M5_REMOTE_WORKTREE` | `<repo_root>` | Isolated remote build/test checkout when offloading heavy C++/Metal builds & `ctest` from a smaller laptop |
| `M5_MODELS_DIR` / `--out-root` | `./models` | Destination directory for newly encoded `.miv` artifacts; **never overwrite upstream weights** |
| `M5_TEMP_PORT` | `18080` | Isolated ephemeral `ninfer-metal-serve` port for benchmarks (terminate with `SIGTERM -> SIGKILL` after measurement) |
| `M5_PROD_PORT` | `8080` | Production server port monitored by idle checks (never killed or modified) |

**Non-negotiable guardrails:**
1. **Apple10+ only engine**: The inference engine requires **Apple10 (`MTLGPUFamilyApple10+`, Apple M5 series or newer)** and fails fast on Apple9/M4 or older GPUs. Older Macs (such as M4) serve **only as code hosts and remote clients** (`MIV.app` External mode / HTTP client scripts) — run **all** engine builds, CTests, Metal audits, and benchmarks on Apple10/M5 hardware. **NEVER run full `ctest` under `MTL_SHADER_VALIDATION=1`**; scope `MTL_SHADER_VALIDATION=1` strictly to the **single unit test covering a newly added/modified `.metal` kernel**, and run routine regression with the default Layer-1 `core` gate (`OMLX_M5_BUILD_EXTENDED_TESTS=OFF`, `LABELS core`, `~49` tests, `SV=0`, target `< 30s`).
2. **Clean isolation**: Run `ctest`, A/B benchmarks, and final verification with `HOME=/tmp/m5_clean_home` (preventing host `~/.config/ninfer-metal/ninfer-metal.toml` or stale prefix caches from polluting defaults) and explicit `--prefill-linear-mode w4a8 --prompt-lookup off`.
3. **Idle silicon check**: Before every GPU timing window, run `./scripts/m5_ctl.py --check-idle` (`active_requests == 0`, GPU/CPU background load `< 5%`, temp port free). Serialize builds/audits away from benchmark windows.
4. **Never alter or bypass** accuracy, determinism, or Apple10 `0 B` spill gates; never `git push` unless explicitly asked by the user.

---

## 2. Four Concrete Deliverables

Every end-to-end model bring-up or optimization cycle delivers:

1. **Dry-Run Gated Optimal `.miv` Artifact (`MIVFP4e`)**:
   - Plan first via `./scripts/inspect_and_plan.py` (`< 50 ms`, zero weight download/reads) running `packer/m5_artifact.py:resolve_source_plan` + `encoder/m5_mivfp4_quantize.py:plan_mivfp4_encode --dry-run`.
   - Lock tensor alignment & optimal layout before encoding (zero blind re-encodes): 3D fused experts (`experts.gate_up_proj`), FP8 `_scale_inv`, SpinQuant $R_1^T$ (single BLAS/Metal matmul), lossless `ModelComponent::{vision,mtp,ple}` preservation, `--colocate-moe-gate-up`, `--nax-pretile`, `--fwht64`, Q8 protection (`--keep-mtp-hc-q8`, `--hc-snr-fallback-db 18.0`), and **paired HC `(down, up)` SNR fallback + fast-kernel manifest self-check**.
   - Run the hardware-accelerated encode (`encoder/m5_mivfp4_quantize.py --closed-loop`) and verify via `omlx_m5_inspect_artifact --verify-payload` + SQNR gate; if Stage 2–4 profiling uncovers a real layout or outlier-layer bottleneck, targeted streaming repack or SNR-tuned re-encoding is explicitly permitted.
2. **Optional Multi-Variant Repack + Clean Full-Stack Packaging**:
   - Stream-repack existing `.miv`/FP8/MXFP4 without repeating long `imatrix` calibration; share calibration statistics if deriving multiple tiers.
   - Audit script sync (`./scripts/m5_ctl.py --audit-diff`), build `miv-app/build-app.sh` (`codesign --verify --deep --strict`), and run `tools/build_m5_release.py` (Apple system frameworks only via `otool -L` + SHA-256 manifest).
3. **Full-Roofline Squeezing on Target M5 Silicon**:
   - **`T=1` Pure AR Decode**: Verify `ar_async_steps > 0` (no `pld_needs_verifier` lock-out of `ar_pipe_[0..1]`) + GPU `PositionCoupledV1` feedback/rollback; eliminate launch overhead, 2-die UltraFusion barrier tax (`~8.5 us`), tail-wave under-occupancy, and repeated online `FWHT-64` (hoist into `SwiGLU`); target **85%–95%+ active-byte bandwidth utilization on Dense** and **70%–85%+ on light-active MoE**.
   - **Speculative Decode (`MTP` / `DFlash2`, `T=2..32` + `B=1..8`)**: Flatten verify ICB dispatches, hoist/coalesce MoE/GDN `in_proj` + `2-line L2` transpose, share QSA `M=2..8` indexer + `8-SG` Split-KV (including zero-`acc_hi` `8-SG r6/r16` exact Split-KV active under default `ExactNax`, `T=1` GQA-8 unlock so `t==1` never falls into `GQA-12`, `<=2K` Dense-step `AffineNaxSlice` K-only `-80%` indexer proj, and `>128K` 4-pass sharded histogram Top-512), fuse Apple10 NAX `BM=8` `80-TG <=62 GPR` 1-dispatch parallel `down_w + inject_w` HC (scaled up to `M<=32`; never split into 3 dispatches paying `+162` cross-die barriers) + 1-dispatch bounded-poll `kChainedGivenUp` Chained NAX MoE (`M<=16`) / bucketed `moe_nax` (`M<=32`), reuse `MAX_ROWS=8` & `r2_1pass` down (avoid multi-pass bitmap dedup at `M<=8`), prefer `DFlash2` (+ forced `BF16` draft KV, skipping `MTP`) with **zero-copy 2-tier narrow Draft Head** (`bn=32` pre-tiled `[0, prefix_n) ∪ [special_start, V)` view cutting `-61.3%` `lm_head` reads with zero extra scratch) and **default-ON packed incremental disjoint vocab slicing** (`S1B / Stage 5C`, `B=4/B=8 +3.48%/+5.56%`, microbench `+8.42%..+38.77%`), fuse `DFlash2-Q8` via `W8A16` (5L KV/QKV concat + `q8_zram_swiglu_bm8`, verifying the upstream model card's expected `is_causal` & `L_i+1` post-PLE `attn_hc_read` taps; `W8A16` suffices for `4.1 GOPS` `B=1 M=8`, while `INT8×INT8 W8A8` remains falsifiable for `total_m >= 32` Packed `B>=4` or large-`H` multi-row drafts) + **for large-hidden Dense (`H >= 4096`, `1.27–3.59 GiB` draft) evaluate dual-track `DFlash2-MIVFP4` vs `Q8` Pareto** (`~806 MiB/round` saving outweighs minor `AL` delta, whereas compact `~400–740 MiB` MoE drafts strictly stay on `Q8`) + keep `K=7` on Dense `B>=2` Packed & linear `B=1`, **and upgrade single-stream `B=1` across architectures (Dense and MoE) to the zero-copy 16-row hybrid speculative tree (`DFlash2` + `3..64`-gram compressed reverse prefix trie PLD [`S5A`, `6.65×–7.71×` less RAM than legacy hash+SAM] / online `TreeSuffixAutomaton` + 4-way `LookupAgreement` + real-BPE cost-gated forced grammar-chain draft skip [`S5B`, `-4.8%..-9.2%` wall] + isotonic upper-concave-envelope prefix priority preserving Option-A prefix order without flattening `ch=1` subtrees under Gumbel inversions [never `top_p`-truncating `q_draft` when parallel draft `slope << 1`] + `DraftAhead` GPU tail pipeline queueing `[patch_icb, trunk_icb]` immediately after main verify via `MTL4VisibilityOptionDevice` for `99.83%` GPU duty cycle + `in_thinking_phase_/saw_thinking_phase_` `w=8/w=16` width switch or MoE online logistic `VerifyBudget` + `tree_selector_top_k >= sample_top_k` + lossless `Tree Option A` residual rejection sampling + deferred next-round GDN prologue `tape` fold / single-barrier `compile_tree_commit` + independent `draft_attn_splits_w8`)**, plus **`B>=2` single-CB `PackedDraft -> packed_draft_to_verify_handoff -> PackedVerify -> PackedSelect` chain** and `B=1` single-CB `Draft->Bridge->Verify->Select` handoff (unlocking `top_k == 0`; **note Qwen4 P2–P4 superseded auto-resident via `PleRowCache` default `auto -> mmap` Q6 SSD offload + Tree16 `mmap` PLE overlap, opt-in `OMLX_M5_PLE_AUTO_PROMOTE_RESIDENT=1`**), 3-state phase temp + `<tool_call>` lossless Auto PLD, and falsifiable `int8/fp8` KV middle-tier evaluation when ample UMA is free and `affine4` slightly hurts `16K+` `AL`.
   - **Prefill (`≤512..256K+`) & Symmetric Concurrency (`B=1..8`)**: Saturate Apple10 NAX (`INT8×INT8 W4A8` + `FWHT-64`; on Dense `>=192 GiB` UMA unlock `8192U` workspace + direct-dest `W4A8 hybrid_concat4` `<= 10 KiB`; add Layer `L-1` dead-row MLP pruning [`S1A` + `last_layer_kv_only`], `BM=64` zero-Q-SRAM NAX block indexer [`S2A`, `gpr 76->61`], single-pass Ballot Top-512 block select [`S2B`, `0-bit` E-class preserving `page_scores` & descending-ID tie], and shallow/tail QSA `G=4` Split-KV [`S3B`, `c24..c128 -4.3%..-16.3%`]; on `E=256/512` MoE use `BM=64` baseline with 64-TG `par64` bucketing [`S4`, `24.4×` faster bucketing / `+4.03%..+9.02%` prefill] + unified `kloop32` MoE SwiGLU (`10,192 B`, `0 B` spill) / `kloop16` / `compact32` / Biased-SWAR + `576U/768U` buckets + **P4 2D `qwen4_ple_conv_prefill`, GDN Stage-2 `K_dv=8` (`Hv=32, cores>=64`), `t<=1024` `par16` fused router+bucket & concurrent `hc_inject`, `shared_expert` DAG overlap, and offload `trunk_pipe` (`num_pf_slots=1`, lazy ICB rebuild)** [note `E=256` W4A8 `BM=32/16`, dual-queue heterogeneous `het32+64`/`het16+64`, and the 3 P4 `BM=64` inflated kernels are falsified]; keep calibrated Dual-ANE wave/auxiliary offload open to falsification; gate only approximate INT8 attention behind `Sage2` while keeping mathematically exact FP16/BF16 QSA `G=4` / `GQA-12 MMA` active under default `ExactNax`), defer `max_tokens >= 1` prefix saves post-TTFT with same-queue async UMA copies, enable **lazy parallel `B=4` slots (`min(4, extra_slots)`, `-250 MiB/slot`), `PleRowCache` Q4/Q6 default SSD offload (`auto -> mmap`, Q6 default `98.3%` hit, `~16.5 GiB` UMA saved), and BF16 tiered `index_scores` (`{16K..1M}`, `-3.4–3.7 GiB`)**, and enforce symmetric cold-start chunking + time-based cost-model contended prefill chunking (`S6A`, `decode_debt_ms`, 64-tok aligned) + in-flight prefix fork mounting & `>32 KiB` safe-boundary BPE segment cache (`S6B`, `B=4 32K 3.05×`, BPE `5.15×–5.51×`) + min-`offset_` round-robin scheduling.
   - **Long Context, System Resilience, Multi-Turn Agent Workflows & On-Demand UMA Convergence (`2K..270K+`)**: Eliminate attention/indexer cliffs; guarantee `--rolling-prefix-cache` (`1×` in-place UMA slab), unified L3 `normalize_single_message_ordered` + `l3_canonical_index_` + `pregen_history_token_offset` (`24/24` synthetic tool-turn hits), **`KvPagePool` dirty-tail `patch_logical_range` + lock-free atomic `O(1)` accounting** (`8×204K` Host batch-prep `< 1 us`), **memory-wall `SharedPrefixCache` Active Resumed Junction Lease + `~NativeTask()` cancelled-prefill anchor rescue** (`0` lost junctions across 320 dynamic-tail turns), **layer-major v3 `.kvsc` QSA sparse NVMe restore (`S7A`, `>= 96K`, preserving Tree16, `256K` DF TTFT `-48.0%` / wall `-26.4%`)**, **10s idle whitelisted scratch release + `mmap PLE` Layer-0 async overlap (`S7B`, `-2.52..-4.77 GiB` idle gfx, `mmap 16K +3.74%`)** / Draft-submit `advise_rows()` prefaulting + `B>=2` async `stage_ple_packed` overlap / ActKV-KVMem offloading, **strictly opt-in `--cached-states int8` block-32 symmetric GDN state codec (`S7C`, `3.76×` compression, `1.93×–2.24×` faster than `copy_bytes`, GPU==CPU 0-bit, default MUST stay `exact`)**, and **4-step zero-throughput-loss on-demand UMA convergence** (① lazy secondary slots `1..N-1` outside the hot loop; ② `16K->64K->256K` watermark-tiered `index_scores` + Prefill ICB rebind; ③ `min(pos, sliding_window)` trimmed checkpoint `feature_history` + `4 MiB` small-buffer slab quantum; ④ low-initial-watermark power-of-2 GPU-Blit-expanded `KvPagePool` physical KV slab + cross-slot `rebind_all_profiles`, computing `effective_uncontended_prefill_cap()` headroom against `max_kv_pool_pages()` rather than current `physical_pages()`).
4. **Standardized 4-Table Benchmark Report & Raw JSONL Evidence**:
   - Generated by `./scripts/run_final_report.py` against ephemeral `ninfer-metal-serve` (`:18080`):
     - **Table 1**: Roofline attainment & stage evolution (`ms/tok`, `tok/s`, `% of Roofline`).
     - **Table 2**: Single-turn full matrix (`≤512..256K+` × `B=1..max_conc` × AR/Spec × `temp=0 / 0.6`), strictly separating **Per-Stream Decode**, **Aggregate Pure Decode** (excluding cold TTFT), and **E2E with Prefill** (`total_out / wall`), using coherent technical text + `<= 8`-token nonce (never random white-noise token IDs).
     - **Table 3**: Multi-turn `Thinking ON (temp=0.6)` long-session benchmark (`16K / 32K / 52K / 270K`): restored vs prefill tokens, follow-up TTFT (median/p95), `max_gap_ms`, `<think>` vs answer/tool `tok/s`, acceptance length `AL`, and UMA delta/leak check.
     - **Table 4**: Lossless precision, deep Passkey Needle recall, and per-optimization A/B keep/surgical-split/delete ledger.

---

## 3. Five-Stage Execution Pipeline (+ Surgical Sub-Stage `Xb`)

### Phase 0: Mandatory Upstream Model-Card Check, Zero-Weight Probe & Blueprint
0. **Upstream source & model-card check first**: Before packing or writing kernels for any target or draft model (`DFlash2` / `MTP`), read its upstream `README.md` model card, raw `config.json`, and `patches/` / `modeling_*.py` to lock all semantic switches (`is_causal`, feature tap definitions, `sliding_window`, `mask_token_id`, `rope_scaling`, `attention_mode`). Never silently overwrite upstream `config.json` fields in `packer/` — fail-fast on any unimplemented switch.
1. Run zero-weight probe:
```bash
python3 skills/m5-silicon-squeeze/scripts/inspect_and_plan.py \
  --model-dir <MODEL_PATH_OR_ARGS> \
  --state-out <WORK_DIR>/perf_state.json
```
Produces in `< 50 ms`: (1) zero-error `packer`/`encoder` transcode plan; (2) runtime compatibility class (`Class S` drop-in / `Class M` minor patch / `Class N` new primitive requiring a minimal HF-verified reference before optimization); and (3) hardware roofline targets.

### Stage 1: Architecture Bring-Up, One-Shot Encode & 5-Second Parity Gate
1. Close any `packer/`, `encoder/`, or `miv/src/model_config.cpp` gaps until `--dry-run` reports `0 missing_required_slots` and `0 unclassified_tensors`.
2. Run the optimal hardware-accelerated encode to `${M5_MODELS_DIR}/<Model>-MIVFP4e*` and pass `--verify-payload` + SQNR (re-encoding or streaming-repacking later only when Stage 2–4 profiling proves a layout or outlier-layer bottleneck).
3. **Mandatory 5-second `T=1 vs T=64` parity gate** (before any throughput tuning): compare first-token logits and generated text on real `>= 32`-token Q&A between `chunk_size=1` and `chunk_size=64` (`HOME=/tmp/m5_clean_home --prefill-linear-mode w4a8 --prompt-lookup off`) to catch single-vs-batch divergence immediately.
4. Record Stage 1 baselines (`T=1` AR, Spec, Prefill, long context) into `perf_state.json`.

### Stage 2: `T=1` Bandwidth/State Squeezing & Long-Context Cliff Removal
- Inspect the real `.miv` manifest first to verify active `format`/`layout`/`input_transform` (never assume fast-kernel hits).
- Follow all 18 laws in [references/apple10-hardware-laws.md](./references/apple10-hardware-laws.md) and the 6 authoring contracts in [references/microkernel-authoring-rules.md](./references/microkernel-authoring-rules.md).
- Run `python3 scripts/verify_apple10_sram_spills.py --build-dir build/release --discover-all --strict-all-psos` on Apple10 silicon (or `--libs <touched.metallib>`) — default `--all` covers only the 15–16 prefill/NAX libraries, whereas `--discover-all --strict-all-psos` checks Decode/Verify/Draft/GDN/QSA/HC PSOs too (`<= 16 KiB` global, `<= 10 KiB` high-occupancy, `0 B` spill).

### Stage 3: `T=2..8` Verify Flattening, Speculative Decode, NAX Prefill & Concurrency
- Flatten verify dispatch/barrier chains, align `DFlash2` taps to upstream definitions, apply `DFlash2-Q8 W8A16` fusion (or `DFlash2-MIVFP4` dual-track on large-`H`) + single-CB handoff + `G=4` QSA prefill + symmetric cold-start `B=1..8` concurrency + 16-row hybrid speculative tree & `TreeSuffixAutomaton` for `B=1` (see `[MoE-ONLY]` [references/moe-squeeze-playbook.md](./references/moe-squeeze-playbook.md) / `[DENSE-ONLY]` [references/dense-squeeze-playbook.md](./references/dense-squeeze-playbook.md)), separate semantic/architecture-family gating from hardware/alignment-invariant gating (`gpu_cores >= 64`, `h % 64 == 0`, `!RowExactPortableV1` — remembering `PositionCoupledV1` sets both `RowExactPortableV1` and `RowExactV1`), tune `Thinking ON (temp=0.6)` multi-turn L3 `PostDecode` caching + 3-state phase temp, and sweep PLE/ActKV offload switches.

### Stage 4: Single-Variable Real-Silicon A/B Verdict, Per-Step Independent Commit & Surgical `Xb`
After each integration round, evaluate on real M5 silicon (never judge M5 speed on M4):
- **Oracle-First before coding**: before writing any Metal kernel, scheduler, hybrid bucket, tree-valuation tweak, or narrow vocab subset, run a cheap 1-shot dump + offline replay/coverage probe to bound its free theoretical ceiling (e.g., `Qwen4` width oracle `+0.80%`, cliff-free `W=12` `+0.90%`, tree-shape valuation `<=0%`, `Hot-32K` coverage `86.85%–96.03%`). Close directions below threshold without coding.
- **KPI governance**: derive throughput targets strictly from measured per-depth survival rates × measured `sp_interval` (e.g., `AL 2.94–3.15 × 10.0–10.5 ms -> 280–314 tok/s`), never speculative targets; judge `W2` decisions primarily by **`seeded AL + sp_interval`** (with `CB1` GPU timestamps, never hardcoded estimates; probe/hot-L2 gains attenuate to as little as **`16%`** on live 16K serve, so validate under cold-cache `>= 2 GiB` + flush or live serve, and run SRAM-inflation occupancy pre-checks before chasing occupancy cliffs — see `apple10-hardware-laws.md` #42–#43).
- **Net win → Immediate per-step Git commit**: whenever a single step passes Apple10 `0 B` spill (`<= 16 KiB` SRAM) + targeted unit tests (`MTL_SHADER_VALIDATION=1` ONLY on the 1 unit test for a newly added/modified `.metal` kernel; never full `ctest` under `SV=1`) + real-silicon single-variable A/B net win, **record it in `perf_state.json` and commit a clean, independent local Git commit immediately** (never stack multiple uncommitted targets in the worktree).
- **Mixed sub-results → Surgical `Xb`**: isolate each sub-change via `git stash` or independent rollback switches, retain only winning sub-kernels (e.g., R6 keeping `80-TG 62-GPR hc_read _r6` while dropping `1-disp tree16 GDN`), and gate/dispatch by `gpu_cores >= 64`, `rows == 1 vs >= 2`, or exact geometry; **never blanket-revert winners or stack mixed diffs**.
- **Falsified / regressive**: **`git restore` immediately** to the last clean commit, physically deleting dead kernels, dead branches, and unused env switches (archiving the trial patch to `scratch/` for audit).

### Stage 5: Accuracy & Full CTest First → Freeze → Single Build/Package → 4-Table Report
Strictly follow this order (never package before accuracy & full tests pass):
1. **Accuracy & determinism gate on target artifact**: dual-run `0-bit` SHA-256 determinism, short/long PPL, and `16K..270K` deep Passkey Needle on the **actual production artifact** (`MIVFP4e` judged against BF16 semantics + its own `0-bit` determinism, never community `oQ4e`/MLX rounding).
2. **Single Layer-1 `core` test run + code freeze**: `HOME=/tmp/m5_clean_home ctest --test-dir build/release -L core --output-on-failure` (Layer-1 default gate: `OMLX_M5_BUILD_EXTENDED_TESTS=OFF`, `LABELS core`, `~49` tests with `MLX_FIXTURES=ON` / `~40` with `OFF`, `SV=0`, target `< 30s`; Layer-2 deep/historical suite is opt-in via `-DOMLX_M5_BUILD_EXTENDED_TESTS=ON` and `ctest -L extended`; `m3_mivfp4_tristate` fast numerical checks only by default — **never run full `ctest` under `MTL_SHADER_VALIDATION=1`**) + `swift test --package-path miv-app`; freeze code on green.
3. **Single full-stack package**: `./scripts/m5_ctl.py --audit-diff --strict` → `./miv-app/build-app.sh` → `python3 tools/build_m5_release.py`.
4. **Final 4-table report**: `./scripts/m5_ctl.py --check-idle` → `./scripts/run_final_report.py --mode live ...` → cleanly stop temporary `:18080` server.

---

## 4. Minimal Verification Matrix

| Phase | Mandatory Check | Explicitly Skipped (Avoid Bloat) |
|---|---|---|
| **Iteration (Stage 1–4)** | Stage 1 `T=1 vs T=64` parity; 1–2 targeted unit tests for touched module (`SV=0` default); `MTL_SHADER_VALIDATION=1` **ONLY on the 1 unit test covering a newly added/modified `.metal` kernel**; audit **two-tier gating (semantic arch+contract vs hardware/alignment invariants — never point-locking general fast paths)**, **`// [MODEL:<Name>]`**, **`RowExactPortableV1`**, **`plan_key_suffix()`**, and Apple10 `0 B` spill via exact runtime `.metallib` list (excluding unlinked microbench/canary libs) or `--libs <touched>` on real Apple10 silicon; run reverse-order A/B/A (`OFF->ON->ON->OFF`) reporting 2-round spread/noise | No full `ctest` per micro-edit; **never run full `ctest` under `MTL_SHADER_VALIDATION=1`**; no repeated full 256K evals; no Apple10 `MTLBinaryArchive` spill audit on Apple9 M4 |
| **Pure `0-ULP` Fusion (E-class)** | 512-token `max_abs_diff == 0` smoke + **0-bit SHA match** on pre-fixed non-repetitive prompts (`P-UNIQ-16K/64K`, never swapped post-hoc) | Skip PPL / Needle / acceptance reruns |
| **Precision / Quant / Draft / State (N-class)** | Align target artifact & oracle first; run short+long PPL (when tool exists), Passkey `9/9`, **exact-answer check** on pre-fixed `P-UNIQ-16K/64K` (recording SHA), FP64 cosine unit check, and live `seeded AL + sp_interval` gate (`2× Cold T=0` SHA-256 holds per-draft, not cross-draft; compare cross-draft `W4` by `AL`; cross-audit local vs HF SHA-256 before publishing) | Do not distort `MIVFP4e` to match `oQ4e`/MLX rounding; do not substitute offline `Val150` for live `seeded AL`; do not swap test prompts after seeing SHA mismatch |
| **Final Delivery (Stage 5)** | ① Target-artifact PPL + Passkey + `0-bit` determinism → ② Clean-`HOME` Layer-1 `core` `SV=0` `ctest -L core` (`< 30s`) + Swift tests → ③ Frozen single package + Mach-O audit → ④ 4-table report | Never package before tests & accuracy pass; **never run full `ctest` under `MTL_SHADER_VALIDATION=1`** |

---

## 5. Multi-Agent & Single-Agent Orchestration Adapter

This skill is completely orchestration-neutral:
- **Single-Agent Mode** (Claude Code / Codex / Antigravity / local CLI): execute Phase 0 → Stage 5 sequentially, keeping changes minimal and deleting losing experiments immediately.
- **Parallel Multi-Agent Mode** (Claude Code subagents + git worktrees, Codex parallel tasks, or Antigravity Swarm):
  - **Singularity / Root-Cause Lead** (highest reasoning tier): Phase 0 planning, Stage 4 M5 silicon A/B verdicts, `Class N` bring-up, and coupled edits touching `> 4` files or `> 5,000`-line core files (`qwen_forward.cpp`, `mtp_forward.cpp`, `native_backend.cpp`, `m5_mivfp4_quantize.py`).
  - **Narrow Kernel / Script Specialists** (high-throughput coding tier, isolated git worktrees, zero overlapping files): standalone `.metal` kernels, isolated `encoder`/`packer` modules, or benchmark scripts. Always export WIP diff (`m5_ctl.py --save-wip`) before deleting any worktree.
  - **Documentation & Skill Updates** (medium reasoning tier): README, changelogs, benchmark tables, and skill maintenance.
