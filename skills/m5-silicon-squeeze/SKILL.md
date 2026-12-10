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

- `[ALL / UNIVERSAL]` Hardware physics & 18 Apple10 laws: [references/apple10-hardware-laws.md](./references/apple10-hardware-laws.md) *(authoritative full playbook: [`docs/silicon-guides/m5-series-optimization-playbook.md`](../../docs/silicon-guides/m5-series-optimization-playbook.md))*
- Stage 1–8 hybrid MoE + GDN/QSA + DFlash2 squeezing manual, Large-MoE (`Flash-Next` / `512x10, GQA=12, q=4096`) & Dense Hybrid (`Qwen3.8-27B` / `64L, H=5120`) field summaries: `[MoE-ONLY]` [references/moe-squeeze-playbook.md](./references/moe-squeeze-playbook.md) & `[DENSE-ONLY]` [references/dense-squeeze-playbook.md](./references/dense-squeeze-playbook.md)
- `[ALL / UNIVERSAL]` Microkernel authoring & PR rules: [references/microkernel-authoring-rules.md](./references/microkernel-authoring-rules.md) *(certification gates: [`docs/standards/core-certification-standard.md`](../../docs/standards/core-certification-standard.md))*

## 0. Mandatory Scope-Based Reading Route (Prevent Cross-Architecture Misuse & Context Truncation)

Check `num_experts` of the target model first and load **only** the applicable scope files:

| Scope Tag | Applicability Condition | Required Reading / Forbidden Files |
|---|---|---|
| **`[ALL / UNIVERSAL]`** | **Every model** | This `SKILL.md` + [references/apple10-hardware-laws.md](./references/apple10-hardware-laws.md) + [references/microkernel-authoring-rules.md](./references/microkernel-authoring-rules.md) |
| **`[MoE-ONLY]`** | `num_experts > 1` (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `DeepSeek`) | Also read [references/moe-squeeze-playbook.md](./references/moe-squeeze-playbook.md). **DO NOT apply `dense-squeeze-playbook.md` to MoE.** |
| **`[DENSE-ONLY]`** | `num_experts <= 1` (`Qwen3.8-27B`, dense 8B–32B models) | Also read [references/dense-squeeze-playbook.md](./references/dense-squeeze-playbook.md). **DO NOT apply `moe-squeeze-playbook.md` to Dense.** |

| Critical Divergence | `[MoE-ONLY]` (`num_experts > 1`) | `[DENSE-ONLY]` (`num_experts <= 1`) |
|---|---|---|
| **Speculative `K`** | Dynamic `K` over compiled buckets `{3,4,5,7}` (skip `K=6`; probe `K=5` w/ `1%` hysteresis on `E>=512 T>=0.50`; `</think>` rebound) | Flat `M=2..8` verify (`+3.5%`) → **keep `K=7` on `B>=2` Packed & linear `B=1` (NEVER copy MoE `K`-pruning)**; **for peak single-stream `B=1`, upgrade to 16-row hybrid speculative tree (`DFlash2` + `3..64`-gram online SAM PLD + `in_thinking_phase_/saw_thinking_phase_` `w=8/w=16` width switch)** |
| **Draft & Kernels** | Small-`H` MoE prefers `DFlash2-Q8 W8A16`; split `routed_only_t1 (<=56 GPR)` + `shared_only`; `BM=64` heavy-tail prefill | Large-`H` (`>=4096`) requires **`DFlash2-MIVFP4` vs `Q8` dual-track Pareto** (`5L-KV` + Packed `5layer_offset`); non-blocking parallel-`uint2` ZRAM (never barrier-serialize to `63 GPR`); `48L` GDN `FP32` default; `8-SG r6/r16` + `8K concat4`; `M=16` layer fusion (`SwiGLU64 SK=1` / `BN=32 K>=4096` / 3-part `concat4_sk2` / `80-split sp=128,256` / `t>16 SK=1 vs B=1 SK=2` / `48L` GDN tree `<=62 GPR`) |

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
1. **Clean isolation**: Run `ctest`, A/B benchmarks, and final verification with `HOME=/tmp/m5_clean_home` (preventing host `~/.config/ninfer-metal/ninfer-metal.toml` or stale prefix caches from polluting defaults) and explicit `--prefill-linear-mode w4a8 --prompt-lookup off`.
2. **Idle silicon check**: Before every GPU timing window, run `./scripts/m5_ctl.py --check-idle` (`active_requests == 0`, GPU/CPU background load `< 5%`, temp port free). Serialize builds/audits away from benchmark windows.
3. **Never alter or bypass** accuracy, determinism, or Apple10 `0 B` spill gates; never `git push` unless explicitly asked by the user.

---

## 2. Four Concrete Deliverables

Every end-to-end model bring-up or optimization cycle delivers:

1. **One-Shot Optimal `.miv` Artifact (`MIVFP4e`)**:
   - Plan first via `./scripts/inspect_and_plan.py` (`< 50 ms`, zero weight download/reads) running `packer/m5_artifact.py:resolve_source_plan` + `encoder/m5_mivfp4_quantize.py:plan_mivfp4_encode --dry-run`.
   - Lock tensor alignment & optimal layout before encoding once: 3D fused experts (`experts.gate_up_proj`), FP8 `_scale_inv`, SpinQuant $R_1^T$ (single BLAS/Metal matmul), lossless `ModelComponent::{vision,mtp,ple}` preservation, `--colocate-moe-gate-up`, `--nax-pretile`, `--fwht64`, Q8 protection (`--keep-mtp-hc-q8`, `--hc-snr-fallback-db 18.0`), and **paired HC `(down, up)` SNR fallback + fast-kernel manifest self-check**.
   - Run **exactly one** hardware-accelerated encode (`encoder/m5_mivfp4_quantize.py --closed-loop`) and verify via `omlx_m5_inspect_artifact --verify-payload` + SQNR gate.
2. **Optional Multi-Variant Repack + Clean Full-Stack Packaging**:
   - Stream-repack existing `.miv`/FP8/MXFP4 without repeating long `imatrix` calibration; share calibration statistics if deriving multiple tiers.
   - Audit script sync (`./scripts/m5_ctl.py --audit-diff`), build `miv-app/build-app.sh` (`codesign --verify --deep --strict`), and run `tools/build_m5_release.py` (Apple system frameworks only via `otool -L` + SHA-256 manifest).
3. **Full-Roofline Squeezing on Target M5 Silicon**:
   - **`T=1` Pure AR Decode**: Verify `ar_async_steps > 0` (no `pld_needs_verifier` lock-out of `ar_pipe_[0..1]`) + GPU `PositionCoupledV1` feedback/rollback; eliminate launch overhead, 2-die UltraFusion barrier tax (`~8.5 us`), tail-wave under-occupancy, and repeated online `FWHT-64` (hoist into `SwiGLU`); target **70%–85%+ active-byte bandwidth utilization**.
   - **Speculative Decode (`MTP` / `DFlash2`, `T=2..8` + `B=1..8`)**: Flatten verify ICB dispatches, hoist/coalesce MoE/GDN `in_proj` + `2-line L2` transpose, share QSA `M=2..8` indexer + `8-SG` Split-KV (including zero-`acc_hi` `8-SG r6/r16` exact Split-KV active under default `ExactNax`), fuse Apple10 NAX `BM=8` HC / reuse `MAX_ROWS=8` & `r2_1pass` down (do NOT dedup routed experts at `M<=8`), prefer `DFlash2` (+ forced `BF16` draft KV, skipping `MTP`), fuse `DFlash2-Q8` via `W8A16` (5L KV/QKV concat + `q8_zram_swiglu_bm8`, never `W8A8`, verifying the upstream model card's expected `is_causal` value) + **for large-hidden Dense (`H >= 4096`, `1.27–3.59 GiB` draft) evaluate dual-track `DFlash2-MIVFP4` vs `Q8` Pareto** (`MIVFP4` `5L-KV` via `allow_large_mivfp4=true` + Packed `B>=2` `5layer_offset` `35 GPR / 0 B spill` + parallel-`uint2` `zram_swiglu64_fwht` across `sel_t <= 32`, saving `~806 MiB/round` & `0.81 GiB` UMA) + keep `K=7` on `B>=2` Packed & linear `B=1` when Dense `M=2..8` verify is flat (`+3.5%`; never copy MoE `T>=0.50` `K`-pruning without measuring `M`), **upgrading peak single-stream `B=1` to a 16-row hybrid speculative tree (`DFlash2` + `3..64`-gram online SAM PLD + 4-way `LookupAgreement` + `in_thinking_phase_/saw_thinking_phase_` `w=8/w=16` width switch + single-barrier `compile_tree_commit` overlap + independent `draft_attn_splits_w8`)**, plus single-CB `Draft->Bridge->Verify->Select` handoff (unlocking `top_k == 0` and keeping `ple_residency="auto"` resident up to `B<=4` within UMA HWM), MoE `B=1` dynamic `K` over compiled ICB buckets (skip `K=6`, sweet-spot probes + asymmetric upgrade hysteresis on steep `E>=512` `T>=0.50`, `</think>` rebound), and 3-state phase temp + `<tool_call>` lossless Auto PLD.
   - **Prefill (`≤512..256K+`) & Symmetric Concurrency (`B=1..8`)**: Saturate Apple10 NAX (`INT8×INT8 W4A8` + `FWHT-64`; on Dense `>=192 GiB` UMA unlock `8192U` workspace + direct-dest `W4A8 hybrid_concat4` `<= 10 KiB` mixing `mivfp4+q8` & `N=48` tails; on heavy-tail `E>=512` MoE keep `BM=64` with `kloop16`/`compact32`/Biased-SWAR + `576U/768U` intermediate buckets + large-UMA `chunk=8192` + `inline_q4_scores`, gating only approximate INT8 attention behind `Sage2` while keeping mathematically exact FP16/BF16 QSA `G=4` / `GQA-12 MMA` active under default `ExactNax`, `gdn_chunk_nax`), defer `max_tokens >= 1` prefix saves post-TTFT with same-queue async UMA copies, and enforce symmetric cold-start chunking + min-`offset_` round-robin scheduling (`t_first` aligned).
   - **Long Context & Multi-Turn Agent Workflows (`2K..270K+`)**: Eliminate attention/indexer cliffs; guarantee `--rolling-prefix-cache` (`1×` in-place UMA slab), unified L3 `normalize_single_message_ordered` + `l3_canonical_index_` + `pregen_history_token_offset` (`100% PostDecode` tool-turn hits), and optional PLE `mmap` / ActKV-KVMem offloading.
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
2. Run the single optimal encode to `${M5_MODELS_DIR}/<Model>-MIVFP4e*` and pass `--verify-payload` + SQNR.
3. **Mandatory 5-second `T=1 vs T=64` parity gate** (before any throughput tuning): compare first-token logits and generated text on real `>= 32`-token Q&A between `chunk_size=1` and `chunk_size=64` (`HOME=/tmp/m5_clean_home --prefill-linear-mode w4a8 --prompt-lookup off`) to catch single-vs-batch divergence immediately.
4. Record Stage 1 baselines (`T=1` AR, Spec, Prefill, long context) into `perf_state.json`.

### Stage 2: `T=1` Bandwidth/State Squeezing & Long-Context Cliff Removal
- Inspect the real `.miv` manifest first to verify active `format`/`layout`/`input_transform` (never assume fast-kernel hits).
- Follow all 18 laws in [references/apple10-hardware-laws.md](./references/apple10-hardware-laws.md) and the 6 authoring contracts in [references/microkernel-authoring-rules.md](./references/microkernel-authoring-rules.md).
- Probe new operator families with a `~50–100`-line cold-DRAM micro-probe (`working set >= 3–4 × C_SLC`) before templating; run `python3 scripts/verify_apple10_sram_spills.py --build-dir build/release --all` on Apple10 silicon (`<= 16 KiB` global, `<= 10 KiB` high-occupancy, `0 B` spill).

### Stage 3: `T=2..8` Verify Flattening, Speculative Decode, NAX Prefill & Concurrency
- Flatten verify dispatch/barrier chains, align `DFlash2` taps to upstream definitions, apply `DFlash2-Q8 W8A16` fusion + single-CB handoff + `G=4` QSA prefill + symmetric cold-start `B=1..8` concurrency (see `[MoE-ONLY]` [references/moe-squeeze-playbook.md](./references/moe-squeeze-playbook.md) / `[DENSE-ONLY]` [references/dense-squeeze-playbook.md](./references/dense-squeeze-playbook.md)), guard `M <= 8` vs `M = 9..64` MoE split with exact architecture+geometry predicates (remembering `PositionCoupledV1` sets both `RowExactPortableV1` and `RowExactV1`), tune `Thinking ON (temp=0.6)` multi-turn L3 `PostDecode` caching + 3-state phase temp, and sweep PLE/ActKV offload switches.

### Stage 4: Single-Variable Real-Silicon A/B Verdict + Surgical `Xb`
After each integration round, evaluate on real M5 silicon (never judge M5 speed on M4):
- **Net win**: record in `perf_state.json` and lock.
- **Mixed sub-results → Surgical `Xb`**: retain winning sub-kernels and gate/dispatch by `gpu_cores >= 64`, `rows == 1 vs >= 2`, or exact geometry; **never blanket-revert winners**.
- **Falsified / regressive**: **physically delete** dead kernels, dead branches, and unused env switches immediately.

### Stage 5: Accuracy & Full CTest First → Freeze → Single Build/Package → 4-Table Report
Strictly follow this order (never package before accuracy & full tests pass):
1. **Accuracy & determinism gate on target artifact**: dual-run `0-bit` SHA-256 determinism, short/long PPL, and `16K..270K` deep Passkey Needle on the **actual production artifact** (`MIVFP4e` judged against BF16 semantics + its own `0-bit` determinism, never community `oQ4e`/MLX rounding).
2. **Single full test run + code freeze**: `HOME=/tmp/m5_clean_home ctest --test-dir build/release --output-on-failure` + `swift test --package-path miv-app`; freeze code on green.
3. **Single full-stack package**: `./scripts/m5_ctl.py --audit-diff --strict` → `./miv-app/build-app.sh` → `python3 tools/build_m5_release.py`.
4. **Final 4-table report**: `./scripts/m5_ctl.py --check-idle` → `./scripts/run_final_report.py --mode live ...` → cleanly stop temporary `:18080` server.

---

## 4. Minimal Verification Matrix

| Phase | Mandatory Check | Explicitly Skipped (Avoid Bloat) |
|---|---|---|
| **Iteration (Stage 1–4)** | Stage 1 `T=1 vs T=64` parity; 1–2 targeted unit tests for touched module; `MTL_SHADER_VALIDATION=1` on touched `.metal`; audit **explicit arch+geom gating**, **`// [MODEL:<Name>]`**, **`RowExactPortableV1`**, **`plan_key_suffix()`**, and Apple10 `0 B` spill on real Apple10 silicon | No full `ctest` per micro-edit; no repeated full 256K evals; no Apple10 `MTLBinaryArchive` spill audit on Apple9 M4 |
| **Pure `0-ULP` Fusion** | 512-token `max_abs_diff == 0` smoke | Skip PPL / Needle / acceptance reruns |
| **Precision / Quant / Draft / State** | Align target artifact & oracle first; run short+long PPL, 32K+ Passkey Needle, and `temp=0.6` acceptance gate | Do not distort `MIVFP4e` to match `oQ4e`/MLX rounding |
| **Final Delivery (Stage 5)** | ① Target-artifact PPL + Passkey + `0-bit` determinism → ② Clean-`HOME` full CTest + Swift tests → ③ Frozen single package + Mach-O audit → ④ 4-table report | Never package before tests & accuracy pass |

---

## 5. Multi-Agent & Single-Agent Orchestration Adapter

This skill is completely orchestration-neutral:
- **Single-Agent Mode** (Claude Code / Codex / Antigravity / local CLI): execute Phase 0 → Stage 5 sequentially, keeping changes minimal and deleting losing experiments immediately.
- **Parallel Multi-Agent Mode** (Claude Code subagents + git worktrees, Codex parallel tasks, or Antigravity Swarm):
  - **Singularity / Root-Cause Lead** (highest reasoning tier): Phase 0 planning, Stage 4 M5 silicon A/B verdicts, `Class N` bring-up, and coupled edits touching `> 4` files or `> 5,000`-line core files (`qwen_forward.cpp`, `mtp_forward.cpp`, `native_backend.cpp`, `m5_mivfp4_quantize.py`).
  - **Narrow Kernel / Script Specialists** (high-throughput coding tier, isolated git worktrees, zero overlapping files): standalone `.metal` kernels, isolated `encoder`/`packer` modules, or benchmark scripts. Always export WIP diff (`m5_ctl.py --save-wip`) before deleting any worktree.
  - **Documentation & Skill Updates** (medium reasoning tier): README, changelogs, benchmark tables, and skill maintenance.
