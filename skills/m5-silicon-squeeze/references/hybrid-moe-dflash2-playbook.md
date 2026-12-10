# Hybrid MoE + GDN/QSA + DFlash2 M5 Squeezing Playbook (`Stage 1–8` Field Manual)

Field-tested engineering recipes, falsified traps, and a targeted **Large Hybrid MoE (e.g., `H=2560, 48L, 512x10 MoE, GQA=12, q_heads*head_dim=4096` / `Flash-Next`)** transfer checklist synthesized from an 8-stage end-to-end M5 Ultra optimization campaign (`e48adbbf -> f09546bc` on `Qwen4-35B-A3B`).

---

## 1. Stage 1–8 Optimization Recipes (Concrete Mechanics & Real-Silicon Gains)

### 1.1 Instrument the Full Wall-Clock Ledger Before Writing Kernels (`Stage 2A`)
- Split server wall time with closed-loop phase accounting (`OMLX_M5_PHASE_TIMING=1`: `ar_gpu`, `ar_gpu_idle`, `sp_draft_gpu`, `sp_verify_gpu`, `sp_sched_gap`, `sp_verify_to_draft`, `< 0.2%` closure error; also assert **`fc_n == spec_rounds && sp_select < 10 us`** on `T=0.6` `top_k=0` streams so single-CB chaining is proven active) + `omlx_m5_prefill_matrix_bench --profile-sublayers` (`moe_mlp`, `sage2_minf_attn`, `gdn_*`).
- Never optimize on intuition: `detok + SSE` took only `3.7 us/tok` and `sp_verify_to_draft` only `8.2–22.1 us/rnd`, while real bottlenecks were `ar_gpu_idle = 226.4 us/tok`, fragmented MoE/GDN dispatches, and `is_causal=false`.

### 1.2 Unlock Async AR Pipe (`ar_pipe_[0..1]`), GPU Feedback & P0 Guardrails (`Stage 3`)
- **Verify `ar_async_steps > 0`**: an unconditional `pld_needs_verifier = enable_gpu_verify` forced `any_speculative=true` even when `--spec-backend none`, cutting `ar_gpu_idle` from `226.44` to `4.36–4.58 us/tok` once fixed.
- **GPU `PositionCoupledV1` sampling feedback + zero-steady-state 1-step rollback**: write `feed_token[0]` on GPU (`position_sampling.metal`, `2,148 B` SRAM, `0 B spill`) and roll back cleanly on EOS / stop strings / `max_new_tokens` / phase-temperature transitions (`rollback_in_flight_ar()`) without polluting KV, GDN, or L3 caches.
- **P0 Trio**: (1) allow greedy Auto PLD when `temperature <= 0`; (2) force `strict_prefix_cap = true` (`8 GiB` auto cap saves `~27+ GiB` Peak UMA); (3) defer post-TTFT `~63 MiB` GDN checkpoint copy out of TTFT and coalesce multi-anchor writes.

### 1.3 `T=1` & `M<=8` MoE / GDN / HC Operator Squeezing (`Stage 1` & `Stage 4`)
- **`T=1` MoE 3-dispatch + hoist online `FWHT-64` out of `down`**:
  - Move `router_gemv` → `routed_only_t1` + barrier-free co-dispatched `shared_only` (`u9_p9r8`) → `down` (`40L MoE 2.49 -> 1.30 ms`, `decode_t1 5.05 -> 4.50 ms`, `W4 AR 182.9 -> 200.8 tok/s`).
  - Hoist `FWHT-64` into the end of `SwiGLU` writing `mid_buf` so it runs **once** instead of `~1,024×` across output TGs inside `down_v2_r2_bt` (`0` extra dispatches, `0` re-encoding).
- **`M<=8` Verify NAX/L2 Coalescing & GDN `in_proj` Fusion**:
  - Cross-token `2-line L2/SLC` grid transpose + wave tuning pushed 40L MoE `M=8` to `720–750 GB/s` (`verify_t8 10.72 -> 9.52 ms`).
  - Route `M<=8` GDN `in_proj_{qkv,z,a,b}` through `hybrid_concat4_bm8` or co-dispatched `concat2` to eliminate `60+` tiny barriers/layer-group overhead.
- **Zero-cost DFlash2 taps + `<= 56 GPR` QMV hot kernels**: fuse feature taps into the tail of post-PLE `attn_hc_read` (`-5` disp/bar, `0-ULP`); trim branches/buffers in bandwidth-bound QMV/`t1` kernels into the AGX `<= 56 GPR` allocation tier.

### 1.4 Split Long-Context QSA Strategy: Verify (`M=2..8`) vs Prefill (`T>=16`) (`Stage 5` & `Stage 8 WI2`)
Do **not** force one strategy on both regimes — Verify and Prefill showed **opposite** winners on Apple10:
- **`M=2..8` Verify Indexer (`3.29×`)**: drop the `t>=16` gate and run `qwen4_index_bt8_shared_scores*` (`36..45 GPR`, `8,960 B` SRAM) reading `pooled` keys **once** for all `t<=8` queries (`0.507 -> 0.154 ms` @ 16K `T=8`, `0-ULP`). Leave `select_u32` as 1-TG if `< 0.15 ms`.
- **`M=2..8` Verify Split-KV (`2.51×`)**: under cold `128 MB` SLC, a direct `8-SG (256t)` exact MMA Split-KV kernel (`53..54 GPR`, zero dead rows, zero union dispatch, `0.889 -> 0.334 ms`) beat union-block/pair prototypes cleanly across `affine4_planar` and HDR-safe `bf16->f32`.
- **`T>=16` Prefill Exact-Union Shared-KV (`2.47×`)**:
  - Adjacent `ratio=4` queries share `~75%` of Top-K blocks (`U ≈ 535–555` vs `4×512=2,048` single-token reads), and `1-token/TG` wastes 50% MMA rows.
  - **2-stage pipeline**: (1) `qwen4_qsa_prefill_union_g4` (`128t, 20 GPR, 8,224 B`, `0 B spill`): packs `(block_id << 4) | (1u << r)` into `uint32_t` (immune to `256K` overflow), loads odd `r` reversed for a **21-barrier pre-sorted bitonic fast path** (with 66-barrier unsorted fallback), OR-deduplicates `mask4`, emits dense sentinel `0x80000000u | complete`, and appends exact `<=2` causal tail blocks; (2) `qwen4_sparse_attention_prefill_g4_nax_{affine4_planar,bf16}_hd256` (`256t / 8-SG`, `14,624 B`, `0 B spill`, `2 TGs/core = 16 SGs/core`): dual-half `[16, 256]` MMA (Half 0 `t0,t1`, Half 1 `t2,t3`, zero dead rows), loads & dequantizes KV **once** per union block into `tg.buf.kv`, masks columns per-query via `mask4` and `at <= cache_start + t_r`. Results: `16K sage2_minf_attn 490.43 -> 198.83 ms`, HTTP Prefill `4K 9312 -> 11410`, `16K 9215 -> 10868`, `128K 8820 -> 10201`, `256K 8477 -> 9685 tok/s`.

### 1.5 `DFlash2` Four-Piece Squeeze, Q8 3-Step Promotion & Single-CB Chain (`Stage 2B/6A/6B/6C`)
- **Full-2048 Draft Window Four-Piece (`2.56 -> 1.51 ms`)**: `2-tok/TG GQA Split-KV` (`-0.80 ms`) → `80-core SK=8 NAX` (`-0.18 ms`) → `5L Context KV` + `rope_cache_append_5layer` → `selector_finish 512t`.
- **Q8 Draft 3-Step Rule (`W8A16` only — never `W8A8`)**:
  - `B=1 M=8` draft is `~4.1 GOPS` (100% bandwidth + dispatch bound). Run **stop-loss gate (`Stage 6A`)** first using the upstream model card's expected `is_causal` (`true` for SpecForge, `false` for incoai) and seeded `AL` loss `<= 1.5%`.
  - Fuse `W8A16` (`93 -> 73` backbone / `116 -> 78` fused disp): `5L Context KV` (`0xF0000100`, enforce `capacity * 5 <= ctx_buf_rows`), `5L Backbone QKV` (`0xF0000200+L`, single + Packed `B>=2`), and `q8_zram_swiglu_bm8_bns16_sk{1,2,4,8}` (inline `xsum` via `simd_shuffle_xor`, `60..61 GPR / 0 B spill`, guard `is_slice`, keep `SK=8`). Add a separate `draft_is_q8` prior (`1.44 ms` vs BF16 `1.74 ms`) in `SpecControllerConfig`.
  - When auto-promoting Q8 in C++, parse `config.json` and require the model family's expected `is_causal` boolean (else fall back cleanly to BF16).
- **Single-CB `Draft -> Bridge -> Verify -> Select` (`-0.22..-0.30 ms/rnd`, `18/18` `0-bit` SHA)**: one 32-thread bridge kernel (`omlx_m5_draft_to_verify_handoff`, `17 GPR / 0 B spill / 0 B SRAM`, adapting `selector_top_k=16 -> max_proposal_k=32`) + `replay_icb_batch`, zero changes to `metal.mm`, unlock `top_k == 0` CPU fallback in `finish_prepared_select` + keep `ple_residency="auto"` resident up to `B<=4` within 85% HWM (otherwise `fc_n == 2*rounds` silently kills single-CB), `selector_fallback != 0 -> abort_verify()` safety retry, and split combined CB latency back into `SpecController` EMA.

### 1.6 `B=1` Dynamic Depth `K` + 3-State Phase Temperature + Lossless `<tool_call>` Auto PLD (`Stage 5 WI3` & `Stage 7`)
- **Sparse MoE `B=1` Dynamic `K`**: never hardcode `K=7`. Optimize only across precompiled exact Verify ICB buckets (skip `K=6` if `M=7` pads to `8`!); warm high-temp `T>=0.50` at `K=4..5` (`<=0.25` at `K=7`), add asymmetric hysteresis (`1%` upgrade vs `3%/8%` downsize + sweet-spot `K=5` 36-round probe on steep `E>=512` MoE `T>=0.50` to avoid `K=7 (M=8)` cliffs), and `on_thinking_phase_exit()` instant rebound (`W2 +38.6 tok/s`).
- **3-State Phase Temp (`0.65 / 0.4 / 0.2`)**: activate only when client omits `temperature`; inside `<tool_call>` (`<=0.25F`) allow strictly lossless Auto PLD (never clamp to `T=0`); keep `should_index_prompt_lookup()` active from prefill/`<think>` onward; safely roll back `in_flight_ar_` on phase flips.

### 1.7 Symmetric Cold-Start Concurrency & Exposing Competitor `single` Illusions (`Stage 8 WI1`)
- **Symmetric cold-start + min-`offset_` queue**: fixing `skip_initial_512_split` (preventing 1 early slot from grabbing `4096` while trailing slots split to `512`), holding chunk 0 synchronously on multi-slot servers (`hold_first_chunk_for_conc`), and sorting `non_batchable` prefill by smallest `offset_` with round-robin tie-breaking turned `conc B=4` from `157.24 -> 344.37 tok/s` (`t_first` spread `0.0–0.1 ms`) and `B=8 e2e` from `145.75 -> 180.7–183.0 tok/s`.
- **Decode metric discipline**: engines that serialize prefill across slots push trailing slots' TTFT to `4.9–10.2 s` (vs `5.8 s` lockstep) so late streams run uncontended at `B=1` and inflate median `single`, while cutting true concurrent `agg` in half (`195–201` vs `344–377 tok/s`). Always report `single`, `agg`, and `e2e` side by side.

---

## 2. Falsified Negative Experiments & Subtle Traps (Do Not Repeat)

### Measured Losers (Deleted / Kept Disabled)
- `MOE_DEDUP=1` / `M<=8` bitmask dedup (`+1.37 ms/rnd` on `E=256`, `+2.31 ms @ M=4` / `+5.56 ms @ M=8` on `E=512`); `MOE9_BT_MAX_T=4` (`+0.70 ms/rnd`); `SK=4 + CONCAT4_T128` (`+0.049 ms` `T=1`, `+0.283 ms` `T=8`).
- Heavy-tail `E=512` `W4A8 MoE BM=16/32` & `BN=128` (lost across `T=256..4096` by splitting hot experts `2–4×` and halving `grid_x`; instead keep `BM=64` with `kloop16`, `compact32` zero-extra-SRAM stash, and Biased-SWAR LUT).
- Inline `affine_nax _fwht64` (`70 GPR`), `MOE9_SWIGLU_V3`, `MLP_HC+Router`.
- Draft `W8A8`, `HEAD_SK` sweep, and cross-round `InFlightDFlashDraft` (`< 0.6%` gain, high complexity).
- `M<=8` QSA Verify union/pair prototypes (`2.51×` slower than `8-SG` exact MMA under cold `128 MB` SLC).
- **Over-compressing GPR on NAX `matmul2d BK=32` prefill attention**: forcing `KeepQ=false` dropped `123 -> 112 GPR` but regressed **`+26.8 ms`**; `117–123 GPR @ 0 B spill` (`2 TGs/core`) with resident Q is optimal on Apple10 NAX `matmul2d`.
- **Larger-grid `T=1` MoE trap**: on `512×10`, `moe9_down_v2_r2` (`1,280 TGs`) doubled `[10, 640]` intermediate SRAM loads and ran **`+0.094 ms/tok` slower** than `down_v2_r4` (`640 TGs`); `qmv_narrow_r1` also lost (`+0.021 ms`).
- **Dense 27B measured losers**: `q4_zram (BN=16)` on wide `lm_head` (`+0.27 ms B=1`, `-8.3 agg B=4` — deleted); ZRAM `simdgroup_barrier` + `unroll(disable)` (`63 GPR` killed MLP: `+0.35/+2.54/+5.67 ms` @ `M=8/16/24`) & default `126-GPR bm32` (`M=24: 18.85 vs 18.49 ms`); `48L` Dense `GDN_STATE_DTYPE=fp16` (`chunk=512 PPL -4.10%`); `8-SG r48` (`128–144 B` spill); and copying MoE `T>=0.50` `K`-pruning onto flat-verify Dense (`B=1: 122–150 vs 156.5`, `B=4: 119–135 vs 166.6`).

### High-Impact Engineering Traps
1. **`PositionCoupledV1` + `ExactNax` double-gating trap**: Default `ninfer-metal-serve` enables `position_coupled_v1` (both `RowExactPortableV1` and `RowExactV1`) AND `ninfer-metal.toml` defaults `prefill_attention_mode = "exact_nax"`. Never gate QSA/Sage2 attention on `linear_policy != RowExactPortableV1`, and **only gate approximate INT8 behind `Sage2` — keep mathematically exact FP16/BF16 QSA NAX/MMA active under `ExactNax`** (`used_sage2 == 0`), verifying active execution in both modes.
2. **Client `--tag` prompt poisoning & random `uuid4` nonce variance**: Embedding tags alters open-ended continuation, and unseeded `uuid4`-nonce `Conc B=1` / `W4` swings `±15–20 tok/s` — always validate deltas via OpenAI seeded `0-bit` runs or `>= 10`-sample medians + `phase_receipt` `sp_interval` & `AL`.
3. **`can_chain_spec` / `ar_pipe` silent kills (`ple_residency="auto"` + `top_k == 0`) & empty PLD index**: Under `max_concurrency > 2`, downgrading to `mmap` PLE sets `qwen4_needs_cpu_ple_staging()` and kills single-CB chaining & async AR, and `top_k == 0` previously bypassed `can_chain_spec`. Always verify `fc_n == spec_rounds && sp_select < 10 us` via `OMLX_M5_PHASE_TIMING=1`, and keep `should_index_prompt_lookup()` active from prefill/`<think>` onward.
4. **`max_tokens=1` TTFT tax, `576U/768U` bucket cliff & `8K` chunk `SIGBUS`**: Allow `max_new_tokens >= 1` deferred post-TTFT prefix saves with same-queue `execute_batch_async` UMA copies; include `576U/768U` capacity buckets for protocol wrapping (`512 -> 516`); audit every fixed `std::array<U32, 4096>` position buffer before enabling `chunk=8192`.

---

## 3. Verified Field Summary: `Qwen3.8-Flash-Next` (`H=2560, 48L, 512x10 MoE, GQA=12, DFlash2 q=4096`)

All transfer patterns above were verified end-to-end on `M5 Ultra` (`0 B` spill across `15` metallibs / `3,606` PSOs, Passkey `9/9`, Clean `12/12`, Rollback `6/6`):
- **Prefill (`≤512: 3,536`, `4K..128K: 6,102..5,963`, `256K: 5,740 tok/s`)**: Exact FP16/BF16 `GQA-12 MMA16SG` & `G=4` 3-Tile QSA NAX active under default `ExactNax` + `Sage2`, `BM=64 kloop16`/`compact32`/SWAR + `576U/768U` buckets, large-UMA `chunk=8192` + `inline_q4_scores`, deferred `max_tokens=1` prefix save + async UMA GDN copy (`W3 p50 TTFT = 277.9 ms`, `11/11` tools).
- **Decode & Speculative (`Conc B=1` 10-sample median `185.66` / mean `187.03 tok/s`, `B=4 272.16 agg`, `W1 245.5–254.2`, `W2 171.2–172.4`)**: Apple10 NAX `BM=8` 1-dispatch HC mega-kernel (`T=2..8`), `r2_1pass` (`rows<=5`), `incoai` `is_causal=false` `DFlash2-Q8` promotion, `ple_residency="auto"` (`B<=4`) + `top_k==0` single-CB chain, and steep `512×10` `T>=0.50` sweet-spot probing (`K=5`) with `1%` upgrade hysteresis.

---

## 4. Verified Dense Hybrid Playbook: `Qwen3.8-27B` (`H=5120, F=17408, 48L GDN + 16L GQA=6 hd=256, V=248320`)

Dense 27B differs sharply from sparse MoE (`15.4 GB` streamed per forward, `62%` MLP weight traffic, `M=2..8` verify up only `+3.5%`). Five-stage field-verified gains (`99d919f2 -> b550064b`, `0 B` spill across `15` metallibs / `3,642` PSOs, `14/14` CTests, `6/6` `0-bit` SHA, `chunk=512 PPL 1.907194 cos=1.0`):

1. **Stage 1 — Scheduling & Upstream Contract Unlock**: Enable `Option A` single-CB handoff, `SymCold` concurrent chunk-0 hold, `tdom_t1`, `512U/16384U` buckets, heterogeneous Packed Batch (`<=64`), and upstream `z-lab/Qwen3.8-27B-DFlash2` `"is_causal": false` auto `DFlash2-MIVFP4` (`Conc B=4 Agg 133.4 -> 291.1 tok/s`).
2. **Stage 2 — Dense Parallel-`uint2` ZRAM & Single-Pass `FWHT-64` Hoist**: Replace `63-GPR` barrier serialization with non-blocking parallel `uint2` (`72/78 GPR, 0 B spill`, `BM=16` 2-pass default), and hoist `emit_fwht64_bf16` outside for `M>8` / `N>=4096` into single-pass `zram_bm{16,32}` (`whole_trunk M=16/24 -18.7%/-20.4%`, `verify 24.57 -> 21.36 ms`).
3. **Stage 3 — 48L Dense GDN 80-Core Saturation & `hybrid_concat4 BM=16/32`**: Unlock sliced `t1_s8_p4` (`hv=48 < 80` cores -> `384` TGs) + 1-dispatch `verify_t8_s{4,8}_mega` (`Qwen4L2=false, SigmoidGate=false`) + Packed GDN mega-kernels + `hybrid_concat4 BM=16/32` (`gdn_qkvz/attn_qkv -33%`, `Pure AR 59.4 -> 60.1 tok/s`, `B=4 335.5 agg`); falsify `FP16` state (`-4.10%` PPL) and lock `FP32` default.
4. **Stage 4 — `8-SG r6/r16` Exact Split-KV + `8K` Prefill Workspace + Direct-Dest `W4A8 concat4`**: Switch `16L GQA=6 hd=256` to zero-`acc_hi` `8-SG r6/r16` (`114–121 GPR`, `4.3 KiB` SRAM, uniform top-level barriers) enabled under default `ExactNax` + `PositionCoupledV1` (`AR 61.20 / 27K 58.67`, `27K verify -18.2%`); enable `8192U` workspace (`>=192 GiB` UMA) + direct-dest `w4a8_nax_hybrid_concat4` (`9,216 B <= 10 KiB`, mixed `mivfp4+q8` & `N=48` tails, `192->48` GDN / `48->16` Attn @ `166 TFLOPS`), lifting `ExactNax 8K = 2,833 tok/s` and `Sage2+MI 61K/106K = 2,868–2,876 / 2,824 tok/s (NIAH True)`.
5. **Stage 5 — Large-Hidden Dense Dual-Track `DFlash2-MIVFP4` Pareto & Flat-`M` `SpecController`**: Add `DFlash2-MIVFP4` `5L-KV` (`allow_large_mivfp4=true`) + Packed `B>=2` `5layer_offset` (`35 GPR / 0 B SRAM / 0 B spill`) + parallel-`uint2` `swiglu64_fwht` (`sel_t <= 32`) and calibrate 80-core priors (`AR=16.32, MIVFP4=2.40, Q8=3.05, draft_slot_slope=0.38`, `K=7` on `B=1` & `B=4`): **`DFlash2-MIVFP4` (`17.00 GiB` UMA)** wins across `Pure AR 61.40 (27K 58.70)` / `W4 163.50–163.93` / `W1 170.97` / `W2 Thinking ON 171.67–172.23` (`draft 2.33 vs Q8 2.98 ms`, `sp_select 0.54–0.60 us`) / `Conc B=4 90.86 / 345.59 agg / 143.47 e2e`, beating `Q8` (`17.81 GiB` UMA, `B4=335.90 agg`) while saving **`0.81 GiB` UMA**.
