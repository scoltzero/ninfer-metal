# `[Scope: MoE-ONLY]` Sparse MoE + Hybrid GDN/QSA + DFlash2 M5 Squeezing Playbook

> **[Scope: MoE-ONLY]** — Applies **exclusively** to sparse MoE models (`num_experts > 1`, e.g., `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `DeepSeek`).
> - For **Dense models (`num_experts <= 1`)**, **DO NOT apply this file's `K`-pruning, MoE bucketing, or `BM=64` rules** — read [dense-squeeze-playbook.md](./dense-squeeze-playbook.md).
> - Universal hardware laws & pitfalls: [apple10-hardware-laws.md](./apple10-hardware-laws.md).

Field-tested engineering recipes, falsified traps, and a targeted **Large Hybrid MoE (e.g., `H=2560, 48L, 512x10 MoE, GQA=12, q_heads*head_dim=4096` / `Flash-Next`)** transfer checklist synthesized from an 8-stage end-to-end M5 Ultra optimization campaign (`e48adbbf -> f09546bc` on `Qwen4-35B-A3B`).

---

## 1. `[MoE-ONLY]` Apple10 MoE & DFlash2 Laws (Relocated Verbatim from Laws 8–9)

8. **MoE vs Large-Hidden Dense Speculative Backend (`DFlash2-Q8` vs `DFlash2-MIVFP4` + Single-CB Handoff), `Routed + Shared` Tri-Regime Split & Dynamic `K`**: Prefer `DFlash2` (+ forced `BF16` draft KV, skipping embedded `MTP` to save `15–50 GiB` UMA) when an upstream `DFlash2DraftModel` exists. For `DFlash2-Q8`, pass a seeded `AL` stop-loss check honoring the upstream model card's expected `is_causal` boolean, then use **`W8A16` fusion only** (`5L Context KV` `0xF0000100` guarding `capacity*5 <= ctx_buf_rows`, `5L Backbone QKV` `0xF0000200+L`, and `q8_zram_swiglu_bm8_bns16_sk8` @ `60–61 GPR / 0 B spill` eliminating `5× xsum` — NEVER write `W8A8`), verify `config.json` `is_causal` matches the model family's upstream expectation (`true` for SpecForge, `false` for incoai / z-lab 27B) before auto-promoting Q8, and fuse steady-state `B=1` `Draft -> Bridge -> Verify -> Select` via 32t `omlx_m5_draft_to_verify_handoff` (`17 GPR / 0 B spill`) + `replay_icb_batch` (must support `top_k == 0` CPU fallback and keep `ple_residency="auto"` resident up to `B<=4` within 85% UMA HWM so `qwen4_needs_cpu_ple_staging()` does not silently kill single-CB chaining and async AR). **Large-hidden Dense exception (`H >= 4096`, e.g., `Qwen3.8-27B` draft BF16 `3.59 GiB` / Q8 `2.07 GiB` / MIVFP4 `1.27 GiB`)**: run dual-track **`DFlash2-MIVFP4` vs `Q8`** Pareto evaluation — once `MIVFP4` `5L-KV` (explicit `allow_large_mivfp4=true`), Packed `B>=2` `5layer_offset` (`35 GPR / 0 B spill`), and parallel-`uint2` `zram_swiglu64_fwht` (`sel_t <= 32`) are fused, halving draft weights saves **`~806 MiB/round` (`0.81 GiB` UMA, `2.33 vs 2.98 ms` draft GPU)** and outweighs minor `AL` differences across `W4 / W1 / W2 / Conc B=4`. For **`top_k` routed + `1` shared expert** MoE (`Qwen4-35B-A3B` / `Qwen3.8-Flash-Next`), split across three regimes: (a) **`M = 1`**: decouple `shared_only` from `routed_only_t1` (`<= 56 GPR`, co-dispatch barrier-free with `router + sgate`) and hoist online `FWHT-64` into `SwiGLU`; (b) **`M = 2..8`**: use `coloc_swiglu_v2_bt` / `r2_1pass` (`rows<=5`) / NAX `BM=8` HC, `2-line L2/SLC` transpose, and GDN `in_proj` `concat4` (NEVER routed-expert dedup); (c) **`M = 9..64`**: switch to bucketed `moe_nax` + inline `0-ULP` route scaling with exact geometry gating (`(num_experts == 256u && h == 2048u)`). On heavy-tail `E>=512` W4A8 prefill, keep `BM=64` with `kloop16`/`compact32`/Biased-SWAR + `576U/768U` intermediate buckets, enable `chunk=8192` + `inline_q4_scores` on large UMA (auditing fixed `std::array<U32, 4096>` buffers first), and defer `max_new_tokens >= 1` prefix saves post-TTFT with same-queue async UMA copies. Never lock `B=1` MoE to `K=7`: optimize across compiled Verify ICB buckets (skip `K=6`), add `</think>` instant rebound and `draft_is_q8` priors, and on steep `E>=512` `T>=0.50` streams probe the sweet-spot bucket (`K=5`, longer interval) with asymmetric `1%` upgrade hysteresis to avoid `K=7` (`M=8`) slowdown cliffs. Account for $U(M) = E(1 - ((E-K)/E)^M)$ under `B=4..8`. **Conversely, Dense verify reads weights once per `BM=8` tile** (`M=2..8` only `+3.5%`: `19.61 -> 20.30 ms`, `1.202×..1.244× vs AR`), so **`K=7` dominates `K=3/4/5` on both `B=1` and `B=4`** — never copy MoE `K`-pruning onto Dense without measuring the real `M`-curve (`draft_slot_slope ≈ 0.38`). *(Dense contrast also quoted verbatim in [dense-squeeze-playbook.md](./dense-squeeze-playbook.md).)*
9. **Mandatory Upstream Model-Card & Source Semantics Check (`DFlash2` / Target Configs)**: Before porting, packing, or writing kernels for any target or draft model, **ALWAYS inspect the upstream source first** — the model card `README.md`, raw `config.json` (including export metadata like `specforge_artifact`), `patches/`, and `modeling_*.py` — to lock every semantic switch (`is_causal`, tap definitions, `sliding_window`, `mask_token_id`, `rope_scaling`, `attention_mode`). Packers/loaders MUST **fail-fast** on unimplemented semantic flags and **NEVER** silently overwrite `config.json` fields (e.g., forcing `is_causal=False`) or validate-and-drop them without forwarding to the kernel:
   - **SpecForge / SGLang PR `#55681` (`Qwen4-35B-A3B`)**: tap `norm` after layer `L_i + 1` post-PLE `attn_hc_read` (final layer after `final_hc_read`); honor `is_causal: true` ("5 causal GQA layers") end-to-end in packer, loader, and Metal attention (`k_pos <= ctx + t`).
   - **`incoai` (`Qwen3.8-Flash-Next`)**: capture 4-stream HC mean (`qwen4_capture_hc_stream_mean`, 0 SRAM) at completed target layers `[5, 15, 25, 35, 45]` and allow `q_heads * head_dim > hidden_size`.

---

## 2. `[MoE-ONLY]` Stage 1–8 Optimization Recipes (MoE / GDN / QSA / DFlash2 / Dynamic `K`)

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

---

## 3. `[MoE-ONLY]` Measured Losers & MoE-Specific Pitfalls (Relocated Verbatim)

### Measured Losers (Deleted / Kept Disabled)
- `MOE_DEDUP=1` / `M<=8` bitmask dedup (`+1.37 ms/rnd` on `E=256`, `+2.31 ms @ M=4` / `+5.56 ms @ M=8` on `E=512`); `MOE9_BT_MAX_T=4` (`+0.70 ms/rnd`); `SK=4 + CONCAT4_T128` (`+0.049 ms` `T=1`, `+0.283 ms` `T=8`).
- Heavy-tail `E=512` `W4A8 MoE BM=16/32` & `BN=128` (lost across `T=256..4096` by splitting hot experts `2–4×` and halving `grid_x`; instead keep `BM=64` with `kloop16`, `compact32` zero-extra-SRAM stash, and Biased-SWAR LUT).
- Inline `affine_nax _fwht64` (`70 GPR`), `MOE9_SWIGLU_V3`, `MLP_HC+Router`.
- Draft `W8A8`, `HEAD_SK` sweep, and cross-round `InFlightDFlashDraft` (`< 0.6%` gain, high complexity).
- `M<=8` QSA Verify union/pair prototypes (`2.51×` slower than `8-SG` exact MMA under cold `128 MB` SLC).
- **Over-compressing GPR on NAX `matmul2d BK=32` prefill attention**: forcing `KeepQ=false` dropped `123 -> 112 GPR` but regressed **`+26.8 ms`**; `117–123 GPR @ 0 B spill` (`2 TGs/core`) with resident Q is optimal on Apple10 NAX `matmul2d`.
- **Larger-grid `T=1` MoE trap**: on `512×10`, `moe9_down_v2_r2` (`1,280 TGs`) doubled `[10, 640]` intermediate SRAM loads and ran **`+0.094 ms/tok` slower** than `down_v2_r4` (`640 TGs`); `qmv_narrow_r1` also lost (`+0.021 ms`).

### MoE-Specific Pitfalls

- **Silent HC slow-kernel fallback**: `block_inject_weight` encoded as `oq_rowsplit_k128_v1` caused 96 layers to fall off fused HC until `inj_nax_v2` was read from `(p.flags & 2u)` and Encoder coupled `(down, up)` Q8 fallback.
- **4-point `M <= 64` verify cap**: Raising `packed_batch` above `24` requires updating all 4 sites in lockstep (`run_packed_batch_impl`, `ensure_hc_normed_fwht_buf` + `fused_hc`, fused router cap `64`, `max_batch_verify_tokens`).
- **Silent `is_causal: true -> false` draft mask mismatch (`Qwen4-35B-A3B` DFlash2)**: Upstream `README.md` stated *"5 causal GQA layers"* and source `config.json` had `"is_causal": true`, yet `packer/m5_artifact.py` overwrote `is_causal=False`, `dflash2_program.cpp` ignored it, and `dflash_forward.metal` ran bidirectional attention — dropping Round 8 logits cosine to `0.9795` and flipping slot 7. Always read upstream model cards first, fail-fast on unsupported flags, and propagate `is_causal` into the Metal kernel.
- **Heavy-tail `E>=512` W4A8 MoE `BM=16/32` regression, `512` bucket cliff, `8K` chunk `SIGBUS` & `max_tokens=1` TTFT tax**: Keep `BM=64` with `kloop16`/`compact32`/Biased-SWAR (smaller `BM` splits hot experts `2–4×`), add `576U/768U` intermediate buckets for protocol overhead (`512->516`), audit fixed `std::array<U32, 4096>` position buffers before enabling `chunk=8192`, and allow `max_new_tokens >= 1` deferred post-TTFT prefix saves with same-queue async UMA copies.
- **Steep `E>=512` `T>=0.50` `K=7` cliff & `uuid4` nonce variance**: On `512×10`, `K=7 (M=8)` hits a `-17 tok/s` cliff at `T=0.6`; probe sweet-spot `K=5` (36 rounds) with `1%` asymmetric upgrade hysteresis, and evaluate single-stream decode deltas via `>= 10`-sample medians + `phase_receipt` `sp_interval` & `AL` rather than single noisy `uuid4`-nonce runs.

---

## 3. Verified Field Summary: `Qwen3.8-Flash-Next` (`H=2560, 48L, 512x10 MoE, GQA=12, DFlash2 q=4096`)

All transfer patterns above were verified end-to-end on `M5 Ultra` (`0 B` spill across `15` metallibs / `3,606` PSOs, Passkey `9/9`, Clean `12/12`, Rollback `6/6`):
- **Prefill (`≤512: 3,536`, `4K..128K: 6,102..5,963`, `256K: 5,740 tok/s`)**: Exact FP16/BF16 `GQA-12 MMA16SG` & `G=4` 3-Tile QSA NAX active under default `ExactNax` + `Sage2`, `BM=64 kloop16`/`compact32`/SWAR + `576U/768U` buckets, large-UMA `chunk=8192` + `inline_q4_scores`, deferred `max_tokens=1` prefix save + async UMA GDN copy (`W3 p50 TTFT = 277.9 ms`, `11/11` tools).
- **Decode & Speculative (`Conc B=1` 10-sample median `185.66` / mean `187.03 tok/s`, `B=4 272.16 agg`, `W1 245.5–254.2`, `W2 171.2–172.4`)**: Apple10 NAX `BM=8` 1-dispatch HC mega-kernel (`T=2..8`), `r2_1pass` (`rows<=5`), `incoai` `is_causal=false` `DFlash2-Q8` promotion, `ple_residency="auto"` (`B<=4`) + `top_k==0` single-CB chain, and steep `512×10` `T>=0.50` sweet-spot probing (`K=5`) with `1%` upgrade hysteresis.
