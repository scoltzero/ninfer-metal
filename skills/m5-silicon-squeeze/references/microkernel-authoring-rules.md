# `[Scope: UNIVERSAL / ALL]` Microkernel Authoring & Contribution Rules (`miv/`)

Concise engineering checklist for human contributors and coding agents extending `ninfer-metal`. Full certification specification: [`docs/standards/core-certification-standard.md`](../../../docs/standards/core-certification-standard.md) (v3.0) and [`docs/microkernel-foundry.md`](../../../docs/microkernel-foundry.md).

> **[Scope: UNIVERSAL / ALL]** — Universal Path A/B microkernel rules. Read alongside [apple10-hardware-laws.md](./apple10-hardware-laws.md) plus matching [moe-squeeze-playbook.md](./moe-squeeze-playbook.md) or [dense-squeeze-playbook.md](./dense-squeeze-playbook.md) (the ZRAM/`lm_head` rule under Contract 5 applies specifically to `[DENSE-ONLY]`).

---

## 1. Choose the Right Integration Path

- **Path A (Mainline PR into `miv/`, GPL-3.0)**: Preferred for durable architectures sharing `libomlx_m5_core_runtime` (Metal 4 ICB, paged UMA/NVMe KV, continuous-regime NAX/QMV, SMG `serve/`, `MIV.app`). Reuse shared linear/norm/attention/sampling PSOs; add new `.metal` shaders only for architecture-specific operators or geometry-isolated hot paths proven via 15s cold-DRAM micro-probes (`>= 0.05 ms/step` net gain with `0 B` spill and an orthogonal `DISABLE` switch).
- **Path B (Parallel Sidecar via Provider SPI v2, Any License)**: Ship an isolated daemon under `~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/` with atomic `current` symlink, `provider.json`, and bundled `converter`. Loaded alongside `miv` via `ninfer-metal-serve --providers-dir` under unified UMA arbitration.

---

## 2. Six Mandatory Path A Coding Contracts

1. **Two-Tier Gating (Semantic Arch+Contract vs Hardware/Alignment Invariants)**:
   - **Semantic / training-contract branches** (HC stream layouts, DFlash2 `is_causal`, tap definitions, router/gate semantics): combine explicit architecture flags with semantic switches (`config.is_qwen4_exp`, `feature_tap_mode`). **Forbidden**: bare shape inequalities like `num_experts <= 256u` or bare `E == 256 && K == 8` that can accidentally capture another model generation or small unit-test fixtures (`E=16, h=128`).
   - **General system & microarchitectural fast paths** (`SymCold`, async AR, `max_batch_verify_tokens=64`, `M>=9` `moe_nax`, `8-SG` Split-KV, 16-row hybrid tree): gate on **hardware & alignment invariants** (`gpu_cores >= 64`, `h >= 1024 && h % 64 == 0`, `!RowExactPortableV1`) — never point-lock general optimizations to a single model's exact dimensions (`h == 2048 && E == 256`).
2. **Physical Geometry Isolation (Zero Regression to Shipped Models)**:
   - Never overwrite a verified model's optimal Metal kernel with a generic template rewrite when register/wave budgets diverge across geometries.
   - Isolate divergent geometries into dedicated `.metal` files or explicit suffixes (e.g., `miv/kernels/qwen4_hc_projection.metal` for `<2560, 320>` vs `miv/kernels/qwen4_hc_projection_h2048.metal` for `<2048, 256>`) and update `miv/CMakeLists.txt` kernel/header tracking dependencies.
3. **Traceable Tagging & ICB Cache Isolation**:
   - Place `// [MODEL:<ModelName>] <concise reason>` directly above every model-specific branch or per-model empirical prior in shared core files (`qwen_forward.cpp`, `qwen4_forward_ops.h`, `moe_nax.h`, `mtp_forward.cpp`, `native_backend.cpp`, `spec_controller.h`, `.metal`) for `rg "\[MODEL:"` auditability.
   - Whenever an optimization changes ICB graph topology, update `plan_key_suffix()` so cached ICBs never alias across variants.
4. **Numeric Policy Fallback (`RowExactPortableV1` vs `PositionCoupledV1`)**:
   - Gate MoE/linear block or NAX kernels whose floating-point accumulation order differs from `T=1` (`M >= 9` bucketed `moe_nax`, fused wide projections) so `LinearNumericPolicy::RowExactPortableV1` routes back to the `T=1`-consistent kernel.
   - Because default `ninfer-metal-serve` (`position_coupled_v1`) sets both `RowExactPortableV1` and `RowExactV1` and `ninfer-metal.toml` defaults `prefill_attention_mode = "exact_nax"`, never gate QSA/Sage2 attention fast paths on `linear_policy != RowExactPortableV1`, and lock **only approximate INT8 Sage2** behind `Sage2` — keep **mathematically exact FP16/BF16 QSA NAX/MMA kernels** (`G=4` exact-union, `GQA-12 MMA16SG`, `index_scores_nax`) active under default `ExactNax` (`!compiling_verify_exact_t1_ && !strict_two_pass_attn_`, preserving `used_sage2 == 0`) and verify active execution under `position_coupled_v1`.
5. **Apple10 Four-Layer Zero-Spill Gate**:
   - Run on real Apple10 silicon before PR (note `--all` audits the default 15–16 prefill/NAX `.metallib`s; add `--discover-all --strict-all-psos` or `--libs <touched.metallib>` whenever touching Decode/Verify/Draft/GDN/QSA/HC kernels):
     ```bash
     python3 scripts/verify_apple10_sram_spills.py --build-dir build/release --discover-all --strict-all-psos
     ```
   - Must pass: Layer 1 (`<= 16.0 KiB` global, `<= 10.0 KiB` high-occupancy `W4A8 / out64 / dv16_flex / ANE`, `<= 14.5 KiB` Sage2/Exact GQA for `icb=0` and `icb=1`), Layer 2 (`total_spill_buffer_bytes == 0 B` via AGX `RuntimeState`), Layer 3 (`MTLBinaryArchive` `applegpu_g17d` slice), Layer 4 (`MTL_SHADER_VALIDATION=1` live smoke).
   - **AGX Joint Residency Model (`0 B` Spill + `SGs_per_TG × ceil(GPR/8) × SRAM × MLP`)**: The universal hard floor is `0 B` spill. Above `0 B` spill, true residency and throughput depend jointly on `SGs_per_TG × ceil(GPR/8)`, TG SRAM, and Memory-Level Parallelism (`8-SG` wide kernels cliff above `96 GPR`, whereas `4-SG W4A8` sustains `3 TGs/core` up to `124–128 GPR`, `NAX matmul2d` resident Q wins at `117–123 GPR`, and ZRAM parallel `uint2` wins at `72–78 GPR`). Only shave GPR when a kernel sits `1–6 GPR` past an actual step boundary (`65 -> <= 62` or `58 -> <= 56`) **without** hurting MLP or tile reuse — always arbitrate via 15s cold-DRAM microbenchmark (`>= 0.05 ms` net win).
   - **Uniform Top-Level `threadgroup_barrier`**: Never place `threadgroup_barrier` inside subgroup-divergent branches (`if (sg < 4u)`) on Apple10 (`cos=0.529` / `NaN` corruption); always hoist barriers to uniform top-level PCs.
   - **ZRAM Memory-Level Parallelism & Wide-Vocab `BN`**: Never insert `simdgroup_barrier` + `unroll(disable)` in ZRAM loops to force `<= 64 GPR` (`+0.35/+2.54/+5.67 ms` MLP loss); prefer non-blocking parallel `uint2` loads (`72–78 GPR, 0 B spill`) and higher-occupancy `78-GPR BM=16` 2-pass over `126-GPR BM=32`. Keep `BN=32` on wide-vocab `lm_head` (`N >= 150K`, never `BN=16`).
   - **Multi-SG `96-GPR` & Tight `64-GPR` Cliffs + 80-Split Sweet Spot**: Crossing `96 GPR` on wide `8-SG` kernels (`concat4_bm16_bn32 @ 100 GPR`, `r16x2/par32 @ 96–116 GPR`) or sitting `+1` GPR past `64 GPR` without MLP compensation (`65 GPR` due to private `float del[16]`) halves multi-SG occupancy — read directly from TG-SRAM to stay `<= 62 GPR` (`-0.160 ms` on 48L GDN tree verify). On 80-core Split-KV at `8K–16K`, prefer smaller 80-split tiles (`8K sp=128`, `16K sp=256`, hoisting `!tree_active` and `row_valid == 64u` out of the `8-SG` softmax loop) over `sp=1024/2048` which under-fills 80 cores.
   - **Cold-DRAM `>= 0.05 ms` Admission Gate, Barrier Parity & Orthogonal Rollback Switches**: Every new hot kernel or speculative-tree heuristic must clear a fast (`~15 s`) cold-DRAM microbenchmark showing `>= 0.05 ms` net gain with `0 B` spill before full-suite runs, and each orthogonal sub-feature must carry its own `DISABLE` rollback toggle (never bundle unrelated wins and risky heuristics under one flag). If changing `SK`/accumulation order is not `0-ULP` (e.g., `concat4 sk8->sk2`), verify both per-layer-barriered `hw_counter_probe` (uneven tails like Q8 `N=48` can flip `-0.21 ms` into `+0.046 ms`) and `c16 PPL` (`<= 0.02` shift).
   - **Eliminating Auxiliary Stack Spills Under Live Serving Contention (WI9.3a → WI9.3b)**: Stack-spilling post-verify/selector arrays (`float prob[256]` `1040 B`, `order[32]+sub_prob[32]` `272 B`, `scores[32]/ids[32]` `272 B`) distort bandwidth under `15+ GB/round` weight streaming: hoist `tid==0` scratch to `threadgroup` storage (`<= 10 KiB`) / reuse dead `tg_values`, and maintain per-thread top-k in-place in exclusive global slices with scalar `worst_s/worst_id` bounds (`0 B` spill, `0 B` TG SRAM). For MPP/NAX kernels incompatible with legacy Metal 15.0 files, place them in loaded `-std=metal4.0` `.metal` libraries (prefer `WN=2` `TD=4` over spilling `WN=1` `126 GPR`, keep `7–8 KiB` SMEM over residency-halving `14.3 KiB`, and keep unit-test param structs synchronized with `.metal`).
   - **`cooperative_tensor` Bounds Guard & Raw Unscaled Meta (WI9.5)**: Inside every `cooperative_tensor` loop (`for (uint i = 0u; i < c.get_capacity(); ++i)`) indexing `tg_mem` with `row = uint(coord[1])`, write an explicit `if (row < 16u)` (or `< active_rows`) guard so Apple10 AGX keeps cooperative tensors in registers (`0 B` spill instead of `208 B`). In affine4 kernels, store raw unscaled `half` `scale`/`zero` metadata and apply constant score scaling (`scale2`) in FP32 after `fma`, guarding partial tail pages with `page_valid` (`0.0h` zero-fill) to prevent `0.0f * NaN`.
   - **MSL / Metal 4 Reflection & ICB Bucket Traps (`Splash 1.9.1 Stage 2A–7C`)**: Cast `simd_ballot` explicitly as `uint(static_cast<simd_vote::vote_t>(...))`; keep `thread_index_in_simdgroup` and `simdgroup_index_in_threadgroup` as matching `uint` types; set `minimum_bytes >= 4` (never `1`) on `device float *` bindings during Metal 4 reflection; place a `threadgroup_barrier` before any Fallback D branch overwrites shared `tg.meta[]` (prevents WAR race); gate `e.profile.split_attention = true` strictly on `if (env > 0U)` (unconditional `true` makes `context_envelope == 0` buckets skip to `cap=512`); and audit the exact runtime `.metallib` list separately from unlinked microbench/canary libs emitted by plain `ninja`.
   - **ICB Wave-Count Budget, Cold-Cache Verification & SRAM-Inflation Occupancy Pre-Check (`Stage 9`)**: Pure M5 Ultra dispatch costs `~0.4 us`, empty barrier drain `~1.7–2.2 us`, and a real wave `~3.9–5.6 us` — default-reject verify changes that add waves, and never trade high-factor redundant compute (waking early-exit TGs) for barriers. Because tight-loop probes can attenuate to **`16%`** on live 16K serve (`9-4c`: `-0.134 -> -0.022 ms`), re-verify under cold cache (`>= 2 GiB` rotating pools + `>= 64–96 MiB` flush) or live serve before acting, and run SRAM-inflation occupancy pre-checks (anti-DCE TG SRAM padding) before rewriting kernels to cross a presumed occupancy cliff (`tree8` and `BM=8` linear proved occupancy-insensitive).
6. **Zero Dead Code & Clean Diff Audit**:
   - Physically delete losing experimental PSOs, dead branches, and unused env toggles before opening a PR.
   - Run `./scripts/m5_ctl.py --audit-diff --strict` to verify script sync (`packer/` vs `encoder/` vs `tools/`), `plan_key_suffix()` hygiene, and singularity risk.

---

## 3. Required Pre-Merge Verification Checklist

- [ ] `packer/m5_artifact.py inspect-source --source <dir> --json` returns `"eligible": true` in `< 5 ms`.
- [ ] `encoder/m5_mivfp4_quantize.py --dry-run` returns `0 missing_required_slots` and `0 unclassified_tensors`.
- [ ] Stage 1 `T=1 vs T=64` real-text logits & output parity passes before throughput claims.
- [ ] `verify_apple10_sram_spills.py --discover-all --strict-all-psos` passes with **`0 B` spills** on Apple10 silicon.
- [ ] `HOME=/tmp/m5_clean_home ctest --test-dir build/release --output-on-failure` passes 100%.
- [ ] `rg "\[MODEL:"` confirms semantic branches use explicit arch+contract gating and general fast paths use hardware/alignment invariants.
- [ ] Zero private hostnames, LAN IPs, or personal paths in committed files.
