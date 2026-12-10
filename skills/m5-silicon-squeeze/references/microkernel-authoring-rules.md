# Microkernel Authoring & Contribution Rules (`miv/`)

Concise engineering checklist for human contributors and coding agents extending `ninfer-metal`. Full certification specification: [`docs/standards/core-certification-standard.md`](../../../docs/standards/core-certification-standard.md) (v3.0) and [`docs/microkernel-foundry.md`](../../../docs/microkernel-foundry.md).

---

## 1. Choose the Right Integration Path

- **Path A (Mainline PR into `miv/`, GPL-3.0)**: Preferred for durable architectures sharing `libomlx_m5_core_runtime` (Metal 4 ICB, paged UMA/NVMe KV, tri-state NAX/QMV, SMG `serve/`, `MIV.app`). Reuse shared linear/norm/attention/sampling PSOs; add new `.metal` shaders only for architecture-specific operators or geometry-isolated hot paths proven via cold-DRAM micro-probes (`>= +10%–12%` net gain or significant top-end win with `0 B` spill).
- **Path B (Parallel Sidecar via Provider SPI v2, Any License)**: Ship an isolated daemon under `~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/` with atomic `current` symlink, `provider.json`, and bundled `converter`. Loaded alongside `miv` via `ninfer-metal-serve --providers-dir` under unified UMA arbitration.

---

## 2. Six Mandatory Path A Coding Contracts

1. **Architecture + Geometry Dual Gating**:
   - Combine explicit architecture flags with exact geometry (`config.is_qwen4_exp && num_experts == 256U && h == 2048U`).
   - **Forbidden**: bare shape inequalities like `num_experts <= 256u` or bare `E == 256 && K == 8` that can accidentally capture another model generation or small unit-test fixtures (`E=16, h=128`).
2. **Physical Geometry Isolation (Zero Regression to Shipped Models)**:
   - Never overwrite a verified model's optimal Metal kernel with a generic template rewrite when register/wave budgets diverge across geometries.
   - Isolate divergent geometries into dedicated `.metal` files or explicit suffixes (e.g., `miv/kernels/qwen4_hc_projection.metal` for `<2560, 320>` vs `miv/kernels/qwen4_hc_projection_h2048.metal` for `<2048, 256>`) and update `miv/CMakeLists.txt` kernel/header tracking dependencies.
3. **Traceable Tagging & ICB Cache Isolation**:
   - Place `// [MODEL:<ModelName>] <concise reason>` directly above every model-specific branch in shared core files (`qwen_forward.cpp`, `qwen4_forward_ops.h`, `moe_nax.h`, `mtp_forward.cpp`, `native_backend.cpp`, `spec_controller.h`, `.metal`) for `rg "\[MODEL:"` auditability.
   - Whenever an optimization changes ICB graph topology, update `plan_key_suffix()` so cached ICBs never alias across variants.
4. **Numeric Policy Fallback (`RowExactPortableV1` vs `PositionCoupledV1`)**:
   - Gate MoE/linear block or NAX kernels whose floating-point accumulation order differs from `T=1` (`M >= 9` bucketed `moe_nax`, fused wide projections) so `LinearNumericPolicy::RowExactPortableV1` routes back to the `T=1`-consistent kernel.
   - Because default `ninfer-metal-serve` (`position_coupled_v1`) sets both `RowExactPortableV1` and `RowExactV1` and `ninfer-metal.toml` defaults `prefill_attention_mode = "exact_nax"`, never gate QSA/Sage2 attention fast paths on `linear_policy != RowExactPortableV1`, and lock **only approximate INT8 Sage2** behind `Sage2` — keep **mathematically exact FP16/BF16 QSA NAX/MMA kernels** (`G=4` exact-union, `GQA-12 MMA16SG`, `index_scores_nax`) active under default `ExactNax` (`!compiling_verify_exact_t1_ && !strict_two_pass_attn_`, preserving `used_sage2 == 0`) and verify active execution under `position_coupled_v1`.
5. **Apple10 Four-Layer Zero-Spill Gate**:
   - Run on real Apple10 silicon before PR:
     ```bash
     python3 scripts/verify_apple10_sram_spills.py --build-dir build/release --all
     ```
   - Must pass: Layer 1 (`<= 16.0 KiB` global, `<= 10.0 KiB` high-occupancy `W4A8 / out64 / dv16_flex / ANE`, `<= 14.5 KiB` Sage2/Exact GQA for `icb=0` and `icb=1`), Layer 2 (`total_spill_buffer_bytes == 0 B` via AGX `RuntimeState`), Layer 3 (`MTLBinaryArchive` `applegpu_g17d` slice), Layer 4 (`MTL_SHADER_VALIDATION=1` live smoke).
   - **AGX `8-GPR` Tier Rule**: Inspect `agx_gpr` alongside `0 B` spill — `<= 62 GPR` only clears the `> 64 GPR` cliff (`57–64 GPR` share one allocation bucket); push dominant `T=1` / `M <= 8` bandwidth hot kernels into **`<= 56 GPR`**, and never let `#pragma unroll` bump them into `57–64 GPR`. Exception: Apple10 NAX `matmul2d BK=32` prefill attention uses `~117–123 GPR` (`2 TGs/core, 0 B spill`) to keep Q resident (`KeepQ=false` at `112 GPR` was `-26.8 ms` slower).
   - **Uniform Top-Level `threadgroup_barrier`**: Never place `threadgroup_barrier` inside subgroup-divergent branches (`if (sg < 4u)`) on Apple10 (`cos=0.529` / `NaN` corruption); always hoist barriers to uniform top-level PCs.
   - **ZRAM Memory-Level Parallelism & Wide-Vocab `BN`**: Never insert `simdgroup_barrier` + `unroll(disable)` in ZRAM loops to force `<= 64 GPR` (`+0.35/+2.54/+5.67 ms` MLP loss); prefer non-blocking parallel `uint2` loads (`72–78 GPR, 0 B spill`) and higher-occupancy `78-GPR BM=16` 2-pass over `126-GPR BM=32`. Keep `BN=32` on wide-vocab `lm_head` (`N >= 150K`, never `BN=16`).
6. **Zero Dead Code & Clean Diff Audit**:
   - Physically delete losing experimental PSOs, dead branches, and unused env toggles before opening a PR.
   - Run `./scripts/m5_ctl.py --audit-diff --strict` to verify script sync (`packer/` vs `encoder/` vs `tools/`), `plan_key_suffix()` hygiene, and singularity risk.

---

## 3. Required Pre-Merge Verification Checklist

- [ ] `packer/m5_artifact.py inspect-source --source <dir> --json` returns `"eligible": true` in `< 5 ms`.
- [ ] `encoder/m5_mivfp4_quantize.py --dry-run` returns `0 missing_required_slots` and `0 unclassified_tensors`.
- [ ] Stage 1 `T=1 vs T=64` real-text logits & output parity passes before throughput claims.
- [ ] `verify_apple10_sram_spills.py --all` passes with **`0 B` spills** on Apple10 silicon.
- [ ] `HOME=/tmp/m5_clean_home ctest --test-dir build/release --output-on-failure` passes 100%.
- [ ] `rg "\[MODEL:"` confirms every model-specific change is explicitly tagged and gated.
- [ ] Zero private hostnames, LAN IPs, or personal paths in committed files.
