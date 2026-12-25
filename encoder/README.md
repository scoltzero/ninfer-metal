# `encoder/` — `mivfp4` / `mivfp4e` / `mivt25e` Offline Quantizer & Closed-Loop Calibrator

`encoder/m5_mivfp4_quantize.py` is the hardware-co-designed offline weight encoder targeting Apple M5 Ultra (`applegpu_g17d` NAX + Dual-ANE) single-copy `4.50 bpw` (`mivfp4`) and `~4.7 bpw` mixed-precision (`mivfp4e`) `.miv` v2.1 artifacts. For **DeepSeek-V4.1-Flash-1214 (`763B`)**, `encoder/m5_mivt_quantize.py` compiles official weights locally into 3-file decoupled Tier-A **`MIVT2.5e`** (`~2.55 bpw`, `<= 205 GB` resident + SSD-offloaded Engram).

## Source Format Routing & Guardrails (`classify_mivfp4_source`)

| Source Checkpoint | Recommended Action | Output Format | Notes |
|---|---|---|---|
| **`BF16` / `FP16` / `FP8`** | 5-Stage Offline Quantize + Repack | `mivfp4_gauss_g64_s16_v1` (`mivfp4`) or mixed `+ q8_lane_v2` (`mivfp4e`) | Full SpinQuant $R_1/R_2$ + AWQ + `FWHT-64` + GPTQ/LDLQ + Simulated-A8 `MACaQ` |
| **`MXFP4` / `NVFP4`** | Fast Lossless / High-Fidelity Transcode | `mivfp4_e2m1_g64_s16_v1` (`4.50 bpw`) | Exact integer `G=16` sub-scale folding (`>99.8%` `0-ULP` blocks on `MXFP4`) |
| **`oQ` Series (`oQ3–oQ8` / `oQ4e`)** | **Re-quantization Blocked** (`[oq_requant_forbidden]`) | Use `packer/` native `oq_nax_lane_g64_v2` | Already runs natively at `161–167 TF` INT8×INT8; secondary 4-bit quantization is blocked in UI and default CLI (can still serve as 4×-lower-memory sensitivity reference) |

## Five-Stage Quantization Pipeline

1. **Stage 1 — SpinQuant ($R_1 / R_2$)**: Offline Cayley-SGD orthogonal rotations absorbed into `embed_tokens`, projections, `lm_head`, and companion `DFlash2.fc` / `MTP.fc` (`0.00 ms` runtime overhead).
2. **Stage 2 — AWQ / DuQuant Channel Smoothing**: Coupled `up_proj ↔ down_proj` and `gdn_norm ↔ out_proj` scaling migration.
3. **Stage 3 — Canonical Pad-on-Pack + Full-Projection `FWHT-64`**: 64-aligned zero padding + Walsh-Hadamard transform matching Metal 4 register `FWHT-64`.
4. **Stage 4 — Rotated-Domain GPTQ / LDLQ**: Damped Cholesky Hessian error propagation onto `MIV_GAUSS_I8`.
5. **Stage 5 — Simulated-A8 `MACaQ` + `mivfp4e` Promotion**: Discrete `(nibble ± 1, u_s ± 1)` coordinate polish under simulated `INT8 G=64` activations, promoting sensitive layers (`lm_head`, MoE routers, top-K Hessian layers) to `oq_affine_q8_g64_bf16_v1` (`oq_nax_lane_g64_v2`).

## Common Commands

```bash
# Quantize BF16 / FP16 / FP8 -> mivfp4e (optionally converting a companion DFlash2 draft together)
python3 encoder/m5_mivfp4_quantize.py \
  --source /path/to/bf16-or-fp8-model \
  --output-dir /path/to/output-mivfp4e \
  --tier mivfp4e \
  --closed-loop \
  --dflash2-dir /path/to/raw-dflash2 \
  --dflash2-quant q8   # bf16 | q8 | mivfp4

# Convert a standalone DFlash2 draft later using an existing target model's SpinQuant R1
python3 encoder/m5_mivfp4_quantize.py \
  --source /path/to/raw-dflash2 \
  --output-dir /path/to/output-dflash2-q8 \
  --dflash2-quant q8 \
  --rotation-basis /path/to/output-mivfp4e
```

On an Apple Silicon Mac with the Xcode Metal toolchain installed, the optional Metal encoder fits Gaussian codes and scales for weight-only matrices, including the routed expert banks. The calibration, activation-weighted GPTQ/MACaQ, and Engram g32 fitting use the selected quantization recipe. Qwen4's four-stream hyper-connections skip the global SpinQuant R1 rotation and retain local FWHT-64 on eligible projections. Each accelerated matrix is sampled against the NumPy reference. The conversion report records the number of checked groups and any matrices that used the reference fallback.

```sh
sh encoder/metal/build.sh /path/to/encoder-tools
python3 encoder/m5_mivfp4_quantize.py \
  --source /path/to/Qwen3.8-Flash-Next \
  --output-dir /Volumes/p44pro/models/Qwen3.8-Flash-Next-MIVFP4e-P3v2 \
  --source-repo Qwen/Qwen3.8-Flash-Next \
  --tier mivfp4e --closed-loop --expert-closed-loop \
  --target-bpw 4.5066 --hc-snr-fallback-db 18.5 \
  --mtp-output-mode separate --ple-output-mode separate \
  --ple-layout row_interleaved --ple-format q6 \
  --nax-pretile --resume \
  --metal-encoder-dir /path/to/encoder-tools
```

## Three-File Decoupled Packaging (`P3v2`) & Standalone `--engram-only` Export

For Qwen4-family hybrid PLE models (`Qwen3.8-Flash-Next` and `Qwen4-35B-A3B`), `--mtp-output-mode separate` and `--ple-output-mode separate` (default) emit three independent `.miv` files:

- `model.miv`: Trunk weights (without `mtp.*` or `ple_ngram.*` bloat),
- `mtp.miv`: Companion 1L MTP head (auto-discovered when `--spec-backend mtp` or `auto` without DFlash2),
- `engram.miv`: Single-plane `row_interleaved` PLE table (`1-IOPS/row` lookup with `MAP_PRIVATE + MADV_RANDOM` + async `MTLSharedEvent` prefetch under `--ple-residency mmap` / `MIV.app` **SSD Offload**).

### 1. Export Standalone `q6` / `q4` Engram from BF16 (`--engram-only`)

Skip trunk calibration/quantization and stream-export a standalone `row_interleaved` Engram artifact directly from raw BF16 weights, then switch at runtime with `--engram-artifact /path/to/engram_q4.miv` or in `MIV.app`:

```bash
# Qwen3.8-Flash-Next compact q4 (29.80 GiB) alongside default P3v2 q6 (41.72 GiB)
python3 encoder/m5_mivfp4_quantize.py \
  --source /path/to/Qwen3.8-Flash-Next \
  --source-repo Qwen/Qwen3.8-Flash-Next \
  --engram-only --ple-layout row_interleaved --ple-format q4 \
  --engram-output /path/to/Qwen3.8-Flash-Next-MIVFP4e-P3v2/engram_q4.miv

# Qwen4-35B-A3B high-precision q6 (16.69 GiB) or compact q4 (11.92 GiB) from BF16
python3 encoder/m5_mivfp4_quantize.py \
  --source /path/to/Qwen4-35B-A3B \
  --source-repo Qwen/Qwen4-35B-A3B \
  --engram-only --ple-layout row_interleaved --ple-format q6 \
  --engram-output /path/to/Qwen4-35B-A3B-MIVFP4e-v2/engram.miv
```

### 2. Lossless 3-File + Row-Interleaved Split of an Existing Single-File Qwen4 Package

Repack an already-quantized single-file `Qwen4-35B-A3B-MIVFP4e` `model.miv` into bit-identical (`0-ULP`) decoupled `model.miv` + `mtp.miv` + row-interleaved `engram_q4.miv` without re-quantizing trunk weights (optionally generating `engram.miv` `q6` from BF16 via `--bf16-source` or `--engram-only` above):

```bash
python3 encoder/split_qwen4_three_file.py \
  --input-dir /path/to/legacy-single-file-Qwen4-35B-A3B-MIVFP4e \
  --output-dir /path/to/Qwen4-35B-A3B-MIVFP4e-v2 \
  --bf16-source /path/to/Qwen4-35B-A3B \
  --default-ple q6
```

> [!IMPORTANT]
> **SpinQuant `R₁` Pairing for DFlash2 Drafts (`BF16` / `Q8` / `MIVFP4`)**: When SpinQuant is enabled (`--closed-loop` on, default), a DFlash2 draft must use the exact `R₁` matrix saved in the target model's `miv_rotation_basis.safetensors` (either quantized together via `--dflash2-dir` / MIV.app's **Companion DFlash2 Draft**, or converted later from raw draft weights with `--rotation-basis <target-model-dir>`). Standalone DFlash2 packing in `MIV.app` skips `R₁` by default and is not auto-updated if you quantize a target later. Because the runtime loader does not yet verify an `R₁` fingerprint between target and draft, verify third-party jointly-quantized drafts by matching the draft `model.miv` SHA-256 against `companion_dflash2.artifact_sha256` in the target's `model.miv.conversion.json`.

## DeepSeek-V4.1-Flash-1214 Local `MIVT2.5e` Encoding (`m5_mivt_quantize.py`)

DeepSeek-V4.1-Flash-1214 (`763B`) is supported strictly via **local compilation from official [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) weights** (no pre-quantized HF mirror). It can also be launched through **`MIV.app` Quantization Studio**, which exposes `MIVT2.5e` (256 GiB tier) / `MIVFP4e` (512 GiB tier), FP8/Q6 Engram selection, and `--resume`.

```bash
# 1. Build the Metal GPU tail-biting cyclic Viterbi trellis helper
sh encoder/metal/build.sh /path/to/encoder-tools

# 2. Dry-run memory and bit-budget plan (--plan-only)
python3 encoder/m5_mivt_quantize.py \
  --source /path/to/DeepSeek-V4.1-Flash-1214 \
  --tier A --engram-format fp8 \
  --metal-dir /path/to/encoder-tools \
  --plan-only

# 3. Full Tier-A (256 GiB) 3-file encoding with atomic --resume
#    Add --stage-dir /Volumes/<fast-ssd>/dsv41_stage to stage intermediates externally;
#    switch --engram-format q6 to save ~40 GB of SSD space (~162 GB vs 202.76 GB FP8 0-ULP).
python3 encoder/m5_mivt_quantize.py \
  --source /path/to/DeepSeek-V4.1-Flash-1214 \
  --output-dir /path/to/DeepSeek-V4.1-Flash-1214-MIVT2.5e \
  --tier A --engram-format fp8 --resume \
  --metal-dir /path/to/encoder-tools
```

Output is a 3-file decoupled artifact: `model.miv` (`198.94 GB`) + `mtp.miv` (`5.57 GB`) = **`204.51 GB` resident** + `engram.miv` (`202.76 GB` FP8 0-ULP or `~162 GB` Q6 SSD offload, `0 B` GPU Engram). On a 256 GiB M5 Ultra, set `iogpu.wired_limit_mb=256000`.

> Legacy path `miv/tools/m5_mivfp4_quantize.py` remains as a thin compatibility forwarding shim.
