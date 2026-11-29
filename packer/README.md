# `packer/` — `.miv` Artifact Packer, NAX Repacker & Compatibility Detector

`packer/m5_artifact.py` is the standalone `.miv` container packer, offline NAX lane/tile repacker, and two-layer source compatibility detector for `ninfer-metal` (`miv`).

## Responsibilities

1. **O(1) Two-Layer Compatibility Detector (`inspect-source`)**:
   - **Layer 1 (Graph Capability Gate)**: Inspects `config.json` and `.safetensors` headers (`< 5 ms`, zero weight reads) to verify topology (`gdn_hybrid_gqa`, `pure_gqa_swiglu`, `dflash2_draft`), `head_dim` (`2..256` even, optimized `64/128/256`), `num_experts` (`0` or `2..256`, `top_k` `1..8`, optional `shared_expert`), optional `q_norm`/`k_norm`, optional attention output gate, tied `lm_head`, and non-text VLM tensor stripping.
   - **Layer 2 (Weight Format & Repack Planner)**: Classifies per-tensor quantization (`oQ` Affine `q3–q8 g64/g128`, `MXFP4`, `NVFP4`, `MIVFP4/e`, `BF16`/`FP16`) and rejects unsupported schemes (e.g., AWQ/GPTQ `.qweight`) with exact `blocker_code` diagnostics.
2. **Offline NAX Pre-Tiling & Container Packing (`convert` / `pretile`)**:
   - Packs single-copy zero-runtime-repack `.miv` v2 containers (`MIV00001`, 16 KiB payload alignment, per-plane CRC32 & SHA-256, `FLAG_NAX_LANE_V2`, optional `FLAG_FWHT64`) across `oq_nax_lane_g64_v2`, `mx_nax_tiled_bk128_v1`, `mivfp4_nax_lane_g64_v2`, and `direct_bf16_v1` / `direct_f16_v1`.
3. **Companion Draft & MTP Bundling (`extract-mtp`, `bundle-mtp`)**:
   - Repacks `DFlash2` draft checkpoints and extracts/bundles embedded `MTP` heads alongside main `.miv` artifacts.
4. **Fast Lossless Transcoding Entry (`transcode-mivfp4`)**:
   - Directly transcodes `MXFP4` (`E2M1 × UE8M0`) and `NVFP4` (`E2M1 × FP8 E4M3`) checkpoints into `mivfp4_e2m1_g64_s16_v1` (`4.50 bpw`) in seconds without re-quantizing through float32.

## Common Commands

```bash
# 1. Inspect whether a checkpoint can be packed & run by miv (< 5 ms)
python3 packer/m5_artifact.py inspect-source --source /path/to/model --json

# 2. Repack an existing oQ / MXFP4 / BF16 / FP16 checkpoint to .miv v2
python3 packer/m5_artifact.py convert \
  --source /path/to/model \
  --output /path/to/model/model.miv \
  --source-repo org/model \
  --nax-pretile

# 3. Losslessly transcode MXFP4 or NVFP4 to mivfp4_e2m1 (4.50 bpw)
python3 packer/m5_artifact.py transcode-mivfp4 \
  --source /path/to/mxfp4-or-nvfp4-model \
  --output /path/to/out/model.miv \
  --source-repo org/model
```

> Legacy path `miv/tools/m5_artifact.py` remains as a thin compatibility forwarding shim.
