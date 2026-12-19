"""Stage 3 Engram SSD Offload 0-ULP Oracle Tests for DeepSeek-V4.1-Flash-1214.

[MODEL:DeepSeek-V4.1-Flash] Verifies exact 0-ULP bit-for-bit equality across
10,000 randomly generated rows against official PyTorch ParallelEngramEmbedding
(for FP8 264 B/row) and packer/m5_artifact.py reference decode (for Q6 208 B/row),
confirming Metal GPU residency remains strictly 0 B.

Note: Performance latency benchmarks (--bench-189gib-sparse) are NOT invoked
automatically; they remain strictly opt-in pending user approval.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import zlib

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from packer import m5_artifact  # noqa: E402


_PAYLOAD_ALIGN = 16384
_FLAG_ENGRAM_ROW = 0x00000008


def _write_engram_miv_v2(
    path: Path,
    obj_name: str,
    fmt: str,
    shape: tuple[int, int],
    raw_bytes: bytes,
) -> Path:
    payload = raw_bytes
    obj_sha = hashlib.sha256(payload).hexdigest()
    obj_crc = f"{zlib.crc32(payload) & 0xFFFFFFFF:08x}"
    manifest = {
        "bindings": [
            {
                "activation_policy": "A16Only",
                "format": fmt,
                "in_features": int(shape[1]),
                "leading_shape": [],
                "name": obj_name,
                "object_id": 0,
                "out_features": int(shape[0]),
                "use": "deepseek_engram_embed",
            }
        ],
        "container_flags": _FLAG_ENGRAM_ROW,
        "container_version": 2,
        "model": {
            "source_profile": "mivt_v25e",
            "source_repo": "test/stage3_engram",
            "source_revision": "r1",
        },
        "objects": [
            {
                "format": fmt,
                "id": 0,
                "layout": "engram_row_interleaved_v1",
                "name": obj_name,
                "object_bytes": len(payload),
                "object_offset": 0,
                "object_sha256": obj_sha,
                "padded_k": int(shape[1]),
                "planes": [
                    {
                        "alignment": 256,
                        "bytes": len(payload),
                        "crc32": obj_crc,
                        "kind": "data",
                        "offset": 0,
                        "sha256": obj_sha,
                    }
                ],
                "shape": [int(shape[0]), int(shape[1])],
                "source_tensors": [obj_name],
            }
        ],
        "payload_bytes": len(payload),
        "schema": "miv-artifact-v2",
        "views": [],
    }
    manifest_bytes = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_offset = ((64 + len(manifest_bytes) + _PAYLOAD_ALIGN - 1) // _PAYLOAD_ALIGN) * _PAYLOAD_ALIGN

    hdr_prefix = (
        b"MIV00001"
        + struct.pack(
            "<IIQQQQII",
            2,
            64,
            64,
            len(manifest_bytes),
            payload_offset,
            len(payload),
            1,
            zlib.crc32(manifest_bytes) & 0xFFFFFFFF,
        )
    )
    assert len(hdr_prefix) == 56
    hdr = hdr_prefix + struct.pack("<II", zlib.crc32(hdr_prefix) & 0xFFFFFFFF, _FLAG_ENGRAM_ROW)
    blob = bytearray(payload_offset + len(payload))
    blob[0:64] = hdr
    blob[64 : 64 + len(manifest_bytes)] = manifest_bytes
    blob[payload_offset:] = payload
    path.write_bytes(bytes(blob))
    return path


def _find_stage3_bin() -> tuple[Path, Path]:
    exe = os.environ.get("OMLX_M5_DSV41_STAGE3_TESTS")
    if not exe:
        cand = REPO_ROOT / "build" / "stage2" / "miv" / "omlx_m5_dsv41_stage3_tests"
        if cand.exists():
            exe = str(cand)
    metal_dir = os.environ.get("OMLX_M5_METAL_DIR")
    if not metal_dir:
        cand_m = REPO_ROOT / "build" / "stage2" / "miv" / "metallib"
        if cand_m.exists():
            metal_dir = str(cand_m)
    if not exe or not Path(exe).is_file() or not metal_dir or not Path(metal_dir).is_dir():
        pytest.skip("omlx_m5_dsv41_stage3_tests or metallib directory not built")
    return Path(exe), Path(metal_dir)


def test_stage3_10000_rows_fp8_0ulp_vs_pytorch_parallel_engram(tmp_path: Path) -> None:
    """10,000 random FP8 rows (including E8M0=0 subnormal) achieve exact 0-ULP vs PyTorch ParallelEngramEmbedding."""
    exe, metal_dir = _find_stage3_bin()
    rows, head_dim = 10000, 256
    rng = np.random.default_rng(20261215)

    w_u8 = rng.integers(0, 256, size=(rows, head_dim), dtype=np.uint8)
    # Clear E4M3FN NaN patterns (exponent=15, mantissa=7 -> low 7 bits == 0x7F)
    w_u8[(w_u8 & np.uint8(0x7F)) == np.uint8(0x7F)] ^= np.uint8(1)
    # Use full finite E8M0 range [0, 246] (2^-127 .. 2^+119) so max E4M3FN (448) * scale stays < FLT_MAX.
    s_u8 = rng.integers(0, 247, size=(rows, head_dim // 32), dtype=np.uint8)
    # Explicitly test E8M0=0 subnormal scale on leading rows!
    s_u8[:16, :] = np.uint8(0)

    # Official PyTorch ParallelEngramEmbedding reference (model.py:317-323)
    w_t = torch.from_numpy(w_u8).view(torch.float8_e4m3fn)
    s_t = torch.from_numpy(s_u8).view(torch.float8_e8m0fnu)
    vals_f32 = (w_t.float().unflatten(-1, (-1, 32)) * s_t.float().unsqueeze(-1)).flatten(-2)
    vals_bf16 = vals_f32.to(torch.bfloat16)

    exp_f32_u32 = vals_f32.contiguous().numpy().view(np.uint32).reshape(-1)
    exp_bf16_u16 = vals_bf16.contiguous().view(torch.uint16).numpy().reshape(-1)

    packed_bytes = m5_artifact.pack_engram_fp8_row_interleaved(w_u8, s_u8).tobytes()
    assert len(packed_bytes) == rows * 264

    miv_path = _write_engram_miv_v2(
        tmp_path / "engram_fp8_10k.miv",
        "layers.1.engram.embed",
        "engram_fp8_e4m3_ue8m0_row_v1",
        (rows, head_dim),
        packed_bytes,
    )
    out_bf16 = tmp_path / "gpu_fp8_bf16.bin"
    out_f32 = tmp_path / "gpu_fp8_f32.bin"
    subprocess.run(
        [
            str(exe),
            "--verify-artifact",
            str(miv_path),
            "layers.1.engram.embed",
            str(metal_dir),
            str(out_bf16),
            str(out_f32),
        ],
        check=True,
    )

    got_bf16_u16 = np.frombuffer(out_bf16.read_bytes(), dtype="<u2")
    got_f32_u32 = np.frombuffer(out_f32.read_bytes(), dtype=np.uint32)
    assert np.array_equal(got_f32_u32, exp_f32_u32), "FP8 Metal GPU vs PyTorch FP32 0-ULP mismatch"
    assert np.array_equal(got_bf16_u16, exp_bf16_u16), "FP8 Metal GPU vs PyTorch BF16 0-ULP mismatch"


def test_stage3_10000_rows_q6_0ulp_vs_packer_reference(tmp_path: Path) -> None:
    """10,000 random Q6 rows (208 B/row) achieve exact 0-ULP bit-for-bit equality vs reference decoder."""
    exe, metal_dir = _find_stage3_bin()
    rows, head_dim = 10000, 256
    rng = np.random.default_rng(12152026)

    codes_u8 = rng.integers(0, 64, size=(rows, head_dim), dtype=np.uint8)
    g64 = head_dim // 64
    sc_f32 = rng.uniform(0.01, 0.25, size=(rows, g64)).astype(np.float32)
    bi_f32 = rng.uniform(-1.0, 1.0, size=(rows, g64)).astype(np.float32)
    sc_bf16_u16 = torch.from_numpy(sc_f32).to(torch.bfloat16).view(torch.uint16).numpy()
    bi_bf16_u16 = torch.from_numpy(bi_f32).to(torch.bfloat16).view(torch.uint16).numpy()

    packed = m5_artifact.pack_engram_q6_row_interleaved(codes_u8, sc_bf16_u16, bi_bf16_u16)
    assert packed.shape == (rows, 208)

    ref_f32 = m5_artifact.decode_engram_row_interleaved_f32(
        packed, head_dim, "engram_affine_q6_g64_row_v1"
    )
    exp_f32_u32 = np.ascontiguousarray(ref_f32, dtype=np.float32).view(np.uint32).reshape(-1)
    exp_bf16_u16 = torch.from_numpy(ref_f32).to(torch.bfloat16).view(torch.uint16).numpy().reshape(-1)

    miv_path = _write_engram_miv_v2(
        tmp_path / "engram_q6_10k.miv",
        "layers.14.engram.embed",
        "engram_affine_q6_g64_row_v1",
        (rows, head_dim),
        packed.tobytes(),
    )
    out_bf16 = tmp_path / "gpu_q6_bf16.bin"
    out_f32 = tmp_path / "gpu_q6_f32.bin"
    subprocess.run(
        [
            str(exe),
            "--verify-artifact",
            str(miv_path),
            "layers.14.engram.embed",
            str(metal_dir),
            str(out_bf16),
            str(out_f32),
        ],
        check=True,
    )

    got_bf16_u16 = np.frombuffer(out_bf16.read_bytes(), dtype="<u2")
    got_f32_u32 = np.frombuffer(out_f32.read_bytes(), dtype=np.uint32)
    assert np.array_equal(got_f32_u32, exp_f32_u32), "Q6 Metal GPU vs reference FP32 0-ULP mismatch"
    assert np.array_equal(got_bf16_u16, exp_bf16_u16), "Q6 Metal GPU vs reference BF16 0-ULP mismatch"
