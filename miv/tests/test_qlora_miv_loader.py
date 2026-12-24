"""Unit tests for qlora/miv_loader.py v2 layouts: colocated MoE gate+up and direct_i64_v1."""

from __future__ import annotations

import hashlib
import struct
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, REPO_ROOT / "packer"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import m5_artifact as ma  # noqa: E402
from qlora.miv_loader import (  # noqa: E402
    MivArtifactReader,
    dequantize_packed_weight_bf16,
)


def _write_v2_miv(
    path: Path,
    objects: list[tuple[dict[str, Any], list[tuple[str, bytes]]]],
    *,
    flags: int = ma.FLAG_NAX_LANE_V2,
) -> Path:
    """Write a canonical MIV00001 v2 artifact with exact CRC32/SHA-256 checksums."""
    payload = bytearray()
    records: list[dict[str, Any]] = []
    formats_seen: set[str] = set()
    for obj_id, (meta, planes_data) in enumerate(objects):
        obj_start = ma.align_up(len(payload), ma.OBJECT_ALIGNMENT)
        payload.extend(b"\x00" * (obj_start - len(payload)))
        plane_recs: list[dict[str, Any]] = []
        for kind, raw in planes_data:
            p_off = ma.align_up(len(payload), ma.PLANE_ALIGNMENT)
            payload.extend(b"\x00" * (p_off - len(payload)))
            payload.extend(raw)
            plane_recs.append(
                {
                    "kind": kind,
                    "offset": p_off,
                    "bytes": len(raw),
                    "alignment": ma.PLANE_ALIGNMENT,
                    "crc32": f"{ma.crc32(raw):08x}",
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
        obj_bytes = len(payload) - obj_start
        rec = {
            "id": obj_id,
            "source_tensors": [meta["name"]],
            **meta,
            "object_offset": obj_start,
            "object_bytes": obj_bytes,
            "object_sha256": hashlib.sha256(payload[obj_start : obj_start + obj_bytes]).hexdigest(),
            "planes": plane_recs,
        }
        records.append(rec)
        formats_seen.add(str(rec["format"]))

    bindings: list[dict[str, Any]] = []
    for rec in records:
        if not str(rec["format"]).startswith("direct_"):
            bindings.append(
                {
                    "object_id": rec["id"],
                    "name": rec["name"],
                    "format": rec["format"],
                    "leading_shape": rec["shape"][:-2],
                    "out_features": rec["shape"][-2],
                    "in_features": rec["shape"][-1],
                    "use": ma.infer_weight_use(rec["name"]),
                    "activation_policy": "A16Only",
                }
            )
    manifest = {
        "schema": ma.SCHEMA_V2,
        "container_version": ma.VERSION_V2,
        "converter": {"name": ma.CONVERTER_NAME, "version": "2.0"},
        "model": {"model_type": "qwen4_moe", "source_profile": "mivfp4e"},
        "format_features": {
            "colocated_moe_gate_up": True,
            "nax_lane_layout": "pi64_quartet_v2",
        },
        "format_registry": ma._format_registry_for_objects(records),
        "bindings": bindings,
        "views": [],
        "objects": records,
        "payload_bytes": len(payload),
    }
    raw_manifest = ma.canonical_json(manifest)
    manifest_offset = ma.HEADER_BYTES
    payload_offset = ma.align_up(manifest_offset + len(raw_manifest), ma.PAYLOAD_ALIGNMENT)
    prefix = ma.HEADER_STRUCT.pack(
        ma.MAGIC,
        ma.VERSION_V2,
        ma.HEADER_BYTES,
        manifest_offset,
        len(raw_manifest),
        payload_offset,
        len(payload),
        len(records),
        ma.crc32(raw_manifest),
        0,
        flags,
    )
    header = ma.HEADER_STRUCT.pack(
        ma.MAGIC,
        ma.VERSION_V2,
        ma.HEADER_BYTES,
        manifest_offset,
        len(raw_manifest),
        payload_offset,
        len(payload),
        len(records),
        ma.crc32(raw_manifest),
        ma.crc32(prefix[:56]),
        flags,
    )
    with path.open("wb") as fh:
        fh.write(header)
        fh.write(raw_manifest)
        fh.write(b"\x00" * (payload_offset - (manifest_offset + len(raw_manifest))))
        fh.write(payload)
    return path


def test_colocated_moe_and_direct_i64_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(20261219)
    num_e, n_rows, k_cols = 2, 20, 128  # N=20 intentionally not divisible by 16
    fmt = "mivfp4_gauss_g64_s16_v1"

    w_gate = rng.normal(0.0, 0.2, size=(num_e, n_rows, k_cols)).astype(np.float32)
    w_up = rng.normal(0.3, 0.25, size=(num_e, n_rows, k_cols)).astype(np.float32)
    g_codes, g_ms, _, _ = ma.quantize_mivfp4_f32(w_gate, codebook=fmt)
    u_codes, u_ms, _, _ = ma.quantize_mivfp4_f32(w_up, codebook=fmt)

    g_split = dict(
        ma._pack_mivfp4_planes(
            g_codes, g_ms, (num_e, n_rows, k_cols), k_cols, "mivfp4_expert_nax_lane_g64_v2"
        )
    )
    u_split = dict(
        ma._pack_mivfp4_planes(
            u_codes, u_ms, (num_e, n_rows, k_cols), k_cols, "mivfp4_expert_nax_lane_g64_v2"
        )
    )
    coloc_codes = ma.interleave_mivfp4_expert_gate_up_codes(
        g_split["nax_codes"],
        u_split["nax_codes"],
        num_experts=num_e,
        expert_rows=n_rows,
        padded_k=k_cols,
    )
    coloc_ms = ma.interleave_mivfp4_expert_gate_up_ms(
        g_split["nax_ms"],
        u_split["nax_ms"],
        num_experts=num_e,
        expert_rows=n_rows,
        padded_k=k_cols,
    )

    gate_name = "model.language_model.layers.0.mlp.switch_mlp.gate_proj"
    up_name = "model.language_model.layers.0.mlp.switch_mlp.up_proj"
    i64_name = "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"
    expected_i64 = np.array([23703573157769, 20109073645365, (1 << 58) + 7], dtype="<i8")
    i64_2d_name = "model.language_model.layers.1.ple.ple_embedding.debug_matrix"
    expected_i64_2d = np.array([[1, (1 << 55) + 3], [-(1 << 54) - 5, 42]], dtype="<i8")

    miv_path = _write_v2_miv(
        tmp_path / "model.miv",
        [
            (
                {
                    "name": gate_name,
                    "format": fmt,
                    "layout": "mivfp4_expert_gate_up_colocated_g64_v1",
                    "shape": [num_e, n_rows, k_cols],
                    "padded_k": k_cols,
                    "input_transform": "none",
                },
                [
                    ("nax_codes", np.ascontiguousarray(coloc_codes).tobytes()),
                    ("nax_ms", np.ascontiguousarray(coloc_ms).tobytes()),
                ],
            ),
            (
                {
                    "name": up_name,
                    "format": fmt,
                    "layout": "mivfp4_expert_colocated_alias_v1",
                    "shape": [num_e, n_rows, k_cols],
                    "padded_k": k_cols,
                    "input_transform": "none",
                    "colocated_with": gate_name,
                },
                [("colocated_alias", b"\x00" * 256)],
            ),
            (
                {
                    "name": i64_name,
                    "format": "direct_i64_v1",
                    "layout": "contiguous_le_v1",
                    "shape": [3],
                    "input_transform": "none",
                },
                [("data", expected_i64.tobytes())],
            ),
            (
                {
                    "name": i64_2d_name,
                    "format": "direct_i64_v1",
                    "layout": "contiguous_le_v1",
                    "shape": [2, 2],
                    "input_transform": "none",
                },
                [("data", expected_i64_2d.tobytes())],
            ),
        ],
    )

    _, manifest = ma.read_artifact(miv_path, verify_payload=True)

    with MivArtifactReader(miv_path) as reader:
        gate_obj = reader.objects[gate_name]
        up_obj = reader.objects[up_name]
        assert up_obj.colocated_with == gate_name

        # 1) Single-slot plane extraction (no 2x RAM overhead)
        g_planes = reader.load_packed_planes_mlx(gate_obj)
        u_planes = reader.load_packed_planes_mlx(up_obj)
        assert g_planes["nax_codes"].size == g_split["nax_codes"].size
        assert g_planes["nax_ms"].size == g_split["nax_ms"].size
        assert u_planes["nax_codes"].size == u_split["nax_codes"].size
        assert u_planes["nax_ms"].size == u_split["nax_ms"].size

        w_gate_coloc = dequantize_packed_weight_bf16(gate_obj, g_planes)
        w_up_coloc = dequantize_packed_weight_bf16(up_obj, u_planes)

        split_obj = type(gate_obj)(
            object_id=0,
            name="split",
            format=fmt,
            layout="mivfp4_expert_nax_lane_g64_v2",
            shape=(num_e, n_rows, k_cols),
            padded_k=k_cols,
            input_transform="none",
            planes={},
            object_bytes=0,
        )
        w_gate_split = dequantize_packed_weight_bf16(
            split_obj,
            {
                "nax_codes": mx.array(g_split["nax_codes"].reshape(-1), dtype=mx.uint8),
                "nax_ms": mx.array(g_split["nax_ms"].reshape(-1), dtype=mx.uint32),
            },
        )
        w_up_split = dequantize_packed_weight_bf16(
            split_obj,
            {
                "nax_codes": mx.array(u_split["nax_codes"].reshape(-1), dtype=mx.uint8),
                "nax_ms": mx.array(u_split["nax_ms"].reshape(-1), dtype=mx.uint32),
            },
        )
        mx.eval(w_gate_coloc, w_up_coloc, w_gate_split, w_up_split)
        np.testing.assert_allclose(
            np.asarray(w_gate_coloc.astype(mx.float32)),
            np.asarray(w_gate_split.astype(mx.float32)),
            atol=1e-3,
            rtol=0.0,
        )
        np.testing.assert_allclose(
            np.asarray(w_up_coloc.astype(mx.float32)),
            np.asarray(w_up_split.astype(mx.float32)),
            atol=1e-3,
            rtol=0.0,
        )
        # Ensure slot 0 and slot 1 are genuinely distinct
        assert not np.allclose(
            np.asarray(w_gate_coloc.astype(mx.float32)),
            np.asarray(w_up_coloc.astype(mx.float32)),
            atol=1e-2,
        )

        # Spot-check against m5_artifact.decode_artifact_row (including padded expert row 19)
        for obj_name, actual in ((gate_name, w_gate_coloc), (up_name, w_up_coloc)):
            actual_f32 = np.asarray(actual.astype(mx.float32))
            for e_idx, r_idx in ((0, 0), (0, 19), (1, 17)):
                ref_row = ma.decode_artifact_row(
                    miv_path, manifest, obj_name, e_idx * n_rows + r_idx, 0, k_cols
                )
                np.testing.assert_allclose(actual_f32[e_idx, r_idx], ref_row, atol=1e-3, rtol=1e-2)

        # 2) Passing raw 2-slot colocated planes directly into dequantize_packed_weight_bf16
        raw_coloc_planes = {
            "nax_codes": mx.array(np.ascontiguousarray(coloc_codes).reshape(-1), dtype=mx.uint8),
            "nax_ms": mx.array(np.ascontiguousarray(coloc_ms).reshape(-1), dtype=mx.uint32),
        }
        w_gate_raw = dequantize_packed_weight_bf16(gate_obj, raw_coloc_planes)
        w_up_raw = dequantize_packed_weight_bf16(up_obj, raw_coloc_planes)
        mx.eval(w_gate_raw, w_up_raw)
        assert mx.array_equal(w_gate_raw, w_gate_coloc).item()
        assert mx.array_equal(w_up_raw, w_up_coloc).item()

        # 3) direct_i64_v1 preserves exact dtype=int64, shape, and >2^53 precision
        i64_obj = reader.objects[i64_name]
        i64_packed = reader.load_packed_planes_mlx(i64_obj)["data"]
        i64_direct = reader.load_direct_mlx(i64_name, as_bf16=True)
        assert i64_packed.dtype == mx.int64 and i64_packed.shape == (3,)
        assert i64_direct.dtype == mx.int64 and i64_direct.shape == (3,)
        np.testing.assert_array_equal(np.asarray(i64_packed), expected_i64)
        np.testing.assert_array_equal(np.asarray(i64_direct), expected_i64)

        i64_2d = reader.load_direct_mlx(i64_2d_name, as_bf16=True)
        assert i64_2d.dtype == mx.int64 and i64_2d.shape == (2, 2)
        np.testing.assert_array_equal(np.asarray(i64_2d), expected_i64_2d)

        # 4) Missing colocated_with target raises ValueError
        bad_alias = type(up_obj)(
            object_id=up_obj.object_id,
            name="bad.up_proj",
            format=fmt,
            layout="mivfp4_expert_colocated_alias_v1",
            shape=up_obj.shape,
            padded_k=k_cols,
            input_transform="none",
            planes=up_obj.planes,
            object_bytes=256,
            colocated_with="nonexistent.gate_proj",
        )
        with pytest.raises(ValueError, match="colocated_with"):
            reader.load_packed_planes_mlx(bad_alias)
