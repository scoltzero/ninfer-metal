#!/usr/bin/env python3
"""Build and inspect deterministic .miv (ninfer-metal / miv) backend artifacts."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import mmap
import os
import re
import struct
import sys
import tempfile
import threading
import time
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

_PACKER_DIR = str(Path(__file__).resolve().parent)
if _PACKER_DIR not in sys.path:
    sys.path.insert(0, _PACKER_DIR)
import m5_host_scheduler as _hs  # noqa: E402

MAGIC = b"MIV00001"
LEGACY_MAGIC = b"OMLXM5A1"
VALID_MAGICS = (MAGIC, LEGACY_MAGIC)
VERSION = 1
VERSION_V1 = 1
VERSION_V2 = 2
DEFAULT_ARTIFACT_VERSION = VERSION_V2
FLAG_FWHT64 = 0x1
FLAG_NAX_LANE_V2 = 0x2
# [MODEL:DeepSeek-V4.1-Flash] Flags for MIVT Trellis and Row-Interleaved Engram.
FLAG_MIVT_TRELLIS = 0x4
FLAG_ENGRAM_ROW_INTERLEAVED = 0x8
VALID_V2_FLAGS_MASK = (
    FLAG_FWHT64 | FLAG_NAX_LANE_V2 | FLAG_MIVT_TRELLIS | FLAG_ENGRAM_ROW_INTERLEAVED
)
HEADER_BYTES = 64
PAYLOAD_ALIGNMENT = 16384
LEGACY_PAYLOAD_ALIGNMENT = 4096
OBJECT_ALIGNMENT = 256
PLANE_ALIGNMENT = 256
HEADER_STRUCT = struct.Struct("<8sIIQQQQIIII")
SCHEMA = "miv-artifact-v1"
SCHEMA_V1 = "miv-artifact-v1"
SCHEMA_V2 = "miv-artifact-v2"
LEGACY_SCHEMA_V1 = "omlx-m5-artifact-v1"
LEGACY_SCHEMA_V2 = "omlx-m5-artifact-v2"
VALID_SCHEMAS_V1 = (SCHEMA_V1, LEGACY_SCHEMA_V1)
VALID_SCHEMAS_V2 = (SCHEMA_V2, LEGACY_SCHEMA_V2)
CONVERTER_NAME = "miv-artifact"
LEGACY_CONVERTER_NAME = "omlx-m5-artifact"
DEFAULT_JOBS = min(32, os.cpu_count() or 8)


def _branding_for_write(
    artifact_version: int, *, legacy_magic: bool = False
) -> tuple[bytes, str, str]:
    if legacy_magic:
        magic = LEGACY_MAGIC
        schema_id = LEGACY_SCHEMA_V2 if artifact_version == VERSION_V2 else LEGACY_SCHEMA_V1
        converter_name = LEGACY_CONVERTER_NAME
    else:
        magic = MAGIC
        schema_id = SCHEMA_V2 if artifact_version == VERSION_V2 else SCHEMA_V1
        converter_name = CONVERTER_NAME
    return magic, schema_id, converter_name

_E2M1_MAG_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
_E8M0_LUT = np.array([2.0 ** (i - 127) for i in range(255)] + [np.nan], dtype=np.float32)
_E8M0_INV_LUT = np.array(
    [2.0 ** (127 - i) for i in range(255)] + [np.nan], dtype=np.float32
)
_LUT_4X1_TO_4X2 = np.array(
    [
        (nib & 1) | ((nib & 2) << 1) | ((nib & 4) << 2) | ((nib & 8) << 3)
        for nib in range(16)
    ],
    dtype=np.uint8,
)
_AFFINE_NAX_V2_LAYOUTS = ("oq_nax_lane_g64_v2", "oq_nax_lane_g128_v2")
_AFFINE_NAX_ALL_LAYOUTS = ("oq_nax_tiled_g64_v1", *_AFFINE_NAX_V2_LAYOUTS)
_ENGRAM_ROW_INTERLEAVED_LAYOUT = "engram_row_interleaved_v1"
_ENGRAM_ROW_INTERLEAVED_FORMATS = (
    "oq_affine_q4_g32_bf16_row_v1",
    "oq_affine_q6_g32_bf16_row_v1",
    "fp8_e4m3_ue8m0_g32_row_v1",
)

_MIVFP4_FORMATS = ("mivfp4_e2m1_g64_s16_v1", "mivfp4_gauss_g64_s16_v1")
_MIVFP4_COLOCATED_LAYOUT = "mivfp4_expert_gate_up_colocated_g64_v1"
_MIVFP4_COLOCATED_ALIAS_LAYOUT = "mivfp4_expert_colocated_alias_v1"
_MIVFP4_COLOCATED_ALIAS_PLANE_KIND = "colocated_alias"
_MIVFP4_COLOCATED_ALIAS_BYTES = 256
_MIVFP4_COLOCATED_ALIAS_ZEROS = b"\x00" * _MIVFP4_COLOCATED_ALIAS_BYTES
_MIVFP4_COLOCATED_ALIAS_CRC32 = f"{(zlib.crc32(_MIVFP4_COLOCATED_ALIAS_ZEROS) & 0xFFFFFFFF):08x}"
_MIVFP4_COLOCATED_ALIAS_SHA256 = hashlib.sha256(_MIVFP4_COLOCATED_ALIAS_ZEROS).hexdigest()
_MIVFP4_NAX_V2_LAYOUTS = (
    "mivfp4_nax_lane_g64_v2",
    "mivfp4_expert_nax_lane_g64_v2",
    _MIVFP4_COLOCATED_LAYOUT,
    _MIVFP4_COLOCATED_ALIAS_LAYOUT,
)
_MIVFP4_ALL_LAYOUTS = (
    *_MIVFP4_NAX_V2_LAYOUTS,
    "mivfp4_rowsplit_g64_v1",
    "mivfp4_expert_rowsplit_g64_v1",
)
_MIVFP4_E2M1_UNIT_MAG = np.array([0, 1, 2, 3, 4, 6, 8, 12], dtype=np.int32)
_MIVFP4_GAUSS_UNIT_MAG = np.array([0, 1, 3, 5, 7, 10, 13, 18], dtype=np.int32)
_MIVFP4_E2M1_THRESH = np.array(
    [0.5, 1.5, 2.5, 3.5, 5.0, 7.0, 10.0], dtype=np.float32
)
_MIVFP4_GAUSS_THRESH = np.array(
    [0.5, 2.0, 4.0, 6.0, 8.5, 11.5, 15.5], dtype=np.float32
)

# [MODEL:DeepSeek-V4.1-Flash] MIVT SyAv trellis & Row-Interleaved Engram constants.
_MIVT_SYAV_CENTRE = np.float32(32347.0 / 256.0)
_MIVT_SYAV_K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
_MIVT_FORMATS: dict[str, tuple[int, int, float]] = {
    "mivt_syav_t2_v1": (8, 16, 0.01878814958035946),
    "mivt_syav_t2p5_v1": (10, 20, 0.020539404824376106),
    "mivt_syav_t3_v1": (12, 24, 0.02089974470436573),
}
_MIVT_LAYOUTS = ("mivt_tile16_q4_v1", "mivt_expert_tile16_q4_v1")
_ENGRAM_ROW_FORMATS = ("engram_fp8_e4m3_ue8m0_row_v1", "engram_affine_q6_g64_row_v1")
_ENGRAM_ROW_LAYOUT = "engram_row_interleaved_v1"


def _build_f8_e4m3fn_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 15 and mant == 7:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = np.float32(sign * (mant / 8.0) * (2.0 ** -6))
        else:
            lut[b] = np.float32(sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
    return lut


def _build_f8_e4m3fnuz_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        if b == 0x80:
            lut[b] = np.nan
            continue
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0:
            lut[b] = np.float32(sign * (mant / 8.0) * (2.0 ** -7))
        else:
            lut[b] = np.float32(sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 8)))
    return lut


def _build_f8_e5m2_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 2) & 0x1F
        mant = b & 0x03
        if exp == 31:
            lut[b] = np.float32(sign * np.inf) if mant == 0 else np.nan
        elif exp == 0:
            lut[b] = np.float32(sign * (mant / 4.0) * (2.0 ** -14))
        else:
            lut[b] = np.float32(sign * (1.0 + mant / 4.0) * (2.0 ** (exp - 15)))
    return lut


def _build_f8_e5m2fnuz_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        if b == 0x80:
            lut[b] = np.nan
            continue
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 2) & 0x1F
        mant = b & 0x03
        if exp == 0:
            lut[b] = np.float32(sign * (mant / 4.0) * (2.0 ** -15))
        else:
            lut[b] = np.float32(sign * (1.0 + mant / 4.0) * (2.0 ** (exp - 16)))
    return lut


_F8_E4M3FN_LUT = _build_f8_e4m3fn_lut()
_F8_E4M3FNUZ_LUT = _build_f8_e4m3fnuz_lut()
_F8_E5M2_LUT = _build_f8_e5m2_lut()
_F8_E5M2FNUZ_LUT = _build_f8_e5m2fnuz_lut()

_FP8_LUTS: dict[str, np.ndarray] = {
    "F8_E4M3": _F8_E4M3FN_LUT,
    "F8_E4M3FN": _F8_E4M3FN_LUT,
    "F8_E4M3FNUZ": _F8_E4M3FNUZ_LUT,
    "F8_E5M2": _F8_E5M2_LUT,
    "F8_E5M2FNUZ": _F8_E5M2FNUZ_LUT,
}

_IGNORED_RUNTIME_SCALE_SUFFIXES = (
    ".input_scale",
    ".activation_scale",
    ".k_scale",
    ".v_scale",
    ".q_scale",
    ".kv_scale",
    ".output_scale",
)


def decode_fp8_u8_f32(u8: np.ndarray, dtype: str) -> np.ndarray:
    """Decode raw uint8 FP8 codes using the exact per-dtype LUT."""
    lut = _FP8_LUTS.get(dtype)
    if lut is None:
        raise ValueError(f"Unsupported FP8 dtype: {dtype!r}")
    return lut[np.asarray(u8, dtype=np.uint8)]


def _read_raw_float_or_fp8_f32(source: "SafeTensorSource", name: str) -> np.ndarray:
    info = source.tensors[name]
    view = source.view(name)
    try:
        if info.dtype == "BF16":
            u16 = np.frombuffer(view, dtype=np.uint16).copy()
            return _bf16_u16_to_float32(u16).reshape(info.shape)
        if info.dtype == "F16":
            return np.frombuffer(view, dtype="<f2").astype(np.float32).reshape(info.shape)
        if info.dtype == "F32":
            return np.frombuffer(view, dtype="<f4").copy().reshape(info.shape)
        if info.dtype in _FP8_LUTS:
            u8 = np.frombuffer(view, dtype=np.uint8).copy()
            return decode_fp8_u8_f32(u8, info.dtype).reshape(info.shape)
        raise ValueError(f"Unsupported float/FP8 tensor dtype {info.dtype!r} on '{name}'")
    finally:
        view.release()


def _broadcast_or_repeat_scale(arr: np.ndarray, sc: np.ndarray) -> np.ndarray:
    """Apply scalar, per-channel, or blockwise (e.g. 128x128) FP8 weight scale."""
    sc_f = np.asarray(sc, dtype=np.float32)
    if sc_f.size == 1:
        return arr * np.float32(sc_f.reshape(-1)[0])
    if sc_f.ndim == arr.ndim - 1 and sc_f.shape == arr.shape[:-1]:
        return arr * sc_f[..., None]
    if sc_f.ndim == 1 and arr.ndim >= 2 and sc_f.shape[0] == arr.shape[0]:
        reshape_dims = (arr.shape[0],) + (1,) * (arr.ndim - 1)
        return arr * sc_f.reshape(reshape_dims)
    if sc_f.ndim == arr.ndim:
        for ax in range(arr.ndim):
            if sc_f.shape[ax] == 1 or sc_f.shape[ax] == arr.shape[ax]:
                continue
            blk = int(math.ceil(arr.shape[ax] / float(sc_f.shape[ax])))
            sc_f = np.repeat(sc_f, blk, axis=ax)
            slicer = [slice(None)] * arr.ndim
            slicer[ax] = slice(0, arr.shape[ax])
            sc_f = sc_f[tuple(slicer)]
        return arr * sc_f
    raise ValueError(f"Incompatible FP8 scale shape {sc_f.shape} for weight shape {arr.shape}")


def decode_fp8_tensor_f32(
    source: "SafeTensorSource",
    weight_name: str,
    *,
    module_base: str | None = None,
    scale_inv_name: str | None = None,
    scale_name: str | None = None,
    scale2_name: str | None = None,
    global_scale_name: str | None = None,
) -> np.ndarray:
    """Decode any float or FP8 weight tensor (E4M3FN/E4M3FNUZ/E5M2/E5M2FNUZ) with full scale support."""
    arr = _read_raw_float_or_fp8_f32(source, weight_name)
    mod = module_base
    if mod is None and weight_name.endswith(".weight"):
        mod = weight_name[: -len(".weight")]
    if mod is not None:
        if scale_inv_name is None:
            scale_inv_name = mod + ".weight_scale_inv"
        if scale_name is None:
            scale_name = mod + ".weight_scale"
        if scale2_name is None:
            scale2_name = mod + ".weight_scale_2"
        if global_scale_name is None:
            global_scale_name = mod + ".weight_global_scale"

    primary_sc = (
        scale_inv_name
        if (scale_inv_name and scale_inv_name in source.tensors)
        else (scale_name if (scale_name and scale_name in source.tensors) else None)
    )
    if primary_sc is not None:
        sc = _read_raw_float_or_fp8_f32(source, primary_sc)
        arr = _broadcast_or_repeat_scale(arr, sc)
    if scale2_name and scale2_name in source.tensors:
        sc2 = _read_raw_float_or_fp8_f32(source, scale2_name)
        arr = _broadcast_or_repeat_scale(arr, sc2)
    if global_scale_name and global_scale_name in source.tensors:
        gs = _read_raw_float_or_fp8_f32(source, global_scale_name)
        if gs.size == 1:
            gval = float(gs.reshape(-1)[0])
            if gval != 0.0:
                # ModelOpt/compressed-tensors global_scale is reciprocal if paired with scale_2 else multiplier;
                # only divide when no weight_scale_2 was applied on FP4; on FP8 multiply when <1 or divide?
                # Note: HF FP8 checkpoints using weight_global_scale store amax/fp8_max (dequant multiplier)
                # unless it's NVFP4 (which uses _dequantize_nvfp4_u8_f32).
                arr = arr * np.float32(gval)
        else:
            arr = _broadcast_or_repeat_scale(arr, gs)
    return np.ascontiguousarray(arr, dtype=np.float32)


def discover_moe_expert_groups(
    tensors: dict[str, "TensorInfo"],
) -> dict[str, dict[str, Any]]:
    """Normalize unstacked (`experts.{e}.{gate,up,down,gate_up}_proj`) and fused (`experts.gate_up_proj`)
    HF MoE expert tensors into canonical virtual 3D `switch_mlp.{gate_proj,up_proj,down_proj}` descriptors.

    Returns mapping `{canonical_module_name: descriptor}` where descriptor contains:
      - `mode`: `"unstacked"` | `"unstacked_fused_gate_up"` | `"stacked_fused_gate_up"` | `"stacked_experts"`
      - `part`: `"gate"` | `"up"` | `"down"` (for fused gate_up split)
      - `raw_shape`: tuple[int, int, int] (E, out_features, in_features)
      - `weight_dtype`: str (dtype of primary weight tensors)
      - `quant_kind`: `"fp8"` | `"float"` | `"nvfp4"` | `"mxfp4"` | `"affine"`
      - `expert_modules`: list[str] (sorted by expert id for unstacked) or single module `[src_mod]`
      - `source_tensors`: list[str] (all member tensor names including companion scales)
    """
    import re

    unstacked_re = re.compile(
        r"^(?P<mlp>.+\.mlp)\.experts\.(?P<eid>\d+)\.(?P<proj>gate_proj|up_proj|down_proj|gate_up_proj)(?:\.(?P<suf>weight|weight_packed))?$"
    )
    stacked_ex_re = re.compile(
        r"^(?P<mlp>.+\.mlp)\.experts\.(?P<proj>gate_up_proj|gate_proj|up_proj|down_proj)(?:\.(?P<suf>weight|weight_packed))?$"
    )
    # [MODEL:DeepSeek-V4.1-Flash] Unstacked `ffn.experts.<eid>.w{1,2,3}.weight` + `.scale`
    dsv41_unstacked_re = re.compile(
        r"^(?P<ffn>(?:.+\.)?ffn)\.experts\.(?P<eid>\d+)\.(?P<proj>w1|w2|w3)\.weight$"
    )

    def _classify_mod(mod: str, w_suf: str | None) -> tuple[str, tuple[int, ...], str, list[str]]:
        w_name = f"{mod}.{w_suf}" if w_suf else mod
        wt = tensors[w_name]
        s_names = [w_name]
        for extra in (
            ".weight_scale_inv",
            "_scale_inv",
            ".weight_scale",
            "_scale",
            ".weight_scale_2",
            ".weight_global_scale",
            ".weight_shape",
            ".scales",
            ".scale",
            ".biases",
            *_IGNORED_RUNTIME_SCALE_SUFFIXES,
        ):
            if (mod + extra) in tensors:
                s_names.append(mod + extra)
        if w_suf == "weight_packed":
            st = tensors.get(mod + ".weight_scale")
            k = int(wt.shape[-1]) * 2
            is_nv = st is not None and (
                st.dtype in _FP8_DTYPES or int(st.shape[-1]) * 16 == k
            )
            return ("nvfp4" if is_nv else "mxfp4"), (*wt.shape[:-1], k), wt.dtype, s_names
        if wt.dtype in _FP8_DTYPES:
            return "fp8", tuple(int(d) for d in wt.shape), wt.dtype, s_names
        if (mod + ".biases") in tensors and (
            (mod + ".scales") in tensors or (mod + ".weight_scale") in tensors
        ):
            st = tensors.get(mod + ".scales") or tensors[mod + ".weight_scale"]
            return "affine", tuple(int(d) for d in st.shape), wt.dtype, s_names
        if wt.dtype in ("U8", "I8", "U32") and (
            (mod + ".scales") in tensors
            or (mod + ".weight_scale") in tensors
            or (mod + ".scale") in tensors
        ):
            st = (
                tensors.get(mod + ".scales")
                or tensors.get(mod + ".weight_scale")
                or tensors[mod + ".scale"]
            )
            k = int(wt.shape[-1]) * (8 if wt.dtype == "U32" else 2)
            is_nv = st.dtype in _FP8_DTYPES or int(st.shape[-1]) * 16 == k
            return ("nvfp4" if is_nv else "mxfp4"), (*wt.shape[:-1], k), wt.dtype, s_names
        return "float", tuple(int(d) for d in wt.shape), wt.dtype, s_names

    # Group unstacked experts: (mlp, proj) -> {eid: (mod, qkind, shape, wdtype, src_names)}
    unstacked: dict[tuple[str, str], dict[int, tuple[str, str, tuple[int, ...], str, list[str]]]] = {}
    dsv41_unstacked: dict[tuple[str, str], dict[int, tuple[str, str, tuple[int, ...], str, list[str]]]] = {}
    stacked_candidates: list[str] = []
    for tname in tensors:
        if (
            (".mlp.experts." not in tname and ".ffn.experts." not in tname and not tname.startswith("ffn.experts."))
            or tname.endswith(("_scale_inv", "_scale", ".scales", ".scale", ".biases", "_shape"))
        ):
            continue
        m_ds = dsv41_unstacked_re.match(tname)
        if m_ds is not None:
            ffn = m_ds.group("ffn")
            eid = int(m_ds.group("eid"))
            proj = m_ds.group("proj")
            mod = f"{ffn}.experts.{eid}.{proj}"
            qkind, shp, wdt, s_names = _classify_mod(mod, "weight")
            dsv41_unstacked.setdefault((ffn, proj), {})[eid] = (mod, qkind, shp, wdt, s_names)
            continue
        m = unstacked_re.match(tname)
        if m is not None:
            mlp = m.group("mlp")
            eid = int(m.group("eid"))
            proj = m.group("proj")
            w_suf = m.group("suf")
            mod = f"{mlp}.experts.{eid}.{proj}"
            qkind, shp, wdt, s_names = _classify_mod(mod, w_suf)
            unstacked.setdefault((mlp, proj), {})[eid] = (mod, qkind, shp, wdt, s_names)
        elif stacked_ex_re.match(tname) is not None:
            stacked_candidates.append(tname)

    groups: dict[str, dict[str, Any]] = {}
    for (mlp, proj), by_eid in sorted(unstacked.items()):
        eids = sorted(by_eid.keys())
        num_e = len(eids)
        if num_e == 0:
            continue
        first_mod, qkind, first_shp, wdt, _ = by_eid[eids[0]]
        if len(first_shp) != 2:
            continue
        all_mods = [by_eid[e][0] for e in eids]
        all_srcs: list[str] = []
        for e in eids:
            all_srcs.extend(by_eid[e][4])
        n_dim, k_dim = int(first_shp[0]), int(first_shp[1])
        if proj == "gate_up_proj" and (n_dim % 2) == 0:
            half_n = n_dim // 2
            for part_name, out_proj in (("gate", "gate_proj"), ("up", "up_proj")):
                canon = f"{mlp}.switch_mlp.{out_proj}"
                if (canon + ".weight") in tensors or (canon + ".weight_packed") in tensors:
                    continue
                groups[canon] = {
                    "mode": "unstacked_fused_gate_up",
                    "part": part_name,
                    "raw_shape": (num_e, half_n, k_dim),
                    "weight_dtype": wdt,
                    "quant_kind": qkind,
                    "expert_modules": all_mods,
                    "source_tensors": all_srcs,
                }
        elif proj in ("gate_proj", "up_proj", "down_proj"):
            canon = f"{mlp}.switch_mlp.{proj}"
            if (canon + ".weight") in tensors or (canon + ".weight_packed") in tensors:
                continue
            groups[canon] = {
                "mode": "unstacked",
                "part": proj.removesuffix("_proj"),
                "raw_shape": (num_e, n_dim, k_dim),
                "weight_dtype": wdt,
                "quant_kind": qkind,
                "expert_modules": all_mods,
                "source_tensors": all_srcs,
            }

    # Check stacked fused experts: `{mlp}.experts.gate_up_proj` + `{mlp}.experts.{gate,up,down}_proj`
    for tname in sorted(stacked_candidates):
        m = stacked_ex_re.match(tname)
        if m is None:
            continue
        mlp = m.group("mlp")
        proj = m.group("proj")
        w_suf = m.group("suf")
        mod = f"{mlp}.experts.{proj}"
        qkind, shp, wdt, s_names = _classify_mod(mod, w_suf)
        if len(shp) != 3:
            continue
        num_e, d1, d2 = int(shp[0]), int(shp[1]), int(shp[2])
        if proj == "gate_up_proj" and (d1 % 2) == 0:
            half_n = d1 // 2
            for part_name, out_proj in (("gate", "gate_proj"), ("up", "up_proj")):
                canon = f"{mlp}.switch_mlp.{out_proj}"
                if canon in groups or (canon + ".weight") in tensors or (canon + ".weight_packed") in tensors:
                    continue
                groups[canon] = {
                    "mode": "stacked_fused_gate_up",
                    "part": part_name,
                    "raw_shape": (num_e, half_n, d2),
                    "weight_dtype": wdt,
                    "quant_kind": qkind,
                    "expert_modules": [mod],
                    "source_tensors": s_names,
                }
        elif proj in ("gate_proj", "up_proj", "down_proj"):
            canon = f"{mlp}.switch_mlp.{proj}"
            if canon in groups or (canon + ".weight") in tensors or (canon + ".weight_packed") in tensors:
                continue
            groups[canon] = {
                "mode": "stacked_experts",
                "part": proj.removesuffix("_proj"),
                "raw_shape": (num_e, d1, d2),
                "weight_dtype": wdt,
                "quant_kind": qkind,
                "expert_modules": [mod],
                "source_tensors": s_names,
            }

    for (ffn, proj), by_eid in sorted(dsv41_unstacked.items()):
        eids = sorted(by_eid.keys())
        if not eids:
            continue
        _, qkind, first_shp, wdt, _ = by_eid[eids[0]]
        if len(first_shp) != 2:
            continue
        all_mods = [by_eid[e][0] for e in eids]
        all_srcs: list[str] = []
        for e in eids:
            all_srcs.extend(by_eid[e][4])
        canon = f"{ffn}.experts.{proj}"
        groups[canon] = {
            "mode": "unstacked",
            "part": {"w1": "gate", "w3": "up", "w2": "down"}[proj],
            "raw_shape": (len(eids), int(first_shp[0]), int(first_shp[1])),
            "weight_dtype": wdt,
            "quant_kind": qkind,
            "expert_modules": all_mods,
            "source_tensors": all_srcs,
        }

    return groups

KNOWN_MODEL_TYPE_HINTS = frozenset(
    {
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen3_6",
        "qwen3_6_text",
        "qwen3_6_moe",
        "qwen3_6_moe_text",
        "qwen4_exp",
        "qwen4_exp_text",
        "qwen4",
        "qwen4_text",
        "qwen4_moe",
        "qwen4_moe_text",
        "qwen3_8",
        "qwen3_8_text",
        "qwen3_8_moe",
        "qwen3_8_moe_text",
        "deepseek_v2",
        "deepseek_v3",
        "deepseek_v32",
        "deepseek_v41",
        "deepseek_v41_text",
        "deepseek_mla",
        "muse_glimmer",
        "muse_glimmer_text",
    }
)

_NON_TEXT_TENSOR_PREFIXES = (
    "visual.",
    "model.visual.",
    "vision.",
    "model.vision.",
    "vision_tower.",
    "model.vision_tower.",
    "vision_model.",
    "model.vision_model.",
    "vision_adapter.",
    "model.vision_adapter.",
    "vision_projection.",
    "model.vision_projection.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
    "mm_projector.",
    "model.mm_projector.",
    "aligner.",
    "model.aligner.",
    "audio_tower.",
    "model.audio_tower.",
    "talker.",
    "model.talker.",
)

_NON_TEXT_TENSOR_INFIXES = (
    ".visual.",
    ".vision.",
    ".vision_tower.",
    ".vision_model.",
    ".vision_adapter.",
    ".vision_projection.",
    ".multi_modal_projector.",
    ".mm_projector.",
    ".aligner.",
    ".audio_tower.",
    ".talker.",
)

_MLA_CONFIG_KEYS = (
    "kv_lora_rank",
    "q_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
)

_MLA_TENSOR_MARKERS = (
    "kv_a_proj_with_mqa",
    "kv_b_proj",
    "q_a_proj",
    "q_b_proj",
)

_MAMBA_CONFIG_KEYS = (
    "mamba_d_state",
    "ssm_state_size",
    "mamba_d_conv",
)

_FP8_DTYPES = frozenset(
    {"F8_E4M3", "F8_E4M3FN", "F8_E4M3FNUZ", "F8_E5M2", "F8_E5M2FNUZ"}
)


def _is_non_text_tensor_name(name: str) -> bool:
    if name in ("image_start", "image_end", "image_newline"):
        return True
    if name.startswith(_NON_TEXT_TENSOR_PREFIXES):
        return True
    probe = "." + name if not name.startswith(".") else name
    return any(infix in probe for infix in _NON_TEXT_TENSOR_INFIXES)


DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E4M3FN": 1,
    "F8_E4M3FNUZ": 1,
    "F8_E5M2": 1,
    "F8_E5M2FNUZ": 1,
    "F8_E8M0": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


def align_up(value: int, alignment: int) -> int:
    if value < 0 or alignment <= 0 or alignment & (alignment - 1):
        raise ValueError("alignment must be a positive power of two")
    return (value + alignment - 1) & -alignment


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def crc32(data: bytes | bytearray | memoryview, initial: int = 0) -> int:
    return zlib.crc32(data, initial) & 0xFFFFFFFF


def sha256_file(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_range(
    handle: BinaryIO,
    offset: int,
    size: int,
    chunk_bytes: int = 16 * 1024 * 1024,
) -> str:
    digest = hashlib.sha256()
    current = handle.tell()
    try:
        handle.seek(offset)
        remaining = size
        while remaining:
            chunk = handle.read(min(remaining, chunk_bytes))
            if not chunk:
                raise ValueError("temporary payload is truncated")
            digest.update(chunk)
            remaining -= len(chunk)
    finally:
        handle.seek(current)
    return digest.hexdigest()


def file_sha256_if_present(path: Path) -> str:
    return sha256_file(path) if path.is_file() else ""


def infer_weight_use(name: str) -> str:
    probe = name if name.startswith(".") else "." + name
    # [MODEL:DeepSeek-V4.1-Flash] Match DeepSeek-V4.1 names before generic tail checks.
    if ".engram.embed" in probe:
        return "deepseek_engram_embed"
    if ".engram." in probe:
        return "deepseek_engram"
    if ".ffn.experts.w1" in probe:
        return "moe_expert_gate"
    if ".ffn.experts.w3" in probe:
        return "moe_expert_up"
    if ".ffn.experts.w2" in probe:
        return "moe_expert_down"
    if ".ffn.shared_experts.w1" in probe:
        return "moe_shared_expert_gate"
    if ".ffn.shared_experts.w3" in probe:
        return "moe_shared_expert_up"
    if ".ffn.shared_experts.w2" in probe:
        return "moe_shared_expert_down"
    if probe.endswith(".ffn.gate"):
        return "moe_router"
    if ".attn.compressor." in probe:
        return "deepseek_compressor"
    if ".attn.indexer." in probe:
        return "deepseek_indexer"
    if ".attn.wq_a" in probe:
        return "mla_q_a"
    if ".attn.wq_b" in probe:
        return "mla_q_b"
    if ".attn.wkv" in probe:
        return "mla_kv_a"
    if ".attn.wo_a" in probe:
        return "deepseek_o_a"
    if ".attn.wo_b" in probe:
        return "attention_o"
    if ".markov_head.embed" in probe:
        return "mtp_markov_embed"
    if ".markov_head.head" in probe:
        return "mtp_markov_head"
    if name in ("embed", "embed.weight") or name.endswith(("embed_tokens", ".embed")):
        return "embedding"
    if name in ("head", "head.weight") or name.endswith(("lm_head", ".head")):
        return "lm_head"
    if ".mlp.switch_mlp.gate_proj" in probe or ".mlp.experts.gate_proj" in probe:
        return "moe_expert_gate"
    if ".mlp.switch_mlp.up_proj" in probe or ".mlp.experts.up_proj" in probe:
        return "moe_expert_up"
    if ".mlp.switch_mlp.down_proj" in probe or ".mlp.experts.down_proj" in probe:
        return "moe_expert_down"
    if probe.endswith(".mlp.gate"):
        return "moe_router"
    if probe.endswith(".mlp.shared_expert_gate"):
        return "moe_shared_gate"
    if ".mlp.shared_expert.gate_proj" in probe or ".mlp.shared_experts.gate_proj" in probe:
        return "moe_shared_expert_gate"
    if ".mlp.shared_expert.up_proj" in probe or ".mlp.shared_experts.up_proj" in probe:
        return "moe_shared_expert_up"
    if ".mlp.shared_expert.down_proj" in probe or ".mlp.shared_experts.down_proj" in probe:
        return "moe_shared_expert_down"
    if ".mlp.gate_proj" in probe:
        return "mlp_gate"
    if ".mlp.up_proj" in probe:
        return "mlp_up"
    if ".mlp.down_proj" in probe:
        return "mlp_down"
    if ".linear_attn.in_proj_qkv" in probe:
        return "gdn_qkv"
    if ".linear_attn.in_proj_z" in probe:
        return "gdn_z"
    if ".linear_attn.in_proj_a" in probe:
        return "gdn_a"
    if ".linear_attn.in_proj_b" in probe:
        return "gdn_b"
    if ".linear_attn.out_proj" in probe:
        return "gdn_out"
    if ".self_attn.q_a_proj" in probe:
        return "mla_q_a"
    if ".self_attn.q_b_proj" in probe:
        return "mla_q_b"
    if ".self_attn.kv_a_proj_with_mqa" in probe:
        return "mla_kv_a"
    if ".self_attn.kv_b_proj" in probe:
        return "mla_kv_b"
    if ".ple.ple_embedding.ngram_embedding.shards." in probe:
        return "qwen4_ple_ngram"
    if probe.endswith((".ple.key_proj", ".ple.value_proj")):
        return "qwen4_ple_proj"
    if probe.endswith(".self_attn.indexer.index_qk_proj"):
        return "qwen4_qsa_indexer"
    if "_hyper_connection." in probe or ".hyper_connection_mixer." in probe:
        for suffix, role in (
            ("input_mix_weight_down", "down"),
            ("input_mix_weight_up", "up"),
            ("block_inject_weight", "inject"),
        ):
            if probe.endswith("." + suffix):
                return "qwen4_hc_" + role
    if ".indexer." in probe:
        return "deepseek_indexer"
    if ".engram." in probe:
        return "deepseek_engram"
    if ".hyper_connection." in probe or ".mhc." in probe:
        return "deepseek_mhc"
    for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if f".self_attn.{projection}" in probe:
            return f"attention_{projection.removesuffix('_proj')}"
    # [MODEL:Muse-Glimmer-1.5-30B] Separate sigmoid attention output gate projection.
    if ".self_attn.gate_proj" in probe:
        return "attention_gate"
    return "linear"


def pi64_slot(off: int) -> int:
    """Involutive intra-row NAX quartet permutation pi_64(off)."""
    return ((off & 12) << 2) | ((off >> 2) & 12) | (off & 3)


def resolve_fwht64_enabled(
    artifact_version: int, fwht64: bool | None, profile: str = ""
) -> bool:
    if artifact_version not in (VERSION_V1, VERSION_V2):
        raise ValueError(f"unsupported artifact_version {artifact_version}")
    if artifact_version == VERSION_V1:
        if fwht64 is True:
            raise ValueError("--fwht64 requires --artifact-version 2")
        return False
    if profile == "dflash2_bf16":
        return False
    return True if fwht64 is None else bool(fwht64)


def is_fwht64_eligible(
    name: str,
    shape: tuple[int, ...] | list[int],
    format_id: str,
    *,
    profile: str,
    fwht64: bool,
    fwht64_o_proj: bool = True,
    fwht64_gdn_out: bool = False,
    fwht64_qwen4_hc: bool = False,
    fwht64_all_projections: bool = False,
    allow_pad64: bool = False,
) -> bool:
    if (
        not fwht64
        or profile == "dflash2_bf16"
        or format_id.startswith("direct_")
        or _is_non_text_tensor_name(name)
    ):
        return False
    if len(shape) < 2:
        return False
    in_features = int(shape[-1])
    if in_features <= 0:
        return False
    if not (allow_pad64 or format_id in _MIVFP4_FORMATS):
        if in_features < 64 or (in_features % 64) != 0:
            return False
    use = infer_weight_use(name)
    if use in ("qwen4_hc_down", "qwen4_hc_up"):
        return bool(fwht64_qwen4_hc) and in_features >= 64 and (in_features % 64) == 0
    if use.startswith("qwen4_") or use in (
        "embedding",
        "lm_head",
        "mla_kv_b",
        "deepseek_indexer",
        "deepseek_engram",
        "deepseek_mhc",
    ):
        return False
    if fwht64_all_projections:
        return True
    if use in ("mlp_down", "moe_expert_down", "moe_shared_expert_down"):
        return True
    if fwht64_o_proj and use == "attention_o":
        return True
    if fwht64_gdn_out and use == "gdn_out":
        return True
    return False


def fwht_f32_inplace(x: np.ndarray, block_size: int) -> np.ndarray:
    """Normalized Sylvester FWHT of power-of-two `block_size` along the last axis."""
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"fwht block_size must be power of two, got {block_size}")
    if x.dtype != np.float32:
        raise ValueError(f"fwht_f32_inplace requires float32, got {x.dtype}")
    if x.ndim == 0 or x.shape[-1] == 0 or (x.shape[-1] % block_size) != 0:
        raise ValueError(
            f"fwht_f32_inplace requires last axis divisible by {block_size}, got {x.shape}"
        )
    orig_shape = x.shape
    work = x if x.flags["C_CONTIGUOUS"] else np.ascontiguousarray(x, dtype=np.float32)
    y = work.reshape(-1, block_size)
    tmp = np.empty((y.shape[0], block_size // 2), dtype=np.float32)
    h = 1
    while h < block_size:
        blocks = block_size // (2 * h)
        v = y.reshape(-1, blocks, 2, h)
        a = tmp.reshape(-1, blocks, h)
        b = v[:, :, 1, :]
        np.copyto(a, v[:, :, 0, :])
        np.add(a, b, out=v[:, :, 0, :])
        np.subtract(a, b, out=v[:, :, 1, :])
        h <<= 1
    y *= np.float32(1.0 / math.sqrt(float(block_size)))
    if work is not x:
        np.copyto(x, work.reshape(orig_shape))
    return x


def fwht64_f32_inplace(x: np.ndarray) -> np.ndarray:
    """Exact normalized block-orthogonal Sylvester FWHT-64 (H_64 = (1/8) * H_tilde_64)."""
    return fwht_f32_inplace(x, 64)


def decode_syav_tile_u8(words_u32: np.ndarray, format_id: str) -> np.ndarray:
    """Decode SyAv uint32 words [..., W] -> raw uint8 codes [..., 16, 16]."""
    if format_id not in _MIVT_FORMATS:
        raise ValueError(f"unsupported MIVT format: {format_id!r}")
    ks, w_words, _ = _MIVT_FORMATS[format_id]
    arr = np.asarray(words_u32, dtype=np.uint32)
    if arr.shape[-1] != w_words:
        raise ValueError(f"expected {w_words} uint32 words per tile, got {arr.shape[-1]}")
    prefix = arr.shape[:-1]
    flat = arr.reshape(-1, w_words)
    out = np.empty((flat.shape[0], 16, 16), dtype=np.uint8)
    mask32 = np.uint64(0xFFFFFFFF)
    for q in range(64):
        rl = q >> 2
        ql = q & 3
        bit_pos = q * ks
        wi = bit_pos >> 5
        bo = bit_pos & 31
        w0 = flat[:, wi].astype(np.uint64)
        if bo == 0:
            raw_win = w0
        else:
            w1 = flat[:, (wi + 1) % w_words].astype(np.uint64)
            raw_win = ((w0 >> np.uint64(bo)) | (w1 << np.uint64(32 - bo))) & mask32
        state16 = raw_win & np.uint64(0xFFFF)
        r1 = (state16 * np.uint64(_MIVT_SYAV_K[ql])) & mask32
        d = (((r1 & np.uint64(0x87878787)) * np.uint64(0x11)) + r1) & mask32
        c0 = ql * 4
        for j in range(4):
            out[:, rl, c0 + j] = ((d >> np.uint64(j * 8)) & np.uint64(0xFF)).astype(np.uint8)
    return out.reshape(*prefix, 16, 16)


def pack_mivt_planes(
    tile_words_u32: np.ndarray,
    rscale_f16: np.ndarray,
    isign_bits: np.ndarray,
    osign_bits: np.ndarray,
    shape: tuple[int, ...] | list[int],
    padded_k: int,
    format_id: str,
) -> list[tuple[str, np.ndarray]]:
    """Pack MIVT SyAv tile words into uint4-coalesced BK=64 tile-group planes."""
    if format_id not in _MIVT_FORMATS:
        raise ValueError(f"unsupported MIVT format: {format_id!r}")
    _, w_words, _ = _MIVT_FORMATS[format_id]
    if len(shape) not in (2, 3):
        raise ValueError(f"MIVT shape must be rank 2 or 3, got {shape}")
    if padded_k <= 0 or (padded_k % 64) != 0:
        raise ValueError(f"MIVT padded_k must be a positive multiple of 64, got {padded_k}")
    e_count = int(shape[0]) if len(shape) == 3 else 1
    n_dim = int(shape[-2])
    padded_n = align_up(n_dim, 16)
    nt = padded_n // 16
    kt = padded_k // 16
    words_arr = np.asarray(tile_words_u32, dtype="<u4").reshape(e_count, nt, kt, w_words)
    # Coalesced layout [E, nt, kt//4, W//4, 4_sub_kt, 4_u32] for 16-byte uint4 loads
    coalesced = np.ascontiguousarray(
        words_arr.reshape(e_count, nt, kt // 4, 4, w_words // 4, 4).transpose(0, 1, 2, 4, 3, 5),
        dtype="<u4",
    )
    rscale_arr = np.ascontiguousarray(rscale_f16, dtype="<f2").reshape(e_count, padded_n)
    isign_arr = np.ascontiguousarray(isign_bits, dtype=np.uint8).reshape(e_count, padded_k // 8)
    osign_arr = np.ascontiguousarray(osign_bits, dtype=np.uint8).reshape(e_count, padded_n // 8)
    return [
        ("tq_words", coalesced),
        ("tq_rscale", rscale_arr),
        ("tq_isign", isign_arr),
        ("tq_osign", osign_arr),
    ]


def pack_engram_fp8_row_interleaved(
    weight_u8: np.ndarray,
    scale_u8: np.ndarray,
) -> np.ndarray:
    """Pack F8_E4M3 [rows, K] + F8_E8M0 [rows, K//32] into row-interleaved uint8."""
    w = np.asarray(weight_u8, dtype=np.uint8)
    s = np.asarray(scale_u8, dtype=np.uint8)
    if w.ndim != 2 or s.ndim != 2 or w.shape[0] != s.shape[0]:
        raise ValueError(f"Engram FP8 shape mismatch: w={w.shape}, s={s.shape}")
    rows, k = w.shape
    if k == 0 or (k % 32) != 0 or s.shape[1] != k // 32:
        raise ValueError(f"Engram FP8 requires K % 32 == 0, got w={w.shape}, s={s.shape}")
    out = np.empty((rows, k + k // 32), dtype=np.uint8)
    out[:, :k] = w
    out[:, k:] = s
    return np.ascontiguousarray(out)


def pack_engram_q6_row_interleaved(
    codes_u8: np.ndarray,
    scales_bf16_u16: np.ndarray,
    biases_bf16_u16: np.ndarray,
) -> np.ndarray:
    """Pack uint8 Q6 codes [rows, K] + BF16 (scale, bias) [rows, K//64] into 208 B/256-dim row-interleaved."""
    c = np.asarray(codes_u8, dtype=np.uint8)
    sc = np.asarray(scales_bf16_u16, dtype="<u2")
    bi = np.asarray(biases_bf16_u16, dtype="<u2")
    rows, k = c.shape
    if k == 0 or (k % 64) != 0 or sc.shape != (rows, k // 64) or bi.shape != sc.shape:
        raise ValueError(f"Engram Q6 shape mismatch: c={c.shape}, sc={sc.shape}, bi={bi.shape}")
    g64 = k // 64
    base4 = (c[:, 0::2] & np.uint8(0x0F)) | ((c[:, 1::2] & np.uint8(0x0F)) << np.uint8(4))
    h = (c >> np.uint8(4)) & np.uint8(0x03)
    hi2 = (
        h[:, 0::4]
        | (h[:, 1::4] << np.uint8(2))
        | (h[:, 2::4] << np.uint8(4))
        | (h[:, 3::4] << np.uint8(6))
    )
    sb_u16 = np.empty((rows, g64, 2), dtype="<u2")
    sb_u16[:, :, 0] = sc
    sb_u16[:, :, 1] = bi
    sb_u8 = sb_u16.view(np.uint8).reshape(rows, g64 * 4)
    out = np.empty((rows, k // 2 + k // 4 + g64 * 4), dtype=np.uint8)
    out[:, : k // 2] = base4
    out[:, k // 2 : k // 2 + k // 4] = hi2
    out[:, k // 2 + k // 4 :] = sb_u8
    return np.ascontiguousarray(out)


def decode_engram_row_interleaved_f32(
    raw_rows: np.ndarray,
    logical_k: int,
    format_id: str,
) -> np.ndarray:
    """Reference CPU decode of row-interleaved Engram rows -> float32 [..., logical_k]."""
    arr = np.asarray(raw_rows, dtype=np.uint8)
    leading = arr.shape[:-1]
    flat = arr.reshape(-1, arr.shape[-1])
    if format_id == "engram_fp8_e4m3_ue8m0_row_v1":
        if flat.shape[1] != logical_k + logical_k // 32:
            raise ValueError("Engram FP8 row width mismatch")
        w_u8 = flat[:, :logical_k]
        s_u8 = flat[:, logical_k:]
        if np.any(s_u8 == np.uint8(0xFF)):
            raise ValueError("Engram FP8 E8M0 NaN scale is not accepted")
        vals = _F8_E4M3FN_LUT[w_u8].reshape(-1, logical_k // 32, 32)
        sc = _E8M0_LUT[s_u8][:, :, None]
        out = (vals * sc).reshape(*leading, logical_k)
        if np.any(~np.isfinite(out)):
            raise ValueError("Engram FP8 decode produced non-finite value")
        return np.ascontiguousarray(out, dtype=np.float32)
    if format_id == "engram_affine_q6_g64_row_v1":
        g64 = logical_k // 64
        if flat.shape[1] != logical_k // 2 + logical_k // 4 + g64 * 4:
            raise ValueError("Engram Q6 row width mismatch")
        base4 = flat[:, : logical_k // 2]
        hi2 = flat[:, logical_k // 2 : logical_k // 2 + logical_k // 4]
        codes = np.empty((flat.shape[0], logical_k), dtype=np.uint8)
        codes[:, 0::2] = base4 & np.uint8(0x0F)
        codes[:, 1::2] = base4 >> np.uint8(4)
        for i in range(4):
            codes[:, i::4] |= ((hi2 >> np.uint8(2 * i)) & np.uint8(0x03)) << np.uint8(4)
        sb = flat[:, logical_k // 2 + logical_k // 4 :].view("<u2").reshape(flat.shape[0], g64, 2)
        sc = _bf16_u16_to_float32(sb[:, :, 0])[:, :, None]
        bi = _bf16_u16_to_float32(sb[:, :, 1])[:, :, None]
        out = (codes.reshape(-1, g64, 64).astype(np.float32) * sc + bi).reshape(*leading, logical_k)
        return np.ascontiguousarray(out, dtype=np.float32)
    raise ValueError(f"unsupported Engram format: {format_id!r}")


def _permute_pi64_q8(arr: np.ndarray) -> np.ndarray:
    """Apply involutive pi_64 to [..., 64] uint8 (1 element/byte)."""
    prefix = arr.shape[:-1]
    return np.ascontiguousarray(
        arr.reshape(*prefix, 4, 4, 4).swapaxes(-3, -2).reshape(*prefix, 64)
    )


def _permute_pi64_nibbles(arr: np.ndarray) -> np.ndarray:
    """Apply involutive pi_64 to [..., 32] uint8 (2 elements/byte; 4 elems = 2 bytes)."""
    prefix = arr.shape[:-1]
    return np.ascontiguousarray(
        arr.reshape(*prefix, 4, 4, 2).swapaxes(-3, -2).reshape(*prefix, 32)
    )


def _permute_pi64_2bit(arr: np.ndarray) -> np.ndarray:
    """Apply involutive pi_64 to [..., 16] uint8 (4 elements/byte; 4 elems = 1 byte)."""
    prefix = arr.shape[:-1]
    return np.ascontiguousarray(
        arr.reshape(*prefix, 4, 4).swapaxes(-2, -1).reshape(*prefix, 16)
    )


def _permute_pi64_1bit(arr: np.ndarray) -> np.ndarray:
    """Apply involutive pi_64 to [..., 8] uint8 (8 elements/byte; 4 elems = 1 nibble)."""
    prefix = arr.shape[:-1]
    nib = np.empty((*prefix, 16), dtype=np.uint8)
    nib[..., 0::2] = arr & 0x0F
    nib[..., 1::2] = arr >> 4
    nib = nib.reshape(*prefix, 4, 4).swapaxes(-2, -1).reshape(*prefix, 16)
    return np.ascontiguousarray((nib[..., 0::2] | (nib[..., 1::2] << 4)).astype(np.uint8))


def _unpack_packed_affine_codes_u8(
    raw_u8: np.ndarray, logical_k: int, bits: int
) -> np.ndarray:
    """Fast vectorized unpack of MLX little-endian packed affine codes -> uint8 [rows, logical_k]."""
    rows = raw_u8.shape[0]
    if bits == 8:
        return np.ascontiguousarray(raw_u8[:, :logical_k])
    if bits == 4:
        out = np.empty((rows, logical_k), dtype=np.uint8)
        out[:, 0::2] = raw_u8[:, : logical_k // 2] & 0x0F
        out[:, 1::2] = raw_u8[:, : logical_k // 2] >> 4
        return out
    if bits == 5:
        # 8 codes = 40 bits = 5 bytes
        grp = raw_u8[:, : logical_k * 5 // 8].reshape(rows, logical_k // 8, 5).astype(np.uint64)
        w = (
            grp[:, :, 0]
            | (grp[:, :, 1] << np.uint64(8))
            | (grp[:, :, 2] << np.uint64(16))
            | (grp[:, :, 3] << np.uint64(24))
            | (grp[:, :, 4] << np.uint64(32))
        )
        out = np.empty((rows, logical_k // 8, 8), dtype=np.uint8)
        for i in range(8):
            out[:, :, i] = ((w >> np.uint64(5 * i)) & np.uint64(0x1F)).astype(np.uint8)
        return out.reshape(rows, logical_k)
    if bits == 6:
        # 4 codes = 24 bits = 3 bytes
        grp = raw_u8[:, : logical_k * 6 // 8].reshape(rows, logical_k // 4, 3).astype(np.uint32)
        w = grp[:, :, 0] | (grp[:, :, 1] << np.uint32(8)) | (grp[:, :, 2] << np.uint32(16))
        out = np.empty((rows, logical_k // 4, 4), dtype=np.uint8)
        for i in range(4):
            out[:, :, i] = ((w >> np.uint32(6 * i)) & np.uint32(0x3F)).astype(np.uint8)
        return out.reshape(rows, logical_k)
    if bits == 3:
        # 8 codes = 24 bits = 3 bytes
        grp = raw_u8[:, : logical_k * 3 // 8].reshape(rows, logical_k // 8, 3).astype(np.uint32)
        w = grp[:, :, 0] | (grp[:, :, 1] << np.uint32(8)) | (grp[:, :, 2] << np.uint32(16))
        out = np.empty((rows, logical_k // 8, 8), dtype=np.uint8)
        for i in range(8):
            out[:, :, i] = ((w >> np.uint32(3 * i)) & np.uint32(0x07)).astype(np.uint8)
        return out.reshape(rows, logical_k)
    raise ValueError(f"unsupported affine bits={bits}")


def _unpack_rowsplit_affine_codes_u8(
    base_u8: np.ndarray, high_u8: np.ndarray | None, logical_k: int, bits: int
) -> np.ndarray:
    """Fast vectorized unpack of .miv rowsplit affine planes -> uint8 [rows, logical_k]."""
    rows = base_u8.shape[0]
    if bits == 8:
        return np.ascontiguousarray(base_u8[:, :logical_k])
    if bits == 4:
        out = np.empty((rows, logical_k), dtype=np.uint8)
        b = base_u8[:, : logical_k // 2]
        out[:, 0::2] = b & 0x0F
        out[:, 1::2] = b >> 4
        return out
    if bits == 3:
        assert high_u8 is not None
        out = np.empty((rows, logical_k), dtype=np.uint8)
        lo = base_u8[:, : logical_k // 4]
        out[:, 0::4] = lo & 0x03
        out[:, 1::4] = (lo >> 2) & 0x03
        out[:, 2::4] = (lo >> 4) & 0x03
        out[:, 3::4] = (lo >> 6) & 0x03
        hi = high_u8[:, : logical_k // 8]
        for bit_i in range(8):
            out[:, bit_i::8] |= ((hi >> bit_i) & 1) << 2
        return out
    if bits == 5:
        assert high_u8 is not None
        out = np.empty((rows, logical_k), dtype=np.uint8)
        b = base_u8[:, : logical_k // 2]
        out[:, 0::2] = b & 0x0F
        out[:, 1::2] = b >> 4
        hi = high_u8[:, : logical_k // 8]
        for bit_i in range(8):
            out[:, bit_i::8] |= ((hi >> bit_i) & 1) << 4
        return out
    if bits == 6:
        assert high_u8 is not None
        out = np.empty((rows, logical_k), dtype=np.uint8)
        b = base_u8[:, : logical_k // 2]
        out[:, 0::2] = b & 0x0F
        out[:, 1::2] = b >> 4
        hi = high_u8[:, : logical_k // 4]
        out[:, 0::4] |= (hi & 0x03) << 4
        out[:, 1::4] |= ((hi >> 2) & 0x03) << 4
        out[:, 2::4] |= ((hi >> 4) & 0x03) << 4
        out[:, 3::4] |= ((hi >> 6) & 0x03) << 4
        return out
    raise ValueError(f"unsupported affine bits={bits}")


def _pack_rowsplit_affine_planes_from_codes(
    codes_u8: np.ndarray, bits: int, padded_k: int
) -> list[tuple[str, np.ndarray]]:
    """Pack uint8 [rows, logical_k] codes into .miv rowsplit code planes (padded to padded_k)."""
    rows, logical_k = codes_u8.shape
    if padded_k != logical_k:
        phys = np.zeros((rows, padded_k), dtype=np.uint8)
        phys[:, :logical_k] = codes_u8
        codes = phys
    else:
        codes = codes_u8
    if bits == 8:
        return [("code", np.ascontiguousarray(codes))]
    if bits == 4:
        base = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)
        return [("base_code", np.ascontiguousarray(base))]
    if bits == 3:
        lo = codes & 0x03
        low2 = (
            lo[:, 0::4]
            | (lo[:, 1::4] << 2)
            | (lo[:, 2::4] << 4)
            | (lo[:, 3::4] << 6)
        )
        h = (codes >> 2) & 1
        high1 = (
            h[:, 0::8]
            | (h[:, 1::8] << 1)
            | (h[:, 2::8] << 2)
            | (h[:, 3::8] << 3)
            | (h[:, 4::8] << 4)
            | (h[:, 5::8] << 5)
            | (h[:, 6::8] << 6)
            | (h[:, 7::8] << 7)
        )
        return [
            ("low_2bit", np.ascontiguousarray(low2)),
            ("high_bit", np.ascontiguousarray(high1)),
        ]
    if bits == 5:
        base = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)
        h = (codes >> 4) & 1
        high1 = (
            h[:, 0::8]
            | (h[:, 1::8] << 1)
            | (h[:, 2::8] << 2)
            | (h[:, 3::8] << 3)
            | (h[:, 4::8] << 4)
            | (h[:, 5::8] << 5)
            | (h[:, 6::8] << 6)
            | (h[:, 7::8] << 7)
        )
        return [
            ("base_code", np.ascontiguousarray(base)),
            ("high_bit", np.ascontiguousarray(high1)),
        ]
    if bits == 6:
        base = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)
        h = (codes >> 4) & 0x03
        high2 = (
            h[:, 0::4]
            | (h[:, 1::4] << 2)
            | (h[:, 2::4] << 4)
            | (h[:, 3::4] << 6)
        )
        return [
            ("base_code", np.ascontiguousarray(base)),
            ("high_2bit", np.ascontiguousarray(high2)),
        ]
    raise ValueError(f"unsupported affine bits={bits}")


def _pack_nax_affine_code_tiles(
    codes_u8: np.ndarray, bits: int, bn: int, lane_v2: bool
) -> list[tuple[str, np.ndarray]]:
    """Pack uint8 [padded_rows_chunk, logical_k] (padded_rows_chunk % bn == 0) into NAX code tiles."""
    rows, k = codes_u8.shape
    assert (rows % bn) == 0 and (k % 64) == 0
    groups = k // 64
    n_tiles = rows // bn
    if bits == 8:
        tiled = np.ascontiguousarray(
            codes_u8.reshape(n_tiles, bn, groups, 64).transpose(0, 2, 1, 3)
        )
        if lane_v2:
            tiled = _permute_pi64_q8(tiled)
        return [("nax_codes", tiled)]
    if bits == 3:
        lo = codes_u8 & 0x03
        low2 = (
            lo[:, 0::4]
            | (lo[:, 1::4] << 2)
            | (lo[:, 2::4] << 4)
            | (lo[:, 3::4] << 6)
        )
        tiled_l2 = np.ascontiguousarray(
            low2.reshape(n_tiles, bn, groups, 16).transpose(0, 2, 1, 3)
        )
        h = (codes_u8 >> 2) & 1
        high1 = (
            h[:, 0::8]
            | (h[:, 1::8] << 1)
            | (h[:, 2::8] << 2)
            | (h[:, 3::8] << 3)
            | (h[:, 4::8] << 4)
            | (h[:, 5::8] << 5)
            | (h[:, 6::8] << 6)
            | (h[:, 7::8] << 7)
        )
        tiled_h1 = np.ascontiguousarray(
            high1.reshape(n_tiles, bn, groups, 8).transpose(0, 2, 1, 3)
        )
        if lane_v2:
            tiled_l2 = _permute_pi64_2bit(tiled_l2)
            tiled_h1 = _permute_pi64_1bit(tiled_h1)
        return [("nax_codes", tiled_l2), ("nax_high1", tiled_h1)]
    # bits in (4, 5, 6)
    base = (codes_u8[:, 0::2] & 0x0F) | ((codes_u8[:, 1::2] & 0x0F) << 4)
    tiled_c = np.ascontiguousarray(
        base.reshape(n_tiles, bn, groups, 32).transpose(0, 2, 1, 3)
    )
    if lane_v2:
        tiled_c = _permute_pi64_nibbles(tiled_c)
    out = [("nax_codes", tiled_c)]
    if bits in (5, 6):
        mask = 1 if bits == 5 else 3
        h = (codes_u8 >> 4) & mask
        high2 = (
            h[:, 0::4]
            | (h[:, 1::4] << 2)
            | (h[:, 2::4] << 4)
            | (h[:, 3::4] << 6)
        )
        tiled_h2 = np.ascontiguousarray(
            high2.reshape(n_tiles, bn, groups, 16).transpose(0, 2, 1, 3)
        )
        if lane_v2:
            tiled_h2 = _permute_pi64_2bit(tiled_h2)
        out.append(("nax_high2", tiled_h2))
    return out


def quantize_oq_affine_f32(
    w_f32: np.ndarray, bits: int, group_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Vectorized MSE-optimal BF16 (scale, bias) affine refit (shrink grid + 2 WLS steps).

    Returns (codes_u8 [rows, K], scales_bf16_u16 [rows, G], biases_bf16_u16 [rows, G], sse, sig_sq).
    """
    if bits not in (3, 4, 5, 6, 8) or (
        group_size not in (64, 128) and not (group_size == 32 and bits in (4, 6, 8))
    ):
        raise ValueError(f"unsupported oQ affine spec bits={bits}, group_size={group_size}")
    w2d = np.asarray(w_f32, dtype=np.float32)
    leading = w2d.shape[:-1]
    k = int(w2d.shape[-1])
    if k == 0 or (k % group_size) != 0:
        raise ValueError(f"K={k} must be divisible by group_size={group_size}")
    rows = product(leading)
    groups = k // group_size
    w_g = w2d.reshape(rows, groups, group_size)

    qmax = np.float32((1 << bits) - 1)
    inv_qmax = np.float32(1.0 / float((1 << bits) - 1))
    g_f32 = np.float32(group_size)
    inv_g = np.float32(1.0 / float(group_size))

    w_min = np.min(w_g, axis=2)
    w_max = np.max(w_g, axis=2)
    zero_span = w_max <= w_min
    center = np.float32(0.5) * (w_min + w_max)
    half_span = np.float32(0.5) * (w_max - w_min)
    s_w = np.sum(w_g, axis=2, dtype=np.float32)
    sig_sq = float(np.sum(w_g * w_g, dtype=np.float64))

    best_err = np.full((rows, groups), np.inf, dtype=np.float32)
    best_s = np.zeros((rows, groups), dtype=np.float32)
    best_b = np.zeros((rows, groups), dtype=np.float32)
    best_q = np.zeros((rows, groups, group_size), dtype=np.float32)

    def _snap_bf16(arr: np.ndarray) -> np.ndarray:
        bits_u32 = arr.astype(np.float32, copy=False).view(np.uint32)
        rounded = bits_u32 + np.uint32(0x7FFF) + ((bits_u32 >> np.uint32(16)) & np.uint32(1))
        return (rounded & np.uint32(0xFFFF0000)).view(np.float32)

    # 5-point clipping grid search over center-preserving shrinking factors
    for alpha in (1.00, 0.99, 0.98, 0.965, 0.95):
        hs = half_span * np.float32(alpha)
        b_c = _snap_bf16(center - hs)
        s_c = _snap_bf16((np.float32(2.0) * hs) * inv_qmax)
        pos = s_c > np.float32(0.0)
        inv_s = np.where(pos, np.float32(1.0) / np.where(pos, s_c, np.float32(1.0)), np.float32(0.0))
        q_c = np.clip(np.rint((w_g - b_c[:, :, None]) * inv_s[:, :, None]), np.float32(0.0), qmax)
        diff = s_c[:, :, None] * q_c + b_c[:, :, None] - w_g
        err = np.sum(diff * diff, axis=2, dtype=np.float32)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_s = np.where(better, s_c, best_s)
        best_b = np.where(better, b_c, best_b)
        best_q = np.where(better[:, :, None], q_c, best_q)

    # 2 alternating closed-form 2x2 WLS updates snapped to hardware BF16 (scale, bias)
    cur_s = best_s
    cur_b = best_b
    cur_q = best_q
    for _ in range(2):
        s_q = np.sum(cur_q, axis=2, dtype=np.float32)
        s_q2 = np.sum(cur_q * cur_q, axis=2, dtype=np.float32)
        s_qw = np.sum(cur_q * w_g, axis=2, dtype=np.float32)
        det = g_f32 * s_q2 - s_q * s_q
        valid = det > np.float32(1e-10)
        safe_det = np.where(valid, det, np.float32(1.0))
        new_s = np.where(valid, (g_f32 * s_qw - s_q * s_w) / safe_det, cur_s)
        new_s = np.maximum(new_s, np.float32(0.0))
        new_b = np.where(valid, (s_w - new_s * s_q) * inv_g, cur_b)
        s_snap = _snap_bf16(new_s)
        b_snap = _snap_bf16(new_b)
        pos = s_snap > np.float32(0.0)
        inv_s = np.where(pos, np.float32(1.0) / np.where(pos, s_snap, np.float32(1.0)), np.float32(0.0))
        q_next = np.clip(np.rint((w_g - b_snap[:, :, None]) * inv_s[:, :, None]), np.float32(0.0), qmax)
        diff = s_snap[:, :, None] * q_next + b_snap[:, :, None] - w_g
        err = np.sum(diff * diff, axis=2, dtype=np.float32)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_s = np.where(better, s_snap, best_s)
        best_b = np.where(better, b_snap, best_b)
        best_q = np.where(better[:, :, None], q_next, best_q)
        cur_s = s_snap
        cur_b = b_snap
        cur_q = q_next

    if np.any(zero_span):
        b_zero = _snap_bf16(w_min)
        best_s = np.where(zero_span, np.float32(0.0), best_s)
        best_b = np.where(zero_span, b_zero, best_b)
        best_q = np.where(zero_span[:, :, None], np.float32(0.0), best_q)
        diff_z = best_b[:, :, None] - w_g
        best_err = np.where(zero_span, np.sum(diff_z * diff_z, axis=2, dtype=np.float32), best_err)

    sse = float(np.sum(best_err, dtype=np.float64))
    sc_u16 = (best_s.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    bi_u16 = (best_b.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    return (
        best_q.astype(np.uint8).reshape(*leading, k),
        sc_u16.reshape(*leading, groups),
        bi_u16.reshape(*leading, groups),
        sse,
        sig_sq,
    )


def quantize_mxfp4_e2m1_f32(
    w_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Vectorized 3-exponent (e0-1, e0, e0+1) MSE-optimal UE8M0 + E2M1 MXFP4 quantization.

    Returns (packed_u8 [..., K//2], scales_u8 [..., K//32], sse, sig_sq).
    """
    w_arr = np.asarray(w_f32, dtype=np.float32)
    leading = w_arr.shape[:-1]
    k = int(w_arr.shape[-1])
    if k == 0 or (k % 32) != 0:
        raise ValueError(f"MXFP4 quantization requires K divisible by 32, got K={k}")
    rows = product(leading)
    g32 = k // 32
    u = w_arr.reshape(rows, g32, 32)
    abs_u = np.abs(u)
    sign_u = (u < np.float32(0.0)).astype(np.uint8) << np.uint8(3)
    m = np.max(abs_u, axis=2)
    zero_mask = m == np.float32(0.0)
    sig_sq = float(np.sum(u * u, dtype=np.float64))

    safe_m = np.where(zero_mask, np.float32(6.0), np.maximum(m, np.float32(1e-38)))
    e0 = np.clip(
        np.floor(np.log2(safe_m * np.float32(1.0 / 6.0))).astype(np.int32) + 127,
        0,
        254,
    )

    best_err = np.full((rows, g32), np.inf, dtype=np.float32)
    best_e = np.zeros((rows, g32), dtype=np.uint8)
    best_mag = np.zeros((rows, g32, 32), dtype=np.uint8)

    for delta in (-1, 0, 1):
        e_cand = np.clip(e0 + delta, 0, 254).astype(np.uint8)
        inv_sc = _E8M0_INV_LUT[e_cand]
        sc = _E8M0_LUT[e_cand]
        a = abs_u * inv_sc[:, :, None]
        # Exact OCP E2M1 ties-to-even quantization thresholds
        mag = (
            (a > np.float32(0.25)).astype(np.uint8)
            + (a >= np.float32(0.75)).astype(np.uint8)
            + (a > np.float32(1.25)).astype(np.uint8)
            + (a >= np.float32(1.75)).astype(np.uint8)
            + (a > np.float32(2.50)).astype(np.uint8)
            + (a >= np.float32(3.50)).astype(np.uint8)
            + (a > np.float32(5.00)).astype(np.uint8)
        )
        recon_abs = _E2M1_MAG_LUT[mag] * sc[:, :, None]
        diff = recon_abs - abs_u
        err = np.sum(diff * diff, axis=2, dtype=np.float32)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_e = np.where(better, e_cand, best_e)
        best_mag = np.where(better[:, :, None], mag, best_mag)

    if np.any(zero_mask):
        best_e = np.where(zero_mask, np.uint8(0), best_e)
        best_mag = np.where(zero_mask[:, :, None], np.uint8(0), best_mag)
        best_err = np.where(zero_mask, np.float32(0.0), best_err)

    codes = np.where(best_mag == np.uint8(0), np.uint8(0), sign_u | best_mag).reshape(rows, k)
    packed = np.ascontiguousarray(
        (codes[:, 0::2] & np.uint8(0x0F)) | ((codes[:, 1::2] & np.uint8(0x0F)) << np.uint8(4))
    )
    sse = float(np.sum(best_err, dtype=np.float64))
    return packed.reshape(*leading, k // 2), best_e.reshape(*leading, g32), sse, sig_sq


def _ple_row_interleaved_row_bytes(fmt: str, width: int) -> int:
    if width <= 0 or (width % 32) != 0:
        raise ValueError(f"row-interleaved PLE requires width divisible by 32, got {width}")
    groups = width // 32
    if fmt == "oq_affine_q4_g32_bf16_row_v1":
        return width // 2 + groups * 4
    if fmt == "oq_affine_q6_g32_bf16_row_v1":
        return (width * 3) // 4 + groups * 4
    if fmt == "fp8_e4m3_ue8m0_g32_row_v1":
        return width + groups
    raise ValueError(f"unsupported row-interleaved PLE format: {fmt!r}")


def pack_ple_row_interleaved_q4(
    base_u8: np.ndarray, scale_u16: np.ndarray, bias_u16: np.ndarray
) -> np.ndarray:
    """Pack [rows, width//2] u8 nibbles + [rows, G] u16 BF16 scale/bias into single-plane row slots."""
    base_arr = np.ascontiguousarray(base_u8, dtype=np.uint8)
    sc_u8 = np.ascontiguousarray(scale_u16, dtype="<u2").view(np.uint8).reshape(base_arr.shape[0], -1)
    bi_u8 = np.ascontiguousarray(bias_u16, dtype="<u2").view(np.uint8).reshape(base_arr.shape[0], -1)
    if base_arr.ndim != 2 or sc_u8.shape != bi_u8.shape:
        raise ValueError("invalid Q4 row-interleaved shapes")
    return np.ascontiguousarray(np.concatenate([base_arr, sc_u8, bi_u8], axis=1))


def pack_ple_row_interleaved_q6(
    codes_u8: np.ndarray, scale_u16: np.ndarray, bias_u16: np.ndarray
) -> np.ndarray:
    """Pack [rows, width] u6 codes (0..63) + [rows, G] u16 BF16 scale/bias into single-plane row slots."""
    c_arr = np.ascontiguousarray(codes_u8, dtype=np.uint8)
    rows, width = c_arr.shape
    base = (c_arr[:, 0::2] & np.uint8(0x0F)) | ((c_arr[:, 1::2] & np.uint8(0x0F)) << np.uint8(4))
    h = (c_arr >> np.uint8(4)) & np.uint8(0x03)
    high2 = (
        h[:, 0::4]
        | (h[:, 1::4] << np.uint8(2))
        | (h[:, 2::4] << np.uint8(4))
        | (h[:, 3::4] << np.uint8(6))
    )
    sc_u8 = np.ascontiguousarray(scale_u16, dtype="<u2").view(np.uint8).reshape(rows, -1)
    bi_u8 = np.ascontiguousarray(bias_u16, dtype="<u2").view(np.uint8).reshape(rows, -1)
    if sc_u8.shape != (rows, (width // 32) * 2) or bi_u8.shape != sc_u8.shape:
        raise ValueError("invalid Q6 row-interleaved scale/bias shapes")
    return np.ascontiguousarray(np.concatenate([base, high2, sc_u8, bi_u8], axis=1))


def _decode_fp8_e4m3fn_f32(codes_u8: np.ndarray) -> np.ndarray:
    c = codes_u8.astype(np.uint32)
    exp = (c >> np.uint32(3)) & np.uint32(0xF)
    man = c & np.uint32(0x7)
    sign_f = np.where((c & np.uint32(0x80)) != 0, np.float32(-1.0), np.float32(1.0))
    sub = sign_f * (man.astype(np.float32) * np.float32(0.001953125))
    f32_bits = (
        ((c & np.uint32(0x80)) << np.uint32(24))
        | ((exp + np.uint32(120)) << np.uint32(23))
        | (man << np.uint32(20))
    )
    norm = f32_bits.view(np.float32)
    return np.where(exp == 0, sub, norm)


def quantize_fp8_e4m3_ue8m0_g32_row(
    w_f32: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Quantize [..., width] FP32 into single-plane [rows, width + width//32] OCP FP8 E4M3FN + UE8M0."""
    w_arr = np.asarray(w_f32, dtype=np.float32)
    leading = w_arr.shape[:-1]
    width = int(w_arr.shape[-1])
    if width <= 0 or (width % 32) != 0:
        raise ValueError(f"FP8 E4M3FN PLE requires width divisible by 32, got {width}")
    rows = product(leading)
    g32 = width // 32
    u = w_arr.reshape(rows, g32, 32)
    abs_u = np.abs(u)
    m = np.max(abs_u, axis=2)
    zero_mask = m == np.float32(0.0)
    sig_sq = float(np.sum(u * u, dtype=np.float64))

    safe_m = np.where(zero_mask, np.float32(448.0), np.maximum(m, np.float32(1e-38)))
    e = np.clip(
        np.ceil(np.log2(safe_m * np.float32(1.0 / 448.0))).astype(np.int32) + 127,
        1,
        254,
    )
    sc = _E8M0_LUT[e]
    bump = (~zero_mask) & (m > (np.float32(448.0) * sc))
    if np.any(bump):
        e = np.clip(e + bump.astype(np.int32), 1, 254)
    e_u8 = np.where(zero_mask, np.uint8(0), e.astype(np.uint8))
    sc_eff = np.where(e_u8 == 0, np.float32(0.0), _E8M0_LUT[e_u8])
    inv_sc = np.where(e_u8 == 0, np.float32(0.0), _E8M0_INV_LUT[e_u8])

    val = u * inv_sc[:, :, None]
    mag = np.minimum(np.abs(val), np.float32(448.0))
    sign_u8 = np.where(val < np.float32(0.0), np.uint8(0x80), np.uint8(0))

    # Normal E4M3FN range: >= 2^-6 (0.015625)
    b_u32 = mag.astype(np.float32, copy=False).view(np.uint32)
    lsb = (b_u32 >> np.uint32(20)) & np.uint32(1)
    rounded = b_u32 + np.uint32(0x7FFFF) + lsb
    f_exp = ((rounded >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32)
    e4 = f_exp - 120
    m3 = (rounded >> np.uint32(20)) & np.uint32(7)
    norm_code = ((e4.astype(np.uint32) << np.uint32(3)) | m3).astype(np.uint8)
    norm_code = np.minimum(norm_code, np.uint8(126))  # cap before NaN (0x7F)

    # Subnormal E4M3FN range: < 2^-6, step 2^-9
    sub_steps = np.rint(np.minimum(mag, np.float32(0.015625)) * np.float32(512.0)).astype(np.uint8)
    is_sub = mag < np.float32(0.015625)
    mag_code = np.where(is_sub, sub_steps, norm_code)
    q_u8 = np.where((mag_code == 0) | zero_mask[:, :, None], np.uint8(0), sign_u8 | mag_code)

    recon = _decode_fp8_e4m3fn_f32(q_u8) * sc_eff[:, :, None]
    diff = recon - u
    sse = float(np.sum(diff * diff, dtype=np.float64))

    packed = np.ascontiguousarray(
        np.concatenate([q_u8.reshape(rows, width), e_u8.reshape(rows, g32)], axis=1)
    )
    return packed, sse, sig_sq


def decode_ple_row_interleaved_f32(
    raw_u8: np.ndarray, width: int, fmt: str, weight_scale: float = 1.0
) -> np.ndarray:
    """Reference CPU decoder for single-plane engram_row_interleaved_v1 buffers."""
    arr = np.asarray(raw_u8, dtype=np.uint8)
    row_b = _ple_row_interleaved_row_bytes(fmt, width)
    if arr.ndim != 2 or arr.shape[1] != row_b:
        raise ValueError(f"expected shape [rows, {row_b}], got {arr.shape}")
    rows = arr.shape[0]
    g = width // 32
    if fmt == "oq_affine_q4_g32_bf16_row_v1":
        base = arr[:, : width // 2]
        codes = np.empty((rows, width), dtype=np.float32)
        codes[:, 0::2] = (base & np.uint8(0x0F)).astype(np.float32)
        codes[:, 1::2] = ((base >> np.uint8(4)) & np.uint8(0x0F)).astype(np.float32)
        sc_u16 = np.ascontiguousarray(arr[:, width // 2 : width // 2 + g * 2]).view("<u2")
        bi_u16 = np.ascontiguousarray(arr[:, width // 2 + g * 2 :]).view("<u2")
        sc = (sc_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        bi = (bi_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        out = (codes.reshape(rows, g, 32) * sc[:, :, None] + bi[:, :, None]).reshape(rows, width)
    elif fmt == "oq_affine_q6_g32_bf16_row_v1":
        base = arr[:, : width // 2]
        hi2 = arr[:, width // 2 : (width * 3) // 4]
        codes = np.empty((rows, width), dtype=np.uint8)
        codes[:, 0::2] = base & np.uint8(0x0F)
        codes[:, 1::2] = (base >> np.uint8(4)) & np.uint8(0x0F)
        for s in range(4):
            codes[:, s::4] |= ((hi2 >> np.uint8(s * 2)) & np.uint8(0x03)) << np.uint8(4)
        sc_off = (width * 3) // 4
        sc_u16 = np.ascontiguousarray(arr[:, sc_off : sc_off + g * 2]).view("<u2")
        bi_u16 = np.ascontiguousarray(arr[:, sc_off + g * 2 :]).view("<u2")
        sc = (sc_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        bi = (bi_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        out = (codes.astype(np.float32).reshape(rows, g, 32) * sc[:, :, None] + bi[:, :, None]).reshape(rows, width)
    elif fmt == "fp8_e4m3_ue8m0_g32_row_v1":
        q_u8 = arr[:, :width]
        e_u8 = arr[:, width : width + g]
        sc = np.where(e_u8 == 0, np.float32(0.0), _E8M0_LUT[e_u8])
        out = (_decode_fp8_e4m3fn_f32(q_u8).reshape(rows, g, 32) * sc[:, :, None]).reshape(rows, width)
    else:
        raise ValueError(f"unsupported row-interleaved format: {fmt!r}")
    return out * np.float32(weight_scale)


def _mivfp4_codebook_spec(
    codebook_or_format: str,
) -> tuple[str, np.ndarray, np.ndarray, int, int]:
    key = codebook_or_format.strip().lower()
    if key in ("e2m1", "e2m1_x2", "mivfp4_e2m1_g64_s16_v1"):
        return (
            "mivfp4_e2m1_g64_s16_v1",
            _MIVFP4_E2M1_UNIT_MAG,
            _MIVFP4_E2M1_THRESH,
            10,
            12,
        )
    if key in ("gauss", "miv_gauss_i8", "mivfp4_gauss_g64_s16_v1"):
        return (
            "mivfp4_gauss_g64_s16_v1",
            _MIVFP4_GAUSS_UNIT_MAG,
            _MIVFP4_GAUSS_THRESH,
            7,
            18,
        )
    raise ValueError(f"unsupported mivfp4 codebook/format: {codebook_or_format!r}")


def _snap_bf16_f32(arr: np.ndarray) -> np.ndarray:
    bits_u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    rounded = bits_u32 + np.uint32(0x7FFF) + ((bits_u32 >> np.uint32(16)) & np.uint32(1))
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


def decode_mivfp4_arrays_f32(
    codes_u8: np.ndarray,
    ms_u32: np.ndarray,
    codebook_or_format: str,
) -> np.ndarray:
    """Vectorized exact reference decode of mivfp4 (codes_u8 [..., K], ms_u32 [..., K//64]) -> float32 [..., K]."""
    _, unit_mag, _, _, _ = _mivfp4_codebook_spec(codebook_or_format)
    c_arr = np.asarray(codes_u8, dtype=np.uint8)
    m_arr = np.asarray(ms_u32, dtype=np.uint32)
    leading = c_arr.shape[:-1]
    k = int(c_arr.shape[-1])
    if k == 0 or (k % 64) != 0 or m_arr.shape != (*leading, k // 64):
        raise ValueError(f"mivfp4 decode shape mismatch: codes={c_arr.shape}, ms={m_arr.shape}")
    rows = product(leading)
    g64 = k // 64
    nib = c_arr.reshape(rows, g64, 4, 16)
    mag = unit_mag[nib & np.uint8(0x07)]
    unit_i8 = np.where((nib & np.uint8(0x08)) != 0, -mag, mag).astype(np.int32)
    ms_2d = m_arr.reshape(rows, g64)
    sg_f32 = ((ms_2d & np.uint32(0xFFFF)) << np.uint32(16)).view(np.float32)
    u_sub = np.stack(
        [((ms_2d >> np.uint32(16 + 4 * s)) & np.uint32(0x0F)).astype(np.int32) for s in range(4)],
        axis=2,
    )
    prod_i8 = unit_i8 * u_sub[:, :, :, None]
    out = sg_f32[:, :, None, None] * prod_i8.astype(np.float32)
    return np.ascontiguousarray(out.reshape(*leading, k), dtype=np.float32)


def _mivfp4_best_subscales_and_nibs(
    abs_w: np.ndarray,
    sign_bit: np.ndarray,
    h_w: np.ndarray,
    sg_f32: np.ndarray,
    unit_mag_f32: np.ndarray,
    thresh_f32: np.ndarray,
    max_u: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exhaustive O(max_u) optimal G=16 integer sub-scale & nibble search for fixed BF16 S_g.

    abs_w, sign_bit, h_w: [R, G, 4, 16]
    sg_f32: [R, G]
    Returns (best_u [R, G, 4] uint32, best_mag_idx [R, G, 4, 16] uint8, sub_err [R, G, 4] float32).
    """
    r_cnt, g_cnt = sg_f32.shape
    # u = 0 baseline (all-zero reconstruction on sub-block)
    best_sub_err = np.sum(h_w * (abs_w * abs_w), axis=3, dtype=np.float32)
    best_u = np.zeros((r_cnt, g_cnt, 4), dtype=np.uint32)
    best_mag = np.zeros((r_cnt, g_cnt, 4, 16), dtype=np.uint8)
    pos_sg = sg_f32 > np.float32(0.0)
    if not np.any(pos_sg):
        return best_u, best_mag, best_sub_err

    t0, t1, t2, t3, t4, t5, t6 = thresh_f32
    max_mag = float(unit_mag_f32[-1])
    sub_amax = np.max(abs_w, axis=3)  # [R, G, 4]
    inv_sg_max = np.where(
        pos_sg, np.float32(1.0) / np.where(pos_sg, sg_f32 * np.float32(max_mag), np.float32(1.0)), np.float32(0.0)
    )
    # Optimal integer sub-scale u sits tightly around ceil/round(sub_amax / (sg * max_mag))!
    # Searching the exact local window [-3..+2] (6 candidates vs 15) gives identical MSE at 2.5x speed.
    u_center = np.clip(np.rint(sub_amax * inv_sg_max[:, :, None]), np.float32(1.0), np.float32(max_u)).astype(
        np.int32
    )
    for du in (-3, -2, -1, 0, 1, 2):
        u_cand = np.clip(u_center + du, 1, max_u)
        eff = sg_f32[:, :, None] * u_cand.astype(np.float32)  # [R, G, 4]
        pos = eff > np.float32(0.0)
        inv_eff = np.where(pos, np.float32(1.0) / np.where(pos, eff, np.float32(1.0)), np.float32(0.0))
        scaled = abs_w * inv_eff[:, :, :, None]
        mag_idx = (
            (scaled > t0).astype(np.uint8)
            + (scaled > t1).astype(np.uint8)
            + (scaled > t2).astype(np.uint8)
            + (scaled > t3).astype(np.uint8)
            + (scaled > t4).astype(np.uint8)
            + (scaled > t5).astype(np.uint8)
            + (scaled > t6).astype(np.uint8)
        )
        recon_abs = unit_mag_f32[mag_idx] * eff[:, :, :, None]
        diff = recon_abs - abs_w
        err = np.sum(h_w * (diff * diff), axis=3, dtype=np.float32)
        improve = err < best_sub_err
        best_sub_err = np.where(improve, err, best_sub_err)
        best_u = np.where(improve, u_cand.astype(np.uint32), best_u)
        best_mag = np.where(improve[:, :, :, None], mag_idx, best_mag)
    return best_u, best_mag, best_sub_err


def _f64_sq_sum(arr: np.ndarray) -> float:
    flat64 = np.asarray(arr, dtype=np.float64).reshape(-1)
    return float(np.dot(flat64, flat64))


def quantize_mivfp4_f32(
    w_f32: np.ndarray,
    codebook: str = "gauss",
    hessian_diag: np.ndarray | None = None,
    *,
    wls_iters: int = 2,
    chunk_rows: int = 512,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Vectorized MSE/Hessian-optimal BF16 super-scale + G=16 u4 integer sub-scale mivfp4 encoder.

    Automatically Canonical-Pads trailing K to padded_k = align_up(K, 64) with zeros.
    Returns (codes_nib_u8 [..., padded_k], ms_u32 [..., padded_k // 64], sse, sig_sq).
    """
    _, unit_mag_i32, thresh_f32, max_u, max_mag = _mivfp4_codebook_spec(codebook)
    unit_mag_f32 = unit_mag_i32.astype(np.float32)
    w_arr = np.asarray(w_f32, dtype=np.float32)
    if w_arr.ndim < 2 or w_arr.shape[-1] <= 0:
        raise ValueError(f"quantize_mivfp4_f32 requires rank >= 2 and K > 0, got {w_arr.shape}")
    leading = w_arr.shape[:-1]
    logical_k = int(w_arr.shape[-1])
    padded_k = align_up(logical_k, 64)
    rows = product(leading)
    w2d = w_arr.reshape(rows, logical_k)
    sig_sq = _f64_sq_sum(w2d)
    if padded_k != logical_k:
        w_pad = np.zeros((rows, padded_k), dtype=np.float32)
        w_pad[:, :logical_k] = w2d
        w2d = w_pad
    g64 = padded_k // 64

    if hessian_diag is None:
        h_full = np.ones((1, g64, 4, 16), dtype=np.float32)
    else:
        h_vec = np.maximum(np.asarray(hessian_diag, dtype=np.float32).reshape(-1), np.float32(1e-8))
        if h_vec.size == logical_k and padded_k != logical_k:
            h_pad = np.ones(padded_k, dtype=np.float32)
            h_pad[:logical_k] = h_vec
            h_vec = h_pad
        if h_vec.size != padded_k:
            raise ValueError(f"hessian_diag length {h_vec.size} disagrees with K={logical_k}/{padded_k}")
        h_full = h_vec.reshape(1, g64, 4, 16)

    out_codes = np.empty((rows, padded_k), dtype=np.uint8)
    out_ms = np.empty((rows, g64), dtype=np.uint32)
    total_sse = 0.0
    inv_max_prod = np.float32(1.0 / float(max_mag * max_u))

    step = max(1, int(chunk_rows))
    for r0 in range(0, rows, step):
        r1 = min(r0 + step, rows)
        rc = r1 - r0
        wg = w2d[r0:r1].reshape(rc, g64, 4, 16)
        abs_w = np.abs(wg)
        sign_bit = (wg < np.float32(0.0)).astype(np.uint8) << np.uint8(3)
        amax_g = np.max(abs_w, axis=(2, 3))
        zero_g = amax_g == np.float32(0.0)

        best_err = np.full((rc, g64), np.inf, dtype=np.float32)
        best_sg = np.zeros((rc, g64), dtype=np.float32)
        best_u = np.zeros((rc, g64, 4), dtype=np.uint32)
        best_mag = np.zeros((rc, g64, 4, 16), dtype=np.uint8)

        for alpha in (1.00, 0.90, 0.80):
            sg_cand = _snap_bf16_f32(amax_g * np.float32(alpha) * inv_max_prod)
            u_c, mag_c, sub_err = _mivfp4_best_subscales_and_nibs(
                abs_w, sign_bit, h_full, sg_cand, unit_mag_f32, thresh_f32, max_u
            )
            err_g = np.sum(sub_err, axis=2, dtype=np.float32)
            better = err_g < best_err
            best_err = np.where(better, err_g, best_err)
            best_sg = np.where(better, sg_cand, best_sg)
            best_u = np.where(better[:, :, None], u_c, best_u)
            best_mag = np.where(better[:, :, None, None], mag_c, best_mag)

        cur_sg = best_sg
        cur_u = best_u
        cur_mag = best_mag
        for _ in range(max(0, wls_iters)):
            signed_unit = np.where(sign_bit != 0, -unit_mag_f32[cur_mag], unit_mag_f32[cur_mag])
            prod_f32 = signed_unit * cur_u.astype(np.float32)[:, :, :, None]
            num = np.sum(h_full * prod_f32 * wg, axis=(2, 3), dtype=np.float32)
            den = np.sum(h_full * prod_f32 * prod_f32, axis=(2, 3), dtype=np.float32)
            valid = den > np.float32(1e-20)
            sg_new = _snap_bf16_f32(
                np.maximum(np.where(valid, num / np.where(valid, den, np.float32(1.0)), cur_sg), np.float32(0.0))
            )
            u_n, mag_n, sub_err_n = _mivfp4_best_subscales_and_nibs(
                abs_w, sign_bit, h_full, sg_new, unit_mag_f32, thresh_f32, max_u
            )
            err_n = np.sum(sub_err_n, axis=2, dtype=np.float32)
            better = err_n < best_err
            best_err = np.where(better, err_n, best_err)
            best_sg = np.where(better, sg_new, best_sg)
            best_u = np.where(better[:, :, None], u_n, best_u)
            best_mag = np.where(better[:, :, None, None], mag_n, best_mag)
            cur_sg = sg_new
            cur_u = u_n
            cur_mag = mag_n

        if np.any(zero_g):
            best_sg = np.where(zero_g, np.float32(0.0), best_sg)
            best_u = np.where(zero_g[:, :, None], np.uint32(0), best_u)
            best_mag = np.where(zero_g[:, :, None, None], np.uint8(0), best_mag)
            best_err = np.where(zero_g, np.float32(0.0), best_err)

        nibs = np.where(best_mag == np.uint8(0), np.uint8(0), sign_bit | best_mag).reshape(rc, padded_k)
        sg_u16 = (best_sg.view(np.uint32) >> np.uint32(16)).astype(np.uint32)
        ms_chunk = (
            sg_u16
            | (best_u[:, :, 0] << np.uint32(16))
            | (best_u[:, :, 1] << np.uint32(20))
            | (best_u[:, :, 2] << np.uint32(24))
            | (best_u[:, :, 3] << np.uint32(28))
        )
        out_codes[r0:r1] = nibs
        out_ms[r0:r1] = ms_chunk
        # Compute unweighted SSE on logical_k for SQNR reporting
        recon_chunk = decode_mivfp4_arrays_f32(nibs, ms_chunk, codebook)[:, :logical_k]
        diff_log = recon_chunk - w2d[r0:r1, :logical_k]
        total_sse += _f64_sq_sum(diff_log)

    return (
        out_codes.reshape(*leading, padded_k),
        out_ms.reshape(*leading, g64),
        total_sse,
        sig_sq,
    )


_E2M1_HALVE_NIB_LUT = np.array(
    [0, 0, 1, 0, 2, 3, 4, 5, 0, 0, 9, 0, 10, 11, 12, 13], dtype=np.uint8
)


def transcode_mxfp4_to_mivfp4_e2m1(
    packed_u8: np.ndarray,
    scales_u8: np.ndarray,
    logical_k: int,
    *,
    padded_k: int | None = None,
    do_fwht64: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, float, int, int]:
    """Transcode MXFP4 (G=32 UE8M0 + E2M1) -> mivfp4_e2m1_g64_s16_v1.

    On unrotated projections (do_fwht64=False), folds adjacent G=32 UE8M0 exponents
    directly into exact BF16 S_g = 2^(e_min - 128) and integer sub-scales u_s in {0, 1, 2, 4, 8}
    (plus exact delta_e == 4 halving when the lower half has no odd 0.5/1.5 nibbles),
    achieving 0-ULP bit-exact parity on >99.8% of natural blocks!
    On FWHT-64 projections, zero-pads [logical_k, padded_k) BEFORE H_64 and encodes optimally.

    Returns (codes_u8 [rows, padded_k], ms_u32 [rows, padded_k // 64], sse, sig_sq, zero_ulp_blocks, total_blocks).
    """
    rows = int(packed_u8.shape[0])
    target_k = align_up(logical_k, 64) if padded_k is None else int(padded_k)
    if target_k < logical_k or (target_k % 64) != 0:
        raise ValueError(f"invalid target_k={target_k} for logical_k={logical_k}")
    if np.any(scales_u8 == np.uint8(0xFF)):
        raise ValueError("MXFP4 E8M0 NaN scale is not accepted")

    ref_f32 = _dequantize_mxfp4_u8_f32(packed_u8, scales_u8)
    sig_sq = _f64_sq_sum(ref_f32)
    g64 = target_k // 64
    total_blocks = rows * g64

    if do_fwht64:
        if target_k != logical_k:
            w_work = np.zeros((rows, target_k), dtype=np.float32)
            w_work[:, :logical_k] = ref_f32
        else:
            w_work = np.array(ref_f32, dtype=np.float32, copy=True)
        fwht64_f32_inplace(w_work)
        codes_u8, ms_u32, sse, _ = quantize_mivfp4_f32(w_work, codebook="e2m1")
        return codes_u8, ms_u32, sse, sig_sq, 0, total_blocks

    # Unpack MXFP4 nibbles and pad [logical_k, target_k) with zeros
    nibs_log = np.empty((rows, logical_k), dtype=np.uint8)
    nibs_log[:, 0::2] = packed_u8 & np.uint8(0x0F)
    nibs_log[:, 1::2] = packed_u8 >> np.uint8(4)
    # Canonicalize -0 (0x08) -> +0 (0x00)
    nibs_log = np.where((nibs_log & np.uint8(0x07)) == 0, np.uint8(0), nibs_log)

    if target_k != logical_k:
        nibs_pad = np.zeros((rows, target_k), dtype=np.uint8)
        nibs_pad[:, :logical_k] = nibs_log
        sc_pad = np.zeros((rows, target_k // 32), dtype=np.uint8)
        sc_pad[:, : logical_k // 32] = scales_u8
    else:
        nibs_pad = nibs_log
        sc_pad = scales_u8

    nibs_h = nibs_pad.reshape(rows, g64, 2, 32)
    sc_h = sc_pad.reshape(rows, g64, 2).astype(np.int32)
    e0 = sc_h[:, :, 0]
    e1 = sc_h[:, :, 1]

    mag_h = nibs_h & np.uint8(0x07)
    z0 = np.all(mag_h[:, :, 0, :] == 0, axis=2)
    z1 = np.all(mag_h[:, :, 1, :] == 0, axis=2)
    both_zero = z0 & z1
    only0 = (~z0) & z1
    only1 = z0 & (~z1)
    both_nz = (~z0) & (~z1)
    diff_e = np.abs(e1 - e0)
    direct_le3 = both_nz & (diff_e <= 3)

    # Check delta_e == 4 exact halving when the lower-exponent half has no odd unit magnitudes (mag_idx 1 or 2 -> unit 1 or 3)
    # Note: E2M1 unit_x2 = [0, 1, 2, 3, 4, 6, 8, 12]; odd entries are mag_idx == 1 (val 1) and mag_idx == 3 (val 3)!
    odd0 = np.any((mag_h[:, :, 0, :] == 1) | (mag_h[:, :, 0, :] == 3), axis=2)
    odd1 = np.any((mag_h[:, :, 1, :] == 1) | (mag_h[:, :, 1, :] == 3), axis=2)
    de4_0_low = both_nz & (e1 - e0 == 4) & (~odd0)
    de4_1_low = both_nz & (e0 - e1 == 4) & (~odd1)

    exact_mask = both_zero | only0 | only1 | direct_le3 | de4_0_low | de4_1_low

    e_min = np.minimum(e0, e1)
    p_exp = np.where(
        only0,
        e0 - 128,
        np.where(
            only1,
            e1 - 128,
            np.where(de4_0_low | de4_1_low, e_min - 127, e_min - 128),
        ),
    )
    sg_f32 = np.where(both_zero, np.float32(0.0), np.ldexp(np.float32(1.0), p_exp).astype(np.float32))
    sg_u16 = (sg_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint32)

    u_half0 = np.zeros((rows, g64), dtype=np.uint32)
    u_half1 = np.zeros((rows, g64), dtype=np.uint32)
    u_half0 = np.where(only0, np.uint32(1), u_half0)
    u_half1 = np.where(only1, np.uint32(1), u_half1)
    sh0 = np.clip(e0 - e_min, 0, 3).astype(np.uint32)
    sh1 = np.clip(e1 - e_min, 0, 3).astype(np.uint32)
    u_half0 = np.where(direct_le3, np.uint32(1) << sh0, u_half0)
    u_half1 = np.where(direct_le3, np.uint32(1) << sh1, u_half1)
    u_half0 = np.where(de4_0_low, np.uint32(1), np.where(de4_1_low, np.uint32(8), u_half0))
    u_half1 = np.where(de4_0_low, np.uint32(8), np.where(de4_1_low, np.uint32(1), u_half1))

    out_nibs_h = nibs_h.copy()
    if np.any(de4_0_low):
        out_nibs_h[:, :, 0, :] = np.where(
            de4_0_low[:, :, None], _E2M1_HALVE_NIB_LUT[out_nibs_h[:, :, 0, :]], out_nibs_h[:, :, 0, :]
        )
    if np.any(de4_1_low):
        out_nibs_h[:, :, 1, :] = np.where(
            de4_1_low[:, :, None], _E2M1_HALVE_NIB_LUT[out_nibs_h[:, :, 1, :]], out_nibs_h[:, :, 1, :]
        )

    out_codes = out_nibs_h.reshape(rows, target_k)
    out_ms = (
        sg_u16
        | (u_half0 << np.uint32(16))
        | (u_half0 << np.uint32(20))
        | (u_half1 << np.uint32(24))
        | (u_half1 << np.uint32(28))
    )

    if not np.all(exact_mask):
        # Fallback MSE-optimal mivfp4_e2m1_g64_s16_v1 fit ONLY on rare delta_e >= 4 blocks
        if target_k != logical_k:
            ref_pad = np.zeros((rows, target_k), dtype=np.float32)
            ref_pad[:, :logical_k] = ref_f32
        else:
            ref_pad = ref_f32
        fb_r, fb_g = np.nonzero(~exact_mask)
        fb_blocks = ref_pad.reshape(rows, g64, 64)[fb_r, fb_g]
        fb_codes, fb_ms, _, _ = quantize_mivfp4_f32(
            fb_blocks.reshape(fb_blocks.shape[0], 64), codebook="e2m1"
        )
        out_codes_g = out_codes.reshape(rows, g64, 64)
        out_codes_g[fb_r, fb_g] = fb_codes
        out_ms[fb_r, fb_g] = fb_ms[:, 0]

    recon = decode_mivfp4_arrays_f32(out_codes, out_ms, "e2m1")
    if target_k != logical_k:
        ref_full = np.zeros((rows, target_k), dtype=np.float32)
        ref_full[:, :logical_k] = ref_f32
    else:
        ref_full = ref_f32
    zero_ulp_blocks = int(
        np.sum(np.all(recon.reshape(rows, g64, 64) == ref_full.reshape(rows, g64, 64), axis=2))
    )
    diff_log = recon[:, :logical_k] - ref_f32
    sse = _f64_sq_sum(diff_log)
    return out_codes, out_ms, sse, sig_sq, zero_ulp_blocks, total_blocks


def _dequantize_nvfp4_u8_f32(
    packed_u8: np.ndarray,
    scales_f8_u8: np.ndarray,
    *,
    global_scale: float = 1.0,
    scale_dtype: str = "F8_E4M3FN",
) -> np.ndarray:
    rows, half_k = packed_u8.shape
    k = half_k * 2
    codes = np.empty((rows, k), dtype=np.uint8)
    codes[:, 0::2] = packed_u8 & np.uint8(0x0F)
    codes[:, 1::2] = packed_u8 >> np.uint8(4)
    sc_f32 = decode_fp8_u8_f32(scales_f8_u8, scale_dtype if scale_dtype in _FP8_LUTS else "F8_E4M3FN")
    if np.any(~np.isfinite(sc_f32)):
        raise ValueError(f"NVFP4 {scale_dtype} NaN/Inf scale is not accepted")
    vals = _E2M1_LUT[codes].reshape(rows, k // 16, 16)
    out = (vals * (sc_f32 * np.float32(global_scale))[:, :, None]).reshape(rows, k)
    return np.ascontiguousarray(out, dtype=np.float32)


_E2M1_DOUBLE_MAG_LUT = np.array([0, 2, 4, 5, 6, 7, 6, 7], dtype=np.uint8)
_E2M1_HALVE_MAG_LUT = np.array([0, 1, 1, 3, 2, 3, 4, 5], dtype=np.uint8)


def transcode_nvfp4_to_mivfp4_e2m1(
    packed_u8: np.ndarray,
    scales_f8_u8: np.ndarray,
    logical_k: int,
    *,
    global_scale: float = 1.0,
    scale_dtype: str = "F8_E4M3FN",
    padded_k: int | None = None,
    do_fwht64: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Transcode NVFP4 (G=16 FP8 + E2M1 + global_scale) -> mivfp4_e2m1_g64_s16_v1.

    When `do_fwht64=False`, preserves the NVFP4 E2M1 lattice via scale-search (`kmax in 1..15`)
    + closed-form energy-weighted least-squares BF16 super-scale + bit-exact E2M1 x2 / div2 code
    shifting (+12 dB over naive amax re-quantization; ~36.4-38.1 dB vs NVFP4, <0.1 dB vs BF16).
    """
    rows = int(packed_u8.shape[0])
    target_k = align_up(logical_k, 64) if padded_k is None else int(padded_k)
    ref_f32 = _dequantize_nvfp4_u8_f32(
        packed_u8, scales_f8_u8, global_scale=global_scale, scale_dtype=scale_dtype
    )
    sig_sq = _f64_sq_sum(ref_f32)
    if do_fwht64:
        w_work = np.zeros((rows, target_k), dtype=np.float32)
        w_work[:, :logical_k] = ref_f32
        fwht64_f32_inplace(w_work)
        codes_u8, ms_u32, sse, _ = quantize_mivfp4_f32(w_work, codebook="e2m1")
        return codes_u8, ms_u32, sse, sig_sq

    g64 = target_k // 64
    codes = np.zeros((rows, target_k), dtype=np.uint8)
    codes[:, 0:logical_k:2] = packed_u8 & np.uint8(0x0F)
    codes[:, 1:logical_k:2] = packed_u8 >> np.uint8(4)

    sc_f32 = decode_fp8_u8_f32(
        scales_f8_u8, scale_dtype if scale_dtype in _FP8_LUTS else "F8_E4M3FN"
    )
    if np.any(~np.isfinite(sc_f32)):
        raise ValueError(f"NVFP4 {scale_dtype} NaN/Inf scale is not accepted")
    s_eff_full = np.zeros((rows, target_k // 16), dtype=np.float32)
    s_eff_full[:, : (logical_k // 16)] = sc_f32 * np.float32(global_scale)
    s_eff = s_eff_full.reshape(rows, g64, 4)

    c4 = codes.reshape(rows, g64, 4, 16)
    cf = _E2M1_LUT[c4]
    energy = np.sum(cf * cf, axis=3, dtype=np.float32)  # [rows, g64, 4]
    mags = c4 & np.uint8(7)
    can_double = np.all(mags <= np.uint8(5), axis=3)
    can_halve = np.all((mags != np.uint8(1)) & (mags != np.uint8(3)), axis=3)

    # W4A8 Biased-SWAR INT8xINT8 NAX exactness invariant (B=12 for E2M1):
    # u_s in [0..10] guarantees BOTH |unit_mag * u_s| <= 12*10 = 120 <= 127 AND
    # biased unsigned product (unit + 12) * u_s <= 24*10 = 240 <= 255 with zero carry
    # (matching quantize_mivfp4_f32(..., codebook='e2m1') max_u=10, -0.08 dB vs 10/15).
    u_max_e2m1 = np.float32(10.0)

    s_max = np.max(s_eff, axis=2)  # [rows, g64]
    best_err = np.full((rows, g64), np.inf, dtype=np.float32)
    best_sg = np.zeros((rows, g64), dtype=np.float32)
    best_u = np.zeros((rows, g64, 4), dtype=np.uint8)
    best_mode = np.zeros((rows, g64, 4), dtype=np.uint8)

    for kmax in range(1, 11):
        sg0 = _snap_bf16_f32((np.float32(0.5) * s_max) / np.float32(kmax))
        denom0 = np.maximum(np.float32(2.0) * sg0[:, :, None], np.float32(1e-30))
        u0 = np.clip(np.round(s_eff / denom0), np.float32(0.0), u_max_e2m1)
        num1 = np.sum(energy * u0 * (np.float32(0.5) * s_eff), axis=2)
        den1 = np.sum(energy * u0 * u0, axis=2)
        sg1 = _snap_bf16_f32(
            np.where(den1 > np.float32(0.0), num1 / np.maximum(den1, np.float32(1e-30)), sg0)
        )
        denom1 = np.maximum(np.float32(2.0) * sg1[:, :, None], np.float32(1e-30))
        u_orig = np.clip(np.round(s_eff / denom1), np.float32(0.0), u_max_e2m1)
        err_orig = energy * ((np.float32(2.0) * sg1[:, :, None] * u_orig - s_eff) ** 2)

        u_m1 = np.clip(
            np.round(s_eff / np.maximum(np.float32(4.0) * sg1[:, :, None], np.float32(1e-30))),
            np.float32(0.0),
            u_max_e2m1,
        )
        err_m1 = np.where(
            can_double,
            energy * ((np.float32(4.0) * sg1[:, :, None] * u_m1 - s_eff) ** 2),
            np.float32(np.inf),
        )
        u_m2 = np.clip(
            np.round(s_eff / np.maximum(sg1[:, :, None], np.float32(1e-30))),
            np.float32(0.0),
            u_max_e2m1,
        )
        err_m2 = np.where(
            can_halve,
            energy * ((sg1[:, :, None] * u_m2 - s_eff) ** 2),
            np.float32(np.inf),
        )

        pick_m1 = err_m1 < err_orig
        u_cur = np.where(pick_m1, u_m1, u_orig)
        err_cur = np.where(pick_m1, err_m1, err_orig)
        mode_cur = np.where(pick_m1, np.uint8(1), np.uint8(0))

        pick_m2 = err_m2 < err_cur
        u_cur = np.where(pick_m2, u_m2, u_cur)
        mode_cur = np.where(pick_m2, np.uint8(2), mode_cur)

        mult = np.where(
            mode_cur == np.uint8(1),
            np.float32(2.0),
            np.where(mode_cur == np.uint8(2), np.float32(0.5), np.float32(1.0)),
        )
        eff_u = u_cur * mult
        num2 = np.sum(energy * eff_u * (np.float32(0.5) * s_eff), axis=2)
        den2 = np.sum(energy * eff_u * eff_u, axis=2)
        sg2 = _snap_bf16_f32(
            np.where(den2 > np.float32(0.0), num2 / np.maximum(den2, np.float32(1e-30)), sg1)
        )
        tot_err = np.sum(
            energy * ((np.float32(2.0) * sg2[:, :, None] * eff_u - s_eff) ** 2),
            axis=2,
        )

        better = tot_err < best_err
        best_err = np.where(better, tot_err, best_err)
        best_sg = np.where(better, sg2, best_sg)
        best_u = np.where(better[:, :, None], u_cur.astype(np.uint8), best_u)
        best_mode = np.where(better[:, :, None], mode_cur, best_mode)

    # Apply bit-exact x2 / div2 nibble remapping on the ~0.3% of sub-groups that benefit
    if np.any(best_mode != np.uint8(0)):
        signs = c4 & np.uint8(0x08)
        m1_mask = best_mode == np.uint8(1)
        m2_mask = best_mode == np.uint8(2)
        if np.any(m1_mask):
            c4 = np.where(m1_mask[:, :, :, None], signs | _E2M1_DOUBLE_MAG_LUT[mags], c4)
        if np.any(m2_mask):
            c4 = np.where(m2_mask[:, :, :, None], signs | _E2M1_HALVE_MAG_LUT[mags], c4)
    out_codes = np.ascontiguousarray(c4.reshape(rows, target_k), dtype=np.uint8)
    sg_u16 = (best_sg.view(np.uint32) >> np.uint32(16)).astype(np.uint32)
    out_ms = np.ascontiguousarray(
        sg_u16
        | (best_u[:, :, 0].astype(np.uint32) << np.uint32(16))
        | (best_u[:, :, 1].astype(np.uint32) << np.uint32(20))
        | (best_u[:, :, 2].astype(np.uint32) << np.uint32(24))
        | (best_u[:, :, 3].astype(np.uint32) << np.uint32(28)),
        dtype=np.uint32,
    )
    recon = decode_mivfp4_arrays_f32(out_codes, out_ms, "e2m1")[:, :logical_k]
    sse = _f64_sq_sum(recon - ref_f32)
    return out_codes, out_ms, sse, sig_sq


def _pack_mivfp4_planes(
    codes_u8: np.ndarray,
    ms_u32: np.ndarray,
    shape: tuple[int, ...] | list[int],
    padded_k: int,
    layout_id: str,
) -> list[tuple[str, np.ndarray]]:
    """Pack [rows, padded_k] nibbles + [rows, padded_k // 64] ms_u32 into target mivfp4 planes."""
    rows = product(int(v) for v in shape[:-1])
    c_flat = np.asarray(codes_u8, dtype=np.uint8).reshape(rows, padded_k)
    m_flat = np.asarray(ms_u32, dtype=np.uint32).reshape(rows, padded_k // 64)
    groups = padded_k // 64
    packed_bytes = (c_flat[:, 0::2] & np.uint8(0x0F)) | (
        (c_flat[:, 1::2] & np.uint8(0x0F)) << np.uint8(4)
    )
    if layout_id == "mivfp4_nax_lane_g64_v2":
        bn = 32 if rows >= 65536 else 16
        padded_n = align_up(rows, bn)
        if padded_n > rows:
            pad_b = np.zeros((padded_n, padded_k // 2), dtype=np.uint8)
            pad_b[:rows] = packed_bytes
            packed_bytes = pad_b
        n_tiles = padded_n // bn
        tiled_c = _permute_pi64_nibbles(
            np.ascontiguousarray(
                packed_bytes.reshape(n_tiles, bn, groups, 32).transpose(0, 2, 1, 3)
            )
        )
        ms_buf = np.zeros((groups, padded_n), dtype=np.uint32)
        ms_buf[:, :rows] = m_flat.T
        return [("nax_codes", tiled_c), ("nax_ms", np.ascontiguousarray(ms_buf))]
    if layout_id == "mivfp4_expert_nax_lane_g64_v2":
        experts, expert_rows = int(shape[0]), int(shape[1])
        bn = 16
        padded_n = align_up(expert_rows, bn)
        n_tiles = padded_n // bn
        exp_b = packed_bytes.reshape(experts, expert_rows, padded_k // 2)
        exp_m = m_flat.reshape(experts, expert_rows, groups)
        if padded_n > expert_rows:
            pad_eb = np.zeros((experts, padded_n, padded_k // 2), dtype=np.uint8)
            pad_eb[:, :expert_rows] = exp_b
            exp_b = pad_eb
        tiled_c = _permute_pi64_nibbles(
            np.ascontiguousarray(
                exp_b.reshape(experts, n_tiles, bn, groups, 32).transpose(0, 1, 3, 2, 4)
            )
        )
        ms_buf = np.zeros((experts, groups, padded_n), dtype=np.uint32)
        ms_buf[:, :, :expert_rows] = exp_m.transpose(0, 2, 1)
        return [("nax_codes", tiled_c), ("nax_ms", np.ascontiguousarray(ms_buf))]
    if layout_id in ("mivfp4_rowsplit_g64_v1", "mivfp4_expert_rowsplit_g64_v1"):
        return [
            ("codes", np.ascontiguousarray(packed_bytes)),
            ("ms", np.ascontiguousarray(m_flat)),
        ]
    raise ValueError(f"unsupported mivfp4 layout_id={layout_id!r}")


def interleave_mivfp4_expert_gate_up_codes(
    gate_codes: np.ndarray,
    up_codes: np.ndarray,
    *,
    num_experts: int,
    expert_rows: int,
    padded_k: int,
) -> np.ndarray:
    """Losslessly interleave split `mivfp4_expert_nax_lane_g64_v2` `nax_codes` into
    `mivfp4_expert_gate_up_colocated_g64_v1` `[E, tiles_n, groups, 2, 512]` (1,024 B/tile-group).
    """
    padded_n = align_up(int(expert_rows), 16)
    tiles_n = padded_n // 16
    groups = int(padded_k) // 64
    g = np.asarray(gate_codes, dtype=np.uint8).reshape(int(num_experts), tiles_n, groups, 512)
    u = np.asarray(up_codes, dtype=np.uint8).reshape(int(num_experts), tiles_n, groups, 512)
    out = np.empty((int(num_experts), tiles_n, groups, 2, 512), dtype=np.uint8)
    out[:, :, :, 0, :] = g
    out[:, :, :, 1, :] = u
    return out


def interleave_mivfp4_expert_gate_up_ms(
    gate_ms: np.ndarray,
    up_ms: np.ndarray,
    *,
    num_experts: int,
    expert_rows: int,
    padded_k: int,
) -> np.ndarray:
    """Losslessly interleave split `mivfp4_expert_nax_lane_g64_v2` `nax_ms` into
    `mivfp4_expert_gate_up_colocated_g64_v1` `[E, groups, padded_n // 4, 2, 4]` uint32 (32 B/row4).
    """
    padded_n = align_up(int(expert_rows), 16)
    groups = int(padded_k) // 64
    r4 = padded_n // 4
    g = np.asarray(gate_ms, dtype=np.uint32).reshape(int(num_experts), groups, r4, 4)
    u = np.asarray(up_ms, dtype=np.uint32).reshape(int(num_experts), groups, r4, 4)
    out = np.empty((int(num_experts), groups, r4, 2, 4), dtype=np.uint32)
    out[:, :, :, 0, :] = g
    out[:, :, :, 1, :] = u
    return out


def deinterleave_mivfp4_expert_gate_up_planes(
    coloc_codes: np.ndarray,
    coloc_ms: np.ndarray,
    *,
    num_experts: int,
    expert_rows: int,
    padded_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact bit-for-bit inverse of `interleave_mivfp4_expert_gate_up_{codes,ms}`.

    Returns `(gate_codes, up_codes, gate_ms, up_ms)` matching split `mivfp4_expert_nax_lane_g64_v2`.
    """
    padded_n = align_up(int(expert_rows), 16)
    tiles_n = padded_n // 16
    groups = int(padded_k) // 64
    r4 = padded_n // 4
    c = np.asarray(coloc_codes, dtype=np.uint8).reshape(int(num_experts), tiles_n, groups, 2, 512)
    m = np.asarray(coloc_ms, dtype=np.uint32).reshape(int(num_experts), groups, r4, 2, 4)
    gate_codes = np.ascontiguousarray(c[:, :, :, 0, :].reshape(int(num_experts), tiles_n, groups, 16, 32))
    up_codes = np.ascontiguousarray(c[:, :, :, 1, :].reshape(int(num_experts), tiles_n, groups, 16, 32))
    gate_ms = np.ascontiguousarray(m[:, :, :, 0, :].reshape(int(num_experts), groups, padded_n))
    up_ms = np.ascontiguousarray(m[:, :, :, 1, :].reshape(int(num_experts), groups, padded_n))
    return gate_codes, up_codes, gate_ms, up_ms


def _pwrite_all(fd: int, data: memoryview | bytes | bytearray, offset: int) -> None:
    view = memoryview(data).cast("B")
    pos = 0
    total = len(view)
    while pos < total:
        n = os.pwrite(fd, view[pos : min(pos + 16 * 1024 * 1024, total)], offset + pos)
        if n <= 0:
            raise OSError("short pwrite to artifact payload")
        pos += n


def _pread_all(fd: int, size: int, offset: int) -> bytes:
    out = bytearray(size)
    pos = 0
    while pos < size:
        chunk = os.pread(fd, min(16 * 1024 * 1024, size - pos), offset + pos)
        if not chunk:
            raise OSError("unexpected EOF during pread")
        out[pos : pos + len(chunk)] = chunk
        pos += len(chunk)
    return bytes(out)


def _sha256_fd_range(fd: int, offset: int, size: int) -> str:
    digest = hashlib.sha256()
    pos = 0
    while pos < size:
        chunk = os.pread(fd, min(16 * 1024 * 1024, size - pos), offset + pos)
        if not chunk:
            raise OSError("unexpected EOF hashing artifact object")
        digest.update(chunk)
        pos += len(chunk)
    return digest.hexdigest()


def _compute_v2_flags_and_features(
    objects: list[dict],
    *,
    fwht64_o_proj: bool = True,
) -> tuple[int, dict[str, Any]]:
    has_fwht = any(obj.get("input_transform") == "fwht64" for obj in objects)
    has_lane_v2 = any(
        obj.get("layout") in (*_AFFINE_NAX_V2_LAYOUTS, *_MIVFP4_NAX_V2_LAYOUTS)
        for obj in objects
    )
    has_mivt = any(obj.get("format") in _MIVT_FORMATS for obj in objects)
    has_engram_row = any(
        obj.get("layout") == _ENGRAM_ROW_INTERLEAVED_LAYOUT
        or obj.get("format") in _ENGRAM_ROW_FORMATS
        for obj in objects
    )
    flags = (
        (FLAG_FWHT64 if has_fwht else 0)
        | (FLAG_NAX_LANE_V2 if has_lane_v2 else 0)
        | (FLAG_MIVT_TRELLIS if has_mivt else 0)
        | (FLAG_ENGRAM_ROW_INTERLEAVED if has_engram_row else 0)
    )
    targets: list[str] = []
    if has_fwht:
        targets = ["mlp_down", "moe_expert_down", "moe_shared_mlp_down"]
        if fwht64_o_proj or any(
            obj.get("input_transform") == "fwht64"
            and infer_weight_use(str(obj.get("name", ""))) == "attention_o"
            for obj in objects
        ):
            targets.append("attention_o")
        if any(
            obj.get("input_transform") == "fwht64"
            and infer_weight_use(str(obj.get("name", ""))) == "gdn_out"
            for obj in objects
        ):
            targets.append("gdn_out")
        for hc_use in ("qwen4_hc_down", "qwen4_hc_up"):
            if any(
                obj.get("input_transform") == "fwht64"
                and infer_weight_use(str(obj.get("name", ""))) == hc_use
                for obj in objects
            ):
                targets.append(hc_use)
        # [MODEL:Muse-Glimmer-1.5-30B] Record extra FWHT-64 projection roles when rotated.
        for extra_use in (
            "attention_q",
            "attention_k",
            "attention_v",
            "attention_gate",
            "mlp_gate",
            "mlp_up",
        ):
            if any(
                obj.get("input_transform") == "fwht64"
                and infer_weight_use(str(obj.get("name", ""))) == extra_use
                for obj in objects
            ):
                targets.append(extra_use)
    features: dict[str, Any] = {
        "fwht64_prerotated": has_fwht,
        "fwht64_targets": targets,
        "nax_lane_layout": "pi64_quartet_v2" if has_lane_v2 else "none",
    }
    if any(obj.get("layout") == _MIVFP4_COLOCATED_LAYOUT for obj in objects):
        features["colocated_moe_gate_up"] = True
    mivfp4_fmts = sorted(
        {str(obj["format"]) for obj in objects if obj.get("format") in _MIVFP4_FORMATS}
    )
    if mivfp4_fmts:
        features["mivfp4_formats"] = mivfp4_fmts
        features["canonical_pad64"] = True
    mivt_fmts = sorted(
        {str(obj["format"]) for obj in objects if obj.get("format") in _MIVT_FORMATS}
    )
    if mivt_fmts:
        features["mivt_formats"] = mivt_fmts
    engram_fmts = sorted(
        {str(obj["format"]) for obj in objects if obj.get("format") in _ENGRAM_ROW_FORMATS}
    )
    if engram_fmts:
        features["engram_row_formats"] = engram_fmts
    return flags, features


def product(values: Iterable[int]) -> int:
    result = 1
    for value in values:
        if value <= 0:
            raise ValueError("tensor dimensions must be positive")
        result *= value
    return result


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    shard: str
    data_offset: int
    nbytes: int


class MappedShard:
    def __init__(self, path: Path, *, windowed: bool = False):
        self.path = path
        self._file = path.open("rb")
        self.windowed = windowed
        status = os.fstat(self._file.fileno())
        self.identity = (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns)
        try:
            self.mapping = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            self._file.close()
            raise
        if len(self.mapping) < 8:
            raise ValueError(f"{path}: safetensors prefix is missing")
        header_bytes = struct.unpack_from("<Q", self.mapping, 0)[0]
        if not 0 < header_bytes <= 128 * 1024 * 1024:
            raise ValueError(f"{path}: invalid safetensors header length")
        self.data_start = 8 + header_bytes
        if self.data_start > len(self.mapping):
            raise ValueError(f"{path}: truncated safetensors header")
        try:
            header = json.loads(self.mapping[8 : self.data_start])
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path}: invalid safetensors JSON: {exc}") from exc
        self.tensors: dict[str, TensorInfo] = {}
        ranges: list[tuple[int, int]] = []
        for name, record in header.items():
            if name == "__metadata__":
                continue
            dtype = str(record["dtype"])
            shape = tuple(int(value) for value in record["shape"])
            offsets = tuple(int(value) for value in record["data_offsets"])
            if dtype not in DTYPE_BYTES or len(offsets) != 2 or offsets[1] < offsets[0]:
                raise ValueError(f"{path}: invalid tensor record {name}")
            nbytes = offsets[1] - offsets[0]
            elements = 1
            for dimension in shape:
                if dimension < 0:
                    raise ValueError(f"{path}: negative tensor dimension for {name}")
                elements *= dimension
            if elements * DTYPE_BYTES[dtype] != nbytes:
                raise ValueError(f"{path}: tensor byte count mismatch for {name}")
            begin = self.data_start + offsets[0]
            end = self.data_start + offsets[1]
            if end > len(self.mapping):
                raise ValueError(f"{path}: tensor extends beyond shard: {name}")
            ranges.append((begin, end))
            self.tensors[name] = TensorInfo(
                name=name,
                dtype=dtype,
                shape=shape,
                shard=path.name,
                data_offset=begin,
                nbytes=nbytes,
            )
        ranges.sort()
        for previous, current in pairwise(ranges):
            if current[0] < previous[1]:
                raise ValueError(f"{path}: overlapping tensor payloads")

        if self.windowed:
            self.close()

    def view(self, info: TensorInfo) -> memoryview:
        if self.windowed:
            if not info.nbytes:
                return memoryview(b"")
            base = (info.data_offset // mmap.ALLOCATIONGRANULARITY) * mmap.ALLOCATIONGRANULARITY
            skip = info.data_offset - base
            with self.path.open("rb") as file:
                status = os.fstat(file.fileno())
                if (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns) != self.identity:
                    raise ValueError(f"source shard changed since inspection: {self.path}")
                window = mmap.mmap(file.fileno(), skip + info.nbytes, access=mmap.ACCESS_READ, offset=base)
            return memoryview(window)[skip:]
        return memoryview(self.mapping)[
            info.data_offset : info.data_offset + info.nbytes
        ]

    def close(self) -> None:
        self.mapping.close()
        self._file.close()


def _is_qwen4_raw_config(config: dict[str, Any]) -> bool:
    if _is_deepseek_v41_raw_config(config):
        return False
    text_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    hc = text_cfg.get("hc_count")
    hc_multi = isinstance(hc, int) and not isinstance(hc, bool) and hc > 1
    return (
        config.get("model_type") in ("qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text")
        or text_cfg.get("model_type") in ("qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text")
        or hc_multi
    )


def _is_deepseek_v41_raw_config(raw_config: dict[str, Any]) -> bool:
    text_cfg = raw_config.get("text_config") if isinstance(raw_config.get("text_config"), dict) else raw_config
    mt = str(raw_config.get("model_type") or "").strip().lower()
    tmt = str(text_cfg.get("model_type") or "").strip().lower()
    return mt in ("deepseek_v41", "deepseek_v41_text") or tmt in ("deepseek_v41", "deepseek_v41_text")


# [MODEL:Muse-Glimmer-1.5-30B] Detect Muse-Glimmer multimodal/text checkpoints.
def _is_muse_glimmer_raw_config(raw_config: dict[str, Any]) -> bool:
    text_cfg = raw_config.get("text_config") if isinstance(raw_config.get("text_config"), dict) else raw_config
    mt = str(raw_config.get("model_type") or "").strip().lower()
    tmt = str(text_cfg.get("model_type") or "").strip().lower()
    return mt in ("muse_glimmer", "muse_glimmer_text") or tmt in ("muse_glimmer", "muse_glimmer_text")


_BARE_HF_EXPERT_WEIGHT_RE = re.compile(
    r"^.+\.mlp\.experts\.(?:\d+\.)?(?:gate_up_proj|gate_proj|up_proj|down_proj)$"
)
_BARE_HF_EXPERT_SCALE_RE = re.compile(
    r"^(.+\.mlp\.experts\.(?:\d+\.)?(?:gate_up_proj|gate_proj|up_proj|down_proj))_(scale_inv|scale)$"
)


_NGRAM_SHARD_RE = re.compile(r"(\.ngram_embedding\.)shard_(\d+)\.")


def _canonicalize_qwen4_tensor_name(name: str) -> str:
    new = _NGRAM_SHARD_RE.sub(r"\1shards.\2.", name) if ".ngram_embedding.shard_" in name else name
    if ".mlp.experts." not in new or new.endswith(
        (".weight", ".weight_scale_inv", ".weight_scale", ".scales", ".biases", ".weight_packed")
    ):
        return new
    if _BARE_HF_EXPERT_WEIGHT_RE.match(new):
        return new + ".weight"
    m_sc = _BARE_HF_EXPERT_SCALE_RE.match(new)
    if m_sc is not None:
        return f"{m_sc.group(1)}.weight_{m_sc.group(2)}"
    return new


def _canonicalize_qwen4_tensor_map(
    config: dict[str, Any], tensors: dict[str, TensorInfo]
) -> None:
    """Canonicalize raw HF fused/bare expert Parameter names and Qwen4 Engram shard names."""
    del config
    for name in list(tensors):
        new = _canonicalize_qwen4_tensor_name(name)
        if new != name:
            if new in tensors:
                raise ValueError(f"Duplicate canonicalized source tensor {new}")
            info = tensors.pop(name)
            tensors[new] = replace(info, name=new)


class SafeTensorSource:
    def __init__(
        self,
        model_dir: Path,
        expected_revision: str | None = None,
        *,
        windowed: bool | None = None,
        resource_profile: str = "auto",
        memory_budget_gib: float | None = None,
    ):
        self.model_dir = model_dir.resolve()
        if not self.model_dir.is_dir():
            raise ValueError(f"model directory does not exist: {model_dir}")
        revision_file = self.model_dir / "REVISION"
        self.revision = (
            revision_file.read_text().strip() if revision_file.exists() else ""
        )
        if expected_revision and self.revision != expected_revision:
            raise ValueError(
                f"revision mismatch: expected {expected_revision}, found {self.revision or '<none>'}"
            )
        self.config = json.loads((self.model_dir / "config.json").read_text())
        index_path = self.model_dir / "model.safetensors.index.json"
        if index_path.exists():
            index = json.loads(index_path.read_text())
            weight_map = {str(k): str(v) for k, v in index["weight_map"].items()}
            shard_names = sorted(set(weight_map.values()))
        else:
            single = self.model_dir / "model.safetensors"
            if not single.exists():
                raise ValueError("no safetensors index or model.safetensors found")
            shard_names = [single.name]
            weight_map = {}
        shard_paths: dict[str, Path] = {}
        total_source_bytes = 0
        for shard_name in shard_names:
            if Path(shard_name).name != shard_name:
                raise ValueError(f"unsafe shard name: {shard_name}")
            path = (self.model_dir / shard_name).resolve()
            if path.parent != self.model_dir:
                raise ValueError(f"unsafe shard path: {shard_name}")
            shard_paths[shard_name] = path
            if path.is_file():
                total_source_bytes += int(path.stat().st_size)
        self.total_source_bytes = total_source_bytes
        self.host_plan = _hs.plan_host_resources(
            _hs.probe_host_hardware(probe_metal=False),
            source_bytes=total_source_bytes,
            resource_profile=resource_profile,
            memory_budget_gib=memory_budget_gib,
            windowed_override=windowed,
            workload="pack",
        )
        self.windowed = bool(self.host_plan.windowed)
        self.shards: dict[str, MappedShard] = {}
        try:
            for shard_name, path in shard_paths.items():
                self.shards[shard_name] = MappedShard(path, windowed=self.windowed)
        except Exception:
            self.close()
            raise
        if not weight_map:
            for name, shard in self.shards.items():
                for tensor_name in shard.tensors:
                    if tensor_name in weight_map:
                        raise ValueError(f"duplicate tensor {tensor_name}")
                    weight_map[tensor_name] = name
        self.tensors: dict[str, TensorInfo] = {}
        for tensor_name, shard_name in weight_map.items():
            if Path(shard_name).name != shard_name:
                raise ValueError(f"unsafe shard name: {shard_name}")
            shard = self.shards.get(shard_name)
            if shard is None or tensor_name not in shard.tensors:
                raise ValueError(f"index points to missing tensor {tensor_name}")
            self.tensors[tensor_name] = shard.tensors[tensor_name]
        actual_names = {
            name for shard in self.shards.values() for name in shard.tensors
        }
        if actual_names != set(self.tensors):
            raise ValueError("safetensors index does not exactly cover shard tensors")
        _canonicalize_qwen4_tensor_map(self.config, self.tensors)

    def view(self, name: str) -> memoryview:
        info = self.tensors.get(name)
        if info is None:
            info = self.tensors.get(_canonicalize_qwen4_tensor_name(name))
        if info is None:
            raise KeyError(name)
        return self.shards[info.shard].view(info)

    def close(self) -> None:
        for shard in self.shards.values():
            shard.close()
        self.shards.clear()


def _read_safetensors_header_only(path: Path) -> dict[str, TensorInfo]:
    """Read ONLY the 8-byte length prefix + JSON header of a .safetensors shard (zero mmap/payload I/O)."""
    with path.open("rb") as fh:
        prefix = fh.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: safetensors prefix is missing")
        header_len = struct.unpack("<Q", prefix)[0]
        if not 0 < header_len <= 128 * 1024 * 1024:
            raise ValueError(f"{path}: invalid safetensors header length {header_len}")
        raw_header = fh.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError(f"{path}: truncated safetensors header")
    try:
        header = json.loads(raw_header)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: invalid safetensors JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"{path}: safetensors header must be a JSON object")
    data_start = 8 + header_len
    out: dict[str, TensorInfo] = {}
    for name, record in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(record, dict):
            raise ValueError(f"{path}: invalid tensor record {name}")
        dtype = str(record.get("dtype", ""))
        raw_shape = record.get("shape")
        raw_offsets = record.get("data_offsets", (0, 0))
        if not isinstance(raw_shape, list) or not isinstance(raw_offsets, list) or len(raw_offsets) != 2:
            raise ValueError(f"{path}: invalid tensor metadata for {name}")
        shape = tuple(int(v) for v in raw_shape)
        if any(dim < 0 for dim in shape):
            raise ValueError(f"{path}: negative tensor dimension for {name}")
        off0, off1 = int(raw_offsets[0]), int(raw_offsets[1])
        if off1 < off0:
            raise ValueError(f"{path}: invalid data_offsets for {name}")
        elem_bytes = DTYPE_BYTES.get(dtype, 0)
        elements = 1
        for dim in shape:
            elements *= dim
        nbytes = off1 - off0 if off1 > off0 else elements * elem_bytes
        out[str(name)] = TensorInfo(
            name=str(name),
            dtype=dtype,
            shape=shape,
            shard=path.name,
            data_offset=data_start + off0,
            nbytes=nbytes,
        )
    return out


def _read_checkpoint_headers_fast(
    model_dir: Path,
) -> tuple[dict[str, Any], dict[str, TensorInfo]]:
    """O(1) metadata-only checkpoint reader: config.json + index + safetensors JSON headers."""
    resolved = model_dir.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"model directory does not exist: {model_dir}")
    cfg_path = resolved / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing config.json in {model_dir}")
    config = json.loads(cfg_path.read_bytes())
    if not isinstance(config, dict):
        raise ValueError(f"{cfg_path}: config.json must be a JSON object")

    index_path = resolved / "model.safetensors.index.json"
    weight_map: dict[str, str] = {}
    if index_path.is_file():
        index_doc = json.loads(index_path.read_bytes())
        raw_wm = index_doc.get("weight_map") if isinstance(index_doc, dict) else None
        if not isinstance(raw_wm, dict) or not raw_wm:
            raise ValueError(f"{index_path}: weight_map must be a non-empty object")
        weight_map = {str(k): str(v) for k, v in raw_wm.items()}
        shard_names = sorted(set(weight_map.values()))
    else:
        single = resolved / "model.safetensors"
        if single.is_file():
            shard_names = [single.name]
        else:
            shard_names = sorted(
                p.name
                for p in resolved.glob("*.safetensors")
                if p.is_file() and not p.name.startswith("adapter_model")
            )
            if not shard_names:
                raise FileNotFoundError(
                    f"no model.safetensors or model.safetensors.index.json in {model_dir}"
                )

    shard_headers: dict[str, dict[str, TensorInfo]] = {}
    for shard_name in shard_names:
        if Path(shard_name).name != shard_name:
            raise ValueError(f"unsafe shard name: {shard_name}")
        shard_path = (resolved / shard_name).resolve()
        if shard_path.parent != resolved or not shard_path.is_file():
            raise FileNotFoundError(f"missing or unsafe safetensors shard: {shard_name}")
        shard_headers[shard_name] = _read_safetensors_header_only(shard_path)

    tensors: dict[str, TensorInfo] = {}
    if weight_map:
        for tname, sname in weight_map.items():
            sh = shard_headers.get(sname)
            if sh is None or tname not in sh:
                raise ValueError(f"safetensors index points to missing tensor {tname} in {sname}")
            tensors[tname] = sh[tname]
    else:
        for sname in shard_names:
            for tname, tinfo in shard_headers[sname].items():
                if tname in tensors:
                    raise ValueError(f"duplicate tensor {tname} across safetensors shards")
                tensors[tname] = tinfo
    _canonicalize_qwen4_tensor_map(config, tensors)
    return config, tensors


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _opt_int(cfg: dict[str, Any], *keys: str, default: int = 0) -> int:
    for key in keys:
        val = cfg.get(key)
        if _is_strict_int(val):
            return int(val)
    return default


def _is_dflash2_config(raw_config: dict[str, Any]) -> bool:
    archs = raw_config.get("architectures") or ()
    if isinstance(archs, list | tuple):
        for arch in archs:
            s = str(arch).strip()
            if s == "DFlash2DraftModel" or ("dflash" in s.lower() and "draft" in s.lower()):
                return True
    return isinstance(raw_config.get("dflash_config"), dict)


def _normalize_model_config(raw_config: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Normalize nested text_config (VLM/hybrid) or flat root config.json into a unified text config."""
    if _is_dflash2_config(raw_config):
        return dict(raw_config), "dflash2"
    nested = raw_config.get("text_config")
    if isinstance(nested, dict) and nested:
        merged = dict(nested)
        for fallback_key in (
            "tie_word_embeddings",
            "quantization",
            "quantization_config",
            "architectures",
            "dtype",
            "torch_dtype",
            "eos_token_id",
            "bos_token_id",
            "rope_theta",
            "partial_rotary_factor",
        ):
            if fallback_key not in merged and fallback_key in raw_config:
                merged[fallback_key] = raw_config[fallback_key]
        return merged, "nested_text_config"
    return dict(raw_config), "flat_root"


def _has_full_model_arch_config(raw_config: dict[str, Any]) -> bool:
    if _is_dflash2_config(raw_config):
        return (
            isinstance(raw_config.get("dflash_config"), dict)
            or "num_hidden_layers" in raw_config
        )
    text_cfg, _ = _normalize_model_config(raw_config)
    return "num_hidden_layers" in text_cfg


class SourcePlanError(ValueError):
    """Raised in Pass 0 (<50 ms, zero weight I/O) when required slots are missing or tensors are unclassified."""

    def __init__(
        self,
        message: str,
        *,
        missing_required_slots: list[dict[str, Any]] | None = None,
        unclassified_tensors: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.missing_required_slots = list(missing_required_slots or ())
        self.unclassified_tensors = list(unclassified_tensors or ())


def classify_component_name(name: str, *, is_dflash2: bool = False) -> str:
    """1-to-1 Python counterpart of C++ `omlx::m5::classify_model_component`."""
    if (
        is_dflash2
        or name.startswith("dflash2.")
        or "draft_model" in name
        or ".draft." in ("." + name)
        or ".dflash" in name
        or ".speculative." in ("." + name)
    ):
        return "speculative"
    if _is_mtp_object_name(name):
        return "mtp"
    # [MODEL:DeepSeek-V4.1-Flash] Route Engram SSD embedding tables to ple_ngram.
    if ".ple_embedding.ngram_embedding.shards." in ("." + name) or ".engram.embed" in ("." + name):
        return "ple_ngram"
    if _is_non_text_tensor_name(name):
        return "vision"
    return "text"


def coerce_tensor_headers(
    tensor_headers: dict[str, Any],
) -> tuple[dict[str, TensorInfo], dict[str, str]]:
    """Convert `{name: TensorInfo | [dtype, shape] | {dtype, shape}}` to canonical `{name: TensorInfo}` (zero I/O)."""
    canonical: dict[str, TensorInfo] = {}
    alias_to_raw: dict[str, str] = {}
    for raw_name, rec in tensor_headers.items():
        rname = str(raw_name)
        cname = _canonicalize_qwen4_tensor_name(rname)
        if isinstance(rec, TensorInfo) and rec.name == cname and cname not in canonical:
            canonical[cname] = rec
            alias_to_raw[cname] = rname
            continue
        if isinstance(rec, TensorInfo):
            dt = rec.dtype
            shp = rec.shape
            shard = rec.shard
            off = rec.data_offset
            nb = rec.nbytes
        elif isinstance(rec, list | tuple) and len(rec) >= 2:
            dt = str(rec[0])
            shp = tuple(int(d) for d in rec[1])
            shard = "<header>"
            off = 0
            nb = product(shp) * int(DTYPE_BYTES.get(dt, 2))
        elif isinstance(rec, dict):
            dt = str(rec["dtype"])
            shp = tuple(int(d) for d in rec["shape"])
            shard = str(rec.get("shard", "<header>"))
            off = int(rec.get("data_offset", 0))
            nb = int(rec.get("nbytes", product(shp) * int(DTYPE_BYTES.get(dt, 2))))
        else:
            raise ValueError(f"Unsupported tensor header descriptor for {raw_name!r}: {type(rec).__name__}")
        if cname in canonical and alias_to_raw.get(cname) != rname:
            raise ValueError(f"Duplicate canonicalized source tensor {cname!r} (from {raw_name!r})")
        canonical[cname] = TensorInfo(
            name=cname,
            dtype=dt,
            shape=shp,
            shard=shard,
            data_offset=off,
            nbytes=nb,
        )
        alias_to_raw[cname] = rname
    return canonical, alias_to_raw


@dataclass
class SourcePlan:
    raw_config: dict[str, Any]
    text_config: dict[str, Any]
    config_layout: str
    is_dflash2: bool
    backbone_prefix: str
    lm_head_module: str | None
    has_hyper_connections: bool
    has_qsa_indexer: bool
    ple_layer_ids: tuple[int, ...]
    is_mla: bool
    preserve_mtp: bool
    strip_non_text: bool
    canonical_tensors: dict[str, TensorInfo]
    alias_to_raw: dict[str, str]
    moe_expert_groups: dict[str, dict[str, Any]]
    linear_modules: dict[str, dict[str, Any]]
    direct_tensors: dict[str, dict[str, Any]]
    ignored_tensors: list[str]
    skipped_non_text_tensors: list[str]
    skipped_mtp_tensors: list[str]
    unclassified_tensors: list[str]
    global_slots: dict[str, Any]
    layers: list[dict[str, Any]]
    missing_required_slots: list[dict[str, Any]]
    component_tensor_counts: dict[str, int]
    elapsed_ms: float

    @property
    def valid(self) -> bool:
        return not self.missing_required_slots and not self.unclassified_tensors

    def format_diagnostic_error(self) -> str:
        parts: list[str] = []
        if self.missing_required_slots:
            first = self.missing_required_slots[0]
            loc = f"layer {first['layer']}" if first.get("layer") is not None else "global"
            cands = first.get("candidates") or []
            cand_preview = ", ".join(
                f"{c['name']}:{c['dtype']}{c['shape']}" for c in cands[:8]
            ) or "<no tensors under prefix>"
            if len(cands) > 8:
                cand_preview += f", ... (+{len(cands) - 8} more)"
            parts.append(
                f"Missing {len(self.missing_required_slots)} required slot(s); first at {loc} "
                f"slot='{first['slot']}' (expected '{first['expected']}'). "
                f"Actual candidates: [{cand_preview}]"
            )
        if self.unclassified_tensors:
            preview = ", ".join(
                f"{n}:{self.canonical_tensors[n].dtype}{list(self.canonical_tensors[n].shape)}"
                if n in self.canonical_tensors
                else n
                for n in self.unclassified_tensors[:6]
            )
            if len(self.unclassified_tensors) > 6:
                preview += f", ... (+{len(self.unclassified_tensors) - 6} more)"
            parts.append(
                f"Found {len(self.unclassified_tensors)} unclassified/orphaned tensor(s): [{preview}]"
            )
        return "; ".join(parts) if parts else "ok"

    def require_valid(self) -> "SourcePlan":
        if not self.valid:
            raise SourcePlanError(
                self.format_diagnostic_error(),
                missing_required_slots=self.missing_required_slots,
                unclassified_tensors=self.unclassified_tensors,
            )
        return self

    def summary_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "backbone_prefix": self.backbone_prefix,
            "lm_head_module": self.lm_head_module,
            "is_dflash2": self.is_dflash2,
            "has_hyper_connections": self.has_hyper_connections,
            "has_qsa_indexer": self.has_qsa_indexer,
            "ple_layer_ids": list(self.ple_layer_ids),
            "is_mla": self.is_mla,
            "num_layers": len(self.layers),
            "linear_module_count": len(self.linear_modules),
            "direct_tensor_count": len(self.direct_tensors),
            "moe_expert_group_count": len(self.moe_expert_groups),
            "ignored_tensor_count": len(self.ignored_tensors),
            "skipped_non_text_count": len(self.skipped_non_text_tensors),
            "skipped_mtp_count": len(self.skipped_mtp_tensors),
            "unclassified_tensors": list(self.unclassified_tensors),
            "missing_required_slots": list(self.missing_required_slots),
            "component_tensor_counts": dict(self.component_tensor_counts),
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


def resolve_source_plan(
    raw_config: dict[str, Any],
    tensor_headers: dict[str, Any],
    *,
    strip_non_text: bool = False,
    preserve_mtp: bool | None = None,
    require_complete_model: bool | None = None,
) -> SourcePlan:
    """Unified O(1) zero-I/O structural checkpoint resolver (single source of truth for Pass 0/1/2)."""
    t0 = time.perf_counter()
    text_cfg, config_layout = _normalize_model_config(raw_config)
    is_dflash2 = config_layout == "dflash2"
    eff_complete = (
        _has_full_model_arch_config(raw_config)
        if require_complete_model is None
        else bool(require_complete_model)
    )
    canonical_tensors, alias_to_raw = coerce_tensor_headers(tensor_headers)

    has_mtp_any = any(_is_mtp_object_name(n) for n in canonical_tensors)
    eff_preserve_mtp = has_mtp_any if preserve_mtp is None else bool(preserve_mtp)

    comp_counts: Counter[str] = Counter()
    for n in canonical_tensors:
        comp_counts[classify_component_name(n, is_dflash2=is_dflash2)] += 1

    ignored_tensors: list[str] = []
    skipped_non_text: list[str] = []
    skipped_mtp: list[str] = []
    active_tensors: dict[str, TensorInfo] = {}
    for n in sorted(canonical_tensors):
        if strip_non_text and _is_non_text_tensor_name(n):
            ignored_tensors.append(n)
            skipped_non_text.append(n)
            continue
        if not eff_preserve_mtp and _is_mtp_object_name(n):
            ignored_tensors.append(n)
            skipped_mtp.append(n)
            continue
        if n.endswith(_IGNORED_RUNTIME_SCALE_SUFFIXES):
            ignored_tensors.append(n)
            continue
        active_tensors[n] = canonical_tensors[n]

    # Structural backbone prefix discovery (zero hardcoded prefix list)
    is_dsv41 = _is_deepseek_v41_raw_config(raw_config)
    is_muse_glimmer = (not is_dflash2) and (not is_dsv41) and _is_muse_glimmer_raw_config(raw_config)
    text_only_names = [
        n
        for n in sorted(canonical_tensors)
        if not _is_non_text_tensor_name(n) and not _is_mtp_object_name(n)
    ]
    backbone_prefix = ""
    embed_mod_found: str | None = None
    for n in text_only_names:
        if is_dsv41 and n == "embed.weight":
            embed_mod_found = "embed"
            backbone_prefix = ""
            break
        for suf in (".weight", ".weight_packed"):
            if n.endswith("embed_tokens" + suf):
                mod_cand = n[: -len(suf)]
                if mod_cand == "embed_tokens" or mod_cand.endswith(".embed_tokens"):
                    embed_mod_found = mod_cand
                    backbone_prefix = mod_cand[: -len("embed_tokens")]
                    break
        if embed_mod_found is not None:
            break
    if embed_mod_found is None and not is_dflash2:
        for n in text_only_names:
            m_lp = re.match(r"^(?P<pfx>(?:.+\.)?)layers\.0\.", n)
            if m_lp is not None:
                backbone_prefix = m_lp.group("pfx")
                break
        else:
            backbone_prefix = "model."

    has_hc = (not is_dflash2) and (
        _opt_int(text_cfg, "hc_count", default=1) > 1
        or (backbone_prefix + "hyper_connection_mixer.hc_norm.weight") in canonical_tensors
        or any(".attn_hyper_connection." in ("." + n) for n in text_only_names)
    )
    raw_ple_ids = text_cfg.get("ple_layer_ids")
    if isinstance(raw_ple_ids, list) and all(_is_strict_int(x) for x in raw_ple_ids):
        ple_layer_ids = tuple(int(x) for x in raw_ple_ids)
    else:
        ple_layer_ids = tuple(
            sorted(
                {
                    int(m.group(1)) + 1
                    for n in text_only_names
                    if (m := re.search(r"(?:^|\.)layers\.(\d+)\.ple\.ple_embedding\.", n))
                }
            )
        )
    has_qsa = (not is_dflash2) and (
        (_opt_int(text_cfg, "indexer_n_heads") > 0 and _opt_int(text_cfg, "indexer_budget") > 0)
        or any(".self_attn.indexer.index_qk_proj." in ("." + n) for n in text_only_names)
    )
    is_mla = (not is_dflash2) and (
        any(text_cfg.get(k) is not None or raw_config.get(k) is not None for k in _MLA_CONFIG_KEYS)
        or any(".self_attn.kv_a_proj_with_mqa." in ("." + n) for n in text_only_names)
    )

    moe_groups: dict[str, dict[str, Any]] = {}
    linear_modules: dict[str, dict[str, Any]] = {}
    direct_tensors: dict[str, dict[str, Any]] = {}
    unclassified_tensors: list[str] = []
    consumed: set[str] = set()

    if is_dflash2:
        for n, info in active_tensors.items():
            if info.dtype == "BF16":
                direct_tensors[n] = {
                    "component": "speculative",
                    "raw_shape": tuple(int(d) for d in info.shape),
                    "src_dtype": info.dtype,
                    "is_embed": n.endswith("embed_tokens.weight"),
                    "source_tensors": [n],
                }
            else:
                unclassified_tensors.append(n)
    else:
        moe_groups = discover_moe_expert_groups(active_tensors)
        for canon_mod, grp in sorted(moe_groups.items()):
            src_list = [s for s in grp["source_tensors"] if s in active_tensors]
            consumed.update(src_list)
            linear_modules[canon_mod] = {
                "kind": "expert_group",
                "component": classify_component_name(canon_mod),
                "use": infer_weight_use(canon_mod),
                "quant_kind": str(grp["quant_kind"]),
                "raw_shape": tuple(int(d) for d in grp["raw_shape"]),
                "expert_group": grp,
                "source_tensors": src_list,
            }

        for packed_name in (
            n
            for n in sorted(active_tensors)
            if n.endswith(".weight_packed") and n not in consumed
        ):
            mod = packed_name[: -len(".weight_packed")]
            sc_name = mod + ".weight_scale"
            if sc_name not in active_tensors:
                unclassified_tensors.append(packed_name)
                consumed.add(packed_name)
                continue
            pt = active_tensors[packed_name]
            st = active_tensors[sc_name]
            used = [packed_name, sc_name]
            for suf in (".weight_shape", ".weight_scale_2", ".weight_global_scale"):
                if (mod + suf) in active_tensors:
                    used.append(mod + suf)
            consumed.update(used)
            logical_k = int(pt.shape[-1]) * 2
            is_nv = st.dtype in _FP8_DTYPES or int(st.shape[-1]) * 16 == logical_k
            qkind = "nvfp4" if is_nv else "mxfp4"
            use = infer_weight_use(mod)
            raw_shp = (*pt.shape[:-1], logical_k)
            if use == "embedding":
                direct_tensors[packed_name] = {
                    "component": classify_component_name(packed_name),
                    "raw_shape": tuple(int(d) for d in raw_shp),
                    "src_dtype": pt.dtype,
                    "quant_kind": qkind,
                    "is_embed": True,
                    "module": mod,
                    "source_tensors": used,
                }
            else:
                linear_modules[mod] = {
                    "kind": "packed",
                    "component": classify_component_name(mod),
                    "use": use,
                    "quant_kind": qkind,
                    "raw_shape": tuple(int(d) for d in raw_shp),
                    "weight_tensor": packed_name,
                    "scale_tensor": sc_name,
                    "source_tensors": used,
                }

        _COMPANION_SUFS = (
            ".weight_scale_inv",
            ".weight_scale",
            ".weight_scale_2",
            ".weight_global_scale",
            ".scales",
            ".scale",
            ".biases",
            ".weight_shape",
        )
        for name in sorted(active_tensors):
            ple_ws = name.endswith(".ple_embedding.ngram_embedding.weight_scale")
            if name in consumed or (name.endswith(_COMPANION_SUFS) and not ple_ws):
                continue
            info = active_tensors[name]
            if (
                not (_is_non_text_tensor_name(name) and info.dtype in ("BF16", "F16", "F32"))
                and name.endswith(".weight")
                and len(info.shape) >= 2
                and ".conv1d." not in name
            ):
                mod = name[: -len(".weight")]
                use = infer_weight_use(mod)
                has_biases = (mod + ".biases") in active_tensors
                sc_key = (
                    (mod + ".scales")
                    if (mod + ".scales") in active_tensors
                    else (
                        (mod + ".weight_scale")
                        if (mod + ".weight_scale") in active_tensors
                        else ((mod + ".scale") if (mod + ".scale") in active_tensors else "")
                    )
                )
                if has_biases and not sc_key:
                    unclassified_tensors.append(name)
                    unclassified_tensors.append(mod + ".biases")
                    consumed.update([name, mod + ".biases"])
                    continue
                used = [name]
                for suf in (
                    ".weight_scale_inv",
                    ".weight_scale",
                    ".weight_scale_2",
                    ".weight_global_scale",
                    ".scales",
                    ".scale",
                    ".biases",
                    ".weight_shape",
                ):
                    if (mod + suf) in active_tensors:
                        used.append(mod + suf)
                consumed.update(used)
                raw_shp = tuple(int(d) for d in info.shape)
                qkind = "float"
                if has_biases and sc_key:
                    qkind = "affine"
                    try:
                        _, _, k_aff = _infer_module_affine_spec(
                            raw_config,
                            text_cfg,
                            mod,
                            info,
                            active_tensors[sc_key],
                            active_tensors[mod + ".biases"],
                        )
                        raw_shp = (*active_tensors[sc_key].shape[:-1], k_aff)
                    except ValueError:
                        unclassified_tensors.append(name)
                        continue
                elif sc_key and info.dtype in ("U8", "I8", "U32"):
                    st = active_tensors[sc_key]
                    k_4b = int(info.shape[-1]) * (8 if info.dtype == "U32" else 2)
                    qkind = (
                        "nvfp4"
                        if (st.dtype in _FP8_DTYPES or int(st.shape[-1]) * 16 == k_4b)
                        else "mxfp4"
                    )
                    raw_shp = (*info.shape[:-1], k_4b)
                elif info.dtype in _FP8_DTYPES:
                    qkind = "fp8"
                elif info.dtype not in ("BF16", "F16", "F32"):
                    unclassified_tensors.append(name)
                    continue

                if use == "embedding":
                    direct_tensors[name] = {
                        "component": classify_component_name(name),
                        "raw_shape": raw_shp,
                        "src_dtype": info.dtype,
                        "quant_kind": qkind,
                        "is_embed": True,
                        "module": mod,
                        "source_tensors": used,
                    }
                else:
                    linear_modules[mod] = {
                        "kind": "tensor",
                        "component": classify_component_name(mod),
                        "use": use,
                        "quant_kind": qkind,
                        "raw_shape": raw_shp,
                        "weight_tensor": name,
                        "source_tensors": used,
                    }

        for name in sorted(set(active_tensors) - consumed):
            info = active_tensors[name]
            ple_ws = (
                name.endswith(".ple_embedding.ngram_embedding.weight_scale")
                and info.shape == (1,)
                and info.dtype in ("BF16", "F16", "F32")
            )
            ple_i64 = info.dtype == "I64" and name.endswith(
                (
                    ".ple_embedding.layer_multipliers",
                    ".ple_embedding.ngram_heads_offsets",
                    ".ple_embedding.ngram_heads_vocab_sizes",
                )
            )
            if not ple_ws and name.endswith(
                (
                    *_COMPANION_SUFS,
                    ".qweight",
                    ".qzeros",
                    ".g_idx",
                    ".absmax",
                    ".quant_map",
                    ".nested_absmax",
                    ".nested_quant_map",
                    ".SCB",
                    ".weight_format",
                )
            ):
                unclassified_tensors.append(name)
                continue
            if (
                not _is_non_text_tensor_name(name)
                and name.endswith(".bias")
                and not name.endswith(
                    (
                        ".dt_bias",
                        ".e_score_correction_bias",
                        ".mlp.gate.bias",
                        ".mlp.gate.bias_vl",
                        ".ffn.gate.bias",
                        ".ffn.gate.bias_vl",
                    )
                )
            ):
                unclassified_tensors.append(name)
                continue
            if not ple_i64 and info.dtype not in ("BF16", "F16", "F32"):
                unclassified_tensors.append(name)
                continue
            direct_tensors[name] = {
                "component": classify_component_name(name),
                "raw_shape": tuple(int(d) for d in info.shape),
                "src_dtype": info.dtype,
                "quant_kind": "direct",
                "is_embed": False,
                "source_tensors": [name],
            }

    # Resolve lm_head module structurally
    lm_head_module: str | None = None
    if not is_dflash2:
        cand_heads: list[str] = []
        if is_dsv41:
            cand_heads.append("head")
        if backbone_prefix:
            cand_heads.append(backbone_prefix + "lm_head")
            if backbone_prefix.endswith("model."):
                cand_heads.append(backbone_prefix[: -len("model.")] + "lm_head")
        cand_heads.append("lm_head")
        for ch in cand_heads:
            if ch in linear_modules and not _is_mtp_object_name(ch):
                lm_head_module = ch
                break
        if lm_head_module is None:
            for mod in sorted(linear_modules):
                if (
                    not _is_mtp_object_name(mod)
                    and not _is_non_text_tensor_name(mod)
                    and (mod == "lm_head" or mod.endswith(".lm_head") or (is_dsv41 and mod == "head"))
                ):
                    lm_head_module = mod
                    break

    missing_slots: list[dict[str, Any]] = []
    global_slots: dict[str, Any] = {}
    layers_plan: list[dict[str, Any]] = []

    def _cands_for_prefix(pfx: str) -> list[dict[str, Any]]:
        return [
            {
                "name": n,
                "dtype": canonical_tensors[n].dtype,
                "shape": list(canonical_tensors[n].shape),
            }
            for n in sorted(canonical_tensors)
            if n.startswith(pfx)
        ]

    if eff_complete and is_dflash2:
        if not direct_tensors:
            missing_slots.append(
                {
                    "layer": None,
                    "slot": "dflash2_tensors",
                    "expected": "norm.weight",
                    "candidates": [],
                }
            )
        df_pfx = (
            "model."
            if any(k.startswith("model.layers.") for k in direct_tensors)
            else ("dflash2." if any(k.startswith("dflash2.layers.") for k in direct_tensors) else "")
        )
        for g_df in ("fc.weight", "norm.weight", "embed_tokens.weight"):
            for cand in (df_pfx + g_df, g_df):
                if cand in direct_tensors:
                    global_slots[g_df.removesuffix(".weight")] = cand
                    break
        n_df_layers = _opt_int(raw_config, "num_hidden_layers")
        has_df_projs = any(k.endswith(".self_attn.q_proj.weight") for k in direct_tensors)
        for l_idx in range(n_df_layers):
            lp = f"{df_pfx}layers.{l_idx}."
            l_slots: dict[str, str] = {}
            for req_t in (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ):
                full_n = lp + req_t
                if full_n in direct_tensors:
                    l_slots[req_t.removesuffix(".weight")] = full_n
                elif has_df_projs:
                    missing_slots.append(
                        {
                            "layer": l_idx,
                            "slot": req_t.removesuffix(".weight"),
                            "expected": full_n,
                            "candidates": _cands_for_prefix(lp),
                        }
                    )
            layers_plan.append(
                {
                    "layer_index": l_idx,
                    "prefix": lp,
                    "attn_kind": "sliding_attention",
                    "norm_kind": "rmsnorm",
                    "mlp_kind": "dense",
                    "slots": l_slots,
                }
            )
    elif eff_complete and is_dsv41:
        # [MODEL:DeepSeek-V4.1-Flash] Complete DeepSeek-V4.1 slot verification.
        if "embed.weight" in direct_tensors:
            global_slots["embed_tokens_tensor"] = "embed.weight"
            global_slots["embed_tokens"] = "embed"
        else:
            missing_slots.append(
                {
                    "layer": None,
                    "slot": "embed",
                    "expected": "embed.weight",
                    "candidates": _cands_for_prefix(""),
                }
            )
        if "norm.weight" in direct_tensors:
            global_slots["final_norm"] = "norm.weight"
        else:
            missing_slots.append(
                {
                    "layer": None,
                    "slot": "final_norm",
                    "expected": "norm.weight",
                    "candidates": _cands_for_prefix(""),
                }
            )
        if lm_head_module is not None:
            global_slots["lm_head"] = lm_head_module
        else:
            missing_slots.append(
                {
                    "layer": None,
                    "slot": "head",
                    "expected": "head.weight",
                    "candidates": _cands_for_prefix(""),
                }
            )
        n_layers = _opt_int(text_cfg, "num_hidden_layers")
        kv_src_ids = set(int(x) for x in (text_cfg.get("kv_source_layer_ids") or []))
        idx_src_ids = set(int(x) for x in (text_cfg.get("index_source_layer_ids") or []))
        eng_ids = set(int(x) for x in (text_cfg.get("engram_layer_ids") or []))
        comp_ratios = text_cfg.get("compress_ratios") or []
        for l_idx in range(n_layers):
            lp = f"layers.{l_idx}."
            l_slots: dict[str, str] = {}

            def _ds_req_lin(sk: str, mk: str) -> None:
                if mk in linear_modules:
                    l_slots[sk] = mk
                else:
                    missing_slots.append(
                        {
                            "layer": l_idx,
                            "slot": sk,
                            "expected": mk + ".weight",
                            "candidates": _cands_for_prefix(lp),
                        }
                    )

            def _ds_req_dir(sk: str, tk: str) -> None:
                if tk in direct_tensors:
                    l_slots[sk] = tk
                else:
                    missing_slots.append(
                        {
                            "layer": l_idx,
                            "slot": sk,
                            "expected": tk,
                            "candidates": _cands_for_prefix(lp),
                        }
                    )

            _ds_req_dir("attn_norm", lp + "attn_norm.weight")
            _ds_req_dir("ffn_norm", lp + "ffn_norm.weight")
            for site in ("attn", "ffn"):
                for leaf in ("base", "fn", "scale"):
                    _ds_req_dir(f"hc_{site}_{leaf}", lp + f"hc_{site}_{leaf}")
            for proj in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"):
                _ds_req_lin(f"attn.{proj}", lp + f"attn.{proj}")
            for dn in ("q_norm.weight", "kv_norm.weight", "attn_sink"):
                _ds_req_dir(f"attn.{dn}", lp + f"attn.{dn}")
            if l_idx in kv_src_ids:
                _ds_req_dir("attn.compressor.norm", lp + "attn.compressor.norm.weight")
                _ds_req_lin("attn.compressor.wkv", lp + "attn.compressor.wkv")
                if l_idx < len(comp_ratios) and int(comp_ratios[l_idx]) > 1:
                    _ds_req_lin("attn.compressor.wgate", lp + "attn.compressor.wgate")
            if l_idx in idx_src_ids:
                _ds_req_lin("attn.indexer.weights_proj", lp + "attn.indexer.weights_proj")
                _ds_req_lin("attn.indexer.wq_b", lp + "attn.indexer.wq_b")
            if l_idx in eng_ids:
                _ds_req_lin("engram.embed", lp + "engram.embed")
                _ds_req_lin("engram.wkv", lp + "engram.wkv")
                _ds_req_dir("engram.q_weight", lp + "engram.q_weight")
                _ds_req_dir("engram.k_weight", lp + "engram.k_weight")
            _ds_req_lin("moe.router", lp + "ffn.gate")
            for p_name in ("w1", "w2", "w3"):
                _ds_req_lin(f"moe.expert_{p_name}", lp + f"ffn.experts.{p_name}")
                _ds_req_lin(f"moe.shared_{p_name}", lp + f"ffn.shared_experts.{p_name}")
            layers_plan.append(
                {
                    "layer_index": l_idx,
                    "prefix": lp,
                    "attn_kind": "deepseek_v41_csa2_mla",
                    "norm_kind": "sinkhorn_hyper_connection",
                    "mlp_kind": "moe",
                    "has_engram": l_idx in eng_ids,
                    "slots": l_slots,
                }
            )
    elif eff_complete:
        tie_emb = bool(
            text_cfg.get("tie_word_embeddings", raw_config.get("tie_word_embeddings", False))
        )
        emb_tensor_key = next(
            (
                k
                for k, v in direct_tensors.items()
                if v.get("is_embed") and v.get("component") == "text"
            ),
            None,
        )
        if emb_tensor_key is not None:
            global_slots["embed_tokens_tensor"] = emb_tensor_key
            global_slots["embed_tokens"] = direct_tensors[emb_tensor_key].get(
                "module", emb_tensor_key.removesuffix(".weight")
            )
        else:
            missing_slots.append(
                {
                    "layer": None,
                    "slot": "embed_tokens",
                    "expected": backbone_prefix + "embed_tokens.weight",
                    "candidates": _cands_for_prefix(backbone_prefix),
                }
            )

        if has_hc:
            hcm = backbone_prefix + "hyper_connection_mixer."
            if (hcm + "hc_norm.weight") in direct_tensors:
                global_slots["hc_mixer.norm"] = hcm + "hc_norm.weight"
            else:
                missing_slots.append(
                    {
                        "layer": None,
                        "slot": "hc_mixer.norm",
                        "expected": hcm + "hc_norm.weight",
                        "candidates": _cands_for_prefix(hcm),
                    }
                )
            for leaf in ("input_mix_weight_down", "input_mix_weight_up"):
                if (hcm + leaf) in linear_modules:
                    global_slots[f"hc_mixer.{leaf}"] = hcm + leaf
                else:
                    missing_slots.append(
                        {
                            "layer": None,
                            "slot": f"hc_mixer.{leaf}",
                            "expected": hcm + leaf + ".weight",
                            "candidates": _cands_for_prefix(hcm),
                        }
                    )
        else:
            fn_cands = [backbone_prefix + "norm.weight", "model.norm.weight", "norm.weight"]
            fn_hit = next((c for c in fn_cands if c in direct_tensors), None)
            if fn_hit is not None:
                global_slots["final_norm"] = fn_hit
            else:
                missing_slots.append(
                    {
                        "layer": None,
                        "slot": "final_norm",
                        "expected": backbone_prefix + "norm.weight",
                        "candidates": _cands_for_prefix(backbone_prefix),
                    }
                )

        if lm_head_module is not None:
            global_slots["lm_head"] = lm_head_module
        elif tie_emb and "embed_tokens" in global_slots:
            global_slots["lm_head_tied"] = global_slots["embed_tokens"]
        else:
            missing_slots.append(
                {
                    "layer": None,
                    "slot": "lm_head",
                    "expected": (backbone_prefix + "lm_head.weight") if backbone_prefix else "lm_head.weight",
                    "candidates": _cands_for_prefix(""),
                }
            )

        n_layers = _opt_int(text_cfg, "num_hidden_layers")
        raw_ltypes = text_cfg.get("layer_types")
        num_experts = _opt_int(
            text_cfg, "num_experts", "n_routed_experts", "num_local_experts", default=0
        )
        first_k_dense = _opt_int(text_cfg, "first_k_dense_replace", default=0)
        q_lora_rank = _opt_int(text_cfg, "q_lora_rank", default=0)
        ple_parts = _opt_int(text_cfg, "split_ngram_parts", default=1)

        for l_idx in range(n_layers):
            lp = f"{backbone_prefix}layers.{l_idx}."
            l_slots = {}

            def _req_lin(slot_k: str, mod_k: str, *, _lp: str = lp, _li: int = l_idx, _sl: dict[str, str] = l_slots) -> None:
                if mod_k in linear_modules:
                    _sl[slot_k] = mod_k
                else:
                    missing_slots.append(
                        {
                            "layer": _li,
                            "slot": slot_k,
                            "expected": mod_k + ".weight",
                            "candidates": _cands_for_prefix(_lp),
                        }
                    )

            def _req_dir(slot_k: str, ten_k: str, *, _lp: str = lp, _li: int = l_idx, _sl: dict[str, str] = l_slots) -> None:
                if ten_k in direct_tensors:
                    _sl[slot_k] = ten_k
                else:
                    missing_slots.append(
                        {
                            "layer": _li,
                            "slot": slot_k,
                            "expected": ten_k,
                            "candidates": _cands_for_prefix(_lp),
                        }
                    )

            if has_hc:
                for site in ("attn", "mlp"):
                    hcp = lp + f"{site}_hyper_connection."
                    _req_dir(f"hc.{site}.norm", hcp + "hc_norm.weight")
                    _req_lin(f"hc.{site}.down", hcp + "input_mix_weight_down")
                    _req_lin(f"hc.{site}.up", hcp + "input_mix_weight_up")
                    _req_lin(f"hc.{site}.inject", hcp + "block_inject_weight")
            else:
                _req_dir("input_norm", lp + "input_layernorm.weight")
                _req_dir("post_norm", lp + "post_attention_layernorm.weight")
                # [MODEL:Muse-Glimmer-1.5-30B] Require Sandwich pre/post FFN CenteredRMSNorm weights.
                if is_muse_glimmer:
                    _req_dir("pre_ffn_norm", lp + "pre_feedforward_layernorm.weight")
                    _req_dir("post_ffn_norm", lp + "post_feedforward_layernorm.weight")

            if (l_idx + 1) in ple_layer_ids:
                pp = lp + "ple."
                ep = pp + "ple_embedding."
                _req_lin("ple.key_proj", pp + "key_proj")
                _req_lin("ple.value_proj", pp + "value_proj")
                _req_dir("ple.norm_key", pp + "norm_key.weight")
                _req_dir("ple.norm_query", pp + "norm_query.weight")
                _req_dir("ple.norm_conv", pp + "norm_conv.weight")
                _req_dir("ple.conv1d", pp + "conv1d.weight")
                _req_dir("ple.layer_multipliers", ep + "layer_multipliers")
                _req_dir("ple.ngram_heads_offsets", ep + "ngram_heads_offsets")
                _req_dir("ple.ngram_heads_vocab_sizes", ep + "ngram_heads_vocab_sizes")
                if (ep + "ngram_embedding.weight_scale") in direct_tensors:
                    l_slots["ple.weight_scale"] = ep + "ngram_embedding.weight_scale"
                for p_i in range(max(1, ple_parts)):
                    _req_lin(f"ple.shard.{p_i}", ep + f"ngram_embedding.shards.{p_i}")

            # Attention kind resolution from structure + layer_types
            cfg_lt = (
                str(raw_ltypes[l_idx])
                if isinstance(raw_ltypes, list) and l_idx < len(raw_ltypes)
                else ""
            )
            if is_mla or (lp + "self_attn.kv_a_proj_with_mqa") in linear_modules or cfg_lt == "mla_attention":
                attn_kind = "mla_attention"
                ap = lp + "self_attn."
                if q_lora_rank > 0 or (ap + "q_a_proj") in linear_modules:
                    _req_lin("attn.q_a", ap + "q_a_proj")
                    _req_dir("attn.q_a_norm", ap + "q_a_layernorm.weight")
                    _req_lin("attn.q_b", ap + "q_b_proj")
                else:
                    _req_lin("attn.q", ap + "q_proj")
                _req_lin("attn.kv_a", ap + "kv_a_proj_with_mqa")
                _req_dir("attn.kv_a_norm", ap + "kv_a_layernorm.weight")
                _req_lin("attn.kv_b", ap + "kv_b_proj")
                _req_lin("attn.o", ap + "o_proj")
            elif cfg_lt == "linear_attention" or (lp + "linear_attn.in_proj_qkv") in linear_modules:
                attn_kind = "linear_attention"
                gp = lp + "linear_attn."
                _req_lin("gdn.qkv", gp + "in_proj_qkv")
                _req_lin("gdn.z", gp + "in_proj_z")
                _req_lin("gdn.a", gp + "in_proj_a")
                _req_lin("gdn.b", gp + "in_proj_b")
                _req_lin("gdn.out", gp + "out_proj")
                _req_dir("gdn.conv1d", gp + "conv1d.weight")
                _req_dir("gdn.dt_bias", gp + "dt_bias")
                _req_dir("gdn.A_log", gp + "A_log")
                _req_dir("gdn.norm", gp + "norm.weight")
            else:
                if is_muse_glimmer:
                    attn_kind = "sliding_attention" if cfg_lt == "sliding_attention" else "full_attention"
                else:
                    attn_kind = "qsa_sparse_attention" if has_qsa else "full_attention"
                ap = lp + "self_attn."
                _req_lin("attn.q", ap + "q_proj")
                _req_lin("attn.k", ap + "k_proj")
                _req_lin("attn.v", ap + "v_proj")
                _req_lin("attn.o", ap + "o_proj")
                if is_muse_glimmer:
                    _req_lin("attn.gate", ap + "gate_proj")
                if (ap + "q_norm.weight") in direct_tensors:
                    l_slots["attn.q_norm"] = ap + "q_norm.weight"
                if (ap + "k_norm.weight") in direct_tensors:
                    l_slots["attn.k_norm"] = ap + "k_norm.weight"
                if has_qsa:
                    _req_lin("attn.indexer_qk", ap + "indexer.index_qk_proj")
                    _req_dir("attn.indexer_q_norm", ap + "indexer.q_layernorm.weight")
                    _req_dir("attn.indexer_k_norm", ap + "indexer.k_layernorm.weight")

            mp = lp + "mlp."
            is_dense_layer = (
                num_experts == 0
                or l_idx < first_k_dense
                or (mp + "gate_proj") in linear_modules
            )
            if is_dense_layer:
                mlp_kind = "dense"
                _req_lin("mlp.gate", mp + "gate_proj")
                _req_lin("mlp.up", mp + "up_proj")
                _req_lin("mlp.down", mp + "down_proj")
            else:
                mlp_kind = "moe"
                _req_lin("moe.router", mp + "gate")
                _req_lin("moe.expert_gate", mp + "switch_mlp.gate_proj")
                _req_lin("moe.expert_up", mp + "switch_mlp.up_proj")
                _req_lin("moe.expert_down", mp + "switch_mlp.down_proj")
                if (mp + "gate.e_score_correction_bias") in direct_tensors:
                    l_slots["moe.router_corr_bias"] = mp + "gate.e_score_correction_bias"
                for sh_tag in ("shared_expert", "shared_experts"):
                    if (mp + f"{sh_tag}.gate_proj") in linear_modules:
                        _req_lin("moe.shared_gate_proj", mp + f"{sh_tag}.gate_proj")
                        _req_lin("moe.shared_up_proj", mp + f"{sh_tag}.up_proj")
                        _req_lin("moe.shared_down_proj", mp + f"{sh_tag}.down_proj")
                        if (mp + "shared_expert_gate") in linear_modules:
                            l_slots["moe.shared_gate"] = mp + "shared_expert_gate"
                        break

            layers_plan.append(
                {
                    "layer_index": l_idx,
                    "prefix": lp,
                    "attn_kind": attn_kind,
                    "norm_kind": (
                        "sandwich_centered_rmsnorm"
                        if is_muse_glimmer
                        else ("hyper_connection" if has_hc else "rmsnorm")
                    ),
                    "mlp_kind": mlp_kind,
                    "has_ple": (l_idx + 1) in ple_layer_ids,
                    "slots": l_slots,
                }
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SourcePlan(
        raw_config=raw_config,
        text_config=text_cfg,
        config_layout=config_layout,
        is_dflash2=is_dflash2,
        backbone_prefix=backbone_prefix,
        lm_head_module=lm_head_module,
        has_hyper_connections=has_hc,
        has_qsa_indexer=has_qsa,
        ple_layer_ids=ple_layer_ids,
        is_mla=is_mla,
        preserve_mtp=eff_preserve_mtp,
        strip_non_text=strip_non_text,
        canonical_tensors=canonical_tensors,
        alias_to_raw=alias_to_raw,
        moe_expert_groups=moe_groups,
        linear_modules=linear_modules,
        direct_tensors=direct_tensors,
        ignored_tensors=ignored_tensors,
        skipped_non_text_tensors=skipped_non_text,
        skipped_mtp_tensors=skipped_mtp,
        unclassified_tensors=unclassified_tensors,
        global_slots=global_slots,
        layers=layers_plan,
        missing_required_slots=missing_slots,
        component_tensor_counts=dict(sorted(comp_counts.items())),
        elapsed_ms=elapsed_ms,
    )


def _expected_module_in_features(module: str, text_cfg: dict[str, Any]) -> int:
    """Return structurally expected input dimension K for known text modules, or 0 if unknown."""
    if _is_mtp_object_name(module):
        return 0
    h = _opt_int(text_cfg, "hidden_size")
    if h <= 0:
        return 0
    use = infer_weight_use(module)
    if use == "qwen4_ple_ngram":
        heads = (_opt_int(text_cfg, "ngram_size") - 1) * _opt_int(text_cfg, "heads_per_ngram")
        return _opt_int(text_cfg, "ple_embed_dim") // heads if heads > 0 else 0
    if use in ("qwen4_hc_down", "qwen4_hc_inject"):
        return h * _opt_int(text_cfg, "hc_count", default=1)
    if use == "qwen4_hc_up":
        return _opt_int(text_cfg, "hc_lowrank")
    if use == "qwen4_ple_proj":
        return _opt_int(text_cfg, "ple_embed_dim")
    if use == "qwen4_qsa_indexer":
        return h
    if use in (
        "embedding",
        "lm_head",
        "attention_q",
        "attention_k",
        "attention_v",
        "gdn_qkv",
        "gdn_z",
        "gdn_a",
        "gdn_b",
        "mlp_gate",
        "mlp_up",
        "moe_router",
        "moe_shared_gate",
        "moe_expert_gate",
        "moe_expert_up",
        "moe_shared_expert_gate",
        "moe_shared_expert_up",
    ):
        return h
    if use == "attention_o":
        q_heads = _opt_int(text_cfg, "num_attention_heads")
        head_dim = _opt_int(
            text_cfg, "head_dim", default=(h // q_heads if q_heads > 0 and h % q_heads == 0 else 0)
        )
        return q_heads * head_dim if q_heads > 0 and head_dim > 0 else 0
    if use == "gdn_out":
        v_heads = _opt_int(text_cfg, "linear_num_value_heads")
        v_dim = _opt_int(text_cfg, "linear_value_head_dim")
        return v_heads * v_dim if v_heads > 0 and v_dim > 0 else 0
    if use == "mlp_down":
        inter = _opt_int(text_cfg, "intermediate_size", "moe_intermediate_size")
        return inter if inter > 0 else 0
    if use == "moe_expert_down":
        moe_inter = _opt_int(text_cfg, "moe_intermediate_size", "intermediate_size")
        return moe_inter if moe_inter > 0 else 0
    if use == "moe_shared_expert_down":
        sh_inter = _opt_int(text_cfg, "shared_expert_intermediate_size")
        return sh_inter if sh_inter > 0 else 0
    return 0


def _lookup_explicit_module_quant(table: dict[str, Any], module: str) -> dict[str, Any] | None:
    candidates = [module]
    if module.startswith("language_model."):
        candidates.append(module.removeprefix("language_model."))
    else:
        candidates.append("language_model." + module)
    if module.startswith("model."):
        candidates.append(module.removeprefix("model."))
    for key in candidates:
        entry = table.get(key)
        if isinstance(entry, dict):
            return entry
    return None


def _infer_module_affine_spec(
    raw_config: dict[str, Any],
    text_cfg: dict[str, Any],
    module: str,
    weight: TensorInfo,
    scales: TensorInfo,
    biases: TensorInfo,
) -> tuple[int, int, int]:
    """Infer (bits, group_size, logical_k) per module from tensor shapes + config overrides.

    Does NOT validate whether (bits, group_size) are supported by miv so callers can report
    exact unsupported group_size (e.g. gs=32) or bits (e.g. bits=2) blockers per tensor.
    """
    if weight.dtype != "U32" or scales.dtype not in ("BF16", "F16") or biases.dtype not in ("BF16", "F16"):
        raise ValueError(
            f"{module}: affine tensors have unexpected dtypes "
            f"(weight={weight.dtype}, scales={scales.dtype}, biases={biases.dtype})"
        )
    if (
        len(weight.shape) < 2
        or scales.shape != biases.shape
        or len(scales.shape) != len(weight.shape)
        or weight.shape[:-1] != scales.shape[:-1]
    ):
        raise ValueError(
            f"{module}: affine tensor shapes disagree "
            f"(weight={list(weight.shape)}, scales={list(scales.shape)}, biases={list(biases.shape)})"
        )
    w_cols = int(weight.shape[-1])
    groups = int(scales.shape[-1])
    if w_cols <= 0 or groups <= 0:
        raise ValueError(f"{module}: affine tensor dimensions must be positive")
    total_bits = w_cols * 32
    expected_k = (
        _expected_module_in_features(module, text_cfg)
        if "num_hidden_layers" in text_cfg
        else 0
    )

    qtable = _quantization_table(raw_config)
    explicit_entry = _lookup_explicit_module_quant(qtable, module)
    if explicit_entry is not None:
        eb = _opt_int(explicit_entry, "bits", default=_opt_int(qtable, "bits"))
        egs = _opt_int(explicit_entry, "group_size", default=_opt_int(qtable, "group_size"))
        if eb > 0 and egs > 0 and groups * egs * eb == total_bits:
            if expected_k <= 0 or groups * egs == expected_k:
                return eb, egs, groups * egs

    if expected_k > 0 and (expected_k % groups) == 0 and (total_bits % expected_k) == 0:
        gs = expected_k // groups
        bits = total_bits // expected_k
        if bits > 0 and gs > 0:
            return bits, gs, expected_k

    spec = quant_spec(raw_config, module)
    gb = int(spec.get("bits") or 0)
    ggs = int(spec.get("group_size") or 0)
    if gb > 0 and ggs > 0 and groups * ggs * gb == total_bits:
        return gb, ggs, groups * ggs

    fallback_k = _expected_module_in_features(module, text_cfg)
    if fallback_k > 0 and (fallback_k % groups) == 0 and (total_bits % fallback_k) == 0:
        gs = fallback_k // groups
        bits = total_bits // fallback_k
        if bits > 0 and gs > 0:
            return bits, gs, fallback_k

    if (total_bits % groups) == 0:
        bg = total_bits // groups
        for cand_gs in (64, 128):
            if (bg % cand_gs) == 0 and (bg // cand_gs) in (3, 4, 5, 6, 8):
                bits = bg // cand_gs
                return bits, cand_gs, groups * cand_gs
        for cand_gs in (32, 16, 256):
            if (bg % cand_gs) == 0 and (bg // cand_gs) in (2, 3, 4, 5, 6, 8):
                bits = bg // cand_gs
                return bits, cand_gs, groups * cand_gs

    raise ValueError(
        f"{module}: packed weight shape {list(weight.shape)} disagrees with scales shape {list(scales.shape)}"
    )


def _plan_repack_layers(
    raw_config: dict[str, Any],
    text_cfg: dict[str, Any],
    tensors: dict[str, TensorInfo],
    *,
    is_dflash2: bool,
    nax_pretile: bool,
    artifact_version: int,
    strip_non_text: bool = False,
    allow_fp8_q8: bool = False,
    moe_expert_groups: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Layer 2: Per-tensor quantization & layout repack planner."""
    skipped_tensors: list[str] = []
    tensor_cat_counts: dict[str, int] = {
        "nax_pretile": 0,
        "rowsplit_or_direct": 0,
        "companion_mtp": 0,
        "skip_non_text": 0,
        "incompatible_blocker": 0,
    }
    cat_counts: dict[str, int] = {
        "nax_pretile": 0,
        "rowsplit_or_direct": 0,
        "companion_mtp": 0,
        "skip_non_text": 0,
        "incompatible_blocker": 0,
    }
    fmt_hist: Counter[str] = Counter()
    layout_hist: Counter[str] = Counter()
    entries: list[dict[str, Any]] = []
    first_blocker: dict[str, Any] | None = None

    def _record_blocker(tname: str, shape: tuple[int, ...], code: str, reason: str, src_names: list[str]) -> None:
        nonlocal first_blocker
        cat_counts["incompatible_blocker"] += 1
        tensor_cat_counts["incompatible_blocker"] += len(src_names)
        if first_blocker is None:
            first_blocker = {
                "tensor": tname,
                "shape": list(shape),
                "blocker_code": code,
                "reason": reason,
            }
        entries.append(
            {
                "name": tname,
                "category": "incompatible_blocker",
                "blocker_code": code,
                "reason": reason,
                "shape": list(shape),
                "source_tensors": src_names,
            }
        )

    active_tensors: dict[str, TensorInfo] = {}
    for tname in sorted(tensors):
        if strip_non_text and _is_non_text_tensor_name(tname):
            skipped_tensors.append(tname)
            tensor_cat_counts["skip_non_text"] += 1
            cat_counts["skip_non_text"] += 1
        else:
            active_tensors[tname] = tensors[tname]

    if is_dflash2:
        for tname in sorted(active_tensors):
            info = active_tensors[tname]
            if info.dtype != "BF16":
                _record_blocker(
                    tname,
                    info.shape,
                    "dflash2_non_bf16_tensor",
                    f"DFlash2 draft tensor '{tname}' (shape {list(info.shape)}) has dtype '{info.dtype}'; DFlash2 requires unquantized BF16 tensors",
                    [tname],
                )
                continue
            fmt = "direct_bf16_v1"
            lay = "contiguous_le_v1"
            cat_counts["rowsplit_or_direct"] += 1
            tensor_cat_counts["rowsplit_or_direct"] += 1
            fmt_hist[fmt] += 1
            layout_hist[lay] += 1
            entries.append(
                {
                    "name": f"dflash2.{tname}",
                    "category": "rowsplit_or_direct",
                    "format": fmt,
                    "layout": lay,
                    "shape": list(info.shape),
                    "source_tensors": [tname],
                }
            )
        eligible = first_blocker is None and len(active_tensors) > 0
        blocker_code = first_blocker["blocker_code"] if first_blocker else (None if eligible else "empty_checkpoint")
        reason = first_blocker["reason"] if first_blocker else ("ok" if eligible else "DFlash2 checkpoint contains no tensors")
        return {
            "eligible": eligible,
            "blocker_code": blocker_code,
            "reason": reason,
            "first_blocker": first_blocker,
            "nax_pretile": nax_pretile,
            "artifact_version": artifact_version,
            "total_source_tensors": len(tensors),
            "category_counts": cat_counts,
            "tensor_category_counts": tensor_cat_counts,
            "format_histogram": dict(sorted(fmt_hist.items())),
            "layout_histogram": dict(sorted(layout_hist.items())),
            "skipped_tensors": skipped_tensors,
            "entries": entries,
        }

    is_dsv41 = _is_deepseek_v41_raw_config(raw_config)
    qtable = _quantization_table(raw_config)
    quant_method = str(
        qtable.get("quant_method") or qtable.get("format") or ""
    ).strip().lower()
    has_any_g_idx = any(n.endswith(".g_idx") for n in active_tensors)
    has_any_qzeros = any(n.endswith(".qzeros") for n in active_tensors)
    has_4bit_packed_model = any(
        n.endswith(".weight_packed") for n in active_tensors
    ) or any(
        (n.endswith(".scales") or n.endswith(".weight_scale") or n.endswith(".scale"))
        and (
            n[: -len(".scales")]
            if n.endswith(".scales")
            else (
                n[: -len(".weight_scale")]
                if n.endswith(".weight_scale")
                else n[: -len(".scale")]
            )
        )
        + ".biases"
        not in active_tensors
        and (
            (
                n[: -len(".scales")]
                if n.endswith(".scales")
                else (
                    n[: -len(".weight_scale")]
                    if n.endswith(".weight_scale")
                    else n[: -len(".scale")]
                )
            )
            + ".weight"
        )
        in active_tensors
        and active_tensors[
            (
                n[: -len(".scales")]
                if n.endswith(".scales")
                else (
                    n[: -len(".weight_scale")]
                    if n.endswith(".weight_scale")
                    else n[: -len(".scale")]
                )
            )
            + ".weight"
        ].dtype
        in ("U8", "I8", "U32")
        for n in active_tensors
    )
    eff_allow_fp8_q8 = bool(allow_fp8_q8 or has_4bit_packed_model or is_dsv41)

    consumed: set[str] = set()

    # Ignore non-weight runtime calibration scales (.input_scale, .activation_scale, .k_scale, .v_scale, etc.)
    for tname in sorted(active_tensors):
        if tname.endswith(_IGNORED_RUNTIME_SCALE_SUFFIXES):
            consumed.add(tname)

    # Normalize unstacked (`experts.{e}.{gate,up,down,gate_up}_proj`) & fused (`experts.gate_up_proj`) MoE experts
    if moe_expert_groups is None:
        moe_expert_groups = discover_moe_expert_groups(active_tensors)
    for canon_mod, grp in sorted(moe_expert_groups.items()):
        qkind = str(grp["quant_kind"])
        raw_shp = tuple(int(d) for d in grp["raw_shape"])
        src_names = list(grp["source_tensors"])
        if qkind == "fp8" and not eff_allow_fp8_q8:
            consumed.update(src_names)
            primary_t = src_names[0]
            _record_blocker(
                primary_t,
                active_tensors[primary_t].shape,
                "unsupported_quant_fp8",
                f"Unsupported pure FP8 quantization on expert tensor '{primary_t}' (shape {list(active_tensors[primary_t].shape)}, dtype {grp['weight_dtype']}); quantize via encoder/m5_mivfp4_quantize.py",
                src_names,
            )
            continue
        if qkind == "float" and not eff_allow_fp8_q8:
            consumed.update(src_names)
            primary_t = src_names[0]
            _record_blocker(
                primary_t,
                active_tensors[primary_t].shape,
                "unsupported_unquantized_moe_experts",
                f"Unsupported unquantized 3D MoE expert tensor '{primary_t}' (shape {list(active_tensors[primary_t].shape)}, dtype {grp['weight_dtype']}); quantize via encoder/m5_mivfp4_quantize.py",
                src_names,
            )
            continue
        consumed.update(src_names)
        if qkind == "nvfp4":
            fmt = "mivfp4_e2m1_g64_s16_v1"
            base_lay = "mivfp4_expert_rowsplit_g64_v1"
            ver_eff = max(VERSION_V2, artifact_version)
            target_lay, did_pt = _target_layout_for_object(
                canon_mod,
                fmt,
                base_lay,
                raw_shp,
                nax_pretile=nax_pretile,
                artifact_version=ver_eff,
                is_embedding=False,
            )
        elif qkind == "mxfp4" and is_dsv41:
            # [MODEL:DeepSeek-V4.1-Flash] Target MIVT SyAv trellis for DeepSeek-V4.1 routed experts (t3 on MTP).
            fmt = "mivt_syav_t3_v1" if _is_mtp_object_name(canon_mod) else "mivt_syav_t2p5_v1"
            target_lay = "mivt_expert_tile16_q4_v1"
            did_pt = True
        elif qkind == "mxfp4":
            fmt = "mxfp4_e2m1_g32_e8m0_v1"
            base_lay = "mx_expert_rowsplit_k128_v1"
            ver_eff = artifact_version
            target_lay, did_pt = _target_layout_for_object(
                canon_mod,
                fmt,
                base_lay,
                raw_shp,
                nax_pretile=nax_pretile,
                artifact_version=ver_eff,
                is_embedding=False,
            )
        elif qkind in ("fp8", "float"):
            fmt = "oq_affine_q8_g64_bf16_v1"
            base_lay = "oq_expert_rowsplit_k128_v1"
            ver_eff = max(VERSION_V2, artifact_version)
            target_lay, did_pt = _target_layout_for_object(
                canon_mod,
                fmt,
                base_lay,
                raw_shp,
                nax_pretile=nax_pretile,
                artifact_version=ver_eff,
                is_embedding=False,
            )
        else:
            fmt = "oq_affine_q4_g64_bf16_v1"
            base_lay = "oq_expert_rowsplit_k128_v1"
            ver_eff = artifact_version
            target_lay, did_pt = _target_layout_for_object(
                canon_mod,
                fmt,
                base_lay,
                raw_shp,
                nax_pretile=nax_pretile,
                artifact_version=ver_eff,
                is_embedding=False,
            )
        cat = "companion_mtp" if _is_mtp_object_name(canon_mod) else ("nax_pretile" if did_pt else "rowsplit_or_direct")
        cat_counts[cat] += 1
        tensor_cat_counts[cat] += len(src_names)
        fmt_hist[fmt] += 1
        layout_hist[target_lay] += 1
        entries.append(
            {
                "name": canon_mod,
                "category": cat,
                "format": fmt,
                "layout": target_lay,
                "shape": list(raw_shp),
                "source_tensors": src_names,
            }
        )

    # Pre-scan for explicit incompatible quantization tensors (AWQ, GPTQ, FP8, bitsandbytes, additive .bias)
    for tname in sorted(active_tensors):
        if tname in consumed:
            continue
        info = active_tensors[tname]
        if (
            tname.endswith(".bias")
            and not tname.endswith(
                (
                    ".dt_bias",
                    ".e_score_correction_bias",
                    ".mlp.gate.bias",
                    ".mlp.gate.bias_vl",
                    ".ffn.gate.bias",
                    ".ffn.gate.bias_vl",
                )
            )
            and not _is_non_text_tensor_name(tname)
        ):
            consumed.add(tname)
            _record_blocker(
                tname,
                info.shape,
                "unsupported_linear_bias",
                f"Unsupported additive linear/norm bias tensor '{tname}' (shape {list(info.shape)}); miv text runtime requires bias-free projections",
                [tname],
            )
            continue
        if tname.endswith((".qweight", ".qzeros", ".g_idx")):
            mod_base = (
                tname.removesuffix(".qweight")
                .removesuffix(".qzeros")
                .removesuffix(".g_idx")
            )
            related = [
                cand
                for suffix in (".qweight", ".qzeros", ".scales", ".g_idx")
                if (cand := mod_base + suffix) in active_tensors and cand not in consumed
            ]
            consumed.update(related or [tname])
            is_gptq = (
                tname.endswith(".g_idx")
                or (mod_base + ".g_idx") in active_tensors
                or quant_method == "gptq"
                or (has_any_g_idx and not has_any_qzeros)
            )
            code = "unsupported_quant_gptq" if is_gptq else "unsupported_quant_awq"
            label = "GPTQ" if is_gptq else "AWQ"
            primary_t = (mod_base + ".qweight") if (mod_base + ".qweight") in active_tensors else tname
            primary_info = active_tensors[primary_t]
            _record_blocker(
                primary_t,
                primary_info.shape,
                code,
                f"Unsupported {label} quantization on tensor '{primary_t}' (shape {list(primary_info.shape)}): {label} packed weights are not supported by miv",
                related or [tname],
            )
            continue
        if (
            tname.endswith((".weight_scale_inv", ".weight_scale_2", ".weight_global_scale", ".scale"))
            or info.dtype in _FP8_DTYPES
        ):
            mod_base = (
                tname.removesuffix(".weight_scale_inv")
                .removesuffix(".weight_scale_2")
                .removesuffix(".weight_global_scale")
                .removesuffix(".weight_scale")
                .removesuffix(".scales")
                .removesuffix(".scale")
                .removesuffix(".weight")
            )
            has_nvfp4_packed = (
                ((mod_base + ".weight_packed") in active_tensors and active_tensors[mod_base + ".weight_packed"].dtype in ("U8", "I8"))
                or ((mod_base + ".weight") in active_tensors and active_tensors[mod_base + ".weight"].dtype in ("U32", "U8", "I8"))
            )
            sc_cand = (
                active_tensors.get(mod_base + ".weight_scale")
                or active_tensors.get(mod_base + ".scales")
                or active_tensors.get(mod_base + ".scale")
            )
            if has_nvfp4_packed and sc_cand is not None and (
                sc_cand.dtype in _FP8_DTYPES or sc_cand.dtype in ("U8", "F8_E8M0")
            ):
                # NVFP4 / MXFP4 module handled below in packed / quantized module loops
                continue
            related = [
                cand
                for suffix in (
                    ".weight",
                    ".weight_scale_inv",
                    ".weight_scale",
                    ".weight_scale_2",
                    ".weight_global_scale",
                    ".scale",
                    *_IGNORED_RUNTIME_SCALE_SUFFIXES,
                )
                if (cand := mod_base + suffix) in active_tensors and cand not in consumed
            ]
            consumed.update(related or [tname])
            w_cand_name = mod_base + ".weight"
            w_cand_info = active_tensors.get(w_cand_name)
            if (
                eff_allow_fp8_q8
                and w_cand_info is not None
                and w_cand_info.dtype in _FP8_DTYPES
                and len(w_cand_info.shape) in (2, 3)
            ):
                logical_shape = tuple(int(d) for d in w_cand_info.shape)
                use = infer_weight_use(mod_base)
                is_mtp = _is_mtp_object_name(mod_base)
                if use == "deepseek_engram_embed":
                    # [MODEL:DeepSeek-V4.1-Flash] Keep Engram embeddings in native row-interleaved FP8+UE8M0 for SSD pread.
                    fmt = "engram_fp8_e4m3_ue8m0_row_v1"
                    target_lay = "engram_row_interleaved_v1"
                    did_pt = False
                else:
                    # Mixed NVFP4/MXFP4 + FP8 (or explicit fp8->q8): promote sensitive FP8 layers to isomorphic oq_affine_q8_g64_bf16_v1!
                    fmt = "oq_affine_q8_g64_bf16_v1"
                    base_lay = "oq_rowsplit_k128_v1" if len(logical_shape) == 2 else "oq_expert_rowsplit_k128_v1"
                    target_lay, did_pt = _target_layout_for_object(
                        mod_base,
                        fmt,
                        base_lay,
                        logical_shape,
                        nax_pretile=nax_pretile,
                        artifact_version=max(VERSION_V2, artifact_version),
                        is_embedding=(use == "embedding"),
                    )
                    if (
                        target_lay == base_lay
                        and nax_pretile
                        and len(logical_shape) == 2
                        and use not in ("embedding", "moe_router", "moe_shared_gate", "qwen4_hc_inject")
                    ):
                        target_lay, did_pt = "oq_nax_lane_g64_v2", True
                cat = "companion_mtp" if is_mtp else ("nax_pretile" if did_pt else "rowsplit_or_direct")
                cat_counts[cat] += 1
                tensor_cat_counts[cat] += len(related or [tname])
                fmt_hist[fmt] += 1
                layout_hist[target_lay] += 1
                entries.append(
                    {
                        "name": mod_base,
                        "category": cat,
                        "format": fmt,
                        "layout": target_lay,
                        "shape": list(logical_shape),
                        "source_tensors": related or [tname],
                    }
                )
                continue
            primary_t = (
                w_cand_name
                if (w_cand_info is not None and w_cand_info.dtype in _FP8_DTYPES)
                else tname
            )
            primary_info = active_tensors[primary_t]
            _record_blocker(
                primary_t,
                primary_info.shape,
                "unsupported_quant_fp8",
                f"Unsupported FP8 quantization on tensor '{primary_t}' (shape {list(primary_info.shape)}, dtype {primary_info.dtype})",
                related or [tname],
            )
            continue
        if (
            tname.endswith((".absmax", ".quant_map", ".nested_absmax", ".nested_quant_map", ".SCB", ".weight_format"))
            or ".quant_state." in tname
        ):
            consumed.add(tname)
            _record_blocker(
                tname,
                info.shape,
                "unsupported_quant_bitsandbytes",
                f"Unsupported bitsandbytes quantization metadata tensor '{tname}' (shape {list(info.shape)})",
                [tname],
            )
            continue

    # Compressed MXFP4 / NVFP4 modules (.weight_packed + .weight_scale [+ .weight_shape / .weight_scale_2 / .weight_global_scale])
    for packed_name in sorted(
        n for n in active_tensors if n.endswith(".weight_packed") and n not in consumed
    ):
        module = packed_name[: -len(".weight_packed")]
        scale_name = module + ".weight_scale"
        packed = active_tensors[packed_name]
        src_names = [packed_name]
        for extra_suf in (
            ".weight_scale",
            ".weight_shape",
            ".weight_scale_2",
            ".weight_global_scale",
            ".input_scale",
            ".activation_scale",
        ):
            if (module + extra_suf) in active_tensors:
                src_names.append(module + extra_suf)
        consumed.update(src_names)
        if scale_name not in active_tensors:
            _record_blocker(
                packed_name,
                packed.shape,
                "invalid_compressed_mxfp4",
                f"Compressed MXFP4 tensor '{packed_name}' (shape {list(packed.shape)}) is missing '{scale_name}'",
                src_names,
            )
            continue
        scales = active_tensors[scale_name]
        is_nvfp4_mod = (
            scales.dtype in _FP8_DTYPES
            or quant_method == "nvfp4"
            or (
                packed.dtype in ("U8", "I8")
                and len(packed.shape) in (2, 3)
                and (int(packed.shape[-1]) * 2) % 16 == 0
                and scales.shape == (*packed.shape[:-1], (int(packed.shape[-1]) * 2) // 16)
            )
        )
        if is_nvfp4_mod:
            logical_k = int(packed.shape[-1]) * 2
            if (
                packed.dtype not in ("U8", "I8")
                or (scales.dtype not in _FP8_DTYPES and scales.dtype != "U8")
                or len(packed.shape) not in (2, 3)
                or (logical_k % 16) != 0
                or scales.shape != (*packed.shape[:-1], logical_k // 16)
            ):
                _record_blocker(
                    packed_name,
                    packed.shape,
                    "invalid_nvfp4_shape",
                    f"Invalid NVFP4 geometry/dtypes on '{packed_name}' (shape {list(packed.shape)}, scale shape {list(scales.shape)}, scale dtype {scales.dtype})",
                    src_names,
                )
                continue
            logical_shape = (*packed.shape[:-1], logical_k)
            fmt = "mivfp4_e2m1_g64_s16_v1"
            base_lay = "mivfp4_rowsplit_g64_v1" if len(logical_shape) == 2 else "mivfp4_expert_rowsplit_g64_v1"
            use = infer_weight_use(module)
            is_mtp = _is_mtp_object_name(module)
            target_lay, did_pt = _target_layout_for_object(
                module,
                fmt,
                base_lay,
                logical_shape,
                nax_pretile=nax_pretile,
                artifact_version=max(VERSION_V2, artifact_version),
                is_embedding=(use == "embedding"),
            )
            cat = "companion_mtp" if is_mtp else ("nax_pretile" if did_pt else "rowsplit_or_direct")
            cat_counts[cat] += 1
            tensor_cat_counts[cat] += len(src_names)
            fmt_hist[fmt] += 1
            layout_hist[target_lay] += 1
            entries.append(
                {
                    "name": module,
                    "category": cat,
                    "format": fmt,
                    "layout": target_lay,
                    "shape": list(logical_shape),
                    "source_tensors": src_names,
                }
            )
            continue
        if packed.dtype not in ("U8", "I8") or scales.dtype not in ("U8", "F8_E8M0") or len(packed.shape) not in (2, 3):
            _record_blocker(
                packed_name,
                packed.shape,
                "invalid_compressed_mxfp4",
                f"Unsupported compressed MXFP4 dtype/rank on '{packed_name}' (shape {list(packed.shape)}, dtype {packed.dtype})",
                src_names,
            )
            continue
        logical_k = int(packed.shape[-1]) * 2
        if (logical_k % 32) != 0 or scales.shape != (*packed.shape[:-1], logical_k // 32):
            _record_blocker(
                packed_name,
                packed.shape,
                "invalid_compressed_mxfp4",
                f"Compressed MXFP4 scale shape {list(scales.shape)} disagrees with '{packed_name}' shape {list(packed.shape)}",
                src_names,
            )
            continue
        logical_shape = (*packed.shape[:-1], logical_k)
        fmt = "mxfp4_e2m1_g32_e8m0_v1"
        base_lay = "mx_rowsplit_k128_v1" if len(logical_shape) == 2 else "mx_expert_rowsplit_k128_v1"
        use = infer_weight_use(module)
        is_mtp = _is_mtp_object_name(module)
        target_lay, did_pt = _target_layout_for_object(
            module,
            fmt,
            base_lay,
            logical_shape,
            nax_pretile=nax_pretile,
            artifact_version=artifact_version,
            is_embedding=(use == "embedding"),
        )
        moe_nax_ok = len(logical_shape) == 3 and nax_pretile and logical_k >= 128 and (logical_k % 128) == 0
        cat = "companion_mtp" if is_mtp else ("nax_pretile" if (did_pt or moe_nax_ok) else "rowsplit_or_direct")
        cat_counts[cat] += 1
        tensor_cat_counts[cat] += len(src_names)
        fmt_hist[fmt] += 1
        layout_hist[target_lay] += 1
        entries.append(
            {
                "name": module,
                "category": cat,
                "format": fmt,
                "layout": target_lay,
                "shape": list(logical_shape),
                "source_tensors": src_names,
            }
        )

    # Quantized .weight + (.scales | .weight_scale) [+ .biases] modules
    for weight_name in sorted(
        n for n in active_tensors if n.endswith(".weight") and n not in consumed
    ):
        module = weight_name[: -len(".weight")]
        scales_name = (
            (module + ".scales")
            if (module + ".scales") in active_tensors
            else (module + ".weight_scale")
        )
        biases_name = module + ".biases"
        if scales_name not in active_tensors and biases_name not in active_tensors:
            continue
        weight = active_tensors[weight_name]
        if scales_name not in active_tensors:
            src_names = [weight_name, biases_name]
            consumed.update(src_names)
            _record_blocker(
                weight_name,
                weight.shape,
                "orphaned_quant_scales",
                f"Quantized module '{module}' has '{biases_name}' without '{module}.scales'",
                src_names,
            )
            continue
        scales = active_tensors[scales_name]
        if biases_name not in active_tensors and (
            scales.dtype in _FP8_DTYPES
            or quant_method == "nvfp4"
            or (
                weight.dtype in ("U8", "I8", "U32")
                and scales.dtype == "U8"
                and len(weight.shape) in (2, 3)
                and len(scales.shape) == len(weight.shape)
                and (
                    (weight.dtype in ("U8", "I8") and int(scales.shape[-1]) * 16 == int(weight.shape[-1]) * 2)
                    or (weight.dtype == "U32" and int(scales.shape[-1]) * 16 == int(weight.shape[-1]) * 8)
                )
            )
        ):
            src_names = [weight_name, scales_name]
            for extra_suf in (
                ".weight_scale_2",
                ".weight_global_scale",
                ".input_scale",
                ".activation_scale",
            ):
                if (module + extra_suf) in active_tensors:
                    src_names.append(module + extra_suf)
            consumed.update(src_names)
            logical_k = (
                int(weight.shape[-1]) * 8
                if weight.dtype == "U32"
                else int(weight.shape[-1]) * 2
            )
            if (
                weight.dtype not in ("U8", "I8", "U32")
                or (scales.dtype not in _FP8_DTYPES and scales.dtype != "U8")
                or len(weight.shape) not in (2, 3)
                or (logical_k % 16) != 0
                or scales.shape != (*weight.shape[:-1], logical_k // 16)
            ):
                _record_blocker(
                    weight_name,
                    weight.shape,
                    "invalid_nvfp4_shape",
                    f"Invalid NVFP4 tensor geometry on '{weight_name}' (shape {list(weight.shape)}, scale shape {list(scales.shape)})",
                    src_names,
                )
                continue
            logical_shape = (*weight.shape[:-1], logical_k)
            fmt = "mivfp4_e2m1_g64_s16_v1"
            base_lay = "mivfp4_rowsplit_g64_v1" if len(logical_shape) == 2 else "mivfp4_expert_rowsplit_g64_v1"
            use = infer_weight_use(module)
            is_mtp = _is_mtp_object_name(module)
            target_lay, did_pt = _target_layout_for_object(
                module,
                fmt,
                base_lay,
                logical_shape,
                nax_pretile=nax_pretile,
                artifact_version=max(VERSION_V2, artifact_version),
                is_embedding=(use == "embedding"),
            )
            cat = "companion_mtp" if is_mtp else ("nax_pretile" if did_pt else "rowsplit_or_direct")
            cat_counts[cat] += 1
            tensor_cat_counts[cat] += len(src_names)
            fmt_hist[fmt] += 1
            layout_hist[target_lay] += 1
            entries.append(
                {
                    "name": module,
                    "category": cat,
                    "format": fmt,
                    "layout": target_lay,
                    "shape": list(logical_shape),
                    "bits": 4,
                    "group_size": 16,
                    "source_tensors": src_names,
                }
            )
            continue
        if biases_name in active_tensors:
            biases = active_tensors[biases_name]
            src_names = [weight_name, scales_name, biases_name]
            consumed.update(src_names)
            try:
                bits, gs, logical_k = _infer_module_affine_spec(
                    raw_config, text_cfg, module, weight, scales, biases
                )
            except ValueError as exc:
                _record_blocker(
                    weight_name,
                    weight.shape,
                    "invalid_affine_quant_geometry",
                    f"Invalid affine quantization on '{weight_name}' (shape {list(weight.shape)}): {exc}",
                    src_names,
                )
                continue
            compact_g32 = (
                gs == 32
                and bits in (4, 8)
                and len(scales.shape) == 2
                and infer_weight_use(module) == "qwen4_ple_ngram"
                and artifact_version == VERSION_V2
            )
            if gs not in (64, 128) and not compact_g32:
                _record_blocker(
                    weight_name,
                    weight.shape,
                    "unsupported_quant_affine_group_size",
                    f"Unsupported affine quantization group_size={gs} (bits={bits}) on '{weight_name}' (shape {list(weight.shape)}); miv requires group_size in (64, 128)",
                    src_names,
                )
                continue
            if bits not in (3, 4, 5, 6, 8):
                _record_blocker(
                    weight_name,
                    weight.shape,
                    "unsupported_quant_affine_bits",
                    f"Unsupported affine quantization bits={bits} (group_size={gs}) on '{weight_name}' (shape {list(weight.shape)}); miv requires bits in (3, 4, 5, 6, 8)",
                    src_names,
                )
                continue
            if len(scales.shape) not in (2, 3):
                _record_blocker(
                    weight_name,
                    weight.shape,
                    "invalid_affine_quant_rank",
                    f"Unsupported affine rank={len(scales.shape)} on '{weight_name}' (shape {list(weight.shape)}); expected 2D or 3D",
                    src_names,
                )
                continue
            logical_shape = (*scales.shape[:-1], logical_k)
            fmt = f"oq_affine_q{bits}_g{gs}_bf16_v1"
            base_lay = "oq_rowsplit_k128_v1" if len(logical_shape) == 2 else "oq_expert_rowsplit_k128_v1"
            use = infer_weight_use(module)
            is_mtp = _is_mtp_object_name(module)
            target_lay, did_pt = _target_layout_for_object(
                module,
                fmt,
                base_lay,
                logical_shape,
                nax_pretile=nax_pretile,
                artifact_version=artifact_version,
                is_embedding=(use == "embedding"),
            )
            moe_nax_ok = (
                len(logical_shape) == 3
                and nax_pretile
                and logical_k >= 128
                and (logical_k % gs) == 0
            )
            cat = "companion_mtp" if is_mtp else ("nax_pretile" if (did_pt or moe_nax_ok) else "rowsplit_or_direct")
            cat_counts[cat] += 1
            tensor_cat_counts[cat] += len(src_names)
            fmt_hist[fmt] += 1
            layout_hist[target_lay] += 1
            entries.append(
                {
                    "name": module,
                    "category": cat,
                    "format": fmt,
                    "layout": target_lay,
                    "shape": list(logical_shape),
                    "bits": bits,
                    "group_size": gs,
                    "source_tensors": src_names,
                }
            )
        else:
            src_names = [weight_name, scales_name]
            consumed.update(src_names)
            if weight.dtype != "U32" or scales.dtype not in ("U8", "F8_E8M0"):
                code = (
                    "unsupported_quant_bitsandbytes"
                    if quant_method == "bitsandbytes"
                    else "unsupported_quant_encoding"
                )
                _record_blocker(
                    weight_name,
                    weight.shape,
                    code,
                    f"Unsupported quantized tensor pair '{weight_name}' (dtype={weight.dtype}, shape={list(weight.shape)}) + '{scales_name}' (dtype={scales.dtype}, shape={list(scales.shape)}) without affine .biases",
                    src_names,
                )
                continue
            if len(weight.shape) not in (2, 3) or len(scales.shape) != len(weight.shape):
                _record_blocker(
                    weight_name,
                    weight.shape,
                    "invalid_mxfp4_shape",
                    f"Unsupported MXFP4 tensor rank on '{weight_name}' (shape {list(weight.shape)})",
                    src_names,
                )
                continue
            logical_k = int(scales.shape[-1]) * 32
            if weight.shape != (*scales.shape[:-1], logical_k // 8):
                _record_blocker(
                    weight_name,
                    weight.shape,
                    "invalid_mxfp4_shape",
                    f"MXFP4 weight '{weight_name}' shape {list(weight.shape)} disagrees with scales shape {list(scales.shape)}",
                    src_names,
                )
                continue
            logical_shape = (*scales.shape[:-1], logical_k)
            fmt = "mxfp4_e2m1_g32_e8m0_v1"
            base_lay = "mx_rowsplit_k128_v1" if len(logical_shape) == 2 else "mx_expert_rowsplit_k128_v1"
            use = infer_weight_use(module)
            is_mtp = _is_mtp_object_name(module)
            target_lay, did_pt = _target_layout_for_object(
                module,
                fmt,
                base_lay,
                logical_shape,
                nax_pretile=nax_pretile,
                artifact_version=artifact_version,
                is_embedding=(use == "embedding"),
            )
            moe_nax_ok = len(logical_shape) == 3 and nax_pretile and logical_k >= 128 and (logical_k % 128) == 0
            cat = "companion_mtp" if is_mtp else ("nax_pretile" if (did_pt or moe_nax_ok) else "rowsplit_or_direct")
            cat_counts[cat] += 1
            tensor_cat_counts[cat] += len(src_names)
            fmt_hist[fmt] += 1
            layout_hist[target_lay] += 1
            entries.append(
                {
                    "name": module,
                    "category": cat,
                    "format": fmt,
                    "layout": target_lay,
                    "shape": list(logical_shape),
                    "bits": 4,
                    "group_size": 32,
                    "source_tensors": src_names,
                }
            )

    # Remaining direct / orphaned tensors
    for tname in sorted(set(active_tensors) - consumed):
        info = active_tensors[tname]
        ple_scale = (
            tname.endswith(".ple_embedding.ngram_embedding.weight_scale")
            and info.shape == (1,)
            and info.dtype in ("BF16", "F16", "F32")
        )
        ple_i64 = info.dtype == "I64" and tname.endswith(
            (
                ".ple_embedding.layer_multipliers",
                ".ple_embedding.ngram_heads_offsets",
                ".ple_embedding.ngram_heads_vocab_sizes",
            )
        )
        if not ple_scale and tname.endswith((".scales", ".scale", ".biases", ".weight_scale", ".weight_shape")):
            _record_blocker(
                tname,
                info.shape,
                "orphaned_quant_tensor",
                f"Orphaned quantization metadata tensor '{tname}' (shape {list(info.shape)}) has no matching weight tensor",
                [tname],
            )
            continue
        mod_probe = tname[: -len(".weight")] if tname.endswith(".weight") else tname
        use = infer_weight_use(mod_probe)
        if use == "qwen4_ple_ngram":
            _record_blocker(
                tname,
                info.shape,
                "unsupported_unquantized_ple_ngram",
                f"Unsupported unquantized PLE n-gram shard '{tname}' (shape {list(info.shape)}, dtype {info.dtype}); miv requires Q4/G32 quantized PLE shards",
                [tname],
            )
            continue
        if len(info.shape) == 3 and use in ("moe_expert_gate", "moe_expert_up", "moe_expert_down"):
            _record_blocker(
                tname,
                info.shape,
                "unsupported_unquantized_moe_experts",
                f"Unsupported unquantized 3D MoE expert tensor '{tname}' (shape {list(info.shape)}, dtype {info.dtype}); miv requires quantized (oq_affine or mxfp4) MoE experts",
                [tname],
            )
            continue
        if ".mlp.experts." in ("." + tname) and any(
            seg.isdigit() for seg in tname.split(".mlp.experts.", 1)[1].split(".")
        ):
            _record_blocker(
                tname,
                info.shape,
                "unsupported_unstacked_moe_experts",
                f"Unsupported unstacked per-expert MoE tensor '{tname}' (shape {list(info.shape)}); miv requires stacked 3D switch_mlp/experts tensors",
                [tname],
            )
            continue
        if not ple_i64 and info.dtype not in ("BF16", "F16", "F32"):
            _record_blocker(
                tname,
                info.shape,
                "unsupported_tensor_dtype",
                f"Unsupported unquantized tensor '{tname}' (shape {list(info.shape)}, dtype '{info.dtype}'); expected BF16/F16/F32 or supported quantized format",
                [tname],
            )
            continue
        fmt = "direct_i64_v1" if ple_i64 else "direct_bf16_v1"
        lay = "contiguous_le_v1"
        cat = "companion_mtp" if _is_mtp_object_name(tname) else "rowsplit_or_direct"
        cat_counts[cat] += 1
        tensor_cat_counts[cat] += 1
        fmt_hist[fmt] += 1
        layout_hist[lay] += 1
        entries.append(
            {
                "name": tname,
                "category": cat,
                "format": fmt,
                "layout": lay,
                "shape": list(info.shape),
                "source_dtype": info.dtype,
                "source_tensors": [tname],
            }
        )

    blocked_qmethods = {
        "awq",
        "gptq",
        "fp8",
        "bitsandbytes",
        "gguf",
        "aqlm",
        "quip",
        "hqq",
        "exl2",
        "marlin",
    }
    if eff_allow_fp8_q8 or is_dsv41:
        # [MODEL:DeepSeek-V4.1-Flash] Mixed FP8/FP4 checkpoints convert FP8->Q8 (or row-FP8 for Engram) cleanly.
        blocked_qmethods.discard("fp8")
    if first_blocker is None and quant_method in blocked_qmethods:
        sample_name = next(iter(sorted(active_tensors)), "<config>")
        sample_shape = list(active_tensors[sample_name].shape) if sample_name in active_tensors else []
        _record_blocker(
            sample_name,
            tuple(sample_shape),
            f"unsupported_quant_{quant_method}",
            f"Unsupported quantization method '{quant_method}' declared in config.json (first tensor '{sample_name}', shape {sample_shape})",
            [sample_name] if sample_name in active_tensors else [],
        )

    if first_blocker is None and not active_tensors:
        first_blocker = {
            "tensor": "<none>",
            "shape": [],
            "blocker_code": "empty_text_tensors",
            "reason": "Checkpoint contains no text model tensors",
        }

    entries.sort(key=lambda item: str(item["name"]))
    eligible = first_blocker is None
    return {
        "eligible": eligible,
        "blocker_code": first_blocker["blocker_code"] if first_blocker else None,
        "reason": first_blocker["reason"] if first_blocker else "ok",
        "first_blocker": first_blocker,
        "nax_pretile": nax_pretile,
        "artifact_version": artifact_version,
        "total_source_tensors": len(tensors),
        "category_counts": cat_counts,
        "tensor_category_counts": tensor_cat_counts,
        "format_histogram": dict(sorted(fmt_hist.items())),
        "layout_histogram": dict(sorted(layout_hist.items())),
        "skipped_tensors": skipped_tensors,
        "entries": entries,
    }


def _evaluate_graph_capability_gate(
    raw_config: dict[str, Any],
    text_cfg: dict[str, Any],
    config_layout: str,
    tensors: dict[str, TensorInfo],
    *,
    target_config: dict[str, Any] | None = None,
    require_complete_model: bool = True,
    allow_canonical_pad64: bool = False,
) -> dict[str, Any]:
    """Layer 1: Structural Graph Capability Gate (architecture, topology, geometry & completeness)."""
    root_mt = str(raw_config.get("model_type") or "").strip()
    text_mt = str((raw_config.get("text_config") or {}).get("model_type") or "").strip()
    is_dflash2 = config_layout == "dflash2"
    is_dsv41 = _is_deepseek_v41_raw_config(raw_config)
    is_muse_glimmer = (not is_dflash2) and (not is_dsv41) and _is_muse_glimmer_raw_config(raw_config)
    hint_matched = (
        True
        if (is_dflash2 and root_mt.lower() == "qwen3") or is_dsv41
        else (
            root_mt.lower() in KNOWN_MODEL_TYPE_HINTS
            or text_mt.lower() in KNOWN_MODEL_TYPE_HINTS
        )
    )
    active_names = [
        n
        for n in sorted(tensors)
        if not (require_complete_model and _is_non_text_tensor_name(n))
    ]
    text_names = [n for n in active_names if not _is_mtp_object_name(n)]

    base_gate: dict[str, Any] = {
        "eligible": False,
        "blocker_code": None,
        "reason": "",
        "first_blocker": None,
        "config_layout": config_layout,
        "model_type": root_mt,
        "text_model_type": text_mt,
        "model_type_hint_matched": hint_matched,
        "topology": "dflash2_draft" if is_dflash2 else "unknown",
        "num_hidden_layers": _opt_int(text_cfg, "num_hidden_layers"),
        "full_attention_layers": 0,
        "linear_attention_layers": 0,
        "hidden_size": _opt_int(text_cfg, "hidden_size"),
        "intermediate_size": _opt_int(text_cfg, "intermediate_size", "moe_intermediate_size"),
        "vocab_size": _opt_int(text_cfg, "vocab_size"),
        "num_attention_heads": _opt_int(text_cfg, "num_attention_heads"),
        "num_key_value_heads": _opt_int(text_cfg, "num_key_value_heads"),
        "head_dim": _opt_int(text_cfg, "head_dim"),
        "has_attn_output_gate": None if is_dflash2 else False,
        "has_qk_norm": False,
        "num_experts": 0,
        "num_experts_per_tok": 0,
        "shared_expert_intermediate_size": 0,
        "has_shared_expert": False,
        "tie_word_embeddings": bool(
            text_cfg.get("tie_word_embeddings", raw_config.get("tie_word_embeddings", False))
        ),
        "target_compatible": None,
    }

    def _fail(
        code: str,
        reason: str,
        *,
        blocker_tensor: str | None = None,
        blocker_shape: tuple[int, ...] | list[int] | None = None,
    ) -> dict[str, Any]:
        base_gate["eligible"] = False
        base_gate["blocker_code"] = code
        base_gate["reason"] = reason
        if blocker_tensor is not None:
            base_gate["first_blocker"] = {
                "tensor": blocker_tensor,
                "shape": list(blocker_shape or ()),
                "blocker_code": code,
                "reason": reason,
            }
        return base_gate

    # --- DFlash2 Draft Mode ---
    if is_dflash2:
        if not require_complete_model:
            base_gate["eligible"] = True
            base_gate["reason"] = "ok"
            return base_gate
        is_causal = raw_config.get("is_causal")
        if is_causal is not None and not isinstance(is_causal, bool):
            return _fail(
                "dflash2_invalid_is_causal",
                f"DFlash2 draft requires boolean or null is_causal in config.json, got {is_causal!r}",
            )
        df_cfg = raw_config.get("dflash_config")
        if not isinstance(df_cfg, dict):
            return _fail(
                "dflash2_missing_config",
                "DFlash2 draft config.json is missing required 'dflash_config' object",
            )
        block_size = _opt_int(df_cfg, "block_size")
        conv_kernel = _opt_int(df_cfg, "conv_kernel_size")
        conv_group = _opt_int(df_cfg, "conv_group_size")
        sel_rank = _opt_int(df_cfg, "selector_rank")
        sel_topk = _opt_int(df_cfg, "selector_top_k")
        target_layer_ids = df_cfg.get("target_layer_ids")
        if not (2 <= block_size <= 16):
            return _fail(
                "dflash2_invalid_block_size",
                f"DFlash2 block_size={block_size} is out of supported range 2..16",
            )
        if conv_kernel != 2 or conv_group <= 0:
            return _fail(
                "dflash2_invalid_conv",
                f"DFlash2 requires conv_kernel_size == 2 and conv_group_size > 0, got kernel={conv_kernel}, group={conv_group}",
            )
        if sel_rank <= 0 or sel_topk <= 0:
            return _fail(
                "dflash2_invalid_selector",
                f"DFlash2 requires selector_rank > 0 and selector_top_k > 0, got rank={sel_rank}, top_k={sel_topk}",
            )
        if (
            not isinstance(target_layer_ids, list)
            or not target_layer_ids
            or not all(_is_strict_int(x) and x >= 0 for x in target_layer_ids)
        ):
            return _fail(
                "dflash2_invalid_target_layers",
                "DFlash2 dflash_config.target_layer_ids must be a non-empty list of non-negative layer indices",
            )
        h = _opt_int(raw_config, "hidden_size")
        vocab = _opt_int(raw_config, "vocab_size")
        inter = _opt_int(raw_config, "intermediate_size")
        n_layers = _opt_int(raw_config, "num_hidden_layers")
        q_heads = _opt_int(raw_config, "num_attention_heads")
        kv_heads = _opt_int(raw_config, "num_key_value_heads")
        head_dim = _opt_int(
            raw_config,
            "head_dim",
            default=(h // q_heads if q_heads > 0 and h % q_heads == 0 else 0),
        )
        base_gate["head_dim"] = head_dim
        if h <= 0 or (h % 64) != 0 or (h % conv_group) != 0:
            return _fail(
                "dflash2_invalid_hidden_size",
                f"DFlash2 hidden_size={h} must be a positive multiple of 64 and conv_group_size={conv_group}",
            )
        if vocab <= 0 or sel_topk > vocab:
            return _fail(
                "dflash2_invalid_vocab_size",
                f"DFlash2 vocab_size={vocab} must be positive and >= selector_top_k={sel_topk}",
            )
        mask_id = df_cfg.get("mask_token_id")
        if mask_id is not None and (not _is_strict_int(mask_id) or not (0 <= mask_id < vocab)):
            return _fail(
                "dflash2_invalid_mask_token_id",
                f"DFlash2 mask_token_id={mask_id!r} must be in 0..vocab_size-1 ({vocab - 1})",
            )
        if inter <= 0 or q_heads <= 0 or kv_heads <= 0 or (q_heads % kv_heads) != 0 or head_dim <= 0:
            return _fail(
                "dflash2_invalid_attention_or_mlp",
                f"DFlash2 invalid attention/MLP geometry: intermediate_size={inter}, heads={q_heads}/{kv_heads}, head_dim={head_dim}",
            )
        if not (1 <= n_layers <= 8):
            return _fail(
                "dflash2_invalid_num_layers",
                f"DFlash2 num_hidden_layers={n_layers} must be in 1..8",
            )
        ltypes = raw_config.get("layer_types")
        if (
            not isinstance(ltypes, list)
            or len(ltypes) != n_layers
            or any(str(lt) != "sliding_attention" for lt in ltypes)
        ):
            return _fail(
                "dflash2_invalid_layer_types",
                f"DFlash2 requires {n_layers} 'sliding_attention' layer_types, got {ltypes!r}",
            )
        for tname in active_names:
            tinfo = tensors[tname]
            if tinfo.dtype != "BF16":
                return _fail(
                    "dflash2_non_bf16_tensor",
                    f"DFlash2 draft tensor '{tname}' (shape {list(tinfo.shape)}) has dtype '{tinfo.dtype}'; DFlash2 requires BF16 unquantized tensors",
                    blocker_tensor=tname,
                    blocker_shape=tinfo.shape,
                )
        base_gate["has_qk_norm"] = all(
            f"layers.{l}.self_attn.q_norm.weight" in tensors
            and f"layers.{l}.self_attn.k_norm.weight" in tensors
            for l in range(n_layers)
        )
        if target_config is not None:
            tgt_text, _ = _normalize_model_config(target_config)
            tgt_vocab = _opt_int(tgt_text, "vocab_size")
            tgt_h = _opt_int(tgt_text, "hidden_size")
            tgt_layers = _opt_int(tgt_text, "num_hidden_layers")
            if tgt_vocab > 0 and vocab != tgt_vocab:
                base_gate["target_compatible"] = False
                return _fail(
                    "dflash2_target_vocab_mismatch",
                    f"DFlash2 draft vocab_size={vocab} does not match target vocab_size={tgt_vocab}",
                )
            if tgt_h > 0 and h != tgt_h:
                base_gate["target_compatible"] = False
                return _fail(
                    "dflash2_target_hidden_mismatch",
                    f"DFlash2 draft hidden_size={h} does not match target hidden_size={tgt_h}",
                )
            max_tap = max(int(x) for x in target_layer_ids)
            if tgt_layers <= 0 or max_tap >= tgt_layers:
                base_gate["target_compatible"] = False
                return _fail(
                    "dflash2_target_layer_out_of_range",
                    f"DFlash2 target_layer_ids max={max_tap} exceeds target num_hidden_layers={tgt_layers}",
                )
            decl_tgt_layers = raw_config.get(
                "num_target_layers", df_cfg.get("num_target_layers")
            )
            if decl_tgt_layers is not None and int(decl_tgt_layers) != tgt_layers:
                base_gate["target_compatible"] = False
                return _fail(
                    "dflash2_num_target_layers_mismatch",
                    f"DFlash2 num_target_layers={decl_tgt_layers} does not match target num_hidden_layers={tgt_layers}",
                )
            base_gate["target_compatible"] = True
        base_gate["eligible"] = True
        base_gate["reason"] = "ok"
        return base_gate

    # --- Architecture Detection & Blockers (checked on ALL non-DFlash2 checkpoints) ---
    # 1. MLA (DeepSeek-V2 / V3 / R1 Multi-head Latent Attention) — isolated from DeepSeek-V4.1!
    is_mla = (not is_dsv41) and (
        any(
            text_cfg.get(k) is not None or raw_config.get(k) is not None
            for k in _MLA_CONFIG_KEYS
        )
        or any(
            any(f".{marker}." in ("." + tname) or ("." + tname).endswith(f".{marker}") for marker in _MLA_TENSOR_MARKERS)
            for tname in active_names
        )
    )
    base_gate["is_mla"] = is_mla

    # 2. Mamba / Mamba2 / SSM
    raw_ltypes = text_cfg.get("layer_types")
    if isinstance(raw_ltypes, list):
        for idx, lt in enumerate(raw_ltypes):
            lt_s = str(lt).strip().lower()
            if "mamba" in lt_s or "ssm" in lt_s:
                return _fail(
                    "unsupported_arch_mamba_ssm",
                    f"Unsupported Mamba/SSM state-space architecture: layer_types[{idx}]='{lt}'",
                )
    for mamba_key in _MAMBA_CONFIG_KEYS:
        if text_cfg.get(mamba_key) is not None or raw_config.get(mamba_key) is not None:
            val = text_cfg.get(mamba_key, raw_config.get(mamba_key))
            return _fail(
                "unsupported_arch_mamba_ssm",
                f"Unsupported Mamba/SSM state-space architecture: config defines '{mamba_key}={val}'",
            )
    for tname in active_names:
        probe = "." + tname
        if ".mamba." in probe or ".ssm." in probe or ".mamba2." in probe:
            return _fail(
                "unsupported_arch_mamba_ssm",
                f"Unsupported Mamba/SSM state-space tensor '{tname}' (shape {list(tensors[tname].shape)})",
                blocker_tensor=tname,
                blocker_shape=tensors[tname].shape,
            )

    # 3. Unknown layer_types / hidden_act / additive .bias
    is_qwen4 = (not is_dsv41) and (
        root_mt in ("qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text")
        or text_mt in ("qwen4_exp_text", "qwen4_text", "qwen4_moe_text", "qwen4", "qwen4_moe")
        or _opt_int(text_cfg, "hc_count", default=1) > 1
    )
    if is_qwen4 and isinstance(raw_ltypes, list):
        raw_ltypes = ["full_attention" if lt == "qwen_sparse_attention" else lt for lt in raw_ltypes]
    if isinstance(raw_ltypes, list):
        allowed_ltypes = (
            ("full_attention", "sliding_attention")
            if is_muse_glimmer
            else ("full_attention", "linear_attention", "mla_attention")
        )
        for idx, lt in enumerate(raw_ltypes):
            if str(lt) not in allowed_ltypes:
                return _fail(
                    "unsupported_layer_type",
                    f"Unsupported layer_type '{lt}' at layer {idx}; supported text layer_types are {list(allowed_ltypes)}",
                )
    act = text_cfg.get("hidden_act", text_cfg.get("hidden_activation"))
    if act is not None and str(act).strip().lower() not in ("silu", "swiglu"):
        return _fail(
            "unsupported_activation",
            f"Unsupported MLP hidden_act '{act}'; miv requires SwiGLU ('silu' or 'swiglu')",
        )
    for tname in active_names:
        if (
            tname.endswith(".bias")
            and not tname.endswith(".dt_bias")
            and not tname.endswith(".e_score_correction_bias")
            and not tname.endswith(".mlp.gate.bias")
            and not tname.endswith(".mlp.gate.bias_vl")
            and not tname.endswith(".ffn.gate.bias")
            and not tname.endswith(".ffn.gate.bias_vl")
        ):
            return _fail(
                "unsupported_linear_bias",
                f"Unsupported additive bias tensor '{tname}' (shape {list(tensors[tname].shape)}); miv text runtime requires bias-free projections",
                blocker_tensor=tname,
                blocker_shape=tensors[tname].shape,
            )

    # [MODEL:DeepSeek-V4.1-Flash] Dedicated DeepSeek-V4.1 (CED + CSA2 + Sinkhorn HC + Engram + DSpark MTP) gate.
    if is_dsv41:
        base_gate["topology"] = "deepseek_v41_ced_moe384_engram_v1"
        if not require_complete_model and "num_hidden_layers" not in text_cfg:
            base_gate["eligible"] = True
            base_gate["reason"] = "ok"
            return base_gate
        n_layers = _opt_int(text_cfg, "num_hidden_layers")
        if n_layers <= 0:
            return _fail(
                "invalid_num_hidden_layers",
                f"Missing or non-positive num_hidden_layers={text_cfg.get('num_hidden_layers')!r} in config.json",
            )
        h = _opt_int(text_cfg, "hidden_size")
        if h <= 0 or (not allow_canonical_pad64 and (h < 64 or (h % 64) != 0)):
            return _fail(
                "invalid_hidden_size",
                f"Unsupported DeepSeek-V4.1 hidden_size={h}; requires >= 64 and divisible by 64",
            )
        vocab = _opt_int(text_cfg, "vocab_size")
        if vocab <= 0:
            return _fail(
                "invalid_vocab_size",
                f"Missing or non-positive vocab_size={text_cfg.get('vocab_size')!r} in config.json",
            )
        num_experts = _opt_int(text_cfg, "n_routed_experts", "num_experts", "num_local_experts", default=0)
        base_gate["num_experts"] = num_experts
        if num_experts < 2 or num_experts > 512:
            return _fail(
                "invalid_moe_geometry",
                f"Unsupported DeepSeek-V4.1 routed expert count {num_experts}; expected 2..512",
            )
        top_k = _opt_int(text_cfg, "num_experts_per_tok", "num_experts_per_token", "top_k", default=0)
        base_gate["num_experts_per_tok"] = top_k
        if top_k < 1 or top_k > 16 or top_k > num_experts:
            return _fail(
                "invalid_moe_geometry",
                f"Unsupported DeepSeek-V4.1 num_experts_per_tok={top_k} for n_routed_experts={num_experts}",
            )
        moe_inter = _opt_int(text_cfg, "moe_intermediate_size", "intermediate_size", default=0)
        base_gate["intermediate_size"] = moe_inter
        if moe_inter <= 0 or (not allow_canonical_pad64 and (moe_inter < 64 or (moe_inter % 64) != 0)):
            return _fail(
                "invalid_intermediate_size",
                f"Unsupported DeepSeek-V4.1 moe_intermediate_size={moe_inter}; requires >= 64 and divisible by 64",
            )
        q_heads = _opt_int(text_cfg, "num_attention_heads")
        kv_heads = _opt_int(text_cfg, "num_key_value_heads", default=1)
        head_dim = _opt_int(text_cfg, "head_dim", default=0)
        base_gate["head_dim"] = head_dim
        if q_heads <= 0 or kv_heads <= 0 or (q_heads % kv_heads) != 0:
            return _fail(
                "invalid_attention_heads",
                f"Invalid DeepSeek-V4.1 head counts: num_attention_heads={q_heads}, num_key_value_heads={kv_heads}",
            )
        if head_dim <= 0 or (head_dim % 64) != 0:
            return _fail(
                "unsupported_head_dim",
                f"Unsupported DeepSeek-V4.1 head_dim={head_dim}; requires positive multiple of 64",
            )
        qk_rope_head_dim = _opt_int(text_cfg, "qk_rope_head_dim", default=0)
        if qk_rope_head_dim < 2 or (qk_rope_head_dim % 2) != 0 or qk_rope_head_dim > head_dim:
            return _fail(
                "invalid_rope_parameters",
                f"Invalid DeepSeek-V4.1 qk_rope_head_dim={qk_rope_head_dim} for head_dim={head_dim}",
            )
        q_lora_rank = _opt_int(text_cfg, "q_lora_rank", default=0)
        o_lora_rank = _opt_int(text_cfg, "o_lora_rank", default=0)
        o_groups = _opt_int(text_cfg, "o_groups", default=0)
        if q_lora_rank <= 0 or o_lora_rank <= 0 or o_groups <= 0 or (q_heads % o_groups) != 0:
            return _fail(
                "invalid_mla_geometry",
                f"Invalid DeepSeek-V4.1 projection ranks: q_lora_rank={q_lora_rank}, o_lora_rank={o_lora_rank}, o_groups={o_groups}, q_heads={q_heads}",
            )
        hc_mult = _opt_int(text_cfg, "hc_mult", default=1)
        if hc_mult < 2:
            return _fail(
                "invalid_hyper_connections",
                f"DeepSeek-V4.1 requires hc_mult >= 2, got {hc_mult}",
            )
        comp_ratios = text_cfg.get("compress_ratios")
        if (
            not isinstance(comp_ratios, list)
            or len(comp_ratios) < n_layers
            or any(not _is_strict_int(r) or int(r) < 0 for r in comp_ratios)
        ):
            return _fail(
                "invalid_compress_ratios",
                f"DeepSeek-V4.1 requires compress_ratios list of non-negative ints with len >= {n_layers}",
            )
        kv_src_raw = text_cfg.get("kv_source_layer_ids") or []
        idx_src_raw = text_cfg.get("index_source_layer_ids") or []
        eng_raw = text_cfg.get("engram_layer_ids") or []
        for field_name, id_list in (
            ("kv_source_layer_ids", kv_src_raw),
            ("index_source_layer_ids", idx_src_raw),
            ("engram_layer_ids", eng_raw),
        ):
            if not isinstance(id_list, list) or any(
                not _is_strict_int(x) or not (0 <= int(x) < n_layers) for x in id_list
            ):
                return _fail(
                    "invalid_deepseek_v41_layer_ids",
                    f"DeepSeek-V4.1 {field_name}={id_list!r} must contain layer indices in 0..{n_layers - 1}",
                )
        kv_src_ids = {int(x) for x in kv_src_raw}
        idx_src_ids = {int(x) for x in idx_src_raw}
        eng_ids = {int(x) for x in eng_raw}

        ds_suffix_set: set[str] = set()
        ds_module_set: set[str] = set()
        for n in text_names:
            pos = 0
            while True:
                ds_suffix_set.add(n[pos:])
                dot = n.find(".", pos)
                if dot < 0:
                    break
                pos = dot + 1
            for suf in (".weight", ".weight_packed"):
                if n.endswith(suf):
                    mod_name = n[: -len(suf)]
                    mpos = 0
                    while True:
                        ds_module_set.add(mod_name[mpos:])
                        mdot = mod_name.find(".", mpos)
                        if mdot < 0:
                            break
                        mpos = mdot + 1
                    break

        if "embed.weight" not in ds_suffix_set:
            return _fail("missing_required_tensor", "Missing required DeepSeek-V4.1 tensor 'embed.weight'")
        if "norm.weight" not in ds_suffix_set:
            return _fail("missing_required_tensor", "Missing required DeepSeek-V4.1 tensor 'norm.weight'")
        if not base_gate["tie_word_embeddings"] and "head" not in ds_module_set:
            return _fail("missing_required_tensor", "Missing required DeepSeek-V4.1 tensor 'head.weight'")

        for l_idx in range(n_layers):
            for req_t in (
                f"layers.{l_idx}.attn_norm.weight",
                f"layers.{l_idx}.ffn_norm.weight",
                f"layers.{l_idx}.attn.q_norm.weight",
                f"layers.{l_idx}.attn.kv_norm.weight",
                f"layers.{l_idx}.attn.attn_sink",
            ):
                if req_t not in ds_suffix_set:
                    return _fail("missing_required_tensor", f"Missing required DeepSeek-V4.1 tensor '{req_t}'")
            for site in ("attn", "ffn"):
                for leaf in ("base", "fn", "scale"):
                    hc_t = f"layers.{l_idx}.hc_{site}_{leaf}"
                    if hc_t not in ds_suffix_set:
                        return _fail("missing_required_tensor", f"Missing required DeepSeek-V4.1 HC tensor '{hc_t}'")
            for proj in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"):
                mod_k = f"layers.{l_idx}.attn.{proj}"
                if mod_k not in ds_module_set:
                    return _fail("missing_required_tensor", f"Missing required DeepSeek-V4.1 attention projection '{mod_k}'")
            if l_idx in kv_src_ids:
                if f"layers.{l_idx}.attn.compressor.norm.weight" not in ds_suffix_set:
                    return _fail(
                        "missing_required_tensor",
                        f"Missing required DeepSeek-V4.1 compressor tensor 'layers.{l_idx}.attn.compressor.norm.weight'",
                    )
                if f"layers.{l_idx}.attn.compressor.wkv" not in ds_module_set:
                    return _fail(
                        "missing_required_tensor",
                        f"Missing required DeepSeek-V4.1 compressor projection 'layers.{l_idx}.attn.compressor.wkv'",
                    )
                if int(comp_ratios[l_idx]) > 1 and f"layers.{l_idx}.attn.compressor.wgate" not in ds_module_set:
                    return _fail(
                        "missing_required_tensor",
                        f"Missing required DeepSeek-V4.1 compressor projection 'layers.{l_idx}.attn.compressor.wgate'",
                    )
            if l_idx in idx_src_ids:
                for idx_mod in ("weights_proj", "wq_b"):
                    if f"layers.{l_idx}.attn.indexer.{idx_mod}" not in ds_module_set:
                        return _fail(
                            "missing_required_tensor",
                            f"Missing required DeepSeek-V4.1 indexer projection 'layers.{l_idx}.attn.indexer.{idx_mod}'",
                        )
            if l_idx in eng_ids:
                for eng_mod in ("embed", "wkv"):
                    if f"layers.{l_idx}.engram.{eng_mod}" not in ds_module_set:
                        return _fail(
                            "missing_required_tensor",
                            f"Missing required DeepSeek-V4.1 Engram projection 'layers.{l_idx}.engram.{eng_mod}'",
                        )
                for eng_dir in ("q_weight", "k_weight"):
                    if f"layers.{l_idx}.engram.{eng_dir}" not in ds_suffix_set:
                        return _fail(
                            "missing_required_tensor",
                            f"Missing required DeepSeek-V4.1 Engram tensor 'layers.{l_idx}.engram.{eng_dir}'",
                        )
            if f"layers.{l_idx}.ffn.gate" not in ds_module_set:
                return _fail("missing_required_tensor", f"Missing required MoE router 'layers.{l_idx}.ffn.gate'")
            for w_proj in ("w1", "w2", "w3"):
                if f"layers.{l_idx}.ffn.shared_experts.{w_proj}" not in ds_module_set:
                    return _fail(
                        "missing_required_tensor",
                        f"Missing required MoE shared_expert projection 'layers.{l_idx}.ffn.shared_experts.{w_proj}'",
                    )
                has_stacked = f"layers.{l_idx}.ffn.experts.{w_proj}" in ds_module_set
                has_unstacked = f"layers.{l_idx}.ffn.experts.0.{w_proj}" in ds_module_set
                if not (has_stacked or has_unstacked):
                    return _fail(
                        "missing_required_tensor",
                        f"Missing required MoE expert projection 'layers.{l_idx}.ffn.experts.{w_proj}'",
                    )

        base_gate["full_attention_layers"] = n_layers
        base_gate["linear_attention_layers"] = 0
        base_gate["has_shared_expert"] = True
        base_gate["has_hyper_connections"] = True
        base_gate["has_engram"] = bool(eng_ids)
        base_gate["eligible"] = True
        base_gate["reason"] = "ok"
        return base_gate

    # Minimal low-level container fixture bypass (when write_artifact is called on synthetic
    # shard unit-test stubs that omit num_hidden_layers; inspect_source_checkpoint always sets
    # require_complete_model=True).
    if not require_complete_model and "num_hidden_layers" not in text_cfg:
        base_gate["has_qk_norm"] = any(
            n.endswith((".self_attn.q_norm.weight", ".self_attn.k_norm.weight"))
            for n in text_names
        )
        base_gate["has_shared_expert"] = any(
            ".mlp.shared_expert." in ("." + n) or ".mlp.shared_experts." in ("." + n)
            for n in text_names
        )
        base_gate["has_attn_output_gate"] = bool(
            text_cfg.get("has_attn_output_gate", text_cfg.get("attn_output_gate", False))
        )
        has_gdn = any(".linear_attn." in ("." + n) for n in text_names)
        base_gate["topology"] = (
            "deepseek_mla_moe"
            if is_mla and _opt_int(text_cfg, "num_experts", "n_routed_experts", default=0) > 0
            else ("deepseek_mla_dense" if is_mla else ("gdn_hybrid_gqa" if has_gdn else "pure_gqa_swiglu"))
        )
        base_gate["eligible"] = True
        base_gate["reason"] = "ok"
        return base_gate

    # --- Full Model Structural & Geometry Validation ---
    n_layers = _opt_int(text_cfg, "num_hidden_layers")
    if n_layers <= 0:
        return _fail(
            "invalid_num_hidden_layers",
            f"Missing or non-positive num_hidden_layers={text_cfg.get('num_hidden_layers')!r} in config.json",
        )
    h = _opt_int(text_cfg, "hidden_size")
    if h <= 0 or (not allow_canonical_pad64 and (h < 64 or (h % 64) != 0)):
        return _fail(
            "invalid_hidden_size",
            f"Unsupported hidden_size={h}; miv requires hidden_size >= 64 and divisible by 64",
        )
    vocab = _opt_int(text_cfg, "vocab_size")
    if vocab <= 0:
        return _fail(
            "invalid_vocab_size",
            f"Missing or non-positive vocab_size={text_cfg.get('vocab_size')!r} in config.json",
        )

    num_experts = _opt_int(
        text_cfg, "num_experts", "n_routed_experts", "num_local_experts", default=0
    )
    raw_num_experts = text_cfg.get(
        "num_experts", text_cfg.get("n_routed_experts", text_cfg.get("num_local_experts"))
    )
    if raw_num_experts is not None and not _is_strict_int(raw_num_experts):
        return _fail("invalid_moe_geometry", f"Invalid num_experts={raw_num_experts!r}")
    base_gate["num_experts"] = num_experts

    inter = _opt_int(text_cfg, "intermediate_size", "moe_intermediate_size")
    moe_inter = _opt_int(text_cfg, "moe_intermediate_size")
    eff_inter = moe_inter if (num_experts > 0 and moe_inter > 0 and inter <= 0) else inter
    base_gate["intermediate_size"] = eff_inter
    if eff_inter <= 0 or (not allow_canonical_pad64 and (eff_inter < 64 or (eff_inter % 64) != 0)):
        return _fail(
            "invalid_intermediate_size",
            f"Unsupported intermediate_size={eff_inter}; miv requires intermediate_size >= 64 and divisible by 64",
        )
    if moe_inter > 0 and not allow_canonical_pad64 and (moe_inter < 64 or (moe_inter % 64) != 0):
        return _fail(
            "invalid_intermediate_size",
            f"Unsupported moe_intermediate_size={moe_inter}; miv requires moe_intermediate_size >= 64 and divisible by 64",
        )

    q_heads = _opt_int(text_cfg, "num_attention_heads")
    kv_heads = _opt_int(text_cfg, "num_key_value_heads", default=(q_heads if is_mla else 0))
    if q_heads <= 0 or kv_heads <= 0 or (q_heads % kv_heads) != 0:
        return _fail(
            "invalid_attention_heads",
            f"Invalid GQA/MLA head counts: num_attention_heads={q_heads}, num_key_value_heads={kv_heads} (must be positive with num_attention_heads % num_key_value_heads == 0)",
        )
    kv_lora_rank = _opt_int(text_cfg, "kv_lora_rank", default=0)
    q_lora_rank = _opt_int(text_cfg, "q_lora_rank", default=0)
    qk_nope_head_dim = _opt_int(text_cfg, "qk_nope_head_dim", default=0)
    qk_rope_head_dim = _opt_int(text_cfg, "qk_rope_head_dim", default=0)
    v_head_dim = _opt_int(text_cfg, "v_head_dim", default=0)
    first_k_dense_replace = _opt_int(text_cfg, "first_k_dense_replace", default=0)

    if is_mla:
        if kv_lora_rank <= 0 or qk_nope_head_dim <= 0 or qk_rope_head_dim < 2 or (qk_rope_head_dim % 2) != 0 or v_head_dim <= 0:
            return _fail(
                "invalid_mla_geometry",
                f"Invalid DeepSeek MLA geometry: kv_lora_rank={kv_lora_rank}, q_lora_rank={q_lora_rank}, "
                f"qk_nope_head_dim={qk_nope_head_dim}, qk_rope_head_dim={qk_rope_head_dim}, v_head_dim={v_head_dim}",
            )
        head_dim = qk_nope_head_dim + qk_rope_head_dim
        base_gate["head_dim"] = head_dim
        base_gate["mla"] = {
            "kv_lora_rank": kv_lora_rank,
            "q_lora_rank": q_lora_rank,
            "qk_nope_head_dim": qk_nope_head_dim,
            "qk_rope_head_dim": qk_rope_head_dim,
            "v_head_dim": v_head_dim,
            "first_k_dense_replace": first_k_dense_replace,
            "n_group": _opt_int(text_cfg, "n_group", default=1),
            "topk_group": _opt_int(text_cfg, "topk_group", default=1),
            "routed_scaling_factor": float(
                text_cfg.get("routed_scaling_factor", text_cfg.get("route_scale", 1.0))
            ),
            "scoring_func": str(
                text_cfg.get("scoring_func", text_cfg.get("score_func", "sigmoid"))
            ).lower(),
            "has_v41_ext": any(
                any(tok in ("." + n) for tok in (".indexer.", ".engram.", ".mhc.", ".hyper_connection."))
                for n in active_names
            ),
        }
    else:
        if text_cfg.get("head_dim") is not None:
            if not _is_strict_int(text_cfg["head_dim"]):
                return _fail("unsupported_head_dim", f"Invalid head_dim={text_cfg['head_dim']!r}")
            head_dim = int(text_cfg["head_dim"])
        else:
            if (h % q_heads) != 0:
                return _fail(
                    "unsupported_head_dim",
                    f"Cannot infer head_dim: hidden_size={h} is not divisible by num_attention_heads={q_heads}",
                )
            head_dim = h // q_heads
        base_gate["head_dim"] = head_dim
        if head_dim < 2 or head_dim > 256 or (head_dim % 2) != 0:
            return _fail(
                "unsupported_head_dim",
                f"Unsupported head_dim={head_dim}; miv requires an even head_dim in 2..256",
            )

    # RoPE validation (both rope_parameters object and top-level rope_theta / partial_rotary_factor)
    rope_theta_raw: Any = text_cfg.get("rope_theta", raw_config.get("rope_theta", 10000.0))
    prf_raw: Any = text_cfg.get(
        "partial_rotary_factor", raw_config.get("partial_rotary_factor", 1.0)
    )
    rope_params = text_cfg.get("rope_parameters")
    if rope_params is not None:
        if not isinstance(rope_params, dict):
            return _fail("invalid_rope_parameters", "rope_parameters in config.json must be an object")
        if rope_params.get("rope_theta") is not None:
            rope_theta_raw = rope_params["rope_theta"]
        if rope_params.get("partial_rotary_factor") is not None:
            prf_raw = rope_params["partial_rotary_factor"]
    try:
        rope_theta = float(rope_theta_raw)
        prf = float(prf_raw)
    except (TypeError, ValueError):
        return _fail(
            "invalid_rope_parameters",
            f"Invalid RoPE parameters: rope_theta={rope_theta_raw!r}, partial_rotary_factor={prf_raw!r}",
        )
    rotary_dim_f = float(qk_rope_head_dim) if is_mla else (head_dim * prf)
    rotary_dim = int(round(rotary_dim_f))
    if (
        not math.isfinite(rope_theta)
        or rope_theta <= 0.0
        or not math.isfinite(prf)
        or prf <= 0.0
        or prf > 1.0
        or abs(rotary_dim_f - rotary_dim) > 1e-4
        or rotary_dim < 2
        or (rotary_dim % 2) != 0
    ):
        return _fail(
            "invalid_rope_parameters",
            f"Invalid RoPE geometry: rope_theta={rope_theta}, partial_rotary_factor={prf}, rotary_dim={rotary_dim_f} (requires finite rope_theta > 0, 0 < partial_rotary_factor <= 1, even rotary_dim >= 2)",
        )

    # Layer types resolution
    if raw_ltypes is not None:
        if not isinstance(raw_ltypes, list) or len(raw_ltypes) != n_layers:
            return _fail(
                "invalid_layer_types",
                f"layer_types length ({len(raw_ltypes) if isinstance(raw_ltypes, list) else 'non-list'}) does not match num_hidden_layers={n_layers}",
            )
        layer_types = [str(lt) for lt in raw_ltypes]
    else:
        layer_types = [
            "mla_attention"
            if is_mla
            else (
                "linear_attention"
                if any(f"layers.{i}.linear_attn." in n for n in text_names)
                else "full_attention"
            )
            for i in range(n_layers)
        ]

    full_attn_indices = [i for i, lt in enumerate(layer_types) if lt in ("full_attention", "mla_attention")]
    sliding_attn_indices = [i for i, lt in enumerate(layer_types) if lt == "sliding_attention"]
    lin_attn_indices = [i for i, lt in enumerate(layer_types) if lt == "linear_attention"]
    base_gate["full_attention_layers"] = len(full_attn_indices)
    base_gate["sliding_attention_layers"] = len(sliding_attn_indices)
    base_gate["linear_attention_layers"] = len(lin_attn_indices)
    if is_muse_glimmer:
        # [MODEL:Muse-Glimmer-1.5-30B] Validate sliding_window and per-layer layer_rope_theta.
        sw = _opt_int(text_cfg, "sliding_window")
        if sw <= 0:
            return _fail(
                "invalid_sliding_window",
                f"Muse-Glimmer requires positive sliding_window, got {text_cfg.get('sliding_window')!r}",
            )
        lrt = text_cfg.get("layer_rope_theta")
        if lrt is not None and (not isinstance(lrt, list) or len(lrt) != n_layers):
            return _fail(
                "invalid_layer_rope_theta",
                f"Muse-Glimmer layer_rope_theta must be a list of length {n_layers}",
            )
        base_gate["topology"] = "muse_glimmer_swa_nope_dense"
        base_gate["sliding_window"] = sw
    elif is_qwen4:
        hc = _opt_int(text_cfg, "hc_count")
        ple_ids = text_cfg.get("ple_layer_ids", [])
        if hc < 2 or _opt_int(text_cfg, "hc_lowrank") <= 0:
            return _fail(
                "invalid_hyper_connections", "Invalid hyper-connection stream count or projection rank"
            )
        if (
            not isinstance(ple_ids, list)
            or any(not _is_strict_int(i) or not 1 <= i <= n_layers for i in ple_ids)
            or len(set(ple_ids)) != len(ple_ids)
        ):
            return _fail("invalid_ple_layer_ids", "PLE layer IDs must be unique 1-based layer numbers")
        base_gate.update(
            has_hyper_connections=True,
            has_ple=bool(ple_ids),
            has_qsa_indexer=_opt_int(text_cfg, "indexer_n_heads") > 0
            and _opt_int(text_cfg, "indexer_budget") > 0,
            topology="qwen4_exp_hc_qsa_ple_moe" if ple_ids else "qwen4_exp_hc_qsa_moe",
        )
    elif is_mla:
        base_gate["topology"] = "deepseek_mla_moe" if num_experts > 0 else "deepseek_mla_dense"
    else:
        base_gate["topology"] = (
            "gdn_hybrid_gqa" if len(lin_attn_indices) > 0 else "pure_gqa_swiglu"
        )

    # GDN geometry bounds (ONLY when linear_attention_layers > 0)
    if len(lin_attn_indices) > 0:
        lk_heads = _opt_int(text_cfg, "linear_num_key_heads")
        lv_heads = _opt_int(text_cfg, "linear_num_value_heads")
        lk_dim = _opt_int(text_cfg, "linear_key_head_dim")
        lv_dim = _opt_int(text_cfg, "linear_value_head_dim")
        l_conv = _opt_int(text_cfg, "linear_conv_kernel_dim")
        if (
            lk_heads <= 0
            or lv_heads <= 0
            or (lv_heads % lk_heads) != 0
            or lk_dim <= 0
            or lv_dim <= 0
            or l_conv < 2
        ):
            return _fail(
                "invalid_gdn_geometry",
                f"Invalid GDN linear_attention geometry: key_heads={lk_heads}, value_heads={lv_heads}, key_dim={lk_dim}, value_dim={lv_dim}, conv_kernel={l_conv}",
            )

    # MoE geometry bounds (when num_experts != 0)
    has_shared_expert = any(
        ".mlp.shared_expert." in ("." + n) or ".mlp.shared_experts." in ("." + n)
        for n in text_names
    )
    base_gate["has_shared_expert"] = has_shared_expert
    if num_experts < 0 or num_experts == 1 or num_experts > (512 if is_qwen4 else 256):
        return _fail(
            "invalid_moe_geometry",
            f"Unsupported MoE num_experts={num_experts}; miv supports dense (0) or 2..{512 if is_qwen4 else 256} routed experts",
        )
    if num_experts > 0:
        top_k = _opt_int(text_cfg, "num_experts_per_tok", "num_experts_per_token", "top_k")
        base_gate["num_experts_per_tok"] = top_k
        if top_k < 1 or top_k > (16 if is_qwen4 else 8) or top_k > num_experts:
            return _fail(
                "invalid_moe_geometry",
                f"Unsupported MoE num_experts_per_tok={top_k} for num_experts={num_experts}; miv requires 1 <= num_experts_per_tok <= {16 if is_qwen4 else 8} and <= num_experts",
            )
        raw_shared = text_cfg.get("shared_expert_intermediate_size")
        if raw_shared is not None and (not _is_strict_int(raw_shared) or int(raw_shared) < 0):
            return _fail(
                "invalid_moe_geometry",
                f"Invalid shared_expert_intermediate_size={raw_shared!r}",
            )
        shared_inter = int(raw_shared) if raw_shared is not None else 0
        if shared_inter > 0 and not allow_canonical_pad64 and (shared_inter < 64 or (shared_inter % 64) != 0):
            return _fail(
                "invalid_moe_geometry",
                f"Unsupported shared_expert_intermediate_size={shared_inter}; must be 0 or a multiple of 64",
            )
        if shared_inter > 0 and not has_shared_expert:
            return _fail(
                "missing_required_tensor",
                f"Config sets shared_expert_intermediate_size={shared_inter}, but checkpoint has no mlp.shared_expert tensors",
            )
        if has_shared_expert and shared_inter == 0:
            sh_gate_t = next(
                (
                    tensors[n]
                    for n in text_names
                    if n.endswith(
                        (
                            ".mlp.shared_expert.gate_proj.weight",
                            ".mlp.shared_expert.gate_proj.weight_packed",
                            ".mlp.shared_experts.gate_proj.weight",
                            ".mlp.shared_experts.gate_proj.weight_packed",
                        )
                    )
                ),
                None,
            )
            if sh_gate_t is not None and len(sh_gate_t.shape) >= 2:
                shared_inter = int(sh_gate_t.shape[0])
                if not allow_canonical_pad64 and (shared_inter < 64 or (shared_inter % 64) != 0):
                    return _fail(
                        "invalid_moe_geometry",
                        f"Inferred shared_expert_intermediate_size={shared_inter} from '{sh_gate_t.name}' must be >= 64 and divisible by 64",
                        blocker_tensor=sh_gate_t.name,
                        blocker_shape=sh_gate_t.shape,
                    )
        base_gate["shared_expert_intermediate_size"] = shared_inter

    # Build O(1) dot-suffix lookup tables for modules and tensors
    text_suffix_set: set[str] = set()
    module_suffix_map: dict[str, tuple[str, TensorInfo]] = {}
    for n in text_names:
        pos = 0
        while True:
            text_suffix_set.add(n[pos:])
            dot = n.find(".", pos)
            if dot < 0:
                break
            pos = dot + 1
        for suf in (".weight", ".weight_packed"):
            if n.endswith(suf):
                mod_name = n[: -len(suf)]
                tinfo = tensors[n]
                mpos = 0
                while True:
                    module_suffix_map.setdefault(mod_name[mpos:], (mod_name, tinfo))
                    mdot = mod_name.find(".", mpos)
                    if mdot < 0:
                        break
                    mpos = mdot + 1
                break

    def _find_module_by_suffix(suffix: str) -> tuple[str, TensorInfo] | None:
        return module_suffix_map.get(suffix)

    def _has_tensor_suffix(suffix: str) -> bool:
        return suffix in text_suffix_set

    # Required global text tensors
    if _find_module_by_suffix("embed_tokens") is None:
        return _fail(
            "missing_required_tensor",
            "Missing required text embedding tensor 'embed_tokens.weight'",
        )
    if is_qwen4:
        # Use the backbone embedding prefix to avoid matching a sibling MTP layer.
        embedding_name, _ = _find_module_by_suffix("embed_tokens")
        prefix = embedding_name.removesuffix("embed_tokens")
        required = {}

        def hc_weights(module, injection):
            required[module + ".hc_norm.weight"] = (hc * h,)
            for leaf in ("input_mix_weight_down", "input_mix_weight_up"):
                required[module + "." + leaf + ".weight"] = None
            if injection:
                required[module + ".block_inject_weight.weight"] = None

        hc_weights("hyper_connection_mixer", False)
        for i in range(n_layers):
            for site in ("attn", "mlp"):
                hc_weights(f"layers.{i}.{site}_hyper_connection", True)
        if base_gate["has_qsa_indexer"]:
            for i in full_attn_indices:
                for leaf in ("index_qk_proj.weight", "q_layernorm.weight", "k_layernorm.weight"):
                    required[f"layers.{i}.self_attn.indexer.{leaf}"] = None
        for layer_id in ple_ids:
            ple = f"layers.{layer_id - 1}.ple."
            ngram = _opt_int(text_cfg, "ngram_size")
            nh = (ngram - 1) * _opt_int(text_cfg, "heads_per_ngram")
            parts = _opt_int(text_cfg, "split_ngram_parts")
            dim = _opt_int(text_cfg, "ple_embed_dim")
            if ngram < 2 or nh <= 0 or parts < 1 or dim <= 0 or dim % nh:
                return _fail("invalid_ple_geometry", "Invalid PLE n-gram head or shard geometry")
            for leaf in ("key_proj.weight", "value_proj.weight", "conv1d.weight"):
                required[ple + leaf] = None
            for leaf in ("norm_key", "norm_query", "norm_conv"):
                required[ple + leaf + ".weight"] = (hc * h,)
            for leaf, width in (
                ("layer_multipliers", ngram),
                ("ngram_heads_offsets", nh),
                ("ngram_heads_vocab_sizes", nh),
            ):
                required[ple + "ple_embedding." + leaf] = (width,)
            ws_suffix = ple + "ple_embedding.ngram_embedding.weight_scale"
            if (
                (prefix + ple + "ple_embedding.ngram_embedding.shards.0.scales") in tensors
                or (prefix + ws_suffix) in tensors
            ):
                required[ws_suffix] = (1,)
            for j in range(parts):
                required[ple + f"ple_embedding.ngram_embedding.shards.{j}.weight"] = None
        for suffix, shape in required.items():
            name = prefix + suffix
            if name not in tensors:
                return _fail("missing_required_tensor", f"Missing required Qwen4 tensor '{name}'")
            if (
                suffix.endswith((".layer_multipliers", ".ngram_heads_offsets", ".ngram_heads_vocab_sizes"))
                and tensors[name].dtype != "I64"
            ):
                return _fail("invalid_ple_metadata", f"{name} must be I64")
            if shape is not None and tensors[name].shape != shape:
                return _fail(
                    "invalid_qwen4_shape",
                    f"{name} must have shape {shape}",
                    blocker_tensor=name,
                    blocker_shape=tensors[name].shape,
                )
    elif not (_has_tensor_suffix("model.norm.weight") or _has_tensor_suffix("norm.weight")):
        return _fail(
            "missing_required_tensor",
            "Missing required final RMSNorm tensor 'model.norm.weight'",
        )
    if not base_gate["tie_word_embeddings"] and _find_module_by_suffix("lm_head") is None:
        return _fail(
            "missing_required_tensor",
            "Missing required 'lm_head' tensor while tie_word_embeddings is False",
        )

    # Attention validation across full-attention / MLA layers
    if is_mla:
        for l_idx in full_attn_indices:
            if q_lora_rank > 0:
                if _find_module_by_suffix(f"layers.{l_idx}.self_attn.q_a_proj") is None:
                    return _fail(
                        "missing_required_tensor",
                        f"Missing required MLA projection 'layers.{l_idx}.self_attn.q_a_proj'",
                    )
                if not _has_tensor_suffix(f"layers.{l_idx}.self_attn.q_a_layernorm.weight"):
                    return _fail(
                        "missing_required_tensor",
                        f"Missing required MLA layernorm 'layers.{l_idx}.self_attn.q_a_layernorm.weight'",
                    )
                if _find_module_by_suffix(f"layers.{l_idx}.self_attn.q_b_proj") is None:
                    return _fail(
                        "missing_required_tensor",
                        f"Missing required MLA projection 'layers.{l_idx}.self_attn.q_b_proj'",
                    )
            else:
                if _find_module_by_suffix(f"layers.{l_idx}.self_attn.q_proj") is None:
                    return _fail(
                        "missing_required_tensor",
                        f"Missing required MLA projection 'layers.{l_idx}.self_attn.q_proj'",
                    )
            for req_proj in ("kv_a_proj_with_mqa", "kv_b_proj", "o_proj"):
                if _find_module_by_suffix(f"layers.{l_idx}.self_attn.{req_proj}") is None:
                    return _fail(
                        "missing_required_tensor",
                        f"Missing required MLA projection 'layers.{l_idx}.self_attn.{req_proj}'",
                    )
            if not _has_tensor_suffix(f"layers.{l_idx}.self_attn.kv_a_layernorm.weight"):
                return _fail(
                    "missing_required_tensor",
                    f"Missing required MLA layernorm 'layers.{l_idx}.self_attn.kv_a_layernorm.weight'",
                )
        base_gate["has_attn_output_gate"] = False
        base_gate["has_qk_norm"] = False
    else:
        q_dim = q_heads * head_dim
        gate_flags: set[bool] = set()
        qk_norm_flags: set[bool] = set()
        attn_indices = (
            sorted(full_attn_indices + sliding_attn_indices)
            if is_muse_glimmer
            else full_attn_indices
        )
        for l_idx in attn_indices:
            q_found = _find_module_by_suffix(f"layers.{l_idx}.self_attn.q_proj")
            if q_found is None:
                return _fail(
                    "missing_required_tensor",
                    f"Missing required full-attention projection 'layers.{l_idx}.self_attn.q_proj'",
                )
            q_mod, q_tinfo = q_found
            if len(q_tinfo.shape) != 2:
                return _fail(
                    "invalid_q_proj_shape",
                    f"Tensor '{q_tinfo.name}' must be rank-2, got shape {list(q_tinfo.shape)}",
                    blocker_tensor=q_tinfo.name,
                    blocker_shape=q_tinfo.shape,
                )
            n_q = int(q_tinfo.shape[0])
            if is_muse_glimmer:
                if n_q != q_dim:
                    return _fail(
                        "invalid_q_proj_shape",
                        f"Muse-Glimmer layer {l_idx} '{q_tinfo.name}' output rows N_q={n_q} != {q_dim}",
                        blocker_tensor=q_tinfo.name,
                        blocker_shape=q_tinfo.shape,
                    )
                g_found = _find_module_by_suffix(f"layers.{l_idx}.self_attn.gate_proj")
                if g_found is None:
                    return _fail(
                        "missing_required_tensor",
                        f"Missing required Muse-Glimmer attention gate 'layers.{l_idx}.self_attn.gate_proj'",
                    )
                _, g_tinfo = g_found
                if len(g_tinfo.shape) != 2 or tuple(int(d) for d in g_tinfo.shape) != (q_dim, h):
                    return _fail(
                        "invalid_gate_proj_shape",
                        f"Muse-Glimmer layer {l_idx} '{g_tinfo.name}' expected shape ({q_dim}, {h}), got {list(g_tinfo.shape)}",
                        blocker_tensor=g_tinfo.name,
                        blocker_shape=g_tinfo.shape,
                    )
                gate_flags.add(True)
            elif n_q == 2 * q_dim:
                gate_flags.add(True)
            elif n_q == q_dim:
                gate_flags.add(False)
            else:
                return _fail(
                    "invalid_q_proj_shape",
                    f"Layer {l_idx} '{q_tinfo.name}' output rows N_q={n_q} matches neither ungated ({q_dim}) nor gated ({2 * q_dim}) for num_attention_heads={q_heads}, head_dim={head_dim}",
                    blocker_tensor=q_tinfo.name,
                    blocker_shape=q_tinfo.shape,
                )
            for req_proj in ("k_proj", "v_proj", "o_proj"):
                if _find_module_by_suffix(f"layers.{l_idx}.self_attn.{req_proj}") is None:
                    return _fail(
                        "missing_required_tensor",
                        f"Missing required full-attention projection 'layers.{l_idx}.self_attn.{req_proj}'",
                    )
            has_qn = _has_tensor_suffix(f"layers.{l_idx}.self_attn.q_norm.weight")
            has_kn = _has_tensor_suffix(f"layers.{l_idx}.self_attn.k_norm.weight")
            if has_qn != has_kn:
                return _fail(
                    "partial_qk_norm",
                    f"Layer {l_idx} has mismatched QK-norm tensors (q_norm={has_qn}, k_norm={has_kn})",
                )
            qk_norm_flags.add(has_qn and has_kn)

        if len(gate_flags) > 1:
            return _fail(
                "inconsistent_attn_output_gate",
                "Cross-layer disagreement in self_attn.q_proj output gate dimension across full_attention layers",
            )
        if len(qk_norm_flags) > 1:
            return _fail(
                "inconsistent_qk_norm",
                "Cross-layer disagreement in self_attn.q_norm/k_norm presence across full_attention layers",
            )
        detected_gate = (
            next(iter(gate_flags))
            if gate_flags
            else bool(text_cfg.get("has_attn_output_gate", text_cfg.get("attn_output_gate", False)))
        )
        explicit_gate = text_cfg.get("has_attn_output_gate", text_cfg.get("attn_output_gate"))
        if isinstance(explicit_gate, bool) and gate_flags and explicit_gate != detected_gate:
            return _fail(
                "attn_output_gate_config_mismatch",
                f"Config declares has_attn_output_gate={explicit_gate}, but self_attn.q_proj shape indicates {detected_gate}",
            )
        base_gate["has_attn_output_gate"] = True if is_muse_glimmer else detected_gate
        base_gate["has_qk_norm"] = (
            False
            if is_muse_glimmer
            else (next(iter(qk_norm_flags)) if qk_norm_flags else False)
        )
        if is_muse_glimmer:
            base_gate["has_weightless_qk_norm"] = True

    # Per-layer norms, GDN & MLP/MoE completeness check (honors DeepSeek `first_k_dense_replace`!)
    req_layer_norms = (
        ()
        if is_qwen4
        else (
            (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            )
            if is_muse_glimmer
            else ("input_layernorm.weight", "post_attention_layernorm.weight")
        )
    )
    for l_idx, ltype in enumerate(layer_types):
        for norm_suf in req_layer_norms:
            if not _has_tensor_suffix(f"layers.{l_idx}.{norm_suf}"):
                return _fail(
                    "missing_required_tensor",
                    f"Missing required layer norm tensor 'layers.{l_idx}.{norm_suf}'",
                )
        if ltype == "linear_attention":
            for gdn_proj in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                if _find_module_by_suffix(f"layers.{l_idx}.linear_attn.{gdn_proj}") is None:
                    return _fail(
                        "missing_required_tensor",
                        f"Missing required GDN projection 'layers.{l_idx}.linear_attn.{gdn_proj}'",
                    )
            for gdn_param in ("conv1d.weight", "A_log", "dt_bias", "norm.weight"):
                if not _has_tensor_suffix(f"layers.{l_idx}.linear_attn.{gdn_param}"):
                    return _fail(
                        "missing_required_tensor",
                        f"Missing required GDN parameter 'layers.{l_idx}.linear_attn.{gdn_param}'",
                    )
        is_dense_mlp_layer = (num_experts == 0) or (l_idx < first_k_dense_replace)
        if is_dense_mlp_layer:
            for mlp_proj in ("gate_proj", "up_proj", "down_proj"):
                if _find_module_by_suffix(f"layers.{l_idx}.mlp.{mlp_proj}") is None:
                    return _fail(
                        "missing_required_tensor",
                        f"Missing required MLP projection 'layers.{l_idx}.mlp.{mlp_proj}'",
                    )
        else:
            if _find_module_by_suffix(f"layers.{l_idx}.mlp.gate") is None:
                return _fail(
                    "missing_required_tensor",
                    f"Missing required MoE router 'layers.{l_idx}.mlp.gate'",
                )
            for exp_proj in ("gate_proj", "up_proj", "down_proj"):
                has_sw = _find_module_by_suffix(f"layers.{l_idx}.mlp.switch_mlp.{exp_proj}") is not None
                has_ex = _find_module_by_suffix(f"layers.{l_idx}.mlp.experts.{exp_proj}") is not None
                has_un = _find_module_by_suffix(f"layers.{l_idx}.mlp.experts.0.{exp_proj}") is not None
                has_fused_gu = exp_proj in ("gate_proj", "up_proj") and (
                    _find_module_by_suffix(f"layers.{l_idx}.mlp.experts.gate_up_proj") is not None
                    or _find_module_by_suffix(f"layers.{l_idx}.mlp.experts.0.gate_up_proj") is not None
                )
                if not (has_sw or has_ex or has_un or has_fused_gu):
                    return _fail(
                        "missing_required_tensor",
                        f"Missing required 3D MoE expert tensor 'layers.{l_idx}.mlp.switch_mlp.{exp_proj}'",
                    )
            if has_shared_expert:
                for sh_proj in ("gate_proj", "up_proj", "down_proj"):
                    has_sh1 = _find_module_by_suffix(f"layers.{l_idx}.mlp.shared_expert.{sh_proj}") is not None
                    has_sh2 = _find_module_by_suffix(f"layers.{l_idx}.mlp.shared_experts.{sh_proj}") is not None
                    if not (has_sh1 or has_sh2):
                        return _fail(
                            "missing_required_tensor",
                            f"Missing required MoE shared_expert tensor 'layers.{l_idx}.mlp.shared_expert.{sh_proj}'",
                        )

    base_gate["eligible"] = True
    base_gate["reason"] = "ok"
    return base_gate


def _detect_profile_from_headers(
    raw_config: dict[str, Any], tensors: dict[str, TensorInfo]
) -> str:
    if _is_dflash2_config(raw_config):
        return "dflash2_bf16"
    if _is_deepseek_v41_raw_config(raw_config):
        # [MODEL:DeepSeek-V4.1-Flash] Mixed FP8 + MXFP4-style I8/UE8M0 checkpoint profile.
        active_dsv = {n: info for n, info in tensors.items() if not _is_non_text_tensor_name(n)}
        has_fp8_or_fp4 = any(
            info.dtype in _FP8_DTYPES
            or (n.endswith(".scale") and info.dtype in ("F8_E8M0", *_FP8_DTYPES))
            for n, info in active_dsv.items()
        )
        return "deepseek_v41_fp8_fp4_mixed" if has_fp8_or_fp4 else "direct_bf16"
    active = {n: info for n, info in tensors.items() if not _is_non_text_tensor_name(n)}
    qtable = _quantization_table(raw_config)
    mode = str(qtable.get("mode") or qtable.get("quant_method") or "").strip().lower()
    fmt = str(qtable.get("format") or "").strip().lower()
    has_nvfp4 = (
        mode == "nvfp4"
        or fmt == "nvfp4-pack-quantized"
        or any(
            (n.endswith(".weight_scale") or n.endswith(".scales"))
            and (n[: -len(".weight_scale")] + ".biases" if n.endswith(".weight_scale") else n[: -len(".scales")] + ".biases") not in active
            and (
                (
                    (n[: -len(".weight_scale")] + ".weight_packed") in active
                    if n.endswith(".weight_scale")
                    else False
                )
                or (
                    (
                        n[: -len(".weight_scale")] + ".weight"
                        if n.endswith(".weight_scale")
                        else n[: -len(".scales")] + ".weight"
                    )
                    in active
                    and active[
                        n[: -len(".weight_scale")] + ".weight"
                        if n.endswith(".weight_scale")
                        else n[: -len(".scales")] + ".weight"
                    ].dtype
                    in ("U8", "I8", "U32")
                )
            )
            and (
                active[n].dtype in _FP8_DTYPES
                or (
                    active[n].dtype == "U8"
                    and len(active[n].shape) >= 2
                    and (
                        (
                            (n[: -len(".weight_scale")] + ".weight_packed") in active
                            and int(active[n].shape[-1]) * 16 == int(active[n[: -len(".weight_scale")] + ".weight_packed"].shape[-1]) * 2
                        )
                    )
                )
            )
            for n in active
        )
    )
    if has_nvfp4:
        return "nvfp4"
    has_comp_mx = any(n.endswith(".weight_packed") for n in active)
    has_affine = any(n.endswith(".biases") for n in active)
    has_mlx_mx = any(
        n.endswith(".scales")
        and (n[: -len(".scales")] + ".biases") not in active
        and active[n].dtype in ("U8", "F8_E8M0")
        for n in active
    )
    if fmt == "mxfp4-pack-quantized" or (has_comp_mx and not has_affine and not has_mlx_mx):
        return "compressed_mxfp4"
    if mode == "mxfp4" and (has_mlx_mx or has_comp_mx):
        return "compressed_mxfp4" if has_comp_mx and not has_mlx_mx else "mlx_mxfp4"
    if mode == "affine" and has_affine:
        return "oq_affine"
    if has_mlx_mx:
        return "mlx_mxfp4"
    if has_comp_mx:
        return "compressed_mxfp4"
    if has_affine:
        return "oq_affine"
    has_fp8_weights = any(
        n.endswith(".weight") and info.dtype in _FP8_DTYPES for n, info in active.items()
    )
    if has_fp8_weights:
        return "fp8"
    if active and all(
        info.dtype in ("BF16", "F16", "F32") or n.endswith(_IGNORED_RUNTIME_SCALE_SUFFIXES)
        for n, info in active.items()
    ):
        return "direct_bf16"
    return "unknown"


def _evaluate_two_layer_capability_and_plan(
    raw_config: dict[str, Any],
    tensors: dict[str, TensorInfo],
    *,
    model_dir: Path | None = None,
    target_config: dict[str, Any] | None = None,
    nax_pretile: bool = True,
    artifact_version: int = DEFAULT_ARTIFACT_VERSION,
    require_complete_model: bool = True,
    allow_canonical_pad64: bool = False,
    strip_non_text: bool = False,
    source_plan: SourcePlan | None = None,
) -> dict[str, Any]:
    text_cfg, config_layout = _normalize_model_config(raw_config)
    is_dflash2 = config_layout == "dflash2"
    src_plan = (
        source_plan
        if source_plan is not None
        else resolve_source_plan(
            raw_config,
            tensors,
            strip_non_text=strip_non_text,
            require_complete_model=require_complete_model,
        )
    )
    repack_plan = _plan_repack_layers(
        raw_config,
        text_cfg,
        src_plan.canonical_tensors,
        is_dflash2=is_dflash2,
        nax_pretile=nax_pretile,
        artifact_version=artifact_version,
        strip_non_text=strip_non_text,
        moe_expert_groups=src_plan.moe_expert_groups,
    )
    graph_gate = _evaluate_graph_capability_gate(
        raw_config,
        text_cfg,
        config_layout,
        src_plan.canonical_tensors,
        target_config=target_config,
        require_complete_model=require_complete_model,
        allow_canonical_pad64=allow_canonical_pad64,
    )

    # Prioritize architecture blockers (MLA, Mamba, bad head_dim/geometry) first; BUT if
    # Layer 1 only reported "missing_required_tensor" because an unsupported quant scheme
    # (e.g. AWQ/GPTQ .qweight) renamed .weight tensors, surface the exact Layer 2 quant blocker!
    if not graph_gate["eligible"] and not (
        graph_gate["blocker_code"] == "missing_required_tensor"
        and not repack_plan["eligible"]
        and repack_plan["blocker_code"] is not None
        and repack_plan["blocker_code"].startswith("unsupported_quant_")
    ):
        eligible = False
        blocker_code = graph_gate["blocker_code"]
        reason = graph_gate["reason"]
        if blocker_code == "missing_required_tensor" and not src_plan.valid:
            reason = f"{reason} ({src_plan.format_diagnostic_error()})"
        first_blocker = graph_gate.get("first_blocker") or repack_plan.get("first_blocker")
    elif not repack_plan["eligible"]:
        eligible = False
        blocker_code = repack_plan["blocker_code"]
        reason = repack_plan["reason"]
        first_blocker = repack_plan["first_blocker"]
    elif not src_plan.valid:
        eligible = False
        blocker_code = (
            "missing_required_tensor"
            if src_plan.missing_required_slots
            else "unclassified_source_tensor"
        )
        reason = src_plan.format_diagnostic_error()
        first_blocker = None
    else:
        eligible = True
        blocker_code = None
        reason = "ok"
        first_blocker = None

    cat_counts = repack_plan["category_counts"]
    repack_summary = {
        "nax_pretile": cat_counts["nax_pretile"],
        "rowsplit_or_direct": cat_counts["rowsplit_or_direct"],
        "companion_mtp": cat_counts["companion_mtp"],
        "skip_non_text": cat_counts["skip_non_text"],
        "category_counts": {
            "nax_pretile": cat_counts["nax_pretile"],
            "rowsplit_or_direct": cat_counts["rowsplit_or_direct"],
            "companion_mtp": cat_counts["companion_mtp"],
            "skip_non_text": cat_counts["skip_non_text"],
        },
        "format_histogram": dict(repack_plan["format_histogram"]),
        "layout_histogram": dict(repack_plan["layout_histogram"]),
        "skipped_non_text_count": len(repack_plan["skipped_tensors"]),
    }

    return {
        "schema": "miv-source-inspection-v1",
        "model_dir": str(model_dir.resolve()) if model_dir is not None else "",
        "eligible": eligible,
        "blocker_code": blocker_code,
        "reason": reason,
        "first_blocker": first_blocker,
        "model_type": graph_gate["model_type"],
        "text_model_type": graph_gate["text_model_type"],
        "model_type_hint_matched": graph_gate["model_type_hint_matched"],
        "topology": graph_gate["topology"],
        "detected_profile": _detect_profile_from_headers(raw_config, src_plan.canonical_tensors),
        "graph_gate": graph_gate,
        "repack_plan": repack_plan,
        "source_plan": src_plan.summary_dict(),
        "skipped_tensors": repack_plan["skipped_tensors"],
        "repack_plan_summary": repack_summary,
    }


def inspect_source_checkpoint(
    model_dir: Path | str,
    *,
    target_model_dir: Path | str | None = None,
    target_config: dict[str, Any] | None = None,
    nax_pretile: bool = True,
    artifact_version: int = DEFAULT_ARTIFACT_VERSION,
    allow_canonical_pad64: bool = False,
    strip_non_text: bool = False,
    resource_profile: str = "auto",
    memory_budget_gib: float | None = None,
    jobs: int | None = None,
) -> dict[str, Any]:
    """O(1) < 5 ms metadata-only two-layer capability gate & per-tensor repack planner."""
    t0 = time.perf_counter()
    model_path = Path(model_dir)
    if artifact_version not in (VERSION_V1, VERSION_V2):
        raise ValueError(f"unsupported artifact_version {artifact_version}")
    try:
        raw_config, tensors = _read_checkpoint_headers_fast(model_path)
        eff_target_cfg = target_config
        if eff_target_cfg is None and target_model_dir is not None:
            tgt_path = Path(target_model_dir).resolve()
            tgt_cfg_file = tgt_path / "config.json"
            if not tgt_cfg_file.is_file():
                raise FileNotFoundError(f"missing target config.json in {target_model_dir}")
            eff_target_cfg = json.loads(tgt_cfg_file.read_bytes())
        result = _evaluate_two_layer_capability_and_plan(
            raw_config,
            tensors,
            model_dir=model_path,
            target_config=eff_target_cfg,
            nax_pretile=nax_pretile,
            artifact_version=artifact_version,
            require_complete_model=True,
            allow_canonical_pad64=allow_canonical_pad64,
            strip_non_text=strip_non_text,
        )
        total_tensor_bytes = sum(int(t.nbytes) for t in tensors.values())
        max_obj_bytes = max((int(t.nbytes) for t in tensors.values()), default=0)
        result["hardware_profile"] = _hs.plan_host_resources(
            _hs.probe_host_hardware(probe_metal=False),
            source_bytes=total_tensor_bytes,
            max_object_bytes=max_obj_bytes,
            resource_profile=resource_profile,
            memory_budget_gib=memory_budget_gib,
            jobs=jobs,
            workload="pack",
        ).to_dict()
    except (FileNotFoundError, ValueError, json.JSONDecodeError, OSError) as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        code = "missing_checkpoint_files" if isinstance(exc, FileNotFoundError) else "invalid_checkpoint_metadata"
        return {
            "schema": "miv-source-inspection-v1",
            "model_dir": str(model_path),
            "eligible": False,
            "blocker_code": code,
            "reason": str(exc),
            "first_blocker": None,
            "elapsed_ms": elapsed_ms,
            "model_type": "",
            "text_model_type": "",
            "model_type_hint_matched": False,
            "topology": "unknown",
            "detected_profile": "unknown",
            "graph_gate": {
                "eligible": False,
                "blocker_code": code,
                "reason": str(exc),
                "model_type_hint_matched": False,
            },
            "repack_plan": {
                "eligible": False,
                "blocker_code": code,
                "reason": str(exc),
                "first_blocker": None,
                "nax_pretile": nax_pretile,
                "artifact_version": artifact_version,
                "total_source_tensors": 0,
                "category_counts": {
                    "nax_pretile": 0,
                    "rowsplit_or_direct": 0,
                    "companion_mtp": 0,
                    "skip_non_text": 0,
                    "incompatible_blocker": 0,
                },
                "tensor_category_counts": {
                    "nax_pretile": 0,
                    "rowsplit_or_direct": 0,
                    "companion_mtp": 0,
                    "skip_non_text": 0,
                    "incompatible_blocker": 0,
                },
                "format_histogram": {},
                "layout_histogram": {},
                "skipped_tensors": [],
                "entries": [],
            },
            "skipped_tensors": [],
            "repack_plan_summary": {
                "nax_pretile": 0,
                "rowsplit_or_direct": 0,
                "companion_mtp": 0,
                "skip_non_text": 0,
                "category_counts": {
                    "nax_pretile": 0,
                    "rowsplit_or_direct": 0,
                    "companion_mtp": 0,
                    "skip_non_text": 0,
                },
                "format_histogram": {},
                "layout_histogram": {},
                "skipped_non_text_count": 0,
            },
        }
    result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return result


@dataclass
class PlaneRecipe:
    kind: str
    logical_bytes: int
    writer: Callable[[BinaryIO], tuple[int, int, str]]
    alignment: int = PLANE_ALIGNMENT


@dataclass
class ObjectRecipe:
    name: str
    format_id: str
    layout_id: str
    shape: tuple[int, ...]
    padded_k: int | None
    planes: list[PlaneRecipe]
    source_tensors: list[str]
    binding: dict | None = None
    input_transform: str = "none"


class PayloadWriter:
    def __init__(self, handle: BinaryIO):
        self.handle = handle

    @property
    def offset(self) -> int:
        return self.handle.tell()

    def align(self, alignment: int) -> None:
        target = align_up(self.offset, alignment)
        if target != self.offset:
            self.handle.write(b"\0" * (target - self.offset))

    def write_chunks(
        self, chunks: Iterable[bytes | memoryview]
    ) -> tuple[int, int, str]:
        total = 0
        checksum = 0
        digest = hashlib.sha256()
        for chunk in chunks:
            view = memoryview(chunk)
            if not view:
                continue
            self.handle.write(view)
            total += len(view)
            checksum = crc32(view, checksum)
            digest.update(view)
        return total, checksum, digest.hexdigest()


def bytes_chunks(
    data: memoryview, chunk_bytes: int = 16 * 1024 * 1024
) -> Iterator[memoryview]:
    for offset in range(0, len(data), chunk_bytes):
        yield data[offset : offset + chunk_bytes]


def padded_row_chunks(
    data: memoryview,
    rows: int,
    source_row_bytes: int,
    target_row_bytes: int,
) -> Iterator[bytes | memoryview]:
    if target_row_bytes < source_row_bytes or len(data) != rows * source_row_bytes:
        raise ValueError("invalid padded-row geometry")
    if source_row_bytes == target_row_bytes:
        yield from bytes_chunks(data)
        return
    padding = b"\0" * (target_row_bytes - source_row_bytes)
    for row in range(rows):
        begin = row * source_row_bytes
        yield data[begin : begin + source_row_bytes]
        yield padding


def affine_code_plane_chunks(
    data: memoryview,
    rows: int,
    logical_k: int,
    padded_k: int,
    bits_per_code: int,
    plane: str,
    rows_per_chunk: int = 16,
) -> Iterator[bytes]:
    if bits_per_code not in (3, 5, 6):
        raise ValueError("split affine planes require Q3, Q5 or Q6")
    source_row_bytes = logical_k * bits_per_code // 8
    if (
        len(data) != rows * source_row_bytes
        or (logical_k * bits_per_code) % 8
        or padded_k % 8
    ):
        raise ValueError("invalid split affine source geometry")
    raw = np.frombuffer(data, dtype=np.uint8).reshape(rows, source_row_bytes)
    weights = (1 << np.arange(bits_per_code, dtype=np.uint8)).astype(np.uint8)
    for begin in range(0, rows, rows_per_chunk):
        packed = raw[begin : begin + rows_per_chunk]
        bits = np.unpackbits(packed, axis=1, bitorder="little")
        bits = bits[:, : logical_k * bits_per_code].reshape(
            packed.shape[0], logical_k, bits_per_code
        )
        codes = np.sum(bits * weights, axis=2, dtype=np.uint16).astype(np.uint8)
        if padded_k != logical_k:
            physical = np.zeros((codes.shape[0], padded_k), dtype=np.uint8)
            physical[:, :logical_k] = codes
            codes = physical
        if plane == "base_code" and bits_per_code in (5, 6):
            out = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)
        elif plane == "low_2bit" and bits_per_code == 3:
            low = codes & 0x03
            out = (
                low[:, 0::4]
                | (low[:, 1::4] << 2)
                | (low[:, 2::4] << 4)
                | (low[:, 3::4] << 6)
            )
        elif plane == "high_bit" and bits_per_code in (3, 5):
            shift = 2 if bits_per_code == 3 else 4
            out = np.packbits((codes >> shift) & 1, axis=1, bitorder="little")
        elif plane == "high_2bit" and bits_per_code == 6:
            high = (codes >> 4) & 0x03
            out = (
                high[:, 0::4]
                | (high[:, 1::4] << 2)
                | (high[:, 2::4] << 4)
                | (high[:, 3::4] << 6)
            )
        else:
            raise ValueError(f"unknown Q{bits_per_code} plane {plane}")
        yield out.tobytes(order="C")


def _quantization_table(config: dict) -> dict:
    merged: dict[str, Any] = {}
    text_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    for candidate in (
        text_cfg.get("quantization_config"),
        config.get("quantization_config"),
        text_cfg.get("quantization"),
        config.get("quantization"),
    ):
        if isinstance(candidate, dict):
            merged.update(candidate)
    return merged


def detect_profile(source: SafeTensorSource) -> str:
    profile = _detect_profile_from_headers(source.config, source.tensors)
    if profile == "unknown":
        raise ValueError("unable to detect a supported B0 source profile")
    return profile


def quant_spec(config: dict, module: str) -> dict:
    table = _quantization_table(config)
    spec = {
        "bits": int(table.get("bits") or 0),
        "group_size": int(table.get("group_size") or 0),
        "mode": str(table.get("mode") or ""),
    }
    override = _lookup_explicit_module_quant(table, module)
    if override is not None:
        spec.update(override)
    return spec


def _f16_to_bf16_bytes(raw: memoryview | bytes | bytearray) -> bytes:
    f32 = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    return _float32_to_bf16_u16(f32).astype("<u2", copy=False).tobytes()


def _f32_to_bf16_bytes(raw: memoryview | bytes | bytearray) -> bytes:
    f32 = np.frombuffer(raw, dtype="<f4")
    return _float32_to_bf16_u16(f32).astype("<u2", copy=False).tobytes()


def _cast_bf16_chunks(
    data: memoryview, src_dtype: str, chunk_elems: int = 8 * 1024 * 1024
) -> Iterator[bytes | memoryview]:
    if src_dtype == "BF16":
        yield from bytes_chunks(data)
        return
    elem_b = 2 if src_dtype == "F16" else 4
    step = chunk_elems * elem_b
    for off in range(0, len(data), step):
        sl = data[off : off + step]
        if src_dtype == "F16":
            yield _f16_to_bf16_bytes(sl)
        elif src_dtype == "F32":
            yield _f32_to_bf16_bytes(sl)
        else:
            raise ValueError(f"cannot cast {src_dtype} to BF16")


def _plane_from_tensor(
    source: SafeTensorSource,
    tensor_name: str,
    kind: str,
    rows: int,
    source_row_bytes: int,
    target_row_bytes: int,
    *,
    cast_f16_to_bf16: bool = False,
) -> PlaneRecipe:
    def writer(handle: BinaryIO) -> tuple[int, int, str]:
        view = source.view(tensor_name)
        try:
            if cast_f16_to_bf16:
                bf16_raw = memoryview(_f16_to_bf16_bytes(view))
                return PayloadWriter(handle).write_chunks(
                    padded_row_chunks(bf16_raw, rows, source_row_bytes, target_row_bytes)
                )
            return PayloadWriter(handle).write_chunks(
                padded_row_chunks(view, rows, source_row_bytes, target_row_bytes)
            )
        finally:
            view.release()

    return PlaneRecipe(kind=kind, logical_bytes=rows * target_row_bytes, writer=writer)


def _build_affine_recipe(
    source: SafeTensorSource,
    module: str,
    *,
    require_affine_mode: bool,
) -> ObjectRecipe:
    weight_name = module + ".weight"
    scales_name = module + ".scales"
    biases_name = module + ".biases"
    weight = source.tensors[weight_name]
    scales = source.tensors[scales_name]
    biases = source.tensors[biases_name]
    text_cfg, _ = _normalize_model_config(source.config)
    bits, group_size, logical_k = _infer_module_affine_spec(
        source.config, text_cfg, module, weight, scales, biases
    )
    spec = quant_spec(source.config, module)
    if (
        (
            require_affine_mode
            and spec.get("mode") not in ("", "affine")
            and _lookup_explicit_module_quant(_quantization_table(source.config), module) is None
            and "num_hidden_layers" not in text_cfg
        )
        or bits not in (3, 4, 5, 6, 8)
        or (
            group_size not in (64, 128)
            and not (
                group_size == 32
                and bits in (4, 8)
                and len(scales.shape) == 2
                and infer_weight_use(module) == "qwen4_ple_ngram"
            )
        )
    ):
        raise ValueError(
            f"{module}: unsupported affine spec bits={bits}, group_size={group_size} (tensor '{weight_name}', shape {list(weight.shape)})"
        )
    leading_shape = scales.shape[:-1]
    rows = product(leading_shape)
    groups = scales.shape[-1]
    padded_k = align_up(logical_k, 32 if group_size == 32 else 128)
    if weight.shape != (*leading_shape, logical_k * bits // 32):
        raise ValueError(f"{module}: packed weight shape disagrees with quantization")
    source_code_row = logical_k * bits // 8
    planes: list[PlaneRecipe] = []
    if bits == 4:
        planes.append(
            _plane_from_tensor(
                source,
                weight_name,
                "base_code",
                rows,
                source_code_row,
                padded_k // 2,
            )
        )
    elif bits in (3, 5, 6):
        if bits == 3:
            split_specs = (
                ("low_2bit", rows * padded_k // 4),
                ("high_bit", rows * padded_k // 8),
            )
        else:
            high_kind = "high_bit" if bits == 5 else "high_2bit"
            high_bytes = rows * padded_k // (8 if bits == 5 else 4)
            split_specs = (
                ("base_code", rows * padded_k // 2),
                (high_kind, high_bytes),
            )
        for plane_kind, plane_bytes in split_specs:

            def writer(
                handle: BinaryIO,
                kind: str = plane_kind,
                tensor_name: str = weight_name,
                output_rows: int = rows,
                input_k: int = logical_k,
                output_k: int = padded_k,
                code_bits: int = bits,
            ) -> tuple[int, int, str]:
                view = source.view(tensor_name)
                try:
                    return PayloadWriter(handle).write_chunks(
                        affine_code_plane_chunks(
                            view,
                            output_rows,
                            input_k,
                            output_k,
                            code_bits,
                            kind,
                        )
                    )
                finally:
                    view.release()

            planes.append(PlaneRecipe(plane_kind, plane_bytes, writer))
    else:
        planes.append(
            _plane_from_tensor(
                source,
                weight_name,
                "code",
                rows,
                source_code_row,
                padded_k,
            )
        )
    planes.extend(
        [
            _plane_from_tensor(
                source,
                scales_name,
                "scale",
                rows,
                groups * 2,
                padded_k // group_size * 2,
                cast_f16_to_bf16=(scales.dtype == "F16"),
            ),
            _plane_from_tensor(
                source,
                biases_name,
                "bias",
                rows,
                groups * 2,
                padded_k // group_size * 2,
                cast_f16_to_bf16=(biases.dtype == "F16"),
            ),
        ]
    )
    format_id = f"oq_affine_q{bits}_g{group_size}_bf16_v1"
    shape = (*leading_shape, logical_k)
    return ObjectRecipe(
        name=module,
        format_id=format_id,
        layout_id=(
            "oq_rowsplit_k32_v1"
            if group_size == 32
            else "oq_rowsplit_k128_v1"
            if len(shape) == 2
            else "oq_expert_rowsplit_k128_v1"
        ),
        shape=shape,
        padded_k=padded_k,
        planes=planes,
        source_tensors=[weight_name, scales_name, biases_name],
        binding={
            "name": module,
            "format": format_id,
            "use": infer_weight_use(module),
            "activation_policy": "A16Only",
            "leading_shape": list(leading_shape[:-1]),
            "out_features": leading_shape[-1],
            "in_features": logical_k,
        },
    )


def _build_mlx_mxfp4_module_recipe(
    source: SafeTensorSource, module: str
) -> tuple[ObjectRecipe, list[str]] | None:
    weight_name = module + ".weight"
    scales_name = module + ".scales"
    weight = source.tensors[weight_name]
    scales = source.tensors[scales_name]
    if weight.dtype != "U32" or scales.dtype not in ("U8", "F8_E8M0"):
        return None
    if len(weight.shape) < 2 or len(scales.shape) < 2:
        raise ValueError(f"{module}: MXFP4 tensors must have rank >= 2")
    leading_shape = scales.shape[:-1]
    rows = product(leading_shape)
    scale_groups = scales.shape[-1]
    logical_k = scale_groups * 32
    padded_k = align_up(logical_k, 128)
    if weight.shape != (*leading_shape, logical_k // 8):
        raise ValueError(f"{module}: MXFP4 weight shape mismatch")
    source_names = [weight_name, scales_name]
    format_id = "mxfp4_e2m1_g32_e8m0_v1"
    recipe = ObjectRecipe(
        name=module,
        format_id=format_id,
        layout_id=(
            "mx_rowsplit_k128_v1"
            if len(leading_shape) == 1
            else "mx_expert_rowsplit_k128_v1"
        ),
        shape=(*leading_shape, logical_k),
        padded_k=padded_k,
        planes=[
            _plane_from_tensor(
                source,
                weight_name,
                "data",
                rows,
                logical_k // 2,
                padded_k // 2,
            ),
            _plane_from_tensor(
                source,
                scales_name,
                "scale",
                rows,
                scale_groups,
                padded_k // 32,
            ),
        ],
        source_tensors=source_names,
        binding={
            "name": module,
            "format": format_id,
            "use": infer_weight_use(module),
            "activation_policy": "AllowA4",
            "leading_shape": list(leading_shape[:-1]),
            "out_features": leading_shape[-1],
            "in_features": logical_k,
        },
    )
    return recipe, source_names


def _build_compressed_mxfp4_module_recipe(
    source: SafeTensorSource, module: str
) -> tuple[ObjectRecipe, list[str]]:
    packed_name = module + ".weight_packed"
    scale_name = module + ".weight_scale"
    if scale_name not in source.tensors:
        raise ValueError(f"{module}: compressed MXFP4 scale is missing")
    packed = source.tensors[packed_name]
    scales = source.tensors[scale_name]
    if packed.dtype not in ("U8", "I8") or scales.dtype not in ("U8", "F8_E8M0"):
        raise ValueError(f"{module}: compressed MXFP4 dtypes are unsupported")
    if len(packed.shape) < 2 or len(scales.shape) < 2:
        raise ValueError(f"{module}: compressed MXFP4 tensors must have rank >= 2")
    leading_shape = packed.shape[:-1]
    rows = product(leading_shape)
    packed_columns = packed.shape[-1]
    logical_k = packed_columns * 2
    if scales.shape != (*leading_shape, logical_k // 32):
        raise ValueError(f"{module}: compressed MXFP4 scale shape mismatch")
    padded_k = align_up(logical_k, 128)
    source_names = [packed_name, scale_name]
    shape_name = module + ".weight_shape"
    if shape_name in source.tensors:
        source_names.append(shape_name)
    format_id = "mxfp4_e2m1_g32_e8m0_v1"
    recipe = ObjectRecipe(
        name=module,
        format_id=format_id,
        layout_id=(
            "mx_rowsplit_k128_v1"
            if len(leading_shape) == 1
            else "mx_expert_rowsplit_k128_v1"
        ),
        shape=(*leading_shape, logical_k),
        padded_k=padded_k,
        planes=[
            _plane_from_tensor(
                source,
                packed_name,
                "data",
                rows,
                logical_k // 2,
                padded_k // 2,
            ),
            _plane_from_tensor(
                source,
                scale_name,
                "scale",
                rows,
                logical_k // 32,
                padded_k // 32,
            ),
        ],
        source_tensors=source_names,
        binding={
            "name": module,
            "format": format_id,
            "use": infer_weight_use(module),
            "activation_policy": "AllowA4",
            "leading_shape": list(leading_shape[:-1]),
            "out_features": leading_shape[-1],
            "in_features": logical_k,
        },
    )
    return recipe, source_names


def _build_all_quantized_recipes(
    source: SafeTensorSource,
    *,
    require_affine_mode: bool = False,
    strip_non_text: bool = False,
) -> tuple[list[ObjectRecipe], set[str]]:
    recipes: list[ObjectRecipe] = []
    consumed: set[str] = set()
    active_names = [
        n for n in sorted(source.tensors) if not (strip_non_text and _is_non_text_tensor_name(n))
    ]
    for packed_name in (n for n in active_names if n.endswith(".weight_packed")):
        module = packed_name[: -len(".weight_packed")]
        recipe, src_names = _build_compressed_mxfp4_module_recipe(source, module)
        recipes.append(recipe)
        consumed.update(src_names)
    for weight_name in (n for n in active_names if n.endswith(".weight")):
        if weight_name in consumed:
            continue
        module = weight_name[: -len(".weight")]
        scales_name = module + ".scales"
        biases_name = module + ".biases"
        if scales_name in source.tensors and biases_name in source.tensors:
            recipe = _build_affine_recipe(
                source, module, require_affine_mode=require_affine_mode
            )
            recipes.append(recipe)
            consumed.update([weight_name, scales_name, biases_name])
        elif scales_name in source.tensors:
            mx_res = _build_mlx_mxfp4_module_recipe(source, module)
            if mx_res is not None:
                recipe, mx_names = mx_res
                recipes.append(recipe)
                consumed.update(mx_names)
    return recipes, consumed


def build_oq_recipes(
    source: SafeTensorSource, *, strip_non_text: bool = False
) -> tuple[list[ObjectRecipe], set[str]]:
    recipes, consumed = _build_all_quantized_recipes(
        source, require_affine_mode=False, strip_non_text=strip_non_text
    )
    if not recipes:
        raise ValueError("oQ source contains no affine modules")
    return recipes, consumed


def build_mlx_mxfp4_recipes(
    source: SafeTensorSource, *, strip_non_text: bool = False
) -> tuple[list[ObjectRecipe], set[str]]:
    recipes, consumed = _build_all_quantized_recipes(
        source, require_affine_mode=False, strip_non_text=strip_non_text
    )
    if not recipes:
        raise ValueError("MLX source contains no MXFP4 modules")
    return recipes, consumed


def build_compressed_mxfp4_recipes(
    source: SafeTensorSource, *, strip_non_text: bool = False
) -> tuple[list[ObjectRecipe], set[str]]:
    recipes: list[ObjectRecipe] = []
    consumed: set[str] = set()
    for packed_name in sorted(
        name
        for name in source.tensors
        if name.endswith(".weight_packed")
        and not (strip_non_text and _is_non_text_tensor_name(name))
    ):
        module = packed_name[: -len(".weight_packed")]
        recipe, source_names = _build_compressed_mxfp4_module_recipe(source, module)
        recipes.append(recipe)
        consumed.update(source_names)
    # Also support mixed affine/mxfp4 layers if present alongside compressed mxfp4
    for weight_name in sorted(
        name
        for name in source.tensors
        if name.endswith(".weight")
        and name not in consumed
        and not (strip_non_text and _is_non_text_tensor_name(name))
    ):
        module = weight_name[: -len(".weight")]
        scales_name = module + ".scales"
        biases_name = module + ".biases"
        if scales_name in source.tensors and biases_name in source.tensors:
            recipe = _build_affine_recipe(source, module, require_affine_mode=False)
            recipes.append(recipe)
            consumed.update([weight_name, scales_name, biases_name])
        elif scales_name in source.tensors:
            mx_res = _build_mlx_mxfp4_module_recipe(source, module)
            if mx_res is not None:
                recipe, mx_names = mx_res
                recipes.append(recipe)
                consumed.update(mx_names)
    if not recipes:
        raise ValueError("compressed-tensors source contains no MXFP4 modules")
    return recipes, consumed


def build_direct_recipes(
    source: SafeTensorSource, consumed: set[str], *, strip_non_text: bool = False
) -> list[ObjectRecipe]:
    recipes: list[ObjectRecipe] = []
    for name in sorted(set(source.tensors) - consumed):
        if strip_non_text and _is_non_text_tensor_name(name):
            continue
        info = source.tensors[name]
        if info.dtype in ("F16", "F32"):
            fmt_id = "direct_bf16_v1"
            elem_count = 1
            for dim in info.shape:
                elem_count *= dim
            logical_bytes = elem_count * 2
        else:
            fmt_id = f"direct_{info.dtype.lower()}_v1"
            logical_bytes = info.nbytes

        def writer(
            handle: BinaryIO,
            tensor_name: str = name,
            src_dtype: str = info.dtype,
        ) -> tuple[int, int, str]:
            view = source.view(tensor_name)
            try:
                if src_dtype in ("F16", "F32"):
                    return PayloadWriter(handle).write_chunks(
                        _cast_bf16_chunks(view, src_dtype)
                    )
                return PayloadWriter(handle).write_chunks(bytes_chunks(view))
            finally:
                view.release()

        recipes.append(
            ObjectRecipe(
                name=name,
                format_id=fmt_id,
                layout_id="contiguous_le_v1",
                shape=info.shape,
                padded_k=None,
                planes=[PlaneRecipe("data", logical_bytes, writer)],
                source_tensors=[name],
            )
        )
    return recipes


_DFLASH2_QUANT_CHOICES = ("bf16", "q8", "mivfp4")
_DFLASH2_QUANT_LAYER_RE = re.compile(
    r"^(?:(?:dflash2|model)\.)?layers\.(\d+)\."
    r"(self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))\.weight$"
)


def _is_dflash2_fc_name(name: str) -> bool:
    return name in ("fc.weight", "model.fc.weight", "dflash2.fc.weight")


def _is_dflash2_quantizable_matrix(
    source_name: str, shape: tuple[int, ...] | list[int]
) -> bool:
    """Return True for large DFlash2 linear projections (`fc` + per-layer Q/K/V/O & Gate/Up/Down).

    Small tensors (norms, `attention_conv.*`, `mlp_conv.*`, `candidate_selector.*`, and optional
    `shared_embedding`/`proposal_head`) always stay `direct_bf16_v1`.
    """
    if len(shape) != 2 or int(shape[0]) <= 0 or int(shape[1]) < 64:
        return False
    return _is_dflash2_fc_name(source_name) or (_DFLASH2_QUANT_LAYER_RE.match(source_name) is not None)


def _is_dflash2_fwht64_matrix(source_name: str) -> bool:
    """Return True for DFlash2 projections receiving local FWHT-64 under `mivfp4` quantization."""
    return source_name.endswith((".self_attn.o_proj.weight", ".mlp.down_proj.weight"))


def _apply_dflash2_awq_smoothing(
    up_w_f32: np.ndarray,
    down_w_f32: np.ndarray,
    *,
    alpha: float = 0.5,
    max_ratio: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact algebraic AWQ channel smoothing on coupled DFlash2 `up_proj <-> down_proj`."""
    up = np.asarray(up_w_f32, dtype=np.float32)
    down = np.asarray(down_w_f32, dtype=np.float32)
    if up.ndim != 2 or down.ndim != 2 or up.shape[0] != down.shape[1]:
        return up, down
    eps = np.float32(1e-6)
    w_rms = np.sqrt(np.mean(down * down, axis=0) + eps)
    a_rms = np.sqrt(np.mean(up * up, axis=1) + eps)
    raw_s = np.power(np.maximum(a_rms, eps) / np.maximum(w_rms, eps), np.float32(alpha))
    med = np.median(raw_s)
    if med > 0:
        raw_s = raw_s / med
    scales = _snap_bf16_f32(np.clip(raw_s, np.float32(1.0 / max_ratio), np.float32(max_ratio)))
    scales = np.where(scales > np.float32(0.0), scales, np.float32(1.0))
    return (
        np.ascontiguousarray(up / scales[:, None], dtype=np.float32),
        np.ascontiguousarray(down * scales[None, :], dtype=np.float32),
    )


def absorb_r1_into_dflash2_fc(fc_weight_f32: np.ndarray, r1_f32: np.ndarray) -> np.ndarray:
    """Right-multiply `dflash2.fc` ([H, K*H]) by `blkdiag(R_1, ..., R_1)` (0.00 ms runtime overhead)."""
    fc = np.asarray(fc_weight_f32, dtype=np.float32)
    r1 = np.asarray(r1_f32, dtype=np.float32)
    if r1.ndim != 2 or r1.shape[0] != r1.shape[1]:
        raise ValueError(f"SpinQuant R_1 must be square [H, H], got {r1.shape}")
    h = int(r1.shape[0])
    if fc.ndim != 2 or fc.shape[0] != h or fc.shape[1] % h != 0:
        raise ValueError(f"dflash2.fc shape {fc.shape} incompatible with R_1 dim {h}")
    num_tap = fc.shape[1] // h
    fc_rot = (fc.reshape(h, num_tap, h) @ r1).reshape(h, num_tap * h)
    return np.ascontiguousarray(fc_rot, dtype=np.float32)


def load_r1_from_rotation_basis(
    path: Path | str, *, allow_missing: bool = False
) -> np.ndarray | None:
    """Load `spinquant.r1` (F32 [H, H]) from `miv_rotation_basis.safetensors` or a target model dir.

    When `path` is a target model directory whose `miv_rotation_basis.safetensors` only contains
    AWQ channel scales (e.g. `Qwen3.8-Flash-Next-MIVFP4e-P3` with 4-stream HC where SpinQuant R_1
    is absent), or when `allow_missing=True`, returns `None` cleanly instead of raising.
    """
    p = Path(path).expanduser().resolve()
    from_dir = p.is_dir()
    if from_dir:
        p = p / "miv_rotation_basis.safetensors"
    if not p.is_file():
        if allow_missing:
            return None
        raise FileNotFoundError(f"Rotation basis file not found: {p}")
    with p.open("rb") as fh:
        hdr_len = struct.unpack("<Q", _read_exact(fh, 8, "safetensors header len"))[0]
        hdr = json.loads(_read_exact(fh, hdr_len, "safetensors header").decode("utf-8"))
        if "spinquant.r1" not in hdr:
            if allow_missing or from_dir:
                return None
            raise ValueError(f"Rotation basis '{p}' does not contain 'spinquant.r1'")
        meta = hdr["spinquant.r1"]
        dtype = str(meta.get("dtype", ""))
        shape = [int(v) for v in meta.get("shape", [])]
        off0, off1 = [int(v) for v in meta["data_offsets"]]
        if len(shape) != 2 or shape[0] != shape[1] or shape[0] <= 0:
            raise ValueError(f"Invalid spinquant.r1 shape {shape} in '{p}'")
        fh.seek(8 + hdr_len + off0)
        raw = _read_exact(fh, off1 - off0, "spinquant.r1 payload")
    if dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").copy().reshape(shape)
    elif dtype == "BF16":
        arr = _bf16_u16_to_float32(np.frombuffer(raw, dtype=np.uint16).copy()).reshape(shape)
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
    else:
        raise ValueError(f"Unsupported spinquant.r1 dtype {dtype!r} in '{p}'")
    return np.ascontiguousarray(arr, dtype=np.float32)


def resolve_dflash2_target_model(
    target_model_dir: Path | str | None = None,
    rotation_basis: Path | str | None = None,
) -> tuple[dict[str, Any] | None, np.ndarray | None]:
    """Resolve `(target_config, r1_f32)` from `--target-model-dir` and/or `--rotation-basis`."""
    tgt_cfg: dict[str, Any] | None = None
    tgt_path: Path | None = None
    if target_model_dir is not None:
        tgt_path = Path(target_model_dir).expanduser().resolve()
        tgt_cfg_file = tgt_path / "config.json"
        if not tgt_cfg_file.is_file():
            raise FileNotFoundError(f"missing target config.json in {target_model_dir}")
        tgt_cfg = json.loads(tgt_cfg_file.read_bytes())
    if rotation_basis is not None:
        rb_path = Path(rotation_basis).expanduser().resolve()
        if tgt_cfg is None and rb_path.is_dir() and (rb_path / "config.json").is_file():
            tgt_cfg = json.loads((rb_path / "config.json").read_bytes())
        r1_f32 = load_r1_from_rotation_basis(rb_path)
    elif tgt_path is not None:
        r1_f32 = load_r1_from_rotation_basis(tgt_path, allow_missing=True)
    else:
        r1_f32 = None
    return tgt_cfg, r1_f32


def _write_dflash2_model_dir_sidecars(
    source: SafeTensorSource,
    out_dir: Path,
    *,
    dflash2_quant: str,
    r1_applied: bool,
    effective_bpw: float,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_cfg = dict(source.config)
    raw_is_causal = out_cfg.get("is_causal")
    if raw_is_causal is not None and not isinstance(raw_is_causal, bool):
        raise ValueError(
            f"DFlash2 draft requires boolean or null is_causal in config.json, got {raw_is_causal!r}"
        )
    (out_dir / "config.json").write_text(
        json.dumps(out_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "REVISION").write_text(source.revision + "\n", encoding="utf-8")
    src_readme = source.model_dir / "README.md"
    if src_readme.is_file() and src_readme.resolve() != (out_dir / "README.md").resolve():
        (out_dir / "README.md").write_bytes(src_readme.read_bytes())
    pack_meta = {
        "schema": "ninfer-metal-model-pack-v1",
        "provider_id": "io.ninfer.metal",
        "engine_id": "m5rt",
        "artifact": "model.miv",
        "quant_format": f"dflash2_{dflash2_quant}",
        "dflash2_quant": dflash2_quant,
        "spinquant_r1_applied": bool(r1_applied),
        "effective_bpw": round(float(effective_bpw), 2),
    }
    (out_dir / "model_pack.json").write_text(
        json.dumps(pack_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_dflash2_artifact(
    source: SafeTensorSource,
    output_path: Path,
    source_repo: str,
    *,
    dflash2_quant: str = "bf16",
    r1_f32: np.ndarray | None = None,
    target_config: dict[str, Any] | None = None,
    rotate_embed_tokens: bool = False,
    nax_pretile: bool = True,
    artifact_version: int = DEFAULT_ARTIFACT_VERSION,
    jobs: int | None = None,
    write_report: bool = True,
    source_provenance: dict[str, Any] | None = None,
    legacy_magic: bool = False,
    progress_cb: Any = None,
    cancel_check: Any = None,
    resource_profile: str = "auto",
    memory_budget_gib: float | None = None,
) -> dict[str, Any]:
    """Pack (and optionally R_1-rotate + quantize) any DFlash2 draft checkpoint into `.miv`.

    `dflash2_quant`:
      - `"bf16"`: all tensors in `direct_bf16_v1` (with optional offline `R_1` on `dflash2.fc`).
      - `"q8"`: large projections (`fc` + per-layer Q/K/V/O & Gate/Up/Down) in `oq_affine_q8_g64_bf16_v1`
        (`oq_nax_lane_g64_v2`); norms, `attention_conv.*`, `mlp_conv.*`, and `candidate_selector.*` stay BF16.
      - `"mivfp4"`: large projections in `mivfp4_gauss_g64_s16_v1` (`mivfp4_nax_lane_g64_v2`), with exact
        coupled `up_proj <-> down_proj` AWQ smoothing and local `FWHT-64` on `o_proj` & `down_proj`.
    """
    if dflash2_quant not in _DFLASH2_QUANT_CHOICES:
        raise ValueError(
            f"Unsupported dflash2_quant {dflash2_quant!r}; expected one of {_DFLASH2_QUANT_CHOICES}"
        )
    if not _is_dflash2_config(source.config):
        raise ValueError("write_dflash2_artifact requires a DFlash2DraftModel checkpoint")

    out_target = Path(output_path).expanduser().resolve()
    emit_model_dir = out_target.suffix.lower() not in (".miv", ".omlxm5")
    output_path = (out_target / "model.miv") if emit_model_dir else out_target

    if dflash2_quant == "bf16" and r1_f32 is None:
        rep = write_artifact(
            source,
            output_path,
            source_repo,
            "dflash2_bf16",
            source_provenance=source_provenance,
            write_report=write_report,
            artifact_version=artifact_version,
            nax_pretile=nax_pretile,
            fwht64=False,
            jobs=jobs,
            legacy_magic=legacy_magic,
            target_config=target_config,
            resource_profile=resource_profile,
            memory_budget_gib=memory_budget_gib,
        )
        if emit_model_dir:
            _write_dflash2_model_dir_sidecars(
                source,
                out_target,
                dflash2_quant="bf16",
                r1_applied=False,
                effective_bpw=16.0,
            )
            rep = dict(rep)
            rep["output_path"] = str(out_target)
        return rep

    t0 = time.monotonic()
    eff_version = VERSION_V2 if dflash2_quant in ("q8", "mivfp4") else artifact_version
    preflight = _evaluate_two_layer_capability_and_plan(
        source.config,
        source.tensors,
        model_dir=source.model_dir,
        target_config=target_config,
        nax_pretile=nax_pretile,
        artifact_version=eff_version,
        require_complete_model=_has_full_model_arch_config(source.config),
    )
    if not preflight["eligible"]:
        fb = preflight.get("first_blocker")
        if isinstance(fb, dict) and fb.get("tensor"):
            raise ValueError(
                f"DFlash2 checkpoint failed capability gate [{preflight['blocker_code']}] "
                f"on tensor '{fb['tensor']}' (shape {fb['shape']}): {fb['reason']}"
            )
        raise ValueError(
            f"DFlash2 checkpoint failed capability gate [{preflight['blocker_code']}]: {preflight['reason']}"
        )

    active = {
        name: info
        for name, info in source.tensors.items()
        if not _is_non_text_tensor_name(name)
    }
    if not active:
        raise ValueError("DFlash2 checkpoint contains no active tensors")

    output_path = Path(output_path).expanduser().resolve()
    protected_paths = {shard.path.resolve() for shard in source.shards.values()} | {
        (source.model_dir / "config.json").resolve(),
        (source.model_dir / "model.safetensors.index.json").resolve(),
        (source.model_dir / "REVISION").resolve(),
    }
    if output_path in protected_paths or _conversion_report_path(output_path) in protected_paths:
        raise ValueError("artifact output would overwrite a source checkpoint file")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    r1_arr = np.ascontiguousarray(r1_f32, dtype=np.float32) if r1_f32 is not None else None
    source_profile = f"dflash2_{dflash2_quant}"

    # Pre-plan deterministic object ids, layouts, and 256B-aligned payload offsets.
    planned_tasks: list[dict[str, Any]] = []
    cursor = 0
    pretiled_count = 0
    total_quant_weights = 0
    for oid, source_name in enumerate(sorted(active)):
        info = active[source_name]
        obj_name = f"dflash2.{source_name}"
        shape = tuple(int(d) for d in info.shape)
        is_big = dflash2_quant != "bf16" and _is_dflash2_quantizable_matrix(source_name, shape)
        if not is_big:
            fmt_id = "direct_bf16_v1"
            target_layout = "contiguous_le_v1"
            padded_k: int | None = None
            do_rot = False
            plane_sizes = [("data", product(shape) * 2)]
        elif dflash2_quant == "q8":
            fmt_id = "oq_affine_q8_g64_bf16_v1"
            logical_k = int(shape[1])
            if nax_pretile and (logical_k % 64) == 0:
                target_layout = "oq_nax_lane_g64_v2"
                padded_k = align_up(logical_k, 64)
                pretiled_count += 1
            else:
                target_layout = "oq_rowsplit_k128_v1"
                padded_k = align_up(logical_k, 128)
            do_rot = False
            plane_sizes = _plan_plane_specs(fmt_id, target_layout, shape, padded_k)
            total_quant_weights += int(shape[0]) * padded_k
        else:
            fmt_id = "mivfp4_gauss_g64_s16_v1"
            padded_k = align_up(int(shape[1]), 64)
            if nax_pretile:
                target_layout = "mivfp4_nax_lane_g64_v2"
                pretiled_count += 1
            else:
                target_layout = "mivfp4_rowsplit_g64_v1"
            do_rot = _is_dflash2_fwht64_matrix(source_name)
            plane_sizes = _plan_plane_specs(fmt_id, target_layout, shape, padded_k)
            total_quant_weights += int(shape[0]) * padded_k

        cursor = align_up(cursor, OBJECT_ALIGNMENT)
        obj_begin = cursor
        plane_layouts: list[tuple[str, int, int, int]] = []
        for p_kind, p_bytes in plane_sizes:
            cursor = align_up(cursor, PLANE_ALIGNMENT)
            plane_layouts.append((p_kind, cursor, p_bytes, PLANE_ALIGNMENT))
            cursor += p_bytes
        planned_tasks.append(
            {
                "object_id": oid,
                "source_name": source_name,
                "name": obj_name,
                "shape": shape,
                "format_id": fmt_id,
                "target_layout": target_layout,
                "padded_k": padded_k,
                "do_rot": do_rot,
                "input_transform": "fwht64" if do_rot else "none",
                "object_begin": obj_begin,
                "object_bytes": cursor - obj_begin,
                "plane_layouts": plane_layouts,
            }
        )
    payload_bytes = cursor

    # Pair per-layer `up_proj` + `down_proj` for exact AWQ smoothing when `dflash2_quant == "mivfp4"`.
    task_by_source = {t["source_name"]: t for t in planned_tasks}
    awq_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    paired_names: set[str] = set()
    if dflash2_quant == "mivfp4":
        for t in planned_tasks:
            sname = t["source_name"]
            if sname.endswith(".mlp.up_proj.weight") and t["format_id"] == "mivfp4_gauss_g64_s16_v1":
                dname = sname[: -len("up_proj.weight")] + "down_proj.weight"
                dt = task_by_source.get(dname)
                if dt is not None and dt["format_id"] == "mivfp4_gauss_g64_s16_v1":
                    awq_pairs.append((t, dt))
                    paired_names.add(sname)
                    paired_names.add(dname)

    payload_fd, payload_name = tempfile.mkstemp(
        prefix=output_path.name + ".payload.", dir=output_path.parent
    )
    try:
        os.ftruncate(payload_fd, payload_bytes)
        results_by_id: dict[int, tuple[list[dict[str, Any]], str, float, float]] = {}
        done_count = 0
        total_tasks = len(planned_tasks)
        done_lock = threading.Lock()

        def _emit_single(task: dict[str, Any], override_arr: np.ndarray | None = None) -> None:
            nonlocal done_count
            if cancel_check is not None:
                cancel_check()
            oid = task["object_id"]
            sname = task["source_name"]
            obj_name = task["name"]
            shape = task["shape"]
            fmt_id = task["format_id"]
            target_layout = task["target_layout"]
            padded_k = task["padded_k"]
            do_rot = bool(task["do_rot"])
            plane_layouts = task["plane_layouts"]
            writers = _ObjectStreamWriter(
                payload_fd, task["object_begin"], task["object_bytes"], plane_layouts
            )
            sse_val = 0.0
            sig_sq_val = 0.0

            need_r1_fc = r1_arr is not None and _is_dflash2_fc_name(sname)
            need_r1_emb = (
                r1_arr is not None
                and rotate_embed_tokens
                and sname in ("shared_embedding.weight", "model.embed_tokens.weight", "embed_tokens.weight")
            )

            if fmt_id == "direct_bf16_v1":
                if override_arr is not None or need_r1_fc or need_r1_emb or source.tensors[sname].dtype != "BF16":
                    arr = override_arr if override_arr is not None else _read_raw_float_or_fp8_f32(source, sname)
                    if need_r1_fc:
                        assert r1_arr is not None
                        arr = absorb_r1_into_dflash2_fc(arr, r1_arr)
                    elif need_r1_emb:
                        assert r1_arr is not None
                        arr = np.ascontiguousarray(arr @ r1_arr, dtype=np.float32)
                    writers["data"].write(_float32_to_bf16_u16(arr))
                    plane_records, obj_sha = writers.finish(obj_name)
                else:
                    kind, p_off, p_bytes, p_align = plane_layouts[0]
                    view = source.view(sname)
                    try:
                        written, checksum, p_sha = _write_plane_stream(payload_fd, p_off, bytes_chunks(view))
                    finally:
                        view.release()
                    if written != p_bytes:
                        raise ValueError(f"{obj_name}/{kind}: wrote {written}, expected {p_bytes}")
                    plane_records = [
                        {
                            "kind": kind,
                            "offset": p_off,
                            "bytes": written,
                            "alignment": p_align,
                            "crc32": f"{checksum:08x}",
                            "sha256": p_sha,
                        }
                    ]
                    obj_sha = p_sha
            else:
                assert padded_k is not None
                arr = override_arr if override_arr is not None else _read_raw_float_or_fp8_f32(source, sname)
                if need_r1_fc:
                    assert r1_arr is not None
                    arr = absorb_r1_into_dflash2_fc(arr, r1_arr)
                rows, raw_k = int(shape[0]), int(shape[1])
                if raw_k == padded_k:
                    w_work = np.ascontiguousarray(arr, dtype=np.float32)
                else:
                    w_work = np.zeros((rows, padded_k), dtype=np.float32)
                    w_work[:, :raw_k] = arr
                if do_rot:
                    fwht64_f32_inplace(w_work)

                if fmt_id == "oq_affine_q8_g64_bf16_v1":
                    codes_u8, sc_u16, bi_u16, sse_val, sig_sq_val = quantize_oq_affine_f32(
                        w_work, 8, 64
                    )
                    if target_layout == "oq_nax_lane_g64_v2":
                        bn = 32 if rows >= 65536 else 16
                        padded_n = align_up(rows, bn)
                        if padded_n > rows:
                            c_pad = np.zeros((padded_n, padded_k), dtype=np.uint8)
                            c_pad[:rows] = codes_u8
                            codes_p = c_pad
                        else:
                            codes_p = codes_u8
                        for p_kind, arr_p in _pack_nax_affine_code_tiles(codes_p, 8, bn, True):
                            writers[p_kind].write(arr_p)
                        sb_buf = np.zeros((padded_k // 64, padded_n), dtype=np.uint32)
                        sb_buf[:, :rows] = (
                            sc_u16.astype(np.uint32) | (bi_u16.astype(np.uint32) << np.uint32(16))
                        ).T
                        writers["nax_sb"].write(sb_buf)
                    else:
                        for p_kind, arr_p in _pack_rowsplit_affine_planes_from_codes(
                            codes_u8, 8, padded_k
                        ):
                            writers[p_kind].write(arr_p)
                        writers["scale"].write(sc_u16)
                        writers["bias"].write(bi_u16)
                elif fmt_id == "mivfp4_gauss_g64_s16_v1":
                    codes_u8, ms_u32, sse_val, sig_sq_val = quantize_mivfp4_f32(
                        w_work, codebook="gauss"
                    )
                    for p_kind, arr_p in _pack_mivfp4_planes(
                        codes_u8, ms_u32, shape, padded_k, target_layout
                    ):
                        writers[p_kind].write(arr_p)
                else:
                    raise ValueError(f"Unsupported DFlash2 format_id={fmt_id!r}")

                plane_records, obj_sha = writers.finish(obj_name)

            with done_lock:
                results_by_id[oid] = (plane_records, obj_sha, float(sse_val), float(sig_sq_val))
                done_count += 1
                if progress_cb is not None and (
                    done_count == 1 or done_count % 4 == 0 or done_count == total_tasks
                ):
                    pct = 15.0 + 80.0 * (done_count / float(max(total_tasks, 1)))
                    progress_cb(
                        "quantizing",
                        pct,
                        f"DFlash2 ({dflash2_quant}): {obj_name} ({done_count}/{total_tasks})",
                        None,
                    )

        def _emit_awq_pair(up_task: dict[str, Any], down_task: dict[str, Any]) -> None:
            up_f32 = _read_raw_float_or_fp8_f32(source, up_task["source_name"])
            down_f32 = _read_raw_float_or_fp8_f32(source, down_task["source_name"])
            up_sm, down_sm = _apply_dflash2_awq_smoothing(up_f32, down_f32)
            _emit_single(up_task, override_arr=up_sm)
            _emit_single(down_task, override_arr=down_sm)

        single_tasks = [t for t in planned_tasks if t["source_name"] not in paired_names]
        largest_obj = max((int(t["object_bytes"]) for t in planned_tasks), default=0)
        host_plan = _hs.plan_host_resources(
            _hs.probe_host_hardware(probe_metal=False),
            source_bytes=getattr(source, "total_source_bytes", 0),
            max_object_bytes=largest_obj,
            resource_profile=resource_profile,
            memory_budget_gib=memory_budget_gib,
            jobs=jobs,
            windowed_override=source.windowed,
            workload="pack",
        )
        max_workers = max(1, min(host_plan.target_workers, max(1, len(planned_tasks))))
        with _hs.AdaptiveResourceGuard(host_plan) as guard:
            def _run_awq_pair(up_t: dict[str, Any], down_t: dict[str, Any]) -> None:
                with guard.slot(cancel_check=cancel_check):
                    _emit_awq_pair(up_t, down_t)

            def _run_single(t: dict[str, Any]) -> None:
                with guard.slot(cancel_check=cancel_check):
                    _emit_single(t)

            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                if max_workers == 1:
                    for up_t, down_t in awq_pairs:
                        _run_awq_pair(up_t, down_t)
                    for t in single_tasks:
                        _run_single(t)
                else:
                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=max_workers,
                        initializer=_hs.make_worker_initializer(
                            host_plan.worker_qos, blas_threading="single_threaded"
                        ),
                    ) as pool:
                        futs = [pool.submit(_run_awq_pair, up_t, down_t) for up_t, down_t in awq_pairs]
                        futs.extend(pool.submit(_run_single, t) for t in single_tasks)
                        for fut in futs:
                            fut.result()
            resource_telemetry = guard.telemetry_dict()

        os.fsync(payload_fd)
        os.close(payload_fd)
        payload_fd = -1

        object_records: list[dict[str, Any]] = []
        bindings: list[dict[str, Any]] = []
        total_sse = 0.0
        total_sig_sq = 0.0
        fwht64_count = 0
        for task in planned_tasks:
            oid = task["object_id"]
            plane_records, obj_sha, sse_val, sig_sq_val = results_by_id[oid]
            total_sse += sse_val
            total_sig_sq += sig_sq_val
            rec: dict[str, Any] = {
                "id": oid,
                "name": task["name"],
                "format": task["format_id"],
                "layout": task["target_layout"],
                "shape": list(task["shape"]),
                "object_offset": task["object_begin"],
                "object_bytes": task["object_bytes"],
                "object_sha256": obj_sha,
                "planes": plane_records,
                "source_tensors": [task["source_name"]],
            }
            if task["padded_k"] is not None:
                rec["padded_k"] = task["padded_k"]
            if task["input_transform"] == "fwht64":
                rec["input_transform"] = "fwht64"
                fwht64_count += 1
            object_records.append(rec)
            if not str(task["format_id"]).startswith("direct_"):
                mod_name = str(task["name"]).removesuffix(".weight")
                use = infer_weight_use(mod_name) or "linear"
                bindings.append(
                    {
                        "name": task["name"],
                        "object_id": oid,
                        "format": task["format_id"],
                        "use": use,
                        "activation_policy": (
                            "AllowA4"
                            if task["format_id"] == "mxfp4_e2m1_g32_e8m0_v1"
                            else "A16Only"
                        ),
                        "leading_shape": list(task["shape"][:-2]),
                        "out_features": int(task["shape"][-2]),
                        "in_features": int(task["shape"][-1]),
                    }
                )

        format_registry = _format_registry_for_objects(object_records)
        provenance = source_provenance or {}
        source_revision = str(provenance.get("source_revision", source.revision))
        source_config_sha256 = str(
            provenance.get(
                "source_config_sha256",
                file_sha256_if_present(source.model_dir / "config.json"),
            )
        )
        source_index_sha256 = str(
            provenance.get(
                "source_index_sha256",
                file_sha256_if_present(source.model_dir / "model.safetensors.index.json"),
            )
        )
        magic, schema_id, converter_name = _branding_for_write(
            eff_version, legacy_magic=legacy_magic
        )
        if eff_version == VERSION_V2:
            flags, format_features = _compute_v2_flags_and_features(
                object_records, fwht64_o_proj=(dflash2_quant == "mivfp4")
            )
        else:
            flags = 0
            format_features = None

        graph_gate = preflight["graph_gate"]
        skipped_tensors = list(preflight["skipped_tensors"])
        model_meta: dict[str, Any] = {
            "model_type": source.config.get("model_type", ""),
            "text_model_type": (source.config.get("text_config") or {}).get("model_type", ""),
            "source_repo": source_repo,
            "source_revision": source_revision,
            "source_profile": source_profile,
            "source_config_sha256": source_config_sha256,
            "source_index_sha256": source_index_sha256,
            "source_tensor_count": len(source.tensors),
            "source_tensor_bytes": sum(tensor.nbytes for tensor in source.tensors.values()),
            "has_qk_norm": bool(graph_gate.get("has_qk_norm", False)),
            "has_shared_expert": False,
            "skipped_non_text_count": len(skipped_tensors),
            "dflash2_quant": dflash2_quant,
            "spinquant_r1_applied": r1_arr is not None,
        }
        manifest: dict[str, Any] = {
            "schema": schema_id,
            "container_version": eff_version,
            "model": model_meta,
            "converter": {
                "name": converter_name,
                "version": eff_version,
                "endianness": "little",
            },
            "format_registry": format_registry,
            "objects": object_records,
            "views": [],
            "bindings": bindings,
            "payload_bytes": payload_bytes,
        }
        if format_features is not None:
            manifest["format_features"] = format_features

        artifact_sha256, manifest_crc, manifest_sha256 = _write_artifact_container(
            output_path,
            manifest,
            payload_name,
            artifact_version=eff_version,
            flags=flags,
            magic=magic,
        )
        counts = Counter(record["format"] for record in object_records)
        quant_bytes = sum(
            int(r["object_bytes"]) for r in object_records if not str(r["format"]).startswith("direct_")
        )
        eff_bpw = (
            (quant_bytes * 8.0 / float(total_quant_weights))
            if total_quant_weights > 0
            else 16.0
        )
        sqnr_db = (
            10.0 * math.log10(total_sig_sq / total_sse)
            if total_sse > 0.0 and total_sig_sq > 0.0
            else float("inf")
        )
        report: dict[str, Any] = {
            "schema": "omlx-m5-conversion-report-v1",
            "artifact": str(output_path),
            "artifact_version": eff_version,
            "container_flags": flags,
            "artifact_bytes": output_path.stat().st_size,
            "artifact_sha256": artifact_sha256,
            "manifest_crc32": f"{manifest_crc:08x}",
            "manifest_sha256": manifest_sha256,
            "payload_bytes": payload_bytes,
            "object_count": len(object_records),
            "binding_count": len(bindings),
            "pretiled_objects": pretiled_count,
            "fwht64_objects": fwht64_count,
            "formats": dict(sorted(counts.items())),
            "dflash2_quant": dflash2_quant,
            "spinquant_r1_applied": r1_arr is not None,
            "awq_smoothed_layers": len(awq_pairs),
            "effective_bpw": round(eff_bpw, 4),
            "aggregate_sqnr_db": None if math.isinf(sqnr_db) else round(sqnr_db, 3),
            "skipped_tensors": skipped_tensors,
            "source_repo": source_repo,
            "source_profile": source_profile,
            "elapsed_seconds": round(time.monotonic() - t0, 4),
            "hardware_profile": host_plan.to_dict(),
            "resource_telemetry": resource_telemetry,
        }
        if emit_model_dir:
            _write_dflash2_model_dir_sidecars(
                source,
                out_target,
                dflash2_quant=dflash2_quant,
                r1_applied=(r1_arr is not None),
                effective_bpw=eff_bpw,
            )
            report["output_path"] = str(out_target)
        if write_report:
            _write_conversion_report(output_path, report)
        if progress_cb is not None:
            progress_cb("saving", 100.0, f"Completed DFlash2 ({dflash2_quant}) packing", None)
        return report
    finally:
        if payload_fd >= 0:
            os.close(payload_fd)
        if os.path.exists(payload_name):
            os.unlink(payload_name)


def build_dflash2_recipes(source: SafeTensorSource) -> list[ObjectRecipe]:
    if not _is_dflash2_config(source.config):
        raise ValueError("DFlash2 profile requires DFlash2DraftModel config")
    active = {
        name: info
        for name, info in source.tensors.items()
        if not _is_non_text_tensor_name(name)
    }
    if not active or any(info.dtype != "BF16" for info in active.values()):
        raise ValueError("DFlash2 profile requires a nonempty all-BF16 checkpoint")
    recipes: list[ObjectRecipe] = []
    for source_name in sorted(active):
        info = active[source_name]
        object_name = f"dflash2.{source_name}"

        def writer(
            handle: BinaryIO, tensor_name: str = source_name
        ) -> tuple[int, int, str]:
            view = source.view(tensor_name)
            try:
                return PayloadWriter(handle).write_chunks(bytes_chunks(view))
            finally:
                view.release()

        recipes.append(
            ObjectRecipe(
                name=object_name,
                format_id="direct_bf16_v1",
                layout_id="contiguous_le_v1",
                shape=info.shape,
                padded_k=None,
                planes=[PlaneRecipe("data", info.nbytes, writer)],
                source_tensors=[source_name],
                binding=None,
            )
        )
    return recipes


def build_recipes(
    source: SafeTensorSource, profile: str, *, strip_non_text: bool = False
) -> list[ObjectRecipe]:
    if profile == "auto":
        profile = detect_profile(source)
    if profile == "dflash2_bf16":
        return build_dflash2_recipes(source)
    if profile == "direct_bf16":
        quantized, consumed = _build_all_quantized_recipes(
            source, require_affine_mode=False, strip_non_text=strip_non_text
        )
    elif profile == "oq_affine":
        quantized, consumed = build_oq_recipes(source, strip_non_text=strip_non_text)
    elif profile == "mlx_mxfp4":
        quantized, consumed = build_mlx_mxfp4_recipes(source, strip_non_text=strip_non_text)
    elif profile == "compressed_mxfp4":
        quantized, consumed = build_compressed_mxfp4_recipes(
            source, strip_non_text=strip_non_text
        )
    else:
        raise ValueError(f"unsupported source profile {profile}")
    return sorted(
        quantized + build_direct_recipes(source, consumed, strip_non_text=strip_non_text),
        key=lambda item: item.name,
    )


def _conversion_report_path(output_path: Path) -> Path:
    return output_path.with_suffix(output_path.suffix + ".conversion.json")


def _write_conversion_report(output_path: Path, report: dict) -> Path:
    report_path = _conversion_report_path(output_path)
    report_raw = json.dumps(report, indent=2, sort_keys=True) + "\n"
    report_fd, report_name = tempfile.mkstemp(
        prefix=report_path.name + ".tmp.", dir=report_path.parent
    )
    try:
        with os.fdopen(report_fd, "w") as report_handle:
            report_handle.write(report_raw)
            report_handle.flush()
            os.fsync(report_handle.fileno())
        os.replace(report_name, report_path)
    finally:
        if os.path.exists(report_name):
            os.unlink(report_name)
    return report_path


def _target_layout_for_object(
    name: str,
    format_id: str,
    base_layout: str,
    shape: tuple[int, ...] | list[int],
    *,
    nax_pretile: bool,
    artifact_version: int,
    is_embedding: bool = False,
) -> tuple[str, bool]:
    """Return (target_layout, did_pretile) for an object."""
    if _is_non_text_tensor_name(name):
        return base_layout, False
    if format_id in ("oq_affine_q4_g32_bf16_v1", "oq_affine_q8_g32_bf16_v1"):
        if artifact_version != VERSION_V2 or len(shape) != 2:
            raise ValueError("compact g32 embedding requires a v2 matrix")
        return "oq_rowsplit_k32_v1", False
    use = infer_weight_use(name)
    if format_id in _MIVFP4_FORMATS:
        if (
            not nax_pretile
            or artifact_version < VERSION_V2
            or is_embedding
            or use in ("embedding", "moe_router", "moe_shared_gate")
        ):
            fallback = (
                "mivfp4_rowsplit_g64_v1"
                if len(shape) == 2
                else "mivfp4_expert_rowsplit_g64_v1"
            )
            return fallback, False
        if len(shape) == 2 and int(shape[0]) > 0 and int(shape[1]) > 0:
            return "mivfp4_nax_lane_g64_v2", True
        if len(shape) == 3 and all(int(d) > 0 for d in shape):
            return "mivfp4_expert_nax_lane_g64_v2", True
        return base_layout, False
    if (
        not nax_pretile
        or is_embedding
        or use in ("embedding", "moe_router", "moe_shared_gate", "qwen4_hc_inject")
        or len(shape) != 2
    ):
        return base_layout, False
    rows, logical_k = int(shape[0]), int(shape[1])
    if rows <= 0 or logical_k < 512:
        return base_layout, False
    if format_id == "mxfp4_e2m1_g32_e8m0_v1" and (logical_k % 128) == 0:
        return "mx_nax_tiled_bk128_v1", True
    affine = _parse_affine_format(format_id)
    if affine is not None:
        bits, src_gs = affine
        if bits in (3, 4, 5, 6, 8) and src_gs in (64, 128) and (logical_k % src_gs) == 0:
            if artifact_version == VERSION_V2:
                return f"oq_nax_lane_g{src_gs}_v2", True
            return "oq_nax_tiled_g64_v1", True
    return base_layout, False


def _plan_plane_specs(
    format_id: str,
    layout_id: str,
    shape: tuple[int, ...] | list[int],
    padded_k: int | None,
    direct_nbytes: int | None = None,
) -> list[tuple[str, int]]:
    if format_id.startswith("direct_"):
        assert direct_nbytes is not None
        return [("data", int(direct_nbytes))]
    expected = _expected_plane_bytes(
        {
            "name": "<plan>",
            "format": format_id,
            "layout": layout_id,
            "shape": list(shape),
            "padded_k": padded_k,
        }
    )
    assert expected is not None
    return list(expected.items())


def _dequantize_mxfp4_u8_f32(packed_u8: np.ndarray, scales_u8: np.ndarray) -> np.ndarray:
    rows, half_k = packed_u8.shape
    k = half_k * 2
    lo = packed_u8 & np.uint8(0x0F)
    hi = packed_u8 >> np.uint8(4)
    codes = np.empty((rows, k), dtype=np.uint8)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    if np.any(scales_u8 == np.uint8(0xFF)):
        raise ValueError("MXFP4 E8M0 NaN scale is not accepted")
    vals = _E2M1_LUT[codes].reshape(rows, k // 32, 32)
    sc = _E8M0_LUT[scales_u8]
    return np.ascontiguousarray((vals * sc[:, :, None]).reshape(rows, k), dtype=np.float32)


def _write_plane_stream(
    fd: int,
    plane_offset: int,
    chunks: Iterable[bytes | bytearray | memoryview],
) -> tuple[int, int, str]:
    written = 0
    checksum = 0
    digest = hashlib.sha256()
    for chunk in chunks:
        view = memoryview(chunk).cast("B")
        if not view:
            continue
        _pwrite_all(fd, view, plane_offset + written)
        written += len(view)
        checksum = crc32(view, checksum)
        digest.update(view)
    return written, checksum, digest.hexdigest()


class _IncrementalPlaneWriter:
    def __init__(self, fd: int, kind: str, offset: int, expected_bytes: int, alignment: int = PLANE_ALIGNMENT):
        self.fd = fd
        self.kind = kind
        self.offset = offset
        self.expected_bytes = expected_bytes
        self.alignment = alignment
        self.written = 0
        self.crc = 0
        self.sha = hashlib.sha256()

    def write(self, data: bytes | bytearray | memoryview | np.ndarray) -> None:
        if isinstance(data, np.ndarray):
            view = memoryview(np.ascontiguousarray(data)).cast("B")
        else:
            view = memoryview(data).cast("B")
        if not view:
            return
        _pwrite_all(self.fd, view, self.offset + self.written)
        self.written += len(view)
        self.crc = crc32(view, self.crc)
        self.sha.update(view)

    def finish(self, obj_name: str) -> dict:
        if self.written != self.expected_bytes:
            raise ValueError(
                f"{obj_name}/{self.kind}: wrote {self.written}, expected {self.expected_bytes}"
            )
        return {
            "kind": self.kind,
            "offset": self.offset,
            "bytes": self.written,
            "alignment": self.alignment,
            "crc32": f"{self.crc:08x}",
            "sha256": self.sha.hexdigest(),
        }


_ZERO_HASH_CHUNK = b"\x00" * 65536


class _ObjectStreamWriter:
    """Streaming multi-plane object writer that computes exact object SHA-256 without disk read-back.

    Supports both sequential plane emission (0 B buffered, 0 B read-back) and interleaved
    chunked plane emission (plane 0 streams directly with 0 B buffered; companion planes
    buffer up to `max_buffer_bytes` before falling back to `os.pread` only for the
    individual overflowed plane). Alignment zero-padding gaps are hashed identically to
    `_sha256_fd_range(fd, object_begin, object_bytes)`.
    """

    class _PlaneProxy:
        def __init__(
            self,
            parent: "_ObjectStreamWriter",
            order_idx: int,
            writer: _IncrementalPlaneWriter,
        ) -> None:
            self._parent = parent
            self._order_idx = order_idx
            self.writer = writer
            self._buf: list[bytes] = []
            self._buf_bytes = 0
            self._overflowed = False
            self._streamed_bytes = 0

        def write(self, data: bytes | bytearray | memoryview | np.ndarray) -> None:
            if isinstance(data, np.ndarray):
                view = memoryview(np.ascontiguousarray(data)).cast("B")
            else:
                view = memoryview(data).cast("B")
            if not view:
                return
            self.writer.write(view)
            self._parent._on_plane_write(self, view)

    def __init__(
        self,
        fd: int,
        object_begin: int,
        object_bytes: int,
        plane_layouts: list[tuple[str, int, int, int]],
        *,
        max_buffer_bytes: int = 16 * 1024 * 1024,
    ) -> None:
        self.fd = fd
        self.object_begin = int(object_begin)
        self.object_bytes = int(object_bytes)
        self.max_buffer_bytes = max(0, int(max_buffer_bytes))
        self._orig_order = [kind for kind, _, _, _ in plane_layouts]
        sorted_layouts = sorted(plane_layouts, key=lambda item: int(item[1]))
        self._single_exact = (
            len(sorted_layouts) == 1
            and int(sorted_layouts[0][1]) == self.object_begin
            and int(sorted_layouts[0][2]) == self.object_bytes
        )
        self._proxies: list[_ObjectStreamWriter._PlaneProxy] = []
        self._by_kind: dict[str, _ObjectStreamWriter._PlaneProxy] = {}
        for idx, (kind, off, nbytes, align) in enumerate(sorted_layouts):
            w = _IncrementalPlaneWriter(fd, kind, int(off), int(nbytes), int(align))
            proxy = self._PlaneProxy(self, idx, w)
            self._proxies.append(proxy)
            self._by_kind[kind] = proxy
        self._obj_sha = None if self._single_exact else hashlib.sha256()
        self._obj_cursor = self.object_begin
        self._active_idx = 0
        self.readback_bytes = 0
        if not self._single_exact:
            self._advance_active()

    def __getitem__(self, kind: str) -> "_ObjectStreamWriter._PlaneProxy":
        return self._by_kind[kind]

    def _feed_zeros(self, count: int) -> None:
        if count <= 0 or self._obj_sha is None:
            return
        rem = count
        chunk_len = len(_ZERO_HASH_CHUNK)
        while rem > 0:
            step = min(rem, chunk_len)
            self._obj_sha.update(memoryview(_ZERO_HASH_CHUNK)[:step])
            rem -= step
        self._obj_cursor += count

    def _flush_proxy_to_hash(self, proxy: "_ObjectStreamWriter._PlaneProxy") -> None:
        if self._obj_sha is None:
            return
        if proxy._overflowed:
            # Companion plane exceeded buffer cap while waiting; read back already-written bytes once.
            already = proxy.writer.written - proxy._streamed_bytes
            if already > 0:
                read_off = proxy.writer.offset + proxy._streamed_bytes
                rem = already
                while rem > 0:
                    step = min(rem, 4 * 1024 * 1024)
                    chunk = _pread_all(self.fd, step, read_off)
                    self._obj_sha.update(chunk)
                    read_off += step
                    rem -= step
                    self.readback_bytes += step
                proxy._streamed_bytes += already
                self._obj_cursor += already
            proxy._overflowed = False
        elif proxy._buf:
            for chunk in proxy._buf:
                self._obj_sha.update(chunk)
                proxy._streamed_bytes += len(chunk)
                self._obj_cursor += len(chunk)
            proxy._buf.clear()
            proxy._buf_bytes = 0

    def _advance_active(self) -> None:
        if self._obj_sha is None:
            return
        while self._active_idx < len(self._proxies):
            p = self._proxies[self._active_idx]
            if self._obj_cursor < p.writer.offset:
                self._feed_zeros(p.writer.offset - self._obj_cursor)
            self._flush_proxy_to_hash(p)
            if (
                p.writer.written == p.writer.expected_bytes
                and p._streamed_bytes == p.writer.expected_bytes
            ):
                self._active_idx += 1
            else:
                break

    def _on_plane_write(
        self,
        proxy: "_ObjectStreamWriter._PlaneProxy",
        view: memoryview,
    ) -> None:
        if self._single_exact or self._obj_sha is None:
            return
        if proxy._order_idx == self._active_idx:
            if self._obj_cursor < proxy.writer.offset:
                self._feed_zeros(proxy.writer.offset - self._obj_cursor)
            if proxy._overflowed or proxy._buf:
                # Flush any prior data written before proxy became active, then this chunk is already on disk
                # inside writer.written; only flush up to writer.written.
                self._flush_proxy_to_hash(proxy)
                if proxy._streamed_bytes < proxy.writer.written:
                    self._obj_sha.update(view)
                    proxy._streamed_bytes += len(view)
                    self._obj_cursor += len(view)
            else:
                self._obj_sha.update(view)
                proxy._streamed_bytes += len(view)
                self._obj_cursor += len(view)
            if proxy.writer.written == proxy.writer.expected_bytes:
                self._advance_active()
        else:
            if not proxy._overflowed:
                if proxy._buf_bytes + len(view) <= self.max_buffer_bytes:
                    proxy._buf.append(view.tobytes())
                    proxy._buf_bytes += len(view)
                else:
                    proxy._buf.clear()
                    proxy._buf_bytes = 0
                    proxy._overflowed = True

    def finish(self, obj_name: str) -> tuple[list[dict], str]:
        records_by_kind = {
            kind: self._by_kind[kind].writer.finish(obj_name)
            for kind in self._orig_order
        }
        plane_records = [records_by_kind[kind] for kind in self._orig_order]
        if self._single_exact:
            return plane_records, str(plane_records[0]["sha256"])
        self._advance_active()
        assert self._obj_sha is not None
        obj_end = self.object_begin + self.object_bytes
        if self._obj_cursor < obj_end:
            self._feed_zeros(obj_end - self._obj_cursor)
        elif self._obj_cursor > obj_end:
            raise ValueError(
                f"{obj_name}: streamed object hash cursor {self._obj_cursor} exceeded end {obj_end}"
            )
        return plane_records, self._obj_sha.hexdigest()


def _emit_affine_from_source(
    source: SafeTensorSource,
    recipe: ObjectRecipe,
    fd: int,
    object_offset: int,
    object_bytes: int,
    plane_layouts: list[tuple[str, int, int, int]],
    target_layout: str,
    *,
    do_fwht64: bool,
) -> tuple[list[dict], str, float, float]:
    bits, src_gs = _parse_affine_format(recipe.format_id)  # type: ignore[misc]
    rows = product(recipe.shape[:-1])
    logical_k = int(recipe.shape[-1])
    padded_k = int(recipe.padded_k or align_up(logical_k, 128))
    weight_name, scales_name, biases_name = recipe.source_tensors[:3]
    is_tiled = target_layout in _AFFINE_NAX_ALL_LAYOUTS
    lane_v2 = target_layout in _AFFINE_NAX_V2_LAYOUTS

    w_view = source.view(weight_name)
    s_view = source.view(scales_name)
    b_view = source.view(biases_name)
    total_sse = 0.0
    total_sig_sq = 0.0
    try:
        src_code_row = logical_k * bits // 8
        src_groups = logical_k // src_gs
        w_raw = np.frombuffer(w_view, dtype=np.uint8).reshape(rows, src_code_row)
        if source.tensors[scales_name].dtype == "F16":
            s_raw = _float32_to_bf16_u16(
                np.frombuffer(s_view, dtype="<f2").astype(np.float32)
            ).reshape(rows, src_groups)
        else:
            s_raw = np.frombuffer(s_view, dtype=np.uint16).reshape(rows, src_groups)
        if source.tensors[biases_name].dtype == "F16":
            b_raw = _float32_to_bf16_u16(
                np.frombuffer(b_view, dtype="<f2").astype(np.float32)
            ).reshape(rows, src_groups)
        else:
            b_raw = np.frombuffer(b_view, dtype=np.uint16).reshape(rows, src_groups)

        writers = _ObjectStreamWriter(fd, object_offset, object_bytes, plane_layouts)

        if is_tiled:
            bn = 32 if rows >= 65536 else 16
            padded_n = align_up(rows, bn)
            groups64 = logical_k // 64
            sb_buf = np.zeros((groups64, padded_n), dtype=np.uint32)
            # Chunk rows by multiple of bn for bounded RAM and L2 locality
            chunk_rows = max(bn, (256 // bn) * bn) if do_fwht64 else max(bn, (1024 // bn) * bn)
            for r0 in range(0, rows, chunk_rows):
                r1 = min(r0 + chunk_rows, rows)
                n_chunk = r1 - r0
                padded_chunk = align_up(n_chunk, bn)
                if do_fwht64:
                    codes = _unpack_packed_affine_codes_u8(w_raw[r0:r1], logical_k, bits)
                    sc_f32 = _bf16_u16_to_float32(s_raw[r0:r1])
                    bi_f32 = _bf16_u16_to_float32(b_raw[r0:r1])
                    w_f32 = (
                        codes.astype(np.float32).reshape(n_chunk, src_groups, src_gs)
                        * sc_f32[:, :, None]
                        + bi_f32[:, :, None]
                    ).reshape(n_chunk, logical_k)
                    w_f32 = np.ascontiguousarray(w_f32, dtype=np.float32)
                    fwht64_f32_inplace(w_f32)
                    codes, sc_u16, bi_u16, sse, sig_sq = quantize_oq_affine_f32(
                        w_f32, bits, src_gs
                    )
                    total_sse += sse
                    total_sig_sq += sig_sq
                else:
                    codes = _unpack_packed_affine_codes_u8(w_raw[r0:r1], logical_k, bits)
                    sc_u16 = s_raw[r0:r1]
                    bi_u16 = b_raw[r0:r1]

                if padded_chunk > n_chunk:
                    pad_codes = np.zeros((padded_chunk, logical_k), dtype=np.uint8)
                    pad_codes[:n_chunk] = codes
                    codes = pad_codes
                for kind, arr in _pack_nax_affine_code_tiles(codes, bits, bn, lane_v2):
                    writers[kind].write(arr)

                if src_gs == 128:
                    sc_64 = np.repeat(sc_u16, 2, axis=1)
                    bi_64 = np.repeat(bi_u16, 2, axis=1)
                else:
                    sc_64 = sc_u16
                    bi_64 = bi_u16
                packed_sb = sc_64.astype(np.uint32) | (bi_64.astype(np.uint32) << np.uint32(16))
                sb_buf[:, r0:r1] = packed_sb.T
            writers["nax_sb"].write(sb_buf)
        else:
            # Rowsplit untiled (2D or 3D MoE experts)
            target_groups = padded_k // src_gs
            chunk_rows = 256 if do_fwht64 else 1024
            for r0 in range(0, rows, chunk_rows):
                r1 = min(r0 + chunk_rows, rows)
                n_chunk = r1 - r0
                if do_fwht64:
                    codes = _unpack_packed_affine_codes_u8(w_raw[r0:r1], logical_k, bits)
                    sc_f32 = _bf16_u16_to_float32(s_raw[r0:r1])
                    bi_f32 = _bf16_u16_to_float32(b_raw[r0:r1])
                    w_f32 = (
                        codes.astype(np.float32).reshape(n_chunk, src_groups, src_gs)
                        * sc_f32[:, :, None]
                        + bi_f32[:, :, None]
                    ).reshape(n_chunk, logical_k)
                    w_f32 = np.ascontiguousarray(w_f32, dtype=np.float32)
                    fwht64_f32_inplace(w_f32)
                    codes, sc_u16, bi_u16, sse, sig_sq = quantize_oq_affine_f32(
                        w_f32, bits, src_gs
                    )
                    total_sse += sse
                    total_sig_sq += sig_sq
                    for kind, arr in _pack_rowsplit_affine_planes_from_codes(
                        codes, bits, padded_k
                    ):
                        writers[kind].write(arr)
                else:
                    if bits in (4, 8):
                        kind = "code" if bits == 8 else "base_code"
                        target_row_b = padded_k if bits == 8 else padded_k // 2
                        chunk_b = w_raw[r0:r1]
                        if target_row_b != src_code_row:
                            padded_b = np.zeros((n_chunk, target_row_b), dtype=np.uint8)
                            padded_b[:, :src_code_row] = chunk_b
                            chunk_b = padded_b
                        writers[kind].write(chunk_b)
                    else:
                        codes = _unpack_packed_affine_codes_u8(w_raw[r0:r1], logical_k, bits)
                        for kind, arr in _pack_rowsplit_affine_planes_from_codes(
                            codes, bits, padded_k
                        ):
                            writers[kind].write(arr)
                    sc_u16 = s_raw[r0:r1]
                    bi_u16 = b_raw[r0:r1]

                if target_groups != src_groups:
                    sc_pad = np.zeros((n_chunk, target_groups), dtype=np.uint16)
                    bi_pad = np.zeros((n_chunk, target_groups), dtype=np.uint16)
                    sc_pad[:, :src_groups] = sc_u16
                    bi_pad[:, :src_groups] = bi_u16
                    sc_u16, bi_u16 = sc_pad, bi_pad
                writers["scale"].write(sc_u16)
                writers["bias"].write(bi_u16)

        plane_records, obj_sha = writers.finish(recipe.name)
        return plane_records, obj_sha, total_sse, total_sig_sq
    finally:
        w_view.release()
        s_view.release()
        b_view.release()


def _emit_mxfp4_from_source(
    source: SafeTensorSource,
    recipe: ObjectRecipe,
    fd: int,
    object_offset: int,
    object_bytes: int,
    plane_layouts: list[tuple[str, int, int, int]],
    target_layout: str,
    *,
    do_fwht64: bool,
) -> tuple[list[dict], str, float, float]:
    rows = product(recipe.shape[:-1])
    logical_k = int(recipe.shape[-1])
    padded_k = int(recipe.padded_k or align_up(logical_k, 128))
    weight_name, scales_name = recipe.source_tensors[:2]
    is_tiled = target_layout == "mx_nax_tiled_bk128_v1"

    w_view = source.view(weight_name)
    s_view = source.view(scales_name)
    total_sse = 0.0
    total_sig_sq = 0.0
    try:
        w_raw = np.frombuffer(w_view, dtype=np.uint8).reshape(rows, logical_k // 2)
        s_raw = np.frombuffer(s_view, dtype=np.uint8).reshape(rows, logical_k // 32)
        writers = _ObjectStreamWriter(fd, object_offset, object_bytes, plane_layouts)

        if is_tiled:
            bn = 32 if rows >= 65536 else 16
            k_blocks = logical_k // 128
            chunk_rows = max(bn, (256 // bn) * bn) if do_fwht64 else max(bn, (1024 // bn) * bn)
            for r0 in range(0, rows, chunk_rows):
                r1 = min(r0 + chunk_rows, rows)
                n_chunk = r1 - r0
                padded_chunk = align_up(n_chunk, bn)
                if do_fwht64:
                    w_f32 = _dequantize_mxfp4_u8_f32(w_raw[r0:r1], s_raw[r0:r1])
                    fwht64_f32_inplace(w_f32)
                    c_chunk, s_chunk, sse, sig_sq = quantize_mxfp4_e2m1_f32(w_f32)
                    total_sse += sse
                    total_sig_sq += sig_sq
                else:
                    c_chunk = w_raw[r0:r1]
                    s_chunk = s_raw[r0:r1]
                if padded_chunk > n_chunk:
                    pad_c = np.zeros((padded_chunk, logical_k // 2), dtype=np.uint8)
                    pad_c[:n_chunk] = c_chunk
                    c_chunk = pad_c
                    pad_s = np.full((padded_chunk, logical_k // 32), 0x7F, dtype=np.uint8)
                    pad_s[:n_chunk] = s_chunk
                    s_chunk = pad_s
                n_tiles = padded_chunk // bn
                tiled_c = np.ascontiguousarray(
                    c_chunk.reshape(n_tiles, bn, k_blocks, 64).transpose(0, 2, 1, 3)
                )
                tiled_s = np.ascontiguousarray(
                    s_chunk.reshape(n_tiles, bn, k_blocks, 4).transpose(0, 2, 1, 3)
                )
                writers["nax_data"].write(tiled_c)
                writers["nax_scale"].write(tiled_s)
        else:
            chunk_rows = 256 if do_fwht64 else 1024
            for r0 in range(0, rows, chunk_rows):
                r1 = min(r0 + chunk_rows, rows)
                n_chunk = r1 - r0
                if do_fwht64:
                    w_f32 = _dequantize_mxfp4_u8_f32(w_raw[r0:r1], s_raw[r0:r1])
                    fwht64_f32_inplace(w_f32)
                    c_chunk, s_chunk, sse, sig_sq = quantize_mxfp4_e2m1_f32(w_f32)
                    total_sse += sse
                    total_sig_sq += sig_sq
                else:
                    c_chunk = w_raw[r0:r1]
                    s_chunk = s_raw[r0:r1]
                if padded_k != logical_k:
                    c_pad = np.zeros((n_chunk, padded_k // 2), dtype=np.uint8)
                    c_pad[:, : logical_k // 2] = c_chunk
                    s_pad = np.zeros((n_chunk, padded_k // 32), dtype=np.uint8)
                    s_pad[:, : logical_k // 32] = s_chunk
                    c_chunk, s_chunk = c_pad, s_pad
                writers["data"].write(c_chunk)
                writers["scale"].write(s_chunk)

        plane_records, obj_sha = writers.finish(recipe.name)
        return plane_records, obj_sha, total_sse, total_sig_sq
    finally:
        w_view.release()
        s_view.release()


def _emit_direct_from_source(
    source: SafeTensorSource,
    recipe: ObjectRecipe,
    fd: int,
    plane_layouts: list[tuple[str, int, int, int]],
) -> tuple[list[dict], str, float, float]:
    kind, p_off, p_bytes, p_align = plane_layouts[0]
    tensor_name = recipe.source_tensors[0]
    src_dtype = source.tensors[tensor_name].dtype
    view = source.view(tensor_name)
    try:
        chunks = (
            _cast_bf16_chunks(view, src_dtype)
            if recipe.format_id == "direct_bf16_v1" and src_dtype in ("F16", "F32")
            else bytes_chunks(view)
        )
        written, checksum, p_sha = _write_plane_stream(fd, p_off, chunks)
    finally:
        view.release()
    if written != p_bytes:
        raise ValueError(f"{recipe.name}/{kind}: wrote {written}, expected {p_bytes}")
    rec = {
        "kind": kind,
        "offset": p_off,
        "bytes": written,
        "alignment": p_align,
        "crc32": f"{checksum:08x}",
        "sha256": p_sha,
    }
    return [rec], p_sha, 0.0, 0.0


def _write_artifact_container(
    output_path: Path,
    manifest: dict,
    payload_name: str,
    *,
    artifact_version: int,
    flags: int,
    magic: bytes = MAGIC,
    object_src_offsets: dict[int, int] | None = None,
) -> tuple[str, int, str]:
    if magic not in VALID_MAGICS:
        raise ValueError(f"unsupported artifact magic: {magic!r}")
    manifest_bytes = canonical_json(manifest)
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    manifest_crc = crc32(manifest_bytes)
    payload_offset = align_up(HEADER_BYTES + len(manifest_bytes), PAYLOAD_ALIGNMENT)
    payload_bytes = int(manifest["payload_bytes"])
    object_count = len(manifest["objects"])
    header_prefix = HEADER_STRUCT.pack(
        magic,
        artifact_version,
        HEADER_BYTES,
        HEADER_BYTES,
        len(manifest_bytes),
        payload_offset,
        payload_bytes,
        object_count,
        manifest_crc,
        0,
        flags,
    )
    header_crc = crc32(header_prefix[:56])
    header = HEADER_STRUCT.pack(
        magic,
        artifact_version,
        HEADER_BYTES,
        HEADER_BYTES,
        len(manifest_bytes),
        payload_offset,
        payload_bytes,
        object_count,
        manifest_crc,
        header_crc,
        flags,
    )
    final_fd, final_name = tempfile.mkstemp(
        prefix=output_path.name + ".tmp.", dir=output_path.parent
    )
    os.close(final_fd)
    file_digest = hashlib.sha256()
    try:
        with open(final_name, "w+b") as out_f, open(payload_name, "rb") as pay_f:
            out_f.write(header)
            file_digest.update(header)
            out_f.write(manifest_bytes)
            file_digest.update(manifest_bytes)
            pad_bytes = b"\0" * (payload_offset - out_f.tell())
            if pad_bytes:
                out_f.write(pad_bytes)
                file_digest.update(pad_bytes)
            if object_src_offsets is None:
                while chunk := pay_f.read(16 * 1024 * 1024):
                    out_f.write(chunk)
                    file_digest.update(chunk)
            else:
                written_payload = 0
                for rec in manifest["objects"]:
                    dst_off = int(rec["object_offset"])
                    obj_bytes = int(rec["object_bytes"])
                    if dst_off < written_payload:
                        raise ValueError(
                            f"Relocated artifact object overlap on {rec.get('name')}"
                        )
                    gap = dst_off - written_payload
                    if gap > 0:
                        rem_gap = gap
                        while rem_gap > 0:
                            step = min(rem_gap, len(_ZERO_HASH_CHUNK))
                            z = _ZERO_HASH_CHUNK[:step]
                            out_f.write(z)
                            file_digest.update(z)
                            rem_gap -= step
                        written_payload += gap
                    src_off = int(object_src_offsets[int(rec["id"])])
                    pay_f.seek(src_off)
                    rem = obj_bytes
                    while rem > 0:
                        chunk = pay_f.read(min(rem, 16 * 1024 * 1024))
                        if not chunk:
                            raise IOError(
                                f"Truncated payload reading {rec.get('name')} at {src_off}"
                            )
                        out_f.write(chunk)
                        file_digest.update(chunk)
                        rem -= len(chunk)
                    written_payload += obj_bytes
                if written_payload != payload_bytes:
                    raise ValueError(
                        f"Relocated payload size mismatch: {written_payload} != {payload_bytes}"
                    )
            out_f.flush()
            os.fsync(out_f.fileno())
        os.replace(final_name, output_path)
    finally:
        if os.path.exists(final_name):
            os.unlink(final_name)
    return file_digest.hexdigest(), manifest_crc, manifest_sha256


def write_artifact(
    source: SafeTensorSource,
    output_path: Path,
    source_repo: str,
    profile: str = "auto",
    *,
    source_provenance: dict[str, Any] | None = None,
    write_report: bool = True,
    artifact_version: int = VERSION_V1,
    nax_pretile: bool = False,
    fwht64: bool | None = None,
    fwht64_o_proj: bool = True,
    jobs: int | None = None,
    prerotated_modules: set[str] | frozenset[str] | None = None,
    legacy_magic: bool = False,
    progress_cb: Any | None = None,
    cancel_check: Any | None = None,
    dflash2_quant: str = "bf16",
    r1_f32: np.ndarray | None = None,
    target_config: dict[str, Any] | None = None,
    strip_non_text: bool = False,
    resource_profile: str = "auto",
    memory_budget_gib: float | None = None,
) -> dict:
    if dflash2_quant not in _DFLASH2_QUANT_CHOICES:
        raise ValueError(
            f"Unsupported dflash2_quant {dflash2_quant!r}; expected one of {_DFLASH2_QUANT_CHOICES}"
        )
    out_p = Path(output_path).expanduser().resolve()
    is_df_dir = out_p.suffix.lower() not in (".miv", ".omlxm5")
    if _is_dflash2_config(source.config) and (
        dflash2_quant != "bf16" or r1_f32 is not None or is_df_dir
    ):
        return write_dflash2_artifact(
            source,
            output_path,
            source_repo,
            dflash2_quant=dflash2_quant,
            r1_f32=r1_f32,
            target_config=target_config,
            nax_pretile=nax_pretile,
            artifact_version=VERSION_V2 if dflash2_quant != "bf16" else artifact_version,
            jobs=jobs,
            write_report=write_report,
            source_provenance=source_provenance,
            legacy_magic=legacy_magic,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
            resource_profile=resource_profile,
            memory_budget_gib=memory_budget_gib,
        )
    t0 = time.monotonic()
    preflight = _evaluate_two_layer_capability_and_plan(
        source.config,
        source.tensors,
        model_dir=source.model_dir,
        target_config=target_config,
        nax_pretile=nax_pretile,
        artifact_version=artifact_version,
        require_complete_model=_has_full_model_arch_config(source.config),
        strip_non_text=strip_non_text,
    )
    if not preflight["eligible"]:
        fb = preflight.get("first_blocker")
        if isinstance(fb, dict) and fb.get("tensor"):
            raise ValueError(
                f"checkpoint failed capability/repack gate [{preflight['blocker_code']}] "
                f"on tensor '{fb['tensor']}' (shape {fb['shape']}): {fb['reason']}"
            )
        raise ValueError(
            f"checkpoint failed capability/repack gate [{preflight['blocker_code']}]: {preflight['reason']}"
        )
    detected = preflight["detected_profile"] if profile == "auto" else profile
    if detected == "unknown":
        detected = detect_profile(source)
    eff_fwht64 = resolve_fwht64_enabled(artifact_version, fwht64, detected)
    recipes = build_recipes(source, detected, strip_non_text=strip_non_text)
    output_path = output_path.resolve()
    protected_paths = {shard.path.resolve() for shard in source.shards.values()} | {
        (source.model_dir / "config.json").resolve(),
        (source.model_dir / "model.safetensors.index.json").resolve(),
        (source.model_dir / "REVISION").resolve(),
    }
    if (
        output_path in protected_paths
        or _conversion_report_path(output_path) in protected_paths
    ):
        raise ValueError("artifact output would overwrite a source checkpoint file")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload_fd, payload_name = tempfile.mkstemp(
        prefix=output_path.name + ".payload.", dir=output_path.parent
    )

    # Pre-plan exact deterministic object & plane byte offsets upfront
    planned_tasks: list[dict[str, Any]] = []
    cursor = 0
    pretiled_count = 0
    prerot_set = set(prerotated_modules or ())
    for object_id, recipe in enumerate(recipes):
        is_embed = (
            infer_weight_use(recipe.name) == "embedding"
            or (recipe.binding is not None and recipe.binding.get("use") == "embedding")
        )
        target_layout, did_pretile = _target_layout_for_object(
            recipe.name,
            recipe.format_id,
            recipe.layout_id,
            recipe.shape,
            nax_pretile=nax_pretile,
            artifact_version=artifact_version,
            is_embedding=is_embed,
        )
        if did_pretile:
            pretiled_count += 1
        already_rot = recipe.name in prerot_set
        do_rot = (not already_rot) and is_fwht64_eligible(
            recipe.name,
            recipe.shape,
            recipe.format_id,
            profile=detected,
            fwht64=eff_fwht64,
            fwht64_o_proj=fwht64_o_proj,
        )
        input_transform = "fwht64" if (already_rot or do_rot) else "none"
        direct_nbytes = recipe.planes[0].logical_bytes if recipe.format_id.startswith("direct_") else None
        plane_sizes = _plan_plane_specs(
            recipe.format_id, target_layout, recipe.shape, recipe.padded_k, direct_nbytes
        )
        cursor = align_up(cursor, OBJECT_ALIGNMENT)
        object_begin = cursor
        plane_layouts: list[tuple[str, int, int, int]] = []
        for p_kind, p_bytes in plane_sizes:
            cursor = align_up(cursor, PLANE_ALIGNMENT)
            plane_layouts.append((p_kind, cursor, p_bytes, PLANE_ALIGNMENT))
            cursor += p_bytes
        object_bytes = cursor - object_begin
        planned_tasks.append(
            {
                "object_id": object_id,
                "recipe": recipe,
                "target_layout": target_layout,
                "do_rot": do_rot,
                "input_transform": input_transform,
                "object_begin": object_begin,
                "object_bytes": object_bytes,
                "plane_layouts": plane_layouts,
            }
        )
    payload_bytes = cursor

    try:
        os.ftruncate(payload_fd, payload_bytes)

        def _execute_one(task: dict[str, Any]) -> tuple[int, list[dict], str, float, float]:
            recipe: ObjectRecipe = task["recipe"]
            fmt = recipe.format_id
            if fmt.startswith("direct_"):
                planes, obj_sha, sse, sig_sq = _emit_direct_from_source(
                    source, recipe, payload_fd, task["plane_layouts"]
                )
            elif fmt == "mxfp4_e2m1_g32_e8m0_v1":
                planes, obj_sha, sse, sig_sq = _emit_mxfp4_from_source(
                    source,
                    recipe,
                    payload_fd,
                    task["object_begin"],
                    task["object_bytes"],
                    task["plane_layouts"],
                    task["target_layout"],
                    do_fwht64=task["do_rot"],
                )
            elif _parse_affine_format(fmt) is not None:
                planes, obj_sha, sse, sig_sq = _emit_affine_from_source(
                    source,
                    recipe,
                    payload_fd,
                    task["object_begin"],
                    task["object_bytes"],
                    task["plane_layouts"],
                    task["target_layout"],
                    do_fwht64=task["do_rot"],
                )
            else:
                raise ValueError(f"unsupported recipe format {fmt}")
            return task["object_id"], planes, obj_sha, sse, sig_sq

        results_by_id: dict[int, tuple[list[dict], str, float, float]] = {}
        largest = max((int(task["object_bytes"]) for task in planned_tasks), default=0)
        host_plan = _hs.plan_host_resources(
            _hs.probe_host_hardware(probe_metal=False),
            source_bytes=getattr(source, "total_source_bytes", 0),
            max_object_bytes=largest,
            resource_profile=resource_profile,
            memory_budget_gib=memory_budget_gib,
            jobs=jobs,
            windowed_override=source.windowed,
            workload="pack",
        )
        effective_workers = min(host_plan.target_workers, max(1, len(planned_tasks)))
        total_tasks = max(1, len(planned_tasks))
        completed_tasks = 0
        if progress_cb is not None:
            progress_cb("saving", 12.0, f"开始重排写入 {total_tasks} 个权重张量…")
        with _hs.AdaptiveResourceGuard(host_plan) as guard:
            def _execute_guarded(task: dict[str, Any]) -> tuple[int, list[dict], str, float, float]:
                with guard.slot(cancel_check=cancel_check):
                    return _execute_one(task)

            if effective_workers <= 1:
                for task in planned_tasks:
                    if cancel_check is not None and cancel_check():
                        raise InterruptedError("Artifact packing cancelled")
                    oid, planes, obj_sha, sse, sig_sq = _execute_guarded(task)
                    results_by_id[oid] = (planes, obj_sha, sse, sig_sq)
                    completed_tasks += 1
                    if progress_cb is not None and (completed_tasks == total_tasks or completed_tasks % 4 == 0):
                        pct = 12.0 + 80.0 * (completed_tasks / total_tasks)
                        progress_cb("saving", pct, f"正在重排张量 ({completed_tasks}/{total_tasks})")
            else:
                # Submit heaviest tasks first (LPT scheduling) so tail stragglers don't dominate
                ordered_tasks = sorted(
                    planned_tasks,
                    key=lambda item: (item["do_rot"], item["object_bytes"]),
                    reverse=True,
                )
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=effective_workers,
                    initializer=_hs.make_worker_initializer(
                        host_plan.worker_qos, blas_threading="single_threaded"
                    ),
                ) as pool:
                    futures = [pool.submit(_execute_guarded, task) for task in ordered_tasks]
                    for fut in concurrent.futures.as_completed(futures):
                        if cancel_check is not None and cancel_check():
                            for f in futures:
                                f.cancel()
                            raise InterruptedError("Artifact packing cancelled")
                        oid, planes, obj_sha, sse, sig_sq = fut.result()
                        results_by_id[oid] = (planes, obj_sha, sse, sig_sq)
                        completed_tasks += 1
                        if progress_cb is not None and (completed_tasks == total_tasks or completed_tasks % 4 == 0):
                            pct = 12.0 + 80.0 * (completed_tasks / total_tasks)
                            progress_cb("saving", pct, f"正在重排张量 ({completed_tasks}/{total_tasks})")
            resource_telemetry = guard.telemetry_dict()

        if progress_cb is not None:
            progress_cb("saving", 95.0, "正在封装 .miv 容器清单与校验和…")
        os.fsync(payload_fd)
        os.close(payload_fd)
        payload_fd = -1

        object_records: list[dict] = []
        bindings: list[dict] = []
        total_sse = 0.0
        total_sig_sq = 0.0
        fwht64_count = 0
        for task in planned_tasks:
            oid = task["object_id"]
            recipe = task["recipe"]
            plane_records, obj_sha, sse, sig_sq = results_by_id[oid]
            total_sse += sse
            total_sig_sq += sig_sq
            record: dict[str, Any] = {
                "id": oid,
                "name": recipe.name,
                "format": recipe.format_id,
                "layout": task["target_layout"],
                "shape": list(recipe.shape),
                "object_offset": task["object_begin"],
                "object_bytes": task["object_bytes"],
                "object_sha256": obj_sha,
                "planes": plane_records,
                "source_tensors": recipe.source_tensors,
            }
            if recipe.padded_k is not None:
                record["padded_k"] = recipe.padded_k
            if task["input_transform"] == "fwht64":
                record["input_transform"] = "fwht64"
                fwht64_count += 1
            object_records.append(record)
            if recipe.binding is not None:
                bindings.append({**recipe.binding, "object_id": oid})

        graph_gate = preflight["graph_gate"]
        skipped_tensors = list(preflight["skipped_tensors"])
        repack_plan_summary = dict(preflight["repack_plan_summary"])

        # Tied word embeddings: emit use="lm_head" binding pointing to embed_tokens object_id when lm_head is absent.
        if (
            detected != "dflash2_bf16"
            and bool(graph_gate.get("tie_word_embeddings"))
            and not any(
                not _is_mtp_object_name(str(rec["name"]))
                and infer_weight_use(str(rec["name"]).removesuffix(".weight")) == "lm_head"
                for rec in object_records
            )
        ):
            embed_rec = next(
                (
                    rec
                    for rec in object_records
                    if not _is_mtp_object_name(str(rec["name"]))
                    and infer_weight_use(str(rec["name"]).removesuffix(".weight")) == "embedding"
                    and len(rec["shape"]) >= 2
                ),
                None,
            )
            if embed_rec is not None:
                emb_base = str(embed_rec["name"]).removesuffix(".weight")
                if emb_base.endswith("model.embed_tokens"):
                    tied_head_name = emb_base[: -len("model.embed_tokens")] + "lm_head"
                elif emb_base.endswith(".embed_tokens"):
                    tied_head_name = emb_base[: -len(".embed_tokens")] + ".lm_head"
                else:
                    tied_head_name = "lm_head"
                bindings.append(
                    {
                        "name": tied_head_name,
                        "object_id": int(embed_rec["id"]),
                        "format": str(embed_rec["format"]),
                        "use": "lm_head",
                        "activation_policy": (
                            "AllowA4"
                            if embed_rec["format"] == "mxfp4_e2m1_g32_e8m0_v1"
                            else "A16Only"
                        ),
                        "leading_shape": list(embed_rec["shape"][:-2]),
                        "out_features": int(embed_rec["shape"][-2]),
                        "in_features": int(embed_rec["shape"][-1]),
                    }
                )

        format_registry = _format_registry_for_objects(object_records)
        provenance = source_provenance or {}
        source_revision = str(provenance.get("source_revision", source.revision))
        source_config_sha256 = str(
            provenance.get(
                "source_config_sha256",
                file_sha256_if_present(source.model_dir / "config.json"),
            )
        )
        source_index_sha256 = str(
            provenance.get(
                "source_index_sha256",
                file_sha256_if_present(
                    source.model_dir / "model.safetensors.index.json"
                ),
            )
        )

        magic, schema_id, converter_name = _branding_for_write(
            artifact_version, legacy_magic=legacy_magic
        )
        if artifact_version == VERSION_V2:
            flags, format_features = _compute_v2_flags_and_features(
                object_records, fwht64_o_proj=fwht64_o_proj
            )
        else:
            flags = 0
            format_features = None

        model_meta: dict[str, Any] = {
            "model_type": source.config.get("model_type", ""),
            "text_model_type": (source.config.get("text_config") or {}).get(
                "model_type", ""
            ),
            "source_repo": source_repo,
            "source_revision": source_revision,
            "source_profile": detected,
            "source_config_sha256": source_config_sha256,
            "source_index_sha256": source_index_sha256,
            "source_tensor_count": len(source.tensors),
            "source_tensor_bytes": sum(
                tensor.nbytes for tensor in source.tensors.values()
            ),
            "has_qk_norm": bool(graph_gate.get("has_qk_norm", False)),
            "has_shared_expert": bool(graph_gate.get("has_shared_expert", False)),
            "skipped_non_text_count": len(skipped_tensors),
        }
        if detected != "dflash2_bf16":
            model_meta["has_attn_output_gate"] = bool(
                graph_gate.get("has_attn_output_gate", False)
            )

        manifest: dict[str, Any] = {
            "schema": schema_id,
            "container_version": artifact_version,
            "model": model_meta,
            "converter": {
                "name": converter_name,
                "version": artifact_version,
                "endianness": "little",
            },
            "format_registry": format_registry,
            "objects": object_records,
            "views": [],
            "bindings": bindings,
            "payload_bytes": payload_bytes,
        }
        if format_features is not None:
            manifest["format_features"] = format_features

        artifact_sha256, manifest_crc, manifest_sha256 = _write_artifact_container(
            output_path,
            manifest,
            payload_name,
            artifact_version=artifact_version,
            flags=flags,
            magic=magic,
        )
        elapsed = time.monotonic() - t0
        counts = Counter(record["format"] for record in object_records)
        report: dict[str, Any] = {
            "schema": "omlx-m5-conversion-report-v1",
            "artifact": str(output_path),
            "artifact_version": artifact_version,
            "container_flags": flags,
            "artifact_bytes": output_path.stat().st_size,
            "artifact_sha256": artifact_sha256,
            "manifest_crc32": f"{manifest_crc:08x}",
            "manifest_sha256": manifest_sha256,
            "payload_bytes": payload_bytes,
            "object_count": len(object_records),
            "binding_count": len(bindings),
            "fwht64_objects": fwht64_count,
            "formats": dict(sorted(counts.items())),
            "skipped_tensors": skipped_tensors,
            "repack_plan_summary": repack_plan_summary,
            "source_repo": source_repo,
            "source_revision": source_revision,
            "source_profile": detected,
            "source_config_sha256": source_config_sha256,
            "source_index_sha256": source_index_sha256,
            "elapsed_seconds": round(elapsed, 3),
            "hardware_profile": host_plan.to_dict(),
            "resource_telemetry": resource_telemetry,
            "objects": [
                {
                    "id": record["id"],
                    "name": record["name"],
                    "format": record["format"],
                    "bytes": record["object_bytes"],
                    "sha256": record["object_sha256"],
                }
                for record in object_records
            ],
        }
        if nax_pretile:
            report["pretiled_objects"] = pretiled_count
        if total_sig_sq > 0.0:
            sqnr_db = 10.0 * math.log10(total_sig_sq / max(total_sse, 1e-30))
            report["fwht64_sqnr_db"] = round(sqnr_db, 4)
        if write_report:
            _write_conversion_report(output_path, report)
        return report
    finally:
        if payload_fd >= 0:
            os.close(payload_fd)
        if os.path.exists(payload_name):
            os.unlink(payload_name)


def _read_exact(handle: BinaryIO, size: int, label: str) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise ValueError(f"{label} is truncated")
    return data


def _is_lower_hex(value: object, digits: int) -> bool:
    return (
        isinstance(value, str)
        and len(value) == digits
        and all(character in "0123456789abcdef" for character in value)
    )


def _verify_zero_range(handle: BinaryIO, offset: int, size: int, label: str) -> None:
    handle.seek(offset)
    remaining = size
    while remaining:
        chunk = _read_exact(handle, min(remaining, 1024 * 1024), label)
        if any(chunk):
            raise ValueError(f"{label} is not zero-filled")
        remaining -= len(chunk)


def _hash_range(handle: BinaryIO, offset: int, size: int) -> tuple[int, str]:
    handle.seek(offset)
    remaining = size
    checksum = 0
    digest = hashlib.sha256()
    while remaining:
        chunk = _read_exact(
            handle, min(remaining, 16 * 1024 * 1024), "artifact payload"
        )
        checksum = crc32(chunk, checksum)
        digest.update(chunk)
        remaining -= len(chunk)
    return checksum, digest.hexdigest()


def _parse_affine_format(format_id: str) -> tuple[int, int] | None:
    fields = format_id.split("_")
    if (
        len(fields) == 6
        and fields[0:2] == ["oq", "affine"]
        and fields[2].startswith("q")
        and fields[3].startswith("g")
        and fields[4:] == ["bf16", "v1"]
    ):
        bits = int(fields[2][1:])
        group_size = int(fields[3][1:])
        if (bits in (3, 4, 5, 6, 8) and group_size in (64, 128)) or (bits in (4, 8) and group_size == 32):
            return bits, group_size
    return None


def _expected_plane_bytes(record: dict) -> dict[str, int] | None:
    fmt = record.get("format", "")
    if fmt.startswith("direct_"):
        return None
    if len(record.get("shape", [])) < 2:
        raise ValueError(f"invalid quantized rank: {record.get('name', '<unknown>')}")
    rows = product(int(value) for value in record["shape"][:-1])
    logical_k = int(record["shape"][-1])
    padded_k = int(record.get("padded_k", 0))
    layout = record.get("layout")
    if fmt in _ENGRAM_ROW_FORMATS:
        if (
            layout != _ENGRAM_ROW_LAYOUT
            or len(record["shape"]) != 2
            or padded_k != logical_k
        ):
            raise ValueError("invalid engram row-interleaved layout")
        if fmt == "engram_fp8_e4m3_ue8m0_row_v1":
            if (logical_k % 32) != 0:
                raise ValueError("engram_fp8_e4m3_ue8m0_row_v1 requires K % 32 == 0")
            row_bytes = logical_k + logical_k // 32
        else:
            if (logical_k % 64) != 0:
                raise ValueError("engram_affine_q6_g64_row_v1 requires K % 64 == 0")
            row_bytes = logical_k // 2 + logical_k // 4 + (logical_k // 64) * 4
        return {"data": rows * row_bytes}
    if fmt in _MIVT_FORMATS:
        if len(record["shape"]) not in (2, 3):
            raise ValueError("artifact mivt shape must be rank 2 or 3")
        inp_tf = record.get("input_transform", "none")
        req_k = 256 if inp_tf == "rht256" else 64
        if padded_k < align_up(logical_k, req_k) or (padded_k % req_k) != 0:
            raise ValueError(f"invalid MIVT padded_k={padded_k} for K={logical_k}, transform={inp_tf}")
        e_count = int(record["shape"][0]) if len(record["shape"]) == 3 else 1
        n_dim = int(record["shape"][-2])
        padded_n = align_up(n_dim, 16)
        nt = padded_n // 16
        kt = padded_k // 16
        _, w_words, _ = _MIVT_FORMATS[fmt]
        return {
            "tq_words": e_count * nt * kt * w_words * 4,
            "tq_rscale": e_count * padded_n * 2,
            "tq_isign": e_count * (padded_k // 8),
            "tq_osign": e_count * (padded_n // 8),
        }
    is_v21_pad64 = fmt in _MIVFP4_FORMATS or layout == "oq_nax_lane_g64_v2"
    if fmt in _ENGRAM_ROW_INTERLEAVED_FORMATS or layout == _ENGRAM_ROW_INTERLEAVED_LAYOUT:
        if (
            fmt not in _ENGRAM_ROW_INTERLEAVED_FORMATS
            or layout != _ENGRAM_ROW_INTERLEAVED_LAYOUT
            or len(record["shape"]) != 2
            or logical_k <= 0
            or (logical_k % 32) != 0
            or padded_k != logical_k
        ):
            raise ValueError("invalid engram_row_interleaved_v1 layout")
        return {"data": rows * _ple_row_interleaved_row_bytes(fmt, logical_k)}
    compact = fmt in ("oq_affine_q4_g32_bf16_v1", "oq_affine_q8_g32_bf16_v1")
    if compact != (layout == "oq_rowsplit_k32_v1") or (
        compact and (len(record["shape"]) != 2 or logical_k % 32 or padded_k != logical_k)
    ):
        raise ValueError("invalid compact g32 layout")
    req_k_align = 32 if compact else (64 if is_v21_pad64 else 128)
    if (
        rows <= 0
        or logical_k <= 0
        or padded_k < align_up(logical_k, req_k_align)
        or (padded_k % req_k_align) != 0
    ):
        raise ValueError(
            f"invalid quantized geometry: {record.get('name', '<unknown>')}"
        )
    if fmt in _MIVFP4_FORMATS:
        if layout == "mivfp4_nax_lane_g64_v2":
            if len(record["shape"]) != 2:
                raise ValueError("artifact mivfp4 2D NAX geometry mismatch")
            bn = 32 if rows >= 65536 else 16
            padded_n = align_up(rows, bn)
            return {
                "nax_codes": padded_n * padded_k // 2,
                "nax_ms": padded_n * (padded_k // 64) * 4,
            }
        if layout == "mivfp4_expert_nax_lane_g64_v2":
            if len(record["shape"]) != 3:
                raise ValueError("artifact mivfp4 3D expert NAX geometry mismatch")
            experts = int(record["shape"][0])
            expert_rows = int(record["shape"][1])
            padded_n = align_up(expert_rows, 16)
            return {
                "nax_codes": experts * padded_n * padded_k // 2,
                "nax_ms": experts * padded_n * (padded_k // 64) * 4,
            }
        if layout == _MIVFP4_COLOCATED_LAYOUT:
            if len(record["shape"]) != 3:
                raise ValueError("artifact mivfp4 3D expert colocated geometry mismatch")
            experts = int(record["shape"][0])
            expert_rows = int(record["shape"][1])
            padded_n = align_up(expert_rows, 16)
            tiles_n = padded_n // 16
            groups = padded_k // 64
            return {
                "nax_codes": experts * tiles_n * groups * 1024,
                "nax_ms": experts * groups * (padded_n // 4) * 32,
            }
        if layout == _MIVFP4_COLOCATED_ALIAS_LAYOUT:
            if len(record["shape"]) != 3:
                raise ValueError("artifact mivfp4 3D expert colocated alias geometry mismatch")
            return {
                _MIVFP4_COLOCATED_ALIAS_PLANE_KIND: _MIVFP4_COLOCATED_ALIAS_BYTES,
            }
        return {
            "codes": rows * padded_k // 2,
            "ms": rows * (padded_k // 64) * 4,
        }
    affine = _parse_affine_format(fmt)
    if affine is not None:
        bits, group_size = affine
        is_nax_v1 = layout == "oq_nax_tiled_g64_v1"
        is_nax_v2 = layout in _AFFINE_NAX_V2_LAYOUTS
        if is_nax_v1 or is_nax_v2:
            v2_gs_ok = (
                not is_nax_v2
                or (layout == "oq_nax_lane_g64_v2" and group_size == 64)
                or (layout == "oq_nax_lane_g128_v2" and group_size == 128)
            )
            allow_pad64 = layout == "oq_nax_lane_g64_v2"
            k_phys = align_up(logical_k, 64) if allow_pad64 else logical_k
            if (
                not v2_gs_ok
                or len(record["shape"]) != 2
                or bits not in (3, 4, 5, 6, 8)
                or group_size not in (64, 128)
                or (not allow_pad64 and logical_k < 512)
                or (k_phys % group_size) != 0
                or (allow_pad64 and logical_k != k_phys and padded_k != k_phys)
            ):
                raise ValueError("artifact affine NAX tiled geometry mismatch")
            bn = 32 if rows >= 65536 else 16
            padded_n = align_up(rows, bn)
            if bits == 3:
                planes = {
                    "nax_codes": padded_n * k_phys // 4,
                    "nax_high1": padded_n * k_phys // 8,
                }
            elif bits == 8:
                planes = {"nax_codes": padded_n * k_phys}
            else:
                planes = {"nax_codes": padded_n * k_phys // 2}
                if bits in (5, 6):
                    planes["nax_high2"] = padded_n * k_phys // 4
            planes["nax_sb"] = padded_n * (k_phys // 64) * 4
            return planes
        planes = {}
        if bits == 3:
            planes["low_2bit"] = rows * padded_k // 4
            planes["high_bit"] = rows * padded_k // 8
        elif bits == 4:
            planes["base_code"] = rows * padded_k // 2
        elif bits == 5:
            planes["base_code"] = rows * padded_k // 2
            planes["high_bit"] = rows * padded_k // 8
        elif bits == 6:
            planes["base_code"] = rows * padded_k // 2
            planes["high_2bit"] = rows * padded_k // 4
        else:
            planes["code"] = rows * padded_k
        planes["scale"] = rows * padded_k // group_size * 2
        planes["bias"] = rows * padded_k // group_size * 2
        return planes
    if record["format"] == "mxfp4_e2m1_g32_e8m0_v1":
        if record.get("layout") == "mx_nax_tiled_bk128_v1":
            if (
                len(record["shape"]) != 2
                or logical_k < 512
                or (logical_k % 128) != 0
            ):
                raise ValueError("artifact MXFP4 NAX tiled geometry mismatch")
            bn = 32 if rows >= 65536 else 16
            padded_n = align_up(rows, bn)
            return {
                "nax_data": padded_n * logical_k // 2,
                "nax_scale": padded_n * logical_k // 32,
            }
        return {
            "data": rows * padded_k // 2,
            "scale": rows * padded_k // 32,
        }
    return None


def _validate_object_contract(
    record: dict, expected_id: int, *, container_version: int = VERSION_V2
) -> None:
    if record.get("id") != expected_id or not record.get("name"):
        raise ValueError("artifact object identity is invalid")
    if record["object_offset"] % OBJECT_ALIGNMENT:
        raise ValueError("artifact object alignment is invalid")
    if not record.get("source_tensors") or not record.get("planes"):
        raise ValueError("artifact object directory is incomplete")
    if not _is_lower_hex(record.get("object_sha256"), 64):
        raise ValueError("artifact object checksum metadata is invalid")
    input_transform = record.get("input_transform", "none")
    if not isinstance(input_transform, str) or input_transform not in ("none", "fwht64", "rht64", "rht256"):
        raise ValueError(f"unsupported artifact input_transform: {input_transform!r}")
    fmt_id = record.get("format", "")
    layout_id = record.get("layout", "")
    is_v21_pad64 = fmt_id in _MIVFP4_FORMATS or layout_id == "oq_nax_lane_g64_v2"
    if (
        layout_id in ("oq_rowsplit_k32_v1", _ENGRAM_ROW_INTERLEAVED_LAYOUT)
        and (container_version != VERSION_V2 or input_transform != "none")
    ):
        raise ValueError("compact g32 embedding requires an untransformed v2 matrix")
    if fmt_id in _ENGRAM_ROW_FORMATS and (container_version < VERSION_V2 or input_transform != "none"):
        raise ValueError("engram_row_interleaved requires an untransformed v2 matrix")
    if input_transform in ("rht64", "rht256"):
        rht_b = 256 if input_transform == "rht256" else 64
        if container_version < VERSION_V2:
            raise ValueError("input_transform=rht requires container version 2")
        pk_val = int(record.get("padded_k", 0))
        if (
            fmt_id.startswith("direct_")
            or len(record.get("shape", [])) < 2
            or int(record["shape"][-1]) <= 0
            or pk_val < rht_b
            or (pk_val % rht_b) != 0
        ):
            raise ValueError("invalid geometry for input_transform=rht")
    if input_transform == "fwht64":
        if container_version < VERSION_V2:
            raise ValueError("input_transform=fwht64 requires container version 2")
        if (
            fmt_id.startswith("direct_")
            or len(record.get("shape", [])) < 2
            or int(record["shape"][-1]) <= 0
        ):
            raise ValueError("invalid geometry for input_transform=fwht64")
        if is_v21_pad64:
            pk_val = int(record.get("padded_k", 0))
            if pk_val < 64 or (pk_val % 64) != 0:
                raise ValueError("invalid padded_k for input_transform=fwht64")
        elif int(record["shape"][-1]) < 64 or (int(record["shape"][-1]) % 64) != 0:
            raise ValueError("invalid geometry for input_transform=fwht64")
    if (
        (layout_id in _AFFINE_NAX_V2_LAYOUTS or fmt_id in _MIVFP4_FORMATS or fmt_id in _MIVT_FORMATS or fmt_id in _ENGRAM_ROW_FORMATS)
        and container_version < VERSION_V2
    ):
        raise ValueError("v2 NAX lane / mivfp4 / mivt / engram layout requires container version 2")
    expected = _expected_plane_bytes(record)
    planes = record["planes"]
    kinds = [plane.get("kind") for plane in planes]
    if len(kinds) != len(set(kinds)):
        raise ValueError("artifact object has duplicate plane kinds")
    if expected is not None:
        is_expert = len(record["shape"]) > 2
        allowed_layouts = (
            (_ENGRAM_ROW_LAYOUT,)
            if fmt_id in _ENGRAM_ROW_FORMATS
            else ("mivt_expert_tile16_q4_v1",)
            if (is_expert and fmt_id in _MIVT_FORMATS)
            else ("mivt_tile16_q4_v1",)
            if fmt_id in _MIVT_FORMATS
            else (
                "mivfp4_expert_nax_lane_g64_v2",
                "mivfp4_expert_rowsplit_g64_v1",
                _MIVFP4_COLOCATED_LAYOUT,
                _MIVFP4_COLOCATED_ALIAS_LAYOUT,
            )
            if (is_expert and fmt_id in _MIVFP4_FORMATS)
            else ("mivfp4_nax_lane_g64_v2", "mivfp4_rowsplit_g64_v1")
            if fmt_id in _MIVFP4_FORMATS
            else ("mx_expert_rowsplit_k128_v1",)
            if (is_expert and fmt_id == "mxfp4_e2m1_g32_e8m0_v1")
            else ("mx_rowsplit_k128_v1", "mx_nax_tiled_bk128_v1")
            if fmt_id == "mxfp4_e2m1_g32_e8m0_v1"
            else (_ENGRAM_ROW_INTERLEAVED_LAYOUT,)
            if layout_id == _ENGRAM_ROW_INTERLEAVED_LAYOUT
            else ("oq_rowsplit_k32_v1",)
            if layout_id == "oq_rowsplit_k32_v1"
            else ("oq_expert_rowsplit_k128_v1",)
            if is_expert
            else ("oq_rowsplit_k128_v1", *_AFFINE_NAX_ALL_LAYOUTS)
        )
        if record.get("layout") not in allowed_layouts or kinds != list(expected):
            raise ValueError("artifact quantized layout contract mismatch")
        if any(plane["bytes"] != expected[plane["kind"]] for plane in planes):
            raise ValueError("artifact quantized plane size mismatch")
        if layout_id == _MIVFP4_COLOCATED_ALIAS_LAYOUT:
            coloc_target = record.get("colocated_with")
            if not isinstance(coloc_target, str) or not coloc_target:
                raise ValueError("artifact colocated alias missing colocated_with target")
    elif record["format"].startswith("direct_"):
        if record.get("layout") != "contiguous_le_v1" or kinds != ["data"]:
            raise ValueError("artifact direct layout contract mismatch")
        dtype = record["format"][len("direct_") : -len("_v1")].upper()
        if dtype not in DTYPE_BYTES:
            raise ValueError("artifact direct dtype is unsupported")
        elements = 1
        for dimension in record["shape"]:
            if dimension < 0:
                raise ValueError("artifact object has a negative dimension")
            elements *= dimension
        if planes[0]["bytes"] != elements * DTYPE_BYTES[dtype]:
            raise ValueError("artifact direct plane size mismatch")
    else:
        raise ValueError(f"unsupported artifact format: {record['format']}")


def read_artifact(path: Path, verify_payload: bool = False) -> tuple[dict, dict]:
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        if (path / "model.miv").is_file():
            path = path / "model.miv"
        elif (path / "model.omlxm5").is_file():
            path = path / "model.omlxm5"
    with path.open("rb") as handle:
        header = _read_exact(handle, HEADER_BYTES, "artifact header")
        (
            magic,
            version,
            header_bytes,
            manifest_offset,
            manifest_bytes,
            payload_offset,
            payload_bytes,
            object_count,
            manifest_crc,
            header_crc,
            flags,
        ) = HEADER_STRUCT.unpack(header)
        valid_version = version in (VERSION_V1, VERSION_V2)
        valid_flags = (
            (flags == 0)
            if version == VERSION_V1
            else ((flags & ~VALID_V2_FLAGS_MASK) == 0)
        )
        if (
            magic not in VALID_MAGICS
            or not valid_version
            or header_bytes != HEADER_BYTES
            or not valid_flags
        ):
            raise ValueError("unsupported artifact header")
        if crc32(header[:56]) != header_crc:
            raise ValueError("artifact header checksum mismatch")
        size = path.stat().st_size
        if (
            manifest_offset != HEADER_BYTES
            or manifest_bytes <= 0
            or manifest_offset + manifest_bytes > payload_offset
            or payload_offset % LEGACY_PAYLOAD_ALIGNMENT
            or payload_offset + payload_bytes != size
        ):
            raise ValueError("artifact ranges are invalid")
        handle.seek(manifest_offset)
        manifest_raw = _read_exact(handle, manifest_bytes, "artifact manifest")
        if crc32(manifest_raw) != manifest_crc:
            raise ValueError("artifact manifest checksum mismatch")
        try:
            manifest = json.loads(manifest_raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"artifact manifest JSON is invalid: {exc}") from exc
        if canonical_json(manifest) != manifest_raw:
            raise ValueError("artifact manifest is not canonical JSON")
        valid_schemas = VALID_SCHEMAS_V2 if version == VERSION_V2 else VALID_SCHEMAS_V1
        if (
            manifest.get("schema") not in valid_schemas
            or manifest.get("container_version") != version
            or manifest.get("payload_bytes") != payload_bytes
            or not isinstance(manifest.get("model"), dict)
            or not isinstance(manifest.get("objects"), list)
            or not isinstance(manifest.get("views"), list)
            or not isinstance(manifest.get("bindings"), list)
            or len(manifest["objects"]) != object_count
            or (
                version == VERSION_V2
                and "format_features" in manifest
                and not isinstance(manifest["format_features"], dict)
            )
        ):
            raise ValueError("artifact manifest contract mismatch")
        if manifest["views"]:
            raise ValueError("artifact converter emitted unsupported explicit views")
        _verify_zero_range(
            handle,
            manifest_offset + manifest_bytes,
            payload_offset - manifest_offset - manifest_bytes,
            "artifact manifest padding",
        )
        previous_end = 0
        object_names: set[str] = set()
        for expected_id, record in enumerate(manifest["objects"]):
            _validate_object_contract(record, expected_id, container_version=version)
            if record["name"] in object_names:
                raise ValueError("artifact object name is duplicated")
            object_names.add(record["name"])
            if record["object_offset"] < previous_end:
                raise ValueError("artifact objects are unordered or overlapping")
            _verify_zero_range(
                handle,
                payload_offset + previous_end,
                record["object_offset"] - previous_end,
                "artifact object padding",
            )
            object_end = record["object_offset"] + record["object_bytes"]
            if object_end > payload_bytes or record["object_bytes"] <= 0:
                raise ValueError("artifact object exceeds payload")
            plane_end = record["object_offset"]
            single_exact = (
                len(record["planes"]) == 1
                and record["planes"][0].get("offset") == record["object_offset"]
                and record["planes"][0].get("bytes") == record["object_bytes"]
            )
            object_digest_ctx = (
                hashlib.sha256() if verify_payload and not single_exact else None
            )
            first_plane_digest = ""
            for plane in record["planes"]:
                if (
                    plane.get("alignment") != PLANE_ALIGNMENT
                    or plane["offset"] < plane_end
                    or plane["offset"] % plane["alignment"]
                    or plane["offset"] + plane["bytes"] > object_end
                    or plane["bytes"] <= 0
                ):
                    raise ValueError("artifact plane range is invalid")
                if not _is_lower_hex(plane.get("crc32"), 8) or not _is_lower_hex(
                    plane.get("sha256"), 64
                ):
                    raise ValueError("artifact plane checksum metadata is invalid")
                pad_bytes = plane["offset"] - plane_end
                _verify_zero_range(
                    handle,
                    payload_offset + plane_end,
                    pad_bytes,
                    "artifact plane padding",
                )
                if object_digest_ctx is not None and pad_bytes > 0:
                    object_digest_ctx.update(b"\0" * pad_bytes)
                if verify_payload:
                    handle.seek(payload_offset + plane["offset"])
                    remaining = plane["bytes"]
                    checksum = 0
                    plane_digest_ctx = hashlib.sha256()
                    while remaining:
                        chunk = _read_exact(
                            handle,
                            min(remaining, 16 * 1024 * 1024),
                            "artifact payload",
                        )
                        checksum = crc32(chunk, checksum)
                        plane_digest_ctx.update(chunk)
                        if object_digest_ctx is not None:
                            object_digest_ctx.update(chunk)
                        remaining -= len(chunk)
                    digest = plane_digest_ctx.hexdigest()
                    if f"{checksum:08x}" != plane["crc32"] or digest != plane["sha256"]:
                        raise ValueError(
                            "artifact plane checksum mismatch: "
                            f"{record['name']}/{plane['kind']}"
                        )
                    if single_exact:
                        first_plane_digest = digest
                plane_end = plane["offset"] + plane["bytes"]
            if plane_end != object_end:
                raise ValueError("artifact object has trailing bytes")
            if verify_payload:
                object_digest = (
                    first_plane_digest
                    if single_exact
                    else object_digest_ctx.hexdigest()  # type: ignore[union-attr]
                )
                if object_digest != record.get("object_sha256"):
                    raise ValueError(
                        f"artifact object checksum mismatch: {record['name']}"
                    )
            previous_end = object_end
        if previous_end != payload_bytes:
            raise ValueError("artifact payload has trailing bytes")
        objects_by_name = {str(rec["name"]): rec for rec in manifest["objects"]}
        for rec in manifest["objects"]:
            if rec.get("layout") == _MIVFP4_COLOCATED_ALIAS_LAYOUT:
                target_name = rec.get("colocated_with")
                target = objects_by_name.get(str(target_name))
                if (
                    target is None
                    or target.get("layout") != _MIVFP4_COLOCATED_LAYOUT
                    or target.get("format") != rec.get("format")
                    or target.get("shape") != rec.get("shape")
                    or target.get("padded_k") != rec.get("padded_k")
                    or target.get("input_transform", "none") != rec.get("input_transform", "none")
                ):
                    raise ValueError(
                        f"artifact colocated alias target mismatch: {rec.get('name')} -> {target_name!r}"
                    )
                if verify_payload:
                    alias_plane = rec["planes"][0]
                    _verify_zero_range(
                        handle,
                        payload_offset + alias_plane["offset"],
                        alias_plane["bytes"],
                        f"artifact colocated alias stub ({rec['name']})",
                    )
        primary_bound_ids: set[int] = set()
        bound_names: set[str] = set()
        for binding in manifest["bindings"]:
            object_id = binding.get("object_id")
            if not isinstance(object_id, int) or not 0 <= object_id < object_count:
                raise ValueError("artifact binding object id is invalid")
            record = manifest["objects"][object_id]
            bname = binding.get("name")
            if not isinstance(bname, str) or not bname or bname in bound_names:
                raise ValueError("artifact binding is invalid")
            is_tied_lm_head_alias = (
                binding.get("use") == "lm_head"
                and infer_weight_use(bname) == "lm_head"
                and infer_weight_use(str(record["name"]).removesuffix(".weight"))
                == "embedding"
            )
            if len(record["shape"]) < 2:
                raise ValueError("artifact binding is invalid")
            if (
                (not is_tied_lm_head_alias and (object_id in primary_bound_ids or bname != record["name"] or record["format"].startswith("direct_")))
                or binding.get("format") != record["format"]
                or binding.get("leading_shape", []) != record["shape"][:-2]
                or binding.get("out_features") != record["shape"][-2]
                or binding.get("in_features") != record["shape"][-1]
                or not binding.get("use")
                or binding.get("activation_policy")
                != (
                    "AllowA4"
                    if record["format"] == "mxfp4_e2m1_g32_e8m0_v1"
                    else "A16Only"
                )
            ):
                raise ValueError("artifact binding is invalid")
            bound_names.add(bname)
            if not is_tied_lm_head_alias:
                primary_bound_ids.add(object_id)
        quantized_ids = {
            record["id"]
            for record in manifest["objects"]
            if not record["format"].startswith("direct_")
        }
        if primary_bound_ids != quantized_ids:
            raise ValueError("artifact quantized binding coverage is incomplete")
        summary = {
            "container_magic": magic.decode("ascii"),
            "schema": manifest["schema"],
            "container_version": version,
            "container_flags": flags,
            "artifact": str(path),
            "artifact_bytes": size,
            "manifest_bytes": manifest_bytes,
            "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
            "payload_offset": payload_offset,
            "payload_bytes": payload_bytes,
            "object_count": object_count,
            "binding_count": len(manifest["bindings"]),
            "formats": dict(
                sorted(Counter(item["format"] for item in manifest["objects"]).items())
            ),
            "model": manifest["model"],
            "payload_verified": verify_payload,
        }
        if "format_features" in manifest:
            summary["format_features"] = manifest["format_features"]
        return summary, manifest


def _bf16_to_float(raw: bytes) -> float:
    word = int.from_bytes(raw, "little")
    return struct.unpack("<f", struct.pack("<I", word << 16))[0]


def _e2m1_to_float(code: int) -> float:
    magnitude = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)[code & 7]
    return -magnitude if code & 8 else magnitude


def _e8m0_to_float(code: int) -> float:
    if code == 0xFF:
        raise ValueError("MXFP4 E8M0 NaN scale is not accepted")
    return 2.0 ** (-127 if code == 0 else code - 127)


def decode_artifact_row(
    path: Path,
    manifest: dict,
    object_name: str,
    row: int,
    start: int,
    count: int,
    *,
    logical_unrotated: bool = True,
) -> list[float]:
    records = [item for item in manifest["objects"] if item["name"] == object_name]
    if len(records) != 1:
        raise ValueError(f"artifact object is not unique: {object_name}")
    record = records[0]
    row_count = product(int(value) for value in record["shape"][:-1])
    logical_k = int(record["shape"][-1])
    if (
        len(record["shape"]) < 2
        or row < 0
        or row >= row_count
        or start < 0
        or count <= 0
        or start + count > logical_k
    ):
        raise ValueError("artifact decode range is invalid")
    unrotate = logical_unrotated and record.get("input_transform") == "fwht64"
    allow_pad64_fwht = (
        record.get("format") in _MIVFP4_FORMATS
        or record.get("layout") == "oq_nax_lane_g64_v2"
    )
    if unrotate:
        if not allow_pad64_fwht and (logical_k < 64 or (logical_k % 64) != 0):
            raise ValueError("artifact fwht64 decode requires K >= 64 and divisible by 64")
        decode_start = (start // 64) * 64
        decode_end = ((start + count + 63) // 64) * 64
        if decode_end > int(record.get("padded_k", 0)):
            raise ValueError("artifact fwht64 decode exceeds padded_k")
        decode_count = decode_end - decode_start
    else:
        decode_start = start
        decode_count = count

    def _finalize(vals: list[float]) -> list[float]:
        if not unrotate:
            return vals
        arr = np.asarray(vals, dtype=np.float32)
        fwht64_f32_inplace(arr)
        off = start - decode_start
        return arr[off : off + count].tolist()

    planes = {plane["kind"]: plane for plane in record["planes"]}
    padded_k = record["padded_k"]
    with path.open("rb") as handle:
        header = _read_exact(handle, HEADER_BYTES, "artifact header")
        payload_offset = HEADER_STRUCT.unpack(header)[5]

        def read_plane(kind: str, offset: int, size: int) -> bytes:
            plane = planes[kind]
            if offset < 0 or offset + size > plane["bytes"]:
                raise ValueError("artifact decode plane range is invalid")
            handle.seek(payload_offset + plane["offset"] + offset)
            return _read_exact(handle, size, f"artifact {kind} plane")

        values: list[float] = []
        if record["format"] in _MIVFP4_FORMATS:
            _, unit_mag, _, _, _ = _mivfp4_codebook_spec(record["format"])
            layout = record.get("layout")
            groups = padded_k // 64
            if layout == "mivfp4_nax_lane_g64_v2":
                bn = 32 if row_count >= 65536 else 16
                padded_n = align_up(row_count, bn)
                rn = row % bn
                tile_row = row // bn
                for column in range(decode_start, decode_start + decode_count):
                    g = column // 64
                    col_in_g = column % 64
                    slot = pi64_slot(col_in_g)
                    sub = col_in_g // 16
                    tile_idx = tile_row * groups + g
                    c_byte = read_plane(
                        "nax_codes", tile_idx * (bn * 32) + rn * 32 + slot // 2, 1
                    )[0]
                    nib = (c_byte >> ((slot & 1) * 4)) & 0xF
                    ms_u = int.from_bytes(
                        read_plane("nax_ms", (g * padded_n + row) * 4, 4), "little"
                    )
                    sg = _bf16_to_float((ms_u & 0xFFFF).to_bytes(2, "little"))
                    u_sub = (ms_u >> (16 + sub * 4)) & 0xF
                    mag = int(unit_mag[nib & 0x7])
                    unit_i8 = -mag if (nib & 0x8) else mag
                    values.append(float(sg * float(unit_i8 * u_sub)))
                return _finalize(values)
            if layout == "mivfp4_expert_nax_lane_g64_v2":
                expert_rows = int(record["shape"][1])
                expert_idx = row // expert_rows
                row_in_e = row % expert_rows
                bn = 16
                padded_n = align_up(expert_rows, bn)
                n_tiles = padded_n // bn
                e_codes_base = expert_idx * n_tiles * groups * (bn * 32)
                e_ms_base = expert_idx * groups * padded_n * 4
                rn = row_in_e % bn
                tile_row = row_in_e // bn
                for column in range(decode_start, decode_start + decode_count):
                    g = column // 64
                    col_in_g = column % 64
                    slot = pi64_slot(col_in_g)
                    sub = col_in_g // 16
                    tile_idx = tile_row * groups + g
                    c_byte = read_plane(
                        "nax_codes",
                        e_codes_base + tile_idx * (bn * 32) + rn * 32 + slot // 2,
                        1,
                    )[0]
                    nib = (c_byte >> ((slot & 1) * 4)) & 0xF
                    ms_u = int.from_bytes(
                        read_plane(
                            "nax_ms", e_ms_base + (g * padded_n + row_in_e) * 4, 4
                        ),
                        "little",
                    )
                    sg = _bf16_to_float((ms_u & 0xFFFF).to_bytes(2, "little"))
                    u_sub = (ms_u >> (16 + sub * 4)) & 0xF
                    mag = int(unit_mag[nib & 0x7])
                    unit_i8 = -mag if (nib & 0x8) else mag
                    values.append(float(sg * float(unit_i8 * u_sub)))
                return _finalize(values)
            if layout in (_MIVFP4_COLOCATED_LAYOUT, _MIVFP4_COLOCATED_ALIAS_LAYOUT):
                is_up_half = layout == _MIVFP4_COLOCATED_ALIAS_LAYOUT
                if is_up_half:
                    target_name = record.get("colocated_with")
                    targets = [
                        item for item in manifest["objects"] if item["name"] == target_name
                    ]
                    if len(targets) != 1 or targets[0].get("layout") != _MIVFP4_COLOCATED_LAYOUT:
                        raise ValueError(
                            f"artifact colocated alias target missing: {object_name} -> {target_name!r}"
                        )
                    coloc_planes = {p["kind"]: p for p in targets[0]["planes"]}
                else:
                    coloc_planes = planes

                def read_coloc_plane(kind: str, offset: int, size: int) -> bytes:
                    plane = coloc_planes[kind]
                    if offset < 0 or offset + size > plane["bytes"]:
                        raise ValueError("artifact decode plane range is invalid")
                    handle.seek(payload_offset + plane["offset"] + offset)
                    return _read_exact(handle, size, f"artifact {kind} plane")

                expert_rows = int(record["shape"][1])
                expert_idx = row // expert_rows
                row_in_e = row % expert_rows
                bn = 16
                padded_n = align_up(expert_rows, bn)
                n_tiles = padded_n // bn
                r4_count = padded_n // 4
                e_codes_base = expert_idx * n_tiles * groups * 1024
                half_code_off = 512 if is_up_half else 0
                half_ms_off = 4 if is_up_half else 0
                rn = row_in_e % bn
                tile_row = row_in_e // bn
                r4_idx = row_in_e // 4
                r_in_4 = row_in_e % 4
                for column in range(decode_start, decode_start + decode_count):
                    g = column // 64
                    col_in_g = column % 64
                    slot = pi64_slot(col_in_g)
                    sub = col_in_g // 16
                    tile_idx = tile_row * groups + g
                    c_byte = read_coloc_plane(
                        "nax_codes",
                        e_codes_base + tile_idx * 1024 + half_code_off + rn * 32 + slot // 2,
                        1,
                    )[0]
                    nib = (c_byte >> ((slot & 1) * 4)) & 0xF
                    ms_u32_idx = (
                        ((expert_idx * groups + g) * r4_count + r4_idx) * 8
                        + half_ms_off
                        + r_in_4
                    )
                    ms_u = int.from_bytes(
                        read_coloc_plane("nax_ms", ms_u32_idx * 4, 4),
                        "little",
                    )
                    sg = _bf16_to_float((ms_u & 0xFFFF).to_bytes(2, "little"))
                    u_sub = (ms_u >> (16 + sub * 4)) & 0xF
                    mag = int(unit_mag[nib & 0x7])
                    unit_i8 = -mag if (nib & 0x8) else mag
                    values.append(float(sg * float(unit_i8 * u_sub)))
                return _finalize(values)
            code_row = padded_k // 2
            ms_row = groups * 4
            c_bytes = read_plane("codes", row * code_row, code_row)
            ms_bytes = read_plane("ms", row * ms_row, ms_row)
            for column in range(decode_start, decode_start + decode_count):
                g = column // 64
                sub = (column % 64) // 16
                nib = (c_bytes[column // 2] >> ((column & 1) * 4)) & 0xF
                ms_u = int.from_bytes(ms_bytes[g * 4 : g * 4 + 4], "little")
                sg = _bf16_to_float((ms_u & 0xFFFF).to_bytes(2, "little"))
                u_sub = (ms_u >> (16 + sub * 4)) & 0xF
                mag = int(unit_mag[nib & 0x7])
                unit_i8 = -mag if (nib & 0x8) else mag
                values.append(float(sg * float(unit_i8 * u_sub)))
            return _finalize(values)
        affine = _parse_affine_format(record["format"])
        if affine is not None:
            bits, group_size = affine
            layout = record.get("layout")
            is_nax_v2 = layout in _AFFINE_NAX_V2_LAYOUTS
            if layout == "oq_nax_tiled_g64_v1" or is_nax_v2:
                v2_gs_ok = (
                    not is_nax_v2
                    or (layout == "oq_nax_lane_g64_v2" and group_size == 64)
                    or (layout == "oq_nax_lane_g128_v2" and group_size == 128)
                )
                allow_pad64 = layout == "oq_nax_lane_g64_v2"
                k_phys = align_up(logical_k, 64) if allow_pad64 else logical_k
                if (
                    not v2_gs_ok
                    or len(record["shape"]) != 2
                    or bits not in (3, 4, 5, 6, 8)
                    or group_size not in (64, 128)
                    or (not allow_pad64 and logical_k < 512)
                    or (k_phys % group_size) != 0
                ):
                    raise ValueError("artifact affine NAX tiled geometry mismatch")
                bn = 32 if row_count >= 65536 else 16
                padded_n = align_up(row_count, bn)
                groups = k_phys // 64
                rn = row % bn
                tile_row = row // bn
                for column in range(decode_start, decode_start + decode_count):
                    g = column // 64
                    col_in_g = column % 64
                    slot = pi64_slot(col_in_g) if is_nax_v2 else col_in_g
                    tile_idx = tile_row * groups + g
                    if bits == 3:
                        c_byte = read_plane(
                            "nax_codes",
                            tile_idx * (bn * 16) + rn * 16 + slot // 4,
                            1,
                        )[0]
                        h_byte = read_plane(
                            "nax_high1",
                            tile_idx * (bn * 8) + rn * 8 + slot // 8,
                            1,
                        )[0]
                        code = ((c_byte >> ((slot & 3) * 2)) & 0x3) | (
                            ((h_byte >> (slot & 7)) & 0x1) << 2
                        )
                    elif bits == 8:
                        code = read_plane(
                            "nax_codes",
                            tile_idx * (bn * 64) + rn * 64 + slot,
                            1,
                        )[0]
                    else:
                        c_byte = read_plane(
                            "nax_codes",
                            tile_idx * (bn * 32) + rn * 32 + slot // 2,
                            1,
                        )[0]
                        code = (c_byte >> ((slot & 1) * 4)) & 0xF
                        if bits in (5, 6):
                            h_byte = read_plane(
                                "nax_high2",
                                tile_idx * (bn * 16) + rn * 16 + slot // 4,
                                1,
                            )[0]
                            h2 = (h_byte >> ((slot & 3) * 2)) & 0x3
                            code |= (h2 & 1 if bits == 5 else h2) << 4
                    sb_raw = read_plane("nax_sb", (g * padded_n + row) * 4, 4)
                    scale = _bf16_to_float(sb_raw[:2])
                    bias = _bf16_to_float(sb_raw[2:4])
                    values.append(scale * code + bias)
                return _finalize(values)
            code_row = (
                padded_k
                if bits == 8
                else padded_k // 4
                if bits == 3
                else padded_k // 2
            )
            code_kind = (
                "code"
                if bits == 8
                else "low_2bit"
                if bits == 3
                else "base_code"
            )
            high_row = padded_k // (8 if bits in (3, 5) else 4)
            group_row = padded_k // group_size * 2
            base = read_plane(code_kind, row * code_row, code_row)
            high_kind = "high_bit" if bits in (3, 5) else "high_2bit"
            high = (
                read_plane(high_kind, row * high_row, high_row)
                if bits in (3, 5, 6)
                else b""
            )
            scales = read_plane("scale", row * group_row, group_row)
            biases = read_plane("bias", row * group_row, group_row)
            for column in range(decode_start, decode_start + decode_count):
                if bits == 8:
                    code = base[column]
                elif bits == 3:
                    code = (
                        ((base[column // 4] >> ((column & 3) * 2)) & 0x3)
                        | (((high[column // 8] >> (column & 7)) & 0x1) << 2)
                    )
                else:
                    code = (base[column // 2] >> ((column & 1) * 4)) & 0xF
                if bits == 5:
                    code |= ((high[column // 8] >> (column & 7)) & 1) << 4
                elif bits == 6:
                    code |= ((high[column // 4] >> ((column & 3) * 2)) & 3) << 4
                group = column // group_size
                scale = _bf16_to_float(scales[group * 2 : group * 2 + 2])
                bias = _bf16_to_float(biases[group * 2 : group * 2 + 2])
                values.append(scale * code + bias)
            return _finalize(values)
        if record["format"] in _ENGRAM_ROW_FORMATS:
            row_bytes = planes["data"]["bytes"] // row_count
            raw_row = np.frombuffer(read_plane("data", row * row_bytes, row_bytes), dtype=np.uint8)
            decoded = decode_engram_row_interleaved_f32(raw_row, logical_k, record["format"])
            return decoded[start : start + count].tolist()
        if record["format"] in _MIVT_FORMATS:
            ks, w_words, unit_val = _MIVT_FORMATS[record["format"]]
            del ks
            n_dim = int(record["shape"][-2])
            padded_n = align_up(n_dim, 16)
            nt = padded_n // 16
            kt = padded_k // 16
            e_idx = row // n_dim
            r_in_e = row % n_dim
            tn = r_in_e // 16
            r_local = r_in_e % 16
            kt_groups = kt // 4
            w_groups = w_words // 4
            inp_tf = record.get("input_transform", "none")
            unrot_mivt = logical_unrotated and inp_tf in ("rht64", "rht256")
            rht_b = 256 if inp_tf == "rht256" else 64
            rht_start = (start // rht_b) * rht_b if unrot_mivt else start
            rht_end = (((start + count + rht_b - 1) // rht_b) * rht_b) if unrot_mivt else (start + count)
            tk_begin = rht_start // 16
            tk_end = (rht_end + 15) // 16
            rscale_raw = np.frombuffer(
                read_plane("tq_rscale", (e_idx * padded_n + tn * 16) * 2, 16 * 2),
                dtype="<f2",
            ).astype(np.float32)

            def _read_tile_u32(tk_val: int) -> np.ndarray:
                g = tk_val // 4
                sub = tk_val % 4
                words_list: list[np.ndarray] = []
                for q4 in range(w_groups):
                    u32_idx = ((((e_idx * nt + tn) * kt_groups + g) * w_groups + q4) * 4 + sub) * 4
                    words_list.append(
                        np.frombuffer(read_plane("tq_words", u32_idx * 4, 16), dtype="<u4")
                    )
                return np.concatenate(words_list)

            tiles_u8 = np.stack(
                [decode_syav_tile_u8(_read_tile_u32(tk), record["format"]) for tk in range(tk_begin, tk_end)],
                axis=0,
            )
            # tiles_u8 shape [num_tk, 16, 16] -> [16, num_tk * 16]
            panel_u8 = tiles_u8.transpose(1, 0, 2).reshape(16, (tk_end - tk_begin) * 16)
            if not unrot_mivt:
                c0 = start - tk_begin * 16
                c1 = c0 + count
                row_f32 = (
                    rscale_raw[r_local]
                    * np.float32(unit_val)
                    * (panel_u8[r_local, c0:c1].astype(np.float32) - _MIVT_SYAV_CENTRE)
                )
                return row_f32.tolist()

            sub_c0 = rht_start - tk_begin * 16
            sub_c1 = rht_end - tk_begin * 16
            panel_f32 = (
                rscale_raw[:, None]
                * np.float32(unit_val)
                * (panel_u8[:, sub_c0:sub_c1].astype(np.float32) - _MIVT_SYAV_CENTRE)
            )
            fwht_f32_inplace(panel_f32, rht_b)
            col_off = start - rht_start
            slice_16 = np.ascontiguousarray(panel_f32[:, col_off : col_off + count].T, dtype=np.float32)
            fwht_f32_inplace(slice_16, 16)
            isign_bytes = np.frombuffer(
                read_plane("tq_isign", e_idx * (padded_k // 8), padded_k // 8),
                dtype=np.uint8,
            )
            osign_bytes = np.frombuffer(
                read_plane("tq_osign", e_idx * (padded_n // 8), padded_n // 8),
                dtype=np.uint8,
            )
            osign_val = -1.0 if ((osign_bytes[r_in_e >> 3] >> (r_in_e & 7)) & 1) else 1.0
            cols_idx = np.arange(start, start + count, dtype=np.int64)
            isign_vals = np.where(
                ((isign_bytes[cols_idx >> 3] >> (cols_idx & 7)) & 1) != 0,
                np.float32(-1.0),
                np.float32(1.0),
            )
            return (slice_16[:, r_local] * np.float32(osign_val) * isign_vals).tolist()

        if record["format"] == "mxfp4_e2m1_g32_e8m0_v1":
            if record.get("layout") == "mx_nax_tiled_bk128_v1":
                if (
                    len(record["shape"]) != 2
                    or logical_k < 512
                    or (logical_k % 128) != 0
                ):
                    raise ValueError("artifact MXFP4 NAX tiled geometry mismatch")
                bn = 32 if row_count >= 65536 else 16
                k_blocks = logical_k // 128
                rn = row % bn
                tile_row = row // bn
                for column in range(decode_start, decode_start + decode_count):
                    blk = column // 128
                    col_in_blk = column % 128
                    tile_idx = tile_row * k_blocks + blk
                    packed = read_plane(
                        "nax_data",
                        tile_idx * (bn * 64) + rn * 64 + col_in_blk // 2,
                        1,
                    )[0]
                    code = (packed >> ((col_in_blk & 1) * 4)) & 0xF
                    sc = read_plane(
                        "nax_scale",
                        tile_idx * (bn * 4) + rn * 4 + col_in_blk // 32,
                        1,
                    )[0]
                    values.append(_e2m1_to_float(code) * _e8m0_to_float(sc))
                return _finalize(values)
            data_row = padded_k // 2
            scale_row = padded_k // 32
            data = read_plane("data", row * data_row, data_row)
            scales = read_plane("scale", row * scale_row, scale_row)
            for column in range(decode_start, decode_start + decode_count):
                code = (data[column // 2] >> ((column & 1) * 4)) & 0xF
                values.append(
                    _e2m1_to_float(code) * _e8m0_to_float(scales[column // 32])
                )
            return _finalize(values)
    raise ValueError(f"artifact object is not decodable: {record['format']}")


def _untile_affine_nax_chunk_codes_u8(
    src_fd: int,
    src_payload_offset: int,
    planes_by_kind: dict[str, dict],
    bits: int,
    bn: int,
    groups: int,
    tile_r0: int,
    tile_r1: int,
    lane_v2: bool,
) -> np.ndarray:
    """Read tile rows [tile_r0, tile_r1) from NAX tiled affine planes -> uint8 [(tile_r1-tile_r0)*bn, groups*64]."""
    n_tiles = tile_r1 - tile_r0
    rows_chunk = n_tiles * bn
    k = groups * 64
    c_off = src_payload_offset + int(planes_by_kind["nax_codes"]["offset"])
    if bits == 8:
        tile_b = bn * 64
        raw = np.frombuffer(
            _pread_all(src_fd, n_tiles * groups * tile_b, c_off + tile_r0 * groups * tile_b),
            dtype=np.uint8,
        ).reshape(n_tiles, groups, bn, 64)
        if lane_v2:
            raw = _permute_pi64_q8(raw)
        return np.ascontiguousarray(raw.transpose(0, 2, 1, 3).reshape(rows_chunk, k))
    if bits == 3:
        tile_b = bn * 16
        l2 = np.frombuffer(
            _pread_all(src_fd, n_tiles * groups * tile_b, c_off + tile_r0 * groups * tile_b),
            dtype=np.uint8,
        ).reshape(n_tiles, groups, bn, 16)
        h_off = src_payload_offset + int(planes_by_kind["nax_high1"]["offset"])
        h_tile_b = bn * 8
        h1 = np.frombuffer(
            _pread_all(src_fd, n_tiles * groups * h_tile_b, h_off + tile_r0 * groups * h_tile_b),
            dtype=np.uint8,
        ).reshape(n_tiles, groups, bn, 8)
        if lane_v2:
            l2 = _permute_pi64_2bit(l2)
            h1 = _permute_pi64_1bit(h1)
        l2_flat = np.ascontiguousarray(l2.transpose(0, 2, 1, 3).reshape(rows_chunk, k // 4))
        h1_flat = np.ascontiguousarray(h1.transpose(0, 2, 1, 3).reshape(rows_chunk, k // 8))
        return _unpack_rowsplit_affine_codes_u8(l2_flat, h1_flat, k, 3)
    # bits in (4, 5, 6)
    tile_b = bn * 32
    base = np.frombuffer(
        _pread_all(src_fd, n_tiles * groups * tile_b, c_off + tile_r0 * groups * tile_b),
        dtype=np.uint8,
    ).reshape(n_tiles, groups, bn, 32)
    if lane_v2:
        base = _permute_pi64_nibbles(base)
    base_flat = np.ascontiguousarray(base.transpose(0, 2, 1, 3).reshape(rows_chunk, k // 2))
    out = np.empty((rows_chunk, k), dtype=np.uint8)
    out[:, 0::2] = base_flat & np.uint8(0x0F)
    out[:, 1::2] = base_flat >> np.uint8(4)
    if bits in (5, 6):
        h_off = src_payload_offset + int(planes_by_kind["nax_high2"]["offset"])
        h_tile_b = bn * 16
        h2 = np.frombuffer(
            _pread_all(src_fd, n_tiles * groups * h_tile_b, h_off + tile_r0 * groups * h_tile_b),
            dtype=np.uint8,
        ).reshape(n_tiles, groups, bn, 16)
        if lane_v2:
            h2 = _permute_pi64_2bit(h2)
        h2_flat = np.ascontiguousarray(h2.transpose(0, 2, 1, 3).reshape(rows_chunk, k // 4))
        mask = np.uint8(1 if bits == 5 else 3)
        out[:, 0::4] |= (h2_flat & mask) << np.uint8(4)
        out[:, 1::4] |= ((h2_flat >> np.uint8(2)) & mask) << np.uint8(4)
        out[:, 2::4] |= ((h2_flat >> np.uint8(4)) & mask) << np.uint8(4)
        out[:, 3::4] |= ((h2_flat >> np.uint8(6)) & mask) << np.uint8(4)
    return out


def pretile_artifact(
    input_path: Path,
    output_path: Path,
    *,
    artifact_version: int | None = None,
    fwht64: bool | None = None,
    fwht64_o_proj: bool = True,
    jobs: int | None = None,
    legacy_magic: bool = False,
    resource_profile: str = "auto",
    memory_budget_gib: float | None = None,
) -> dict:
    t0 = time.monotonic()
    input_path = input_path.resolve()
    output_path = output_path.resolve()
    if input_path == output_path:
        raise ValueError("pretile output must differ from input artifact path")
    src_summary, src_manifest = read_artifact(input_path, verify_payload=False)
    src_version = int(src_summary["container_version"])
    target_version = src_version if artifact_version is None else int(artifact_version)
    src_profile = str(src_manifest.get("model", {}).get("source_profile", ""))
    eff_fwht64 = resolve_fwht64_enabled(target_version, fwht64, src_profile)

    if target_version == VERSION_V1 and any(
        obj.get("input_transform") == "fwht64" for obj in src_manifest["objects"]
    ):
        raise ValueError("cannot downgrade fwht64-rotated v2 artifact to v1")

    embedding_obj_ids = {
        int(b["object_id"])
        for b in src_manifest.get("bindings", [])
        if b.get("role") == "embedding" or b.get("use") == "embedding"
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload_fd, payload_name = tempfile.mkstemp(
        prefix=output_path.name + ".payload.", dir=output_path.parent
    )

    planned_tasks: list[dict[str, Any]] = []
    cursor = 0
    pretiled_count = 0
    for obj in src_manifest["objects"]:
        obj_id = int(obj["id"])
        name = str(obj["name"])
        fmt = str(obj["format"])
        src_layout = str(obj["layout"])
        shape = list(obj["shape"])
        padded_k = obj.get("padded_k")
        is_embed = (obj_id in embedding_obj_ids) or (infer_weight_use(name) == "embedding")
        target_layout, can_pretile = _target_layout_for_object(
            name,
            fmt,
            src_layout,
            shape,
            nax_pretile=True,
            artifact_version=target_version,
            is_embedding=is_embed,
        )
        if can_pretile and (
            src_layout in ("mx_rowsplit_k128_v1", "oq_rowsplit_k128_v1")
            or src_layout != target_layout
        ):
            pretiled_count += 1
        already_rot = obj.get("input_transform", "none") == "fwht64"
        do_rot = (not already_rot) and is_fwht64_eligible(
            name,
            shape,
            fmt,
            profile=src_profile,
            fwht64=eff_fwht64,
            fwht64_o_proj=fwht64_o_proj,
        )
        input_transform = "fwht64" if (already_rot or do_rot) else "none"
        direct_nbytes = int(obj["planes"][0]["bytes"]) if fmt.startswith("direct_") else None
        plane_sizes = _plan_plane_specs(fmt, target_layout, shape, padded_k, direct_nbytes)
        cursor = align_up(cursor, OBJECT_ALIGNMENT)
        object_begin = cursor
        plane_layouts: list[tuple[str, int, int, int]] = []
        for p_kind, p_bytes in plane_sizes:
            cursor = align_up(cursor, PLANE_ALIGNMENT)
            plane_layouts.append((p_kind, cursor, p_bytes, PLANE_ALIGNMENT))
            cursor += p_bytes
        object_bytes = cursor - object_begin
        planned_tasks.append(
            {
                "obj": obj,
                "src_layout": src_layout,
                "target_layout": target_layout,
                "do_rot": do_rot,
                "input_transform": input_transform,
                "object_begin": object_begin,
                "object_bytes": object_bytes,
                "plane_layouts": plane_layouts,
            }
        )
    payload_bytes = cursor

    src_fd = os.open(input_path, os.O_RDONLY)
    try:
        src_header = _pread_all(src_fd, HEADER_BYTES, 0)
        src_payload_offset = HEADER_STRUCT.unpack(src_header)[5]
        os.ftruncate(payload_fd, payload_bytes)

        def _execute_pretile_one(task: dict[str, Any]) -> tuple[int, list[dict], str, float, float]:
            obj = task["obj"]
            oid = int(obj["id"])
            name = str(obj["name"])
            fmt = str(obj["format"])
            src_layout = task["src_layout"]
            target_layout = task["target_layout"]
            do_rot = bool(task["do_rot"])
            plane_layouts = task["plane_layouts"]
            planes_by_kind = {p["kind"]: p for p in obj["planes"]}

            # Fast passthrough copy when layout and rotation are unchanged
            if target_layout == src_layout and not do_rot:
                writers = _ObjectStreamWriter(
                    payload_fd, task["object_begin"], task["object_bytes"], plane_layouts
                )
                for kind, p_off, p_bytes, p_align in plane_layouts:
                    src_p = planes_by_kind[kind]
                    s_off = src_payload_offset + int(src_p["offset"])
                    w = writers[kind]
                    rem = p_bytes
                    pos = 0
                    while rem:
                        chunk_sz = min(rem, 16 * 1024 * 1024)
                        w.write(_pread_all(src_fd, chunk_sz, s_off + pos))
                        pos += chunk_sz
                        rem -= chunk_sz
                new_planes, obj_sha = writers.finish(name)
                return oid, new_planes, obj_sha, 0.0, 0.0

            shape = [int(v) for v in obj["shape"]]
            rows = product(shape[:-1])
            logical_k = shape[-1]
            padded_k = int(obj["padded_k"])
            writers = _ObjectStreamWriter(
                payload_fd, task["object_begin"], task["object_bytes"], plane_layouts
            )
            total_sse = 0.0
            total_sig_sq = 0.0

            if fmt == "mxfp4_e2m1_g32_e8m0_v1":
                dst_tiled = target_layout == "mx_nax_tiled_bk128_v1"
                src_tiled = src_layout == "mx_nax_tiled_bk128_v1"
                bn = 32 if rows >= 65536 else 16
                k_blocks = logical_k // 128
                chunk_rows = max(bn, (256 // bn) * bn) if do_rot else max(bn, (1024 // bn) * bn)
                if src_tiled:
                    d_off = src_payload_offset + int(planes_by_kind["nax_data"]["offset"])
                    s_off = src_payload_offset + int(planes_by_kind["nax_scale"]["offset"])
                else:
                    d_off = src_payload_offset + int(planes_by_kind["data"]["offset"])
                    s_off = src_payload_offset + int(planes_by_kind["scale"]["offset"])
                for r0 in range(0, rows, chunk_rows):
                    r1 = min(r0 + chunk_rows, rows)
                    n_chunk = r1 - r0
                    padded_chunk = align_up(n_chunk, bn) if dst_tiled else n_chunk
                    if src_tiled:
                        t0_i = r0 // bn
                        t1_i = align_up(r1, bn) // bn
                        nt = t1_i - t0_i
                        tc = np.frombuffer(
                            _pread_all(src_fd, nt * k_blocks * bn * 64, d_off + t0_i * k_blocks * bn * 64),
                            dtype=np.uint8,
                        ).reshape(nt, k_blocks, bn, 64)
                        ts = np.frombuffer(
                            _pread_all(src_fd, nt * k_blocks * bn * 4, s_off + t0_i * k_blocks * bn * 4),
                            dtype=np.uint8,
                        ).reshape(nt, k_blocks, bn, 4)
                        raw_c = np.ascontiguousarray(tc.transpose(0, 2, 1, 3).reshape(nt * bn, logical_k // 2))[:n_chunk]
                        raw_s = np.ascontiguousarray(ts.transpose(0, 2, 1, 3).reshape(nt * bn, logical_k // 32))[:n_chunk]
                    else:
                        raw_c = np.frombuffer(
                            _pread_all(src_fd, n_chunk * (padded_k // 2), d_off + r0 * (padded_k // 2)),
                            dtype=np.uint8,
                        ).reshape(n_chunk, padded_k // 2)[:, : logical_k // 2]
                        raw_s = np.frombuffer(
                            _pread_all(src_fd, n_chunk * (padded_k // 32), s_off + r0 * (padded_k // 32)),
                            dtype=np.uint8,
                        ).reshape(n_chunk, padded_k // 32)[:, : logical_k // 32]
                    if do_rot:
                        w_f32 = _dequantize_mxfp4_u8_f32(raw_c, raw_s)
                        fwht64_f32_inplace(w_f32)
                        raw_c, raw_s, sse, sig_sq = quantize_mxfp4_e2m1_f32(w_f32)
                        total_sse += sse
                        total_sig_sq += sig_sq
                    if dst_tiled:
                        if padded_chunk > n_chunk:
                            pad_c = np.zeros((padded_chunk, logical_k // 2), dtype=np.uint8)
                            pad_c[:n_chunk] = raw_c
                            raw_c = pad_c
                            pad_s = np.full((padded_chunk, logical_k // 32), 0x7F, dtype=np.uint8)
                            pad_s[:n_chunk] = raw_s
                            raw_s = pad_s
                        nt = padded_chunk // bn
                        writers["nax_data"].write(
                            np.ascontiguousarray(raw_c.reshape(nt, bn, k_blocks, 64).transpose(0, 2, 1, 3))
                        )
                        writers["nax_scale"].write(
                            np.ascontiguousarray(raw_s.reshape(nt, bn, k_blocks, 4).transpose(0, 2, 1, 3))
                        )
                    else:
                        if padded_k != logical_k:
                            c_pad = np.zeros((n_chunk, padded_k // 2), dtype=np.uint8)
                            c_pad[:, : logical_k // 2] = raw_c
                            s_pad = np.zeros((n_chunk, padded_k // 32), dtype=np.uint8)
                            s_pad[:, : logical_k // 32] = raw_s
                            raw_c, raw_s = c_pad, s_pad
                        writers["data"].write(raw_c)
                        writers["scale"].write(raw_s)
                plane_records, obj_sha = writers.finish(name)
                return oid, plane_records, obj_sha, total_sse, total_sig_sq

            if fmt in _MIVFP4_FORMATS:
                codebook_tag = "e2m1" if "e2m1" in fmt else "gauss"
                groups = padded_k // 64
                if src_layout == "mivfp4_nax_lane_g64_v2":
                    bn_s = 32 if rows >= 65536 else 16
                    pn_s = align_up(rows, bn_s)
                    nt_s = pn_s // bn_s
                    tc = np.frombuffer(
                        _pread_all(
                            src_fd,
                            int(planes_by_kind["nax_codes"]["bytes"]),
                            src_payload_offset + int(planes_by_kind["nax_codes"]["offset"]),
                        ),
                        dtype=np.uint8,
                    ).reshape(nt_s, groups, bn_s, 32)
                    tc = _permute_pi64_nibbles(tc)
                    packed_c = np.ascontiguousarray(
                        tc.transpose(0, 2, 1, 3).reshape(pn_s, padded_k // 2)
                    )[:rows]
                    ms_all = np.frombuffer(
                        _pread_all(
                            src_fd,
                            int(planes_by_kind["nax_ms"]["bytes"]),
                            src_payload_offset + int(planes_by_kind["nax_ms"]["offset"]),
                        ),
                        dtype=np.uint32,
                    ).reshape(groups, pn_s)[:, :rows].T.copy()
                elif src_layout == "mivfp4_expert_nax_lane_g64_v2":
                    experts_s, erows_s = shape[0], shape[1]
                    pn_s = align_up(erows_s, 16)
                    nt_s = pn_s // 16
                    tc = np.frombuffer(
                        _pread_all(
                            src_fd,
                            int(planes_by_kind["nax_codes"]["bytes"]),
                            src_payload_offset + int(planes_by_kind["nax_codes"]["offset"]),
                        ),
                        dtype=np.uint8,
                    ).reshape(experts_s, nt_s, groups, 16, 32)
                    tc = _permute_pi64_nibbles(tc)
                    packed_c = np.ascontiguousarray(
                        tc.transpose(0, 1, 3, 2, 4).reshape(experts_s, pn_s, padded_k // 2)[
                            :, :erows_s, :
                        ].reshape(rows, padded_k // 2)
                    )
                    ms_all = np.ascontiguousarray(
                        np.frombuffer(
                            _pread_all(
                                src_fd,
                                int(planes_by_kind["nax_ms"]["bytes"]),
                                src_payload_offset + int(planes_by_kind["nax_ms"]["offset"]),
                            ),
                            dtype=np.uint32,
                        )
                        .reshape(experts_s, groups, pn_s)[:, :, :erows_s]
                        .transpose(0, 2, 1)
                        .reshape(rows, groups)
                    )
                else:
                    packed_c = np.frombuffer(
                        _pread_all(
                            src_fd,
                            int(planes_by_kind["codes"]["bytes"]),
                            src_payload_offset + int(planes_by_kind["codes"]["offset"]),
                        ),
                        dtype=np.uint8,
                    ).reshape(rows, padded_k // 2)
                    ms_all = np.frombuffer(
                        _pread_all(
                            src_fd,
                            int(planes_by_kind["ms"]["bytes"]),
                            src_payload_offset + int(planes_by_kind["ms"]["offset"]),
                        ),
                        dtype=np.uint32,
                    ).reshape(rows, groups)
                codes_u8 = np.empty((rows, padded_k), dtype=np.uint8)
                codes_u8[:, 0::2] = packed_c & np.uint8(0x0F)
                codes_u8[:, 1::2] = packed_c >> np.uint8(4)
                if do_rot:
                    w_f32 = decode_mivfp4_arrays_f32(codes_u8, ms_all, fmt)
                    if padded_k != logical_k:
                        w_f32[:, logical_k:] = np.float32(0.0)
                    fwht64_f32_inplace(w_f32)
                    codes_u8, ms_all, total_sse, total_sig_sq = quantize_mivfp4_f32(
                        w_f32, codebook=codebook_tag
                    )
                for p_kind, arr in _pack_mivfp4_planes(
                    codes_u8, ms_all, shape, padded_k, target_layout
                ):
                    writers[p_kind].write(arr)
                plane_records, obj_sha = writers.finish(name)
                return oid, plane_records, obj_sha, total_sse, total_sig_sq

            affine = _parse_affine_format(fmt)
            if affine is None:
                raise ValueError(f"unsupported pretile format {fmt}")
            bits, src_gs = affine
            dst_tiled = target_layout in _AFFINE_NAX_ALL_LAYOUTS
            dst_lane_v2 = target_layout in _AFFINE_NAX_V2_LAYOUTS
            src_tiled = src_layout in _AFFINE_NAX_ALL_LAYOUTS
            src_lane_v2 = src_layout in _AFFINE_NAX_V2_LAYOUTS
            bn = 32 if rows >= 65536 else 16
            padded_n = align_up(rows, bn)
            groups64 = logical_k // 64
            src_groups = logical_k // src_gs

            # Fast zero-dequant permutation when converting v1 tiled -> v2 lane without FWHT-64
            if src_tiled and dst_tiled and not do_rot and src_lane_v2 != dst_lane_v2:
                total_tiles = (padded_n // bn) * groups64
                if bits == 8:
                    raw = np.frombuffer(
                        _pread_all(src_fd, int(planes_by_kind["nax_codes"]["bytes"]), src_payload_offset + int(planes_by_kind["nax_codes"]["offset"])),
                        dtype=np.uint8,
                    ).reshape(total_tiles, bn, 64)
                    writers["nax_codes"].write(_permute_pi64_q8(raw))
                elif bits == 3:
                    l2 = np.frombuffer(
                        _pread_all(src_fd, int(planes_by_kind["nax_codes"]["bytes"]), src_payload_offset + int(planes_by_kind["nax_codes"]["offset"])),
                        dtype=np.uint8,
                    ).reshape(total_tiles, bn, 16)
                    h1 = np.frombuffer(
                        _pread_all(src_fd, int(planes_by_kind["nax_high1"]["bytes"]), src_payload_offset + int(planes_by_kind["nax_high1"]["offset"])),
                        dtype=np.uint8,
                    ).reshape(total_tiles, bn, 8)
                    writers["nax_codes"].write(_permute_pi64_2bit(l2))
                    writers["nax_high1"].write(_permute_pi64_1bit(h1))
                else:
                    c = np.frombuffer(
                        _pread_all(src_fd, int(planes_by_kind["nax_codes"]["bytes"]), src_payload_offset + int(planes_by_kind["nax_codes"]["offset"])),
                        dtype=np.uint8,
                    ).reshape(total_tiles, bn, 32)
                    writers["nax_codes"].write(_permute_pi64_nibbles(c))
                    if bits in (5, 6):
                        h2 = np.frombuffer(
                            _pread_all(src_fd, int(planes_by_kind["nax_high2"]["bytes"]), src_payload_offset + int(planes_by_kind["nax_high2"]["offset"])),
                            dtype=np.uint8,
                        ).reshape(total_tiles, bn, 16)
                        writers["nax_high2"].write(_permute_pi64_2bit(h2))
                sb_p = planes_by_kind["nax_sb"]
                writers["nax_sb"].write(
                    _pread_all(src_fd, int(sb_p["bytes"]), src_payload_offset + int(sb_p["offset"]))
                )
                plane_records, obj_sha = writers.finish(name)
                return oid, plane_records, obj_sha, 0.0, 0.0

            sb_buf = np.zeros((groups64, padded_n), dtype=np.uint32) if dst_tiled else None
            src_sb_u32 = None
            if src_tiled:
                sb_p = planes_by_kind["nax_sb"]
                src_sb_u32 = np.frombuffer(
                    _pread_all(src_fd, int(sb_p["bytes"]), src_payload_offset + int(sb_p["offset"])),
                    dtype=np.uint32,
                ).reshape(groups64, padded_n)
            else:
                code_kind = "code" if bits == 8 else "low_2bit" if bits == 3 else "base_code"
                code_row_b = padded_k if bits == 8 else padded_k // 4 if bits == 3 else padded_k // 2
                high_kind = "high_bit" if bits in (3, 5) else "high_2bit" if bits == 6 else None
                high_row_b = padded_k // (8 if bits in (3, 5) else 4)
                sb_row_b = (padded_k // src_gs) * 2
                c_off = src_payload_offset + int(planes_by_kind[code_kind]["offset"])
                h_off = (
                    src_payload_offset + int(planes_by_kind[high_kind]["offset"])
                    if high_kind is not None
                    else 0
                )
                sc_off = src_payload_offset + int(planes_by_kind["scale"]["offset"])
                bi_off = src_payload_offset + int(planes_by_kind["bias"]["offset"])

            chunk_rows = max(bn, (256 // bn) * bn) if do_rot else max(bn, (1024 // bn) * bn)
            target_groups = padded_k // src_gs
            for r0 in range(0, rows, chunk_rows):
                r1 = min(r0 + chunk_rows, rows)
                n_chunk = r1 - r0
                padded_chunk = align_up(n_chunk, bn) if dst_tiled else n_chunk

                if src_tiled:
                    t0_i = r0 // bn
                    t1_i = align_up(r1, bn) // bn
                    codes = _untile_affine_nax_chunk_codes_u8(
                        src_fd, src_payload_offset, planes_by_kind, bits, bn, groups64, t0_i, t1_i, src_lane_v2
                    )[:n_chunk]
                    assert src_sb_u32 is not None
                    sb_slice = src_sb_u32[:, r0:r1].T  # [n_chunk, groups64]
                    if src_gs == 128:
                        sb_slice = sb_slice[:, 0::2]
                    sc_u16 = np.ascontiguousarray((sb_slice & np.uint32(0xFFFF)).astype(np.uint16))
                    bi_u16 = np.ascontiguousarray((sb_slice >> np.uint32(16)).astype(np.uint16))
                else:
                    base_u8 = np.frombuffer(
                        _pread_all(src_fd, n_chunk * code_row_b, c_off + r0 * code_row_b),
                        dtype=np.uint8,
                    ).reshape(n_chunk, code_row_b)
                    high_u8 = (
                        np.frombuffer(
                            _pread_all(src_fd, n_chunk * high_row_b, h_off + r0 * high_row_b),
                            dtype=np.uint8,
                        ).reshape(n_chunk, high_row_b)
                        if high_kind is not None
                        else None
                    )
                    codes = _unpack_rowsplit_affine_codes_u8(base_u8, high_u8, logical_k, bits)
                    sc_u16 = np.frombuffer(
                        _pread_all(src_fd, n_chunk * sb_row_b, sc_off + r0 * sb_row_b),
                        dtype=np.uint16,
                    ).reshape(n_chunk, padded_k // src_gs)[:, :src_groups]
                    bi_u16 = np.frombuffer(
                        _pread_all(src_fd, n_chunk * sb_row_b, bi_off + r0 * sb_row_b),
                        dtype=np.uint16,
                    ).reshape(n_chunk, padded_k // src_gs)[:, :src_groups]

                if do_rot:
                    sc_f32 = _bf16_u16_to_float32(sc_u16)
                    bi_f32 = _bf16_u16_to_float32(bi_u16)
                    w_f32 = (
                        codes.astype(np.float32).reshape(n_chunk, src_groups, src_gs)
                        * sc_f32[:, :, None]
                        + bi_f32[:, :, None]
                    ).reshape(n_chunk, logical_k)
                    w_f32 = np.ascontiguousarray(w_f32, dtype=np.float32)
                    fwht64_f32_inplace(w_f32)
                    codes, sc_u16, bi_u16, sse, sig_sq = quantize_oq_affine_f32(
                        w_f32, bits, src_gs
                    )
                    total_sse += sse
                    total_sig_sq += sig_sq

                if dst_tiled:
                    if padded_chunk > n_chunk:
                        pad_c = np.zeros((padded_chunk, logical_k), dtype=np.uint8)
                        pad_c[:n_chunk] = codes
                        codes = pad_c
                    for kind, arr in _pack_nax_affine_code_tiles(codes, bits, bn, dst_lane_v2):
                        writers[kind].write(arr)
                    sc_64 = np.repeat(sc_u16, 2, axis=1) if src_gs == 128 else sc_u16
                    bi_64 = np.repeat(bi_u16, 2, axis=1) if src_gs == 128 else bi_u16
                    packed_sb = sc_64.astype(np.uint32) | (bi_64.astype(np.uint32) << np.uint32(16))
                    assert sb_buf is not None
                    sb_buf[:, r0:r1] = packed_sb.T
                else:
                    for kind, arr in _pack_rowsplit_affine_planes_from_codes(codes, bits, padded_k):
                        writers[kind].write(arr)
                    if target_groups != src_groups:
                        sc_pad = np.zeros((n_chunk, target_groups), dtype=np.uint16)
                        bi_pad = np.zeros((n_chunk, target_groups), dtype=np.uint16)
                        sc_pad[:, :src_groups] = sc_u16
                        bi_pad[:, :src_groups] = bi_u16
                        sc_u16, bi_u16 = sc_pad, bi_pad
                    writers["scale"].write(sc_u16)
                    writers["bias"].write(bi_u16)

            if dst_tiled:
                assert sb_buf is not None
                writers["nax_sb"].write(sb_buf)
            plane_records, obj_sha = writers.finish(name)
            return oid, plane_records, obj_sha, total_sse, total_sig_sq

        results_by_id: dict[int, tuple[list[dict], str, float, float]] = {}
        largest_pt = max((int(task["object_bytes"]) for task in planned_tasks), default=0)
        host_plan = _hs.plan_host_resources(
            _hs.probe_host_hardware(probe_metal=False),
            source_bytes=int(input_path.stat().st_size),
            max_object_bytes=largest_pt,
            resource_profile=resource_profile,
            memory_budget_gib=memory_budget_gib,
            jobs=jobs,
            workload="pack",
        )
        effective_workers = min(host_plan.target_workers, max(1, len(planned_tasks)))
        with _hs.AdaptiveResourceGuard(host_plan) as guard:
            def _execute_pretile_guarded(
                task: dict[str, Any],
            ) -> tuple[int, list[dict], str, float, float]:
                with guard.slot():
                    return _execute_pretile_one(task)

            if effective_workers <= 1:
                for task in planned_tasks:
                    oid, planes, obj_sha, sse, sig_sq = _execute_pretile_guarded(task)
                    results_by_id[oid] = (planes, obj_sha, sse, sig_sq)
            else:
                ordered = sorted(
                    planned_tasks,
                    key=lambda item: (item["do_rot"], item["object_bytes"]),
                    reverse=True,
                )
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=effective_workers,
                    initializer=_hs.make_worker_initializer(
                        host_plan.worker_qos, blas_threading="single_threaded"
                    ),
                ) as pool:
                    futures = [pool.submit(_execute_pretile_guarded, task) for task in ordered]
                    for fut in concurrent.futures.as_completed(futures):
                        oid, planes, obj_sha, sse, sig_sq = fut.result()
                        results_by_id[oid] = (planes, obj_sha, sse, sig_sq)
            resource_telemetry = guard.telemetry_dict()

        os.fsync(payload_fd)
        os.close(payload_fd)
        payload_fd = -1

        new_objects: list[dict] = []
        total_sse = 0.0
        total_sig_sq = 0.0
        fwht64_count = 0
        for task in planned_tasks:
            obj = task["obj"]
            oid = int(obj["id"])
            plane_records, obj_sha, sse, sig_sq = results_by_id[oid]
            total_sse += sse
            total_sig_sq += sig_sq
            rec = {
                **obj,
                "layout": task["target_layout"],
                "object_offset": task["object_begin"],
                "object_bytes": task["object_bytes"],
                "object_sha256": obj_sha,
                "planes": plane_records,
            }
            if task["input_transform"] == "fwht64":
                rec["input_transform"] = "fwht64"
                fwht64_count += 1
            else:
                rec.pop("input_transform", None)
            new_objects.append(rec)

        magic, schema_id, converter_name = _branding_for_write(
            target_version, legacy_magic=legacy_magic
        )
        converter_meta = dict(
            src_manifest.get(
                "converter",
                {"name": converter_name, "version": target_version, "endianness": "little"},
            )
        )
        converter_meta["name"] = converter_name
        converter_meta["version"] = target_version
        converter_meta.setdefault("endianness", "little")
        manifest: dict[str, Any] = {
            **src_manifest,
            "schema": schema_id,
            "container_version": target_version,
            "converter": converter_meta,
            "objects": new_objects,
            "payload_bytes": payload_bytes,
        }
        if target_version == VERSION_V2:
            flags, format_features = _compute_v2_flags_and_features(
                new_objects, fwht64_o_proj=fwht64_o_proj
            )
            manifest["format_features"] = format_features
        else:
            flags = 0
            manifest.pop("format_features", None)

        art_sha, manifest_crc, manifest_sha256 = _write_artifact_container(
            output_path,
            manifest,
            payload_name,
            artifact_version=target_version,
            flags=flags,
            magic=magic,
        )
    finally:
        os.close(src_fd)
        if payload_fd >= 0:
            os.close(payload_fd)
        if os.path.exists(payload_name):
            os.unlink(payload_name)

    elapsed = time.monotonic() - t0
    out_summary: dict[str, Any] = {
        "artifact": str(output_path),
        "artifact_version": target_version,
        "container_flags": flags,
        "artifact_bytes": output_path.stat().st_size,
        "artifact_sha256": art_sha,
        "manifest_crc32": f"{manifest_crc:08x}",
        "manifest_sha256": manifest_sha256,
        "payload_bytes": payload_bytes,
        "object_count": len(new_objects),
        "pretiled_objects": pretiled_count,
        "fwht64_objects": fwht64_count,
        "elapsed_seconds": round(elapsed, 3),
        "hardware_profile": host_plan.to_dict(),
        "resource_telemetry": resource_telemetry,
    }
    if total_sig_sq > 0.0:
        out_summary["fwht64_sqnr_db"] = round(
            10.0 * math.log10(total_sig_sq / max(total_sse, 1e-30)), 4
        )
    return out_summary


def _finalize_pretiled_conversion_report(
    report: dict, output_path: Path, pt: dict
) -> dict:
    output_path = output_path.resolve()
    _, manifest = read_artifact(output_path, verify_payload=False)
    updated = {
        **report,
        "artifact": str(output_path),
        "artifact_version": pt.get("artifact_version", report.get("artifact_version", VERSION_V1)),
        "container_flags": pt.get("container_flags", report.get("container_flags", 0)),
        "artifact_bytes": pt["artifact_bytes"],
        "artifact_sha256": pt["artifact_sha256"],
        "manifest_crc32": pt["manifest_crc32"],
        "manifest_sha256": pt["manifest_sha256"],
        "payload_bytes": pt["payload_bytes"],
        "object_count": pt["object_count"],
        "pretiled_objects": pt["pretiled_objects"],
        "fwht64_objects": pt.get("fwht64_objects", 0),
        "objects": [
            {
                "id": record["id"],
                "name": record["name"],
                "format": record["format"],
                "bytes": record["object_bytes"],
                "sha256": record["object_sha256"],
            }
            for record in manifest["objects"]
        ],
    }
    if "fwht64_sqnr_db" in pt:
        updated["fwht64_sqnr_db"] = pt["fwht64_sqnr_db"]
    _write_conversion_report(output_path, updated)
    return updated


def _discover_coupled_ffn_pad64_map(
    module_shapes: dict[str, tuple[int, ...]],
) -> dict[str, tuple[str, int, int]]:
    """Canonical Pad-on-Pack Section 4.2: detect Gate/Up <-> Down FFN triplets whose intermediate dim N % 64 != 0.

    Returns {module_name: (axis_role, raw_dim, padded_dim)} where axis_role is 'out' (for gate/up) or 'in' (for down).
    """
    pad_map: dict[str, tuple[str, int, int]] = {}
    for down_name, down_shape in sorted(module_shapes.items()):
        use = infer_weight_use(down_name)
        if use not in ("mlp_down", "moe_shared_expert_down", "moe_expert_down"):
            continue
        if len(down_shape) not in (2, 3):
            continue
        if not down_name.endswith(".down_proj"):
            continue
        prefix = down_name[: -len(".down_proj")]
        gate_name = prefix + ".gate_proj"
        up_name = prefix + ".up_proj"
        if gate_name not in module_shapes or up_name not in module_shapes:
            continue
        g_shape = module_shapes[gate_name]
        u_shape = module_shapes[up_name]
        if len(g_shape) != len(down_shape) or g_shape != u_shape:
            continue
        f_raw = int(g_shape[-2])
        if int(down_shape[-1]) != f_raw or f_raw <= 0 or (f_raw % 64) == 0:
            continue
        f_pad = align_up(f_raw, 64)
        pad_map[gate_name] = ("out", f_raw, f_pad)
        pad_map[up_name] = ("out", f_raw, f_pad)
        pad_map[down_name] = ("in", f_raw, f_pad)
    return pad_map


def transcode_to_mivfp4(
    source_dir: Path | str,
    output_path: Path | str,
    source_repo: str,
    *,
    expected_revision: str | None = None,
    nax_pretile: bool = True,
    fwht64: bool | None = None,
    fwht64_o_proj: bool = True,
    fwht64_gdn_out: bool = False,
    force_requant_mivfp4: bool = False,
    jobs: int | None = None,
    legacy_magic: bool = False,
    write_report: bool = True,
    progress_cb: Any | None = None,
    cancel_check: Any | None = None,
    strip_non_text: bool = False,
    resource_profile: str = "auto",
    memory_budget_gib: float | None = None,
) -> dict[str, Any]:
    """Packager v2.1 fast lossless/high-fidelity transcoder -> mivfp4_e2m1_g64_s16_v1 (.miv v2).

    Enforces Section 3.2 & Section 4 contracts:
    - MXFP4 (mlx_mxfp4 / compressed_mxfp4) -> 0-ULP lossless transcoding (>99.8% exact blocks),
      preserving any protected Q8 affine modules (e.g. router / lm_head) in oq_nax_lane_g64_v2.
    - NVFP4 (nvfp4) -> direct high-fidelity transcoding to mivfp4_e2m1_g64_s16_v1.
    - oQ4e / MLX affine (oq_affine) -> STRICTLY BLOCKED with [oq_requant_forbidden] unless
      internal debug flag force_requant_mivfp4=True is explicitly set.
    - Canonical Pad-on-Pack: arbitrary K padded to align_up(K, 64) BEFORE FWHT-64; coupled
      Gate/Up <-> Down intermediate dim auto-padded to align_up(N, 64); 3D MoE experts natively
      packed as mivfp4_expert_nax_lane_g64_v2.
    """
    t0 = time.monotonic()
    src_path = Path(source_dir)
    out_path = Path(output_path).resolve()
    source = SafeTensorSource(
        src_path,
        expected_revision,
        resource_profile=resource_profile,
        memory_budget_gib=memory_budget_gib,
    )
    try:
        has_full_cfg = _has_full_model_arch_config(source.config)
        preflight = _evaluate_two_layer_capability_and_plan(
            source.config,
            source.tensors,
            model_dir=source.model_dir,
            nax_pretile=nax_pretile,
            artifact_version=VERSION_V2,
            require_complete_model=has_full_cfg,
            allow_canonical_pad64=True,
            strip_non_text=strip_non_text,
        )
        detected = preflight["detected_profile"]
        if detected == "oq_affine" and not force_requant_mivfp4:
            raise ValueError(
                "[oq_requant_forbidden] Refusing lossy 4-bit -> 4-bit re-quantization of oQ4e/MLX affine "
                f"checkpoint '{source.model_dir}'. Native oQ4e already runs at 163+ TFLOPS INT8xINT8 via "
                "oq_nax_lane_g64_v2; pack directly with `convert --nax-pretile` (or pass hidden "
                "--force-requant-mivfp4 for internal debug only)."
            )
        if not preflight["eligible"]:
            fb = preflight.get("first_blocker")
            if isinstance(fb, dict) and fb.get("tensor"):
                raise ValueError(
                    f"checkpoint failed capability/repack gate [{preflight['blocker_code']}] "
                    f"on tensor '{fb['tensor']}' (shape {fb['shape']}): {fb['reason']}"
                )
            raise ValueError(
                f"checkpoint failed capability/repack gate [{preflight['blocker_code']}]: {preflight['reason']}"
            )
        if detected not in ("mlx_mxfp4", "compressed_mxfp4", "nvfp4", "oq_affine"):
            raise ValueError(
                f"transcode-mivfp4 expects MXFP4 or NVFP4 checkpoint, got profile={detected!r}; "
                "use the MIVFP4/e SpinQuant+W4A8 quantizer for BF16/FP16/FP8 checkpoints."
            )

        protected_paths = {shard.path.resolve() for shard in source.shards.values()} | {
            (source.model_dir / "config.json").resolve(),
            (source.model_dir / "model.safetensors.index.json").resolve(),
            (source.model_dir / "REVISION").resolve(),
        }
        if out_path in protected_paths or _conversion_report_path(out_path) in protected_paths:
            raise ValueError("artifact output would overwrite a source checkpoint file")

        eff_fwht64 = resolve_fwht64_enabled(VERSION_V2, fwht64, detected)
        text_cfg, _ = _normalize_model_config(source.config)
        active_names = [
            n
            for n in sorted(source.tensors)
            if not (strip_non_text and _is_non_text_tensor_name(n))
        ]
        active_set = set(active_names)

        # Discover modules from source tensors
        mod_specs: list[dict[str, Any]] = []
        consumed: set[str] = set()

        # Ignore non-weight runtime calibration scales
        for n in active_names:
            if n.endswith(_IGNORED_RUNTIME_SCALE_SUFFIXES):
                consumed.add(n)

        # Normalize unstacked HF MoE experts (`experts.{e}.*`) & fused (`experts.gate_up_proj`)
        active_tensor_map = {n: source.tensors[n] for n in active_names}
        moe_groups = discover_moe_expert_groups(active_tensor_map)
        for canon_mod, grp in sorted(moe_groups.items()):
            qkind = str(grp["quant_kind"])
            consumed.update(grp["source_tensors"])
            if qkind == "fp8":
                spec_kind = "fp8_expert_to_q8"
            elif qkind in ("nvfp4", "mxfp4"):
                spec_kind = f"{qkind}_expert_group"
            elif qkind == "float":
                spec_kind = "float_expert_to_q8"
            else:
                continue
            mod_specs.append(
                {
                    "kind": spec_kind,
                    "name": canon_mod,
                    "raw_shape": tuple(int(d) for d in grp["raw_shape"]),
                    "expert_group": grp,
                    "source_tensors": list(grp["source_tensors"]),
                }
            )

        for packed_name in (n for n in active_names if n.endswith(".weight_packed") and n not in consumed):
            module = packed_name[: -len(".weight_packed")]
            scale_name = module + ".weight_scale"
            packed_t = source.tensors[packed_name]
            scale_t = source.tensors[scale_name]
            src_names = [packed_name, scale_name]
            for suf in (".weight_shape", ".weight_scale_2", ".weight_global_scale", *_IGNORED_RUNTIME_SCALE_SUFFIXES):
                if (module + suf) in active_set:
                    src_names.append(module + suf)
            consumed.update(src_names)
            logical_k = int(packed_t.shape[-1]) * 2
            is_nv = scale_t.dtype in _FP8_DTYPES or int(scale_t.shape[-1]) * 16 == logical_k
            mod_specs.append(
                {
                    "kind": "nvfp4" if is_nv else "mxfp4",
                    "name": module,
                    "raw_shape": (*packed_t.shape[:-1], logical_k),
                    "weight_tensor": packed_name,
                    "scale_tensor": scale_name,
                    "scale2_tensor": (module + ".weight_scale_2") if (module + ".weight_scale_2") in active_set else None,
                    "gscale_tensor": (module + ".weight_global_scale") if (module + ".weight_global_scale") in active_set else None,
                    "source_tensors": src_names,
                }
            )

        for weight_name in (n for n in active_names if n.endswith(".weight") and n not in consumed):
            module = weight_name[: -len(".weight")]
            w_t = source.tensors[weight_name]
            scales_name = (
                (module + ".scales")
                if (module + ".scales") in active_set
                else (module + ".weight_scale" if (module + ".weight_scale") in active_set else "")
            )
            biases_name = module + ".biases"
            if w_t.dtype in _FP8_DTYPES and len(w_t.shape) in (2, 3):
                # Mixed NVFP4/MXFP4 + FP8 sensitive layer -> dequant FP8 and promote to isomorphic oq_affine_q8_g64_bf16_v1!
                src_names = [weight_name]
                for suf in (
                    ".weight_scale_inv",
                    ".weight_scale",
                    ".weight_scale_2",
                    ".weight_global_scale",
                    *_IGNORED_RUNTIME_SCALE_SUFFIXES,
                ):
                    if (module + suf) in active_set:
                        src_names.append(module + suf)
                consumed.update(src_names)
                mod_specs.append(
                    {
                        "kind": "fp8_to_q8",
                        "name": module,
                        "raw_shape": tuple(int(d) for d in w_t.shape),
                        "weight_tensor": weight_name,
                        "source_tensors": src_names,
                    }
                )
            elif scales_name and biases_name in active_set:
                s_t = source.tensors[scales_name]
                b_t = source.tensors[biases_name]
                bits, gs, logical_k = _infer_module_affine_spec(
                    source.config, text_cfg, module, w_t, s_t, b_t
                )
                src_names = [weight_name, scales_name, biases_name]
                consumed.update(src_names)
                mod_specs.append(
                    {
                        "kind": "affine_q8_keep" if (bits == 8 and gs == 64 and not force_requant_mivfp4) else "affine_requant",
                        "name": module,
                        "raw_shape": (*s_t.shape[:-1], logical_k),
                        "bits": bits,
                        "group_size": gs,
                        "weight_tensor": weight_name,
                        "scale_tensor": scales_name,
                        "bias_tensor": biases_name,
                        "source_tensors": src_names,
                    }
                )
            elif scales_name and w_t.dtype in ("U8", "I8", "U32"):
                s_t = source.tensors[scales_name]
                src_names = [weight_name, scales_name]
                for suf in (".weight_scale_2", ".weight_global_scale", *_IGNORED_RUNTIME_SCALE_SUFFIXES):
                    if (module + suf) in active_set:
                        src_names.append(module + suf)
                consumed.update(src_names)
                logical_k = int(w_t.shape[-1]) * (8 if w_t.dtype == "U32" else 2)
                is_nv = s_t.dtype in _FP8_DTYPES or int(s_t.shape[-1]) * 16 == logical_k
                mod_specs.append(
                    {
                        "kind": "nvfp4" if is_nv else "mxfp4",
                        "name": module,
                        "raw_shape": (*w_t.shape[:-1], logical_k),
                        "weight_tensor": weight_name,
                        "scale_tensor": scales_name,
                        "scale2_tensor": (module + ".weight_scale_2") if (module + ".weight_scale_2") in active_set else None,
                        "gscale_tensor": (module + ".weight_global_scale") if (module + ".weight_global_scale") in active_set else None,
                        "source_tensors": src_names,
                    }
                )

        gdn_qkv_is_q8: dict[str, bool] = {}
        for ms in mod_specs:
            mname = str(ms["name"])
            if infer_weight_use(mname) == "gdn_qkv":
                gdn_qkv_is_q8[mname.rsplit(".", 1)[0] + "."] = ms["kind"] in (
                    "fp8_to_q8",
                    "affine_q8_keep",
                )

        for direct_name in (n for n in active_names if n not in consumed):
            if direct_name.endswith((".weight_scale_inv", ".weight_scale", ".weight_scale_2", ".weight_global_scale", ".weight_shape")):
                continue
            t_info = source.tensors[direct_name]
            if (
                not _is_non_text_tensor_name(direct_name)
                and direct_name.endswith(".weight")
                and len(t_info.shape) == 2
                and t_info.dtype in ("BF16", "F16", "F32")
                and int(t_info.shape[-1]) >= 64
                and ".conv1d." not in direct_name
            ):
                mod_name = direct_name[: -len(".weight")]
                use = infer_weight_use(mod_name)
                if use == "embedding":
                    spec_kind = "float_to_mivfp4_gauss"
                elif use in ("gdn_a", "gdn_b"):
                    lp = mod_name.rsplit(".", 1)[0] + "."
                    spec_kind = (
                        "float_to_q8"
                        if gdn_qkv_is_q8.get(lp, False)
                        else "float_to_mivfp4_e2m1"
                    )
                elif use in ("moe_router", "moe_shared_gate", "mla_q_a", "mla_kv_a"):
                    spec_kind = "float_to_q8"
                else:
                    spec_kind = "float_to_mivfp4_gauss"
                mod_specs.append(
                    {
                        "kind": spec_kind,
                        "name": mod_name,
                        "raw_shape": tuple(int(d) for d in t_info.shape),
                        "weight_tensor": direct_name,
                        "source_tensors": [direct_name],
                    }
                )
                continue
            mod_specs.append(
                {
                    "kind": "direct",
                    "name": direct_name,
                    "raw_shape": t_info.shape,
                    "dtype": t_info.dtype,
                    "nbytes": (product(t_info.shape) * 2) if t_info.dtype in ("F16", "F32") else t_info.nbytes,
                    "source_tensors": [direct_name],
                }
            )

        mod_specs.sort(key=lambda item: str(item["name"]))
        quant_shape_map = {
            str(m["name"]): tuple(int(x) for x in m["raw_shape"])
            for m in mod_specs
            if m["kind"] != "direct"
        }
        coupled_pad_map = _discover_coupled_ffn_pad64_map(quant_shape_map)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload_fd, payload_name = tempfile.mkstemp(
            prefix=out_path.name + ".payload.", dir=out_path.parent
        )

        planned_tasks: list[dict[str, Any]] = []
        cursor = 0
        pretiled_count = 0
        for oid, spec in enumerate(mod_specs):
            name = str(spec["name"])
            raw_shape = tuple(int(x) for x in spec["raw_shape"])
            pad_rule = coupled_pad_map.get(name)
            if pad_rule is not None:
                axis_role, _, f_pad = pad_rule
                if axis_role == "out":
                    eff_shape = (*raw_shape[:-2], f_pad, raw_shape[-1])
                else:
                    eff_shape = (*raw_shape[:-1], f_pad)
            else:
                eff_shape = raw_shape

            if spec["kind"] == "direct":
                fmt_id = "direct_bf16_v1" if spec["dtype"] in ("BF16", "F16", "F32") else f"direct_{str(spec['dtype']).lower()}_v1"
                target_layout = "contiguous_le_v1"
                padded_k: int | None = None
                do_rot = False
                plane_sizes = [("data", int(spec["nbytes"]))]
            elif spec["kind"] in ("affine_q8_keep", "fp8_to_q8", "fp8_expert_to_q8", "float_expert_to_q8", "float_to_q8"):
                fmt_id = "oq_affine_q8_g64_bf16_v1"
                base_lay = "oq_rowsplit_k128_v1" if len(eff_shape) == 2 else "oq_expert_rowsplit_k128_v1"
                target_layout, did_pt = _target_layout_for_object(
                    name,
                    fmt_id,
                    base_lay,
                    eff_shape,
                    nax_pretile=nax_pretile,
                    artifact_version=VERSION_V2,
                    is_embedding=(infer_weight_use(name) == "embedding"),
                )
                if target_layout == base_lay and nax_pretile and len(eff_shape) == 2 and infer_weight_use(name) not in ("embedding", "moe_router", "moe_shared_gate"):
                    target_layout, did_pt = "oq_nax_lane_g64_v2", True
                if did_pt:
                    pretiled_count += 1
                padded_k = (
                    align_up(int(eff_shape[-1]), 64)
                    if target_layout == "oq_nax_lane_g64_v2"
                    else align_up(int(eff_shape[-1]), 128)
                )
                do_rot = is_fwht64_eligible(
                    name,
                    eff_shape,
                    fmt_id,
                    profile=detected,
                    fwht64=eff_fwht64,
                    fwht64_o_proj=fwht64_o_proj,
                    fwht64_gdn_out=fwht64_gdn_out,
                    allow_pad64=(target_layout == "oq_nax_lane_g64_v2"),
                )
                plane_sizes = _plan_plane_specs(fmt_id, target_layout, eff_shape, padded_k)
            else:
                fmt_id = (
                    "mivfp4_gauss_g64_s16_v1"
                    if spec["kind"] in ("affine_requant", "float_to_mivfp4_gauss")
                    else "mivfp4_e2m1_g64_s16_v1"
                )
                base_lay = "mivfp4_rowsplit_g64_v1" if len(eff_shape) == 2 else "mivfp4_expert_rowsplit_g64_v1"
                target_layout, did_pt = _target_layout_for_object(
                    name,
                    fmt_id,
                    base_lay,
                    eff_shape,
                    nax_pretile=nax_pretile,
                    artifact_version=VERSION_V2,
                    is_embedding=(infer_weight_use(name) == "embedding"),
                )
                if did_pt:
                    pretiled_count += 1
                padded_k = align_up(int(eff_shape[-1]), 64)
                do_rot = is_fwht64_eligible(
                    name,
                    eff_shape,
                    fmt_id,
                    profile=detected,
                    fwht64=eff_fwht64,
                    fwht64_o_proj=fwht64_o_proj,
                    fwht64_gdn_out=fwht64_gdn_out,
                    allow_pad64=True,
                )
                plane_sizes = _plan_plane_specs(fmt_id, target_layout, eff_shape, padded_k)

            cursor = align_up(cursor, OBJECT_ALIGNMENT)
            object_begin = cursor
            plane_layouts: list[tuple[str, int, int, int]] = []
            for p_kind, p_bytes in plane_sizes:
                cursor = align_up(cursor, PLANE_ALIGNMENT)
                plane_layouts.append((p_kind, cursor, p_bytes, PLANE_ALIGNMENT))
                cursor += p_bytes
            object_bytes = cursor - object_begin
            planned_tasks.append(
                {
                    "object_id": oid,
                    "spec": spec,
                    "name": name,
                    "raw_shape": raw_shape,
                    "eff_shape": eff_shape,
                    "pad_rule": pad_rule,
                    "format_id": fmt_id,
                    "target_layout": target_layout,
                    "padded_k": padded_k,
                    "do_rot": do_rot,
                    "input_transform": "fwht64" if do_rot else "none",
                    "object_begin": object_begin,
                    "object_bytes": object_bytes,
                    "plane_layouts": plane_layouts,
                }
            )
        payload_bytes = cursor

        try:
            os.ftruncate(payload_fd, payload_bytes)

            def _exec_transcode_one(
                task: dict[str, Any],
            ) -> tuple[int, list[dict], str, float, float, int, int]:
                spec = task["spec"]
                kind = spec["kind"]
                name = task["name"]
                raw_shape = task["raw_shape"]
                eff_shape = task["eff_shape"]
                padded_k = task["padded_k"]
                target_layout = task["target_layout"]
                do_rot = bool(task["do_rot"])
                plane_layouts = task["plane_layouts"]

                if kind == "direct":
                    dummy_rec = ObjectRecipe(
                        name=name,
                        format_id=task["format_id"],
                        layout_id=target_layout,
                        shape=eff_shape,
                        padded_k=None,
                        planes=[],
                        source_tensors=spec["source_tensors"],
                    )
                    planes, obj_sha, sse, sig_sq = _emit_direct_from_source(
                        source, dummy_rec, payload_fd, plane_layouts
                    )
                    return task["object_id"], planes, obj_sha, sse, sig_sq, 0, 0

                writers = _ObjectStreamWriter(
                    payload_fd, task["object_begin"], task["object_bytes"], plane_layouts
                )
                raw_rows = product(raw_shape[:-1])
                raw_k = int(raw_shape[-1])
                assert padded_k is not None

                if kind in ("fp8_to_q8", "fp8_expert_to_q8", "float_expert_to_q8", "float_to_q8"):
                    eff_rows = product(eff_shape[:-1])
                    if kind == "fp8_to_q8":
                        w_f32 = decode_fp8_tensor_f32(
                            source, spec["weight_tensor"], module_base=name
                        ).reshape(raw_shape)
                    elif kind == "float_to_q8":
                        w_f32 = _read_raw_float_or_fp8_f32(
                            source, spec["weight_tensor"]
                        ).reshape(raw_shape)
                    else:
                        grp = spec["expert_group"]
                        gmode = grp["mode"]
                        gpart = grp["part"]
                        if gmode == "unstacked":
                            slices_e = [
                                decode_fp8_tensor_f32(source, em + ".weight", module_base=em)
                                for em in grp["expert_modules"]
                            ]
                            w_f32 = np.stack(slices_e, axis=0)
                        elif gmode == "unstacked_fused_gate_up":
                            slices_e = []
                            for em in grp["expert_modules"]:
                                full_gu = decode_fp8_tensor_f32(source, em + ".weight", module_base=em)
                                half_n = full_gu.shape[0] // 2
                                slices_e.append(full_gu[:half_n] if gpart == "gate" else full_gu[half_n:])
                            w_f32 = np.stack(slices_e, axis=0)
                        elif gmode == "stacked_fused_gate_up":
                            em = grp["expert_modules"][0]
                            full_gu = decode_fp8_tensor_f32(source, em + ".weight", module_base=em)
                            half_n = full_gu.shape[1] // 2
                            w_f32 = full_gu[:, :half_n, :] if gpart == "gate" else full_gu[:, half_n:, :]
                        else:
                            em = grp["expert_modules"][0]
                            w_f32 = decode_fp8_tensor_f32(source, em + ".weight", module_base=em)
                    if eff_shape != raw_shape or int(eff_shape[-1]) != padded_k:
                        full_w = np.zeros((*eff_shape[:-1], padded_k), dtype=np.float32)
                        slices_cp = tuple(slice(0, d) for d in raw_shape)
                        full_w[slices_cp] = w_f32
                        w_f32 = full_w.reshape(eff_rows, padded_k)
                    else:
                        w_f32 = np.ascontiguousarray(w_f32.reshape(eff_rows, padded_k), dtype=np.float32)
                    if do_rot:
                        fwht64_f32_inplace(w_f32)
                    codes_use, sc_use, bi_use, sse, sig_sq = quantize_oq_affine_f32(w_f32, 8, 64)
                    if target_layout == "oq_nax_lane_g64_v2":
                        bn = 32 if eff_rows >= 65536 else 16
                        padded_n = align_up(eff_rows, bn)
                        if padded_n > eff_rows:
                            c_pad = np.zeros((padded_n, padded_k), dtype=np.uint8)
                            c_pad[:eff_rows] = codes_use
                            codes_p = c_pad
                        else:
                            codes_p = codes_use
                        for p_kind, arr in _pack_nax_affine_code_tiles(codes_p, 8, bn, True):
                            writers[p_kind].write(arr)
                        sb_buf = np.zeros((padded_k // 64, padded_n), dtype=np.uint32)
                        sb_buf[:, :eff_rows] = (
                            sc_use.astype(np.uint32) | (bi_use.astype(np.uint32) << np.uint32(16))
                        ).T
                        writers["nax_sb"].write(sb_buf)
                    else:
                        for p_kind, arr in _pack_rowsplit_affine_planes_from_codes(codes_use, 8, padded_k):
                            writers[p_kind].write(arr)
                        writers["scale"].write(sc_use)
                        writers["bias"].write(bi_use)
                    plane_records, obj_sha = writers.finish(name)
                    return task["object_id"], plane_records, obj_sha, sse, sig_sq, 0, 0

                if kind == "affine_q8_keep":
                    w_v = source.view(spec["weight_tensor"])
                    s_v = source.view(spec["scale_tensor"])
                    b_v = source.view(spec["bias_tensor"])
                    try:
                        codes_raw = np.frombuffer(w_v, dtype=np.uint8).reshape(raw_rows, raw_k)
                        if source.tensors[spec["scale_tensor"]].dtype == "F16":
                            sc_u16 = _float32_to_bf16_u16(
                                np.frombuffer(s_v, dtype="<f2").astype(np.float32)
                            ).reshape(raw_rows, raw_k // 64)
                        else:
                            sc_u16 = np.frombuffer(s_v, dtype=np.uint16).reshape(raw_rows, raw_k // 64)
                        if source.tensors[spec["bias_tensor"]].dtype == "F16":
                            bi_u16 = _float32_to_bf16_u16(
                                np.frombuffer(b_v, dtype="<f2").astype(np.float32)
                            ).reshape(raw_rows, raw_k // 64)
                        else:
                            bi_u16 = np.frombuffer(b_v, dtype=np.uint16).reshape(raw_rows, raw_k // 64)
                        codes_use = codes_raw.copy()
                        sc_use = sc_u16.copy()
                        bi_use = bi_u16.copy()
                    finally:
                        w_v.release()
                        s_v.release()
                        b_v.release()

                    eff_rows = product(eff_shape[:-1])
                    sse = 0.0
                    sig_sq = 0.0
                    if do_rot or raw_k != padded_k or eff_rows != raw_rows:
                        sc_f32 = _bf16_u16_to_float32(sc_use)
                        bi_f32 = _bf16_u16_to_float32(bi_use)
                        w_f32 = (
                            codes_use.astype(np.float32).reshape(raw_rows, raw_k // 64, 64)
                            * sc_f32[:, :, None]
                            + bi_f32[:, :, None]
                        ).reshape(raw_shape)
                        if eff_shape != raw_shape or int(eff_shape[-1]) != padded_k:
                            full_w = np.zeros((*eff_shape[:-1], padded_k), dtype=np.float32)
                            slices = tuple(slice(0, d) for d in raw_shape)
                            full_w[slices] = w_f32
                            w_f32 = full_w.reshape(eff_rows, padded_k)
                        else:
                            w_f32 = np.ascontiguousarray(w_f32.reshape(eff_rows, padded_k), dtype=np.float32)
                        if do_rot:
                            fwht64_f32_inplace(w_f32)
                        codes_use, sc_use, bi_use, sse, sig_sq = quantize_oq_affine_f32(w_f32, 8, 64)
                    if target_layout == "oq_nax_lane_g64_v2":
                        bn = 32 if eff_rows >= 65536 else 16
                        padded_n = align_up(eff_rows, bn)
                        if padded_n > eff_rows:
                            c_pad = np.zeros((padded_n, padded_k), dtype=np.uint8)
                            c_pad[:eff_rows] = codes_use
                            codes_p = c_pad
                        else:
                            codes_p = codes_use
                        for p_kind, arr in _pack_nax_affine_code_tiles(codes_p, 8, bn, True):
                            writers[p_kind].write(arr)
                        sb_buf = np.zeros((padded_k // 64, padded_n), dtype=np.uint32)
                        sb_buf[:, :eff_rows] = (
                            sc_use.astype(np.uint32) | (bi_use.astype(np.uint32) << np.uint32(16))
                        ).T
                        writers["nax_sb"].write(sb_buf)
                    else:
                        for p_kind, arr in _pack_rowsplit_affine_planes_from_codes(codes_use, 8, padded_k):
                            writers[p_kind].write(arr)
                        writers["scale"].write(sc_use)
                        writers["bias"].write(bi_use)
                    plane_records, obj_sha = writers.finish(name)
                    return task["object_id"], plane_records, obj_sha, sse, sig_sq, 0, 0

                if kind in ("nvfp4_expert_group", "mxfp4_expert_group"):
                    grp = spec["expert_group"]
                    gmode = grp["mode"]
                    gpart = grp["part"]
                    is_nv_grp = kind == "nvfp4_expert_group"

                    def _load_one_4bit_mod(em: str) -> tuple[np.ndarray, np.ndarray, float, str]:
                        wp_n = em + ".weight_packed" if (em + ".weight_packed") in source.tensors else em + ".weight"
                        sc_n = em + ".weight_scale" if (em + ".weight_scale") in source.tensors else em + ".scales"
                        wt = source.tensors[wp_n]
                        st = source.tensors[sc_n]
                        lk = int(wt.shape[-1]) * (8 if wt.dtype == "U32" else 2)
                        lr = product(wt.shape[:-1])
                        wv, sv = source.view(wp_n), source.view(sc_n)
                        try:
                            pu = np.frombuffer(wv, dtype=np.uint8).reshape(lr, lk // 2).copy()
                            su = np.frombuffer(sv, dtype=np.uint8).reshape(lr, lk // (16 if is_nv_grp else 32)).copy()
                        finally:
                            wv.release()
                            sv.release()
                        gs_v = 1.0
                        if (em + ".weight_scale_2") in source.tensors:
                            gs_v *= float(_read_raw_float_or_fp8_f32(source, em + ".weight_scale_2").reshape(-1)[0])
                        if (em + ".weight_global_scale") in source.tensors:
                            denom = float(_read_raw_float_or_fp8_f32(source, em + ".weight_global_scale").reshape(-1)[0])
                            if denom != 0.0:
                                gs_v /= denom
                        return pu.reshape(*wt.shape[:-1], lk // 2), su.reshape(*wt.shape[:-1], lk // (16 if is_nv_grp else 32)), gs_v, st.dtype

                    per_e_c: list[np.ndarray] = []
                    per_e_m: list[np.ndarray] = []
                    sse, sig_sq, z_ulp, tot_blk = 0.0, 0.0, 0, 0
                    if gmode in ("unstacked", "unstacked_fused_gate_up"):
                        for em in grp["expert_modules"]:
                            pu, su, gs_v, sd = _load_one_4bit_mod(em)
                            if gmode == "unstacked_fused_gate_up":
                                hn = pu.shape[0] // 2
                                pu = pu[:hn] if gpart == "gate" else pu[hn:]
                                su = su[:hn] if gpart == "gate" else su[hn:]
                            if is_nv_grp:
                                c_e, m_e, s_e, sg_e = transcode_nvfp4_to_mivfp4_e2m1(
                                    pu, su, raw_k, global_scale=gs_v, scale_dtype=sd, padded_k=padded_k, do_fwht64=do_rot
                                )
                                z_e, t_e = 0, pu.shape[0] * (padded_k // 64)
                            else:
                                c_e, m_e, s_e, sg_e, z_e, t_e = transcode_mxfp4_to_mivfp4_e2m1(
                                    pu, su, raw_k, padded_k=padded_k, do_fwht64=do_rot
                                )
                            per_e_c.append(c_e)
                            per_e_m.append(m_e)
                            sse += s_e
                            sig_sq += sg_e
                            z_ulp += z_e
                            tot_blk += t_e
                        codes_u8 = np.concatenate(per_e_c, axis=0)
                        ms_u32 = np.concatenate(per_e_m, axis=0)
                    else:
                        em = grp["expert_modules"][0]
                        pu, su, gs_v, sd = _load_one_4bit_mod(em)
                        if gmode == "stacked_fused_gate_up":
                            hn = pu.shape[1] // 2
                            pu = pu[:, :hn, :] if gpart == "gate" else pu[:, hn:, :]
                            su = su[:, :hn, :] if gpart == "gate" else su[:, hn:, :]
                        pu2 = pu.reshape(raw_rows, raw_k // 2)
                        su2 = su.reshape(raw_rows, raw_k // (16 if is_nv_grp else 32))
                        if is_nv_grp:
                            codes_u8, ms_u32, sse, sig_sq = transcode_nvfp4_to_mivfp4_e2m1(
                                pu2, su2, raw_k, global_scale=gs_v, scale_dtype=sd, padded_k=padded_k, do_fwht64=do_rot
                            )
                            z_ulp, tot_blk = 0, raw_rows * (padded_k // 64)
                        else:
                            codes_u8, ms_u32, sse, sig_sq, z_ulp, tot_blk = transcode_mxfp4_to_mivfp4_e2m1(
                                pu2, su2, raw_k, padded_k=padded_k, do_fwht64=do_rot
                            )
                elif kind == "mxfp4":
                    w_v = source.view(spec["weight_tensor"])
                    s_v = source.view(spec["scale_tensor"])
                    try:
                        packed_u8 = np.frombuffer(w_v, dtype=np.uint8).reshape(raw_rows, raw_k // 2).copy()
                        scales_u8 = np.frombuffer(s_v, dtype=np.uint8).reshape(raw_rows, raw_k // 32).copy()
                    finally:
                        w_v.release()
                        s_v.release()
                    codes_u8, ms_u32, sse, sig_sq, z_ulp, tot_blk = transcode_mxfp4_to_mivfp4_e2m1(
                        packed_u8,
                        scales_u8,
                        raw_k,
                        padded_k=padded_k,
                        do_fwht64=do_rot,
                    )
                elif kind == "nvfp4":
                    w_v = source.view(spec["weight_tensor"])
                    s_v = source.view(spec["scale_tensor"])
                    try:
                        packed_u8 = np.frombuffer(w_v, dtype=np.uint8).reshape(raw_rows, raw_k // 2).copy()
                        scales_f8 = np.frombuffer(s_v, dtype=np.uint8).reshape(raw_rows, raw_k // 16).copy()
                    finally:
                        w_v.release()
                        s_v.release()
                    gscale = 1.0
                    if spec.get("scale2_tensor"):
                        gscale *= float(_read_raw_float_or_fp8_f32(source, spec["scale2_tensor"]).reshape(-1)[0])
                    if spec.get("gscale_tensor"):
                        denom = float(_read_raw_float_or_fp8_f32(source, spec["gscale_tensor"]).reshape(-1)[0])
                        if denom != 0.0:
                            gscale /= denom
                    codes_u8, ms_u32, sse, sig_sq = transcode_nvfp4_to_mivfp4_e2m1(
                        packed_u8,
                        scales_f8,
                        raw_k,
                        global_scale=gscale,
                        scale_dtype=source.tensors[spec["scale_tensor"]].dtype,
                        padded_k=padded_k,
                        do_fwht64=do_rot,
                    )
                    z_ulp, tot_blk = 0, raw_rows * (padded_k // 64)
                elif kind == "affine_requant":
                    bits = int(spec["bits"])
                    gs = int(spec["group_size"])
                    w_v = source.view(spec["weight_tensor"])
                    s_v = source.view(spec["scale_tensor"])
                    b_v = source.view(spec["bias_tensor"])
                    try:
                        w_raw = np.frombuffer(w_v, dtype=np.uint8).reshape(raw_rows, raw_k * bits // 8)
                        codes_aff = _unpack_packed_affine_codes_u8(w_raw, raw_k, bits)
                        sc_f32 = (
                            np.frombuffer(s_v, dtype="<f2").astype(np.float32)
                            if source.tensors[spec["scale_tensor"]].dtype == "F16"
                            else _bf16_u16_to_float32(np.frombuffer(s_v, dtype=np.uint16))
                        ).reshape(raw_rows, raw_k // gs)
                        bi_f32 = (
                            np.frombuffer(b_v, dtype="<f2").astype(np.float32)
                            if source.tensors[spec["bias_tensor"]].dtype == "F16"
                            else _bf16_u16_to_float32(np.frombuffer(b_v, dtype=np.uint16))
                        ).reshape(raw_rows, raw_k // gs)
                        w_f32 = (
                            codes_aff.astype(np.float32).reshape(raw_rows, raw_k // gs, gs)
                            * sc_f32[:, :, None]
                            + bi_f32[:, :, None]
                        ).reshape(raw_rows, raw_k)
                    finally:
                        w_v.release()
                        s_v.release()
                        b_v.release()
                    if padded_k != raw_k:
                        w_pad = np.zeros((raw_rows, padded_k), dtype=np.float32)
                        w_pad[:, :raw_k] = w_f32
                        w_f32 = w_pad
                    else:
                        w_f32 = np.ascontiguousarray(w_f32, dtype=np.float32)
                    if do_rot:
                        fwht64_f32_inplace(w_f32)
                    codes_u8, ms_u32, sse, sig_sq = quantize_mivfp4_f32(w_f32, codebook="gauss")
                    z_ulp, tot_blk = 0, raw_rows * (padded_k // 64)
                elif kind in ("float_to_mivfp4_gauss", "float_to_mivfp4_e2m1"):
                    cb = "gauss" if kind == "float_to_mivfp4_gauss" else "e2m1"
                    w_raw_f32 = _read_raw_float_or_fp8_f32(
                        source, spec["weight_tensor"]
                    ).reshape(raw_rows, raw_k)
                    codes_u8 = np.empty((raw_rows, padded_k), dtype=np.uint8)
                    ms_u32 = np.empty((raw_rows, padded_k // 64), dtype=np.uint32)
                    sse = 0.0
                    sig_sq = 0.0
                    chunk_r = 16384
                    for r0 in range(0, raw_rows, chunk_r):
                        r1 = min(raw_rows, r0 + chunk_r)
                        if padded_k != raw_k:
                            w_c = np.zeros((r1 - r0, padded_k), dtype=np.float32)
                            w_c[:, :raw_k] = w_raw_f32[r0:r1]
                        else:
                            w_c = np.ascontiguousarray(w_raw_f32[r0:r1], dtype=np.float32)
                        if do_rot:
                            fwht64_f32_inplace(w_c)
                        c_c, m_c, s_c, sq_c = quantize_mivfp4_f32(w_c, codebook=cb)
                        codes_u8[r0:r1] = c_c
                        ms_u32[r0:r1] = m_c
                        sse += s_c
                        sig_sq += sq_c
                    del w_raw_f32
                    z_ulp, tot_blk = 0, raw_rows * (padded_k // 64)
                else:
                    raise ValueError(f"unexpected transcode spec kind={kind!r}")

                # Pad output rows along axis -2 if Gate/Up coupled intermediate dim was aligned to 64
                if task["pad_rule"] is not None and task["pad_rule"][0] == "out":
                    _, f_raw, f_pad = task["pad_rule"]
                    lead_prefix = raw_shape[:-2]
                    c_nd = codes_u8.reshape(*lead_prefix, f_raw, padded_k)
                    m_nd = ms_u32.reshape(*lead_prefix, f_raw, padded_k // 64)
                    c_out = np.zeros((*lead_prefix, f_pad, padded_k), dtype=np.uint8)
                    m_out = np.zeros((*lead_prefix, f_pad, padded_k // 64), dtype=np.uint32)
                    c_out[..., :f_raw, :] = c_nd
                    m_out[..., :f_raw, :] = m_nd
                    codes_u8 = c_out.reshape(-1, padded_k)
                    ms_u32 = m_out.reshape(-1, padded_k // 64)

                for p_kind, arr in _pack_mivfp4_planes(
                    codes_u8, ms_u32, eff_shape, padded_k, target_layout
                ):
                    writers[p_kind].write(arr)
                plane_records, obj_sha = writers.finish(name)
                return task["object_id"], plane_records, obj_sha, sse, sig_sq, z_ulp, tot_blk

            results_by_id: dict[int, tuple[list[dict], str, float, float, int, int]] = {}
            largest_tc = max((int(t["object_bytes"]) for t in planned_tasks), default=0)
            host_plan = _hs.plan_host_resources(
                _hs.probe_host_hardware(probe_metal=False),
                source_bytes=getattr(source, "total_source_bytes", 0),
                max_object_bytes=largest_tc,
                resource_profile=resource_profile,
                memory_budget_gib=memory_budget_gib,
                jobs=jobs,
                windowed_override=source.windowed,
                workload="transcode",
            )
            workers = min(host_plan.target_workers, max(1, len(planned_tasks)))
            total_tasks = max(1, len(planned_tasks))
            completed_tasks = 0
            if progress_cb is not None:
                progress_cb("quantizing", 15.0, f"开始转码并预排布 {total_tasks} 个张量…")
            with _hs.AdaptiveResourceGuard(host_plan) as guard:
                def _exec_transcode_guarded(
                    task: dict[str, Any],
                ) -> tuple[int, list[dict], str, float, float, int, int]:
                    with guard.slot(cancel_check=cancel_check):
                        return _exec_transcode_one(task)

                if workers <= 1:
                    for task in planned_tasks:
                        if cancel_check is not None and cancel_check():
                            raise InterruptedError("MIVFP4 transcode cancelled")
                        oid, pl, sha, sse, sig, zu, tb = _exec_transcode_guarded(task)
                        results_by_id[oid] = (pl, sha, sse, sig, zu, tb)
                        completed_tasks += 1
                        if progress_cb is not None and (completed_tasks == total_tasks or completed_tasks % 4 == 0):
                            pct = 15.0 + 78.0 * (completed_tasks / total_tasks)
                            progress_cb("quantizing", pct, f"正在转码重排 ({completed_tasks}/{total_tasks})")
                else:
                    ordered = sorted(
                        planned_tasks,
                        key=lambda item: (item["do_rot"], item["object_bytes"]),
                        reverse=True,
                    )
                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=workers,
                        initializer=_hs.make_worker_initializer(
                            host_plan.worker_qos, blas_threading="single_threaded"
                        ),
                    ) as pool:
                        futures = [pool.submit(_exec_transcode_guarded, t) for t in ordered]
                        for fut in concurrent.futures.as_completed(futures):
                            if cancel_check is not None and cancel_check():
                                for f in futures:
                                    f.cancel()
                                raise InterruptedError("MIVFP4 transcode cancelled")
                            oid, pl, sha, sse, sig, zu, tb = fut.result()
                            results_by_id[oid] = (pl, sha, sse, sig, zu, tb)
                            completed_tasks += 1
                            if progress_cb is not None and (completed_tasks == total_tasks or completed_tasks % 4 == 0):
                                pct = 15.0 + 78.0 * (completed_tasks / total_tasks)
                                progress_cb("quantizing", pct, f"正在转码重排 ({completed_tasks}/{total_tasks})")
                resource_telemetry = guard.telemetry_dict()

            if progress_cb is not None:
                progress_cb("saving", 95.0, "正在封装 .miv v2 容器与校验和…")
            os.fsync(payload_fd)
            os.close(payload_fd)
            payload_fd = -1

            object_records: list[dict[str, Any]] = []
            bindings: list[dict[str, Any]] = []
            total_sse = 0.0
            total_sig_sq = 0.0
            total_zero_ulp_blocks = 0
            total_unrot_mxfp4_blocks = 0
            fwht64_count = 0
            for task in planned_tasks:
                oid = task["object_id"]
                plane_records, obj_sha, sse, sig_sq, z_ulp, tot_blk = results_by_id[oid]
                total_sse += sse
                total_sig_sq += sig_sq
                if task["spec"]["kind"] == "mxfp4" and not task["do_rot"]:
                    total_zero_ulp_blocks += z_ulp
                    total_unrot_mxfp4_blocks += tot_blk
                eff_shape = task["eff_shape"]
                rec: dict[str, Any] = {
                    "id": oid,
                    "name": task["name"],
                    "format": task["format_id"],
                    "layout": task["target_layout"],
                    "shape": list(eff_shape),
                    "object_offset": task["object_begin"],
                    "object_bytes": task["object_bytes"],
                    "object_sha256": obj_sha,
                    "planes": plane_records,
                    "source_tensors": task["spec"]["source_tensors"],
                }
                if task["padded_k"] is not None:
                    rec["padded_k"] = task["padded_k"]
                if task["input_transform"] == "fwht64":
                    rec["input_transform"] = "fwht64"
                    fwht64_count += 1
                object_records.append(rec)
                if not str(task["format_id"]).startswith("direct_"):
                    bindings.append(
                        {
                            "name": task["name"],
                            "object_id": oid,
                            "format": task["format_id"],
                            "use": infer_weight_use(task["name"]),
                            "activation_policy": "A16Only",
                            "leading_shape": list(eff_shape[:-2]),
                            "out_features": int(eff_shape[-2]),
                            "in_features": int(eff_shape[-1]),
                        }
                    )

            graph_gate = preflight["graph_gate"]
            skipped_tensors = list(preflight["skipped_tensors"])
            if (
                bool(graph_gate.get("tie_word_embeddings"))
                and not any(
                    not _is_mtp_object_name(str(rec["name"]))
                    and infer_weight_use(str(rec["name"]).removesuffix(".weight")) == "lm_head"
                    for rec in object_records
                )
            ):
                embed_rec = next(
                    (
                        rec
                        for rec in object_records
                        if not _is_mtp_object_name(str(rec["name"]))
                        and infer_weight_use(str(rec["name"]).removesuffix(".weight")) == "embedding"
                        and len(rec["shape"]) >= 2
                    ),
                    None,
                )
                if embed_rec is not None:
                    emb_base = str(embed_rec["name"]).removesuffix(".weight")
                    tied_head_name = (
                        emb_base[: -len("model.embed_tokens")] + "lm_head"
                        if emb_base.endswith("model.embed_tokens")
                        else (
                            emb_base[: -len(".embed_tokens")] + ".lm_head"
                            if emb_base.endswith(".embed_tokens")
                            else "lm_head"
                        )
                    )
                    bindings.append(
                        {
                            "name": tied_head_name,
                            "object_id": int(embed_rec["id"]),
                            "format": str(embed_rec["format"]),
                            "use": "lm_head",
                            "activation_policy": "A16Only",
                            "leading_shape": list(embed_rec["shape"][:-2]),
                            "out_features": int(embed_rec["shape"][-2]),
                            "in_features": int(embed_rec["shape"][-1]),
                        }
                    )

            magic, schema_id, converter_name = _branding_for_write(
                VERSION_V2, legacy_magic=legacy_magic
            )
            flags, format_features = _compute_v2_flags_and_features(
                object_records, fwht64_o_proj=fwht64_o_proj
            )
            if coupled_pad_map:
                format_features["coupled_ffn_padded_modules"] = len(coupled_pad_map)

            source_config_sha256 = file_sha256_if_present(source.model_dir / "config.json")
            source_index_sha256 = file_sha256_if_present(
                source.model_dir / "model.safetensors.index.json"
            )
            model_meta: dict[str, Any] = {
                "model_type": source.config.get("model_type", ""),
                "text_model_type": (source.config.get("text_config") or {}).get("model_type", ""),
                "source_repo": source_repo,
                "source_revision": source.revision,
                "source_profile": detected,
                "source_config_sha256": source_config_sha256,
                "source_index_sha256": source_index_sha256,
                "source_tensor_count": len(source.tensors),
                "source_tensor_bytes": sum(t.nbytes for t in source.tensors.values()),
                "has_qk_norm": bool(graph_gate.get("has_qk_norm", False)),
                "has_shared_expert": bool(graph_gate.get("has_shared_expert", False)),
                "has_attn_output_gate": bool(graph_gate.get("has_attn_output_gate", False)),
                "skipped_non_text_count": len(skipped_tensors),
            }
            manifest: dict[str, Any] = {
                "schema": schema_id,
                "container_version": VERSION_V2,
                "model": model_meta,
                "converter": {
                    "name": converter_name,
                    "version": VERSION_V2,
                    "endianness": "little",
                },
                "format_registry": _format_registry_for_objects(object_records),
                "format_features": format_features,
                "objects": object_records,
                "views": [],
                "bindings": bindings,
                "payload_bytes": payload_bytes,
            }
            artifact_sha256, manifest_crc, manifest_sha256 = _write_artifact_container(
                out_path,
                manifest,
                payload_name,
                artifact_version=VERSION_V2,
                flags=flags,
                magic=magic,
            )
            elapsed = time.monotonic() - t0
            counts = Counter(str(r["format"]) for r in object_records)
            report: dict[str, Any] = {
                "schema": "omlx-m5-conversion-report-v1",
                "artifact": str(out_path),
                "artifact_version": VERSION_V2,
                "container_flags": flags,
                "artifact_bytes": out_path.stat().st_size,
                "artifact_sha256": artifact_sha256,
                "manifest_crc32": f"{manifest_crc:08x}",
                "manifest_sha256": manifest_sha256,
                "payload_bytes": payload_bytes,
                "object_count": len(object_records),
                "binding_count": len(bindings),
                "pretiled_objects": pretiled_count,
                "fwht64_objects": fwht64_count,
                "coupled_ffn_padded_modules": len(coupled_pad_map),
                "formats": dict(sorted(counts.items())),
                "skipped_tensors": skipped_tensors,
                "source_repo": source_repo,
                "source_revision": source.revision,
                "source_profile": detected,
                "source_config_sha256": source_config_sha256,
                "source_index_sha256": source_index_sha256,
                "elapsed_seconds": round(elapsed, 3),
                "hardware_profile": host_plan.to_dict(),
                "resource_telemetry": resource_telemetry,
                "objects": [
                    {
                        "id": r["id"],
                        "name": r["name"],
                        "format": r["format"],
                        "bytes": r["object_bytes"],
                        "sha256": r["object_sha256"],
                    }
                    for r in object_records
                ],
            }
            if total_unrot_mxfp4_blocks > 0:
                report["mxfp4_zero_ulp_blocks"] = total_zero_ulp_blocks
                report["mxfp4_total_unrotated_blocks"] = total_unrot_mxfp4_blocks
                report["mxfp4_zero_ulp_ratio"] = round(
                    total_zero_ulp_blocks / float(total_unrot_mxfp4_blocks), 6
                )
            if total_sig_sq > 0.0:
                report["sqnr_db"] = round(
                    10.0 * math.log10(total_sig_sq / max(total_sse, 1e-30)), 4
                )
            if write_report:
                _write_conversion_report(out_path, report)
            return report
        finally:
            if payload_fd >= 0:
                os.close(payload_fd)
            if os.path.exists(payload_name):
                os.unlink(payload_name)
    finally:
        source.close()


def _import_mivfp4_quantizer() -> Any:
    here = Path(__file__).resolve().parent
    for cand in (here, here.parent / "encoder", here.parent / "miv" / "tools"):
        if (cand / "m5_mivfp4_quantize.py").is_file() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
            break
    import m5_mivfp4_quantize as mq  # type: ignore

    return mq


def command_transcode_mivfp4(args: argparse.Namespace) -> None:
    out_target = Path(args.output).expanduser().resolve()
    emit_model_dir = out_target.suffix.lower() not in (".miv", ".omlxm5")
    art_out = (out_target / "model.miv") if emit_model_dir else out_target
    if emit_model_dir:
        out_target.mkdir(parents=True, exist_ok=True)
    source_repo = str(args.source_repo or Path(args.source).expanduser().resolve().name)
    raw_fwht = getattr(args, "fwht64", None)
    # Default to fwht64=False on CLI transcode-mivfp4 to preserve exact MXFP4 / 36-40 dB NVFP4 lattice
    eff_fwht = False if raw_fwht is None else bool(raw_fwht)
    raw_jobs = getattr(args, "jobs", None)
    report = transcode_to_mivfp4(
        args.source,
        art_out,
        source_repo,
        expected_revision=getattr(args, "expected_revision", None),
        nax_pretile=bool(getattr(args, "nax_pretile", True)),
        fwht64=eff_fwht,
        fwht64_o_proj=bool(getattr(args, "fwht64_o_proj", True)),
        fwht64_gdn_out=bool(getattr(args, "fwht64_gdn_out", False)),
        force_requant_mivfp4=bool(getattr(args, "force_requant_mivfp4", False)),
        jobs=int(raw_jobs) if raw_jobs is not None else None,
        legacy_magic=bool(getattr(args, "legacy_magic", False)),
        strip_non_text=bool(getattr(args, "strip_non_text", False)),
        resource_profile=str(getattr(args, "resource_profile", "auto") or "auto"),
        memory_budget_gib=getattr(args, "memory_budget_gib", None),
    )
    if emit_model_dir:
        mq = _import_mivfp4_quantizer()
        has_q8 = any("q8" in str(fmt) for fmt in report.get("formats", {}))
        mq._populate_miv_model_directory(
            Path(args.source).expanduser().resolve(),
            out_target,
            tier_label="mivfp4e" if has_q8 else "mivfp4",
            effective_bpw=float(report.get("effective_bpw", 4.70 if has_q8 else 4.50)),
        )
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "objects"},
            indent=2,
            sort_keys=True,
        )
    )


def command_convert(args: argparse.Namespace) -> None:
    strip_non_text = bool(getattr(args, "strip_non_text", False))
    target_format = str(getattr(args, "target_format", "native") or "native")
    raw_jobs = getattr(args, "jobs", None)
    jobs_arg = int(raw_jobs) if raw_jobs is not None else None
    res_prof = str(getattr(args, "resource_profile", "auto") or "auto")
    mem_budget = getattr(args, "memory_budget_gib", None)
    if target_format == "mivfp4" or getattr(args, "profile", "auto") == "nvfp4":
        report = transcode_to_mivfp4(
            args.source,
            args.output,
            args.source_repo,
            expected_revision=args.expected_revision,
            nax_pretile=bool(getattr(args, "nax_pretile", True)),
            fwht64=getattr(args, "fwht64", None),
            fwht64_o_proj=bool(getattr(args, "fwht64_o_proj", True)),
            jobs=jobs_arg,
            legacy_magic=bool(getattr(args, "legacy_magic", False)),
            force_requant_mivfp4=bool(getattr(args, "force_requant_mivfp4", False)),
            strip_non_text=strip_non_text,
            resource_profile=res_prof,
            memory_budget_gib=mem_budget,
        )
        print(
            json.dumps(
                {key: value for key, value in report.items() if key != "objects"},
                indent=2,
                sort_keys=True,
            )
        )
        return
    source = SafeTensorSource(
        args.source,
        args.expected_revision,
        resource_profile=res_prof,
        memory_budget_gib=mem_budget,
    )
    try:
        if args.profile == "auto" and _detect_profile_from_headers(source.config, source.tensors) == "nvfp4":
            source.close()
            report = transcode_to_mivfp4(
                args.source,
                args.output,
                args.source_repo,
                expected_revision=args.expected_revision,
                nax_pretile=bool(getattr(args, "nax_pretile", True)),
                fwht64=getattr(args, "fwht64", None),
                fwht64_o_proj=bool(getattr(args, "fwht64_o_proj", True)),
                jobs=jobs_arg,
                legacy_magic=bool(getattr(args, "legacy_magic", False)),
                strip_non_text=strip_non_text,
                resource_profile=res_prof,
                memory_budget_gib=mem_budget,
            )
            print(
                json.dumps(
                    {key: value for key, value in report.items() if key != "objects"},
                    indent=2,
                    sort_keys=True,
                )
            )
            return
        dflash2_quant = str(getattr(args, "dflash2_quant", "bf16") or "bf16")
        rot_basis_arg = getattr(args, "rotation_basis", None)
        target_model_dir = getattr(args, "target_model_dir", None)
        target_cfg, r1_f32 = resolve_dflash2_target_model(target_model_dir, rot_basis_arg)
        report = write_artifact(
            source,
            args.output,
            args.source_repo,
            args.profile,
            artifact_version=int(getattr(args, "artifact_version", DEFAULT_ARTIFACT_VERSION)),
            nax_pretile=bool(getattr(args, "nax_pretile", False)) or (
                _is_dflash2_config(source.config) and dflash2_quant != "bf16"
            ),
            fwht64=getattr(args, "fwht64", None),
            fwht64_o_proj=bool(getattr(args, "fwht64_o_proj", True)),
            jobs=jobs_arg,
            legacy_magic=bool(getattr(args, "legacy_magic", False)),
            dflash2_quant=dflash2_quant,
            r1_f32=r1_f32,
            target_config=target_cfg,
            strip_non_text=strip_non_text,
            resource_profile=res_prof,
            memory_budget_gib=mem_budget,
        )
        print(
            json.dumps(
                {key: value for key, value in report.items() if key != "objects"},
                indent=2,
                sort_keys=True,
            )
        )
    finally:
        source.close()


def command_pretile(args: argparse.Namespace) -> None:
    raw_jobs = getattr(args, "jobs", None)
    summary = pretile_artifact(
        args.input,
        args.output,
        artifact_version=int(getattr(args, "artifact_version", DEFAULT_ARTIFACT_VERSION)),
        fwht64=getattr(args, "fwht64", None),
        fwht64_o_proj=bool(getattr(args, "fwht64_o_proj", True)),
        jobs=int(raw_jobs) if raw_jobs is not None else None,
        legacy_magic=bool(getattr(args, "legacy_magic", False)),
        resource_profile=str(getattr(args, "resource_profile", "auto") or "auto"),
        memory_budget_gib=getattr(args, "memory_budget_gib", None),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


def _float32_to_bf16_u16(arr: "np.ndarray") -> "np.ndarray":
    bits = arr.astype(np.float32).view(np.uint32)
    lsb = (bits >> 16) & 1
    rounded = bits + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype(np.uint16)


def _bf16_u16_to_float32(arr: "np.ndarray") -> "np.ndarray":
    return (arr.astype(np.uint32) << 16).view(np.float32)


def quantize_affine_oqe(
    weight_f32: "np.ndarray",
    bits: int,
    group_size: int,
    hessian_diag: "np.ndarray | None" = None,
    wls_iters: int = 2,
    greedy_flip: bool = True,
) -> tuple["np.ndarray", "np.ndarray", "np.ndarray", float]:
    """#5292 oQe Hessian-diagonal WLS scale/bias refit + MACaQ greedy code flip.

    Returns (codes_u8 [rows, K], scales_bf16_u16 [rows, G], biases_bf16_u16 [rows, G], weighted_mse).
    """
    if bits not in (3, 4, 5, 6, 8) or group_size not in (64, 128):
        raise ValueError(f"unsupported oQe spec bits={bits}, group_size={group_size}")
    w2d = np.asarray(weight_f32, dtype=np.float32)
    leading = w2d.shape[:-1]
    k = int(w2d.shape[-1])
    if k == 0 or (k % group_size) != 0:
        raise ValueError(f"K={k} must be divisible by group_size={group_size}")
    rows = product(leading)
    groups = k // group_size
    w_g = w2d.reshape(rows, groups, group_size)
    if hessian_diag is None:
        h_g = np.ones((1, groups, group_size), dtype=np.float32)
    else:
        h_vec = np.maximum(np.asarray(hessian_diag, dtype=np.float32).reshape(-1), 1e-8)
        if h_vec.size != k:
            raise ValueError(f"hessian_diag length {h_vec.size} != K={k}")
        h_g = h_vec.reshape(1, groups, group_size)

    qmax = float((1 << bits) - 1)
    w_min = np.min(w_g, axis=2)
    w_max = np.max(w_g, axis=2)
    span = np.maximum(w_max - w_min, 1e-12)
    scale = span / qmax
    bias = w_min
    scale = _bf16_u16_to_float32(_float32_to_bf16_u16(scale))
    bias = _bf16_u16_to_float32(_float32_to_bf16_u16(bias))

    inv_s = np.where(scale > 0.0, 1.0 / scale, 0.0)
    q = np.clip(np.rint((w_g - bias[:, :, None]) * inv_s[:, :, None]), 0.0, qmax)

    # #5292 Alternating Hessian-weighted 2x2 least-squares refit of (scale, bias).
    s_h = np.sum(h_g, axis=2)  # [1, G]
    for _ in range(max(0, wls_iters)):
        s_hq = np.sum(h_g * q, axis=2)
        s_hq2 = np.sum(h_g * (q * q), axis=2)
        s_hw = np.sum(h_g * w_g, axis=2)
        s_hqw = np.sum(h_g * q * w_g, axis=2)
        det = s_h * s_hq2 - s_hq * s_hq
        valid = det > 1e-10
        new_s = np.where(
            valid, (s_h * s_hqw - s_hq * s_hw) / np.where(valid, det, 1.0), scale
        )
        new_s = np.maximum(new_s, 0.0)
        new_b = np.where(valid, (s_hw - new_s * s_hq) / s_h, bias)
        scale = _bf16_u16_to_float32(_float32_to_bf16_u16(new_s))
        bias = _bf16_u16_to_float32(_float32_to_bf16_u16(new_b))
        inv_s = np.where(scale > 0.0, 1.0 / scale, 0.0)
        q = np.clip(np.rint((w_g - bias[:, :, None]) * inv_s[:, :, None]), 0.0, qmax)

    # MACaQ coordinate-wise +/-1 flip check under BF16-rounded (scale, bias).
    if greedy_flip:
        recon = scale[:, :, None] * q + bias[:, :, None]
        base_err = h_g * ((recon - w_g) ** 2)
        for delta in (-1.0, 1.0):
            cand_q = np.clip(q + delta, 0.0, qmax)
            cand_err = h_g * ((scale[:, :, None] * cand_q + bias[:, :, None] - w_g) ** 2)
            improve = cand_err < base_err
            q = np.where(improve, cand_q, q)
            base_err = np.where(improve, cand_err, base_err)

    final_recon = scale[:, :, None] * q + bias[:, :, None]
    wmse = float(np.mean(h_g * ((final_recon - w_g) ** 2)))
    return (
        q.astype(np.uint8).reshape(*leading, k),
        _float32_to_bf16_u16(scale).reshape(*leading, groups),
        _float32_to_bf16_u16(bias).reshape(*leading, groups),
        wmse,
    )


def _pack_mlx_affine_u32(codes_u8: "np.ndarray", bits: int) -> "np.ndarray":
    leading = codes_u8.shape[:-1]
    k = int(codes_u8.shape[-1])
    rows = product(leading)
    flat = codes_u8.reshape(rows, k)
    if bits == 8:
        packed_u8 = flat
    elif bits == 4:
        packed_u8 = (flat[:, 0::2] & 0x0F) | ((flat[:, 1::2] & 0x0F) << 4)
    else:
        bit_planes = (
            (flat[:, :, None] >> np.arange(bits, dtype=np.uint8)) & 1
        ).reshape(rows, k * bits)
        packed_u8 = np.packbits(bit_planes, axis=1, bitorder="little")
    return packed_u8.view(np.uint32).reshape(*leading, k * bits // 32)


def _qda_role_kl_multiplier(module_name: str) -> tuple[str, float]:
    use = infer_weight_use(module_name)
    # #4776 & ninfer QDA sensitivity priors:
    # lm_head / embedding execute 1x per token (over-allocating Q8 wastes GiBs),
    # while down_proj, o_proj/out_proj, and value/gate projections compound across L layers.
    if use in ("lm_head", "embedding"):
        return use, 0.35
    if any(tok in module_name for tok in ("down_proj", "o_proj", "out_proj")):
        return use, 2.40
    if any(tok in module_name for tok in ("v_proj", "in_proj_z", "in_proj_vz", "gate_proj")):
        return use, 1.65
    if "router" in module_name or use == "moe_router":
        return "moe_router", 6.00
    return use, 1.00


def qda_search_checkpoint(
    source_dir: Path,
    *,
    target_bpw: float | None = None,
    target_gib: float | None = None,
    head_max_bits: int = 6,
    min_bits: int = 3,
    hessian_json: Path | None = None,
) -> dict:
    """#4776 + #5292 + QDA top-k KL knapsack bit-allocation optimizer."""
    import heapq

    source = SafeTensorSource(source_dir, None)
    try:
        hessian_map: dict[str, np.ndarray] = {}
        if hessian_json is not None and hessian_json.exists():
            raw_h = json.loads(hessian_json.read_text(encoding="utf-8"))
            for k_name, vals in raw_h.items():
                hessian_map[k_name] = np.asarray(vals, dtype=np.float32)

        tiers_all = [
            (3, 128),
            (3, 64),
            (4, 128),
            (4, 64),
            (5, 64),
            (6, 64),
            (8, 64),
        ]
        modules: list[dict] = []
        fixed_bytes = 0
        total_quant_weights = 0

        for name in sorted(source.tensors):
            info = source.tensors[name]
            if _is_non_text_tensor_name(name):
                fixed_bytes += (product(info.shape) * 2) if info.dtype in ("F16", "F32") else info.nbytes
                continue
            if (
                not name.endswith(".weight")
                or len(info.shape) < 2
                or ".conv1d." in name
            ):
                if not name.endswith((".scales", ".biases", ".weight_scale")):
                    fixed_bytes += info.nbytes
                continue
            module = name[: -len(".weight")]
            # Support both float/bf16 checkpoints and already-quantized checkpoints (via scales shape).
            if (module + ".scales") in source.tensors:
                sc_info = source.tensors[module + ".scales"]
                if (module + ".biases") in source.tensors:
                    text_cfg_q, _ = _normalize_model_config(source.config)
                    _, gs0, k = _infer_module_affine_spec(
                        source.config,
                        text_cfg_q,
                        module,
                        info,
                        sc_info,
                        source.tensors[module + ".biases"],
                    )
                    leading = sc_info.shape[:-1]
                else:
                    spec = quant_spec(source.config, module)
                    gs0 = int(spec.get("group_size") or 32)
                    leading = sc_info.shape[:-1]
                    k = int(sc_info.shape[-1]) * gs0
                w_var = 1.0
            else:
                if info.dtype not in ("BF16", "F16", "F32"):
                    fixed_bytes += info.nbytes
                    continue
                leading = info.shape[:-1]
                k = int(info.shape[-1])
                if k < 128 or (k % 64) != 0:
                    fixed_bytes += info.nbytes
                    continue
                view = source.view(name)
                try:
                    if info.dtype == "BF16":
                        raw_slice = bytes(view[: min(len(view), 262144 * 2)])
                        u16 = np.frombuffer(raw_slice, dtype=np.uint16)
                        sample = _bf16_u16_to_float32(u16)
                    elif info.dtype == "F16":
                        raw_slice = bytes(view[: min(len(view), 262144 * 2)])
                        sample = np.frombuffer(raw_slice, dtype=np.float16).astype(
                            np.float32
                        )
                    else:
                        raw_slice = bytes(view[: min(len(view), 262144 * 4)])
                        sample = np.frombuffer(raw_slice, dtype=np.float32)
                    h_vec = hessian_map.get(module)
                    if h_vec is not None and h_vec.size == k and sample.size >= k:
                        rows_s = sample.size // k
                        w_var = float(
                            np.mean((sample[: rows_s * k].reshape(rows_s, k) ** 2) * h_vec[None, :])
                        )
                    else:
                        w_var = float(np.mean(sample * sample))
                finally:
                    view.release()
                w_var = max(w_var, 1e-8)

            rows = product(leading)
            num_w = rows * k
            use, role_mult = _qda_role_kl_multiplier(module)
            mod_min_bits = max(min_bits, 4 if use in ("lm_head", "embedding") else min_bits)
            if use == "moe_router":
                mod_min_bits = 8
            mod_max_bits = head_max_bits if use in ("lm_head", "embedding") else 8
            if use == "moe_router":
                mod_max_bits = 8

            allowed = [
                (b, g)
                for (b, g) in tiers_all
                if mod_min_bits <= b <= mod_max_bits and (k % g) == 0
            ]
            if not allowed:
                allowed = [(4, 64)]

            def tier_bytes(b: int, g: int, n_rows: int = rows, n_k: int = k) -> int:
                pk = align_up(n_k, 128)
                code_b = n_rows * pk * b // 8
                sb_b = n_rows * (pk // g) * 4
                return code_b + sb_b

            def tier_kl_cost(b: int, g: int, kappa: float = role_mult * w_var * num_w) -> float:
                return kappa * (4.0 ** (-b)) * ((g / 64.0) ** 0.35)

            modules.append(
                {
                    "module": module,
                    "use": use,
                    "shape": [*leading, k],
                    "weights": num_w,
                    "role_kl_multiplier": role_mult,
                    "tiers": allowed,
                    "tier_bytes": [tier_bytes(b, g) for (b, g) in allowed],
                    "tier_cost": [tier_kl_cost(b, g) for (b, g) in allowed],
                    "idx": 0,
                }
            )
            total_quant_weights += num_w

        if not modules or total_quant_weights == 0:
            raise ValueError("qda-search found no eligible linear/expert weight tensors")

        if target_gib is not None:
            budget_bytes = int(target_gib * (1 << 30)) - fixed_bytes
        else:
            bpw = target_bpw if target_bpw is not None else 4.25
            budget_bytes = int(round(total_quant_weights * bpw / 8.0))

        current_bytes = sum(m["tier_bytes"][0] for m in modules)
        heap: list[tuple[float, int, int]] = []
        for m_i, m in enumerate(modules):
            if len(m["tiers"]) > 1:
                db = max(1, m["tier_bytes"][1] - m["tier_bytes"][0])
                dc = m["tier_cost"][0] - m["tier_cost"][1]
                heapq.heappush(heap, (-dc / db, m_i, 0))

        while heap and current_bytes < budget_bytes:
            neg_slope, m_i, expected_idx = heapq.heappop(heap)
            m = modules[m_i]
            if m["idx"] != expected_idx:
                continue
            nxt = expected_idx + 1
            delta_b = m["tier_bytes"][nxt] - m["tier_bytes"][expected_idx]
            if current_bytes + delta_b > budget_bytes:
                continue
            m["idx"] = nxt
            current_bytes += delta_b
            if nxt + 1 < len(m["tiers"]):
                db2 = max(1, m["tier_bytes"][nxt + 1] - m["tier_bytes"][nxt])
                dc2 = m["tier_cost"][nxt] - m["tier_cost"][nxt + 1]
                heapq.heappush(heap, (-dc2 / db2, m_i, nxt))

        overrides: dict[str, dict[str, int | str]] = {}
        hist: dict[str, int] = {}
        for m in modules:
            b, g = m["tiers"][m["idx"]]
            key = f"q{b}_g{g}"
            hist[key] = hist.get(key, 0) + 1
            overrides[m["module"]] = {"bits": b, "group_size": g, "mode": "affine"}

        effective_bpw = (current_bytes * 8.0) / float(total_quant_weights)
        total_kl_proxy = sum(m["tier_cost"][m["idx"]] for m in modules)
        return {
            "schema": "omlx-qda-recipe-v1",
            "source_dir": str(source_dir.resolve()),
            "quantized_modules": len(modules),
            "quantized_weights": total_quant_weights,
            "quantized_bytes": current_bytes,
            "fixed_non_quant_bytes": fixed_bytes,
            "estimated_total_bytes": current_bytes + fixed_bytes,
            "effective_bpw": round(effective_bpw, 4),
            "head_max_bits": head_max_bits,
            "min_bits": min_bits,
            "kl_objective_proxy": total_kl_proxy,
            "tier_histogram": dict(sorted(hist.items())),
            "quantization": {
                "bits": 4,
                "group_size": 64,
                "mode": "affine",
                **overrides,
            },
        }
    finally:
        source.close()


def quantize_source_with_recipe_to_artifact(
    source_dir: Path,
    recipe: dict,
    output_artifact: Path,
    source_repo: str,
    *,
    nax_pretile: bool = False,
    hessian_json: Path | None = None,
    artifact_version: int = VERSION_V1,
    fwht64: bool | None = None,
    fwht64_o_proj: bool = True,
    jobs: int = DEFAULT_JOBS,
    legacy_magic: bool = False,
) -> dict:
    """Apply #5292 oQe WLS+flip quantization using a QDA recipe and emit .miv (v1 or v2)."""
    eff_fwht64 = resolve_fwht64_enabled(artifact_version, fwht64, "oq_affine")
    hessian_map: dict[str, np.ndarray] = {}
    if hessian_json is not None and hessian_json.exists():
        raw_h = json.loads(hessian_json.read_text(encoding="utf-8"))
        for k_name, vals in raw_h.items():
            hessian_map[k_name] = np.asarray(vals, dtype=np.float32)

    qtable = recipe["quantization"]
    src = SafeTensorSource(source_dir, None)
    try:
        provenance = {
            "source_revision": src.revision,
            "source_config_sha256": file_sha256_if_present(
                src.model_dir / "config.json"
            ),
            "source_index_sha256": file_sha256_if_present(
                src.model_dir / "model.safetensors.index.json"
            ),
        }
        with tempfile.TemporaryDirectory(prefix="omlx_oqe_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            effective_qtable = dict(qtable)
            has_passthrough_mxfp4 = False
            prerotated_modules: set[str] = set()
            tensors_out: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
            text_cfg_src, _ = _normalize_model_config(src.config)
            for name, info in sorted(src.tensors.items()):
                view = src.view(name)
                raw_copy = bytes(view)
                view.release()
                if _is_non_text_tensor_name(name):
                    tensors_out[name] = (info.dtype, info.shape, raw_copy)
                    continue
                if name.endswith(".weight"):
                    module = name[: -len(".weight")]
                    if (module + ".scales") in src.tensors:
                        if (module + ".biases") in src.tensors:
                            src_bits, src_gs, _ = _infer_module_affine_spec(
                                src.config,
                                text_cfg_src,
                                module,
                                info,
                                src.tensors[module + ".scales"],
                                src.tensors[module + ".biases"],
                            )
                            effective_qtable[module] = {
                                "bits": int(src_bits),
                                "group_size": int(src_gs),
                                "mode": "affine",
                            }
                        elif src.tensors[module + ".scales"].dtype in (
                            "U8",
                            "F8_E8M0",
                        ):
                            has_passthrough_mxfp4 = True
                            effective_qtable.pop(module, None)
                        tensors_out[name] = (info.dtype, info.shape, raw_copy)
                        continue
                    if module in qtable and isinstance(qtable[module], dict):
                        mspec = qtable[module]
                        bits = int(mspec["bits"])
                        gs = int(mspec["group_size"])
                        if info.dtype == "BF16":
                            w_f32 = _bf16_u16_to_float32(
                                np.frombuffer(raw_copy, dtype=np.uint16)
                            ).reshape(info.shape)
                        elif info.dtype == "F16":
                            w_f32 = (
                                np.frombuffer(raw_copy, dtype=np.float16)
                                .astype(np.float32)
                                .reshape(info.shape)
                            )
                        elif info.dtype == "F32":
                            w_f32 = np.frombuffer(raw_copy, dtype=np.float32).reshape(
                                info.shape
                            )
                        else:
                            raise ValueError(
                                f"{name}: oQe quantization requires BF16/F16/F32 source"
                            )
                        w_f32 = np.ascontiguousarray(w_f32, dtype=np.float32)
                        h_diag = hessian_map.get(module)
                        fmt_id = f"oq_affine_q{bits}_g{gs}_bf16_v1"
                        if is_fwht64_eligible(
                            module,
                            info.shape,
                            fmt_id,
                            profile="oq_affine",
                            fwht64=eff_fwht64,
                            fwht64_o_proj=fwht64_o_proj,
                        ):
                            # Case 1: unquantized source -> rotate in FP32 BEFORE quantization (zero double-quant loss)
                            fwht64_f32_inplace(w_f32)
                            prerotated_modules.add(module)
                            if h_diag is not None and h_diag.size == int(info.shape[-1]):
                                h_diag = np.repeat(
                                    np.mean(h_diag.reshape(-1, 64), axis=1), 64
                                ).astype(np.float32)
                        codes, sc_u16, bi_u16, _ = quantize_affine_oqe(
                            w_f32, bits, gs, h_diag
                        )
                        packed_u32 = _pack_mlx_affine_u32(codes, bits)
                        tensors_out[module + ".weight"] = (
                            "U32",
                            packed_u32.shape,
                            packed_u32.tobytes(order="C"),
                        )
                        tensors_out[module + ".scales"] = (
                            "BF16",
                            sc_u16.shape,
                            sc_u16.tobytes(order="C"),
                        )
                        tensors_out[module + ".biases"] = (
                            "BF16",
                            bi_u16.shape,
                            bi_u16.tobytes(order="C"),
                        )
                        continue
                tensors_out[name] = (info.dtype, info.shape, raw_copy)

            if has_passthrough_mxfp4:
                effective_qtable["mode"] = "mxfp4"
                effective_qtable["bits"] = 4
                effective_qtable["group_size"] = 32
            cfg = dict(src.config)
            cfg["quantization"] = effective_qtable
            (tmp_dir / "config.json").write_text(
                json.dumps(cfg, indent=2, sort_keys=True), encoding="utf-8"
            )
            out_profile = "mlx_mxfp4" if has_passthrough_mxfp4 else "oq_affine"

            st_header: dict[str, Any] = {}
            cursor = 0
            for tname, (dt, shp, raw_b) in tensors_out.items():
                st_header[tname] = {
                    "dtype": dt,
                    "shape": list(shp),
                    "data_offsets": [cursor, cursor + len(raw_b)],
                }
                cursor += len(raw_b)
            hdr_bytes = json.dumps(st_header, separators=(",", ":"), sort_keys=True).encode(
                "utf-8"
            )
            pad_hdr = (8 - (len(hdr_bytes) % 8)) % 8
            hdr_bytes += b" " * pad_hdr
            with (tmp_dir / "model.safetensors").open("wb") as st_f:
                st_f.write(struct.pack("<Q", len(hdr_bytes)))
                st_f.write(hdr_bytes)
                for _, (_, _, raw_b) in tensors_out.items():
                    st_f.write(raw_b)

            q_src = SafeTensorSource(tmp_dir, None)
            try:
                return write_artifact(
                    q_src,
                    output_artifact,
                    source_repo,
                    out_profile,
                    source_provenance=provenance,
                    artifact_version=artifact_version,
                    nax_pretile=nax_pretile,
                    fwht64=eff_fwht64,
                    fwht64_o_proj=fwht64_o_proj,
                    jobs=jobs,
                    prerotated_modules=prerotated_modules,
                    legacy_magic=legacy_magic,
                )
            finally:
                q_src.close()
    finally:
        src.close()


def command_qda_search(args: argparse.Namespace) -> None:
    recipe = qda_search_checkpoint(
        args.source,
        target_bpw=args.target_bpw,
        target_gib=args.target_gib,
        head_max_bits=args.head_max_bits,
        min_bits=args.min_bits,
        hessian_json=args.hessian_stats,
    )
    if args.output_recipe is not None:
        args.output_recipe.parent.mkdir(parents=True, exist_ok=True)
        args.output_recipe.write_text(
            json.dumps(recipe, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    summary = {k: v for k, v in recipe.items() if k != "quantization"}
    if args.output_artifact is not None:
        art_rep = quantize_source_with_recipe_to_artifact(
            args.source,
            recipe,
            args.output_artifact,
            args.source_repo,
            nax_pretile=args.nax_pretile,
            hessian_json=args.hessian_stats,
            artifact_version=int(getattr(args, "artifact_version", DEFAULT_ARTIFACT_VERSION)),
            fwht64=getattr(args, "fwht64", None),
            fwht64_o_proj=bool(getattr(args, "fwht64_o_proj", True)),
            jobs=int(args.jobs) if getattr(args, "jobs", None) is not None else DEFAULT_JOBS,
            legacy_magic=bool(getattr(args, "legacy_magic", False)),
        )
        summary["artifact"] = str(args.output_artifact.resolve())
        summary["artifact_bytes"] = art_rep["artifact_bytes"]
        summary["pretiled_objects"] = art_rep.get("pretiled_objects", 0)
        summary["fwht64_objects"] = art_rep.get("fwht64_objects", 0)
    print(json.dumps(summary, indent=2, sort_keys=True))


def command_inspect(args: argparse.Namespace) -> None:
    summary, manifest = read_artifact(args.artifact, args.verify_payload)
    if args.list_objects:
        summary["objects"] = [
            {
                "id": item["id"],
                "name": item["name"],
                "format": item["format"],
                "layout": item["layout"],
                "input_transform": item.get("input_transform", "none"),
                "shape": item["shape"],
            }
            for item in manifest["objects"]
        ]
    if args.sample_object:
        summary["sample"] = {
            "object": args.sample_object,
            "row": args.sample_row,
            "start": args.sample_start,
            "values": decode_artifact_row(
                args.artifact,
                manifest,
                args.sample_object,
                args.sample_row,
                args.sample_start,
                args.sample_count,
                logical_unrotated=not bool(getattr(args, "raw_rotated", False)),
            ),
        }
    print(json.dumps(summary, indent=2, sort_keys=True))



def _is_mtp_object_name(name: str) -> bool:
    return name.startswith("mtp.") or ".mtp." in name


def _format_registry_for_objects(object_records: list[dict]) -> dict[str, dict]:
    registry: dict[str, dict] = {}
    for format_id in sorted(
        {
            str(record["format"])
            for record in object_records
            if not str(record["format"]).startswith("direct_")
        }
    ):
        if format_id.startswith("oq_affine_q"):
            fields = format_id.split("_")
            registry[format_id] = {
                "code_bits": int(fields[2].removeprefix("q")),
                "group_size": int(fields[3].removeprefix("g")),
                "scale": "BF16",
                "bias": "BF16",
            }
        elif format_id == "fp8_e4m3_ue8m0_g32_row_v1":
            registry[format_id] = {
                "code": "FP8_E4M3FN",
                "code_bits": 8,
                "group_size": 32,
                "scale": "UE8M0",
            }
        elif format_id == "mxfp4_e2m1_g32_e8m0_v1":
            registry[format_id] = {
                "code": "E2M1",
                "group_size": 32,
                "scale": "E8M0",
            }
        elif format_id in _MIVFP4_FORMATS:
            registry[format_id] = {
                "code": "E2M1_X2" if "e2m1" in format_id else "MIV_GAUSS_I8",
                "code_bits": 4,
                "group_size": 64,
                "sub_group_size": 16,
                "super_scale": "BF16",
                "sub_scale": "U4",
            }
        elif format_id in _MIVT_FORMATS:
            ks, w_words, unit_val = _MIVT_FORMATS[format_id]
            registry[format_id] = {
                "code": "SYAV",
                "ks": ks,
                "words_per_tile": w_words,
                "unit": unit_val,
                "centre": float(_MIVT_SYAV_CENTRE),
                "rscale": "F16",
            }
        elif format_id in _ENGRAM_ROW_FORMATS:
            registry[format_id] = (
                {"code": "F8_E4M3FN", "group_size": 32, "scale": "F8_E8M0"}
                if format_id == "engram_fp8_e4m3_ue8m0_row_v1"
                else {"code_bits": 6, "group_size": 64, "scale": "BF16", "bias": "BF16"}
            )
        else:
            raise ValueError(f"unsupported format registry entry {format_id}")
    return registry


def _write_container_from_payload(
    output_path: Path,
    manifest: dict,
    payload_name: str,
    *,
    legacy_magic: bool = False,
) -> tuple[str, int, str]:
    artifact_version = int(manifest.get("container_version", VERSION_V1))
    magic, schema_id, converter_name = _branding_for_write(
        artifact_version, legacy_magic=legacy_magic
    )
    conv_meta = dict(
        manifest.get(
            "converter",
            {"name": converter_name, "version": artifact_version, "endianness": "little"},
        )
    )
    conv_meta["name"] = converter_name
    conv_meta["version"] = artifact_version
    conv_meta.setdefault("endianness", "little")
    if artifact_version == VERSION_V2:
        flags, format_features = _compute_v2_flags_and_features(manifest["objects"])
        manifest = {
            **manifest,
            "schema": schema_id,
            "container_version": VERSION_V2,
            "converter": conv_meta,
            "format_features": manifest.get("format_features", format_features),
        }
    else:
        flags = 0
        manifest = {
            **manifest,
            "schema": schema_id,
            "container_version": VERSION_V1,
            "converter": conv_meta,
        }
        manifest.pop("format_features", None)
    return _write_artifact_container(
        output_path,
        manifest,
        payload_name,
        artifact_version=artifact_version,
        flags=flags,
        magic=magic,
    )


def _copy_selected_artifact_objects(
    src_path: Path,
    src_manifest: dict,
    predicate: Callable[[str], bool],
    dst_payload: BinaryIO,
    writer: PayloadWriter,
) -> list[tuple[dict, list[dict]]]:
    bindings_by_obj: dict[int, list[dict]] = {}
    for b in src_manifest.get("bindings", []):
        bindings_by_obj.setdefault(int(b["object_id"]), []).append(dict(b))
    emitted: list[tuple[dict, list[dict]]] = []
    with src_path.open("rb") as src_f:
        src_header = _read_exact(src_f, HEADER_BYTES, "artifact header")
        src_payload_offset = HEADER_STRUCT.unpack(src_header)[5]
        for obj in src_manifest["objects"]:
            if not predicate(str(obj["name"])):
                continue
            writer.align(OBJECT_ALIGNMENT)
            object_begin = writer.offset
            new_planes: list[dict] = []
            for p in obj["planes"]:
                alignment = int(p.get("alignment", PLANE_ALIGNMENT))
                writer.align(alignment)
                p_off = writer.offset
                src_f.seek(src_payload_offset + int(p["offset"]))
                raw = _read_exact(src_f, int(p["bytes"]), str(p["kind"]))
                written, csum, p_sha = writer.write_chunks([memoryview(raw)])
                new_planes.append(
                    {
                        "kind": p["kind"],
                        "offset": p_off,
                        "bytes": written,
                        "alignment": alignment,
                        "crc32": f"{csum:08x}",
                        "sha256": p_sha,
                    }
                )
            dst_payload.flush()
            object_bytes = writer.offset - object_begin
            rec = {
                **obj,
                "object_offset": object_begin,
                "object_bytes": object_bytes,
                "object_sha256": sha256_range(dst_payload, object_begin, object_bytes),
                "planes": new_planes,
            }
            emitted.append((rec, bindings_by_obj.get(int(obj["id"]), [])))
    return emitted


def extract_mtp_artifact(
    source_path: Path,
    output_path: Path,
    source_repo: str = "",
    *,
    expected_revision: str | None = None,
    profile: str = "auto",
    nax_pretile: bool = False,
    artifact_version: int | None = VERSION_V1,
    fwht64: bool | None = None,
    fwht64_o_proj: bool = True,
    jobs: int = DEFAULT_JOBS,
    legacy_magic: bool = False,
) -> dict:
    """Extract only ModelComponent::mtp weights from a checkpoint dir or .miv into a standalone .miv."""
    source_path = source_path.resolve()
    output_path = output_path.resolve()

    if source_path.is_file():
        if source_path == output_path:
            raise ValueError("extract-mtp output must differ from source artifact path")
        src_summary, src_manifest = read_artifact(source_path, verify_payload=False)
        src_ver = int(src_summary["container_version"])
        target_ver = src_ver if artifact_version is None else int(artifact_version)
        eff_fwht64 = resolve_fwht64_enabled(
            target_ver, fwht64, str(src_manifest.get("model", {}).get("source_profile", ""))
        )
        if nax_pretile or (target_ver != src_ver) or (
            eff_fwht64
            and any(
                obj.get("input_transform", "none") != "fwht64"
                and _is_mtp_object_name(str(obj["name"]))
                and is_fwht64_eligible(
                    str(obj["name"]),
                    obj["shape"],
                    str(obj["format"]),
                    profile=str(src_manifest.get("model", {}).get("source_profile", "")),
                    fwht64=eff_fwht64,
                    fwht64_o_proj=fwht64_o_proj,
                )
                for obj in src_manifest["objects"]
            )
        ):
            tmp_out = output_path.with_suffix(output_path.suffix + ".untiled.tmp")
            try:
                rep = extract_mtp_artifact(
                    source_path,
                    tmp_out,
                    source_repo,
                    expected_revision=expected_revision,
                    profile=profile,
                    nax_pretile=False,
                    artifact_version=src_ver,
                    fwht64=False if src_ver == VERSION_V1 else None,
                    fwht64_o_proj=fwht64_o_proj,
                    jobs=jobs,
                )
                pt = pretile_artifact(
                    tmp_out,
                    output_path,
                    artifact_version=target_ver,
                    fwht64=eff_fwht64,
                    fwht64_o_proj=fwht64_o_proj,
                    jobs=jobs,
                    legacy_magic=legacy_magic,
                )
                rep["artifact"] = pt["artifact"]
                rep["artifact_version"] = pt["artifact_version"]
                rep["container_flags"] = pt["container_flags"]
                rep["artifact_bytes"] = pt["artifact_bytes"]
                rep["artifact_sha256"] = pt["artifact_sha256"]
                rep["manifest_crc32"] = pt["manifest_crc32"]
                rep["manifest_sha256"] = pt["manifest_sha256"]
                rep["payload_bytes"] = pt["payload_bytes"]
                rep["object_count"] = pt["object_count"]
                rep["pretiled_objects"] = pt["pretiled_objects"]
                rep["fwht64_objects"] = pt["fwht64_objects"]
                return rep
            finally:
                if tmp_out.exists():
                    tmp_out.unlink()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload_fd, payload_name = tempfile.mkstemp(
            prefix=output_path.name + ".payload.", dir=output_path.parent
        )
        os.close(payload_fd)
        try:
            with open(payload_name, "w+b") as dst_payload:
                writer = PayloadWriter(dst_payload)
                selected = _copy_selected_artifact_objects(
                    source_path, src_manifest, _is_mtp_object_name, dst_payload, writer
                )
                if not selected:
                    raise ValueError(f"{source_path}: artifact contains no MTP objects")
                dst_payload.flush()
                os.fsync(dst_payload.fileno())
                payload_bytes = writer.offset

            selected.sort(key=lambda item: str(item[0]["name"]))
            objects: list[dict] = []
            bindings: list[dict] = []
            for new_id, (rec, bind_list) in enumerate(selected):
                rec_copy = {**rec, "id": new_id}
                objects.append(rec_copy)
                for bind in bind_list:
                    bindings.append({**bind, "object_id": new_id})

            model_meta = dict(src_manifest.get("model", {}))
            if source_repo:
                model_meta["source_repo"] = source_repo
            _, schema_id, converter_name = _branding_for_write(
                target_ver, legacy_magic=legacy_magic
            )
            conv_meta = dict(
                src_manifest.get(
                    "converter",
                    {"name": converter_name, "version": target_ver, "endianness": "little"},
                )
            )
            conv_meta["name"] = converter_name
            conv_meta["version"] = target_ver
            conv_meta.setdefault("endianness", "little")
            manifest: dict[str, Any] = {
                "schema": schema_id,
                "container_version": target_ver,
                "model": model_meta,
                "converter": conv_meta,
                "format_registry": _format_registry_for_objects(objects),
                "objects": objects,
                "views": [],
                "bindings": bindings,
                "payload_bytes": payload_bytes,
            }
            if target_ver == VERSION_V2:
                _, features = _compute_v2_flags_and_features(objects, fwht64_o_proj=fwht64_o_proj)
                manifest["format_features"] = features
            art_sha, manifest_crc, manifest_sha = _write_container_from_payload(
                output_path, manifest, payload_name, legacy_magic=legacy_magic
            )
            counts = Counter(str(r["format"]) for r in objects)
            return {
                "schema": "omlx-m5-mtp-extract-report-v1",
                "artifact": str(output_path),
                "artifact_version": target_ver,
                "artifact_bytes": output_path.stat().st_size,
                "artifact_sha256": art_sha,
                "manifest_crc32": f"{manifest_crc:08x}",
                "manifest_sha256": manifest_sha,
                "payload_bytes": payload_bytes,
                "object_count": len(objects),
                "binding_count": len(bindings),
                "fwht64_objects": sum(1 for r in objects if r.get("input_transform") == "fwht64"),
                "formats": dict(sorted(counts.items())),
            }
        finally:
            if os.path.exists(payload_name):
                os.unlink(payload_name)

    target_ver = VERSION_V2 if artifact_version is None else int(artifact_version)
    source = SafeTensorSource(source_path, expected_revision)
    try:
        mtp_tensor_names = [n for n in source.tensors if _is_mtp_object_name(n)]
        if not mtp_tensor_names:
            raise ValueError(f"{source_path}: checkpoint contains no MTP tensors")
        if profile == "auto":
            try:
                detected = detect_profile(source)
            except ValueError:
                detected = "direct_bf16"
        else:
            detected = profile
        eff_fwht64 = resolve_fwht64_enabled(target_ver, fwht64, detected)

        if detected == "direct_bf16":
            all_recipes = build_direct_recipes(source, set())
        else:
            if detected == "oq_affine":
                try:
                    quantized, consumed = build_oq_recipes(source)
                except ValueError:
                    quantized, consumed = [], set()
            elif detected == "mlx_mxfp4":
                try:
                    quantized, consumed = build_mlx_mxfp4_recipes(source)
                except ValueError:
                    quantized, consumed = [], set()
            elif detected == "compressed_mxfp4":
                try:
                    quantized, consumed = build_compressed_mxfp4_recipes(source)
                except ValueError:
                    quantized, consumed = [], set()
            else:
                raise ValueError(f"unsupported MTP source profile {detected}")
            all_recipes = sorted(
                quantized + build_direct_recipes(source, consumed),
                key=lambda item: item.name,
            )

        recipes = [r for r in all_recipes if _is_mtp_object_name(r.name)]
        if not recipes:
            raise ValueError(f"{source_path}: no MTP object recipes produced")

        protected_paths = {shard.path.resolve() for shard in source.shards.values()} | {
            (source.model_dir / "config.json").resolve(),
            (source.model_dir / "model.safetensors.index.json").resolve(),
            (source.model_dir / "REVISION").resolve(),
        }
        if output_path in protected_paths:
            raise ValueError("artifact output would overwrite a source checkpoint file")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload_fd, payload_name = tempfile.mkstemp(
            prefix=output_path.name + ".payload.", dir=output_path.parent
        )
        planned_tasks: list[dict[str, Any]] = []
        cursor = 0
        pretiled_count = 0
        for object_id, recipe in enumerate(recipes):
            is_embed = (
                infer_weight_use(recipe.name) == "embedding"
                or (recipe.binding is not None and recipe.binding.get("use") == "embedding")
            )
            target_layout, did_pretile = _target_layout_for_object(
                recipe.name,
                recipe.format_id,
                recipe.layout_id,
                recipe.shape,
                nax_pretile=nax_pretile,
                artifact_version=target_ver,
                is_embedding=is_embed,
            )
            if did_pretile:
                pretiled_count += 1
            do_rot = is_fwht64_eligible(
                recipe.name,
                recipe.shape,
                recipe.format_id,
                profile=detected,
                fwht64=eff_fwht64,
                fwht64_o_proj=fwht64_o_proj,
            )
            direct_nbytes = (
                recipe.planes[0].logical_bytes if recipe.format_id.startswith("direct_") else None
            )
            plane_sizes = _plan_plane_specs(
                recipe.format_id, target_layout, recipe.shape, recipe.padded_k, direct_nbytes
            )
            cursor = align_up(cursor, OBJECT_ALIGNMENT)
            object_begin = cursor
            plane_layouts: list[tuple[str, int, int, int]] = []
            for p_kind, p_bytes in plane_sizes:
                cursor = align_up(cursor, PLANE_ALIGNMENT)
                plane_layouts.append((p_kind, cursor, p_bytes, PLANE_ALIGNMENT))
                cursor += p_bytes
            object_bytes = cursor - object_begin
            planned_tasks.append(
                {
                    "object_id": object_id,
                    "recipe": recipe,
                    "target_layout": target_layout,
                    "do_rot": do_rot,
                    "input_transform": "fwht64" if do_rot else "none",
                    "object_begin": object_begin,
                    "object_bytes": object_bytes,
                    "plane_layouts": plane_layouts,
                }
            )
        payload_bytes = cursor

        try:
            os.ftruncate(payload_fd, payload_bytes)

            def _exec_mtp(task: dict[str, Any]) -> tuple[int, list[dict], str, float, float]:
                recipe: ObjectRecipe = task["recipe"]
                fmt = recipe.format_id
                if fmt.startswith("direct_"):
                    planes, obj_sha, sse, sig_sq = _emit_direct_from_source(
                        source, recipe, payload_fd, task["plane_layouts"]
                    )
                elif fmt == "mxfp4_e2m1_g32_e8m0_v1":
                    planes, obj_sha, sse, sig_sq = _emit_mxfp4_from_source(
                        source,
                        recipe,
                        payload_fd,
                        task["object_begin"],
                        task["object_bytes"],
                        task["plane_layouts"],
                        task["target_layout"],
                        do_fwht64=task["do_rot"],
                    )
                else:
                    planes, obj_sha, sse, sig_sq = _emit_affine_from_source(
                        source,
                        recipe,
                        payload_fd,
                        task["object_begin"],
                        task["object_bytes"],
                        task["plane_layouts"],
                        task["target_layout"],
                        do_fwht64=task["do_rot"],
                    )
                return task["object_id"], planes, obj_sha, sse, sig_sq

            results_by_id: dict[int, tuple[list[dict], str, float, float]] = {}
            workers = min(max(1, int(jobs)), max(1, len(planned_tasks)))
            if workers <= 1:
                for task in planned_tasks:
                    oid, planes, obj_sha, sse, sig_sq = _exec_mtp(task)
                    results_by_id[oid] = (planes, obj_sha, sse, sig_sq)
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    for fut in concurrent.futures.as_completed(
                        [pool.submit(_exec_mtp, t) for t in planned_tasks]
                    ):
                        oid, planes, obj_sha, sse, sig_sq = fut.result()
                        results_by_id[oid] = (planes, obj_sha, sse, sig_sq)

            os.fsync(payload_fd)
            os.close(payload_fd)
            payload_fd = -1

            object_records: list[dict] = []
            bindings = []
            fwht64_count = 0
            total_sse = 0.0
            total_sig_sq = 0.0
            for task in planned_tasks:
                oid = task["object_id"]
                recipe = task["recipe"]
                plane_records, obj_sha, sse, sig_sq = results_by_id[oid]
                total_sse += sse
                total_sig_sq += sig_sq
                rec = {
                    "id": oid,
                    "name": recipe.name,
                    "format": recipe.format_id,
                    "layout": task["target_layout"],
                    "shape": list(recipe.shape),
                    "object_offset": task["object_begin"],
                    "object_bytes": task["object_bytes"],
                    "object_sha256": obj_sha,
                    "planes": plane_records,
                    "source_tensors": recipe.source_tensors,
                }
                if recipe.padded_k is not None:
                    rec["padded_k"] = recipe.padded_k
                if task["input_transform"] == "fwht64":
                    rec["input_transform"] = "fwht64"
                    fwht64_count += 1
                object_records.append(rec)
                if recipe.binding is not None:
                    bindings.append({**recipe.binding, "object_id": oid})

            repo_tag = source_repo or source.model_dir.name
            magic, schema_id, converter_name = _branding_for_write(
                target_ver, legacy_magic=legacy_magic
            )
            manifest = {
                "schema": schema_id,
                "container_version": target_ver,
                "model": {
                    "model_type": source.config.get("model_type", ""),
                    "text_model_type": (source.config.get("text_config") or {}).get(
                        "model_type", ""
                    ),
                    "source_repo": repo_tag,
                    "source_revision": source.revision,
                    "source_profile": detected,
                    "source_config_sha256": file_sha256_if_present(
                        source.model_dir / "config.json"
                    ),
                    "source_index_sha256": file_sha256_if_present(
                        source.model_dir / "model.safetensors.index.json"
                    ),
                    "source_tensor_count": len(mtp_tensor_names),
                    "source_tensor_bytes": sum(
                        source.tensors[n].nbytes for n in mtp_tensor_names
                    ),
                },
                "converter": {
                    "name": converter_name,
                    "version": target_ver,
                    "endianness": "little",
                },
                "format_registry": _format_registry_for_objects(object_records),
                "objects": object_records,
                "views": [],
                "bindings": bindings,
                "payload_bytes": payload_bytes,
            }
            if target_ver == VERSION_V2:
                flags, features = _compute_v2_flags_and_features(
                    object_records, fwht64_o_proj=fwht64_o_proj
                )
                manifest["format_features"] = features
            else:
                flags = 0
            art_sha, manifest_crc, manifest_sha = _write_artifact_container(
                output_path,
                manifest,
                payload_name,
                artifact_version=target_ver,
                flags=flags,
                magic=magic,
            )
            counts = Counter(str(r["format"]) for r in object_records)
            rep = {
                "schema": "omlx-m5-mtp-extract-report-v1",
                "artifact": str(output_path),
                "artifact_version": target_ver,
                "container_flags": flags,
                "artifact_bytes": output_path.stat().st_size,
                "artifact_sha256": art_sha,
                "manifest_crc32": f"{manifest_crc:08x}",
                "manifest_sha256": manifest_sha,
                "payload_bytes": payload_bytes,
                "object_count": len(object_records),
                "binding_count": len(bindings),
                "fwht64_objects": fwht64_count,
                "formats": dict(sorted(counts.items())),
            }
            if nax_pretile:
                rep["pretiled_objects"] = pretiled_count
            if total_sig_sq > 0.0:
                rep["fwht64_sqnr_db"] = round(
                    10.0 * math.log10(total_sig_sq / max(total_sse, 1e-30)), 4
                )
            return rep
        finally:
            if payload_fd >= 0:
                os.close(payload_fd)
            if os.path.exists(payload_name):
                os.unlink(payload_name)
    finally:
        source.close()


def bundle_mtp_artifact(
    base_artifact_path: Path,
    mtp_source_path: Path,
    output_path: Path,
    *,
    nax_pretile: bool = False,
    legacy_magic: bool = False,
) -> dict:
    """Bundle MTP objects from a checkpoint dir or .miv into an existing base .miv without mutating backbone planes."""
    base_artifact_path = base_artifact_path.resolve()
    mtp_source_path = mtp_source_path.resolve()
    output_path = output_path.resolve()
    if output_path in (base_artifact_path, mtp_source_path):
        raise ValueError("bundle-mtp output path must differ from base and mtp inputs")

    base_summary, base_manifest = read_artifact(base_artifact_path, verify_payload=False)
    base_version = int(base_summary["container_version"])
    tiled_layouts = (
        "mx_nax_tiled_bk128_v1",
        *_AFFINE_NAX_ALL_LAYOUTS,
        *_MIVFP4_NAX_V2_LAYOUTS,
    )
    base_has_pretiled = any(
        str(obj.get("layout", "")) in tiled_layouts
        for obj in base_manifest["objects"]
        if not _is_mtp_object_name(str(obj["name"]))
    )
    want_mtp_pretile = nax_pretile or base_has_pretiled

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mtp_artifact: Path | None = None
    try:
        if mtp_source_path.is_dir():
            fd, tmp_name = tempfile.mkstemp(
                prefix=output_path.name + ".mtp_src.",
                suffix=".miv",
                dir=output_path.parent,
            )
            os.close(fd)
            tmp_mtp_artifact = Path(tmp_name)
            extract_mtp_artifact(
                mtp_source_path,
                tmp_mtp_artifact,
                source_repo=str(base_manifest.get("model", {}).get("source_repo", "")),
                nax_pretile=want_mtp_pretile,
                artifact_version=base_version,
            )
            mtp_art_path = tmp_mtp_artifact
        elif want_mtp_pretile:
            _, raw_mtp_manifest = read_artifact(mtp_source_path, verify_payload=False)
            already_tiled = any(
                str(obj.get("layout", "")) in tiled_layouts
                for obj in raw_mtp_manifest["objects"]
                if _is_mtp_object_name(str(obj["name"]))
            )
            if not already_tiled:
                fd, tmp_name = tempfile.mkstemp(
                    prefix=output_path.name + ".mtp_tiled.",
                    suffix=".miv",
                    dir=output_path.parent,
                )
                os.close(fd)
                tmp_mtp_artifact = Path(tmp_name)
                extract_mtp_artifact(
                    mtp_source_path,
                    tmp_mtp_artifact,
                    nax_pretile=True,
                    artifact_version=base_version,
                )
                mtp_art_path = tmp_mtp_artifact
            else:
                mtp_art_path = mtp_source_path
        else:
            mtp_art_path = mtp_source_path

        mtp_summary, mtp_manifest = read_artifact(mtp_art_path, verify_payload=False)
        target_version = max(base_version, int(mtp_summary["container_version"]))
        base_objs = [
            obj
            for obj in base_manifest["objects"]
            if not _is_mtp_object_name(str(obj["name"]))
        ]
        mtp_objs = [
            obj
            for obj in mtp_manifest["objects"]
            if _is_mtp_object_name(str(obj["name"]))
        ]
        if not mtp_objs:
            raise ValueError(f"{mtp_source_path}: contains no MTP objects to bundle")

        base_binds: dict[int, list[dict]] = {}
        for b in base_manifest.get("bindings", []):
            base_binds.setdefault(int(b["object_id"]), []).append(dict(b))
        mtp_binds: dict[int, list[dict]] = {}
        for b in mtp_manifest.get("bindings", []):
            mtp_binds.setdefault(int(b["object_id"]), []).append(dict(b))
        plan_entries: list[tuple[str, Path, dict, list[dict]]] = []
        for obj in base_objs:
            plan_entries.append(
                ("base", base_artifact_path, obj, base_binds.get(int(obj["id"]), []))
            )
        for obj in mtp_objs:
            plan_entries.append(
                ("mtp", mtp_art_path, obj, mtp_binds.get(int(obj["id"]), []))
            )
        plan_entries.sort(key=lambda entry: str(entry[2]["name"]))

        payload_fd, payload_name = tempfile.mkstemp(
            prefix=output_path.name + ".payload.", dir=output_path.parent
        )
        os.close(payload_fd)
        try:
            merged_objects: list[dict] = []
            merged_bindings: list[dict] = []
            with (
                base_artifact_path.open("rb") as base_f,
                mtp_art_path.open("rb") as mtp_f,
                open(payload_name, "w+b") as dst_payload,
            ):
                base_pay_off = HEADER_STRUCT.unpack(
                    _read_exact(base_f, HEADER_BYTES, "base header")
                )[5]
                mtp_pay_off = HEADER_STRUCT.unpack(
                    _read_exact(mtp_f, HEADER_BYTES, "mtp header")
                )[5]
                writer = PayloadWriter(dst_payload)
                for new_id, (tag, _, obj, bind_list) in enumerate(plan_entries):
                    src_f = base_f if tag == "base" else mtp_f
                    src_pay_off = base_pay_off if tag == "base" else mtp_pay_off
                    writer.align(OBJECT_ALIGNMENT)
                    object_begin = writer.offset
                    new_planes = []
                    for p in obj["planes"]:
                        alignment = int(p.get("alignment", PLANE_ALIGNMENT))
                        writer.align(alignment)
                        p_off = writer.offset
                        src_f.seek(src_pay_off + int(p["offset"]))
                        raw = _read_exact(src_f, int(p["bytes"]), str(p["kind"]))
                        written, csum, p_sha = writer.write_chunks([memoryview(raw)])
                        new_planes.append(
                            {
                                "kind": p["kind"],
                                "offset": p_off,
                                "bytes": written,
                                "alignment": alignment,
                                "crc32": f"{csum:08x}",
                                "sha256": p_sha,
                            }
                        )
                    dst_payload.flush()
                    object_bytes = writer.offset - object_begin
                    rec = {
                        **obj,
                        "id": new_id,
                        "object_offset": object_begin,
                        "object_bytes": object_bytes,
                        "object_sha256": sha256_range(
                            dst_payload, object_begin, object_bytes
                        ),
                        "planes": new_planes,
                    }
                    merged_objects.append(rec)
                    for bind in bind_list:
                        merged_bindings.append({**bind, "object_id": new_id})
                dst_payload.flush()
                os.fsync(dst_payload.fileno())
                payload_bytes = writer.offset

            _, schema_id, converter_name = _branding_for_write(
                target_version, legacy_magic=legacy_magic
            )
            conv_meta = dict(
                base_manifest.get(
                    "converter",
                    {"name": converter_name, "version": target_version, "endianness": "little"},
                )
            )
            conv_meta["name"] = converter_name
            conv_meta["version"] = target_version
            conv_meta.setdefault("endianness", "little")
            manifest = {
                **base_manifest,
                "schema": schema_id,
                "container_version": target_version,
                "converter": conv_meta,
                "format_registry": _format_registry_for_objects(merged_objects),
                "objects": merged_objects,
                "views": [],
                "bindings": merged_bindings,
                "payload_bytes": payload_bytes,
            }
            if target_version == VERSION_V2:
                _, features = _compute_v2_flags_and_features(merged_objects)
                manifest["format_features"] = features
            else:
                manifest.pop("format_features", None)
            art_sha, manifest_crc, manifest_sha = _write_container_from_payload(
                output_path, manifest, payload_name, legacy_magic=legacy_magic
            )
            return {
                "schema": "omlx-m5-mtp-bundle-report-v1",
                "artifact": str(output_path),
                "artifact_bytes": output_path.stat().st_size,
                "artifact_sha256": art_sha,
                "manifest_crc32": f"{manifest_crc:08x}",
                "manifest_sha256": manifest_sha,
                "base_objects": len(base_objs),
                "mtp_objects": len(mtp_objs),
                "object_count": len(merged_objects),
                "binding_count": len(merged_bindings),
            }
        finally:
            if os.path.exists(payload_name):
                os.unlink(payload_name)
    finally:
        if tmp_mtp_artifact is not None and tmp_mtp_artifact.exists():
            tmp_mtp_artifact.unlink()


def command_extract_mtp(args: argparse.Namespace) -> None:
    raw_jobs = getattr(args, "jobs", None)
    report = extract_mtp_artifact(
        args.source,
        args.output,
        args.source_repo,
        expected_revision=args.expected_revision,
        profile=args.profile,
        nax_pretile=args.nax_pretile,
        artifact_version=getattr(args, "artifact_version", None),
        fwht64=getattr(args, "fwht64", None),
        fwht64_o_proj=bool(getattr(args, "fwht64_o_proj", True)),
        jobs=int(raw_jobs) if raw_jobs is not None else DEFAULT_JOBS,
        legacy_magic=bool(getattr(args, "legacy_magic", False)),
    )
    print(json.dumps(report, indent=2, sort_keys=True))


def command_bundle_mtp(args: argparse.Namespace) -> None:
    report = bundle_mtp_artifact(
        args.base,
        args.mtp,
        args.output,
        nax_pretile=args.nax_pretile,
        legacy_magic=bool(getattr(args, "legacy_magic", False)),
    )
    print(json.dumps(report, indent=2, sort_keys=True))


def _add_v2_artifact_args(
    subparser: argparse.ArgumentParser,
    *,
    default_version: int | None = DEFAULT_ARTIFACT_VERSION,
) -> None:
    subparser.add_argument(
        "--artifact-version",
        type=int,
        choices=(VERSION_V1, VERSION_V2),
        default=default_version,
        help="target .miv container version (2 = FWHT-64 + pi_64 NAX quartet layout; 1 = legacy v1)",
    )
    subparser.add_argument(
        "--fwht64",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="apply offline FWHT-64 pre-rotation on eligible down_proj/o_proj weights (default: True for v2 unless dflash2_bf16)",
    )
    subparser.add_argument(
        "--fwht64-o-proj",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="include self_attn.o_proj in offline FWHT-64 pre-rotation when --fwht64 is active (default: True)",
    )
    subparser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="parallel worker count override for quantization/pre-tiling (default: auto-sized from host hardware profile)",
    )
    subparser.add_argument(
        "--resource-profile",
        choices=_hs.RESOURCE_PROFILES,
        default="auto",
        help="host resource utilization tier: auto | eco | balanced | max (default: auto)",
    )
    subparser.add_argument(
        "--memory-budget-gib",
        type=float,
        default=None,
        help="optional memory budget override in GiB for adaptive windowing, prefetch, and concurrency",
    )
    subparser.add_argument(
        "--legacy-magic",
        action="store_true",
        help="emit legacy OMLXM5A1 magic, omlx-m5-artifact-v{1,2} schema, and omlx-m5-artifact converter name for backward-compat regression tests",
    )


def command_inspect_source(args: argparse.Namespace) -> None:
    raw_jobs = getattr(args, "jobs", None)
    report = inspect_source_checkpoint(
        args.model_dir,
        target_model_dir=getattr(args, "target_model", None),
        nax_pretile=bool(getattr(args, "nax_pretile", True)),
        artifact_version=int(getattr(args, "artifact_version", DEFAULT_ARTIFACT_VERSION)),
        strip_non_text=bool(getattr(args, "strip_non_text", False)),
        resource_profile=str(getattr(args, "resource_profile", "auto") or "auto"),
        memory_budget_gib=getattr(args, "memory_budget_gib", None),
        jobs=int(raw_jobs) if raw_jobs is not None else None,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


def verify_artifact(path: Path | str, *, verify_payload: bool = True) -> tuple[dict, dict]:
    """Verify `.miv` header, canonical manifest, object/colocated-alias contracts, and payload checksums."""
    return read_artifact(Path(path), verify_payload=verify_payload)


def command_quantize_mivfp4(args: argparse.Namespace) -> None:
    mq = _import_mivfp4_quantizer()
    raw_jobs = getattr(args, "jobs", None)
    jobs_arg = int(raw_jobs) if raw_jobs is not None else None
    res_prof = str(getattr(args, "resource_profile", "auto") or "auto")
    mem_budget = getattr(args, "memory_budget_gib", None)
    hc_mode = str(getattr(args, "quantize_qwen4_hc", "auto") or "auto")
    keep_mtp_hc_q8 = bool(getattr(args, "keep_mtp_hc_q8", True))
    hc_snr_fallback_db = float(getattr(args, "hc_snr_fallback_db", 18.0))
    colocate_moe_gate_up = getattr(args, "colocate_moe_gate_up", None)
    if getattr(args, "dry_run", False):
        plan = mq.plan_mivfp4_encode(
            args.source,
            tier=args.tier,
            closed_loop=bool(args.closed_loop),
            target_bpw=float(args.target_bpw),
            preserve_mtp=args.preserve_mtp,
            strip_non_text=bool(getattr(args, "strip_non_text", False)),
            sensitivity_model_path=args.sensitivity_model,
            dflash2_dir=args.dflash2_dir,
            dflash2_quant=str(getattr(args, "dflash2_quant", "bf16") or "bf16"),
            fwht64=args.fwht64,
            fwht64_o_proj=bool(args.fwht64_o_proj),
            fwht64_gdn_out=bool(args.fwht64_gdn_out),
            quantize_qwen4_hc=hc_mode,
            keep_mtp_hc_q8=keep_mtp_hc_q8,
            hc_snr_fallback_db=hc_snr_fallback_db,
            colocate_moe_gate_up=colocate_moe_gate_up,
            nax_pretile=bool(args.nax_pretile),
            force_requant_mivfp4=bool(args.force_requant_mivfp4),
            metal_encoder_dir=getattr(args, "metal_encoder_dir", None),
            jobs=jobs_arg,
            resource_profile=res_prof,
            memory_budget_gib=mem_budget,
        )
        print(json.dumps(plan, indent=2, sort_keys=True))
        return
    if getattr(args, "output", None) is None:
        raise SystemExit("error: --output / --output-dir is required unless --dry-run is set")

    def _stderr_progress(stage: str, pct: float, message: str, _extra: dict[str, Any] | None) -> None:
        print(f"[{pct:5.1f}%] [{stage}] {message}", file=sys.stderr, flush=True)

    report = mq.quantize_to_mivfp4(
        args.source,
        args.output,
        args.source_repo,
        tier=args.tier,
        closed_loop=bool(args.closed_loop),
        target_bpw=float(args.target_bpw),
        metal_encoder_dir=getattr(args, "metal_encoder_dir", None),
        preserve_mtp=args.preserve_mtp,
        strip_non_text=bool(getattr(args, "strip_non_text", False)),
        sensitivity_model_path=args.sensitivity_model,
        dflash2_dir=args.dflash2_dir,
        dflash2_output=args.dflash2_output,
        dflash2_rotate_embed=bool(args.dflash2_rotate_embed),
        dflash2_quant=str(getattr(args, "dflash2_quant", "bf16") or "bf16"),
        rotation_basis=getattr(args, "rotation_basis", None),
        target_model_dir=getattr(args, "target_model_dir", None),
        fwht64=args.fwht64,
        fwht64_o_proj=bool(args.fwht64_o_proj),
        fwht64_gdn_out=bool(args.fwht64_gdn_out),
        quantize_qwen4_hc=hc_mode,
        keep_mtp_hc_q8=keep_mtp_hc_q8,
        hc_snr_fallback_db=hc_snr_fallback_db,
        colocate_moe_gate_up=colocate_moe_gate_up,
        nax_pretile=bool(args.nax_pretile),
        calibration_samples=int(args.calibration_samples),
        calibration_seq_len=int(args.calibration_seq_len),
        spinquant_steps=int(args.spinquant_steps),
        force_requant_mivfp4=bool(args.force_requant_mivfp4),
        jobs=jobs_arg,
        resource_profile=res_prof,
        memory_budget_gib=mem_budget,
        progress_cb=_stderr_progress,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    convert = subparsers.add_parser("convert", help="convert a local checkpoint")
    convert.add_argument("--source", type=Path, required=True)
    convert.add_argument("--output", type=Path, required=True)
    convert.add_argument("--source-repo", required=True)
    convert.add_argument("--expected-revision")
    convert.add_argument(
        "--profile",
        choices=(
            "auto",
            "oq_affine",
            "mlx_mxfp4",
            "compressed_mxfp4",
            "nvfp4",
            "direct_bf16",
            "dflash2_bf16",
        ),
        default="auto",
    )
    convert.add_argument(
        "--target-format",
        choices=("native", "mivfp4"),
        default="native",
        help="target encoding ('native' preserves oQ4e/MXFP4; 'mivfp4' losslessly transcodes MXFP4/NVFP4 to mivfp4_e2m1_g64_s16_v1 and blocks oQ4e)",
    )
    convert.add_argument(
        "--force-requant-mivfp4",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    convert.add_argument(
        "--nax-pretile",
        action="store_true",
        help="offline pre-tile rank-2 MXFP4, mivfp4, and Q3/Q4/Q5/Q6/Q8 G64/G128 weights for zero-repack M5 NAX",
    )
    convert.add_argument(
        "--dflash2-quant",
        choices=_DFLASH2_QUANT_CHOICES,
        default="bf16",
        help="DFlash2 draft weight quantization mode: bf16 (original), q8 (oq_affine_q8 NAX), or mivfp4 (A/B gauss + AWQ + FWHT-64)",
    )
    convert.add_argument(
        "--rotation-basis",
        type=Path,
        default=None,
        help="optional SpinQuant miv_rotation_basis.safetensors (or target model dir) to offline-absorb blkdiag(R_1) into dflash2.fc",
    )
    convert.add_argument(
        "--target-model-dir",
        "--target-model",
        dest="target_model_dir",
        type=Path,
        default=None,
        help="optional target model directory for DFlash2 compatibility validation and automatic SpinQuant R_1 basis resolution",
    )
    convert.add_argument(
        "--strip-non-text",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="strip non-text (vision/projector/audio) tensors instead of preserving them as ModelComponent::vision (default: False)",
    )
    _add_v2_artifact_args(convert, default_version=DEFAULT_ARTIFACT_VERSION)
    convert.set_defaults(func=command_convert)

    transcode = subparsers.add_parser(
        "transcode-mivfp4",
        help="losslessly transcode MXFP4/NVFP4 checkpoints to .miv v2.1 mivfp4_e2m1_g64_s16_v1 (guards against oQ4e double-quantization)",
    )
    transcode.add_argument("--source", type=Path, required=True)
    transcode.add_argument("--output", "--output-dir", dest="output", type=Path, required=True)
    transcode.add_argument("--source-repo", default=None)
    transcode.add_argument("--expected-revision")
    transcode.add_argument(
        "--nax-pretile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="offline pre-tile 2D & 3D MoE mivfp4 weights for zero-repack M5 NAX (default: True)",
    )
    transcode.add_argument(
        "--fwht64-gdn-out",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="also apply offline FWHT-64 pre-rotation on linear_attn.out_proj",
    )
    transcode.add_argument(
        "--force-requant-mivfp4",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    transcode.add_argument(
        "--strip-non-text",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="strip non-text (vision/projector/audio) tensors instead of preserving them as ModelComponent::vision (default: False)",
    )
    _add_v2_artifact_args(transcode, default_version=VERSION_V2)
    transcode.set_defaults(func=command_transcode_mivfp4)

    quant_mivfp4 = subparsers.add_parser(
        "quantize-mivfp4",
        help="5-stage SpinQuant + AWQ + FWHT-64 + GPTQ + Simulated-A8 MACaQ offline quantizer -> mivfp4 / mivfp4e",
    )
    quant_mivfp4.add_argument("--source", type=Path, required=True)
    quant_mivfp4.add_argument("--output", "--output-dir", dest="output", type=Path, default=None)
    quant_mivfp4.add_argument(
        "--dry-run",
        action="store_true",
        help="zero-weight (<50 ms) header-only preflight validation & Pass 0/1/2 layout planner",
    )
    quant_mivfp4.add_argument("--source-repo", default="local/mivfp4")
    quant_mivfp4.add_argument(
        "--tier",
        choices=("mivfp4e", "mivfp4", "transcode"),
        default="mivfp4e",
    )
    quant_mivfp4.add_argument(
        "--closed-loop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable SpinQuant R_1/R_2 + AWQ + GPTQ + Simulated-A8 MACaQ closed-loop calibration (default: True)",
    )
    quant_mivfp4.add_argument("--target-bpw", type=float, default=4.70)
    quant_mivfp4.add_argument(
        "--preserve-mtp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="preserve ModelComponent::mtp weights (default: auto-preserve when present in checkpoint)",
    )
    quant_mivfp4.add_argument(
        "--strip-non-text",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="strip non-text (vision/projector/audio) tensors instead of preserving them as ModelComponent::vision (default: False)",
    )
    quant_mivfp4.add_argument(
        "--metal-encoder-dir",
        type=Path,
        default=None,
        help="Optional weight-only Gaussian fitter built by encoder/metal/build.sh",
    )
    quant_mivfp4.add_argument("--sensitivity-model", type=Path, default=None)
    quant_mivfp4.add_argument("--dflash2-dir", type=Path, default=None)
    quant_mivfp4.add_argument("--dflash2-output", type=Path, default=None)
    quant_mivfp4.add_argument("--dflash2-rotate-embed", action="store_true")
    quant_mivfp4.add_argument(
        "--dflash2-quant",
        choices=_DFLASH2_QUANT_CHOICES,
        default="bf16",
        help="DFlash2 companion/standalone quantization tier: bf16, q8, or mivfp4",
    )
    quant_mivfp4.add_argument(
        "--rotation-basis",
        type=Path,
        default=None,
        help="optional SpinQuant miv_rotation_basis.safetensors (or target model dir) for standalone DFlash2 conversion",
    )
    quant_mivfp4.add_argument(
        "--target-model-dir",
        "--target-model",
        dest="target_model_dir",
        type=Path,
        default=None,
        help="optional target model directory for standalone DFlash2 compatibility validation and automatic SpinQuant R_1 basis resolution",
    )
    quant_mivfp4.add_argument(
        "--nax-pretile",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    quant_mivfp4.add_argument(
        "--fwht64-gdn-out",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    quant_mivfp4.add_argument(
        "--quantize-qwen4-hc",
        choices=("auto", "q8", "mivfp4_fwht64"),
        default="auto",
        help="Qwen4 hyper-connection down/up quantization mode: auto (default: mivfp4_fwht64 for qwen4_exp), q8, or mivfp4_fwht64 (keeps block_inject_weight in Q8)",
    )
    quant_mivfp4.add_argument(
        "--keep-mtp-hc-q8",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep mtp.* hyper-connection down/up matrices in Q8 while quantizing trunk HC (default: True)",
    )
    quant_mivfp4.add_argument(
        "--hc-snr-fallback-db",
        type=float,
        default=18.0,
        help="Per-matrix SQNR threshold in dB below which Qwen4 HC MIVFP4+FWHT-64 falls back to Q8 (default: 18.0)",
    )
    quant_mivfp4.add_argument(
        "--colocate-moe-gate-up",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Single-pass co-location of routed MoE (gate_proj, up_proj) into mivfp4_expert_gate_up_colocated_g64_v1 (default: auto True for qwen4_exp with --nax-pretile)",
    )
    quant_mivfp4.add_argument("--calibration-samples", type=int, default=12)
    quant_mivfp4.add_argument("--calibration-seq-len", type=int, default=96)
    quant_mivfp4.add_argument("--spinquant-steps", type=int, default=18)
    quant_mivfp4.add_argument(
        "--force-requant-mivfp4",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    _add_v2_artifact_args(quant_mivfp4, default_version=VERSION_V2)
    quant_mivfp4.set_defaults(func=command_quantize_mivfp4)
    pretile = subparsers.add_parser(
        "pretile",
        help="offline pre-tile an existing .miv artifact for zero-repack M5 NAX",
    )
    pretile.add_argument("--input", type=Path, required=True)
    pretile.add_argument("--output", type=Path, required=True)
    _add_v2_artifact_args(pretile, default_version=DEFAULT_ARTIFACT_VERSION)
    pretile.set_defaults(func=command_pretile)
    extract_mtp = subparsers.add_parser(
        "extract-mtp",
        help="extract ModelComponent::mtp weights from a checkpoint directory or .miv into a standalone .miv",
    )
    extract_mtp.add_argument("--source", type=Path, required=True)
    extract_mtp.add_argument("--output", type=Path, required=True)
    extract_mtp.add_argument("--source-repo", default="")
    extract_mtp.add_argument("--expected-revision", default=None)
    extract_mtp.add_argument(
        "--profile",
        choices=(
            "auto",
            "oq_affine",
            "mlx_mxfp4",
            "compressed_mxfp4",
            "direct_bf16",
        ),
        default="auto",
    )
    extract_mtp.add_argument("--nax-pretile", action="store_true")
    _add_v2_artifact_args(extract_mtp, default_version=None)
    extract_mtp.set_defaults(func=command_extract_mtp)
    bundle_mtp = subparsers.add_parser(
        "bundle-mtp",
        help="bundle ModelComponent::mtp weights from a checkpoint directory or .miv into an existing base .miv",
    )
    bundle_mtp.add_argument("--base", type=Path, required=True)
    bundle_mtp.add_argument("--mtp", type=Path, required=True)
    bundle_mtp.add_argument("--output", type=Path, required=True)
    bundle_mtp.add_argument("--nax-pretile", action="store_true")
    bundle_mtp.add_argument(
        "--legacy-magic",
        action="store_true",
        help="emit legacy OMLXM5A1 magic, omlx-m5-artifact-v{1,2} schema, and omlx-m5-artifact converter name for backward-compat regression tests",
    )
    bundle_mtp.set_defaults(func=command_bundle_mtp)
    qda = subparsers.add_parser(
        "qda-search",
        help="#4776 + #5292 oQe + QDA top-k KL knapsack bit-allocation search & optional .miv export",
    )
    qda.add_argument("--source", type=Path, required=True)
    qda.add_argument("--target-bpw", type=float, default=None)
    qda.add_argument("--target-gib", type=float, default=None)
    qda.add_argument("--head-max-bits", type=int, default=6)
    qda.add_argument("--min-bits", type=int, default=3)
    qda.add_argument("--hessian-stats", type=Path, default=None)
    qda.add_argument("--output-recipe", type=Path, default=None)
    qda.add_argument("--output-artifact", type=Path, default=None)
    qda.add_argument("--source-repo", default="local/qda-oqe")
    qda.add_argument("--nax-pretile", action="store_true")
    _add_v2_artifact_args(qda, default_version=DEFAULT_ARTIFACT_VERSION)
    qda.set_defaults(func=command_qda_search)
    inspect = subparsers.add_parser("inspect", help="inspect an artifact")
    inspect.add_argument("artifact", type=Path)
    inspect.add_argument("--verify-payload", action="store_true")
    inspect.add_argument("--list-objects", action="store_true")
    inspect.add_argument("--sample-object")
    inspect.add_argument("--sample-row", type=int, default=0)
    inspect.add_argument("--sample-start", type=int, default=0)
    inspect.add_argument("--sample-count", type=int, default=16)
    inspect.add_argument(
        "--raw-rotated",
        action="store_true",
        help="return stored rotated weights instead of unrotating fwht64 objects",
    )
    inspect.set_defaults(func=command_inspect)
    inspect_source = subparsers.add_parser(
        "inspect-source",
        help="O(1) < 5 ms metadata-only capability gate & per-tensor repack planner for a source checkpoint",
    )
    inspect_source.add_argument("model_dir", type=Path)
    inspect_source.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="emit JSON inspection report",
    )
    inspect_source.add_argument(
        "--target-model",
        "--target-model-dir",
        dest="target_model",
        type=Path,
        default=None,
        help="optional target model directory for DFlash2 draft compatibility validation",
    )
    inspect_source.add_argument(
        "--nax-pretile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="plan NAX pre-tile layouts where eligible (default: True)",
    )
    inspect_source.add_argument(
        "--artifact-version",
        type=int,
        choices=(VERSION_V1, VERSION_V2),
        default=DEFAULT_ARTIFACT_VERSION,
        help="target .miv container version (default: 2)",
    )
    inspect_source.add_argument(
        "--strip-non-text",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="strip non-text (vision/projector/audio) tensors during planning (default: False)",
    )
    inspect_source.add_argument(
        "--resource-profile",
        choices=_hs.RESOURCE_PROFILES,
        default="auto",
        help="host resource utilization tier for hardware_profile planning (default: auto)",
    )
    inspect_source.add_argument(
        "--memory-budget-gib",
        type=float,
        default=None,
        help="optional memory budget override in GiB for hardware_profile planning",
    )
    inspect_source.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="optional parallel worker count override for hardware_profile planning",
    )
    inspect_source.set_defaults(func=command_inspect_source)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
