"""Zero-copy `mmap` loader and on-the-fly MLX BF16 dequantizers for `.miv` v2.1 artifacts.

Loads frozen `mivfp4` (~4.50 bpw), `oq_affine_q*`, `mxfp4`, and `direct_*` weight planes directly
from `.miv` containers without materializing permanent BF16/FP32 weight copies in memory.
"""

from __future__ import annotations

import hashlib
import json
import mmap
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

HEADER_STRUCT = struct.Struct("<8sIIQQQQIIII")
HEADER_BYTES = HEADER_STRUCT.size  # 64
VALID_MAGICS = (b"MIV00001", b"OMLXM5A1")
_MIVFP4_COLOCATED_LAYOUT = "mivfp4_expert_gate_up_colocated_g64_v1"
_MIVFP4_COLOCATED_ALIAS_LAYOUT = "mivfp4_expert_colocated_alias_v1"

# Involutive intra-row Apple10 NAX quartet permutation pi64.
_PI64_IDX_NP = np.array(
    [((off & 12) << 2) | ((off >> 2) & 12) | (off & 3) for off in range(64)],
    dtype=np.int32,
)
_PI64_IDX_MX = mx.array(_PI64_IDX_NP, dtype=mx.int32)

_MIV_E2M1_LUT_MX = mx.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=mx.float32,
)
_MIV_GAUSS_LUT_MX = mx.array(
    [0, 1, 3, 5, 7, 10, 13, 18, 0, -1, -3, -5, -7, -10, -13, -18],
    dtype=mx.float32,
)
_MXFP4_E2M1_LUT_MX = mx.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=mx.float32,
)


def _build_h64_matrix_np() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]])
    return (h * np.float32(0.125)).astype(np.float32)


_H64_BF16_MX = mx.array(_build_h64_matrix_np(), dtype=mx.bfloat16)
_H64_F32_MX = mx.array(_build_h64_matrix_np(), dtype=mx.float32)


def fwht64_mlx(x: mx.array) -> mx.array:
    """Orthogonal involutive block-64 Walsh-Hadamard transform (H_64 = (1/8) * H_tilde_64)."""
    k = int(x.shape[-1])
    if k == 0 or (k % 64) != 0:
        raise ValueError(f"fwht64_mlx requires last dim divisible by 64, got {k}")
    orig_shape = x.shape
    hmat = _H64_BF16_MX if x.dtype == mx.bfloat16 else _H64_F32_MX.astype(x.dtype)
    y = mx.matmul(x.reshape(*orig_shape[:-1], k // 64, 64), hmat)
    return y.reshape(orig_shape)


def _bf16_u16_to_f32_mx(u16: mx.array) -> mx.array:
    u32 = u16.astype(mx.uint32) << 16
    return u32.view(mx.float32)


def _e8m0_u8_to_f32_mx(u8: mx.array) -> mx.array:
    # Standard E8M0 exponent bias 127: 2^(code - 127), code==0 -> 2^-127.
    exp_i = mx.where(u8 == 0, mx.array(-127, dtype=mx.int32), u8.astype(mx.int32) - 127)
    return mx.power(mx.array(2.0, dtype=mx.float32), exp_i.astype(mx.float32))


@dataclass(frozen=True)
class MivWeightObject:
    object_id: int
    name: str
    format: str
    layout: str
    shape: tuple[int, ...]
    padded_k: int
    input_transform: str
    planes: dict[str, tuple[int, int]]  # kind -> (file_offset, byte_len)
    object_bytes: int
    colocated_with: str | None = None


@dataclass
class RotationBasis:
    path: Path
    sha256: str
    metadata: dict[str, str]
    tensors: dict[str, np.ndarray]
    pad64_raw_shapes: dict[str, tuple[int, ...]]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_rotation_basis(path: Path, expected_sha256: str | None = None) -> RotationBasis:
    """Load `miv_rotation_basis.safetensors` with optional strict SHA-256 verification."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"[miv_rotation_basis_missing] Rotation basis not found: {path}")
    actual_sha = _sha256_file(path)
    if expected_sha256 and actual_sha != expected_sha256:
        raise ValueError(
            f"[miv_rotation_basis_sha256_mismatch] Basis SHA-256 mismatch for {path}: "
            f"actual={actual_sha}, expected={expected_sha256}"
        )
    with path.open("rb") as fh:
        raw_hdr_len = fh.read(8)
        if len(raw_hdr_len) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        hdr_len = struct.unpack("<Q", raw_hdr_len)[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        metadata = {str(k): str(v) for k, v in (hdr.get("__metadata__") or {}).items()}
        tensors: dict[str, np.ndarray] = {}
        for name, entry in hdr.items():
            if name == "__metadata__":
                continue
            dtype_str = str(entry["dtype"])
            shape = tuple(int(d) for d in entry["shape"])
            start, end = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
            fh.seek(data_base + start)
            buf = fh.read(end - start)
            if dtype_str == "F32":
                arr = np.frombuffer(buf, dtype="<f4").reshape(shape).copy()
            elif dtype_str == "BF16":
                u16 = np.frombuffer(buf, dtype="<u2")
                arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
            elif dtype_str == "F16":
                arr = np.frombuffer(buf, dtype="<f2").astype(np.float32).reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported rotation basis tensor dtype {dtype_str} for {name}")
            tensors[name] = arr
    pad_raw: dict[str, tuple[int, ...]] = {}
    if "pad64_raw_shapes" in metadata and metadata["pad64_raw_shapes"]:
        parsed = json.loads(metadata["pad64_raw_shapes"])
        if isinstance(parsed, dict):
            for k, v in parsed.items():
                pad_raw[str(k)] = tuple(int(d) for d in v)
    return RotationBasis(
        path=path,
        sha256=actual_sha,
        metadata=metadata,
        tensors=tensors,
        pad64_raw_shapes=pad_raw,
    )


class MivArtifactReader:
    """`mmap`-backed reader for `.miv` artifacts and sibling `config.json` / rotation basis."""

    def __init__(self, model_path: Path | str) -> None:
        p = Path(model_path).expanduser().resolve()
        if p.is_dir():
            art = p / "model.miv"
            if not art.is_file():
                cands = sorted(p.glob("*.miv"))
                if not cands:
                    raise FileNotFoundError(f"No .miv artifact found in {p}")
                art = cands[0]
            self.model_dir = p
            self.artifact_path = art
        else:
            self.artifact_path = p
            self.model_dir = p.parent

        self._fh = self.artifact_path.open("rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        hdr = self._mm[:HEADER_BYTES]
        if len(hdr) != HEADER_BYTES:
            self.close()
            raise ValueError(f"Artifact too small: {self.artifact_path}")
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
        ) = HEADER_STRUCT.unpack(hdr)
        if magic not in VALID_MAGICS or version not in (1, 2) or header_bytes != HEADER_BYTES:
            self.close()
            raise ValueError(f"Unsupported .miv header: magic={magic!r}, version={version}")
        if (zlib.crc32(hdr[:56]) & 0xFFFFFFFF) != header_crc:
            self.close()
            raise ValueError("Artifact header CRC32 mismatch")
        manifest_raw = self._mm[manifest_offset : manifest_offset + manifest_bytes]
        if (zlib.crc32(manifest_raw) & 0xFFFFFFFF) != manifest_crc:
            self.close()
            raise ValueError("Artifact manifest CRC32 mismatch")

        self.version = int(version)
        self.flags = int(flags)
        self.payload_offset = int(payload_offset)
        self.payload_bytes = int(payload_bytes)
        self.manifest: dict[str, Any] = json.loads(manifest_raw.decode("utf-8"))
        if len(self.manifest.get("objects", [])) != object_count:
            self.close()
            raise ValueError("Artifact object count mismatch")

        self.objects: dict[str, MivWeightObject] = {}
        for rec in self.manifest["objects"]:
            planes = {
                str(pl["kind"]): (self.payload_offset + int(pl["offset"]), int(pl["bytes"]))
                for pl in rec["planes"]
            }
            obj = MivWeightObject(
                object_id=int(rec["id"]),
                name=str(rec["name"]),
                format=str(rec["format"]),
                layout=str(rec["layout"]),
                shape=tuple(int(d) for d in rec["shape"]),
                padded_k=int(rec.get("padded_k") or (rec["shape"][-1] if rec["shape"] else 0)),
                input_transform=str(rec.get("input_transform") or "none"),
                planes=planes,
                object_bytes=int(rec["object_bytes"]),
                colocated_with=(
                    str(rec["colocated_with"]) if rec.get("colocated_with") else None
                ),
            )
            self.objects[obj.name] = obj

        cfg_path = self.model_dir / "config.json"
        self.config: dict[str, Any] = (
            json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        )
        self.text_config: dict[str, Any] = (
            self.config["text_config"]
            if isinstance(self.config.get("text_config"), dict)
            else self.config
        )
        self.format_features: dict[str, Any] = dict(self.manifest.get("format_features") or {})

    @property
    def rotation_basis_file(self) -> str | None:
        val = self.format_features.get("rotation_basis_file")
        return str(val) if val else None

    @property
    def rotation_basis_sha256(self) -> str | None:
        val = self.format_features.get("rotation_basis_sha256")
        return str(val) if val else None

    @property
    def has_rotation_basis(self) -> bool:
        return bool(
            self.format_features.get("spinquant_r1")
            or int(self.format_features.get("spinquant_r2_layers") or 0) > 0
            or self.format_features.get("awq_smoothing")
            or self.rotation_basis_sha256
        )

    def load_basis(self) -> RotationBasis | None:
        if not self.has_rotation_basis:
            return None
        fname = self.rotation_basis_file or "miv_rotation_basis.safetensors"
        return load_rotation_basis(
            self.model_dir / fname,
            expected_sha256=self.rotation_basis_sha256,
        )

    def resolve_object(self, name: str) -> MivWeightObject:
        if name in self.objects:
            return self.objects[name]
        if (name + ".weight") in self.objects:
            return self.objects[name + ".weight"]
        if name.endswith(".weight") and name[:-7] in self.objects:
            return self.objects[name[:-7]]
        raise KeyError(f"Object not found in .miv artifact: {name}")

    def has_object(self, name: str) -> bool:
        return (
            name in self.objects
            or (name + ".weight") in self.objects
            or (name.endswith(".weight") and name[:-7] in self.objects)
        )

    def plane_numpy(self, obj: MivWeightObject, kind: str, dtype: np.dtype | str) -> np.ndarray:
        off, nbytes = obj.planes[kind]
        return np.frombuffer(self._mm, dtype=dtype, count=nbytes // np.dtype(dtype).itemsize, offset=off)

    def load_direct_mlx(self, name: str, *, as_bf16: bool = True) -> mx.array:
        obj = self.resolve_object(name)
        if obj.format == "direct_bf16_v1":
            u16 = self.plane_numpy(obj, "data", "<u2").reshape(obj.shape)
            arr = mx.array(u16, dtype=mx.uint16).view(mx.bfloat16)
            return arr if as_bf16 else arr.astype(mx.float32)
        if obj.format == "direct_f16_v1":
            f16 = self.plane_numpy(obj, "data", "<f2").reshape(obj.shape)
            arr = mx.array(f16, dtype=mx.float16)
            return arr.astype(mx.bfloat16) if as_bf16 else arr.astype(mx.float32)
        if obj.format == "direct_f32_v1":
            f32 = self.plane_numpy(obj, "data", "<f4").reshape(obj.shape)
            arr = mx.array(f32, dtype=mx.float32)
            return arr.astype(mx.bfloat16) if as_bf16 else arr
        if obj.format == "direct_i64_v1":
            i64 = self.plane_numpy(obj, "data", "<i8").reshape(obj.shape)
            return mx.array(i64, dtype=mx.int64)
        # Fallback for quantized embeddings / direct tables
        packed = self.load_packed_planes_mlx(obj)
        w = dequantize_packed_weight_bf16(obj, packed)
        return w if as_bf16 else w.astype(mx.float32)

    def _load_colocated_expert_slot_mlx(
        self, target: MivWeightObject, slot: int
    ) -> dict[str, mx.array]:
        if slot not in (0, 1):
            raise ValueError(f"Invalid colocated MoE slot {slot}; expected 0 or 1")
        if len(target.shape) < 2:
            raise ValueError(
                f"Expected >=2D colocated MoE weight for {target.name}, got {target.shape}"
            )
        pk = int(target.padded_k)
        if pk <= 0 or (pk % 64) != 0:
            raise ValueError(
                f"Colocated MoE weight {target.name} requires padded_k divisible by 64, got {pk}"
            )
        num_lead = int(np.prod(target.shape[:-2])) if len(target.shape) > 2 else 1
        n = int(target.shape[-2])
        padded_n = ((n + 15) // 16) * 16
        tiles_n = padded_n // 16
        r4 = padded_n // 4
        groups = pk // 64
        c = self.plane_numpy(target, "nax_codes", np.uint8).reshape(
            num_lead, tiles_n, groups, 2, 512
        )
        m = self.plane_numpy(target, "nax_ms", "<u4").reshape(
            num_lead, groups, r4, 2, 4
        )
        c_slot = np.ascontiguousarray(c[:, :, :, slot, :]).reshape(-1)
        m_slot = np.ascontiguousarray(m[:, :, :, slot, :]).reshape(-1)
        return {
            "nax_codes": mx.array(c_slot, dtype=mx.uint8),
            "nax_ms": mx.array(m_slot, dtype=mx.uint32),
        }

    def load_packed_planes_mlx(self, obj: MivWeightObject) -> dict[str, mx.array]:
        """Load compact frozen weight planes directly into MLX arrays (no BF16 expansion)."""
        planes: dict[str, mx.array] = {}
        if obj.format == "direct_bf16_v1":
            u16 = self.plane_numpy(obj, "data", "<u2").reshape(obj.shape)
            planes["data"] = mx.array(u16, dtype=mx.uint16).view(mx.bfloat16)
            return planes
        if obj.format == "direct_f16_v1":
            f16 = self.plane_numpy(obj, "data", "<f2").reshape(obj.shape)
            planes["data"] = mx.array(f16, dtype=mx.float16)
            return planes
        if obj.format == "direct_f32_v1":
            f32 = self.plane_numpy(obj, "data", "<f4").reshape(obj.shape)
            planes["data"] = mx.array(f32, dtype=mx.float32)
            return planes
        if obj.format == "direct_i64_v1":
            i64 = self.plane_numpy(obj, "data", "<i8").reshape(obj.shape)
            planes["data"] = mx.array(i64, dtype=mx.int64)
            return planes
        if obj.layout == _MIVFP4_COLOCATED_LAYOUT:
            return self._load_colocated_expert_slot_mlx(obj, slot=0)
        if obj.layout == _MIVFP4_COLOCATED_ALIAS_LAYOUT:
            if not obj.colocated_with or obj.colocated_with not in self.objects:
                raise ValueError(
                    f"Colocated alias {obj.name} missing valid colocated_with target: {obj.colocated_with!r}"
                )
            target = self.objects[obj.colocated_with]
            if (
                target.layout != _MIVFP4_COLOCATED_LAYOUT
                or target.format != obj.format
                or target.shape != obj.shape
                or target.padded_k != obj.padded_k
            ):
                raise ValueError(
                    f"Colocated alias {obj.name} does not match target {target.name}: "
                    f"({obj.format}, {obj.layout}, {obj.shape}, {obj.padded_k}) vs "
                    f"({target.format}, {target.layout}, {target.shape}, {target.padded_k})"
                )
            return self._load_colocated_expert_slot_mlx(target, slot=1)
        for kind in obj.planes:
            if kind in ("ms", "nax_ms", "nax_sb"):
                planes[kind] = mx.array(self.plane_numpy(obj, kind, "<u4"), dtype=mx.uint32)
            elif kind in ("scale", "bias") and obj.format.startswith("oq_affine_"):
                planes[kind] = mx.array(self.plane_numpy(obj, kind, "<u2"), dtype=mx.uint16)
            else:
                planes[kind] = mx.array(self.plane_numpy(obj, kind, np.uint8), dtype=mx.uint8)
        return planes

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None  # type: ignore[assignment]
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None  # type: ignore[assignment]

    def __enter__(self) -> MivArtifactReader:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def dequantize_packed_weight_bf16(
    obj: MivWeightObject,
    planes: dict[str, mx.array],
) -> mx.array:
    """On-the-fly MLX GPU dequantization of any `.miv` 2D/3D weight object to `mx.bfloat16`.

    Returns the weight in its stored (possibly FWHT-64 rotated) basis, matching `obj.shape`.
    Callers apply `fwht64_mlx(x)` to inputs whenever `obj.input_transform == "fwht64"`.
    """
    fmt = obj.format
    layout = obj.layout
    if fmt == "direct_bf16_v1":
        return planes["data"]
    if fmt in ("direct_f16_v1", "direct_f32_v1"):
        return planes["data"].astype(mx.bfloat16)
    if fmt == "direct_i64_v1":
        return planes["data"]

    if len(obj.shape) < 2:
        raise ValueError(f"Expected >=2D weight for dequantization, got {obj.shape}")
    k = int(obj.shape[-1])
    n = int(obj.shape[-2])
    leading = obj.shape[:-2]
    num_lead = int(np.prod(leading)) if leading else 1
    pk = int(obj.padded_k)

    # 1) mivfp4_{e2m1,gauss}_g64_s16_v1
    if fmt in ("mivfp4_e2m1_g64_s16_v1", "mivfp4_gauss_g64_s16_v1"):
        lut = _MIV_GAUSS_LUT_MX if "gauss" in fmt else _MIV_E2M1_LUT_MX
        groups = pk // 64
        if layout == "mivfp4_nax_lane_g64_v2":
            bn = 32 if n >= 65536 else 16
            padded_n = ((n + bn - 1) // bn) * bn
            raw_c = planes["nax_codes"].reshape(padded_n // bn, groups, bn, 32)
            lo = raw_c & 0x0F
            hi = (raw_c >> 4) & 0x0F
            nibs = mx.stack([lo, hi], axis=-1).reshape(padded_n // bn, groups, bn, 64)
            nibs = mx.transpose(nibs, (0, 2, 1, 3)).reshape(padded_n, groups, 64)[:n]
            nibs = nibs[:, :, _PI64_IDX_MX]  # un-permute pi64 -> logical order
            ms = planes["nax_ms"].reshape(groups, padded_n).T[:n]  # [n, groups]
        elif layout == "mivfp4_expert_nax_lane_g64_v2":
            bn = 16
            padded_n = ((n + bn - 1) // bn) * bn
            raw_c = planes["nax_codes"].reshape(num_lead, padded_n // bn, groups, bn, 32)
            lo = raw_c & 0x0F
            hi = (raw_c >> 4) & 0x0F
            nibs = mx.stack([lo, hi], axis=-1).reshape(num_lead, padded_n // bn, groups, bn, 64)
            nibs = mx.transpose(nibs, (0, 1, 3, 2, 4)).reshape(num_lead, padded_n, groups, 64)[:, :n]
            nibs = nibs[:, :, :, _PI64_IDX_MX].reshape(num_lead * n, groups, 64)
            ms = planes["nax_ms"].reshape(num_lead, groups, padded_n)
            ms = mx.transpose(ms, (0, 2, 1))[:, :n, :].reshape(num_lead * n, groups)
        elif layout in (_MIVFP4_COLOCATED_LAYOUT, _MIVFP4_COLOCATED_ALIAS_LAYOUT):
            bn = 16
            padded_n = ((n + bn - 1) // bn) * bn
            tiles_n = padded_n // bn
            r4 = padded_n // 4
            single_c = num_lead * tiles_n * groups * 512
            single_m = num_lead * groups * padded_n
            slot = 1 if layout == _MIVFP4_COLOCATED_ALIAS_LAYOUT else 0
            c_arr = planes["nax_codes"]
            m_arr = planes["nax_ms"]
            if c_arr.size == single_c and m_arr.size == single_m:
                raw_c = c_arr.reshape(num_lead, tiles_n, groups, bn, 32)
                ms = m_arr.reshape(num_lead, groups, padded_n)
            elif c_arr.size == 2 * single_c and m_arr.size == 2 * single_m:
                raw_c = c_arr.reshape(num_lead, tiles_n, groups, 2, 512)[:, :, :, slot, :].reshape(
                    num_lead, tiles_n, groups, bn, 32
                )
                ms = m_arr.reshape(num_lead, groups, r4, 2, 4)[:, :, :, slot, :].reshape(
                    num_lead, groups, padded_n
                )
            else:
                raise ValueError(
                    f"Unexpected colocated MoE plane sizes for {obj.name}: "
                    f"nax_codes={c_arr.size} (expected {single_c} or {2 * single_c}), "
                    f"nax_ms={m_arr.size} (expected {single_m} or {2 * single_m})"
                )
            lo = raw_c & 0x0F
            hi = (raw_c >> 4) & 0x0F
            nibs = mx.stack([lo, hi], axis=-1).reshape(num_lead, tiles_n, groups, bn, 64)
            nibs = mx.transpose(nibs, (0, 1, 3, 2, 4)).reshape(num_lead, padded_n, groups, 64)[:, :n]
            nibs = nibs[:, :, :, _PI64_IDX_MX].reshape(num_lead * n, groups, 64)
            ms = mx.transpose(ms, (0, 2, 1))[:, :n, :].reshape(num_lead * n, groups)
        else:
            # mivfp4_rowsplit_g64_v1 or mivfp4_expert_rowsplit_g64_v1
            total_rows = num_lead * n
            raw_c = planes["codes"].reshape(total_rows, groups, 32)
            lo = raw_c & 0x0F
            hi = (raw_c >> 4) & 0x0F
            nibs = mx.stack([lo, hi], axis=-1).reshape(total_rows, groups, 64)
            ms = planes["ms"].reshape(total_rows, groups)

        super_f = ((ms & 0xFFFF) << 16).view(mx.float32)  # [rows, groups]
        subs = mx.stack(
            [((ms >> (16 + s * 4)) & 0x0F).astype(mx.float32) for s in range(4)],
            axis=-1,
        )  # [rows, groups, 4]
        eff_s = (super_f[:, :, None] * subs)[:, :, :, None]  # [rows, groups, 4, 1]
        units = lut[nibs.astype(mx.int32)].reshape(-1, groups, 4, 16)
        w_f32 = (units * eff_s).reshape(-1, pk)[:, :k]
        return w_f32.reshape(obj.shape).astype(mx.bfloat16)

    # 2) oq_affine_q{3,4,5,6,8}_g{64,128}_bf16_v1
    if fmt.startswith("oq_affine_q"):
        parts = fmt.split("_")
        bits = int(parts[2][1:])
        gs = int(parts[3][1:])
        if layout in ("oq_nax_lane_g64_v2", "oq_nax_lane_g128_v2", "oq_nax_tiled_g64_v1", "oq_nax_tiled_g128_v1"):
            is_lane = "lane" in layout
            bn = 32 if n >= 65536 else 16
            padded_n = ((n + bn - 1) // bn) * bn
            k_phys = ((k + 63) // 64) * 64 if layout == "oq_nax_lane_g64_v2" else pk
            groups64 = k_phys // 64
            if bits == 8:
                q_t = planes["nax_codes"].reshape(padded_n // bn, groups64, bn, 64)
                q_t = mx.transpose(q_t, (0, 2, 1, 3)).reshape(padded_n, groups64, 64)[:n]
            elif bits in (4, 5, 6):
                raw_c = planes["nax_codes"].reshape(padded_n // bn, groups64, bn, 32)
                q_t = mx.stack([raw_c & 0x0F, (raw_c >> 4) & 0x0F], axis=-1).reshape(
                    padded_n // bn, groups64, bn, 64
                )
                if bits in (5, 6):
                    raw_h = planes["nax_high2"].reshape(padded_n // bn, groups64, bn, 16)
                    h_unp = mx.stack(
                        [(raw_h >> (j * 2)) & 0x03 for j in range(4)], axis=-1
                    ).reshape(padded_n // bn, groups64, bn, 64)
                    if bits == 5:
                        h_unp = h_unp & 0x01
                    q_t = q_t | (h_unp << 4)
                q_t = mx.transpose(q_t, (0, 2, 1, 3)).reshape(padded_n, groups64, 64)[:n]
            elif bits == 3:
                raw_l = planes["nax_codes"].reshape(padded_n // bn, groups64, bn, 16)
                lo_u = mx.stack([(raw_l >> (j * 2)) & 0x03 for j in range(4)], axis=-1).reshape(
                    padded_n // bn, groups64, bn, 64
                )
                raw_h = planes["nax_high1"].reshape(padded_n // bn, groups64, bn, 8)
                hi_u = mx.stack([(raw_h >> j) & 0x01 for j in range(8)], axis=-1).reshape(
                    padded_n // bn, groups64, bn, 64
                )
                q_t = mx.transpose(lo_u | (hi_u << 2), (0, 2, 1, 3)).reshape(
                    padded_n, groups64, 64
                )[:n]
            else:
                raise ValueError(f"Unsupported affine bits={bits}")
            if is_lane:
                q_t = q_t[:, :, _PI64_IDX_MX]
            sb = planes["nax_sb"].reshape(groups64, padded_n).T[:n]
            sc = ((sb & 0xFFFF) << 16).view(mx.float32)
            bi = (sb & 0xFFFF0000).view(mx.float32)
            q_g = q_t.reshape(n, groups64, 64).astype(mx.float32)
            w_f32 = (q_g * sc[:, :, None] + bi[:, :, None]).reshape(n, k_phys)[:, :k]
            return w_f32.reshape(obj.shape).astype(mx.bfloat16)

        # Untiled oq_rowsplit_k128_v1 / oq_expert_rowsplit_k128_v1
        total_rows = num_lead * n
        sb_groups = pk // gs
        if bits == 8:
            q_flat = planes["code"].reshape(total_rows, pk)
        elif bits in (4, 5, 6):
            raw_c = planes["base_code"].reshape(total_rows, pk // 2)
            q_flat = mx.stack([raw_c & 0x0F, (raw_c >> 4) & 0x0F], axis=-1).reshape(total_rows, pk)
            if bits == 5:
                raw_h = planes["high_bit"].reshape(total_rows, pk // 8)
                hi_u = mx.stack([(raw_h >> j) & 0x01 for j in range(8)], axis=-1).reshape(
                    total_rows, pk
                )
                q_flat = q_flat | (hi_u << 4)
            elif bits == 6:
                raw_h = planes["high_2bit"].reshape(total_rows, pk // 4)
                hi_u = mx.stack([(raw_h >> (j * 2)) & 0x03 for j in range(4)], axis=-1).reshape(
                    total_rows, pk
                )
                q_flat = q_flat | (hi_u << 4)
        elif bits == 3:
            raw_l = planes["low_2bit"].reshape(total_rows, pk // 4)
            lo_u = mx.stack([(raw_l >> (j * 2)) & 0x03 for j in range(4)], axis=-1).reshape(
                total_rows, pk
            )
            raw_h = planes["high_bit"].reshape(total_rows, pk // 8)
            hi_u = mx.stack([(raw_h >> j) & 0x01 for j in range(8)], axis=-1).reshape(total_rows, pk)
            q_flat = lo_u | (hi_u << 2)
        else:
            raise ValueError(f"Unsupported affine bits={bits}")
        sc = _bf16_u16_to_f32_mx(planes["scale"].reshape(total_rows, sb_groups))
        bi = _bf16_u16_to_f32_mx(planes["bias"].reshape(total_rows, sb_groups))
        q_g = q_flat.reshape(total_rows, sb_groups, gs).astype(mx.float32)
        w_f32 = (q_g * sc[:, :, None] + bi[:, :, None]).reshape(total_rows, pk)[:, :k]
        return w_f32.reshape(obj.shape).astype(mx.bfloat16)

    # 3) mxfp4_e2m1_g32_e8m0_v1
    if fmt == "mxfp4_e2m1_g32_e8m0_v1":
        if layout == "mx_nax_tiled_bk128_v1":
            bn = 32 if n >= 65536 else 16
            padded_n = ((n + bn - 1) // bn) * bn
            k_blks = pk // 128
            raw_d = planes["nax_data"].reshape(padded_n // bn, k_blks, bn, 64)
            nibs = mx.stack([raw_d & 0x0F, (raw_d >> 4) & 0x0F], axis=-1).reshape(
                padded_n // bn, k_blks, bn, 128
            )
            nibs = mx.transpose(nibs, (0, 2, 1, 3)).reshape(padded_n, pk // 32, 32)[:n]
            raw_s = planes["nax_scale"].reshape(padded_n // bn, k_blks, bn, 4)
            sc = _e8m0_u8_to_f32_mx(
                mx.transpose(raw_s, (0, 2, 1, 3)).reshape(padded_n, pk // 32)[:n]
            )
            w_f32 = (_MXFP4_E2M1_LUT_MX[nibs.astype(mx.int32)] * sc[:, :, None]).reshape(n, pk)[
                :, :k
            ]
            return w_f32.reshape(obj.shape).astype(mx.bfloat16)
        total_rows = num_lead * n
        raw_d = planes["data"].reshape(total_rows, pk // 2)
        nibs = mx.stack([raw_d & 0x0F, (raw_d >> 4) & 0x0F], axis=-1).reshape(
            total_rows, pk // 32, 32
        )
        sc = _e8m0_u8_to_f32_mx(planes["scale"].reshape(total_rows, pk // 32))
        w_f32 = (_MXFP4_E2M1_LUT_MX[nibs.astype(mx.int32)] * sc[:, :, None]).reshape(
            total_rows, pk
        )[:, :k]
        return w_f32.reshape(obj.shape).astype(mx.bfloat16)

    raise ValueError(f"Unsupported .miv weight format for QLoRA dequantization: {fmt} ({layout})")
