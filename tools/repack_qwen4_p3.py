#!/usr/bin/env python3
"""Surgical single-pass Stage-2 (P3) Trunk + MTP repacker for Qwen4 (`qwen4_exp`) `.miv` artifacts.

Performs two surgical upgrades in a single strictly-sequential streaming pass (`< 8 GiB` peak RAM):
  - P3a (`hc_down` / `hc_up` -> `mivfp4_gauss_g64_s16_v1` + `mivfp4_nax_lane_g64_v2` + `fwht64`):
      Reads exact BF16/FP16/FP32 weights from `--bf16-dir` (never dequantized from Q8), applies
      local `FWHT-64` along input axis `K`, encodes via `libmivfp4_encoder.dylib` / Hessian-weighted
      Gaussian search, and enforces a per-matrix Auto-Q8 Guard (`--hc-min-sqnr-db`, default `18.5 dB`)
      that preserves original Q8 object bytes untouched for any high-outlier matrix. All
      `block_inject_weight` matrices remain untouched in Q8.
  - P3b (routed MoE `(gate_proj, up_proj)` -> `mivfp4_expert_gate_up_colocated_g64_v1` + alias):
      Losslessly (`0-ULP` bit-exact) interleaves existing `mivfp4_expert_nax_lane_g64_v2` planes:
        * `nax_codes`: `[E, tiles_n, groups, 2, 512]` (`1,024 B` contiguous per `(e, tile_n, g)`)
        * `nax_ms`: `[E, groups, padded_n // 4, 2, 4]` `uint32` (`32 B` contiguous per `(e, g, r4)`)
      Emits `up_proj` as `"mivfp4_expert_colocated_alias_v1"` (`colocated_with = gate_proj`,
      256-byte zero stub plane `"colocated_alias"`), leaving `shared_expert.{gate,up}_proj`
      untouched in standard `mivfp4_nax_lane_g64_v2`.
  - All other objects: stream-copied byte-for-byte in `64 MiB` chunks with exact `256 B` object
    and plane alignment, canonical manifest JSON, CRC32/SHA-256 verification, sidecar copying,
    and updated `model.miv.quantization.json` containing the per-matrix HC SQNR report.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, BinaryIO

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _mod_dir in (_REPO_ROOT / "packer", _REPO_ROOT / "encoder"):
    if _mod_dir.is_dir() and str(_mod_dir) not in sys.path:
        sys.path.insert(0, str(_mod_dir))

import m5_artifact as ma  # noqa: E402
import m5_mivfp4_quantize as mq  # noqa: E402

_ZERO_BLOCK = b"\x00" * 65536
_HC_TARGET_USES = frozenset({"qwen4_hc_down", "qwen4_hc_up"})
_FLOAT_SRC_DTYPES = frozenset({"BF16", "F16", "F32"})
_CALIB_KEY_PREFIXES = (
    "act.",
    "acts.",
    "activation.",
    "activations.",
    "h_diag.",
    "hessian_diag.",
    "hessian.",
    "diag.",
    "rot_h_diag.",
    "fwht_h_diag.",
)
_CALIB_KEY_SUFFIXES = (
    ".weight",
    ".act",
    ".acts",
    ".activations",
    ".h_diag",
    ".hessian_diag",
    ".hessian",
    ".diag",
)


def _resolve_src_miv(src_arg: Path) -> tuple[Path, Path]:
    """Return `(src_miv_file, src_model_dir)` from either a `.miv` file or model directory."""
    resolved = Path(src_arg).expanduser().resolve()
    if resolved.is_dir():
        cand = resolved / "model.miv"
        if not cand.is_file():
            mivs = sorted(
                p
                for p in resolved.iterdir()
                if p.is_file()
                and p.suffix.lower() in (".miv", ".omlxm5")
                and p.name.lower() not in ("mtp.miv", "mtp.omlxm5")
            )
            if not mivs:
                raise FileNotFoundError(f"No model.miv found in directory: {resolved}")
            cand = mivs[0]
        return cand, resolved
    if not resolved.is_file():
        raise FileNotFoundError(f"Source .miv artifact not found: {resolved}")
    return resolved, resolved.parent


def _resolve_out_paths(out_arg: Path) -> tuple[Path, Path, bool]:
    """Return `(out_miv_file, out_model_dir, emit_sidecars)`."""
    resolved = Path(out_arg).expanduser().resolve()
    if resolved.suffix.lower() in (".miv", ".omlxm5"):
        return resolved, resolved.parent, False
    return resolved / "model.miv", resolved, True


def _resolve_bf16_tensor_name(
    bf16_src: ma.SafeTensorSource,
    obj: dict[str, Any],
) -> str | None:
    """Locate the exact BF16/FP16/FP32 weight tensor in `bf16_src` for a `.miv` object."""
    name = str(obj["name"])
    candidates: list[str] = []
    for st_name in obj.get("source_tensors", ()):
        s = str(st_name)
        if s.endswith(".weight"):
            candidates.append(s)
    candidates.extend([f"{name}.weight", name])
    for st_name in obj.get("source_tensors", ()):
        s = str(st_name)
        if s not in candidates:
            candidates.append(s)

    # Prefix swap fallback (model.language_model. <-> model.)
    extra: list[str] = []
    for cand in candidates:
        if cand.startswith("model.language_model."):
            extra.append("model." + cand[len("model.language_model.") :])
        elif cand.startswith("model.") and not cand.startswith("model.language_model."):
            extra.append("model.language_model." + cand[len("model.") :])
    candidates.extend(extra)

    for cand in candidates:
        if cand in bf16_src.tensors:
            return cand
    return None


def _resolve_hc_norm_tensor_name(
    bf16_src: ma.SafeTensorSource,
    hc_module_name: str,
) -> str | None:
    """Locate companion `hc_norm.weight` for an `input_mix_weight_down` HC module."""
    if "." not in hc_module_name:
        return None
    hc_prefix = hc_module_name.rsplit(".", 1)[0]
    candidates = [f"{hc_prefix}.hc_norm.weight", f"{hc_prefix}.hc_norm"]
    if hc_prefix.startswith("model.language_model."):
        alt = "model." + hc_prefix[len("model.language_model.") :]
        candidates.extend([f"{alt}.hc_norm.weight", f"{alt}.hc_norm"])
    elif hc_prefix.startswith("model."):
        alt = "model.language_model." + hc_prefix[len("model.") :]
        candidates.extend([f"{alt}.hc_norm.weight", f"{alt}.hc_norm"])
    for cand in candidates:
        if cand in bf16_src.tensors:
            return cand
    return None


def _canonical_calib_module_key(raw_key: str) -> tuple[str, bool]:
    """Normalize a calibration array key to `(module_name, already_fwht_rotated)`."""
    k = str(raw_key).strip()
    already_rot = ("rot_" in k) or ("fwht" in k.lower())
    for pref in _CALIB_KEY_PREFIXES:
        if k.startswith(pref):
            k = k[len(pref) :]
            break
    for suf in _CALIB_KEY_SUFFIXES:
        if k.endswith(suf):
            k = k[: -len(suf)]
            break
    return k, already_rot


class _CalibrationStore:
    """Lazy, low-RAM reader for optional HC calibration activations / Hessian diagonals in `--calib-dir`."""

    def __init__(self, calib_dir: Path | None) -> None:
        self.calib_dir = Path(calib_dir).expanduser().resolve() if calib_dir is not None else None
        self.discovered_files: list[str] = []
        self._st_entries: dict[str, tuple[Path, str, bool]] = {}
        self._npz_entries: dict[str, tuple[Path, str, bool]] = {}
        self._json_diags: dict[str, tuple[np.ndarray, bool]] = {}
        if self.calib_dir is not None and self.calib_dir.is_dir():
            self._index_dir(self.calib_dir)

    @staticmethod
    def _is_hc_related_key(key: str) -> bool:
        return (
            "input_mix_weight_down" in key
            or "input_mix_weight_up" in key
            or "_hyper_connection." in key
            or "hyper_connection_mixer." in key
        )

    def _index_dir(self, root: Path) -> None:
        files: list[Path] = []
        for entry in sorted(root.iterdir()):
            if entry.is_file():
                files.append(entry)
            elif entry.is_dir() and not entry.name.startswith("."):
                for sub in sorted(entry.iterdir()):
                    if sub.is_file():
                        files.append(sub)

        for path in files:
            low = path.name.lower()
            if low.endswith(".safetensors") and "rotation_basis" not in low:
                try:
                    shard = ma.MappedShard(path, windowed=True)
                except Exception:
                    continue
                matched = False
                for tname in shard.tensors:
                    if not self._is_hc_related_key(tname):
                        continue
                    mod, is_rot = _canonical_calib_module_key(tname)
                    self._st_entries[mod] = (path, tname, is_rot)
                    matched = True
                if matched:
                    self.discovered_files.append(str(path))
            elif low.endswith(".npz"):
                try:
                    with np.load(path, allow_pickle=False) as zf:
                        keys = list(zf.files)
                except Exception:
                    continue
                matched = False
                for k in keys:
                    if not self._is_hc_related_key(k):
                        continue
                    mod, is_rot = _canonical_calib_module_key(k)
                    self._npz_entries[mod] = (path, k, is_rot)
                    matched = True
                if matched:
                    self.discovered_files.append(str(path))
            elif low.endswith(".json") and any(
                tok in low for tok in ("imatrix", "hessian", "calib", "hc_diag")
            ):
                try:
                    if path.stat().st_size > 128 * 1024 * 1024:
                        continue
                    doc = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(doc, dict):
                    continue
                containers = [doc]
                for subk in ("hessian_diag", "h_diag", "modules", "layers"):
                    if isinstance(doc.get(subk), dict):
                        containers.append(doc[subk])
                matched = False
                for container in containers:
                    for k, val in container.items():
                        if not isinstance(k, str) or not self._is_hc_related_key(k):
                            continue
                        vec = None
                        if isinstance(val, list) and val and isinstance(val[0], (int, float)):
                            vec = np.asarray(val, dtype=np.float32)
                        elif isinstance(val, dict):
                            for vk in ("h_diag", "hessian_diag", "diag", "second_moment"):
                                sub_v = val.get(vk)
                                if isinstance(sub_v, list) and sub_v and isinstance(sub_v[0], (int, float)):
                                    vec = np.asarray(sub_v, dtype=np.float32)
                                    break
                        if vec is not None and vec.ndim == 1:
                            mod, is_rot = _canonical_calib_module_key(k)
                            self._json_diags[mod] = (vec, is_rot)
                            matched = True
                if matched:
                    self.discovered_files.append(str(path))

    @property
    def matched_module_count(self) -> int:
        return len(set(self._st_entries) | set(self._npz_entries) | set(self._json_diags))

    def _lookup_key_variants(self, mod: str) -> list[str]:
        out = [mod]
        if mod.startswith("model.language_model."):
            out.append("model." + mod[len("model.language_model.") :])
        elif mod.startswith("model."):
            out.append("model.language_model." + mod[len("model.") :])
        return out

    def load_for_module(self, mod: str, expected_k: int) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
        """Return `(x_act_2d_or_none, h_diag_1d_or_none, already_fwht_rotated)` for `mod`."""
        for key in self._lookup_key_variants(mod):
            if key in self._st_entries:
                path, tname, is_rot = self._st_entries[key]
                shard = ma.MappedShard(path, windowed=True)
                info = shard.tensors[tname]
                view = shard.view(info)
                try:
                    if info.dtype == "F32":
                        arr = np.frombuffer(view, dtype="<f4").copy().reshape(info.shape)
                    elif info.dtype == "BF16":
                        arr = ma._bf16_u16_to_float32(np.frombuffer(view, dtype="<u2").copy()).reshape(info.shape)
                    elif info.dtype == "F16":
                        arr = np.frombuffer(view, dtype="<f2").astype(np.float32).reshape(info.shape)
                    else:
                        continue
                finally:
                    view.release()
                if arr.ndim == 2 and int(arr.shape[1]) == expected_k and int(arr.shape[0]) > 0:
                    return np.ascontiguousarray(arr, dtype=np.float32), None, is_rot
                if arr.ndim == 1 and int(arr.shape[0]) == expected_k:
                    return None, np.ascontiguousarray(arr, dtype=np.float32), is_rot
            if key in self._npz_entries:
                path, zkey, is_rot = self._npz_entries[key]
                with np.load(path, allow_pickle=False) as zf:
                    arr = np.asarray(zf[zkey], dtype=np.float32)
                if arr.ndim == 2 and int(arr.shape[1]) == expected_k and int(arr.shape[0]) > 0:
                    return np.ascontiguousarray(arr, dtype=np.float32), None, is_rot
                if arr.ndim == 1 and int(arr.shape[0]) == expected_k:
                    return None, np.ascontiguousarray(arr, dtype=np.float32), is_rot
            if key in self._json_diags:
                vec, is_rot = self._json_diags[key]
                if vec.ndim == 1 and int(vec.shape[0]) == expected_k:
                    return None, vec.copy(), is_rot
        return None, None, False


def _open_metal_encoder(encoder_dylib: Path | None) -> tuple[Any | None, str]:
    """Open `MetalGaussEncoder` from an explicit dylib/dir path or auto-discovered build dir."""
    try:
        from m5_mivfp4_metal import (
            ENCODER_DYLIB_NAME,
            ENCODER_METALLIB_NAME,
            MetalGaussEncoder,
            discover_metal_encoder_dir,
        )
    except Exception:
        return None, "cpu_numpy_fallback"

    enc_dir: Path | None = None
    if encoder_dylib is not None:
        cand = Path(encoder_dylib).expanduser().resolve()
        enc_dir = cand.parent if cand.is_file() else cand
        if not (
            enc_dir.is_dir()
            and (enc_dir / ENCODER_DYLIB_NAME).is_file()
            and (enc_dir / ENCODER_METALLIB_NAME).is_file()
        ):
            print(
                f"[repack_qwen4_p3] warning: Metal encoder bundle incomplete at {enc_dir}; "
                "falling back to exact NumPy Gaussian fitter",
                file=sys.stderr,
                flush=True,
            )
            return None, "cpu_numpy_fallback"
    else:
        enc_dir = discover_metal_encoder_dir(None)

    if enc_dir is None:
        return None, "cpu_numpy_fallback"
    try:
        fitter = MetalGaussEncoder(enc_dir)
        return fitter, str(enc_dir / ENCODER_DYLIB_NAME)
    except Exception as exc:
        print(
            f"[repack_qwen4_p3] warning: unable to initialize Metal encoder at {enc_dir} ({exc}); "
            "falling back to exact NumPy Gaussian fitter",
            file=sys.stderr,
            flush=True,
        )
        return None, "cpu_numpy_fallback"


def _sqnr_db_from_sums(sig_sq: float, sse: float) -> float:
    if sse <= 0.0:
        return float("inf")
    if sig_sq <= 0.0:
        return 0.0
    return 10.0 * math.log10(sig_sq / sse)


def _encode_hc_matrix_mivfp4_fwht64(
    w_bf16_f32: np.ndarray,
    *,
    module_name: str,
    use: str,
    bf16_src: ma.SafeTensorSource,
    calib_store: _CalibrationStore,
    metal_fitter: Any | None,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float, float, str]:
    """Apply `FWHT-64` to BF16 HC weight and encode to `mivfp4_gauss_g64_s16_v1`.

    Returns `(codes_u8, ms_u32, weight_sqnr_db, weighted_sqnr_db, effective_sqnr_db, sse, sig_sq, calib_mode)`.
    """
    rows, logical_k = int(w_bf16_f32.shape[0]), int(w_bf16_f32.shape[1])
    if logical_k < 64 or (logical_k % 64) != 0:
        raise ValueError(f"HC matrix {module_name} requires K divisible by 64, got {w_bf16_f32.shape}")

    w_rot = np.ascontiguousarray(w_bf16_f32, dtype=np.float32).copy()
    ma.fwht64_f32_inplace(w_rot)

    x_act, h_diag, already_rot = calib_store.load_for_module(module_name, logical_k)
    calib_mode = "fwht64_gauss_weight"
    x_rot: np.ndarray | None = None
    h_rot_diag: np.ndarray | None = None

    if x_act is not None:
        x_rot = np.ascontiguousarray(x_act, dtype=np.float32).copy()
        if not already_rot:
            ma.fwht64_f32_inplace(x_rot)
        codes_u8, ms_u32, _, _ = mq.gptq_mivfp4_quantize_2d(
            w_rot, None, x_rot_f32=x_rot, codebook="gauss"
        )
        calib_mode = "calib_dir_activations_gptq"
    elif h_diag is not None:
        h_pos = np.maximum(np.asarray(h_diag, dtype=np.float32).reshape(-1), np.float32(1e-8))
        if already_rot:
            h_rot_diag = h_pos
            codes_u8, ms_u32, _, _ = ma.quantize_mivfp4_f32(
                w_rot, codebook="gauss", hessian_diag=h_rot_diag, wls_iters=2
            )
        else:
            # Under block-64 orthogonal H_64, diag(H_64 diag(h) H_64^T) is exact group mean per 64-block.
            # Within each independent 64-group, a constant diagonal weight cancels out of per-group WLS,
            # so MetalGaussEncoder is mathematically identical to weighted quantize_mivfp4_f32!
            h_rot_diag = np.repeat(np.mean(h_pos.reshape(-1, 64), axis=1), 64).astype(np.float32)
            if metal_fitter is not None:
                codes_u8, ms_u32, _, _ = metal_fitter.quantize(w_rot)
            else:
                codes_u8, ms_u32, _, _ = ma.quantize_mivfp4_f32(
                    w_rot, codebook="gauss", hessian_diag=h_rot_diag, wls_iters=2
                )
        calib_mode = "calib_dir_hessian"
    else:
        if metal_fitter is not None:
            codes_u8, ms_u32, _, _ = metal_fitter.quantize(w_rot)
        else:
            codes_u8, ms_u32, _, _ = ma.quantize_mivfp4_f32(w_rot, codebook="gauss", wls_iters=2)
        if use == "qwen4_hc_down":
            norm_t = _resolve_hc_norm_tensor_name(bf16_src, module_name)
            if norm_t is not None and bf16_src.tensors[norm_t].dtype in _FLOAT_SRC_DTYPES:
                gamma = ma._read_raw_float_or_fp8_f32(bf16_src, norm_t).reshape(-1)
                if gamma.size == logical_k:
                    g_eff = np.float32(1.0) + gamma
                    h_pre = np.maximum(g_eff * g_eff, np.float32(1e-8))
                    h_rot_diag = np.repeat(np.mean(h_pre.reshape(-1, 64), axis=1), 64).astype(
                        np.float32
                    )
                    calib_mode = "hc_norm_gamma_proxy"

    recon_rot = ma.decode_mivfp4_arrays_f32(codes_u8, ms_u32, "gauss")[:, :logical_k]
    diff_rot = recon_rot - w_rot
    sig_sq = ma._f64_sq_sum(w_rot)
    sse = ma._f64_sq_sum(diff_rot)
    weight_sqnr_db = _sqnr_db_from_sums(sig_sq, sse)

    if x_rot is not None:
        x64 = x_rot.astype(np.float64)
        y_ref = x64 @ w_rot.astype(np.float64).T
        y_err = x64 @ diff_rot.astype(np.float64).T
        weighted_sqnr_db = _sqnr_db_from_sums(
            float(np.sum(y_ref * y_ref)), float(np.sum(y_err * y_err))
        )
    elif h_rot_diag is not None:
        h64 = np.maximum(h_rot_diag.astype(np.float64), 1e-12)
        w_sig_sq = float(np.sum((w_rot.astype(np.float64) ** 2) * h64[None, :]))
        w_sse = float(np.sum((diff_rot.astype(np.float64) ** 2) * h64[None, :]))
        weighted_sqnr_db = _sqnr_db_from_sums(w_sig_sq, w_sse)
    else:
        weighted_sqnr_db = weight_sqnr_db

    effective_sqnr_db = min(weight_sqnr_db, weighted_sqnr_db)
    return (
        codes_u8,
        ms_u32,
        weight_sqnr_db,
        weighted_sqnr_db,
        effective_sqnr_db,
        sse,
        sig_sq,
        calib_mode,
    )


def _write_zeros(out_f: BinaryIO, count: int, obj_sha: Any | None = None) -> None:
    remaining = int(count)
    while remaining > 0:
        n = min(remaining, len(_ZERO_BLOCK))
        chunk = _ZERO_BLOCK[:n]
        out_f.write(chunk)
        if obj_sha is not None:
            obj_sha.update(chunk)
        remaining -= n


def _align_payload_cursor(
    out_f: BinaryIO,
    cursor: int,
    alignment: int,
    obj_sha: Any | None = None,
) -> int:
    aligned = ma.align_up(cursor, alignment)
    if aligned > cursor:
        _write_zeros(out_f, aligned - cursor, obj_sha=obj_sha)
    return aligned


def _stream_copy_passthrough_object(
    src_fd: int,
    src_payload_offset: int,
    src_obj: dict[str, Any],
    out_f: BinaryIO,
    dst_obj_begin: int,
    *,
    chunk_bytes: int,
    rehash: bool,
) -> tuple[dict[str, Any], int]:
    """Stream-copy an untouched `.miv` object span in `chunk_bytes` chunks with exact offsets."""
    src_obj_off = int(src_obj["object_offset"])
    src_obj_bytes = int(src_obj["object_bytes"])
    if src_obj_off % ma.OBJECT_ALIGNMENT != 0 or src_obj_bytes <= 0:
        raise ValueError(f"Invalid source object span for {src_obj.get('name')}")

    # Verify relative plane offsets are valid before verbatim span copy
    src_planes = src_obj["planes"]
    rel_planes: list[tuple[dict[str, Any], int]] = []
    prev_rel_end = 0
    for pl in src_planes:
        rel_off = int(pl["offset"]) - src_obj_off
        p_bytes = int(pl["bytes"])
        if rel_off < prev_rel_end or (rel_off % ma.PLANE_ALIGNMENT) != 0 or p_bytes <= 0:
            raise ValueError(f"Invalid source plane layout for {src_obj.get('name')}/{pl.get('kind')}")
        rel_planes.append((pl, rel_off))
        prev_rel_end = rel_off + p_bytes
    if prev_rel_end != src_obj_bytes:
        raise ValueError(f"Source object trailing bytes mismatch for {src_obj.get('name')}")

    obj_hasher = hashlib.sha256() if rehash else None
    plane_states: list[tuple[int, int, int, Any]] = []
    if rehash:
        for pl, rel_off in rel_planes:
            plane_states.append((rel_off, rel_off + int(pl["bytes"]), 0, hashlib.sha256()))

    pos = 0
    src_abs_base = src_payload_offset + src_obj_off
    while pos < src_obj_bytes:
        take = min(chunk_bytes, src_obj_bytes - pos)
        data = ma._pread_all(src_fd, take, src_abs_base + pos)
        out_f.write(data)
        if obj_hasher is not None:
            mv = memoryview(data)
            obj_hasher.update(mv)
            seg_end = pos + take
            for idx, (p_start, p_end, p_crc, p_sha) in enumerate(plane_states):
                ov_s = max(pos, p_start)
                ov_e = min(seg_end, p_end)
                if ov_s < ov_e:
                    sub = mv[ov_s - pos : ov_e - pos]
                    p_crc = ma.crc32(sub, p_crc)
                    p_sha.update(sub)
                    plane_states[idx] = (p_start, p_end, p_crc, p_sha)
        pos += take

    if obj_hasher is not None:
        actual_obj_sha = obj_hasher.hexdigest()
        if actual_obj_sha != src_obj["object_sha256"]:
            raise ValueError(
                f"Passthrough object SHA-256 mismatch on {src_obj['name']}: "
                f"{actual_obj_sha} != {src_obj['object_sha256']}"
            )
        for (pl, _), (_, _, p_crc, p_sha) in zip(rel_planes, plane_states, strict=True):
            if f"{p_crc:08x}" != pl["crc32"] or p_sha.hexdigest() != pl["sha256"]:
                raise ValueError(
                    f"Passthrough plane checksum mismatch on {src_obj['name']}/{pl['kind']}"
                )

    new_planes = [
        {
            **pl,
            "offset": dst_obj_begin + rel_off,
        }
        for pl, rel_off in rel_planes
    ]
    new_obj = {
        **src_obj,
        "object_offset": dst_obj_begin,
        "object_bytes": src_obj_bytes,
        "planes": new_planes,
    }
    return new_obj, dst_obj_begin + src_obj_bytes


def _write_mivfp4_2d_object(
    out_f: BinaryIO,
    src_obj: dict[str, Any],
    codes_u8: np.ndarray,
    ms_u32: np.ndarray,
    dst_obj_begin: int,
) -> tuple[dict[str, Any], int]:
    """Pack and write a 2D `mivfp4_gauss_g64_s16_v1` (`mivfp4_nax_lane_g64_v2`, `fwht64`) object."""
    shape = [int(d) for d in src_obj["shape"]]
    padded_k = ma.align_up(int(shape[-1]), 64)
    packed_planes = ma._pack_mivfp4_planes(
        codes_u8, ms_u32, shape, padded_k, "mivfp4_nax_lane_g64_v2"
    )
    cursor = dst_obj_begin
    obj_sha = hashlib.sha256()
    plane_records: list[dict[str, Any]] = []
    for p_kind, arr in packed_planes:
        cursor = _align_payload_cursor(out_f, cursor, ma.PLANE_ALIGNMENT, obj_sha=obj_sha)
        p_off = cursor
        mv = memoryview(np.ascontiguousarray(arr)).cast("B")
        out_f.write(mv)
        p_crc = ma.crc32(mv)
        p_sha = hashlib.sha256(mv).hexdigest()
        obj_sha.update(mv)
        cursor += len(mv)
        plane_records.append(
            {
                "kind": p_kind,
                "offset": p_off,
                "bytes": len(mv),
                "alignment": ma.PLANE_ALIGNMENT,
                "crc32": f"{p_crc:08x}",
                "sha256": p_sha,
            }
        )
    new_obj: dict[str, Any] = {
        "id": int(src_obj["id"]),
        "name": str(src_obj["name"]),
        "format": "mivfp4_gauss_g64_s16_v1",
        "layout": "mivfp4_nax_lane_g64_v2",
        "shape": shape,
        "padded_k": padded_k,
        "object_offset": dst_obj_begin,
        "object_bytes": cursor - dst_obj_begin,
        "object_sha256": obj_sha.hexdigest(),
        "planes": plane_records,
        "source_tensors": list(src_obj["source_tensors"]),
        "input_transform": "fwht64",
    }
    return new_obj, cursor


def _stream_colocate_moe_gate_up(
    src_fd: int,
    src_payload_offset: int,
    gate_obj: dict[str, Any],
    up_obj: dict[str, Any],
    out_f: BinaryIO,
    dst_obj_begin: int,
    *,
    experts_per_chunk: int,
) -> tuple[dict[str, Any], int]:
    """Stream-interleave `(gate_proj, up_proj)` into `mivfp4_expert_gate_up_colocated_g64_v1`."""
    shape = [int(d) for d in gate_obj["shape"]]
    experts, expert_rows, _logical_k = shape[0], shape[1], shape[2]
    padded_k = int(gate_obj["padded_k"])
    padded_n = ma.align_up(expert_rows, 16)
    tiles_n = padded_n // 16
    groups = padded_k // 64
    r4 = padded_n // 4

    g_planes = {str(p["kind"]): p for p in gate_obj["planes"]}
    u_planes = {str(p["kind"]): p for p in up_obj["planes"]}
    g_codes_off = src_payload_offset + int(g_planes["nax_codes"]["offset"])
    u_codes_off = src_payload_offset + int(u_planes["nax_codes"]["offset"])
    g_ms_off = src_payload_offset + int(g_planes["nax_ms"]["offset"])
    u_ms_off = src_payload_offset + int(u_planes["nax_ms"]["offset"])

    per_exp_codes = tiles_n * groups * 512
    per_exp_ms = groups * padded_n * 4
    expected_coloc_codes = experts * tiles_n * groups * 1024
    expected_coloc_ms = experts * groups * r4 * 32
    step = max(1, int(experts_per_chunk))

    cursor = dst_obj_begin
    obj_sha = hashlib.sha256()

    # Plane 0: interleaved `nax_codes` [E, tiles_n, groups, 2, 512]
    cursor = _align_payload_cursor(out_f, cursor, ma.PLANE_ALIGNMENT, obj_sha=obj_sha)
    p0_off = cursor
    p0_crc = 0
    p0_sha = hashlib.sha256()
    for e0 in range(0, experts, step):
        ce = min(step, experts - e0)
        g_raw = ma._pread_all(src_fd, ce * per_exp_codes, g_codes_off + e0 * per_exp_codes)
        u_raw = ma._pread_all(src_fd, ce * per_exp_codes, u_codes_off + e0 * per_exp_codes)
        inter = ma.interleave_mivfp4_expert_gate_up_codes(
            np.frombuffer(g_raw, dtype=np.uint8),
            np.frombuffer(u_raw, dtype=np.uint8),
            num_experts=ce,
            expert_rows=expert_rows,
            padded_k=padded_k,
        )
        mv = memoryview(inter).cast("B")
        out_f.write(mv)
        p0_crc = ma.crc32(mv, p0_crc)
        p0_sha.update(mv)
        obj_sha.update(mv)
        cursor += len(mv)
        del g_raw, u_raw, inter, mv
    if cursor - p0_off != expected_coloc_codes:
        raise RuntimeError(
            f"Colocated nax_codes byte count mismatch on {gate_obj['name']}: "
            f"{cursor - p0_off} != {expected_coloc_codes}"
        )

    # Plane 1: interleaved `nax_ms` [E, groups, padded_n // 4, 2, 4] uint32
    cursor = _align_payload_cursor(out_f, cursor, ma.PLANE_ALIGNMENT, obj_sha=obj_sha)
    p1_off = cursor
    p1_crc = 0
    p1_sha = hashlib.sha256()
    for e0 in range(0, experts, step):
        ce = min(step, experts - e0)
        g_raw = ma._pread_all(src_fd, ce * per_exp_ms, g_ms_off + e0 * per_exp_ms)
        u_raw = ma._pread_all(src_fd, ce * per_exp_ms, u_ms_off + e0 * per_exp_ms)
        inter = ma.interleave_mivfp4_expert_gate_up_ms(
            np.frombuffer(g_raw, dtype=np.uint32),
            np.frombuffer(u_raw, dtype=np.uint32),
            num_experts=ce,
            expert_rows=expert_rows,
            padded_k=padded_k,
        )
        mv = memoryview(inter).cast("B")
        out_f.write(mv)
        p1_crc = ma.crc32(mv, p1_crc)
        p1_sha.update(mv)
        obj_sha.update(mv)
        cursor += len(mv)
        del g_raw, u_raw, inter, mv
    if cursor - p1_off != expected_coloc_ms:
        raise RuntimeError(
            f"Colocated nax_ms byte count mismatch on {gate_obj['name']}: "
            f"{cursor - p1_off} != {expected_coloc_ms}"
        )

    new_obj: dict[str, Any] = {
        "id": int(gate_obj["id"]),
        "name": str(gate_obj["name"]),
        "format": str(gate_obj["format"]),
        "layout": ma._MIVFP4_COLOCATED_LAYOUT,
        "shape": shape,
        "padded_k": padded_k,
        "object_offset": dst_obj_begin,
        "object_bytes": cursor - dst_obj_begin,
        "object_sha256": obj_sha.hexdigest(),
        "planes": [
            {
                "kind": "nax_codes",
                "offset": p0_off,
                "bytes": expected_coloc_codes,
                "alignment": ma.PLANE_ALIGNMENT,
                "crc32": f"{p0_crc:08x}",
                "sha256": p0_sha.hexdigest(),
            },
            {
                "kind": "nax_ms",
                "offset": p1_off,
                "bytes": expected_coloc_ms,
                "alignment": ma.PLANE_ALIGNMENT,
                "crc32": f"{p1_crc:08x}",
                "sha256": p1_sha.hexdigest(),
            },
        ],
        "source_tensors": list(gate_obj["source_tensors"]),
    }
    if gate_obj.get("input_transform", "none") != "none":
        new_obj["input_transform"] = str(gate_obj["input_transform"])
    return new_obj, cursor


def _write_colocated_alias_object(
    out_f: BinaryIO,
    up_obj: dict[str, Any],
    gate_name: str,
    dst_obj_begin: int,
) -> tuple[dict[str, Any], int]:
    """Emit a 256-byte zero-stub `mivfp4_expert_colocated_alias_v1` object pointing to `gate_name`."""
    out_f.write(ma._MIVFP4_COLOCATED_ALIAS_ZEROS)
    stub_bytes = ma._MIVFP4_COLOCATED_ALIAS_BYTES
    new_obj: dict[str, Any] = {
        "id": int(up_obj["id"]),
        "name": str(up_obj["name"]),
        "format": str(up_obj["format"]),
        "layout": ma._MIVFP4_COLOCATED_ALIAS_LAYOUT,
        "colocated_with": gate_name,
        "shape": [int(d) for d in up_obj["shape"]],
        "padded_k": int(up_obj["padded_k"]),
        "object_offset": dst_obj_begin,
        "object_bytes": stub_bytes,
        "object_sha256": ma._MIVFP4_COLOCATED_ALIAS_SHA256,
        "planes": [
            {
                "kind": ma._MIVFP4_COLOCATED_ALIAS_PLANE_KIND,
                "offset": dst_obj_begin,
                "bytes": stub_bytes,
                "alignment": ma.PLANE_ALIGNMENT,
                "crc32": ma._MIVFP4_COLOCATED_ALIAS_CRC32,
                "sha256": ma._MIVFP4_COLOCATED_ALIAS_SHA256,
            }
        ],
        "source_tensors": list(up_obj["source_tensors"]),
    }
    if up_obj.get("input_transform", "none") != "none":
        new_obj["input_transform"] = str(up_obj["input_transform"])
    return new_obj, dst_obj_begin + stub_bytes


def _copy_sidecars(
    src_model_dir: Path,
    bf16_dir: Path | None,
    out_model_dir: Path,
    *,
    effective_bpw: float,
    tier_label: str,
    has_mtp_artifact: bool = False,
) -> list[str]:
    """Copy `config.json`, `tokenizer*`, `model_pack.json`, and `miv_rotation_basis.safetensors`."""
    copied: list[str] = []
    out_model_dir.mkdir(parents=True, exist_ok=True)

    # 1. config.json (prefer src_model_dir, fallback to bf16_dir)
    cfg_src = (
        src_model_dir / "config.json"
        if (src_model_dir / "config.json").is_file()
        else (
            bf16_dir / "config.json"
            if bf16_dir is not None and (bf16_dir / "config.json").is_file()
            else None
        )
    )
    if cfg_src is not None:
        cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
        q_block = cfg.get("quantization")
        if isinstance(q_block, dict):
            q_block["effective_bpw"] = round(effective_bpw, 2)
        (out_model_dir / "config.json").write_text(
            json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        copied.append("config.json")

    # 2. tokenizer* and standard companion files (src_model_dir first, fallback bf16_dir)
    side_names: set[str] = set(mq._TOKENIZER_SIDE_FILES)
    for base_dir in (src_model_dir, bf16_dir):
        if base_dir is None or not base_dir.is_dir():
            continue
        for entry in base_dir.iterdir():
            if entry.is_file() and entry.name.startswith("tokenizer"):
                side_names.add(entry.name)
    for fname in sorted(side_names):
        s_file = src_model_dir / fname
        if not s_file.is_file() and bf16_dir is not None:
            s_file = bf16_dir / fname
        if s_file.is_file():
            dst_file = out_model_dir / fname
            if s_file.resolve() != dst_file.resolve():
                shutil.copy2(s_file, dst_file)
            copied.append(fname)

    # 3. model_pack.json
    pack_src = src_model_dir / "model_pack.json"
    if pack_src.is_file():
        pack_meta = json.loads(pack_src.read_text(encoding="utf-8"))
        pack_meta["effective_bpw"] = round(effective_bpw, 2)
    else:
        pack_meta = {
            "schema": "ninfer-metal-model-pack-v1",
            "provider_id": "io.ninfer.metal",
            "engine_id": "m5rt",
            "artifact": "model.miv",
            "quant_format": tier_label,
            "effective_bpw": round(effective_bpw, 2),
        }
    if has_mtp_artifact and not pack_meta.get("mtp_artifact"):
        pack_meta["mtp_artifact"] = "mtp.miv"
    (out_model_dir / "model_pack.json").write_text(
        json.dumps(pack_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    copied.append("model_pack.json")

    # 4. miv_rotation_basis.safetensors (if present)
    basis_src = src_model_dir / "miv_rotation_basis.safetensors"
    if basis_src.is_file():
        basis_dst = out_model_dir / "miv_rotation_basis.safetensors"
        if basis_src.resolve() != basis_dst.resolve():
            shutil.copy2(basis_src, basis_dst)
        copied.append("miv_rotation_basis.safetensors")

    # 5. Companion engram.miv (if present, copied untouched)
    engram_src = src_model_dir / "engram.miv"
    if engram_src.is_file():
        engram_dst = out_model_dir / "engram.miv"
        if engram_src.resolve() != engram_dst.resolve():
            shutil.copy2(engram_src, engram_dst)
        copied.append("engram.miv")

    return copied


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".tmp.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _plan_and_repack_single_miv(
    *,
    src_miv_path: Path,
    out_miv_path: Path | None,
    bf16_path: Path | None,
    bf16_src: ma.SafeTensorSource | None,
    calib_store: _CalibrationStore,
    metal_fitter: Any | None,
    hc_min_sqnr_db: float,
    colocate_moe_gate_up: bool,
    include_mtp: bool,
    keep_mtp_hc_q8: bool,
    no_hc_quant: bool,
    dry_run: bool,
    chunk_mib: int,
    experts_per_chunk: int,
    rehash_passthrough: bool,
    verify_output: bool,
    t0: float,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Plan (and optionally repack) a single `.miv` artifact file."""
    src_summary, src_manifest = ma.read_artifact(src_miv_path, verify_payload=False)
    src_version = int(src_summary["container_version"])
    if src_version != ma.VERSION_V2:
        raise ValueError(f"P3 repack requires .miv container version 2, got v{src_version}")
    src_payload_offset = int(src_summary["payload_offset"])
    src_manifest_bytes = int(src_summary["manifest_bytes"])
    src_magic = str(src_summary["container_magic"]).encode("ascii")

    src_objects: list[dict[str, Any]] = src_manifest["objects"]
    src_by_name: dict[str, dict[str, Any]] = {str(o["name"]): o for o in src_objects}

    hc_candidates: dict[str, str] = {}
    hc_inject_kept: list[str] = []
    hc_skipped_mtp: list[str] = []
    coloc_gate_to_up: dict[str, dict[str, Any]] = {}
    coloc_up_to_gate: dict[str, str] = {}
    coloc_skipped_mtp: list[str] = []
    shared_expert_untouched: list[str] = []

    for obj in src_objects:
        name = str(obj["name"])
        use = ma.infer_weight_use(name)
        shape = [int(d) for d in obj["shape"]]
        is_mtp = ma._is_mtp_object_name(name)

        if use == "qwen4_hc_inject":
            hc_inject_kept.append(name)
            continue

        if not no_hc_quant and use in _HC_TARGET_USES:
            if is_mtp and keep_mtp_hc_q8:
                hc_skipped_mtp.append(name)
                continue
            if len(shape) == 2 and shape[-1] >= 64 and (shape[-1] % 64) == 0:
                assert bf16_src is not None
                t_name = _resolve_bf16_tensor_name(bf16_src, obj)
                if t_name is None:
                    raise KeyError(
                        f"Missing BF16 source tensor in {bf16_path} for HC object '{name}'"
                    )
                t_info = bf16_src.tensors[t_name]
                if t_info.dtype not in _FLOAT_SRC_DTYPES:
                    raise ValueError(
                        f"HC source tensor '{t_name}' must be BF16/F16/F32, got {t_info.dtype}"
                    )
                if list(t_info.shape) != shape:
                    raise ValueError(
                        f"HC source tensor '{t_name}' shape {list(t_info.shape)} != .miv shape {shape}"
                    )
                hc_candidates[name] = t_name
            continue

        if use in ("moe_shared_expert_gate", "moe_shared_expert_up"):
            shared_expert_untouched.append(name)
            continue

        if (
            colocate_moe_gate_up
            and use == "moe_expert_gate"
            and str(obj["format"]) in ma._MIVFP4_FORMATS
            and len(shape) == 3
        ):
            if is_mtp and not include_mtp:
                coloc_skipped_mtp.append(name)
                continue
            if str(obj["layout"]) != "mivfp4_expert_nax_lane_g64_v2":
                continue
            if not name.endswith(".gate_proj"):
                raise ValueError(f"Unexpected moe_expert_gate name without '.gate_proj': {name}")
            up_name = name[: -len(".gate_proj")] + ".up_proj"
            up_obj = src_by_name.get(up_name)
            if up_obj is None:
                raise KeyError(f"Missing companion moe_expert_up '{up_name}' for '{name}'")
            if (
                str(up_obj["layout"]) != "mivfp4_expert_nax_lane_g64_v2"
                or str(up_obj["format"]) != str(obj["format"])
                or list(up_obj["shape"]) != shape
                or int(up_obj.get("padded_k", 0)) != int(obj.get("padded_k", 0))
                or str(up_obj.get("input_transform", "none"))
                != str(obj.get("input_transform", "none"))
            ):
                raise ValueError(
                    f"Incompatible gate/up expert pair: '{name}' vs '{up_name}'"
                )
            coloc_gate_to_up[name] = up_obj
            coloc_up_to_gate[up_name] = name

    hc_bytes_before = sum(int(src_by_name[n]["object_bytes"]) for n in hc_candidates)
    hc_bytes_projected = 0
    for n in hc_candidates:
        shp = [int(d) for d in src_by_name[n]["shape"]]
        pk = ma.align_up(shp[-1], 64)
        ps = ma._plan_plane_specs("mivfp4_gauss_g64_s16_v1", "mivfp4_nax_lane_g64_v2", shp, pk)
        c_est = 0
        for _, pb in ps:
            c_est = ma.align_up(c_est, ma.PLANE_ALIGNMENT) + pb
        hc_bytes_projected += c_est

    plan_part: dict[str, Any] = {
        "source_object_count": len(src_objects),
        "p3a_hc_candidates": len(hc_candidates),
        "p3a_hc_inject_untouched": len(hc_inject_kept),
        "p3a_hc_kept_q8_mtp": len(hc_skipped_mtp),
        "p3a_hc_skipped_mtp": len(hc_skipped_mtp),
        "p3a_hc_bytes_before": hc_bytes_before,
        "p3a_hc_bytes_projected_all_mivfp4": hc_bytes_projected,
        "p3a_hc_bytes_projected_saving": max(0, hc_bytes_before - hc_bytes_projected),
        "p3b_moe_colocated_pairs": len(coloc_gate_to_up),
        "p3b_moe_skipped_mtp_pairs": len(coloc_skipped_mtp),
        "p3b_shared_experts_untouched": len(shared_expert_untouched),
        "passthrough_objects": (
            len(src_objects) - len(hc_candidates) - 2 * len(coloc_gate_to_up)
        ),
    }
    if dry_run:
        return plan_part, None

    assert out_miv_path is not None
    out_miv_path.parent.mkdir(parents=True, exist_ok=True)
    reserved_payload_offset = ma.align_up(
        max(ma.HEADER_BYTES + src_manifest_bytes + 512 * 1024, ma.PAYLOAD_ALIGNMENT),
        ma.PAYLOAD_ALIGNMENT,
    )
    chunk_bytes = max(1, int(chunk_mib)) * 1024 * 1024

    tmp_fd, tmp_miv_name = tempfile.mkstemp(
        prefix=out_miv_path.name + ".repack.", dir=out_miv_path.parent
    )
    os.close(tmp_fd)
    tmp_miv_path = Path(tmp_miv_name)

    src_fd = os.open(src_miv_path, os.O_RDONLY)
    new_objects: list[dict[str, Any]] = []
    binding_format_overrides: dict[int, str] = {}
    hc_per_matrix: list[dict[str, Any]] = []
    coloc_pair_reports: list[dict[str, Any]] = []
    hc_quantized_count = 0
    hc_kept_q8_count = 0
    hc_actual_bytes_before = 0
    hc_actual_bytes_after = 0
    hc_total_sse = 0.0
    hc_total_sig_sq = 0.0
    passthrough_count = 0

    try:
        with tmp_miv_path.open("w+b") as out_f:
            out_f.seek(reserved_payload_offset)
            cursor = 0
            total_objs = len(src_objects)

            for idx, obj in enumerate(src_objects):
                name = str(obj["name"])
                oid = int(obj["id"])
                cursor = _align_payload_cursor(out_f, cursor, ma.OBJECT_ALIGNMENT)
                obj_begin = cursor

                if name in hc_candidates:
                    assert bf16_src is not None
                    t_name = hc_candidates[name]
                    use = ma.infer_weight_use(name)
                    w_f32 = ma._read_raw_float_or_fp8_f32(bf16_src, t_name)
                    (
                        codes_u8,
                        ms_u32,
                        w_sqnr,
                        wt_sqnr,
                        eff_sqnr,
                        sse_m,
                        sig_sq_m,
                        calib_mode,
                    ) = _encode_hc_matrix_mivfp4_fwht64(
                        w_f32,
                        module_name=name,
                        use=use,
                        bf16_src=bf16_src,
                        calib_store=calib_store,
                        metal_fitter=metal_fitter,
                    )
                    del w_f32
                    bytes_before = int(obj["object_bytes"])
                    hc_actual_bytes_before += bytes_before
                    if eff_sqnr < float(hc_min_sqnr_db):
                        new_obj, cursor = _stream_copy_passthrough_object(
                            src_fd,
                            src_payload_offset,
                            obj,
                            out_f,
                            obj_begin,
                            chunk_bytes=chunk_bytes,
                            rehash=rehash_passthrough,
                        )
                        decision = "kept_q8_guard"
                        hc_kept_q8_count += 1
                    else:
                        new_obj, cursor = _write_mivfp4_2d_object(
                            out_f, obj, codes_u8, ms_u32, obj_begin
                        )
                        binding_format_overrides[oid] = "mivfp4_gauss_g64_s16_v1"
                        decision = "mivfp4_fwht64"
                        hc_quantized_count += 1
                        hc_total_sse += sse_m
                        hc_total_sig_sq += sig_sq_m
                    del codes_u8, ms_u32
                    bytes_after = int(new_obj["object_bytes"])
                    hc_actual_bytes_after += bytes_after
                    hc_per_matrix.append(
                        {
                            "name": name,
                            "use": use,
                            "component": ma.classify_component_name(name),
                            "shape": [int(d) for d in obj["shape"]],
                            "decision": decision,
                            "weight_sqnr_db": None if math.isinf(w_sqnr) else round(w_sqnr, 3),
                            "weighted_sqnr_db": None if math.isinf(wt_sqnr) else round(wt_sqnr, 3),
                            "effective_sqnr_db": None if math.isinf(eff_sqnr) else round(eff_sqnr, 3),
                            "bytes_before": bytes_before,
                            "bytes_after": bytes_after,
                            "calib_mode": calib_mode,
                        }
                    )
                    new_objects.append(new_obj)
                elif name in coloc_gate_to_up:
                    up_obj = coloc_gate_to_up[name]
                    new_obj, cursor = _stream_colocate_moe_gate_up(
                        src_fd,
                        src_payload_offset,
                        obj,
                        up_obj,
                        out_f,
                        obj_begin,
                        experts_per_chunk=experts_per_chunk,
                    )
                    coloc_pair_reports.append(
                        {
                            "gate": name,
                            "up": str(up_obj["name"]),
                            "component": ma.classify_component_name(name),
                            "shape": [int(d) for d in obj["shape"]],
                            "colocated_codes_bytes": int(new_obj["planes"][0]["bytes"]),
                            "colocated_ms_bytes": int(new_obj["planes"][1]["bytes"]),
                        }
                    )
                    new_objects.append(new_obj)
                    gc.collect()
                elif name in coloc_up_to_gate:
                    new_obj, cursor = _write_colocated_alias_object(
                        out_f, obj, coloc_up_to_gate[name], obj_begin
                    )
                    new_objects.append(new_obj)
                else:
                    new_obj, cursor = _stream_copy_passthrough_object(
                        src_fd,
                        src_payload_offset,
                        obj,
                        out_f,
                        obj_begin,
                        chunk_bytes=chunk_bytes,
                        rehash=rehash_passthrough,
                    )
                    passthrough_count += 1
                    new_objects.append(new_obj)

                if (idx + 1) % 200 == 0 or (idx + 1) == total_objs:
                    elapsed_so_far = time.monotonic() - t0
                    print(
                        f"[repack_qwen4_p3] {src_miv_path.name}: {idx + 1}/{total_objs} objects "
                        f"({cursor / float(1 << 30):.2f} GiB written, {elapsed_so_far:.1f}s)",
                        file=sys.stderr,
                        flush=True,
                    )

            payload_bytes = cursor

            new_bindings: list[dict[str, Any]] = []
            for b in src_manifest["bindings"]:
                b_oid = int(b["object_id"])
                if b_oid in binding_format_overrides:
                    new_bindings.append({**b, "format": binding_format_overrides[b_oid]})
                else:
                    new_bindings.append(dict(b))

            flags, computed_features = ma._compute_v2_flags_and_features(
                new_objects, fwht64_o_proj=False
            )
            merged_features = dict(src_manifest.get("format_features", {}))
            merged_features.update(computed_features)
            if hc_quantized_count > 0:
                merged_features["qwen4_hc_quant"] = "mivfp4_fwht64"
            if coloc_pair_reports:
                merged_features["colocated_moe_gate_up"] = True

            new_manifest: dict[str, Any] = {
                "schema": str(src_manifest["schema"]),
                "container_version": ma.VERSION_V2,
                "model": dict(src_manifest["model"]),
                "converter": dict(src_manifest["converter"]),
                "format_registry": ma._format_registry_for_objects(new_objects),
                "format_features": merged_features,
                "objects": new_objects,
                "views": [],
                "bindings": new_bindings,
                "payload_bytes": payload_bytes,
            }
            manifest_raw = ma.canonical_json(new_manifest)
            manifest_sha256 = hashlib.sha256(manifest_raw).hexdigest()
            manifest_crc = ma.crc32(manifest_raw)
            needs_fallback_rewrite = (
                ma.HEADER_BYTES + len(manifest_raw) > reserved_payload_offset
            )
            if not needs_fallback_rewrite:
                hdr_pre = ma.HEADER_STRUCT.pack(
                    src_magic,
                    ma.VERSION_V2,
                    ma.HEADER_BYTES,
                    ma.HEADER_BYTES,
                    len(manifest_raw),
                    reserved_payload_offset,
                    payload_bytes,
                    len(new_objects),
                    manifest_crc,
                    0,
                    flags,
                )
                hdr_crc = ma.crc32(hdr_pre[:56])
                header = ma.HEADER_STRUCT.pack(
                    src_magic,
                    ma.VERSION_V2,
                    ma.HEADER_BYTES,
                    ma.HEADER_BYTES,
                    len(manifest_raw),
                    reserved_payload_offset,
                    payload_bytes,
                    len(new_objects),
                    manifest_crc,
                    hdr_crc,
                    flags,
                )
                out_f.seek(0)
                out_f.write(header)
                out_f.write(manifest_raw)
                _write_zeros(
                    out_f, reserved_payload_offset - ma.HEADER_BYTES - len(manifest_raw)
                )
            out_f.flush()
            os.fsync(out_f.fileno())

        if needs_fallback_rewrite:
            final_payload_offset = ma.align_up(
                ma.HEADER_BYTES + len(manifest_raw), ma.PAYLOAD_ALIGNMENT
            )
            fb_fd, fb_name = tempfile.mkstemp(
                prefix=out_miv_path.name + ".fb.", dir=out_miv_path.parent
            )
            os.close(fb_fd)
            fb_path = Path(fb_name)
            try:
                hdr_pre = ma.HEADER_STRUCT.pack(
                    src_magic,
                    ma.VERSION_V2,
                    ma.HEADER_BYTES,
                    ma.HEADER_BYTES,
                    len(manifest_raw),
                    final_payload_offset,
                    payload_bytes,
                    len(new_objects),
                    manifest_crc,
                    0,
                    flags,
                )
                hdr_crc = ma.crc32(hdr_pre[:56])
                header = ma.HEADER_STRUCT.pack(
                    src_magic,
                    ma.VERSION_V2,
                    ma.HEADER_BYTES,
                    ma.HEADER_BYTES,
                    len(manifest_raw),
                    final_payload_offset,
                    payload_bytes,
                    len(new_objects),
                    manifest_crc,
                    hdr_crc,
                    flags,
                )
                with fb_path.open("wb") as fb_f, tmp_miv_path.open("rb") as old_f:
                    fb_f.write(header)
                    fb_f.write(manifest_raw)
                    _write_zeros(
                        fb_f, final_payload_offset - ma.HEADER_BYTES - len(manifest_raw)
                    )
                    old_f.seek(reserved_payload_offset)
                    rem = payload_bytes
                    while rem > 0:
                        blk = old_f.read(min(rem, chunk_bytes))
                        if not blk:
                            raise IOError("truncated payload during fallback copy")
                        fb_f.write(blk)
                        rem -= len(blk)
                    fb_f.flush()
                    os.fsync(fb_f.fileno())
                os.replace(fb_path, out_miv_path)
            finally:
                if fb_path.exists():
                    fb_path.unlink()
            if tmp_miv_path.exists():
                tmp_miv_path.unlink()
        else:
            os.replace(tmp_miv_path, out_miv_path)
    finally:
        os.close(src_fd)
        if tmp_miv_path.exists():
            tmp_miv_path.unlink()

    out_summary, _ = ma.read_artifact(out_miv_path, verify_payload=bool(verify_output))
    quantized_objs = [o for o in new_objects if not str(o["format"]).startswith("direct_")]
    res = {
        "out_summary": out_summary,
        "manifest_crc": manifest_crc,
        "manifest_sha256": manifest_sha256,
        "object_count": len(new_objects),
        "binding_count": len(new_bindings),
        "quantized_storage_bytes": sum(int(o["object_bytes"]) for o in quantized_objs),
        "quantized_logical_weights": sum(ma.product(o["shape"]) for o in quantized_objs),
        "format_counts": Counter(str(o["format"]) for o in new_objects),
        "layout_counts": Counter(str(o["layout"]) for o in new_objects),
        "fwht64_rotated_objects": sum(
            1 for o in new_objects if o.get("input_transform") == "fwht64"
        ),
        "hc_candidates_count": len(hc_candidates),
        "hc_quantized_count": hc_quantized_count,
        "hc_kept_q8_count": hc_kept_q8_count,
        "hc_inject_kept_count": len(hc_inject_kept),
        "hc_skipped_mtp_count": len(hc_skipped_mtp),
        "hc_actual_bytes_before": hc_actual_bytes_before,
        "hc_actual_bytes_after": hc_actual_bytes_after,
        "hc_total_sse": hc_total_sse,
        "hc_total_sig_sq": hc_total_sig_sq,
        "hc_per_matrix": hc_per_matrix,
        "coloc_pair_reports": coloc_pair_reports,
        "coloc_skipped_mtp_count": len(coloc_skipped_mtp),
        "shared_expert_untouched_count": len(shared_expert_untouched),
        "passthrough_count": passthrough_count,
        "src_manifest": src_manifest,
        "merged_features": merged_features,
    }
    return plan_part, res


def repack_qwen4_p3(
    *,
    src_miv: Path | str,
    bf16_dir: Path | str | None = None,
    calib_dir: Path | str | None = None,
    encoder_dylib: Path | str | None = None,
    hc_min_sqnr_db: float = 18.5,
    colocate_moe_gate_up: bool = False,
    include_mtp: bool = False,
    keep_mtp_hc_q8: bool = True,
    no_hc_quant: bool = False,
    out_dir: Path | str | None = None,
    dry_run: bool = False,
    chunk_mib: int = 64,
    experts_per_chunk: int = 32,
    rehash_passthrough: bool = False,
    verify_output: bool = False,
) -> dict[str, Any]:
    """Run Stage-2 P3 single-pass Trunk + MTP repack (or `--dry-run` plan).

    Supports both legacy single-file bundled `.miv` artifacts and decoupled
    three-file directories (`model.miv` + sibling `mtp.miv` + optional `engram.miv`).
    """
    t0 = time.monotonic()
    src_miv_path, src_model_dir = _resolve_src_miv(Path(src_miv))
    if not no_hc_quant and bf16_dir is None:
        raise ValueError("--bf16-dir is required unless --no-hc-quant is set")
    if not dry_run and out_dir is None:
        raise ValueError("--out-dir is required unless --dry-run is set")

    out_miv_path: Path | None = None
    out_model_dir: Path | None = None
    emit_sidecars = False
    if out_dir is not None:
        out_miv_path, out_model_dir, emit_sidecars = _resolve_out_paths(Path(out_dir))
        if out_miv_path.resolve() == src_miv_path.resolve():
            raise ValueError("Output .miv path must differ from --src-miv")

    src_mtp_cand = src_model_dir / "mtp.miv"
    has_sibling_mtp = (
        src_miv_path.name.lower() not in ("mtp.miv", "mtp.omlxm5")
        and src_mtp_cand.is_file()
        and (dry_run or emit_sidecars)
    )
    out_mtp_path: Path | None = (
        (out_model_dir / "mtp.miv")
        if (has_sibling_mtp and not dry_run and out_model_dir is not None)
        else None
    )

    bf16_path = Path(bf16_dir).expanduser().resolve() if bf16_dir is not None else None
    bf16_src: ma.SafeTensorSource | None = None
    calib_store = _CalibrationStore(Path(calib_dir) if calib_dir is not None else None)
    metal_fitter: Any | None = None
    encoder_backend = "disabled"

    try:
        if not no_hc_quant:
            assert bf16_path is not None
            bf16_src = ma.SafeTensorSource(bf16_path, None, windowed=True)

        targets: list[tuple[Path, Path | None]] = [(src_miv_path, out_miv_path)]
        if has_sibling_mtp:
            targets.append((src_mtp_cand, out_mtp_path))

        if not dry_run and not no_hc_quant:
            metal_fitter, encoder_backend = _open_metal_encoder(
                Path(encoder_dylib) if encoder_dylib is not None else None
            )

        plan_parts: list[dict[str, Any]] = []
        results: list[dict[str, Any]] = []
        for s_path, o_path in targets:
            pp, rr = _plan_and_repack_single_miv(
                src_miv_path=s_path,
                out_miv_path=o_path,
                bf16_path=bf16_path,
                bf16_src=bf16_src,
                calib_store=calib_store,
                metal_fitter=metal_fitter,
                hc_min_sqnr_db=hc_min_sqnr_db,
                colocate_moe_gate_up=colocate_moe_gate_up,
                include_mtp=include_mtp,
                keep_mtp_hc_q8=keep_mtp_hc_q8,
                no_hc_quant=no_hc_quant,
                dry_run=dry_run,
                chunk_mib=chunk_mib,
                experts_per_chunk=experts_per_chunk,
                rehash_passthrough=rehash_passthrough,
                verify_output=verify_output,
                t0=t0,
            )
            plan_parts.append(pp)
            if rr is not None:
                results.append(rr)

        def _sum_plan(key: str) -> int:
            return sum(int(p[key]) for p in plan_parts)

        if dry_run:
            dry_plan: dict[str, Any] = {
                "schema": "miv-qwen4-p3-repack-plan-v1",
                "dry_run": True,
                "source_miv": str(src_miv_path),
                "bf16_dir": str(bf16_path) if bf16_path is not None else None,
                "calib_dir": str(calib_store.calib_dir) if calib_store.calib_dir is not None else None,
                "calib_files_matched": calib_store.discovered_files,
                "calib_modules_matched": calib_store.matched_module_count,
                "encoder_dylib": str(Path(encoder_dylib).expanduser().resolve()) if encoder_dylib else None,
                "out_dir": str(out_model_dir) if out_model_dir is not None else None,
                "options": {
                    "hc_quant": not no_hc_quant,
                    "hc_min_sqnr_db": float(hc_min_sqnr_db),
                    "colocate_moe_gate_up": bool(colocate_moe_gate_up),
                    "include_mtp": bool(include_mtp),
                    "keep_mtp_hc_q8": bool(keep_mtp_hc_q8),
                },
                "source_object_count": _sum_plan("source_object_count"),
                "p3a_hc_candidates": _sum_plan("p3a_hc_candidates"),
                "p3a_hc_inject_untouched": _sum_plan("p3a_hc_inject_untouched"),
                "p3a_hc_kept_q8_mtp": _sum_plan("p3a_hc_kept_q8_mtp"),
                "p3a_hc_skipped_mtp": _sum_plan("p3a_hc_skipped_mtp"),
                "p3a_hc_bytes_before": _sum_plan("p3a_hc_bytes_before"),
                "p3a_hc_bytes_projected_all_mivfp4": _sum_plan("p3a_hc_bytes_projected_all_mivfp4"),
                "p3a_hc_bytes_projected_saving": _sum_plan("p3a_hc_bytes_projected_saving"),
                "p3b_moe_colocated_pairs": _sum_plan("p3b_moe_colocated_pairs"),
                "p3b_moe_skipped_mtp_pairs": _sum_plan("p3b_moe_skipped_mtp_pairs"),
                "p3b_shared_experts_untouched": _sum_plan("p3b_shared_experts_untouched"),
                "passthrough_objects": _sum_plan("passthrough_objects"),
                "elapsed_seconds": round(time.monotonic() - t0, 4),
            }
            if has_sibling_mtp:
                dry_plan["source_mtp_miv"] = str(src_mtp_cand)
            return dry_plan

        assert out_miv_path is not None and out_model_dir is not None
        main_res = results[0]
        out_summary = main_res["out_summary"]
        src_manifest = main_res["src_manifest"]
        merged_features = main_res["merged_features"]

        quant_storage_bytes = sum(int(r["quantized_storage_bytes"]) for r in results)
        quant_logical_weights = sum(int(r["quantized_logical_weights"]) for r in results)
        eff_bpw = (
            8.0 * quant_storage_bytes / float(quant_logical_weights)
            if quant_logical_weights > 0
            else 0.0
        )

        src_quant_report: dict[str, Any] | None = None
        for q_cand in (
            src_model_dir / "model.miv.quantization.json",
            src_model_dir / "model.miv.conversion.json",
        ):
            if q_cand.is_file():
                try:
                    src_quant_report = json.loads(q_cand.read_text(encoding="utf-8"))
                except Exception:
                    src_quant_report = None
                break

        tier_label = str(
            merged_features.get("mivfp4_tier")
            or src_manifest.get("model", {}).get("source_profile")
            or "mivfp4e"
        )
        copied_sidecars: list[str] = []
        if emit_sidecars:
            copied_sidecars = _copy_sidecars(
                src_model_dir,
                bf16_path,
                out_model_dir,
                effective_bpw=eff_bpw,
                tier_label=tier_label,
                has_mtp_artifact=(out_mtp_path is not None),
            )

        hc_per_matrix: list[dict[str, Any]] = []
        coloc_pair_reports: list[dict[str, Any]] = []
        fmt_counter: Counter[str] = Counter()
        lay_counter: Counter[str] = Counter()
        for r in results:
            hc_per_matrix.extend(r["hc_per_matrix"])
            coloc_pair_reports.extend(r["coloc_pair_reports"])
            fmt_counter.update(r["format_counts"])
            lay_counter.update(r["layout_counts"])

        hc_quantized_count = sum(int(r["hc_quantized_count"]) for r in results)
        hc_actual_bytes_before = sum(int(r["hc_actual_bytes_before"]) for r in results)
        hc_actual_bytes_after = sum(int(r["hc_actual_bytes_after"]) for r in results)
        hc_total_sse = sum(float(r["hc_total_sse"]) for r in results)
        hc_total_sig_sq = sum(float(r["hc_total_sig_sq"]) for r in results)

        quantized_sqnrs = [
            float(m["effective_sqnr_db"])
            for m in hc_per_matrix
            if m["decision"] == "mivfp4_fwht64" and m["effective_sqnr_db"] is not None
        ]
        all_sqnrs = [
            float(m["effective_sqnr_db"])
            for m in hc_per_matrix
            if m["effective_sqnr_db"] is not None
        ]
        agg_hc_sqnr = (
            _sqnr_db_from_sums(hc_total_sig_sq, hc_total_sse)
            if hc_quantized_count > 0
            else None
        )
        calib_modes_hist = dict(sorted(Counter(m["calib_mode"] for m in hc_per_matrix).items()))

        report: dict[str, Any] = {
            "schema": "miv-qwen4-p3-repack-report-v1",
            "artifact": str(out_miv_path),
            "output_dir": str(out_model_dir),
            "source_miv": str(src_miv_path),
            "bf16_dir": str(bf16_path) if bf16_path is not None else None,
            "calib_dir": str(calib_store.calib_dir) if calib_store.calib_dir is not None else None,
            "encoder_backend": encoder_backend,
            "options": {
                "hc_quant": not no_hc_quant,
                "hc_min_sqnr_db": float(hc_min_sqnr_db),
                "colocate_moe_gate_up": bool(colocate_moe_gate_up),
                "include_mtp": bool(include_mtp),
                "keep_mtp_hc_q8": bool(keep_mtp_hc_q8),
            },
            "artifact_bytes": int(out_summary["artifact_bytes"]),
            "manifest_crc32": f"{main_res['manifest_crc']:08x}",
            "manifest_sha256": main_res["manifest_sha256"],
            "payload_offset": int(out_summary["payload_offset"]),
            "payload_bytes": int(out_summary["payload_bytes"]),
            "object_count": sum(int(r["object_count"]) for r in results),
            "binding_count": sum(int(r["binding_count"]) for r in results),
            "effective_bpw": round(eff_bpw, 4),
            "quantized_logical_weights": quant_logical_weights,
            "quantized_storage_bytes": quant_storage_bytes,
            "format_counts": dict(sorted(fmt_counter.items())),
            "layout_counts": dict(sorted(lay_counter.items())),
            "fwht64_rotated_objects": sum(int(r["fwht64_rotated_objects"]) for r in results),
            "p3a_hc": {
                "total_candidates": sum(int(r["hc_candidates_count"]) for r in results),
                "quantized_mivfp4_count": hc_quantized_count,
                "kept_q8_guard_count": sum(int(r["hc_kept_q8_count"]) for r in results),
                "kept_q8_inject_count": sum(int(r["hc_inject_kept_count"]) for r in results),
                "kept_q8_mtp_count": sum(int(r["hc_skipped_mtp_count"]) for r in results),
                "skipped_mtp_count": sum(int(r["hc_skipped_mtp_count"]) for r in results),
                "hc_min_sqnr_db": float(hc_min_sqnr_db),
                "mean_quantized_sqnr_db": (
                    round(sum(quantized_sqnrs) / len(quantized_sqnrs), 3)
                    if quantized_sqnrs
                    else None
                ),
                "min_quantized_sqnr_db": round(min(quantized_sqnrs), 3) if quantized_sqnrs else None,
                "mean_all_candidate_sqnr_db": (
                    round(sum(all_sqnrs) / len(all_sqnrs), 3) if all_sqnrs else None
                ),
                "aggregate_hc_sqnr_db": (
                    None if (agg_hc_sqnr is None or math.isinf(agg_hc_sqnr)) else round(agg_hc_sqnr, 3)
                ),
                "bytes_before": hc_actual_bytes_before,
                "bytes_after": hc_actual_bytes_after,
                "bytes_saved": hc_actual_bytes_before - hc_actual_bytes_after,
                "calib_modes": calib_modes_hist,
                "per_matrix": hc_per_matrix,
            },
            "p3b_moe": {
                "colocated_pairs_count": len(coloc_pair_reports),
                "skipped_mtp_pairs_count": sum(int(r["coloc_skipped_mtp_count"]) for r in results),
                "shared_experts_untouched_count": sum(
                    int(r["shared_expert_untouched_count"]) for r in results
                ),
                "pairs": coloc_pair_reports,
            },
            "passthrough_objects_count": sum(int(r["passthrough_count"]) for r in results),
            "copied_sidecars": copied_sidecars,
            "payload_verified": bool(verify_output),
            "elapsed_seconds": round(time.monotonic() - t0, 4),
        }
        if has_sibling_mtp:
            report["source_mtp_miv"] = str(src_mtp_cand)
            report["mtp_artifact"] = str(out_mtp_path)
        if src_quant_report is not None:
            report["source_aggregate_sqnr_db"] = src_quant_report.get("aggregate_sqnr_db")
            report["source_effective_bpw"] = src_quant_report.get("effective_bpw")

        q_report_path = out_miv_path.with_name(out_miv_path.name + ".quantization.json")
        _write_json_atomic(q_report_path, report)
        return report
    finally:
        if metal_fitter is not None:
            metal_fitter.close()
        if bf16_src is not None:
            bf16_src.close()


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Surgical single-pass Stage-2 P3 Trunk + MTP repacker for Qwen4 .miv artifacts"
    )
    p.add_argument(
        "--src-miv",
        type=Path,
        required=True,
        help="Source .miv file or model directory containing model.miv",
    )
    p.add_argument(
        "--bf16-dir",
        type=Path,
        default=None,
        help="Source BF16 safetensors checkpoint directory (required unless --no-hc-quant)",
    )
    p.add_argument(
        "--calib-dir",
        type=Path,
        default=None,
        help="Optional calibration cache directory (activations / Hessian diagonals)",
    )
    p.add_argument(
        "--encoder-dylib",
        type=Path,
        default=None,
        help="Optional path to libmivfp4_encoder.dylib (or its directory containing mivfp4_encoder.metallib)",
    )
    p.add_argument(
        "--hc-min-sqnr-db",
        type=float,
        default=18.5,
        help="Per-matrix Auto-Q8 SQNR guard threshold in dB (default: 18.5)",
    )
    p.add_argument(
        "--colocate-moe-gate-up",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Losslessly co-locate routed MoE (gate_proj, up_proj) into mivfp4_expert_gate_up_colocated_g64_v1",
    )
    p.add_argument(
        "--include-mtp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include MTP Layer 0 in P3b MoE co-location (MTP HC stays Q8 by default unless --quantize-mtp-hc)",
    )
    mtp_hc_group = p.add_mutually_exclusive_group()
    mtp_hc_group.add_argument(
        "--keep-mtp-hc-q8",
        dest="keep_mtp_hc_q8",
        action="store_true",
        default=True,
        help="Keep tiny MTP hyper-connection down/up matrices in Q8 verbatim from --src-miv (default: True)",
    )
    mtp_hc_group.add_argument(
        "--quantize-mtp-hc",
        dest="keep_mtp_hc_q8",
        action="store_false",
        help="Also quantize MTP hyper-connection down/up matrices to MIVFP4e+FWHT-64",
    )
    p.add_argument(
        "--no-hc-quant",
        action="store_true",
        default=False,
        help="Skip P3a HC quantization (for isolated P3b MoE co-location testing)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output model directory (or .miv path; required unless --dry-run)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate repack plan and print JSON summary without writing files",
    )
    p.add_argument(
        "--chunk-mib",
        type=int,
        default=64,
        help="Stream-copy chunk size in MiB for passthrough objects (default: 64)",
    )
    p.add_argument(
        "--experts-per-chunk",
        type=int,
        default=32,
        help="Experts per streaming MoE co-location chunk (default: 32)",
    )
    p.add_argument(
        "--rehash-passthrough",
        action="store_true",
        default=False,
        help="Recompute & verify CRC32/SHA-256 on all passthrough objects during copy",
    )
    p.add_argument(
        "--verify-output",
        action="store_true",
        default=False,
        help="Run full payload CRC32/SHA-256 verification on the output .miv after repack",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not args.dry_run and args.out_dir is None:
        parser.error("--out-dir is required unless --dry-run is specified")
    if not args.no_hc_quant and args.bf16_dir is None:
        parser.error("--bf16-dir is required unless --no-hc-quant is specified")

    result = repack_qwen4_p3(
        src_miv=args.src_miv,
        bf16_dir=args.bf16_dir,
        calib_dir=args.calib_dir,
        encoder_dylib=args.encoder_dylib,
        hc_min_sqnr_db=float(args.hc_min_sqnr_db),
        colocate_moe_gate_up=bool(args.colocate_moe_gate_up),
        include_mtp=bool(args.include_mtp),
        keep_mtp_hc_q8=bool(args.keep_mtp_hc_q8),
        no_hc_quant=bool(args.no_hc_quant),
        out_dir=args.out_dir,
        dry_run=bool(args.dry_run),
        chunk_mib=int(args.chunk_mib),
        experts_per_chunk=int(args.experts_per_chunk),
        rehash_passthrough=bool(args.rehash_passthrough),
        verify_output=bool(args.verify_output),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
