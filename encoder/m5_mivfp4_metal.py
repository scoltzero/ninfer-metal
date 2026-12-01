"""Optional multi-slot Metal implementation of the encoder's weight-only Gaussian fit."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

import m5_artifact as ma

ENCODER_DYLIB_NAME = "libmivfp4_encoder.dylib"
ENCODER_METALLIB_NAME = "mivfp4_encoder.metallib"


def _has_encoder_bundle(directory: Path) -> bool:
    return (
        directory.is_dir()
        and (directory / ENCODER_DYLIB_NAME).is_file()
        and (directory / ENCODER_METALLIB_NAME).is_file()
    )


def discover_metal_encoder_dir(explicit: Path | str | None = None) -> Path | None:
    """Resolve an explicit or co-located compiled Metal encoder directory."""
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("MIV_METAL_ENCODER_DIR")
    if env is not None:
        token = env.strip()
        if not token or token.lower() in ("0", "false", "no", "off", "none"):
            return None
        candidate = Path(token).expanduser().resolve()
        return candidate if _has_encoder_bundle(candidate) else None
    here = Path(__file__).resolve().parent
    root = here.parent
    for candidate in (
        here,
        here / "metal",
        root / "build" / "miv" / "encoder",
        root / "build" / "d0-m4" / "miv" / "encoder",
        root / "build" / "release" / "miv" / "encoder",
        root / "build" / "miv-app" / "miv" / "encoder",
    ):
        if _has_encoder_bundle(candidate):
            return candidate
    return None


def probe_metal_device_info(explicit: Path | str | None = None) -> dict[str, Any] | None:
    """Query Metal device name & recommendedMaxWorkingSetSize via bridge.mm without allocating pools."""
    enc_dir = discover_metal_encoder_dir(explicit)
    if enc_dir is None or not (enc_dir / ENCODER_DYLIB_NAME).is_file():
        return None
    try:
        lib = ctypes.CDLL(str(enc_dir / ENCODER_DYLIB_NAME))
        if not hasattr(lib, "mivfp4_encoder_device_info"):
            return {"available": True, "device_name": "", "recommended_max_working_set_bytes": 0}
        lib.mivfp4_encoder_device_info.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.mivfp4_encoder_device_info.restype = ctypes.c_int
        name_buf = ctypes.create_string_buffer(256)
        rec_ws = ctypes.c_uint64(0)
        unified = ctypes.c_int32(0)
        rc = lib.mivfp4_encoder_device_info(
            name_buf, 256, ctypes.byref(rec_ws), ctypes.byref(unified)
        )
        if rc != 0:
            return {"available": False, "device_name": "", "recommended_max_working_set_bytes": 0}
        return {
            "available": True,
            "device_name": name_buf.value.decode("utf-8", errors="replace"),
            "recommended_max_working_set_bytes": int(rec_ws.value),
            "has_unified_memory": bool(unified.value),
        }
    except Exception:
        return None


class MetalGaussEncoder:
    """Multi-slot concurrent Metal Gaussian fitter returning bit-exact logical codes and scales."""

    def __init__(self, directory: Path | str, *, slots: int | None = None):
        directory = Path(directory).expanduser().resolve()
        self.directory = directory
        self.library = ctypes.CDLL(str(directory / ENCODER_DYLIB_NAME))
        ptr = ctypes.c_void_p
        self.library.mivfp4_encoder_open.argtypes = [ctypes.c_char_p]
        self.library.mivfp4_encoder_open.restype = ctypes.c_int
        self.library.mivfp4_encoder_fit.argtypes = [ptr, ptr, ptr, ctypes.c_uint32]
        self.library.mivfp4_encoder_fit.restype = ctypes.c_int
        self.library.mivfp4_encoder_metrics.argtypes = [ptr, ptr, ptr, ctypes.c_uint32, ptr]
        self.library.mivfp4_encoder_metrics.restype = None

        self._has_open_ex = hasattr(self.library, "mivfp4_encoder_open_ex")
        if self._has_open_ex:
            self.library.mivfp4_encoder_open_ex.argtypes = [ctypes.c_char_p, ctypes.c_uint32]
            self.library.mivfp4_encoder_open_ex.restype = ctypes.c_int

        self._has_fit_metrics = hasattr(self.library, "mivfp4_encoder_fit_with_metrics")
        if self._has_fit_metrics:
            self.library.mivfp4_encoder_fit_with_metrics.argtypes = [
                ptr,
                ptr,
                ptr,
                ctypes.c_uint32,
                ptr,
            ]
            self.library.mivfp4_encoder_fit_with_metrics.restype = ctypes.c_int

        if hasattr(self.library, "mivfp4_encoder_slot_count"):
            self.library.mivfp4_encoder_slot_count.argtypes = []
            self.library.mivfp4_encoder_slot_count.restype = ctypes.c_uint32

        if hasattr(self.library, "mivfp4_encoder_close"):
            self.library.mivfp4_encoder_close.argtypes = []
            self.library.mivfp4_encoder_close.restype = None

        metallib_bytes = bytes(directory / ENCODER_METALLIB_NAME)
        if self._has_open_ex:
            req_slots = max(0, int(slots)) if slots is not None else 0
            status = self.library.mivfp4_encoder_open_ex(metallib_bytes, req_slots)
        else:
            status = self.library.mivfp4_encoder_open(metallib_bytes)
        if status:
            raise RuntimeError(f"Unable to initialize Metal MIVFP4 encoder (status {status})")

        self.slot_count = (
            int(self.library.mivfp4_encoder_slot_count())
            if hasattr(self.library, "mivfp4_encoder_slot_count")
            else 1
        )
        self.device_info = probe_metal_device_info(directory) or {}
        self._lock = Lock()
        self._closed = False
        self.fitted_weights = 0
        self.checked_groups = 0
        self.reference_fallbacks = 0

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if hasattr(self.library, "mivfp4_encoder_close"):
            self.library.mivfp4_encoder_close()

    def __enter__(self) -> MetalGaussEncoder:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def quantize(self, weights: np.ndarray):
        if (
            weights.ndim < 2
            or weights.size == 0
            or weights.dtype != np.float32
            or not weights.flags.c_contiguous
            or weights.shape[-1] % 64
        ):
            return ma.quantize_mivfp4_f32(weights, codebook="gauss")
        groups = weights.reshape(-1, 64)
        codes = np.empty(groups.shape, np.uint8)
        scales = np.empty(len(groups), np.uint32)
        metrics = np.zeros(2, np.float64)
        chunk_metrics = np.empty(2, np.float64)
        for i in range(0, len(groups), 262144):
            values = groups[i : i + 262144]
            args = (values.ctypes.data, codes[i:].ctypes.data, scales[i:].ctypes.data, len(values))
            if self._has_fit_metrics:
                status = self.library.mivfp4_encoder_fit_with_metrics(
                    *args, chunk_metrics.ctypes.data
                )
                if status:
                    raise RuntimeError(f"Metal MIVFP4 fit failed (status {status})")
            else:
                status = self.library.mivfp4_encoder_fit(*args)
                if status:
                    raise RuntimeError(f"Metal MIVFP4 fit failed (status {status})")
                self.library.mivfp4_encoder_metrics(*args, chunk_metrics.ctypes.data)
            metrics += chunk_metrics

        # Cover every matrix, including post-AWQ/FWHT inputs. The reference
        # produces the entire matrix when the device disagrees on a sampled group.
        sample = np.linspace(0, len(groups) - 1, min(32, len(groups)), dtype=np.int64)
        ref_codes, ref_scales, _, _ = ma.quantize_mivfp4_f32(groups[sample], codebook="gauss")
        match = np.array_equal(codes[sample], ref_codes) and np.array_equal(
            scales[sample], ref_scales.ravel()
        )
        with self._lock:
            self.checked_groups += len(sample)
            if match:
                self.fitted_weights += weights.size
            else:
                self.reference_fallbacks += 1
        if not match:
            return ma.quantize_mivfp4_f32(weights, codebook="gauss")
        return (
            codes.reshape(weights.shape),
            scales.reshape(*weights.shape[:-1], weights.shape[-1] // 64),
            float(metrics[0]),
            float(metrics[1]),
        )
