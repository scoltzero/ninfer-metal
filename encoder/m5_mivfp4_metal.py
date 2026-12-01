"""Optional Metal implementation of the encoder's weight-only Gaussian fit."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from threading import Lock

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


class MetalGaussEncoder:
    """Return the same logical nibble and scale planes as the NumPy fitter."""

    def __init__(self, directory: Path | str):
        directory = Path(directory).expanduser().resolve()
        self.directory = directory
        self.library = ctypes.CDLL(str(directory / ENCODER_DYLIB_NAME))
        ptr = ctypes.c_void_p
        self.library.mivfp4_encoder_open.argtypes = [ctypes.c_char_p]
        self.library.mivfp4_encoder_fit.argtypes = [ptr, ptr, ptr, ctypes.c_uint32]
        self.library.mivfp4_encoder_metrics.argtypes = [ptr, ptr, ptr, ctypes.c_uint32, ptr]
        self.library.mivfp4_encoder_metrics.restype = None
        if hasattr(self.library, "mivfp4_encoder_close"):
            self.library.mivfp4_encoder_close.argtypes = []
            self.library.mivfp4_encoder_close.restype = None
        status = self.library.mivfp4_encoder_open(bytes(directory / ENCODER_METALLIB_NAME))
        if status:
            raise RuntimeError(f"Unable to initialize Metal MIVFP4 encoder (status {status})")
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
            status = self.library.mivfp4_encoder_fit(*args)
            if status:
                raise RuntimeError(f"Metal MIVFP4 fit failed (status {status})")
            self.library.mivfp4_encoder_metrics(*args, chunk_metrics.ctypes.data)
            metrics += chunk_metrics

        # Cover every matrix, including post-AWQ/FWHT inputs. The reference
        # produces the entire matrix when the device disagrees on a sampled group.
        sample = np.linspace(0, len(groups) - 1, min(32, len(groups)), dtype=np.int64)
        ref_codes, ref_scales, _, _ = ma.quantize_mivfp4_f32(groups[sample], codebook="gauss")
        match = np.array_equal(codes[sample], ref_codes) and np.array_equal(scales[sample], ref_scales.ravel())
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
