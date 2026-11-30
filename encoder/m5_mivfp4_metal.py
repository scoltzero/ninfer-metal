"""Optional Metal implementation of the encoder's weight-only Gaussian fit."""

from __future__ import annotations

import ctypes
from pathlib import Path
from threading import Lock

import numpy as np

import m5_artifact as ma


class MetalGaussEncoder:
    """Return the same logical nibble and scale planes as the NumPy fitter."""

    def __init__(self, directory: Path | str):
        directory = Path(directory).expanduser().resolve()
        self.library = ctypes.CDLL(str(directory / "libmivfp4_encoder.dylib"))
        ptr = ctypes.c_void_p
        self.library.mivfp4_encoder_open.argtypes = [ctypes.c_char_p]
        self.library.mivfp4_encoder_fit.argtypes = [ptr, ptr, ptr, ctypes.c_uint32]
        self.library.mivfp4_encoder_metrics.argtypes = [ptr, ptr, ptr, ctypes.c_uint32, ptr]
        self.library.mivfp4_encoder_metrics.restype = None
        status = self.library.mivfp4_encoder_open(bytes(directory / "mivfp4_encoder.metallib"))
        if status:
            raise RuntimeError(f"Unable to initialize Metal MIVFP4 encoder (status {status})")
        self._lock = Lock()
        self.fitted_weights = 0
        self.checked_groups = 0
        self.reference_fallbacks = 0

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
