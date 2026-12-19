# [MODEL:DeepSeek-V4.1-Flash] Multi-slot Metal & exact NumPy reference
# 2-pass cyclic tail-biting Viterbi solver for MIVT SyAv formats (t2, t2p5, t3).

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

import m5_artifact as ma

TRELLIS_DYLIB_NAME = "libmivt_trellis_encoder.dylib"
TRELLIS_METALLIB_NAME = "mivt_trellis_encoder.metallib"

_FORMAT_SPECS: dict[str, tuple[int, int, int, int, float]] = {
    # format_id: (format_kind, ks, w_words, states, unit)
    "mivt_syav_t2_v1": (0, 8, 16, 256, float(ma._MIVT_FORMATS["mivt_syav_t2_v1"][2])),
    "mivt_syav_t2p5_v1": (1, 10, 20, 64, float(ma._MIVT_FORMATS["mivt_syav_t2p5_v1"][2])),
    "mivt_syav_t3_v1": (2, 12, 24, 16, float(ma._MIVT_FORMATS["mivt_syav_t3_v1"][2])),
}

_SYAV_D_TABLE_CACHE: dict[int, np.ndarray] = {}


def _syav_d_table(ql: int) -> np.ndarray:
    """Return cached uint8 decoded quads [65536, 4] for quad lane ql in 0..3."""
    tbl = _SYAV_D_TABLE_CACHE.get(ql)
    if tbl is not None:
        return tbl
    s16 = np.arange(65536, dtype=np.uint64)
    r1 = (s16 * np.uint64(ma._MIVT_SYAV_K[ql])) & np.uint64(0xFFFFFFFF)
    d = (((r1 & np.uint64(0x87878787)) * np.uint64(0x11)) + r1) & np.uint64(0xFFFFFFFF)
    quads = np.empty((65536, 4), dtype=np.float32)
    for j in range(4):
        quads[:, j] = ((d >> np.uint64(j * 8)) & np.uint64(0xFF)).astype(np.float32)
    quads.setflags(write=False)
    _SYAV_D_TABLE_CACHE[ql] = quads
    return quads


def _has_trellis_bundle(directory: Path) -> bool:
    return (
        directory.is_dir()
        and (directory / TRELLIS_DYLIB_NAME).is_file()
        and (directory / TRELLIS_METALLIB_NAME).is_file()
    )


def discover_metal_trellis_dir(explicit: Path | str | None = None) -> Path | None:
    """Resolve an explicit or co-located compiled Metal MIVT trellis encoder directory."""
    if explicit is not None:
        candidate = Path(explicit).expanduser().resolve()
        return candidate if _has_trellis_bundle(candidate) else None
    for env_key in ("MIV_METAL_TRELLIS_DIR", "MIV_METAL_ENCODER_DIR"):
        env = os.environ.get(env_key)
        if env is not None:
            token = env.strip()
            if not token or token.lower() in ("0", "false", "no", "off", "none"):
                return None
            candidate = Path(token).expanduser().resolve()
            if _has_trellis_bundle(candidate):
                return candidate
    here = Path(__file__).resolve().parent
    root = here.parent
    for candidate in (
        here,
        here / "metal",
        root / "build" / "stage2" / "miv" / "encoder",
        root / "build" / "release" / "miv" / "encoder",
        root / "build" / "miv" / "encoder",
        root / "build" / "miv-app" / "miv" / "encoder",
    ):
        if _has_trellis_bundle(candidate):
            return candidate
    return None


def probe_metal_trellis_device_info(explicit: Path | str | None = None) -> dict[str, Any] | None:
    enc_dir = discover_metal_trellis_dir(explicit)
    if enc_dir is None:
        return None
    try:
        lib = ctypes.CDLL(str(enc_dir / TRELLIS_DYLIB_NAME))
        lib.mivt_trellis_device_info.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.mivt_trellis_device_info.restype = ctypes.c_int
        name_buf = ctypes.create_string_buffer(256)
        rec_ws = ctypes.c_uint64(0)
        unified = ctypes.c_int32(0)
        rc = lib.mivt_trellis_device_info(
            name_buf, 256, ctypes.byref(rec_ws), ctypes.byref(unified)
        )
        if rc != 0:
            return {"available": False}
        return {
            "available": True,
            "device_name": name_buf.value.decode("utf-8", errors="replace"),
            "recommended_max_working_set_bytes": int(rec_ws.value),
            "has_unified_memory": bool(unified.value),
        }
    except Exception:
        return None


def _pack_cyclic_chunks_u32(chunks: np.ndarray, ks: int, w_words: int) -> np.ndarray:
    """Pack 64 cyclic KS-bit chunks -> w_words uint32 words matching decode_syav_tile_u8."""
    words = np.zeros(w_words, dtype=np.uint32)
    mask32 = 0xFFFFFFFF
    for q in range(64):
        sym = int(chunks[q])
        bit_pos = q * ks
        wi = bit_pos >> 5
        bo = bit_pos & 31
        words[wi] = np.uint32((int(words[wi]) | ((sym << bo) & mask32)) & mask32)
        if bo + ks > 32:
            words[wi + 1] = np.uint32((int(words[wi + 1]) | (sym >> (32 - bo))) & mask32)
    return words


def viterbi_search_tiles_cpu(
    tile_targets_f32: np.ndarray,
    tile_rscales_f32: np.ndarray,
    format_id: str,
    col_weights_f32: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Exact pure-NumPy 2-pass tail-biting cyclic Viterbi reference solver."""
    if format_id not in _FORMAT_SPECS:
        raise ValueError(f"unsupported MIVT format: {format_id!r}")
    _, ks, w_words, states, unit_val = _FORMAT_SPECS[format_id]
    targets = np.ascontiguousarray(tile_targets_f32, dtype=np.float32).reshape(-1, 16, 16)
    num_tiles = int(targets.shape[0])
    rscales = np.ascontiguousarray(tile_rscales_f32, dtype=np.float32).reshape(num_tiles, 16)
    if col_weights_f32 is None:
        colw = np.ones((16,), dtype=np.float32)
    else:
        colw = np.ascontiguousarray(col_weights_f32, dtype=np.float32).reshape(16)

    out_words = np.empty((num_tiles, w_words), dtype=np.uint32)
    if num_tiles == 0:
        return out_words, np.empty((0, 16, 16), dtype=np.float32), 0.0, 0.0

    num_syms = 1 << ks
    syms = np.arange(num_syms, dtype=np.int32)
    sym_u = syms & (states - 1)
    vs = np.arange(states, dtype=np.int32)[:, None]
    state16_grid = (vs << ks) | syms[None, :]  # [STATES, 1<<KS]
    centre = np.float32(ma._MIVT_SYAV_CENTRE)

    def _solve_one_pass(t_mat: np.ndarray, r_vec: np.ndarray, init_dp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dp_cur = init_dp.copy()
        backptr = np.empty((64, states), dtype=np.int32)
        for q in range(64):
            rl = q >> 2
            ql = q & 3
            rs = float(r_vec[rl])
            scale_eff = np.float32(rs * unit_val)
            quads = _syav_d_table(ql)
            if scale_eff <= 0.0:
                qerr = np.zeros((states, num_syms), dtype=np.float32)
            else:
                inv_s = np.float32(1.0 / float(scale_eff))
                c0 = ql * 4
                tgt = t_mat[rl, c0 : c0 + 4] * inv_s + centre
                wcol = (scale_eff * scale_eff) * colw[c0 : c0 + 4]
                diff = quads[state16_grid] - tgt[None, None, :]
                qerr = np.sum((diff * diff) * wcol[None, None, :], axis=2, dtype=np.float32)
            total = dp_cur[sym_u][None, :] + qerr
            best_sym = np.argmin(total, axis=1)
            dp_cur = total[np.arange(states), best_sym]
            backptr[q] = best_sym
        return dp_cur, backptr

    def _backtrace(backptr: np.ndarray, end_v: int) -> tuple[np.ndarray, int]:
        chunks = np.empty((64,), dtype=np.int32)
        cur_v = int(end_v)
        for q in range(63, -1, -1):
            sym = int(backptr[q, cur_v])
            chunks[q] = sym
            cur_v = sym & (states - 1)
        return chunks, cur_v

    for t in range(num_tiles):
        dp1, bp1 = _solve_one_pass(targets[t], rscales[t], np.zeros((states,), dtype=np.float32))
        best_v = int(np.argmin(dp1))
        chunks, start_u = _backtrace(bp1, best_v)
        if start_u != best_v:
            init2 = np.full((states,), np.inf, dtype=np.float32)
            init2[best_v] = np.float32(0.0)
            _, bp2 = _solve_one_pass(targets[t], rscales[t], init2)
            chunks, _ = _backtrace(bp2, best_v)
        out_words[t] = _pack_cyclic_chunks_u32(chunks, ks, w_words)

    tiles_u8 = ma.decode_syav_tile_u8(out_words, format_id).astype(np.float32)
    recon = (
        rscales[:, :, None]
        * np.float32(unit_val)
        * (tiles_u8 - np.float32(ma._MIVT_SYAV_CENTRE))
    ).astype(np.float32)
    diff = recon - targets
    sse = float(np.sum(diff * diff, dtype=np.float64))
    sig_sq = float(np.sum(targets * targets, dtype=np.float64))
    return out_words, recon, sse, sig_sq


class MetalTrellisEncoder:
    """Multi-slot concurrent Metal tail-biting cyclic Viterbi MIVT tile encoder."""

    def __init__(self, directory: Path | str, *, slots: int | None = None):
        directory = Path(directory).expanduser().resolve()
        self.directory = directory
        self.library = ctypes.CDLL(str(directory / TRELLIS_DYLIB_NAME))
        ptr = ctypes.c_void_p
        self.library.mivt_trellis_open.argtypes = [ctypes.c_char_p]
        self.library.mivt_trellis_open.restype = ctypes.c_int
        self.library.mivt_trellis_open_ex.argtypes = [ctypes.c_char_p, ctypes.c_uint32]
        self.library.mivt_trellis_open_ex.restype = ctypes.c_int
        self.library.mivt_trellis_slot_count.argtypes = []
        self.library.mivt_trellis_slot_count.restype = ctypes.c_uint32
        self.library.mivt_trellis_close.argtypes = []
        self.library.mivt_trellis_close.restype = None
        self.library.mivt_trellis_search_tiles.argtypes = [
            ctypes.c_uint32,
            ptr,
            ptr,
            ptr,
            ctypes.c_uint32,
            ptr,
            ptr,
            ptr,
        ]
        self.library.mivt_trellis_search_tiles.restype = ctypes.c_int

        metallib_bytes = bytes(directory / TRELLIS_METALLIB_NAME)
        req_slots = max(0, int(slots)) if slots is not None else 0
        status = self.library.mivt_trellis_open_ex(metallib_bytes, req_slots)
        if status != 0:
            raise RuntimeError(f"Unable to initialize Metal MIVT trellis encoder (status {status})")
        self.slot_count = int(self.library.mivt_trellis_slot_count())
        self.device_info = probe_metal_trellis_device_info(directory) or {}
        self._lock = Lock()
        self._closed = False
        self.encoded_tiles = 0

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.library.mivt_trellis_close()

    def __enter__(self) -> MetalTrellisEncoder:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def search_tiles(
        self,
        tile_targets_f32: np.ndarray,
        tile_rscales_f32: np.ndarray,
        format_id: str,
        col_weights_f32: np.ndarray | None = None,
        *,
        return_recon: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None, float, float]:
        if format_id not in _FORMAT_SPECS:
            raise ValueError(f"unsupported MIVT format: {format_id!r}")
        fmt_kind, _, w_words, _, _ = _FORMAT_SPECS[format_id]
        targets = np.ascontiguousarray(tile_targets_f32, dtype=np.float32).reshape(-1, 16, 16)
        num_tiles = int(targets.shape[0])
        rscales = np.ascontiguousarray(tile_rscales_f32, dtype=np.float32).reshape(num_tiles, 16)
        colw_ptr = 0
        colw_arr: np.ndarray | None = None
        if col_weights_f32 is not None:
            colw_arr = np.ascontiguousarray(col_weights_f32, dtype=np.float32).reshape(16)
            colw_ptr = colw_arr.ctypes.data

        out_words = np.empty((num_tiles, w_words), dtype=np.uint32)
        out_recon = np.empty((num_tiles, 16, 16), dtype=np.float32) if return_recon else None
        recon_ptr = out_recon.ctypes.data if out_recon is not None else 0
        metrics = np.zeros((2,), dtype=np.float64)

        rc = self.library.mivt_trellis_search_tiles(
            fmt_kind,
            targets.ctypes.data,
            rscales.ctypes.data,
            colw_ptr,
            num_tiles,
            out_words.ctypes.data,
            recon_ptr,
            metrics.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"Metal MIVT trellis search failed (status {rc}, format={format_id})")
        with self._lock:
            self.encoded_tiles += num_tiles
        return out_words, out_recon, float(metrics[0]), float(metrics[1])
